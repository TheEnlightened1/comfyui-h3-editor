"""The HyperFlow memory guard: a step that runs out of GPU memory runs again after weights move to RAM, and the lean
projections that waste less. Needs torch and ComfyUI on the path, like test_hyperflow. Run inside the container with
PYTHONPATH set to ComfyUI. See README.

Nothing here can run out of memory for real, so the guard is tested three ways: against stand-in patchers that count
what they are asked to move; against ComfyUI's own patcher on a tiny model, on the CPU, with an out-of-memory error
raised once from inside the forward; and the lean forwards against the originals, value for value.
"""

import gc
import logging
import os
import tempfile
import unittest
import weakref
from types import SimpleNamespace
from unittest import mock

try:
    import torch
    from torch import nn

    import comfy.model_management
    import hyperflow
    import test_hyperflow
except ImportError:
    hyperflow = None

GIB = 1024**3
# The tiny model of test_hyperflow, widened so its rotary table fits its attention heads and a whole forward runs.
FORWARD_DIMS = dict(test_hyperflow.DIMS, hidden_size=96, attention_head_dim=24) if hyperflow is not None else {}
MESSAGE = (
    "CUDA out of memory. Tried to allocate {tried}. GPU 0 has a total capacity of 31.36 GiB of which {free} is free. "
    "Including non-PyTorch memory, this process has 28.07 GiB memory in use. Of the allocated memory 21.37 GiB is "
    "allocated by PyTorch, and 5.97 GiB is reserved by PyTorch but unallocated."
)


def oom(tried="3.61 GiB", free="3.29 GiB"):
    return torch.cuda.OutOfMemoryError(MESSAGE.format(tried=tried, free=free))


@unittest.skipIf(hyperflow is None, "needs torch and ComfyUI")
class ShortageTest(unittest.TestCase):
    def test_the_shortage_is_what_the_failed_allocation_lacked(self):
        found = hyperflow.shortage(oom("3.61 GiB", "3.29 GiB"))
        self.assertAlmostEqual(found / GIB, 0.32, places=2)
        self.assertAlmostEqual(hyperflow.shortage(oom("512.00 MiB", "100.00 MiB")) / 2**20, 412, places=1)
        self.assertEqual(hyperflow.shortage(oom("1.00 GiB", "2.00 GiB")), 0)

    def test_a_message_that_does_not_say_gives_zero(self):
        self.assertEqual(hyperflow.shortage(RuntimeError("CUDA error: an illegal memory access")), 0)
        self.assertEqual(hyperflow.shortage(torch.cuda.OutOfMemoryError("out of memory")), 0)

    def test_oom_is_recognised_with_and_without_comfyuis_own_check(self):
        self.assertTrue(hyperflow.is_oom(oom()))
        self.assertFalse(hyperflow.is_oom(ValueError("no")))
        with mock.patch.object(comfy.model_management, "is_oom", None):
            self.assertTrue(hyperflow.is_oom(oom()))
            self.assertFalse(hyperflow.is_oom(ValueError("no")))


@unittest.skipIf(hyperflow is None, "needs torch and ComfyUI")
class LeanForwardTest(unittest.TestCase):
    """The lean forwards must give the original's values exactly, in every dtype the model runs in."""

    @property
    def DTYPES(self):
        return (torch.float32, torch.bfloat16, torch.float16)

    @staticmethod
    def randn(*shape, dtype, seed):
        generator = torch.Generator().manual_seed(seed)
        return torch.randn(shape, generator=generator).to(dtype)

    def split_qkv(self, dtype, widths=(24, 8, 8), hidden=16):
        torch.manual_seed(1)
        parts = [nn.Linear(hidden, width, bias=False, dtype=dtype) for width in widths]
        return hyperflow.SplitQKV(*parts)

    def test_split_qkv_gives_the_concatenation_value_for_value(self):
        for dtype in self.DTYPES:
            for shape in ((5, 16), (2, 5, 16)):
                with self.subTest(dtype=dtype, shape=shape), torch.no_grad():
                    layer = self.split_qkv(dtype)
                    x = self.randn(*shape, dtype=dtype, seed=2)
                    layer.lean = False
                    expected = layer(x)
                    layer.lean = True
                    found = layer(x)
                    self.assertTrue(torch.equal(found, expected))
                    self.assertEqual((found.dtype, found.shape, found.is_contiguous()),
                                     (expected.dtype, expected.shape, expected.is_contiguous()))

    def test_split_qkv_holds_one_projection_at_a_time_instead_of_all_three(self):
        """Counts the projections alive at once, with stand-ins that report each one they make. The output is the
        same size either way, so the original holds the three parts and the output (2x), the lean one the output
        and one part (1.33x)."""
        live, peak = [0], [0]

        def track(tensor):
            live[0] += tensor.numel()
            peak[0] = max(peak[0], live[0])
            weakref.finalize(tensor, lambda n=tensor.numel(): live.__setitem__(0, live[0] - n))
            return tensor

        class Projection(nn.Module):
            in_features, out_features = 4, 8

            def forward(self, x):
                return track(torch.zeros(*x.shape[:-1], self.out_features))

        layer = hyperflow.SplitQKV(*[Projection() for _ in range(3)])
        x = torch.zeros(10, 4)
        original = layer(x)
        self.assertEqual(peak[0], 10 * 24, "all three parts at once")
        del original
        live[0], peak[0] = 0, 0
        layer.lean = True
        lean = layer(x)
        self.assertEqual(peak[0], 10 * 8, "one part at a time")
        self.assertEqual(tuple(lean.shape), (10, 24))

    def mlp(self, dtype, hidden=16, ffn=24):
        torch.manual_seed(3)
        return hyperflow.FactorizedMLP(hidden, ffn, dtype=dtype, operations=SimpleNamespace(Linear=nn.Linear))

    def test_the_factorized_mlp_gives_the_original_value_for_value(self):
        for dtype in self.DTYPES:
            for shape in ((5, 16), (2, 5, 16)):
                with self.subTest(dtype=dtype, shape=shape), torch.no_grad():
                    mlp = self.mlp(dtype)
                    x = self.randn(*shape, dtype=dtype, seed=4)
                    keep = x.clone()
                    mlp.lean = False
                    expected = mlp(x)
                    mlp.lean = True
                    found = mlp(x)
                    self.assertTrue(torch.equal(found, expected))
                    self.assertEqual((found.dtype, found.is_contiguous()), (expected.dtype, expected.is_contiguous()))
                    self.assertTrue(torch.equal(x, keep), "the input is left as it was")

    def test_the_lean_mlp_keeps_the_original_while_autograd_records(self):
        mlp = self.mlp(torch.float32)
        mlp.lean = True
        x = self.randn(5, 16, dtype=torch.float32, seed=5)
        self.assertTrue(torch.is_grad_enabled())
        found = mlp(x)  # an in-place change of a chunk would raise here
        mlp.lean = False
        self.assertTrue(torch.equal(found, mlp(x)))
        found.sum().backward()
        self.assertIsNotNone(mlp.fc1.weight.grad)


class FakeModel:
    """Stands in for the diffusion model: the guard only uses it to find the patcher."""


class FakePatcher:
    """Moves what it is asked to, in whole `chunk`-sized modules, as ComfyUI's does."""

    offload_device = "cpu"

    def __init__(self, model, size=15 * GIB, chunk=GIB // 2, loaded=None):
        # What is loaded belongs to the model, as in ComfyUI: every clone of a patcher sees the same figure.
        self.model = SimpleNamespace(diffusion_model=model, loaded=size if loaded is None else loaded)
        self.size = size
        self.chunk = chunk
        self.calls = []

    @property
    def loaded(self):
        return self.model.loaded

    @loaded.setter
    def loaded(self, value):
        self.model.loaded = value

    def model_size(self):
        return self.size

    def loaded_size(self):
        return self.loaded

    def partially_unload(self, device, amount):
        self.calls.append(amount)
        moved = min(self.loaded, -(-int(amount) // self.chunk) * self.chunk)
        self.loaded -= moved
        return moved


class Held:
    """What a failed step still holds in its frame when it raises."""


class FailingForward:
    """A forward that runs out of memory `failures` times, holding a `Held` each time, then returns."""

    def __init__(self, failures, error=oom, patcher=None):
        self.failures = failures
        self.error = error
        self.patcher = patcher
        self.calls = 0
        self.markers = []
        self.loaded_at_call = []

    def __call__(self, *args, **kwargs):
        self.calls += 1
        self.loaded_at_call.append(None if self.patcher is None else self.patcher.loaded)
        if self.calls <= self.failures:
            held = Held()
            self.markers.append(weakref.ref(held))
            raise self.error()
        return ("out", args, kwargs)


@unittest.skipIf(hyperflow is None, "needs torch and ComfyUI")
class MemoryGuardTest(unittest.TestCase):
    def setUp(self):
        self.model = FakeModel()
        self.patcher = FakePatcher(self.model)
        self.guard = hyperflow.MemoryGuard()
        loaded = SimpleNamespace(model=self.patcher)
        for name, value in (("current_loaded_models", [loaded]),):
            patch = mock.patch.object(comfy.model_management, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.cache = mock.patch.object(comfy.model_management, "soft_empty_cache")
        self.cleared = self.cache.start()
        self.addCleanup(self.cache.stop)
        graph = mock.patch.object(hyperflow, "abandon_malloc_graph")
        self.graph = graph.start()
        self.addCleanup(graph.stop)

    def run_guard(self, forward):
        return self.guard.call(self.model, forward, ("x",), {"k": 1})

    def test_a_step_that_fits_runs_once_and_moves_nothing(self):
        forward = FailingForward(0)
        self.assertEqual(self.run_guard(forward), ("out", ("x",), {"k": 1}))
        self.assertEqual((forward.calls, self.patcher.calls, self.guard.floor), (1, [], 0))
        self.cleared.assert_not_called()
        self.graph.assert_not_called()

    def test_a_step_that_runs_out_runs_again_after_weights_move_to_ram(self):
        forward = FailingForward(1, patcher=self.patcher)
        with self.assertLogs(level=logging.WARNING) as logs:
            result = self.run_guard(forward)
        self.assertEqual(result, ("out", ("x",), {"k": 1}))
        self.assertEqual(forward.calls, 2)
        self.assertEqual(self.patcher.calls, [4 * GIB])
        self.assertEqual(forward.loaded_at_call, [15 * GIB, 11 * GIB])
        self.cleared.assert_called_once()
        self.graph.assert_called_once()
        self.assertEqual(self.guard.floor, 4 * GIB)
        self.assertEqual(len(logs.records), 1)
        message = logs.records[0].getMessage()
        self.assertIn("out of GPU memory", message)
        self.assertIn("Tried to allocate 3.61 GiB", message)
        self.assertIn("Moved 4.0 GiB", message)

    def test_each_failed_try_moves_more_up_to_the_whole_model(self):
        forward = FailingForward(4, patcher=self.patcher)
        with self.assertLogs(level=logging.WARNING):
            self.run_guard(forward)
        self.assertEqual(forward.calls, 5)
        # 4, 8 and 12 GiB are the levels, so 4, then 4 more, then 4 more; the last try moves what is left.
        self.assertEqual(self.patcher.calls, [4 * GIB, 4 * GIB, 4 * GIB, 3 * GIB])
        self.assertEqual(self.patcher.loaded, 0)
        self.assertEqual(self.guard.floor, 15 * GIB)

    def test_the_failed_allocation_sets_how_much_moves(self):
        forward = FailingForward(1, error=lambda: oom("20.00 GiB", "3.00 GiB"))
        with self.assertLogs(level=logging.WARNING):
            self.run_guard(forward)
        self.assertEqual(self.patcher.calls, [15 * GIB], "17 GiB short and a margin is more than the model holds")
        small = FailingForward(1, error=lambda: oom("3.30 GiB", "3.29 GiB"))
        self.patcher.loaded = 15 * GIB
        self.patcher.calls.clear()
        self.guard = hyperflow.MemoryGuard()
        with self.assertLogs(level=logging.WARNING):
            self.run_guard(small)
        self.assertEqual(self.patcher.calls, [4 * GIB], "a small shortage still moves the first level")

    def test_a_later_step_starts_from_what_the_last_one_needed(self):
        with self.assertLogs(level=logging.WARNING):
            self.run_guard(FailingForward(2))
        self.assertEqual((self.patcher.calls, self.guard.floor), ([4 * GIB, 4 * GIB], 8 * GIB))
        # ComfyUI loads the weights back for the next run; its first failure now moves what worked last time.
        self.patcher.loaded = 15 * GIB
        self.patcher.calls.clear()
        with self.assertLogs(level=logging.WARNING):
            self.run_guard(FailingForward(1))
        self.assertEqual(self.patcher.calls, [8 * GIB])

    def test_the_error_is_raised_when_even_all_weights_in_ram_do_not_fit(self):
        forward = FailingForward(99)
        with self.assertLogs(level=logging.WARNING), self.assertRaises(torch.cuda.OutOfMemoryError) as raised:
            self.run_guard(forward)
        self.assertIn("Tried to allocate 3.61 GiB", str(raised.exception))
        self.assertEqual(forward.calls, 5, "four tries after the first, then it gives up")
        self.assertEqual(self.patcher.loaded, 0)
        self.assertEqual(self.guard.floor, 0, "a run that never fit teaches nothing")

    def test_a_failed_step_s_memory_is_freed_before_the_next_try(self):
        forward = FailingForward(2)
        seen = []
        original = forward.__call__

        def checking(*args, **kwargs):
            gc.collect()
            seen.append([marker() is None for marker in forward.markers])
            return original(*args, **kwargs)

        with self.assertLogs(level=logging.WARNING):
            self.run_guard(checking)
        self.assertEqual(seen, [[], [True], [True, True]])

    def test_other_errors_pass_through_untouched(self):
        for error in (ValueError("no"), RuntimeError("CUDA error: an illegal memory access"), KeyboardInterrupt()):
            with self.subTest(error=type(error).__name__):
                self.patcher.calls.clear()
                with self.assertRaises(type(error)) as raised:
                    self.run_guard(FailingForward(1, error=lambda error=error: error))
                self.assertIs(raised.exception, error)
                self.assertEqual(self.patcher.calls, [])

    def test_with_nothing_loaded_to_move_the_error_is_raised_as_it_was(self):
        with mock.patch.object(comfy.model_management, "current_loaded_models", []):
            forward = FailingForward(1)
            with self.assertLogs(level=logging.WARNING), self.assertRaises(torch.cuda.OutOfMemoryError):
                self.run_guard(forward)
        self.assertEqual(forward.calls, 1)

    def test_a_patcher_that_cannot_move_anything_leaves_the_error_as_it_was(self):
        with mock.patch.object(self.patcher, "partially_unload", return_value=0):
            forward = FailingForward(1)
            with self.assertLogs(level=logging.WARNING), self.assertRaises(torch.cuda.OutOfMemoryError):
                self.run_guard(forward)
        self.assertEqual(forward.calls, 1)

    def test_a_patcher_that_raises_leaves_the_error_as_it_was(self):
        with mock.patch.object(self.patcher, "partially_unload", side_effect=RuntimeError("broken")):
            forward = FailingForward(1)
            with self.assertLogs(level=logging.WARNING), self.assertRaises(torch.cuda.OutOfMemoryError):
                self.run_guard(forward)
        self.assertEqual(forward.calls, 1)

    def test_only_this_models_patchers_are_asked(self):
        other = FakePatcher(FakeModel())
        mine = SimpleNamespace(model=self.patcher)
        with mock.patch.object(comfy.model_management, "current_loaded_models",
                               [SimpleNamespace(model=other), mine, SimpleNamespace(model=None)]):
            with self.assertLogs(level=logging.WARNING):
                self.run_guard(FailingForward(1))
        self.assertEqual((other.calls, self.patcher.calls), ([], [4 * GIB]))

    def test_clones_of_one_model_are_asked_once(self):
        clone = FakePatcher(self.model)
        clone.model = self.patcher.model  # a clone shares the model object, and with it what is loaded
        with mock.patch.object(comfy.model_management, "current_loaded_models",
                               [SimpleNamespace(model=self.patcher), SimpleNamespace(model=clone)]):
            with self.assertLogs(level=logging.WARNING):
                self.run_guard(FailingForward(1))
        self.assertEqual((self.patcher.calls, clone.calls), ([4 * GIB], []))
        self.assertEqual(self.guard.floor, 4 * GIB, "what is in RAM is counted once, not once per clone")

    def test_a_patcher_that_keeps_moving_but_never_frees_room_is_given_up_on(self):
        endless = mock.patch.object(self.patcher, "partially_unload", return_value=GIB)
        forward = FailingForward(99)
        with endless as unload, self.assertLogs(level=logging.WARNING), self.assertRaises(torch.cuda.OutOfMemoryError):
            self.run_guard(forward)
        self.assertEqual((forward.calls, unload.call_count), (5, 4))


@unittest.skipIf(hyperflow is None, "needs torch and ComfyUI")
class GuardedModelTest(unittest.TestCase):
    """ComfyUI's own patcher and the whole tiny model, on the CPU, with an out-of-memory error raised from inside."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls.folder.name, "tiny_hyperflow-int8_convrot.safetensors")
        with mock.patch.object(test_hyperflow, "DIMS", FORWARD_DIMS):
            test_hyperflow.tiny_checkpoint(cls.path)

    @classmethod
    def tearDownClass(cls):
        gc.collect()
        cls.folder.cleanup()

    @staticmethod
    def inputs():
        generator = torch.Generator().manual_seed(1)
        dims = FORWARD_DIMS
        video = torch.randn(1, dims["latents_dim"], 2, 4, 4, generator=generator)
        audio = torch.randn(1, dims["audio_latents_dim"], 2, 3, generator=generator)
        context = torch.randn(1, 5, dims["text_dim"], generator=generator)
        return [video, audio], torch.tensor([600.0]), context

    def run_forward(self, model):
        x, timestep, context = self.inputs()
        with torch.no_grad():
            return model(x, timestep, context, transformer_options={"sample_sigmas": hyperflow.step_sigmas(6)})

    def loaded(self, memory_guard="auto"):
        patcher = hyperflow.load(self.path, memory_guard=memory_guard)
        self.addCleanup(comfy.model_management.unload_all_models)
        comfy.model_management.load_models_gpu([patcher])
        return patcher, patcher.model.diffusion_model

    def test_auto_is_the_default_and_turns_on_the_guard_and_the_lean_forwards(self):
        patcher, model = self.loaded()
        self.assertIsInstance(model.memory_guard, hyperflow.MemoryGuard)
        lean = [module.lean for module in model.modules() if isinstance(module, (hyperflow.SplitQKV, hyperflow.FactorizedMLP))]
        self.assertEqual(lean, [True, True])

    def test_off_is_the_model_as_it_ran_before(self):
        patcher, model = self.loaded("off")
        self.assertIsNone(model.memory_guard)
        self.assertEqual(type(model).__name__, "HyperFlowModel")
        lean = [module.lean for module in model.modules() if isinstance(module, (hyperflow.SplitQKV, hyperflow.FactorizedMLP))]
        self.assertEqual(lean, [False, False])

    def test_off_and_auto_give_the_same_values(self):
        _, guarded = self.loaded("auto")
        auto = self.run_forward(guarded)
        comfy.model_management.unload_all_models()
        _, plain = self.loaded("off")
        off = self.run_forward(plain)
        for found, expected in zip(auto, off, strict=True):
            self.assertTrue(torch.equal(found, expected))

    def test_an_unknown_mode_is_refused_before_the_file_is_read(self):
        with self.assertRaisesRegex(ValueError, "memory_guard"):
            hyperflow.load(os.path.join(self.folder.name, "missing.safetensors"), memory_guard="sometimes")

    def test_a_model_without_the_second_time_input_gets_the_guard_too(self):
        stock = hyperflow.packed_dit.MiniMaxH3Model(**FORWARD_DIMS, dtype=torch.float32,
                                                    operations=hyperflow.comfy.ops.disable_weight_init)
        hyperflow.set_memory_guard(stock, "auto")
        self.assertIsInstance(stock, hyperflow.GuardedModel)
        self.assertIsInstance(stock.memory_guard, hyperflow.MemoryGuard)
        hyperflow.set_memory_guard(stock, "off")
        self.assertIsNone(stock.memory_guard)

    def test_a_step_that_runs_out_once_gives_the_values_of_one_that_never_did(self):
        patcher, model = self.loaded()
        expected = self.run_forward(model)
        self.assertEqual(patcher.loaded_size(), patcher.model_size())

        real = hyperflow.PackedModel.forward
        calls = []

        def runs_out_once(self, *args, **kwargs):
            calls.append(patcher.loaded_size())
            if len(calls) == 1:
                raise oom()
            return real(self, *args, **kwargs)

        with mock.patch.object(hyperflow.PackedModel, "forward", runs_out_once), \
                self.assertLogs(level=logging.WARNING) as logs:
            found = self.run_forward(model)

        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], patcher.model_size())
        # The tiny model is far below the first level, so everything ComfyUI can move has moved: it keeps a sliver
        # (here 0.5%) in its own count, as it does for any model it offloads.
        self.assertLess(calls[1], patcher.model_size() // 100)
        self.assertTrue(any("Moved" in record.getMessage() for record in logs.records))
        for got, want in zip(found, expected, strict=True):
            self.assertTrue(torch.equal(got, want), "the layers streamed back one at a time give the same values")
        # ComfyUI now runs the model in its low-VRAM mode, as it does when a model does not fit.
        self.assertTrue(patcher.model.model_lowvram)
        self.assertGreater(model.memory_guard.floor, 0)

    def test_with_the_guard_off_the_error_is_raised_as_before(self):
        patcher, model = self.loaded("off")

        def runs_out(self, *args, **kwargs):
            raise oom()

        with mock.patch.object(hyperflow.PackedModel, "forward", runs_out):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                self.run_forward(model)
        self.assertEqual(patcher.loaded_size(), patcher.model_size(), "nothing was moved")


if __name__ == "__main__":
    unittest.main()
