"""The LoRA's run-time update must not build one temporary as large as a whole layer output.

On a 9 second take with nine references, the base Ref2VA pass ran out of GPU memory inside StackedLoRA.add_to: the
update F.linear(F.linear(x, down), up) was made for every token at once, a second tensor as large as the layer's own
output (8.06 GiB on the first MLP layer), while that output was still held. These tests watch the size of the
largest result F.linear returns, with the row limit set small, so the large case needs no GPU.

Needs torch and ComfyUI on the path, like test_h3lora.py.
"""

import unittest
from unittest import mock

try:
    import torch
    import torch.nn.functional as F

    import h3lora
except ImportError:
    torch = None

ROWS, WIDTH, OUT, RANK = 70, 12, 20, 3
LIMIT = 8 * OUT  # elements one update chunk may hold: 8 rows of the layer's output


def parts(count=1, seed=0):
    torch.manual_seed(seed)
    return [(torch.randn(OUT, RANK), torch.randn(RANK, WIDTH), 0.5 + index) for index in range(count)]


def expected(out, x, parts):
    flat = x.reshape(-1, x.shape[-1])
    for up, down, scale, *_ in parts:
        out = out + scale * (flat @ down.T @ up.T).reshape(*x.shape[:-1], up.shape[0])
    return out


class Spy:
    """Counts F.linear calls and the largest result, in elements, while it is in use."""

    def __init__(self):
        self.calls = 0
        self.largest = 0

    def __enter__(self):
        real = F.linear

        def watched(*args, **kwargs):
            result = real(*args, **kwargs)
            self.calls += 1
            self.largest = max(self.largest, result.numel())
            return result

        self.patch = mock.patch.object(F, "linear", watched)
        self.patch.start()
        return self

    def __exit__(self, *exc):
        self.patch.stop()


@unittest.skipIf(torch is None, "needs torch and ComfyUI")
class UpdateMemoryTest(unittest.TestCase):
    def adapter(self, count=1, windows=None):
        entries = parts(count)
        if windows:
            entries = [entry + (window,) for entry, window in zip(entries, windows)]
        return entries, h3lora.StackedLoRA("diffusion_model.l.weight", entries)

    def run_update(self, x, out, adapter, sigma=None):
        with mock.patch.object(h3lora, "ROW_ELEMENTS", LIMIT), Spy() as spy:
            result = adapter.add_to(out, x, sigma)
        return result, spy

    def test_no_temporary_is_larger_than_the_row_limit(self):
        entries, adapter = self.adapter()
        x = torch.randn(ROWS, WIDTH)
        out = torch.randn(ROWS, OUT)
        want = expected(out.clone(), x, entries)
        result, spy = self.run_update(x, out, adapter)
        self.assertLessEqual(spy.largest, LIMIT)
        self.assertTrue(torch.allclose(result, want, atol=1e-5))

    def test_the_layer_output_is_updated_in_place_and_returned(self):
        entries, adapter = self.adapter()
        x = torch.randn(ROWS, WIDTH)
        out = torch.randn(ROWS, OUT)
        result, _ = self.run_update(x, out, adapter)
        self.assertIs(result, out)

    def test_a_batch_of_one_sequence_is_split_by_token_too(self):
        entries, adapter = self.adapter()
        x = torch.randn(1, ROWS, WIDTH)
        out = torch.randn(1, ROWS, OUT)
        want = expected(out.clone(), x, entries)
        result, spy = self.run_update(x, out, adapter)
        self.assertLessEqual(spy.largest, LIMIT)
        self.assertTrue(torch.allclose(result, want, atol=1e-5))

    def test_every_stacked_lora_is_added_in_chunks(self):
        entries, adapter = self.adapter(count=3)
        x = torch.randn(ROWS, WIDTH)
        out = torch.randn(ROWS, OUT)
        want = expected(out.clone(), x, entries)
        result, spy = self.run_update(x, out, adapter)
        self.assertLessEqual(spy.largest, LIMIT)
        self.assertTrue(torch.allclose(result, want, atol=1e-5))

    def test_a_lora_outside_its_sigma_window_adds_nothing(self):
        entries, adapter = self.adapter(count=2, windows=[(1.0, 0.0), (0.4, 0.0)])
        x = torch.randn(ROWS, WIDTH)
        out = torch.randn(ROWS, OUT)
        want = expected(out.clone(), x, entries[:1])
        result, _ = self.run_update(x, out, adapter, sigma=0.9)
        self.assertTrue(torch.allclose(result, want, atol=1e-5))

    def test_a_layer_that_fits_runs_the_two_products_once_each_as_before(self):
        entries, adapter = self.adapter()
        x = torch.randn(4, WIDTH)  # 4 * OUT elements: under the limit
        out = torch.randn(4, OUT)
        want = expected(out.clone(), x, entries)
        result, spy = self.run_update(x, out, adapter)
        self.assertEqual(spy.calls, 2)
        self.assertTrue(torch.allclose(result, want, atol=1e-6))

    def test_an_output_that_cannot_be_written_in_pieces_is_still_updated(self):
        entries, adapter = self.adapter()
        x = torch.randn(2, ROWS, WIDTH)
        out = torch.randn(2, OUT, ROWS).transpose(1, 2)  # not contiguous: no flat view of it exists
        with self.assertRaises(RuntimeError):
            out.view(-1, OUT)
        want = expected(out.clone(), x, entries)
        result, _ = self.run_update(x, out, adapter)
        self.assertIs(result, out)
        self.assertTrue(torch.allclose(result, want, atol=1e-5))

    def test_the_real_limit_is_not_reached_by_a_small_layer(self):
        entries, adapter = self.adapter()
        x = torch.randn(ROWS, WIDTH)
        out = torch.randn(ROWS, OUT)
        with Spy() as spy:
            adapter.add_to(out, x, None)
        self.assertEqual(spy.calls, 2)


class _Mlp(torch.nn.Module if torch is not None else object):
    """The shape of ComfyUI's MLP: fc1 to twice the inner width, SwiGLU, fc2 back."""

    def __init__(self, width=WIDTH, inner=10, dtype=None):
        super().__init__()
        self.fc1 = torch.nn.Linear(width, 2 * inner, bias=False, dtype=dtype)
        self.fc2 = torch.nn.Linear(inner, width, bias=False, dtype=dtype)


@unittest.skipIf(torch is None, "needs torch and ComfyUI")
class Fc2HookMemoryTest(unittest.TestCase):
    """The fc2 LoRA reads swiglu(fc1(x)). Made as two new tensors for every token, that ran out of GPU memory on base
    Ref2VA, whose MLPs are not row-chunked; it is now written over fc1's result, which nothing reads afterwards."""

    def hook(self, dtype=None, seed=3):
        dtype = dtype or torch.float32
        torch.manual_seed(seed)
        mlp = _Mlp(dtype=dtype)
        up, down = torch.randn(WIDTH, RANK, dtype=dtype), torch.randn(RANK, 10, dtype=dtype)
        adapter = h3lora.StackedLoRA("diffusion_model.blocks.0.mlp.fc2.weight", [(up, down, 0.75)])
        return mlp, (up, down), h3lora.MlpFc2Hook(mlp, adapter)

    def before(self, mlp, lora, x):
        """What the hook returned before: the same products, with swiglu made as new tensors."""
        up, down = lora
        h = mlp.fc1(x)
        out = mlp.fc2(h3lora._swiglu(h))
        return out + 0.75 * (h3lora._swiglu(h) @ down.T @ up.T)

    def test_the_output_is_the_same_as_before(self):
        for dtype in (torch.float32, torch.bfloat16):
            mlp, lora, hook = self.hook(dtype)
            x = torch.randn(ROWS, WIDTH, dtype=dtype)
            with torch.no_grad():
                got = hook._inner(x)
                with mock.patch.object(h3lora, "_swiglu_in_place", h3lora._swiglu):  # the hook as it was
                    want = hook._inner(x)
            self.assertTrue(torch.equal(got, want), dtype)
        self.assertTrue(torch.allclose(hook._inner(x).float(), self.before(mlp, lora, x).float(), atol=5e-2))

    def test_swiglu_is_written_over_fc1s_result_and_not_made_anew(self):
        mlp, _, hook = self.hook()
        x = torch.randn(ROWS, WIDTH)
        with torch.no_grad():
            h = mlp.fc1(x)
            want = h3lora._swiglu(h)
            given = h.clone()
            with mock.patch.object(mlp.fc1, "forward", lambda _x: given):
                hook._inner(x)
        self.assertTrue(torch.equal(given.chunk(2, dim=-1)[0], want))

    def test_in_place_has_the_same_values_to_the_last_digit(self):
        torch.manual_seed(5)
        for dtype in (torch.float32, torch.bfloat16):
            h = torch.randn(ROWS, 20, dtype=dtype)
            self.assertTrue(torch.equal(h3lora._swiglu_in_place(h.clone()), h3lora._swiglu(h)), dtype)

    def test_a_result_kept_for_a_backward_pass_is_left_alone(self):
        mlp, lora, hook = self.hook()
        x = torch.randn(ROWS, WIDTH)
        out = hook._inner(x)  # autograd on: fc1's result is needed for the gradient
        self.assertTrue(torch.allclose(out, self.before(mlp, lora, x), atol=1e-5))
        out.sum().backward()
        self.assertIsNotNone(mlp.fc1.weight.grad)


if __name__ == "__main__":
    unittest.main()
