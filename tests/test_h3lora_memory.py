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


if __name__ == "__main__":
    unittest.main()
