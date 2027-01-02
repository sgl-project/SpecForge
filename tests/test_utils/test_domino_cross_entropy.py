import subprocess
import sys
import unittest

import torch
import torch.nn.functional as F

from specforge.losses.domino import domino_weighted_cross_entropy


def _reference(base, correction, targets, weights, block_size, suffix_start):
    """Materialize corrected logits and accumulate cross-entropy in FP32."""
    num_blocks = base.shape[0] // block_size
    base_3d = base.reshape(num_blocks, block_size, -1)
    suffix_size = block_size - suffix_start
    final = torch.cat(
        (
            base_3d[:, :suffix_start],
            base_3d[:, suffix_start:] + correction.reshape(num_blocks, suffix_size, -1),
        ),
        dim=1,
    ).reshape_as(base)
    final_loss_sum = (
        F.cross_entropy(final.float(), targets, reduction="none") * weights
    ).sum()
    base_loss_sum = (
        F.cross_entropy(base.float(), targets, reduction="none") * weights
    ).sum()
    return (
        final_loss_sum,
        base_loss_sum,
        final.argmax(dim=-1),
        base.argmax(dim=-1),
    )


class DominoCrossEntropyTest(unittest.TestCase):
    def _compare(
        self,
        device,
        *,
        block_size=4,
        suffix_start=1,
        num_blocks=3,
        vocab_size=19,
        dtype=torch.float32,
    ):
        torch.manual_seed(7)
        rows = num_blocks * block_size
        correction_rows = num_blocks * (block_size - suffix_start)
        targets = torch.randint(vocab_size, (rows,), device=device)
        weights = torch.rand(rows, device=device)
        weights[::5] = 0

        actual_base = torch.randn(
            rows,
            vocab_size,
            device=device,
            dtype=dtype,
            requires_grad=True,
        )
        actual_correction = torch.randn(
            correction_rows,
            vocab_size,
            device=device,
            dtype=dtype,
            requires_grad=True,
        )
        expected_base = actual_base.detach().clone().requires_grad_(True)
        expected_correction = actual_correction.detach().clone().requires_grad_(True)

        actual = domino_weighted_cross_entropy(
            actual_base,
            actual_correction,
            targets,
            weights,
            block_size,
            suffix_start,
            use_fused=device.type in ("cuda", "npu"),
        )
        expected = _reference(
            expected_base,
            expected_correction,
            targets,
            weights,
            block_size,
            suffix_start,
        )
        rtol, atol = (1e-2, 5e-3) if dtype == torch.bfloat16 else (1e-4, 1e-4)
        torch.testing.assert_close(actual[0], expected[0], rtol=rtol, atol=atol)
        torch.testing.assert_close(actual[1], expected[1], rtol=rtol, atol=atol)
        torch.testing.assert_close(actual[2], expected[2])
        torch.testing.assert_close(actual[3], expected[3])

        (0.7 * actual[0] + 0.3 * actual[1]).backward()
        (0.7 * expected[0] + 0.3 * expected[1]).backward()
        torch.testing.assert_close(
            actual_base.grad, expected_base.grad, rtol=rtol, atol=atol
        )
        torch.testing.assert_close(
            actual_correction.grad,
            expected_correction.grad,
            rtol=rtol,
            atol=atol,
        )

    def test_cpu_fallback_matches_pytorch(self):
        self._compare(torch.device("cpu"))

    def test_cpu_fallback_does_not_import_triton(self):
        script = """
import builtins
import torch

real_import = builtins.__import__

def guarded_import(name, *args, **kwargs):
    if name == "triton" or name.startswith("triton."):
        raise AssertionError("CPU fallback imported Triton")
    return real_import(name, *args, **kwargs)

builtins.__import__ = guarded_import
from specforge.losses.domino import domino_weighted_cross_entropy

domino_weighted_cross_entropy(
    torch.randn(4, 8),
    torch.randn(3, 8),
    torch.zeros(4, dtype=torch.long),
    torch.ones(4),
    block_size=4,
    suffix_start=1,
    use_fused=False,
)
"""
        subprocess.run([sys.executable, "-c", script], check=True)

    def test_invalid_correction_shape_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "correction logits"):
            domino_weighted_cross_entropy(
                torch.randn(4, 8),
                torch.randn(4, 8),
                torch.zeros(4, dtype=torch.long),
                torch.ones(4),
                block_size=4,
                suffix_start=1,
                use_fused=False,
            )

    def test_non_integer_targets_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "torch.long"):
            domino_weighted_cross_entropy(
                torch.randn(4, 8),
                torch.randn(3, 8),
                torch.zeros(4),
                torch.ones(4),
                block_size=4,
                suffix_start=1,
                use_fused=False,
            )

    def test_cpu_fallback_handles_empty_rows(self):
        base = torch.empty(0, 8, requires_grad=True)
        correction = torch.empty(0, 8, requires_grad=True)
        final_loss, base_loss, final_pred, base_pred = domino_weighted_cross_entropy(
            base,
            correction,
            torch.empty(0, dtype=torch.long),
            torch.empty(0),
            block_size=4,
            suffix_start=1,
            use_fused=False,
        )
        self.assertEqual(final_loss.item(), 0.0)
        self.assertEqual(base_loss.item(), 0.0)
        self.assertEqual(final_pred.shape, (0,))
        self.assertEqual(base_pred.shape, (0,))
        (final_loss + base_loss).backward()
        self.assertEqual(base.grad.shape, (0, 8))
        self.assertEqual(correction.grad.shape, (0, 8))

    def test_fused_path_requires_cuda_or_npu(self):
        with self.assertRaisesRegex(ValueError, "requires CUDA or NPU"):
            domino_weighted_cross_entropy(
                torch.randn(4, 8),
                torch.randn(3, 8),
                torch.zeros(4, dtype=torch.long),
                torch.ones(4),
                block_size=4,
                suffix_start=1,
                use_fused=True,
            )

    def test_launch_domino_rows_npu_chunking(self):
        import types
        from unittest.mock import patch

        import specforge.losses as losses_pkg

        fake_triton = types.ModuleType("triton")
        fake_triton.jit = lambda fn: fn
        fake_triton.next_power_of_2 = lambda n: (
            1 << (n - 1).bit_length() if n > 1 else 1
        )
        fake_tl = types.ModuleType("triton.language")
        fake_tl.constexpr = object
        sentinel = object()
        had_attr = getattr(losses_pkg, "_domino_triton", sentinel)
        try:
            with patch.dict(
                sys.modules,
                {"triton": fake_triton, "triton.language": fake_tl},
            ):
                sys.modules.pop("specforge.losses._domino_triton", None)
                from specforge.losses import _domino_triton

                calls = []

                class _FakeKernel:
                    def __getitem__(self, grid):
                        def _launch(*args, **kwargs):
                            calls.append((grid, kwargs["row_start"]))

                        return _launch

                npu = types.SimpleNamespace(type="npu")
                cuda = types.SimpleNamespace(type="cuda")
                _domino_triton._launch_domino_rows(_FakeKernel(), 0, npu)
                self.assertEqual(calls, [])

                _domino_triton._launch_domino_rows(_FakeKernel(), 65535, npu)
                self.assertEqual(calls, [((65535,), 0)])

                calls.clear()
                _domino_triton._launch_domino_rows(_FakeKernel(), 65536, npu)
                self.assertEqual(
                    calls,
                    [
                        ((_domino_triton._NPU_ROW_CHUNK,), 0),
                        (
                            (65536 - _domino_triton._NPU_ROW_CHUNK,),
                            _domino_triton._NPU_ROW_CHUNK,
                        ),
                    ],
                )

                calls.clear()
                _domino_triton._launch_domino_rows(_FakeKernel(), 70000, cuda)
                self.assertEqual(calls, [((70000,), 0)])
        finally:
            if had_attr is sentinel:
                if hasattr(losses_pkg, "_domino_triton"):
                    delattr(losses_pkg, "_domino_triton")
            else:
                losses_pkg._domino_triton = had_attr

    @unittest.skipUnless(torch.cuda.is_available(), "Triton loss requires CUDA")
    def test_fused_path_rejects_unsupported_logit_dtype(self):
        with self.assertRaisesRegex(ValueError, "FP16, BF16, or FP32"):
            domino_weighted_cross_entropy(
                torch.randn(4, 8, device="cuda", dtype=torch.float64),
                torch.randn(3, 8, device="cuda", dtype=torch.float64),
                torch.zeros(4, device="cuda", dtype=torch.long),
                torch.ones(4, device="cuda"),
                block_size=4,
                suffix_start=1,
                use_fused=True,
            )

    @unittest.skipUnless(torch.cuda.is_available(), "Triton loss requires CUDA")
    def test_triton_matches_pytorch(self):
        device = torch.device("cuda")
        self._compare(device)
        self._compare(
            device,
            block_size=4,
            suffix_start=0,
            num_blocks=2,
            vocab_size=2053,
        )
        self._compare(
            device,
            block_size=4,
            suffix_start=3,
            num_blocks=2,
            vocab_size=2053,
        )

        # Both reductions must preserve PyTorch's leftmost tie break.
        base = torch.zeros(8, 2053, device=device)
        correction = torch.zeros(6, 2053, device=device)
        targets = torch.arange(8, device=device)
        weights = torch.ones(8, device=device)
        actual = domino_weighted_cross_entropy(
            base,
            correction,
            targets,
            weights,
            block_size=4,
            suffix_start=1,
            use_fused=True,
        )
        torch.testing.assert_close(actual[2], torch.zeros_like(actual[2]))
        torch.testing.assert_close(actual[3], torch.zeros_like(actual[3]))

        # Leading all-(-inf) tiles must stay NaN-free under the scalar safe_max guard.
        base_inf = torch.randn(8, 5003, device=device, requires_grad=True)
        corr_inf = torch.randn(6, 5003, device=device, requires_grad=True)
        with torch.no_grad():
            base_inf[:, :4096] = float("-inf")
            corr_inf[:, :4096] = 0.0
        ref_base_inf = base_inf.detach().clone().requires_grad_(True)
        ref_corr_inf = corr_inf.detach().clone().requires_grad_(True)
        tgt_inf = torch.randint(4096, 5003, (8,), device=device)
        w_inf = torch.ones(8, device=device)
        w_inf[2] = 0.0
        out_inf = domino_weighted_cross_entropy(
            base_inf, corr_inf, tgt_inf, w_inf, 4, 1, use_fused=True
        )
        ref_inf = domino_weighted_cross_entropy(
            ref_base_inf, ref_corr_inf, tgt_inf, w_inf, 4, 1, use_fused=False
        )
        torch.testing.assert_close(out_inf[0], ref_inf[0], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(out_inf[1], ref_inf[1], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(out_inf[2], ref_inf[2])
        torch.testing.assert_close(out_inf[3], ref_inf[3])
        (0.7 * out_inf[0] + 0.3 * out_inf[1]).backward()
        (0.7 * ref_inf[0] + 0.3 * ref_inf[1]).backward()
        self.assertTrue(torch.isfinite(base_inf.grad).all())
        self.assertTrue(torch.isfinite(corr_inf.grad).all())
        torch.testing.assert_close(
            base_inf.grad, ref_base_inf.grad, rtol=1e-4, atol=1e-4
        )
        torch.testing.assert_close(
            corr_inf.grad, ref_corr_inf.grad, rtol=1e-4, atol=1e-4
        )
        self.assertTrue((base_inf.grad[:, :4096] == 0).all())
        self.assertTrue((corr_inf.grad[:, :4096] == 0).all())

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "Triton BF16 loss requires a BF16 CUDA device",
    )
    def test_triton_bfloat16_matches_float32_reference(self):
        self._compare(
            torch.device("cuda"),
            dtype=torch.bfloat16,
            block_size=16,
            suffix_start=2,
            num_blocks=2,
            vocab_size=5003,
        )


if __name__ == "__main__":
    unittest.main()
