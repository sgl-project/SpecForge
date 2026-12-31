"""FlashAttention padding, position contracts, and real CUDA/NPU kernel parity."""

import sys
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch

from specforge.modeling.draft.layers.attention.backends import (
    AttentionPreparationScope,
    PaddingMask,
)
from specforge.modeling.draft.layers.attention.backends import flash as flash_mod
from specforge.modeling.draft.layers.attention.backends import resolve_attention_backend
from specforge.modeling.draft.layers.attention.masks import AttentionLayout


def _has_npu() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


def make_layout(device):
    qvalid = torch.tensor(
        [[False, True, True, True], [True, True, False, False]], device=device
    )
    kvalid = torch.tensor(
        [
            [False, True, True, True, True, True],
            [True, True, True, False, False, False],
        ],
        device=device,
    )
    return AttentionLayout(
        query_positions=torch.tensor([[0, 12, 13, 14], [21, 22, 0, 0]], device=device),
        key_positions=torch.tensor(
            [[0, 10, 11, 12, 13, 14], [20, 21, 22, 0, 0, 0]], device=device
        ),
        visibility=PaddingMask(qvalid, kvalid),
        active_queries=qvalid,
    )


def prepare_causal_flash(layout):
    with AttentionPreparationScope() as scope:
        return scope.prepare(
            resolve_attention_backend("fa"),
            layout,
            batch_size=2,
            num_heads=4,
            is_causal=True,
            sliding_window=None,
        )


def make_inputs(layout, dtype, *, device="cuda"):
    return [
        torch.randn(2, heads, length, 32, device=device, dtype=dtype).requires_grad_()
        for heads, length in (
            (4, layout.query_positions.shape[1]),
            (2, layout.key_positions.shape[1]),
            (2, layout.key_positions.shape[1]),
        )
    ]


class FlashAttentionTest(unittest.TestCase):
    def test_preparation_and_rejected_layouts(self):
        backend = resolve_attention_backend("fa")
        layout = make_layout("cpu")
        with AttentionPreparationScope() as scope:

            def prepare(value):
                return scope.prepare(
                    backend,
                    value,
                    batch_size=2,
                    num_heads=4,
                    is_causal=True,
                    sliding_window=3,
                )

            with patch.object(
                torch.Tensor,
                "tolist",
                side_effect=AssertionError("non-NPU prepare must not call tolist()"),
            ):
                prepared = prepare(layout)
            self.assertIs(prepared, prepare(layout))
            self.assertEqual(prepared.mask.cu_query.tolist(), [0, 3, 5])
            self.assertEqual(prepared.mask.cu_key.tolist(), [0, 5, 8])
            self.assertEqual(prepared.mask.actual_seq_qlen, ())
            self.assertEqual(prepared.mask.actual_seq_kvlen, ())
            self.assertIsNone(prepared.mask.npu_query_indices)
            with self.assertRaisesRegex(ValueError, "aligned"):
                prepare(replace(layout, query_positions=layout.query_positions + 1))
            with self.assertRaisesRegex(ValueError, "PaddingMask"):
                prepare(replace(layout, visibility=lambda b, h, q, k: q >= k))
            positions = layout.query_positions.clone()
            positions[0, 2] += 1
            with self.assertRaisesRegex(ValueError, "consecutive"):
                prepare(replace(layout, query_positions=positions))

    def test_window_wider_than_positions_does_not_bind(self):
        layout = make_layout("cpu")
        with AttentionPreparationScope() as scope:
            wide, unbounded = [
                scope.prepare(
                    resolve_attention_backend("fa"),
                    layout,
                    batch_size=2,
                    num_heads=4,
                    is_causal=True,
                    sliding_window=window,
                )
                for window in (torch.iinfo(torch.int64).max + 1, None)
            ]
        self.assertEqual(wide.mask.window, unbounded.mask.window)
        self.assertTrue(torch.equal(wide.active_queries, unbounded.active_queries))

    def test_npu_sparse_config_and_lse_extraction(self):
        layout = make_layout("cpu")
        backend = resolve_attention_backend("fa")
        fake_mask = torch.ones(2048, 2048, dtype=torch.bool).triu_(1)
        cases = (
            (
                False,
                None,
                0,
                False,
                flash_mod._NPU_UNBOUNDED_TOKENS,
                flash_mod._NPU_UNBOUNDED_TOKENS,
            ),
            (True, None, 3, True, flash_mod._NPU_UNBOUNDED_TOKENS, 0),
            (True, 3, 4, True, 2, 0),
            (False, 3, 4, True, 2, 2),
            (True, 1, 4, True, 0, 0),
            (False, 1, 4, True, 0, 0),
        )
        with patch.object(flash_mod, "_npu_compressed_mask", return_value=fake_mask):
            for is_causal, window, exp_mode, exp_has_mask, exp_pre, exp_next in cases:
                with self.subTest(is_causal=is_causal, window=window):
                    with AttentionPreparationScope() as scope:
                        prepared = scope.prepare(
                            backend,
                            layout,
                            batch_size=2,
                            num_heads=4,
                            is_causal=is_causal,
                            sliding_window=window,
                        )
                    mode, mask_t, pre, nxt = flash_mod._npu_sparse_config(
                        prepared.mask, torch.device("cpu")
                    )
                    self.assertEqual(mode, exp_mode)
                    self.assertEqual(mask_t is not None, exp_has_mask)
                    self.assertEqual(pre, exp_pre)
                    self.assertEqual(nxt, exp_next)

            # Very large sliding window (> INT32_MAX) is clamped cleanly.
            huge_mask = replace(
                prepare_causal_flash(layout).mask,
                window=(1 << 40, 1 << 40),
            )
            mode, _, pre, nxt = flash_mod._npu_sparse_config(
                huge_mask, torch.device("cpu")
            )
            self.assertEqual(
                (mode, pre, nxt),
                (4, flash_mod._NPU_UNBOUNDED_TOKENS, flash_mod._NPU_UNBOUNDED_TOKENS),
            )

        # Verify TND [T, N, 8] -> [N, T] FP32 LSE conversion and zero-sum -inf guard.
        smax = (
            torch.tensor([[2.0, -1.0], [0.5, 3.0], [1.0, 0.0]])
            .unsqueeze(-1)
            .expand(3, 2, 8)
        )
        ssum = (
            torch.tensor([[1.0, 2.0], [0.0, 4.0], [3.0, 0.0]])
            .unsqueeze(-1)
            .expand(3, 2, 8)
        )
        lse = flash_mod._extract_npu_lse(
            smax, ssum, total_q=3, heads=2, softmax_layout="TND"
        )
        self.assertEqual(lse.shape, (2, 3))
        self.assertEqual(lse.dtype, torch.float32)
        expected = torch.tensor(
            [
                [2.0, -torch.inf, 1.0 + torch.log(torch.tensor(3.0)).item()],
                [
                    -1.0 + torch.log(torch.tensor(2.0)).item(),
                    3.0 + torch.log(torch.tensor(4.0)).item(),
                    -torch.inf,
                ],
            ],
            dtype=torch.float32,
        )
        torch.testing.assert_close(lse, expected)

        # Disambiguate total_q == heads strictly via softmax_layout (TND vs NTD).
        base = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        smax_tnd = base.unsqueeze(-1).expand(4, 4, 8).contiguous()
        ssum_ones = torch.ones(4, 4, 8, dtype=torch.float32)
        lse_tnd = flash_mod._extract_npu_lse(
            smax_tnd, ssum_ones, total_q=4, heads=4, softmax_layout="TND"
        )
        torch.testing.assert_close(lse_tnd, base.transpose(0, 1))
        lse_ntd = flash_mod._extract_npu_lse(
            smax_tnd, ssum_ones, total_q=4, heads=4, softmax_layout=""
        )
        torch.testing.assert_close(lse_ntd, base)

    def test_validate_rejects_invalid_dropout_and_mask_avoids_inference_mode(self):
        backend = resolve_attention_backend("fa")
        for bad_dropout in (-0.1, 1.0, 1.5, float("nan"), float("inf")):
            with self.subTest(dropout_p=bad_dropout):
                with self.assertRaisesRegex(ValueError, "dropout_p"):
                    backend.validate(
                        head_dim=64, value_head_dim=64, dropout_p=bad_dropout
                    )
        flash_mod._npu_compressed_mask.cache_clear()
        with torch.inference_mode():
            cached = flash_mod._npu_compressed_mask(torch.device("cpu"))
        self.assertFalse(cached.is_inference())
        self.assertEqual(cached.shape, (2048, 2048))
        flash_mod._npu_compressed_mask.cache_clear()

    def test_npu_missing_torch_npu_raises_import_error(self):
        layout = make_layout("cpu")
        backend = resolve_attention_backend("fa")
        prepared = prepare_causal_flash(layout)
        q = torch.randn(5, 4, 32, dtype=torch.bfloat16)
        k = torch.randn(8, 2, 32, dtype=torch.bfloat16)
        v = torch.randn(8, 2, 32, dtype=torch.bfloat16)
        with patch.dict(sys.modules, {"torch_npu": None}):
            with self.assertRaisesRegex(ImportError, "torch_npu"):
                backend._attend_npu(
                    q,
                    k,
                    v,
                    mask=prepared.mask,
                    heads=4,
                    scale=32**-0.5,
                    dropout_p=0.0,
                    training=False,
                    return_lse=False,
                )

    def test_npu_dispatch_and_lse_grad_rejection_on_cpu_mock(self):
        layout = make_layout("cpu")
        reversed_layout = replace(
            layout,
            query_positions=layout.key_positions,
            key_positions=layout.query_positions,
            visibility=PaddingMask(
                layout.visibility.key_valid, layout.visibility.query_valid
            ),
            active_queries=layout.visibility.key_valid,
        )
        backend = resolve_attention_backend("fa")
        with patch.object(flash_mod, "_is_npu_tensor", return_value=True):
            prepared = prepare_causal_flash(layout)
            prepared_rev = prepare_causal_flash(reversed_layout)
        self.assertEqual(prepared.mask.actual_seq_qlen, (3, 5))
        self.assertEqual(prepared.mask.actual_seq_kvlen, (5, 8))
        q = torch.randn(5, 4, 32, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(8, 2, 32, dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(8, 2, 32, dtype=torch.bfloat16, requires_grad=True)
        captured = {}

        def fake_fusion(q_in, k_in, v_in, **kwargs):
            captured.clear()
            captured.update(kwargs)
            smax = torch.ones(q_in.shape[0], kwargs["head_num"], 8, dtype=torch.float32)
            ssum = torch.full_like(smax, 2.0)
            return q_in * 0.5, smax, ssum

        fake_npu = SimpleNamespace(npu_fusion_attention=fake_fusion)
        fake_mask = torch.ones(2048, 2048, dtype=torch.bool).triu_(1)
        with (
            patch.dict(sys.modules, {"torch_npu": fake_npu}),
            patch.object(flash_mod, "_npu_compressed_mask", return_value=fake_mask),
        ):
            out, lse = backend._attend_npu(
                q,
                k,
                v,
                mask=prepared.mask,
                heads=4,
                scale=32**-0.5,
                dropout_p=0.25,
                training=True,
                return_lse=True,
            )
            self.assertEqual(captured["input_layout"], "TND")
            self.assertEqual(captured["softmax_layout"], "TND")
            self.assertEqual(captured["head_num"], 4)
            self.assertEqual(captured["sparse_mode"], 3)
            self.assertEqual(captured["actual_seq_qlen"], [3, 5])
            self.assertEqual(captured["actual_seq_kvlen"], [5, 8])
            self.assertAlmostEqual(captured["keep_prob"], 0.75)
            self.assertEqual(out.shape, q.shape)
            self.assertEqual(lse.shape, (4, 5))

            # Q > K reversed causal unpads only active queries so Sq_active <= Skv.
            self.assertEqual(prepared_rev.mask.actual_seq_qlen, (3, 5))
            self.assertEqual(prepared_rev.mask.actual_seq_kvlen, (3, 5))
            self.assertEqual(prepared_rev.mask.npu_query_indices.numel(), 5)
            backend._attend_npu(
                q,
                k[:5],
                v[:5],
                mask=prepared_rev.mask,
                heads=4,
                scale=32**-0.5,
                dropout_p=0.0,
                training=False,
                return_lse=False,
            )
            self.assertEqual(captured["actual_seq_qlen"], [3, 5])
            self.assertEqual(captured["actual_seq_kvlen"], [3, 5])

            # sliding_window=1 uses the closed-form single-token path (matches eager).
            torch.manual_seed(11)
            for cur_layout in (layout, reversed_layout):
                for is_causal in (False, True):
                    with (
                        patch.object(flash_mod, "_is_npu_tensor", return_value=True),
                        AttentionPreparationScope() as scope,
                    ):
                        prep_e = scope.prepare(
                            resolve_attention_backend("eager"),
                            cur_layout,
                            batch_size=2,
                            num_heads=4,
                            is_causal=is_causal,
                            sliding_window=1,
                        )
                        prep_f = scope.prepare(
                            backend,
                            cur_layout,
                            batch_size=2,
                            num_heads=4,
                            is_causal=is_causal,
                            sliding_window=1,
                        )
                    q_w1 = torch.randn(
                        2,
                        4,
                        cur_layout.query_positions.shape[1],
                        32,
                        requires_grad=True,
                    )
                    k_w1 = torch.randn(
                        2, 2, cur_layout.key_positions.shape[1], 32, requires_grad=True
                    )
                    v_w1 = torch.randn(
                        2, 2, cur_layout.key_positions.shape[1], 32, requires_grad=True
                    )
                    qe, ke, ve = [
                        t.detach().clone().requires_grad_() for t in (q_w1, k_w1, v_w1)
                    ]
                    res_e = prep_e.attend(
                        qe,
                        ke,
                        ve,
                        scale=32**-0.5,
                        dropout_p=0.0,
                        training=True,
                        return_lse=True,
                    )
                    out_e = res_e.mask_output(res_e.output.transpose(1, 2).flatten(2))
                    grad_w1 = torch.randn_like(out_e)
                    (out_e * grad_w1).sum().backward()

                    qi = prep_f.mask.npu_query_indices
                    ki = prep_f.mask.key_indices
                    out_u, lse_u = backend._attend_npu(
                        q_w1.transpose(1, 2).flatten(0, 1)[qi],
                        k_w1.transpose(1, 2).flatten(0, 1)[ki],
                        v_w1.transpose(1, 2).flatten(0, 1)[ki],
                        mask=prep_f.mask,
                        heads=4,
                        scale=32**-0.5,
                        dropout_p=0.0,
                        training=True,
                        return_lse=True,
                    )
                    b, h, qlen, d = q_w1.shape
                    pad_out = out_u.new_zeros(b * qlen, h, d).index_copy(0, qi, out_u)
                    pad_out = pad_out.view(b, qlen, h * d)
                    pad_lse = lse_u.new_full((h, b * qlen), -torch.inf).index_copy(
                        1, qi, lse_u
                    )
                    pad_lse = pad_lse.view(h, b, qlen).transpose(0, 1)
                    (pad_out * grad_w1).sum().backward()
                    torch.testing.assert_close(pad_out, out_e)
                    torch.testing.assert_close(pad_lse, res_e.lse)
                    torch.testing.assert_close(q_w1.grad, qe.grad)
                    torch.testing.assert_close(k_w1.grad, ke.grad)
                    torch.testing.assert_close(v_w1.grad, ve.grad)

            # Large FP16 (>65,504 elements) W=1 must not overflow sum() * 0 to NaN.
            q_fp16 = torch.ones((256, 4, 128), dtype=torch.float16, requires_grad=True)
            k_fp16 = torch.ones((256, 2, 128), dtype=torch.float16, requires_grad=True)
            v_fp16 = torch.ones((256, 2, 128), dtype=torch.float16, requires_grad=True)
            out_fp16, lse_fp16 = flash_mod._attend_npu_single_token_window(
                q_fp16,
                k_fp16,
                v_fp16,
                actual_seq_qlen=[256],
                actual_seq_kvlen=[256],
                heads=4,
                scale=128**-0.5,
                dropout_p=0.0,
                training=True,
                return_lse=True,
            )
            self.assertTrue(torch.isfinite(out_fp16).all())
            self.assertTrue(torch.isfinite(lse_fp16).all())
            out_fp16.float().sum().backward()
            self.assertTrue(torch.equal(q_fp16.grad, torch.zeros_like(q_fp16)))
            self.assertTrue(torch.equal(k_fp16.grad, torch.zeros_like(k_fp16)))
            self.assertTrue(torch.equal(v_fp16.grad, torch.full_like(v_fp16, 2.0)))

            # Fallback for older torch_npu without softmax_layout kwarg unpacks NTD.
            def legacy_fusion(q_in, k_in, v_in, **kwargs):
                if "softmax_layout" in kwargs:
                    raise TypeError("unexpected keyword argument 'softmax_layout'")
                vals = (
                    torch.arange(
                        kwargs["head_num"] * q_in.shape[0], dtype=torch.float32
                    )
                    .reshape(kwargs["head_num"], q_in.shape[0], 1)
                    .expand(-1, -1, 8)
                    .reshape(q_in.shape[0], kwargs["head_num"], 8)
                    .contiguous()
                )
                return q_in, vals, torch.ones_like(vals)

            fake_npu.npu_fusion_attention = legacy_fusion
            _, legacy_lse = backend._attend_npu(
                q,
                k,
                v,
                mask=prepared.mask,
                heads=4,
                scale=32**-0.5,
                dropout_p=0.0,
                training=False,
                return_lse=True,
            )
            torch.testing.assert_close(
                legacy_lse,
                torch.arange(20, dtype=torch.float32).reshape(4, 5),
            )

        wrapped_lse = flash_mod._RejectLSEGradient.apply(lse, q, k, v)
        out.float().sum().backward(retain_graph=True)
        with self.assertRaisesRegex(NotImplementedError, "LSE"):
            wrapped_lse.sum().backward()
        with torch.no_grad():
            self.assertFalse(
                flash_mod._RejectLSEGradient.apply(lse, q, k, v).requires_grad
            )

    @unittest.skipUnless(_has_npu(), "Ascend NPU is required")
    def test_npu_autocast_casts_promoted_inputs(self):
        """Weighted QK norm hands FP32 inputs to FlashAttention under NPU autocast."""
        torch.manual_seed(5)
        prepared = prepare_causal_flash(make_layout("npu"))
        values = make_inputs(prepared.layout, torch.float32, device="npu")
        with torch.autocast("npu", dtype=torch.bfloat16):
            promoted = prepared.attend(
                *values, scale=32**-0.5, dropout_p=0, training=True
            )
        explicit = prepared.attend(
            *(t.detach().bfloat16() for t in values),
            scale=32**-0.5,
            dropout_p=0,
            training=True,
        )
        self.assertEqual(promoted.output.dtype, torch.bfloat16)
        torch.testing.assert_close(promoted.output, explicit.output, rtol=0, atol=0)
        promoted.output.float().sum().backward()
        for tensor in values:
            self.assertEqual(tensor.grad.dtype, torch.float32)
            self.assertTrue(torch.isfinite(tensor.grad).all())

    @unittest.skipUnless(_has_npu(), "Ascend NPU is required")
    def test_npu_loss_through_lse_fails_loudly(self):
        """npu_fusion_attention does not backprop through LSE; fail loudly."""
        torch.manual_seed(6)
        prepared = prepare_causal_flash(make_layout("npu"))
        values = make_inputs(prepared.layout, torch.bfloat16, device="npu")
        result = prepared.attend(
            *values, scale=32**-0.5, dropout_p=0, training=True, return_lse=True
        )
        result.output.float().sum().backward(retain_graph=True)
        with self.assertRaisesRegex(NotImplementedError, "LSE"):
            torch.where(result.lse.isfinite(), result.lse, 0).sum().backward()

    @unittest.skipUnless(_has_npu(), "Ascend NPU is required")
    def test_npu_output_lse_and_gradients(self):
        import torch_npu

        self.assertTrue(callable(torch_npu.npu_fusion_attention))
        torch.manual_seed(3)
        layout = make_layout("npu")
        reversed_layout = replace(
            layout,
            query_positions=layout.key_positions,
            key_positions=layout.query_positions,
            visibility=PaddingMask(
                layout.visibility.key_valid, layout.visibility.query_valid
            ),
            active_queries=layout.visibility.key_valid,
        )
        for current in (layout, reversed_layout):
            self.check_parity(current, device="npu")

    @unittest.skipUnless(_has_npu(), "Ascend NPU is required")
    def test_npu_long_sequence_random_grad_parity(self):
        """Verify >2048 compressed-mask boundary with O(1) random upstream grads."""
        torch.manual_seed(17)
        self.check_long_sequence_parity(device="npu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_autocast_casts_promoted_inputs(self):
        """Weighted QK norm hands FP32 inputs to FA2 under autocast; cast, don't reject."""
        torch.manual_seed(5)
        prepared = prepare_causal_flash(make_layout("cuda"))
        values = make_inputs(prepared.layout, torch.float32)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            promoted = prepared.attend(
                *values, scale=32**-0.5, dropout_p=0, training=True
            )
        explicit = prepared.attend(
            *(t.detach().bfloat16() for t in values),
            scale=32**-0.5,
            dropout_p=0,
            training=True,
        )
        self.assertEqual(promoted.output.dtype, torch.bfloat16)
        torch.testing.assert_close(promoted.output, explicit.output, rtol=0, atol=0)
        promoted.output.float().sum().backward()
        for tensor in values:
            self.assertEqual(tensor.grad.dtype, torch.float32)
            self.assertTrue(torch.isfinite(tensor.grad).all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_loss_through_lse_fails_loudly(self):
        """flash_attn drops the LSE gradient, so a loss through LSE must not train."""
        torch.manual_seed(6)
        prepared = prepare_causal_flash(make_layout("cuda"))
        values = make_inputs(prepared.layout, torch.bfloat16)
        result = prepared.attend(
            *values, scale=32**-0.5, dropout_p=0, training=True, return_lse=True
        )
        result.output.float().sum().backward(retain_graph=True)
        with self.assertRaisesRegex(NotImplementedError, "LSE"):
            torch.where(result.lse.isfinite(), result.lse, 0).sum().backward()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_output_lse_and_gradients(self):
        # Import failures on a CUDA test runner must not silently skip the backend.
        import flash_attn

        self.assertTrue(callable(flash_attn.flash_attn_varlen_func))
        torch.manual_seed(3)
        layout = make_layout("cuda")
        reversed_layout = replace(
            layout,
            query_positions=layout.key_positions,
            key_positions=layout.query_positions,
            visibility=PaddingMask(
                layout.visibility.key_valid, layout.visibility.query_valid
            ),
            active_queries=layout.visibility.key_valid,
        )
        for layout in (layout, reversed_layout):
            self.check_parity(layout)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_long_sequence_random_grad_parity(self):
        torch.manual_seed(17)
        self.check_long_sequence_parity(device="cuda")

    def check_long_sequence_parity(self, *, device="cuda"):
        lengths = [2560, 1792]
        max_len = 2560
        pos = torch.arange(max_len, device=device).unsqueeze(0).expand(len(lengths), -1)
        valid = pos < torch.tensor(lengths, device=device).unsqueeze(1)
        positions = torch.where(valid, pos, torch.zeros_like(pos))
        layout = AttentionLayout(
            query_positions=positions,
            key_positions=positions,
            visibility=PaddingMask(valid, valid),
            active_queries=valid,
        )
        for causal, window in ((False, None), (True, None), (False, 256), (True, 256)):
            for dtype in (torch.float16, torch.bfloat16):
                with self.subTest(causal=causal, window=window, dtype=dtype):
                    values = [
                        torch.randn(2, h, max_len, 64, device=device, dtype=dtype)
                        for h in (8, 2, 2)
                    ]
                    grad_output = torch.randn(
                        2, max_len, 8 * 64, device=device, dtype=torch.float32
                    )
                    results = []
                    for backend in ("eager", "fa"):
                        q, k, v = [t.clone().requires_grad_() for t in values]
                        with AttentionPreparationScope() as scope:
                            prepared = scope.prepare(
                                resolve_attention_backend(backend),
                                layout,
                                batch_size=2,
                                num_heads=8,
                                is_causal=causal,
                                sliding_window=window,
                            )
                        result = prepared.attend(
                            q,
                            k,
                            v,
                            scale=64**-0.5,
                            dropout_p=0,
                            training=True,
                            return_lse=True,
                        )
                        output = result.mask_output(
                            result.output.transpose(1, 2).flatten(2)
                        )
                        (output.float() * grad_output).sum().backward()
                        self.assertEqual(
                            torch.count_nonzero(output[~valid]).item(),
                            0,
                        )
                        self.assertEqual(
                            torch.count_nonzero(q.grad.transpose(1, 2)[~valid]).item(),
                            0,
                        )
                        self.assertEqual(
                            torch.count_nonzero(k.grad.transpose(1, 2)[~valid]).item(),
                            0,
                        )
                        self.assertEqual(
                            torch.count_nonzero(v.grad.transpose(1, 2)[~valid]).item(),
                            0,
                        )
                        results.append((output, result.lse, q.grad, k.grad, v.grad))
                    self.assertGreater(results[1][2].float().abs().max().item(), 0.1)
                    self.assertGreater(results[1][3].float().abs().max().item(), 0.1)
                    self.assertGreater(results[1][4].float().abs().max().item(), 0.1)
                    for idx, (actual, expected) in enumerate(
                        zip(results[1], results[0])
                    ):
                        is_grad = idx >= 2
                        atol = (
                            (0.06 if is_grad else 0.04)
                            if dtype == torch.bfloat16
                            else (0.01 if is_grad else 0.005)
                        )
                        torch.testing.assert_close(
                            actual,
                            expected,
                            atol=atol,
                            rtol=0.03,
                        )

    def check_parity(self, layout, *, device="cuda"):
        for causal, window in ((False, None), (True, None), (False, 2), (True, 2)):
            for dtype in (torch.float16, torch.bfloat16):
                with self.subTest(causal=causal, window=window, dtype=dtype):
                    values = [
                        torch.randn(2, h, n, 32, device=device, dtype=dtype)
                        for h, n in (
                            (4, layout.query_positions.shape[1]),
                            (2, layout.key_positions.shape[1]),
                            (2, layout.key_positions.shape[1]),
                        )
                    ]
                    grad_output = torch.randn(
                        2,
                        layout.query_positions.shape[1],
                        4 * 32,
                        device=device,
                        dtype=torch.float32,
                    )
                    results = []
                    for backend in ("eager", "fa"):
                        q, k, v = [t.clone().requires_grad_() for t in values]
                        with AttentionPreparationScope() as scope:
                            prepared = scope.prepare(
                                resolve_attention_backend(backend),
                                layout,
                                batch_size=2,
                                num_heads=4,
                                is_causal=causal,
                                sliding_window=window,
                            )
                        result = prepared.attend(
                            q,
                            k,
                            v,
                            scale=32**-0.5,
                            dropout_p=0,
                            training=True,
                            return_lse=True,
                        )
                        if backend == "fa":
                            evaluation = prepared.attend(
                                q, k, v, scale=32**-0.5, dropout_p=0.5, training=False
                            )
                            self.assertIsNone(evaluation.lse)
                            torch.testing.assert_close(evaluation.output, result.output)
                        output = result.mask_output(
                            result.output.transpose(1, 2).flatten(2) + 1
                        )
                        (output.float() * grad_output).sum().backward()
                        self.assertEqual(
                            torch.count_nonzero(output[~layout.active_queries]).item(),
                            0,
                        )
                        results.append((output, result.lse, q.grad, k.grad, v.grad))
                    for actual, expected in zip(results[1], results[0]):
                        torch.testing.assert_close(
                            actual,
                            expected,
                            atol=0.04 if dtype == torch.bfloat16 else 0.005,
                            rtol=0.03,
                        )
