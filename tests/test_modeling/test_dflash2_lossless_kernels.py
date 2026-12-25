"""Tests for lossless DFlash2/draft kernel and objective optimizations (PR 1)."""

import copy
import math
import unittest
from dataclasses import replace
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from specforge.algorithms.objectives.inputs import prepare_blocks
from specforge.algorithms.objectives.projection import LinearProjection
from specforge.config.draft.attention import GQASpec
from specforge.config.draft.mlp import DenseFFNSpec
from specforge.config.draft.norm import RMSNormSpec
from specforge.config.draft.residual import StandardResidualSpec
from specforge.config.draft.rope import NoRoPESpec, RotarySpec
from specforge.modeling.draft.heads.candidate_selector import CandidateSelector
from specforge.modeling.draft.layers.attention.backends import (
    AttentionPreparationScope,
    EagerAttentionBackend,
    FlexAttentionBackend,
    flex,
    resolve_attention_backend,
)
from specforge.modeling.draft.layers.attention.gqa import GQAAttention
from specforge.modeling.draft.layers.attention.masks import (
    AttentionLayout,
    ContextBlocks,
)
from specforge.modeling.draft.layers.decoder import DecoderLayer
from specforge.modeling.draft.layers.inputs import LayerInputs
from specforge.modeling.draft.layers.kernels import (
    configure_kernels,
    fused_qknorm_rope_enabled,
    fused_rmsnorm_enabled,
)
from specforge.modeling.draft.layers.mlp.dense import DenseFFN
from specforge.modeling.draft.layers.norm.rms import RMSNorm
from specforge.modeling.draft.layers.residual import StandardResidualConnection
from specforge.modeling.draft.layers.rope import apply_rotary
from tests.test_algorithms.test_objective_contracts import build_runtime, training_batch


def _reference_block_merge(
    q: torch.Tensor,
    k_blk: torch.Tensor,
    v_blk: torch.Tensor,
    o_ctx: torch.Tensor,
    lse_ctx: torch.Tensor,
    *,
    block_size: int,
    scale: float,
    active_blocks: torch.Tensor | None = None,
) -> torch.Tensor:
    batch, num_heads, total_q, head_dim = q.shape
    num_kv_heads = k_blk.shape[1]
    group = num_heads // num_kv_heads
    num_blocks = total_q // block_size

    qf = q.float().view(batch, num_heads, num_blocks, block_size, head_dim)
    kf = (
        k_blk.float()
        .repeat_interleave(group, dim=1)
        .view(batch, num_heads, num_blocks, block_size, head_dim)
    )
    vf = (
        v_blk.float()
        .repeat_interleave(group, dim=1)
        .view(batch, num_heads, num_blocks, block_size, head_dim)
    )
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
    m_blk = scores.max(dim=-1, keepdim=True).values
    p_blk = torch.exp(scores - m_blk)
    s_blk = p_blk.sum(dim=-1, keepdim=True)
    lse_blk = m_blk.squeeze(-1) + torch.log(s_blk.squeeze(-1))
    o_blk_num = torch.matmul(p_blk, vf)

    lse_c = lse_ctx.float().view(batch, num_heads, num_blocks, block_size)
    o_c = o_ctx.float().view(batch, num_heads, num_blocks, block_size, head_dim)
    m_all = torch.maximum(lse_c, lse_blk)
    w_ctx = torch.where(torch.isfinite(lse_c), torch.exp(lse_c - m_all), 0.0)
    w_blk = torch.exp(m_blk.squeeze(-1) - m_all)
    denom = w_ctx + w_blk * s_blk.squeeze(-1)
    out = (
        w_ctx.unsqueeze(-1) * o_c + w_blk.unsqueeze(-1) * o_blk_num
    ) / denom.unsqueeze(-1)
    if active_blocks is not None:
        out = out.masked_fill(~active_blocks[:, None, :, None, None], 0.0)
    return out.view(batch, num_heads, total_q, head_dim).to(q.dtype)


class CandidateSelectorEmbeddingLookupTest(unittest.TestCase):
    def _check(self, device: str):
        torch.manual_seed(11)
        selector = CandidateSelector(
            hidden_size=16,
            vocab_size=32,
            state_rank=8,
            top_k=4,
            initializer_range=0.02,
            device=device,
            dtype=torch.float32,
        )
        with torch.no_grad():
            selector.successor_codebook.normal_(std=0.05)

        hidden = torch.randn(2, 10, 16, device=device, requires_grad=True)
        unary = torch.randn(2, 10, 4, device=device, requires_grad=True)
        cand_ids = torch.randint(0, 32, (2, 10, 4), device=device)
        pred_ids = torch.randint(0, 32, (2, 10), device=device)

        scores = selector.score_candidates(
            candidate_ids=cand_ids,
            unary_logits=unary,
            hidden_states=hidden,
            predecessor_ids=pred_ids,
        )
        # Direct gather reference.
        ref_selector = copy.deepcopy(selector)
        h_ref = hidden.detach().clone().requires_grad_()
        u_ref = unary.detach().clone().requires_grad_()
        predecessor = ref_selector.predecessor_codebook[pred_ids]
        successor = ref_selector.successor_codebook[cand_ids]
        context = predecessor * ref_selector.hidden_projection(h_ref)
        expected = u_ref + torch.einsum("...r,...kr->...k", context, successor)
        torch.testing.assert_close(scores, expected, rtol=1e-5, atol=1e-5)

        grad_out = torch.randn_like(scores)
        scores.backward(grad_out)
        expected.backward(grad_out)
        torch.testing.assert_close(hidden.grad, h_ref.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(unary.grad, u_ref.grad, rtol=1e-5, atol=1e-5)
        for p, q in zip(selector.parameters(), ref_selector.parameters()):
            torch.testing.assert_close(p.grad, q.grad, rtol=1e-5, atol=1e-5)

        # Verify build_lattice matches direct gather.
        anchor_ids = torch.randint(0, 32, (2,), device=device)
        lattice = selector.build_lattice(
            candidate_ids=cand_ids,
            unary_logits=unary.detach(),
            hidden_states=hidden.detach(),
            anchor_token_ids=anchor_ids,
        )
        pred_lat = torch.cat(
            [anchor_ids[:, None, None].expand(-1, 1, 4), cand_ids[:, :-1]], dim=1
        )
        ref_ctx = (
            ref_selector.predecessor_codebook[pred_lat]
            * ref_selector.hidden_projection(hidden.detach())[:, :, None]
        )
        expected_lattice = unary.detach()[:, :, None] + torch.einsum(
            "blpr,blcr->blpc", ref_ctx, ref_selector.successor_codebook[cand_ids]
        )
        torch.testing.assert_close(lattice, expected_lattice, rtol=1e-5, atol=1e-5)

    def test_cpu_parity(self):
        self._check("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_parity(self):
        self._check("cuda")


class FlexFlashBackendContractTest(unittest.TestCase):
    def test_block_objectives_allow_flex_flash(self):
        cute = {"flash_attn": ModuleType("flash_attn")}
        cute["flash_attn.cute"] = ModuleType("flash_attn.cute")
        for architecture in ("DFlashDraftModel", "DFlash2DraftModel"):
            with (
                self.subTest(architecture=architecture),
                patch.dict("sys.modules", cute),
            ):
                _, model = build_runtime(architecture, attention_backend="flex_flash")
                self.assertEqual(model.attention_backend, "flex_flash")

    def test_fallback_only_builds_one_joint_mask_per_layout(self):
        backend = FlexAttentionBackend()
        blocks = ContextBlocks(
            block_size=8,
            context_lengths=torch.tensor([[3]]),
            context_valid=torch.ones((1, 3), dtype=torch.bool),
            active_blocks=torch.ones((1, 1), dtype=torch.bool),
        )
        layout = AttentionLayout(
            query_positions=torch.arange(8)[None],
            key_positions=torch.arange(11)[None],
            context_blocks=blocks,
        )
        q = torch.empty(1, 1, 8, 512)
        k = torch.empty(1, 1, 11, 512)
        aux = SimpleNamespace(lse=torch.zeros(1, 1, 8))
        aux.lse[..., 0] = -torch.inf
        with (
            patch.object(backend, "_can_split_context_blocks", return_value=True),
            patch.object(flex, "_compiled_block_mask") as build_mask,
            patch.object(flex, "_compiled_attention", return_value=(q, aux)),
            AttentionPreparationScope() as scope,
        ):
            prepared = scope.prepare(
                backend,
                layout,
                batch_size=1,
                num_heads=1,
                is_causal=False,
                sliding_window=None,
            )
            for _ in range(3):
                result = prepared.attend(
                    q, k, k, scale=1.0, dropout_p=0.0, training=True
                )
                self.assertIsNone(result.lse)
                self.assertFalse(result.active_queries[0, 0])
            build_mask.assert_called_once()
            self.assertEqual(build_mask.call_args.args[4], 11)

    def test_flex_flash_is_registered_and_fails_loudly_without_cute(self):
        backend = resolve_attention_backend("flex_flash")
        self.assertIsInstance(backend, FlexAttentionBackend)
        self.assertEqual(backend.kernel_backend, "FLASH")
        with patch.dict("sys.modules", {"flash_attn": None, "flash_attn.cute": None}):
            with self.assertRaisesRegex(ValueError, "flash_attn.cute"):
                backend.validate(head_dim=16, value_head_dim=16, dropout_p=0.0)

    def test_named_flex_backends_keep_the_joint_mask(self):
        for name in ("flex_attention", "flex_flash"):
            self.assertFalse(resolve_attention_backend(name).split_context_blocks)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class BlockMergeAndSplitFlexTest(unittest.TestCase):
    def test_each_query_head_is_in_exactly_one_merge_tile(self):
        from specforge.modeling.draft.layers.attention.block_merge import (
            _merge_tile_config,
        )

        for size in (1, 2, 3, 4, 8, 16, 32):
            for group in (1, 3, 4, 5, 7, 8, 16, 24):
                stride, _, step, rows = _merge_tile_config(size, group)
                heads = [
                    start + row // stride
                    for start in range(0, group, step)
                    for row in range(0, rows, stride)
                    if start + row // stride < group
                ]
                self.assertEqual(heads, list(range(group)), (size, group))

    def test_block_merge_forward_and_all_gradients_match_reference(self):
        from specforge.modeling.draft.layers.attention.block_merge import (
            merge_context_and_block_attention,
        )

        torch.manual_seed(17)
        cases = (
            (torch.bfloat16, 8, 1, 1, 64, True, False),
            (torch.float32, 8, 1, 2, 64, False, True),
            (torch.bfloat16, 10, 2, 2, 64, True, False),
            (torch.bfloat16, 4, 4, 8, 64, True, False),
            (torch.bfloat16, 6, 2, 16, 64, False, False),
            (torch.float16, 8, 1, 4, 128, True, False),
            (torch.float32, 4, 2, 8, 64, False, True),
        )
        for (
            dtype,
            num_heads,
            num_kv_heads,
            block_size,
            head_dim,
            use_active,
            empty_ctx,
        ) in cases:
            with self.subTest(
                dtype=dtype,
                heads=num_heads,
                kv=num_kv_heads,
                bs=block_size,
                empty_ctx=empty_ctx,
            ):
                batch, num_blocks = 2, 5
                total_q = num_blocks * block_size
                scale = head_dim**-0.5

                q = torch.randn(
                    batch,
                    num_heads,
                    total_q,
                    head_dim,
                    device="cuda",
                    dtype=dtype,
                    requires_grad=True,
                )
                # Exercise non-contiguous K/V slice like key[:, :, num_ctx:].
                k_full = torch.randn(
                    batch,
                    num_kv_heads,
                    12 + total_q,
                    head_dim,
                    device="cuda",
                    dtype=dtype,
                    requires_grad=True,
                )
                v_full = torch.randn(
                    batch,
                    num_kv_heads,
                    12 + total_q,
                    head_dim,
                    device="cuda",
                    dtype=dtype,
                    requires_grad=True,
                )
                o_ctx = torch.randn(
                    batch,
                    num_heads,
                    total_q,
                    head_dim,
                    device="cuda",
                    dtype=dtype,
                    requires_grad=True,
                )
                if empty_ctx:
                    lse_ctx = torch.full(
                        (batch, num_heads, total_q),
                        float("-inf"),
                        device="cuda",
                        dtype=torch.float32,
                        requires_grad=True,
                    )
                else:
                    lse_ctx = (
                        torch.randn(
                            batch,
                            num_heads,
                            total_q,
                            device="cuda",
                            dtype=torch.float32,
                        )
                        * 0.5
                    ).requires_grad_()

                active = (
                    torch.tensor(
                        [
                            [True, True, False, True, False],
                            [True, False, True, True, True],
                        ],
                        device="cuda",
                    )
                    if use_active
                    else torch.ones((1, num_blocks), dtype=torch.bool, device="cuda")
                )

                out, total_lse = merge_context_and_block_attention(
                    q,
                    k_full[:, :, 12:],
                    v_full[:, :, 12:],
                    o_ctx,
                    lse_ctx,
                    block_size=block_size,
                    scale=scale,
                    active_blocks=active,
                )
                self.assertTrue(out.transpose(1, 2).is_contiguous())
                self.assertFalse(torch.isnan(out).any())
                self.assertEqual(total_lse.shape, lse_ctx.shape)

                q_ref = q.detach().clone().requires_grad_()
                k_ref = k_full.detach().clone().requires_grad_()
                v_ref = v_full.detach().clone().requires_grad_()
                o_ref = o_ctx.detach().clone().requires_grad_()
                lse_ref = lse_ctx.detach().clone().requires_grad_()
                expected = _reference_block_merge(
                    q_ref,
                    k_ref[:, :, 12:],
                    v_ref[:, :, 12:],
                    o_ref,
                    lse_ref,
                    block_size=block_size,
                    scale=scale,
                    active_blocks=active,
                )

                tol = (
                    2e-2
                    if dtype == torch.bfloat16
                    else 5e-3 if dtype == torch.float16 else 1e-4
                )
                torch.testing.assert_close(out, expected, rtol=tol, atol=tol)

                grad_out = torch.randn_like(out)
                out.backward(grad_out)
                expected.backward(grad_out)

                for name, got, want in (
                    ("dq", q.grad, q_ref.grad),
                    ("dk", k_full.grad, k_ref.grad),
                    ("dv", v_full.grad, v_ref.grad),
                    ("do_ctx", o_ctx.grad, o_ref.grad),
                    ("dlse_ctx", lse_ctx.grad, lse_ref.grad),
                ):
                    self.assertFalse(torch.isnan(got).any(), msg=f"NaN in {name}")
                    torch.testing.assert_close(got, want, rtol=tol, atol=tol, msg=name)

    def test_split_flex_attention_matches_eager_on_context_blocks(self):
        torch.manual_seed(23)
        config, _ = build_runtime("DFlash2DraftModel", dtype=torch.bfloat16)
        batch, ctx_len = 2, 32
        block_size = config.spec_config.protocol.num_model_slots
        num_blocks = 4
        head_dim, num_heads, num_kv_heads = 64, 4, 2
        total_q = num_blocks * block_size

        anchors = torch.tensor([[2, 10, 18, 22], [0, 8, 16, 20]], device="cuda")
        anchor_keep = torch.tensor(
            [[True, True, True, True], [True, True, False, True]], device="cuda"
        )
        batch_dict = {
            "input_ids": torch.randint(0, 64, (batch, ctx_len), device="cuda"),
            "loss_mask": torch.ones((batch, ctx_len), device="cuda", dtype=torch.long),
            "anchors": anchors,
            "anchor_keep": anchor_keep,
        }
        blocks = prepare_blocks(config, batch_dict, num_anchors=num_blocks)
        layout = blocks.layer_inputs[0].attention_layout

        split_backend = FlexAttentionBackend(split_context_blocks=True)
        eager_backend = EagerAttentionBackend()

        for sliding_window, context_window in (
            (None, None),
            (16, None),
            (None, 5),
            (16, 5),
        ):
            with self.subTest(
                sliding_window=sliding_window, context_window=context_window
            ):
                windowed = AttentionLayout(
                    query_positions=layout.query_positions,
                    key_positions=layout.key_positions,
                    context_blocks=replace(
                        layout.context_blocks, context_window=context_window
                    ),
                )
                q = torch.randn(
                    batch,
                    num_heads,
                    total_q,
                    head_dim,
                    device="cuda",
                    dtype=torch.bfloat16,
                    requires_grad=True,
                )
                k = torch.randn(
                    batch,
                    num_kv_heads,
                    ctx_len + total_q,
                    head_dim,
                    device="cuda",
                    dtype=torch.bfloat16,
                    requires_grad=True,
                )
                v = torch.randn(
                    batch,
                    num_kv_heads,
                    ctx_len + total_q,
                    head_dim,
                    device="cuda",
                    dtype=torch.bfloat16,
                    requires_grad=True,
                )
                q_e = q.detach().clone().requires_grad_()
                k_e = k.detach().clone().requires_grad_()
                v_e = v.detach().clone().requires_grad_()

                with AttentionPreparationScope() as scope:
                    split_prep = scope.prepare(
                        split_backend,
                        windowed,
                        batch_size=batch,
                        num_heads=num_heads,
                        is_causal=False,
                        sliding_window=sliding_window,
                    )
                with AttentionPreparationScope() as scope:
                    eager_prep = scope.prepare(
                        eager_backend,
                        windowed,
                        batch_size=batch,
                        num_heads=num_heads,
                        is_causal=False,
                        sliding_window=sliding_window,
                    )

                scale = head_dim**-0.5
                out_s = split_prep.attend(
                    q, k, v, scale=scale, dropout_p=0.0, training=True
                ).output
                out_e = eager_prep.attend(
                    q_e, k_e, v_e, scale=scale, dropout_p=0.0, training=True
                ).output
                torch.testing.assert_close(out_s, out_e, rtol=2e-2, atol=2e-2)

                grad_out = torch.randn_like(out_s)
                out_s.backward(grad_out)
                out_e.backward(grad_out)
                torch.testing.assert_close(q.grad, q_e.grad, rtol=3e-2, atol=3e-2)
                torch.testing.assert_close(k.grad, k_e.grad, rtol=3e-2, atol=3e-2)
                torch.testing.assert_close(v.grad, v_e.grad, rtol=3e-2, atol=3e-2)


def _triton_device():
    if torch.cuda.is_available():
        return "cuda"
    npu = getattr(torch, "npu", None)
    if npu is not None and npu.is_available():
        return "npu"
    return None


@unittest.skipUnless(_triton_device() is not None, "CUDA or NPU required")
class TritonQKNormRoPEAndRMSNormTest(unittest.TestCase):
    def test_fused_qknorm_rope_matches_eager(self):
        self._check_qknorm_rope(_triton_device(), 8)

    @unittest.skipUnless(
        getattr(torch, "npu", None) and torch.npu.is_available(), "NPU required"
    )
    def test_npu_partial_head_tile(self):
        # At D=128 each tile holds 32 heads. The second tile has one live head.
        self._check_qknorm_rope("npu", 33)

    def _check_qknorm_rope(self, device, heads):
        from specforge.modeling.draft.layers.kernels_triton import fused_qknorm_rope

        torch.manual_seed(31)
        for dtype in (torch.bfloat16, torch.float16):
            for weight_offset in (0.0, 1.0):
                for rope_batch in (1, 2):
                    with self.subTest(
                        dtype=dtype, offset=weight_offset, rope_batch=rope_batch
                    ):
                        batch, seq_len, head_dim = 2, 64, 128
                        x = torch.randn(
                            batch,
                            seq_len,
                            heads,
                            head_dim,
                            device=device,
                            dtype=dtype,
                            requires_grad=True,
                        )
                        w = torch.randn(
                            head_dim, device=device, dtype=dtype, requires_grad=True
                        )
                        angles = torch.randn(
                            rope_batch, seq_len, head_dim, device=device
                        )
                        cos, sin = angles.cos(), angles.sin()
                        eps = 1e-6

                        out = fused_qknorm_rope(
                            x, w, cos, sin, eps, weight_offset=weight_offset
                        )

                        # Compare against FP32 RMSNorm+RoPE reference (avoids extra
                        # intermediate BF16 round-trip between norm and rotary).
                        x_ref = x.detach().clone().requires_grad_()
                        w_ref = w.detach().clone().requires_grad_()
                        xf = x_ref.float()
                        normed = xf * torch.rsqrt(
                            xf.pow(2).mean(-1, keepdim=True) + eps
                        )
                        normed = normed * (w_ref.float() + weight_offset)
                        expected = apply_rotary(
                            normed.transpose(1, 2), (cos, sin), interleaved=False
                        ).to(dtype)

                        tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
                        torch.testing.assert_close(out, expected, rtol=tol, atol=tol)

                        grad = torch.randn_like(out) / math.sqrt(
                            batch * seq_len * heads
                        )
                        out.backward(grad)
                        expected.backward(grad)
                        torch.testing.assert_close(
                            x.grad, x_ref.grad, rtol=tol, atol=tol
                        )
                        torch.testing.assert_close(
                            w.grad, w_ref.grad, rtol=tol, atol=tol
                        )

    def test_add_rmsnorm_uses_rounded_residual_in_both_directions(self):
        from specforge.modeling.draft.layers.kernels_triton import fused_add_rmsnorm

        device = _triton_device()
        x = torch.ones(
            (1, 128), dtype=torch.bfloat16, device=device, requires_grad=True
        )
        residual = torch.full_like(x, 2**-8)
        weight = torch.ones_like(x[0])
        summed, y = fused_add_rmsnorm(x, residual, weight, 1e-6)
        ref = (x + residual).float()
        expected = ref * torch.rsqrt(ref.square().mean(-1, keepdim=True) + 1e-6)
        torch.testing.assert_close(summed, ref.to(x.dtype))
        dx = torch.autograd.grad(y.sum(), x)[0]
        reference_dx = torch.autograd.grad(expected.sum(), x)[0]
        torch.testing.assert_close(dx, reference_dx, atol=1e-6, rtol=0)

    def test_fused_rmsnorm_and_add_rmsnorm_match_eager(self):
        self._check_norms(_triton_device(), 384)

    @unittest.skipUnless(
        getattr(torch, "npu", None) and torch.npu.is_available(), "NPU required"
    )
    def test_npu_wide_norms(self):
        for width in (5120, 8192):
            with self.subTest(width=width):
                self._check_norms("npu", width)

    @unittest.skipUnless(
        getattr(torch, "npu", None) and torch.npu.is_available(), "NPU required"
    )
    def test_npu_norms_reject_width_above_limit(self):
        from specforge.modeling.draft.layers.kernels_triton import (
            fused_add_rmsnorm,
            fused_rmsnorm,
        )

        x = torch.zeros(1, 8193, device="npu", dtype=torch.bfloat16)
        w = torch.ones(8193, device="npu", dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "8192"):
            fused_rmsnorm(x, w, 1e-6)
        with self.assertRaisesRegex(ValueError, "8192"):
            fused_add_rmsnorm(x, x.clone(), w, 1e-6)

    def _check_norms(self, device, width):
        from specforge.modeling.draft.layers.kernels_triton import (
            fused_add_rmsnorm,
            fused_rmsnorm,
        )

        torch.manual_seed(37)
        for dtype in (torch.bfloat16, torch.float16):
            for weight_offset in (0.0, 1.0):
                with self.subTest(dtype=dtype, offset=weight_offset):
                    x = torch.randn(
                        2, 128, width, device=device, dtype=dtype, requires_grad=True
                    )
                    r = torch.randn(
                        2, 128, width, device=device, dtype=dtype, requires_grad=True
                    )
                    w = torch.randn(
                        width, device=device, dtype=dtype, requires_grad=True
                    )
                    eps = 1e-6

                    y = fused_rmsnorm(x, w, eps, weight_offset=weight_offset)
                    x_ref = x.detach().clone().requires_grad_()
                    w_ref = w.detach().clone().requires_grad_()
                    y_ref = (
                        x_ref.float()
                        * torch.rsqrt(x_ref.float().pow(2).mean(-1, keepdim=True) + eps)
                        * (w_ref.float() + weight_offset)
                    ).to(dtype)
                    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
                    torch.testing.assert_close(y, y_ref, rtol=tol, atol=tol)
                    gy = torch.randn_like(y) / math.sqrt(2 * 128)
                    y.backward(gy)
                    y_ref.backward(gy)
                    torch.testing.assert_close(x.grad, x_ref.grad, rtol=tol, atol=tol)
                    torch.testing.assert_close(w.grad, w_ref.grad, rtol=tol, atol=tol)

                    xa = x.detach().clone().requires_grad_()
                    ra = r.detach().clone().requires_grad_()
                    wa = w.detach().clone().requires_grad_()
                    s, yn = fused_add_rmsnorm(
                        xa, ra, wa, eps, weight_offset=weight_offset
                    )

                    xr = x.detach().clone().requires_grad_()
                    rr = r.detach().clone().requires_grad_()
                    wr = w.detach().clone().requires_grad_()
                    sr = xr + rr
                    ynr = (
                        sr.float()
                        * torch.rsqrt(sr.float().pow(2).mean(-1, keepdim=True) + eps)
                        * (wr.float() + weight_offset)
                    ).to(dtype)
                    torch.testing.assert_close(s, sr, rtol=tol, atol=tol)
                    torch.testing.assert_close(yn, ynr, rtol=tol, atol=tol)
                    gs = torch.randn_like(s) / math.sqrt(2 * 128)
                    gyn = torch.randn_like(yn) / math.sqrt(2 * 128)
                    (s * gs + yn * gyn).sum().backward()
                    (sr * gs + ynr * gyn).sum().backward()
                    torch.testing.assert_close(xa.grad, xr.grad, rtol=tol, atol=tol)
                    torch.testing.assert_close(ra.grad, rr.grad, rtol=tol, atol=tol)
                    torch.testing.assert_close(wa.grad, wr.grad, rtol=tol, atol=tol)

    def test_decoder_layer_fused_qknorm_rope_and_add_rmsnorm_parity(self):
        device = _triton_device()
        torch.manual_seed(41)
        hidden_size = 128
        rope = RotarySpec(
            rope_theta=10000.0, partial_rotary_factor=1.0, interleaved=False
        )
        norm = RMSNormSpec(eps=1e-6, weight_offset=0, has_weight=True)
        attn_cfg = GQASpec(
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            rope_parameters=None,
            attention_bias=False,
            output_gate=False,
            sliding_window=None,
            attention_dropout=0.0,
            qk_norm=True,
            qk_norm_config=None,
            qk_norm_scope="head",
            qk_norm_position="before_rope",
            is_causal=True,
        )
        mlp_cfg = DenseFFNSpec(hidden_act="silu", intermediate_size=256)
        res_cfg = StandardResidualSpec()

        eager_layer = DecoderLayer(
            GQAAttention(
                attn_cfg,
                input_size=hidden_size,
                hidden_size=hidden_size,
                norm=norm,
                rope=rope,
                backend="sdpa",
                device=device,
                dtype=torch.bfloat16,
            ),
            DenseFFN(
                mlp_cfg,
                hidden_size=hidden_size,
                device=device,
                dtype=torch.bfloat16,
            ),
            hidden_size=hidden_size,
            norm=norm,
            attention_connection=StandardResidualConnection(res_cfg),
            mlp_connection=StandardResidualConnection(res_cfg),
            device=device,
            dtype=torch.bfloat16,
        )
        fused_layer = copy.deepcopy(eager_layer)
        configure_kernels(
            fused_layer, use_fused_rmsnorm=True, use_fused_qknorm_rope=True
        )
        self.assertTrue(fused_qknorm_rope_enabled(fused_layer))
        self.assertTrue(fused_layer.post_attention_layernorm.use_fused_triton)
        self.assertTrue(fused_layer.use_fused_add_rmsnorm)

        batch, seq_len = 2, 32
        x = torch.randn(
            batch, seq_len, hidden_size, device=device, dtype=torch.bfloat16
        ).requires_grad_()
        xf = x.detach().clone().requires_grad_()
        angles = torch.randn(batch, seq_len, 32, device=device)
        pos_emb = (angles.cos(), angles.sin())

        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch, -1)
        layout = AttentionLayout(
            query_positions=positions,
            key_positions=positions,
            visibility=torch.ones(
                (batch, 1, seq_len, seq_len), dtype=torch.bool, device=device
            ),
        )
        with AttentionPreparationScope() as scope:
            prep_e = eager_layer.self_attn.prepare(
                layout,
                scope,
                batch_size=batch,
            )
        with AttentionPreparationScope() as scope:
            prep_f = fused_layer.self_attn.prepare(
                layout,
                scope,
                batch_size=batch,
            )
        inputs_e = LayerInputs(attention=prep_e, position_embeddings=pos_emb)
        inputs_f = LayerInputs(attention=prep_f, position_embeddings=pos_emb)

        out_e = eager_layer(x, inputs_e)
        out_f = fused_layer(xf, inputs_f)
        torch.testing.assert_close(out_f, out_e, rtol=3e-2, atol=3e-2)
        grad = torch.randn_like(out_e) / math.sqrt(batch * seq_len)
        out_e.backward(grad)
        out_f.backward(grad)
        torch.testing.assert_close(xf.grad, x.grad, rtol=3e-2, atol=3e-2)
        for p_e, p_f in zip(eager_layer.parameters(), fused_layer.parameters()):
            torch.testing.assert_close(p_f.grad, p_e.grad, rtol=3e-2, atol=3e-2)


class ConfigureQKNormRoPEValidationTest(unittest.TestCase):
    def test_npu_backward_options(self):
        from specforge.modeling.draft.layers.kernel_limits import (
            next_power_of_2,
            rmsnorm_backward_options,
        )

        self.assertEqual(rmsnorm_backward_options("npu", 4096), {})
        self.assertEqual(rmsnorm_backward_options("cuda", 8192), {})
        for width in (4097, 5120, 8192):
            self.assertEqual(
                rmsnorm_backward_options("npu", next_power_of_2(width)),
                {"multibuffer": False},
            )

    def test_npu_auto_checks_backend_and_width(self):
        device = Mock(type="npu")
        norm = Mock(spec=RMSNorm)
        norm.weight = SimpleNamespace(
            device=device, dtype=torch.bfloat16, numel=Mock(return_value=8192)
        )
        attn = Mock(spec=GQAAttention)
        attn.q_norm = attn.k_norm = norm
        attn.config = SimpleNamespace(head_dim=128)
        attn.supports_fused_qknorm_rope_config.return_value = True
        model = SimpleNamespace(modules=lambda: iter((attn, norm)))
        with patch("specforge.losses.fused.triton_available") as available:
            available.return_value = False
            configure_kernels(model)
            available.assert_called_with(device)
            self.assertFalse(attn.use_fused_qknorm_rope)
            self.assertFalse(fused_rmsnorm_enabled(model))
            for key in ("use_fused_qknorm_rope", "use_fused_rmsnorm"):
                with self.assertRaisesRegex(ValueError, "Triton backend for npu"):
                    configure_kernels(model, **{key: True})
            available.return_value = True
            configure_kernels(model)
            self.assertTrue(attn.use_fused_qknorm_rope)
            self.assertTrue(fused_rmsnorm_enabled(model))
            configure_kernels(model, use_fused_rmsnorm=False)
            self.assertFalse(fused_rmsnorm_enabled(model))
            norm.weight.numel.return_value = 8193
            configure_kernels(model)
            self.assertFalse(fused_rmsnorm_enabled(model))
            with self.assertRaisesRegex(ValueError, "width <= 8192"):
                configure_kernels(model, use_fused_rmsnorm=True)

    def test_npu_1d_grid_chunking_respects_65535_limit(self):
        try:
            from specforge.modeling.draft.layers.kernels_triton import (
                _MAX_NPU_GRID,
                _iter_1d_chunks,
            )
        except ImportError:
            self.skipTest("requires Triton")
        chunks = list(_iter_1d_chunks(150000, SimpleNamespace(type="npu")))
        self.assertEqual(len(chunks), 3)
        self.assertEqual(sum(size for _, size in chunks), 150000)
        for _, size in chunks:
            self.assertLessEqual(size, _MAX_NPU_GRID)
        self.assertEqual(
            list(_iter_1d_chunks(150000, torch.device("cuda:0"))),
            [(0, 150000)],
        )

    def test_auto_enables_and_false_disables_on_a_supported_model(self):
        _, runtime = build_runtime("DFlash2DraftModel")
        model = runtime.draft_model
        with patch(
            "specforge.modeling.draft.layers.kernels.fused_qknorm_rope_unsupported",
            return_value=None,
        ):
            configure_kernels(model)
            self.assertTrue(fused_qknorm_rope_enabled(model))
            configure_kernels(model, use_fused_qknorm_rope=False)
            self.assertFalse(fused_qknorm_rope_enabled(model))

    def test_norope_qk_norm_attention_is_not_a_fused_candidate(self):
        attention = GQAAttention(
            GQASpec(
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=16,
                rope_parameters=None,
                attention_bias=False,
                output_gate=False,
                sliding_window=None,
                attention_dropout=0.0,
                qk_norm=True,
                qk_norm_config=None,
                qk_norm_scope="head",
                qk_norm_position="before_rope",
                is_causal=True,
            ),
            input_size=32,
            hidden_size=32,
            norm=RMSNormSpec(eps=1e-6, weight_offset=0, has_weight=True),
            rope=NoRoPESpec(),
            backend="eager",
        )
        configure_kernels(attention)
        self.assertFalse(attention.use_fused_qknorm_rope)
        with self.assertRaisesRegex(ValueError, "pre-RoPE RMSNorm attention"):
            configure_kernels(attention, use_fused_qknorm_rope=True)

    def test_cpu_auto_and_explicit_errors(self):
        _, runtime = build_runtime("DFlash2DraftModel")
        model = runtime.draft_model
        configure_kernels(model, use_fused_qknorm_rope=None)
        self.assertFalse(fused_qknorm_rope_enabled(model))
        with self.assertRaisesRegex(ValueError, "CUDA/ROCm/Ascend NPU FP16/BF16"):
            configure_kernels(model, use_fused_qknorm_rope=True)
        with self.assertRaisesRegex(ValueError, "use_fused_rmsnorm requires"):
            configure_kernels(model, use_fused_rmsnorm=True)
        configure_kernels(model, use_fused_qknorm_rope=False)
        self.assertFalse(fused_qknorm_rope_enabled(model))


class SlotZeroTrimmingAndIdentityProjectionTest(unittest.TestCase):
    def test_trimmed_hidden_and_teacher_are_contiguous(self):
        from specforge.algorithms.objectives.predictions import Predictions, Teacher
        from specforge.algorithms.objectives.projection import Projection

        units, slots = 3, 8
        predictions = Predictions(
            hidden=torch.randn(units, slots, 4),
            projection=Projection(lambda hidden: {"logits": hidden}),
            mask=torch.ones(units, slots),
            positions=torch.arange(slots).expand(units, -1),
            teacher=Teacher(torch.randn(units, slots, 5)),
        )
        trimmed = predictions.select_positions(slice(1, None))
        self.assertEqual(trimmed.hidden.shape, (units, slots - 1, 4))
        self.assertTrue(trimmed.hidden.is_contiguous())
        self.assertTrue(trimmed.teacher.values.is_contiguous())

    def test_trim_leading_unsupervised_slots_preserves_loss_grads_and_metrics(self):
        torch.manual_seed(43)
        for arch in ("DFlash2DraftModel", "DFlashDraftModel"):
            with self.subTest(architecture=arch):
                config, runtime = build_runtime(arch, dtype=torch.float32)
                batch_data = training_batch(config)
                model = runtime.draft_model

                torch.manual_seed(99)
                step_out = runtime(batch_data, step=0, total_steps=10)
                loss = step_out.loss
                loss.backward()
                grads_trimmed = [
                    p.grad.detach().clone()
                    for p in model.parameters()
                    if p.requires_grad and p.grad is not None
                ]

                model.zero_grad()
                with patch(
                    f"specforge.algorithms.objectives.protocols.{runtime.objective_name}.trim_leading_unsupervised_slots",
                    side_effect=lambda predictions, protocol: predictions,
                ):
                    torch.manual_seed(99)
                    ref_out = runtime(batch_data, step=0, total_steps=10)
                    ref_loss = ref_out.loss
                    ref_loss.backward()
                grads_ref = [
                    p.grad.detach().clone()
                    for p in model.parameters()
                    if p.requires_grad and p.grad is not None
                ]

                torch.testing.assert_close(loss, ref_loss, rtol=1e-5, atol=1e-5)
                self.assertEqual(len(grads_trimmed), len(grads_ref))
                for g_t, g_r in zip(grads_trimmed, grads_ref):
                    torch.testing.assert_close(g_t, g_r, rtol=1e-5, atol=1e-5)
                self.assertEqual(step_out.ratios.keys(), ref_out.ratios.keys())
                for key in step_out.ratios:
                    torch.testing.assert_close(
                        step_out.ratios[key], ref_out.ratios[key], rtol=1e-5, atol=1e-5
                    )

    def test_dflash2_exposes_linear_projection_when_identity_transform(self):
        from specforge.algorithms.objectives import build_objective_model
        from specforge.modeling import build_draft_model

        config, runtime = build_runtime("DFlash2DraftModel", dtype=torch.float32)
        batch_data = training_batch(config)
        # Non-identity fixture (output_multiplier != 1 / softcap) keeps full Projection.
        prepared_non_id = runtime.objective(runtime, batch_data, step=0, total_steps=10)
        self.assertNotIsInstance(
            prepared_non_id.predictions[0].projection, LinearProjection
        )

        # Identity transform exposes LinearProjection and trims Slot-0.
        id_config = replace(
            config,
            spec_config=replace(
                config.spec_config,
                output_multiplier=1.0,
                final_logit_softcapping=None,
            ),
        )
        id_model = build_draft_model(id_config, dtype=torch.float32)
        id_runtime = build_objective_model(id_model)
        torch.manual_seed(123)
        prepared = id_runtime.objective(id_runtime, batch_data, step=0, total_steps=10)
        pred = prepared.predictions[0]
        self.assertIsInstance(pred.projection, LinearProjection)
        slots = id_config.spec_config.protocol.num_model_slots
        self.assertEqual(pred.hidden.shape[1], slots - 1)


if __name__ == "__main__":
    unittest.main()
