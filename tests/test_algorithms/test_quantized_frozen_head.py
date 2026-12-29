"""Tests for opt-in quantized frozen LM-head CE (FP8 and Blackwell NVFP4)."""

import importlib.util
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from specforge.algorithms.objectives import build_objective_model
from specforge.algorithms.objectives.execution_options import LossExecution
from specforge.algorithms.objectives.implementations.registry import (
    _IMPLEMENTATIONS,
    ExecutionRequest,
    TermInputs,
    compute_loss,
    implementation_registrations,
    register_implementation,
    select_implementation,
)
from specforge.algorithms.objectives.losses import LossContext, TokenLoss
from specforge.algorithms.objectives.plan import LossPlan, LossTerm
from specforge.config.schema import LossConfig
from specforge.losses.quantized_frozen_head import quantized_frozen_head_ce_loss
from specforge.modeling import build_draft_model
from tests.test_algorithms.test_objective_contracts import build_runtime, training_batch

# (threshold, ties round up, code): round-to-nearest-even E2M1 decision boundaries.
_E2M1_ROUNDING = (
    (0.25, False, 1),
    (0.75, True, 2),
    (1.25, False, 3),
    (1.75, True, 4),
    (2.5, False, 5),
    (3.5, True, 6),
    (5.0, False, 7),
)


def _e2m1_codes(values):
    """Reference FP32 -> 4-bit E2M1 code: saturating round-to-nearest-even, sign in bit 3."""
    magnitude = values.abs()
    codes = torch.zeros_like(values, dtype=torch.uint8)
    for threshold, ties_up, code in _E2M1_ROUNDING:
        codes[magnitude >= threshold if ties_up else magnitude > threshold] = code
    return codes | ((values < 0).to(torch.uint8) << 3)


def _e4m3_bytes(values):
    return values.to(torch.float8_e4m3fn).view(torch.uint8)


def _rounds_either_way(encode, values):
    """Values on a rounding boundary, where last-bit differences may flip the result."""
    return encode(values * (1 - 1e-5)) != encode(values * (1 + 1e-5))


def _run_with_bf16_reference(precision, rows, top_k):
    """Back-propagate the same upstream gradients through the quantized loss and
    BF16 F.linear + F.cross_entropy."""
    hidden_size, vocab_size = 128, 256
    hidden = (
        torch.randn(rows, hidden_size, device="cuda", dtype=torch.bfloat16) * 0.5
    ).requires_grad_()
    weight = (
        torch.randn(vocab_size, hidden_size, device="cuda", dtype=torch.bfloat16) * 0.1
    )
    targets = torch.randint(0, vocab_size, (rows,), device="cuda")

    ce, topv, topi, pred = quantized_frozen_head_ce_loss(
        hidden, weight, targets, precision=precision, top_k=top_k
    )
    grad_ce = torch.randn_like(ce) / rows
    if top_k:
        grad_topv = torch.randn_like(topv) / (rows * top_k)
        (ce * grad_ce).sum().add((topv * grad_topv).sum()).backward()
    else:
        (ce * grad_ce).sum().backward()

    h_ref = hidden.detach().clone().requires_grad_()
    logits_ref = F.linear(h_ref, weight).float()
    ce_ref = F.cross_entropy(logits_ref, targets, reduction="none")
    topv_ref = None
    if top_k:
        # Gather using the same selected top-k indices so near-tied Gaussian
        # rank swaps do not conflate discontinuous argmax flips with kernel error.
        topv_ref = logits_ref.gather(-1, topi)
        (ce_ref * grad_ce).sum().add((topv_ref * grad_topv).sum()).backward()
    else:
        (ce_ref * grad_ce).sum().backward()
    cos_dx = F.cosine_similarity(
        hidden.grad.float().flatten(), h_ref.grad.float().flatten(), dim=0
    ).item()
    return SimpleNamespace(
        ce=ce,
        ce_ref=ce_ref.detach(),
        topv=topv,
        topv_ref=None if topv_ref is None else topv_ref.detach(),
        pred=pred,
        logits_ref=logits_ref.detach(),
        cos_dx=cos_dx,
    )


def _identity_dflash2_config():
    config, _ = build_runtime("DFlash2DraftModel", dtype=torch.float32)
    return replace(
        config,
        vocab_size=128,
        draft_vocab_size=128,
        spec_config=replace(
            config.spec_config,
            output_multiplier=1.0,
            final_logit_softcapping=None,
        ),
    )


def _build_cuda_dflash2(*, frozen_head=True, precision="none", identity=True):
    base, _ = build_runtime("DFlash2DraftModel", dtype=torch.bfloat16)
    cfg = replace(
        base,
        vocab_size=128,
        draft_vocab_size=128,
        spec_config=replace(
            base.spec_config,
            output_multiplier=1.0 if identity else 1.5,
            final_logit_softcapping=None if identity else 2.0,
        ),
    )
    torch.manual_seed(7)
    model = build_draft_model(cfg, device="cuda", dtype=torch.bfloat16)
    for name in cfg.target_bindings:
        model.get_submodule(name).load_target_weight(
            torch.randn(
                cfg.vocab_size, cfg.hidden_size, device="cuda", dtype=torch.bfloat16
            )
        )
    model.lm_head.weight.requires_grad_(not frozen_head)
    batch = {
        k: (
            v.to(device="cuda", dtype=torch.bfloat16)
            if v.is_floating_point()
            else v.to("cuda")
        )
        for k, v in training_batch(cfg).items()
    }
    runtime = build_objective_model(
        model,
        loss={
            "terms": {"token": {"kind": "ce"}},
            "execution": {"frozen_head_precision": precision},
        },
        frozen_modules=[model.lm_head] if frozen_head else (),
    )
    return cfg, model, runtime, batch


class LossExecutionOptionValidationTest(unittest.TestCase):
    def test_frozen_head_precision_schema_and_execution_validation(self):
        self.assertEqual(LossExecution().frozen_head_precision, "none")
        for mode in ("none", "fp8", "nvfp4_fwd", "nvfp4"):
            ex = LossExecution(frozen_head_precision=mode)
            self.assertEqual(ex.frozen_head_precision, mode)
            parsed = LossConfig.model_validate(
                {"execution": {"frozen_head_precision": mode}}
            )
            self.assertEqual(parsed.execution.frozen_head_precision, mode)
        with self.assertRaisesRegex(ValueError, "frozen_head_precision"):
            LossExecution(frozen_head_precision="int4")
        with self.assertRaisesRegex(ValueError, "fused is false"):
            LossExecution(fused=False, frozen_head_precision="fp8")


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9),
    "FP8 quantized frozen head requires CUDA sm>=8.9",
)
class QuantizedFrozenHeadFP8Test(unittest.TestCase):
    def tearDown(self):
        from specforge.losses._quantized_frozen_head_triton import _WEIGHT_CACHE

        _WEIGHT_CACHE.clear()

    def test_fp8_loss_and_gradients_match_bf16_reference(self):
        torch.manual_seed(13)
        for rows, top_k in ((64, 0), (19, 8), (33, 3)):
            with self.subTest(rows=rows, top_k=top_k):
                run = _run_with_bf16_reference("fp8", rows, top_k)
                torch.testing.assert_close(run.ce, run.ce_ref, rtol=5e-2, atol=5e-2)
                self.assertGreater(run.cos_dx, 0.995)
                if top_k:
                    torch.testing.assert_close(
                        run.topv, run.topv_ref, rtol=8e-2, atol=8e-2
                    )
                self.assertGreater(
                    (run.pred == run.logits_ref.argmax(-1)).float().mean().item(), 0.9
                )

    def test_fp8_noncontiguous_weights_match_contiguous(self):
        from specforge.losses._quantized_frozen_head_triton import _WEIGHT_CACHE

        torch.manual_seed(19)
        hidden = torch.randn(
            19, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        transposed = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16).t()
        sliced = F.pad(transposed, (0, 16))[:, :64]
        targets = torch.randint(0, 128, (19,), device="cuda")

        def run(w):
            ce, topv, topi, pred = quantized_frozen_head_ce_loss(
                hidden, w, targets, precision="fp8", top_k=3
            )
            (dx,) = torch.autograd.grad(ce.sum() + topv.sum(), hidden)
            return ce, topv, topi, pred, dx

        expected = run(transposed.contiguous())
        for layout, weight in (("transposed", transposed), ("sliced", sliced)):
            with self.subTest(layout=layout):
                self.assertFalse(weight.is_contiguous())
                torch.testing.assert_close(run(weight), expected, rtol=0, atol=0)
                cached_entry = _WEIGHT_CACHE[id(weight)]
                torch.testing.assert_close(run(weight), expected, rtol=0, atol=0)
                self.assertIs(_WEIGHT_CACHE[id(weight)], cached_entry)

    def test_nvfp4_weight_quantization_normalizes_noncontiguous_layouts(self):
        import types

        from specforge.losses._quantized_frozen_head_triton import (
            _WEIGHT_CACHE,
            _get_quantized_weight,
        )

        # Emulate FlashInfer's strict contiguous row-major [M, K] contract without
        # triggering on-demand nvcc JIT compilation in SM90 CI environments.
        def fake_nvfp4_quantize(tensor, global_scale):
            if not tensor.is_contiguous():
                raise RuntimeError("self must be contiguous")
            m, k = tensor.shape
            packed = tensor.float().reshape(m, k // 2, 2).mean(-1).to(torch.float16)
            scales = tensor.float().abs().reshape(m, k // 16, 16).amax(-1)
            return packed.view(torch.uint8), (scales * global_scale).to(torch.float16)

        fake_flashinfer = types.SimpleNamespace(nvfp4_quantize=fake_nvfp4_quantize)
        torch.manual_seed(23)
        transposed = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16).t()
        sliced = F.pad(transposed, (0, 16))[:, :64]
        contiguous = transposed.contiguous()

        with patch.dict("sys.modules", {"flashinfer": fake_flashinfer}):
            for precision in ("nvfp4_fwd", "nvfp4"):
                _WEIGHT_CACHE.clear()
                expected = _get_quantized_weight(contiguous, precision)
                for layout, weight in (("transposed", transposed), ("sliced", sliced)):
                    with self.subTest(precision=precision, layout=layout):
                        self.assertFalse(weight.is_contiguous())
                        actual = _get_quantized_weight(weight, precision)
                        self.assertEqual(len(actual), len(expected))
                        for got, ref in zip(actual, expected, strict=True):
                            torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def test_weight_cache_reuses_and_invalidates_on_inplace_reload(self):
        from specforge.losses._quantized_frozen_head_triton import _WEIGHT_CACHE

        _WEIGHT_CACHE.clear()
        torch.manual_seed(19)
        hidden = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16)
        targets = torch.randint(0, 128, (32,), device="cuda")

        ce1, _, _, _ = quantized_frozen_head_ce_loss(
            hidden, weight, targets, precision="fp8"
        )
        first_entry = _WEIGHT_CACHE[id(weight)]
        ce2, _, _, _ = quantized_frozen_head_ce_loss(
            hidden, weight, targets, precision="fp8"
        )
        self.assertIs(_WEIGHT_CACHE[id(weight)], first_entry)
        torch.testing.assert_close(ce1, ce2, rtol=0, atol=0)

        # In-place weight reload (as in BoundLMHead.load_target_weight) bumps _version.
        with torch.no_grad():
            weight.neg_()
        ce3, _, _, _ = quantized_frozen_head_ce_loss(
            hidden, weight, targets, precision="fp8"
        )
        self.assertIsNot(_WEIGHT_CACHE[id(weight)], first_entry)
        self.assertIs(_WEIGHT_CACHE[id(weight)].weight_ref, first_entry.weight_ref)
        self.assertGreater((ce3 - ce1).abs().max().item(), 0.1)

        # Rebinding .data to a view with the same data_ptr and _version but a
        # different stride or shape must also refresh the cache entry.
        buf = torch.randn(128 * 64, device="cuda", dtype=torch.bfloat16)
        param = torch.nn.Parameter(buf.view(128, 64), requires_grad=False)
        ce_row, _, _, _ = quantized_frozen_head_ce_loss(
            hidden, param, targets, precision="fp8"
        )
        row_entry = _WEIGHT_CACHE[id(param)]
        param.data = buf.view(64, 128).t()
        self.assertEqual(param.data_ptr(), row_entry.data_ptr)
        self.assertEqual(param._version, row_entry.version)
        ce_col, _, _, _ = quantized_frozen_head_ce_loss(
            hidden, param, targets, precision="fp8"
        )
        col_entry = _WEIGHT_CACHE[id(param)]
        self.assertIsNot(col_entry, row_entry)
        self.assertNotEqual(ce_col[0].item(), ce_row[0].item())
        ce_col_ref, _, _, _ = quantized_frozen_head_ce_loss(
            hidden, param.contiguous(), targets, precision="fp8"
        )
        torch.testing.assert_close(ce_col, ce_col_ref, rtol=0, atol=0)

        param.data = buf[: 64 * 64].view(64, 64)
        targets_small = torch.randint(0, 64, (32,), device="cuda")
        ce_small, _, _, _ = quantized_frozen_head_ce_loss(
            hidden, param, targets_small, precision="fp8"
        )
        self.assertIsNot(_WEIGHT_CACHE[id(param)], col_entry)
        ce_small_ref, _, _, _ = quantized_frozen_head_ce_loss(
            hidden, param.contiguous(), targets_small, precision="fp8"
        )
        torch.testing.assert_close(ce_small, ce_small_ref, rtol=0, atol=0)

        # The finalizer registered on first use still evicts the refreshed entry.
        key = id(weight)
        del weight
        self.assertNotIn(key, _WEIGHT_CACHE)

    def test_objective_integration_and_loud_precondition_checks(self):
        _, model_ref, runtime_ref, batch = _build_cuda_dflash2(precision="none")
        _, model_fp8, runtime_fp8, batch_fp8 = _build_cuda_dflash2(precision="fp8")

        torch.manual_seed(55)
        out_ref = runtime_ref(batch, step=0, total_steps=10)
        out_ref.loss.backward()
        self.assertNotIn(
            "quantized_frozen_head_ce", runtime_ref.loss_implementations.names.values()
        )

        torch.manual_seed(55)
        out_fp8 = runtime_fp8(batch_fp8, step=0, total_steps=10)
        out_fp8.loss.backward()
        self.assertEqual(
            runtime_fp8.loss_implementations.names["0:0"], "quantized_frozen_head_ce"
        )
        torch.testing.assert_close(out_fp8.loss, out_ref.loss, rtol=5e-2, atol=5e-2)
        for (name, p_ref), (_, p_fp8) in zip(
            model_ref.named_parameters(), model_fp8.named_parameters(), strict=True
        ):
            if (
                p_ref.requires_grad
                and p_ref.grad is not None
                and p_ref.grad.norm() > 1e-3
            ):
                cos = F.cosine_similarity(
                    p_ref.grad.float().flatten(), p_fp8.grad.float().flatten(), dim=0
                ).item()
                self.assertGreater(cos, 0.98, msg=f"low grad cosine on {name}: {cos}")

        # Trainable lm_head must fail loudly (no silent BF16 fallback).
        _, _, rt_train, b_train = _build_cuda_dflash2(
            frozen_head=False, precision="fp8"
        )
        with self.assertRaisesRegex(ValueError, "frozen lm_head"):
            rt_train(b_train, step=0, total_steps=10)

        # Non-identity logit transform (softcapping) must fail loudly.
        _, _, rt_soft, b_soft = _build_cuda_dflash2(identity=False, precision="fp8")
        with self.assertRaisesRegex(ValueError, "identity LinearProjection"):
            rt_soft(b_soft, step=0, total_steps=10)

        # NVFP4 fails at selection before Blackwell.
        if torch.cuda.get_device_capability() < (10, 0):
            _, _, rt_nv4, b_nv4 = _build_cuda_dflash2(precision="nvfp4")
            with self.assertRaisesRegex(ValueError, "requires Blackwell"):
                rt_nv4(b_nv4, step=0, total_steps=10)

        # NVFP4 with valid alignment but missing flashinfer must fail loudly.
        with patch.dict("sys.modules", {"flashinfer": None}):
            h64 = torch.randn(16, 64, device="cuda", dtype=torch.bfloat16)
            w64 = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16)
            t64 = torch.randint(0, 128, (16,), device="cuda")
            with self.assertRaisesRegex(ModuleNotFoundError, "flashinfer"):
                quantized_frozen_head_ce_loss(h64, w64, t64, precision="nvfp4")

    def test_joint_group_splits_and_runs_quantized_logits_with_auxiliary_term(self):
        from torch import nn

        from specforge.algorithms.objectives.implementations.registry import (
            ExecutionSelection,
        )
        from specforge.algorithms.objectives.predictions import Predictions
        from specforge.algorithms.objectives.projection import LinearProjection

        hidden = torch.randn(
            2, 4, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        labels = torch.randint(0, 64, (2, 4), device="cuda")
        mask = torch.ones(2, 4, device="cuda", dtype=torch.bool)
        positions = torch.arange(4, device="cuda").unsqueeze(0).expand(2, 4)
        head = nn.Linear(
            32, 64, bias=False, device="cuda", dtype=torch.bfloat16
        ).requires_grad_(False)
        aux_logits = torch.randn(2, 4, 64, device="cuda", dtype=torch.bfloat16)
        predictions = Predictions(
            hidden=hidden,
            labels=labels,
            mask=mask,
            positions=positions,
            plan=LossPlan(
                terms=(
                    LossTerm("logits", 0.5, name="token"),
                    LossTerm("aux_logits", 0.5, name="aux"),
                ),
                joint_groups=((0, 1),),
            ),
            projection=LinearProjection(
                project=lambda h, **kw: {"logits": head(h)}, head=head
            ),
        )
        weights = mask.float()
        ti = TermInputs(
            TokenLoss("ce"), mask, weights, weights.sum(), LossContext(mask)
        )
        selection = ExecutionSelection()
        req = ExecutionRequest(
            predictions=predictions,
            terms=(ti, ti),
            labels=labels,
            teacher=None,
            outputs=lambda: predictions.projection.project(predictions.hidden),
            materialized={},
            tensors={1: aux_logits},
            frozen_head_precision="fp8",
        )
        result = compute_loss(req, (0, 1), fused=None, selection=selection)
        self.assertEqual(set(result.numerators), {0, 1})
        self.assertEqual(selection.names["0:0,1"], "split")
        self.assertEqual(selection.names["0:0"], "quantized_frozen_head_ce")
        self.assertEqual(req.materialized, {})

    def test_backward_handles_topv_only_and_disabled_topk_outputs(self):
        torch.manual_seed(37)
        hidden = (
            torch.randn(16, 64, device="cuda", dtype=torch.bfloat16) * 0.5
        ).requires_grad_()
        weight = torch.randn(128, 64, device="cuda", dtype=torch.bfloat16) * 0.1
        targets = torch.randint(0, 128, (16,), device="cuda")

        # top_k=0 marks the empty topv tensor non-differentiable.
        ce0, topv0, _, _ = quantized_frozen_head_ce_loss(
            hidden, weight, targets, precision="fp8", top_k=0
        )
        self.assertFalse(topv0.requires_grad)
        (ce0.sum() + topv0.sum()).backward()
        self.assertIsNotNone(hidden.grad)

        # Differentiating only topk_values leaves grad_ce=None under
        # set_materialize_grads(False) and must still match BF16 top-k gradients.
        hidden_topk = hidden.detach().clone().requires_grad_()
        _, topv, topi, _ = quantized_frozen_head_ce_loss(
            hidden_topk, weight, targets, precision="fp8", top_k=4
        )
        grad_topv = torch.randn_like(topv) / topv.numel()
        (topv * grad_topv).sum().backward()

        hidden_ref = hidden.detach().clone().requires_grad_()
        topv_ref = F.linear(hidden_ref, weight).float().gather(-1, topi)
        (topv_ref * grad_topv).sum().backward()
        cos_dx = F.cosine_similarity(
            hidden_topk.grad.float().flatten(),
            hidden_ref.grad.float().flatten(),
            dim=0,
        ).item()
        self.assertGreater(cos_dx, 0.995)


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.cuda.get_device_capability() >= (10, 0)
    and importlib.util.find_spec("flashinfer") is not None,
    "NVFP4 quantized frozen head requires CUDA sm>=10.0 and FlashInfer",
)
class QuantizedFrozenHeadNVFP4Test(unittest.TestCase):
    def tearDown(self):
        from specforge.losses._quantized_frozen_head_triton import _WEIGHT_CACHE

        _WEIGHT_CACHE.clear()

    def test_nvfp4_loss_and_gradients_track_bf16_reference(self):
        # E2M1 with an E4M3 scale per 16 elements rounds Gaussian data with ~10%
        # relative RMS error, so these logits are off by ~0.08 (~14% of their
        # std). A CPU emulation of the rounding over 200 seeds peaked at 0.37
        # per-row CE error, 1% mean CE error, 0.41 top-k value error and 0.39
        # reference-logit gap for the predicted token. The NVFP4 W^T in the
        # nvfp4 backward keeps dx cosine >= 0.994; nvfp4_fwd's FP8 backward
        # keeps >= 0.999. Not yet run on Blackwell.
        torch.manual_seed(29)
        for precision, min_cos_dx in (("nvfp4_fwd", 0.995), ("nvfp4", 0.985)):
            for rows, top_k in ((64, 0), (19, 5), (135, 5)):
                with self.subTest(precision=precision, rows=rows, top_k=top_k):
                    run = _run_with_bf16_reference(precision, rows, top_k)
                    torch.testing.assert_close(run.ce, run.ce_ref, rtol=0, atol=0.5)
                    self.assertLess(
                        ((run.ce.mean() - run.ce_ref.mean()) / run.ce_ref.mean())
                        .abs()
                        .item(),
                        0.02,
                    )
                    self.assertGreater(run.cos_dx, min_cos_dx)
                    if top_k:
                        torch.testing.assert_close(
                            run.topv, run.topv_ref, rtol=0, atol=0.6
                        )
                    # Near-ties flip the argmax, so require a near-best token.
                    gap = run.logits_ref.max(-1).values - run.logits_ref.gather(
                        -1, run.pred[:, None]
                    ).squeeze(-1)
                    self.assertLess(gap.max().item(), 0.6)

    def test_nvfp4_noncontiguous_weights_match_contiguous(self):
        torch.manual_seed(31)
        hidden = torch.randn(
            19, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        transposed = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16).t()
        sliced = F.pad(transposed, (0, 16))[:, :64]
        targets = torch.randint(0, 128, (19,), device="cuda")

        for precision in ("nvfp4_fwd", "nvfp4"):

            def run(w, mode=precision):
                ce, topv, topi, pred = quantized_frozen_head_ce_loss(
                    hidden, w, targets, precision=mode, top_k=3
                )
                (dx,) = torch.autograd.grad(ce.sum() + topv.sum(), hidden)
                return ce, topv, topi, pred, dx

            expected = run(transposed.contiguous())
            for layout, weight in (("transposed", transposed), ("sliced", sliced)):
                with self.subTest(precision=precision, layout=layout):
                    self.assertFalse(weight.is_contiguous())
                    torch.testing.assert_close(run(weight), expected, rtol=0, atol=0)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() >= (10, 0),
    "Blackwell NVFP4 PTX kernel tests require CUDA sm>=10.0",
)
class BlackwellNVFP4KernelsTest(unittest.TestCase):
    def test_nvfp4_gradient_quantization_and_swizzle_match_torch_reference(self):
        import triton

        from specforge.losses._quantized_frozen_head_triton import (
            _ce_grad_nvfp4_kernel,
            _next_power_of_2,
            _swizzle_sf_128x4_kernel,
            _topk_requant_nvfp4_kernel,
        )

        torch.manual_seed(71)
        rows, vocab_size, top_k = 135, 512, 5
        rows_pad = ((rows + 127) // 128) * 128
        k_tiles = vocab_size // 64
        logits = torch.randn(rows, vocab_size, device="cuda", dtype=torch.bfloat16)
        targets = torch.randint(0, vocab_size, (rows,), device="cuda")
        lse = torch.logsumexp(logits.float(), dim=-1)
        grad_ce = torch.randn(rows, device="cuda", dtype=torch.float32) * 0.05
        topi = torch.topk(logits.float(), top_k, dim=-1).indices.contiguous()
        grad_topv = torch.randn(rows, top_k, device="cuda", dtype=torch.float32) * 0.02
        amax = (grad_ce.abs().max() + grad_topv.abs().max()).clamp(min=1e-12)
        gs = ((448.0 * 6.0) / amax).float()

        out_fp4 = torch.zeros(
            (rows_pad, vocab_size // 2), device="cuda", dtype=torch.uint8
        )
        out_sf_raw = torch.zeros(
            (rows_pad, vocab_size // 16), device="cuda", dtype=torch.uint8
        )
        out_sf = torch.empty(
            (rows_pad, vocab_size // 16), device="cuda", dtype=torch.uint8
        )
        _ce_grad_nvfp4_kernel[(rows, triton.cdiv(vocab_size // 16, 32 * 8))](
            logits,
            out_fp4,
            out_sf_raw,
            targets,
            lse,
            grad_ce,
            gs,
            vocab_size,
            n_sub=32,
            iters=8,
            num_warps=4,
        )
        _swizzle_sf_128x4_kernel[(rows_pad // 128, k_tiles)](
            out_sf_raw, out_sf, vocab_size // 16, k_tiles, num_warps=4
        )
        # Verify 128x4 swizzle layout matches explicit cuDNN layout formula
        # (before the top-k kernel rewrites its blocks in place).
        raw = out_sf_raw.view(rows_pad // 128, 4, 32, k_tiles, 4)
        expected_swiz = raw.permute(0, 3, 2, 1, 4).reshape(rows_pad, vocab_size // 16)
        self.assertTrue(torch.equal(out_sf, expected_swiz))
        _topk_requant_nvfp4_kernel[(rows,)](
            logits,
            out_fp4,
            out_sf,
            targets,
            lse,
            grad_ce,
            topi,
            grad_topv,
            gs,
            vocab_size,
            k_tiles,
            top_k,
            block_k=_next_power_of_2(top_k),
            num_warps=4,
        )

        # Reference: g = grad_ce * (softmax - onehot) + grad_topv on top-k columns,
        # one E4M3 scale per 16 columns, values encoded as E2M1.
        g = grad_ce[:, None] * (
            torch.exp(logits.float() - lse[:, None])
            - F.one_hot(targets, vocab_size).float()
        )
        blocks = g.scatter_add(-1, topi, grad_topv).view(rows, vocab_size // 16, 16)
        unrounded = (blocks.abs().amax(-1) * (gs * (1.0 / 6.0))).clamp(max=448.0)
        sf = (
            out_sf.view(rows_pad // 128, k_tiles, 32, 4, 4)
            .permute(0, 3, 2, 1, 4)
            .reshape(rows_pad, vocab_size // 16)[:rows]
        )
        # Triton's approximate exp/div differ from torch in the last bits, so a
        # value on a rounding boundary may round either way.
        self.assertTrue(
            (
                (sf == _e4m3_bytes(unrounded))
                | _rounds_either_way(_e4m3_bytes, unrounded)
            ).all()
        )
        step = sf.view(torch.float8_e4m3fn).float()
        q = (blocks * torch.where(step > 0, gs / step, 0.0)[..., None]).view(
            rows, vocab_size
        )
        packed = out_fp4[:rows]
        codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).view(rows, vocab_size)
        self.assertTrue(
            ((codes == _e2m1_codes(q)) | _rounds_either_way(_e2m1_codes, q)).all()
        )


class QuantizedFrozenHeadCPUValidationTest(unittest.TestCase):
    def test_loss_rejects_bad_inputs_before_loading_kernels(self):
        inputs = {
            "hidden": torch.zeros(2, 3, 64),
            "weight": torch.zeros(128, 64),
            "targets": torch.zeros(2, 3, dtype=torch.long),
            "precision": "fp8",
        }
        for changed, error in (
            ({"precision": "int4"}, "precision must be one of"),
            ({"targets": torch.zeros(2, 2, dtype=torch.long)}, r"hidden.shape\[:-1\]"),
            ({"weight": torch.zeros(128, 48)}, r"must equal weight.shape\[1\]"),
            (
                {
                    "hidden": torch.zeros(0, 64),
                    "targets": torch.zeros(0, dtype=torch.long),
                },
                "at least one row",
            ),
            ({"weight": torch.zeros(120, 64)}, "divisible by 16"),
            ({"precision": "nvfp4", "weight": torch.zeros(96, 64)}, "divisible by 64"),
            (
                {
                    "precision": "nvfp4_fwd",
                    "hidden": torch.zeros(2, 3, 48),
                    "weight": torch.zeros(128, 48),
                },
                "divisible by 64",
            ),
            ({"weight": torch.zeros(128)}, "2D"),
            (
                {"weight": torch.zeros(128, 64, requires_grad=True)},
                "frozen weight",
            ),
            ({"top_k": -1}, "top_k must be an integer between 0 and vocab_size"),
            ({"top_k": 129}, "top_k must be an integer between 0 and vocab_size"),
            ({}, "CUDA FP16/BF16"),
        ):
            with (
                self.subTest(error=error),
                self.assertRaisesRegex(ValueError, error),
            ):
                quantized_frozen_head_ce_loss(**{**inputs, **changed})

    def setUp(self):
        # Register the built-ins before a test patches the registry.
        implementation_registrations()

    def test_token_loss_needs_a_frozen_head_implementation_at_construction(self):
        execution = {"frozen_head_precision": "fp8"}
        kl = {"terms": {"token": {"kind": "kl"}}, "execution": execution}
        for architecture, loss, found in (
            # Domino's logits term is part of a joint base/final group.
            ("DominoDraftModel", {}, r"terms \['base', 'final'\]"),
            ("DSparkDraftModel", {}, "kind='ce_l1'"),
            ("DFlash2DraftModel", {"terms": {"token": {"kind": "kl"}}}, "kind='kl'"),
        ):
            with self.subTest(architecture=architecture):
                with self.assertRaisesRegex(
                    ValueError, f"frozen_head_precision='fp8'.*'ce'.*{found}"
                ):
                    build_runtime(architecture, loss={**loss, "execution": execution})
        # Registering an implementation is enough to accept another loss.
        with patch.dict(_IMPLEMENTATIONS):
            register_implementation(
                "test_quantized_kl",
                supports=lambda request, group: None,
                losses=("kl",),
                quantizes_frozen_head=True,
            )(lambda request, group: None)
            build_runtime("DFlash2DraftModel", loss=kl)

    def test_dispatch_reserves_the_logits_term_for_frozen_head_implementations(self):
        labels = torch.tensor([[1], [3]])
        weights = torch.ones_like(labels, dtype=torch.float32)
        term = TermInputs(
            TokenLoss("ce"), weights, weights, weights.sum(), LossContext(weights)
        )
        logits = torch.randn(2, 1, 5)
        request = ExecutionRequest(
            SimpleNamespace(
                plan=LossPlan((LossTerm(), LossTerm("selector"))), projection=None
            ),
            (term, term),
            labels,
            None,
            None,
            {},
            tensors={0: logits, 1: logits},
            frozen_head_precision="fp8",
        )
        with patch.dict(_IMPLEMENTATIONS):
            register_implementation(
                "test_quantized",
                supports=lambda request, group: None,
                priority=100,
                losses=("ce",),
                quantizes_frozen_head=True,
            )(lambda request, group: None)
            self.assertEqual(
                select_implementation(request, (0,), fused=None).name,
                "test_quantized",
            )
            # The selector term and an unquantized run select as usual.
            self.assertEqual(
                select_implementation(request, (1,), fused=None).name, "reference"
            )
            unquantized = replace(request, frozen_head_precision="none")
            self.assertEqual(
                select_implementation(unquantized, (0,), fused=None).name,
                "reference",
            )
            # Empty ranks resolve the quantized kernel but evaluate the reference.
            empty_term = replace(term, mask=weights[:0], weights=weights[:0])
            empty = replace(
                request,
                terms=(empty_term, empty_term),
                labels=labels[:0],
                tensors={0: logits[:0], 1: logits[:0]},
            )
            self.assertEqual(compute_loss(empty, (0,), fused=None).numerators[0], 0)
            kl = replace(request, terms=(replace(term, loss=TokenLoss("kl")), term))
            with self.assertRaisesRegex(
                ValueError, r"frozen_head_precision='fp8' has no implementation.*\(kl\)"
            ):
                select_implementation(kl, (0,), fused=None)

            # A non-quantized joint implementation cannot claim a group containing
            # logits (regardless of term order); singleton quantized implementations
            # split the group so every term still executes.
            register_implementation(
                "test_unquantized_joint",
                supports=lambda request, group: (
                    None if len(group) == 2 else "joint only"
                ),
                priority=200,
                losses=("ce",),
                quantizes_frozen_head=False,
            )(lambda request, group: None)
            register_implementation(
                "test_quantized_singleton",
                supports=lambda request, group: (
                    None
                    if len(group) == 1
                    and request.predictions.plan.terms[group[0]].output == "logits"
                    else "requires one logits term"
                ),
                priority=150,
                losses=("ce",),
                quantizes_frozen_head=True,
            )(
                lambda request, group: compute_loss(
                    replace(request, frozen_head_precision="none"), group, fused=False
                )
            )
            del _IMPLEMENTATIONS["test_quantized"]
            for plan_terms in (
                (LossTerm("logits"), LossTerm("selector")),
                (LossTerm("selector"), LossTerm("logits")),
            ):
                joint_req = replace(
                    request,
                    predictions=SimpleNamespace(
                        plan=LossPlan(plan_terms, joint_groups=((0, 1),)),
                        projection=None,
                    ),
                )
                self.assertIsNone(select_implementation(joint_req, (0, 1), fused=None))
                split_res = compute_loss(joint_req, (0, 1), fused=None)
                self.assertEqual(set(split_res.numerators), {0, 1})

    def test_cpu_request_fails_loudly(self):
        cfg = _identity_dflash2_config()
        model = build_draft_model(cfg, dtype=torch.float32)
        model.lm_head.weight.requires_grad_(False)
        runtime = build_objective_model(
            model,
            loss={"execution": {"frozen_head_precision": "fp8"}},
            frozen_modules=[model.lm_head],
        )
        batch = training_batch(cfg)
        with self.assertRaisesRegex(ValueError, "CUDA FP16/BF16"):
            runtime(batch, step=0, total_steps=10)


if __name__ == "__main__":
    unittest.main()
