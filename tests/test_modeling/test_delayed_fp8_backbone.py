"""Tests for opt-in delayed-scale single-pass FP8 draft backbone (PR 3)."""

import copy
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn

from specforge.algorithms.objectives import build_objective_model
from specforge.modeling import build_draft_model
from specforge.modeling.draft.fp8_backbone import configure_fp8_backbone
from specforge.modeling.draft.layers.attention.gqa import GQAAttention
from specforge.modeling.draft.layers.kernels import configure_kernels
from tests.test_algorithms.test_objective_contracts import build_runtime, training_batch
from tests.test_modeling.test_canonical_dflash import count_layer_calls
from tests.test_modeling.test_canonical_dflash2 import model_inputs


def _dflash2_aligned_config():
    base, _ = build_runtime("DFlash2DraftModel", dtype=torch.bfloat16)
    return replace(
        base,
        hidden_size=64,
        vocab_size=128,
        draft_vocab_size=128,
        attention_configs={
            "full": replace(base.attention_configs["full"], head_dim=16)
        },
        spec_config=replace(
            base.spec_config,
            output_multiplier=1.0,
            final_logit_softcapping=None,
        ),
    )


def _projections(count):
    """Fresh CUDA scales for ``count`` projections of one input."""
    from specforge.modeling.draft.layers.fp8_triton import (
        DelayedFP8Projections,
        DelayedFP8Weight,
    )

    weights = tuple(DelayedFP8Weight("cuda") for _ in range(count))
    return DelayedFP8Projections(weights, "cuda")


class DelayedFP8CPUValidationTest(unittest.TestCase):
    def test_cpu_and_unaligned_configurations_fail_loudly(self):
        cfg = _dflash2_aligned_config()
        model = build_draft_model(cfg, dtype=torch.bfloat16)
        self.assertIsNone(model.delayed_scales)
        with self.assertRaisesRegex(ValueError, "CUDA FP16/BF16"):
            configure_fp8_backbone(model)
        with self.assertRaisesRegex(ValueError, "at least one"):
            configure_fp8_backbone(nn.Linear(32, 32))

    def test_drafts_it_would_only_partly_cover_are_refused(self):
        from tests.test_config.test_draft_mtp_spec import mtp_config
        from tests.test_modeling.test_canonical_dflash_layouts import mla
        from tests.test_modeling.test_canonical_dspark import deepseek_v41_model_config
        from tests.test_modeling.test_canonical_eagle3 import (
            model_config as eagle_config,
        )
        from tests.test_runtime.test_canonical_training import moe_draft_config

        for config, uncovered in (
            (mla(_dflash2_aligned_config()), "MLAAttention"),
            (deepseek_v41_model_config(), "DeepseekV4Attention, MoEFFN"),
            (moe_draft_config(), "MoEFFN"),
            (mtp_config(), "MTPInputFusion"),
            # The cached EAGLE rollout projects Q/K/V outside GQAAttention.forward.
            (eagle_config(), "AuxiliaryFeatureProjection, EagleDecoderStage"),
        ):
            with self.subTest(architecture=config.architecture, uncovered=uncovered):
                model = build_draft_model(config)
                with self.assertRaisesRegex(
                    ValueError, f"no FP8 path for {uncovered};"
                ):
                    configure_fp8_backbone(model)
                self.assertIsNone(model.delayed_scales)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9),
    "Delayed-scale FP8 backbone requires CUDA sm>=8.9",
)
class DelayedFP8BackboneCUDATest(unittest.TestCase):
    # The kernels module requires Triton, so these tests import it themselves.
    def test_quantized_transpose_matches_every_lane_including_padding(self):
        from specforge.modeling.draft.layers.fp8_triton import (
            DelayedScale,
            _delayed_quant_fp8,
        )

        for rows, cols in ((64, 128), (19, 64), (129, 256)):
            with self.subTest(rows=rows, cols=cols):
                x = torch.randn(rows, cols, device="cuda", dtype=torch.bfloat16)
                scale = DelayedScale(x.device)
                q, qt = _delayed_quant_fp8(x, scale.value, scale.amax)
                torch.testing.assert_close(q.float(), qt.t().float(), atol=0, rtol=0)
                self.assertEqual(q[rows:].float().count_nonzero().item(), 0)
        # Multi-CTA contention on the 64 amax buckets must keep q and qt bit-equal.
        x_big = torch.randn(4096, 2048, device="cuda", dtype=torch.bfloat16)
        scale_big = DelayedScale(x_big.device)
        for _ in range(16):
            scale_big.amax.zero_()
            q_big, qt_big = _delayed_quant_fp8(x_big, scale_big.value, scale_big.amax)
            torch.testing.assert_close(
                q_big.view(torch.uint8),
                qt_big.t().view(torch.uint8),
                atol=0,
                rtol=0,
            )
        # A NaN lane must surface in amax rather than dropping out of atomic_max.
        bad = torch.zeros(16, 16, device="cuda", dtype=torch.bfloat16)
        bad[3, 5] = float("nan")
        bad_scale = DelayedScale(bad.device)
        _delayed_quant_fp8(bad, bad_scale.value, bad_scale.amax)
        self.assertFalse(torch.isfinite(bad_scale.amax.amax()).item())

    def test_delayed_fp8_linear_parity_bias_and_dead_dx_skip(self):
        from specforge.modeling.draft.layers.fp8_triton import delayed_fp8_linear

        torch.manual_seed(101)
        for rows, use_bias, req_x_grad in (
            (64, False, True),
            (19, True, True),
            (32, False, False),
        ):
            with self.subTest(rows=rows, bias=use_bias, req_x_grad=req_x_grad):
                lin = nn.Linear(
                    128, 64, bias=use_bias, device="cuda", dtype=torch.bfloat16
                )
                lin_ref = copy.deepcopy(lin)
                projection = _projections(1)
                weight_state = projection.weights[0]

                x = torch.randn(
                    rows, 128, device="cuda", dtype=torch.bfloat16
                ).requires_grad_(req_x_grad)
                x_ref = x.detach().clone().requires_grad_(req_x_grad)

                y = delayed_fp8_linear(x, lin, projection)
                y_ref = lin_ref(x_ref)
                grad_out = torch.randn_like(y)
                y.backward(grad_out)
                y_ref.backward(grad_out)

                cos_y = F.cosine_similarity(
                    y.float().flatten(), y_ref.float().flatten(), dim=0
                ).item()
                self.assertGreater(cos_y, 0.995)

                cos_dw = F.cosine_similarity(
                    lin.weight.grad.float().flatten(),
                    lin_ref.weight.grad.float().flatten(),
                    dim=0,
                ).item()
                self.assertGreater(cos_dw, 0.995)

                if req_x_grad:
                    self.assertIsNotNone(weight_state._wqt)
                    cos_dx = F.cosine_similarity(
                        x.grad.float().flatten(), x_ref.grad.float().flatten(), dim=0
                    ).item()
                    self.assertGreater(cos_dx, 0.995)
                else:
                    # Dead-dX skip: transpose of weight is never allocated/computed.
                    self.assertIsNone(x.grad)
                    self.assertIsNone(weight_state._wqt)
                if use_bias:
                    torch.testing.assert_close(
                        lin.bias.grad, lin_ref.bias.grad, rtol=1e-2, atol=1e-2
                    )

    def test_delayed_fp8_multi_linear_and_fused_swiglu_down_parity(self):
        from specforge.modeling.draft.layers.fp8_triton import (
            delayed_fp8_multi_linear,
            fused_swiglu_down_fp8,
        )

        torch.manual_seed(107)
        rows, hidden_size, inter_size = 23, 128, 256
        for use_bias in (False, True):
            with self.subTest(bias=use_bias):
                gate_proj = nn.Linear(
                    hidden_size,
                    inter_size,
                    bias=use_bias,
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                up_proj = nn.Linear(
                    hidden_size,
                    inter_size,
                    bias=use_bias,
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                down_proj = nn.Linear(
                    inter_size,
                    hidden_size,
                    bias=use_bias,
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                gate_ref = copy.deepcopy(gate_proj)
                up_ref = copy.deepcopy(up_proj)
                down_ref = copy.deepcopy(down_proj)

                x = torch.randn(
                    rows,
                    hidden_size,
                    device="cuda",
                    dtype=torch.bfloat16,
                    requires_grad=True,
                )
                x_ref = x.detach().clone().requires_grad_()

                gate, up = delayed_fp8_multi_linear(
                    x, (gate_proj, up_proj), _projections(2)
                )
                out = fused_swiglu_down_fp8(gate, up, down_proj, _projections(1))

                out_ref = down_ref(F.silu(gate_ref(x_ref)) * up_ref(x_ref))

                grad_out = torch.randn_like(out)
                out.backward(grad_out)
                out_ref.backward(grad_out)

                self.assertGreater(
                    F.cosine_similarity(
                        out.float().flatten(), out_ref.float().flatten(), dim=0
                    ).item(),
                    0.99,
                )
                self.assertGreater(
                    F.cosine_similarity(
                        x.grad.float().flatten(), x_ref.grad.float().flatten(), dim=0
                    ).item(),
                    0.99,
                )
                for name, mod, mod_ref in (
                    ("gate", gate_proj, gate_ref),
                    ("up", up_proj, up_ref),
                    ("down", down_proj, down_ref),
                ):
                    cos = F.cosine_similarity(
                        mod.weight.grad.float().flatten(),
                        mod_ref.weight.grad.float().flatten(),
                        dim=0,
                    ).item()
                    self.assertGreater(cos, 0.99, msg=f"{name} grad cos={cos}")
                if use_bias:
                    torch.testing.assert_close(
                        down_proj.bias.grad,
                        down_ref.bias.grad,
                        rtol=1e-2,
                        atol=1e-2,
                    )

    def test_no_grad_forward_skips_the_transposed_copies(self):
        from specforge.modeling.draft.layers import fp8_triton

        lin = nn.Linear(64, 64, bias=False, device="cuda", dtype=torch.bfloat16)
        projection = _projections(1)
        x = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        with patch.object(
            fp8_triton, "_delayed_quant_fp8", wraps=fp8_triton._delayed_quant_fp8
        ) as quantize:
            with torch.no_grad():
                fp8_triton.delayed_fp8_linear(x, lin, projection)
            self.assertEqual(
                [call.kwargs["need_t"] for call in quantize.call_args_list],
                [False, False],
            )
            fp8_triton.delayed_fp8_linear(x, lin, projection).sum().backward()
        self.assertIsNotNone(lin.weight.grad)
        self.assertIsNotNone(x.grad)

    def test_weight_cache_reuse_across_accum_and_invalidation_on_step(self):
        from specforge.modeling.draft.layers.fp8_triton import delayed_fp8_linear

        torch.manual_seed(113)
        lin = nn.Linear(64, 64, bias=False, device="cuda", dtype=torch.bfloat16)
        opt = torch.optim.AdamW(lin.parameters(), lr=1e-2)
        projection = _projections(1)
        weight_state = projection.weights[0]
        x = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)

        # Microbatch 1 populates weight cache.
        delayed_fp8_linear(x, lin, projection).sum().backward()
        cached_wq = weight_state._wq
        self.assertIsNotNone(cached_wq)

        # Microbatch 2 (before opt.step) reuses the exact cached FP8 weight tensor.
        delayed_fp8_linear(x, lin, projection).sum().backward()
        self.assertIs(weight_state._wq, cached_wq)

        # Optimizer step mutates weight._version -> automatic cache invalidation.
        opt.step()
        opt.zero_grad()
        delayed_fp8_linear(x, lin, projection).sum().backward()
        self.assertIsNot(weight_state._wq, cached_wq)

    def test_activation_checkpointing_recomputes_with_the_same_scales(self):
        # Recompute quantizes with the scales the first forward set, and its
        # maxima are a max over the same values again.
        torch.manual_seed(131)
        cfg = _dflash2_aligned_config()
        plain = build_draft_model(cfg, device="cuda", dtype=torch.bfloat16)
        checkpointed = copy.deepcopy(plain)
        checkpointed.gradient_checkpointing_enable()
        calls = count_layer_calls(checkpointed)
        args, _ = model_inputs(cfg, device="cuda", dtype=torch.bfloat16)
        outputs = []
        for model in (plain, checkpointed):
            configure_fp8_backbone(model)
            outputs.append(model(*args).logits)
        grad = torch.randn_like(outputs[0])
        for output in outputs:
            output.backward(grad)

        self.assertEqual(calls, [2] * checkpointed.backbone.num_layers)
        torch.testing.assert_close(outputs[1], outputs[0], rtol=0, atol=0)
        checkpointed_parameters = dict(checkpointed.named_parameters())
        for name, parameter in plain.named_parameters():
            other = checkpointed_parameters[name]
            self.assertEqual(parameter.grad is None, other.grad is None, name)
            if parameter.grad is not None:
                torch.testing.assert_close(
                    other.grad, parameter.grad, rtol=0, atol=0, msg=name
                )
        torch.testing.assert_close(
            checkpointed.delayed_scales.maxima(),
            plain.delayed_scales.maxima(),
            rtol=0,
            atol=0,
        )

    def test_full_three_pr_stack_state_dict_parity_and_training_convergence(self):
        torch.manual_seed(127)
        cfg = _dflash2_aligned_config()
        model_bf16 = build_draft_model(cfg, device="cuda", dtype=torch.bfloat16)
        for name in cfg.target_bindings:
            model_bf16.get_submodule(name).load_target_weight(
                torch.randn(
                    cfg.vocab_size, cfg.hidden_size, device="cuda", dtype=torch.bfloat16
                )
                * 0.05
            )
        model_bf16.lm_head.weight.requires_grad_(False)
        model_fp8 = copy.deepcopy(model_bf16)

        configure_kernels(
            model_fp8,
            use_liger=False,
            use_fused_conv=True,
            use_fused_qknorm_rope=True,
            use_fused_rmsnorm=True,
        )
        configure_fp8_backbone(model_fp8)
        self.assertIsNone(model_bf16.delayed_scales)
        scales = model_fp8.delayed_scales
        # Per layer: q, k, v, o, gate, up and down weights; hidden, context,
        # attention-output, FFN and SwiGLU inputs; nine output gradients. The
        # target-feature fusion adds a weight, an input and a gradient.
        layers = model_fp8.backbone.num_layers
        self.assertEqual(len(scales.weights), 7 * layers + 1)
        self.assertEqual(len(scales.scales), 21 * layers + 3)
        for attention in model_fp8.modules():
            if isinstance(attention, GQAAttention):
                hidden, context, _ = attention._fp8_projections
                # The context projections reuse the k_proj and v_proj states.
                self.assertEqual(hidden.weights[1:], context.weights)

        # State dict keys must be 100% identical to BF16 model.
        self.assertEqual(
            set(model_fp8.state_dict().keys()), set(model_bf16.state_dict().keys())
        )

        rt_bf16 = build_objective_model(model_bf16, frozen_modules=[model_bf16.lm_head])
        rt_fp8 = build_objective_model(
            model_fp8,
            loss={"execution": {"frozen_head_precision": "fp8"}},
            frozen_modules=[model_fp8.lm_head],
        )
        batch = {
            k: (
                v.to(device="cuda", dtype=torch.bfloat16)
                if v.is_floating_point()
                else v.to("cuda")
            )
            for k, v in training_batch(cfg).items()
        }

        opt_bf16 = torch.optim.AdamW(
            [p for p in model_bf16.parameters() if p.requires_grad], lr=5e-3
        )
        opt_fp8 = torch.optim.AdamW(
            [p for p in model_fp8.parameters() if p.requires_grad], lr=5e-3
        )

        ce_bf16 = []
        ce_fp8 = []
        for step in range(8):
            opt_bf16.zero_grad()
            torch.manual_seed(200)
            res_b = rt_bf16(batch, step=step, total_steps=10)
            res_b.loss.backward()
            opt_bf16.step()
            self.assertTrue(torch.isfinite(res_b.loss))
            ce_bf16.append(
                (res_b.ratios["ce_loss"][0] / res_b.ratios["ce_loss"][1]).item()
            )

            opt_fp8.zero_grad()
            torch.manual_seed(200)
            res_f = rt_fp8(batch, step=step, total_steps=10)
            res_f.loss.backward()
            opt_fp8.step()
            scales.update(scales.maxima())
            self.assertTrue(torch.isfinite(res_f.loss))
            ce_fp8.append(
                (res_f.ratios["ce_loss"][0] / res_f.ratios["ce_loss"][1]).item()
            )

        # Every step tracks the BF16 CE trajectory tightly and reduces loss cleanly.
        for step, (cb, cf) in enumerate(zip(ce_bf16, ce_fp8)):
            self.assertAlmostEqual(
                cf, cb, delta=0.06, msg=f"step {step}: fp8_ce={cf} vs bf16_ce={cb}"
            )
        self.assertLess(ce_fp8[-1], ce_fp8[0] - 0.5)
        self.assertLess(ce_bf16[-1], ce_bf16[0] - 0.5)
        # State dict keys remain identical after scale updates and training steps.
        self.assertEqual(
            set(model_fp8.state_dict().keys()), set(model_bf16.state_dict().keys())
        )


if __name__ == "__main__":
    unittest.main()
