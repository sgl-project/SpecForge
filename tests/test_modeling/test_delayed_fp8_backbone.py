"""Tests for opt-in delayed-scale single-pass FP8 draft backbone (PR 3)."""

import copy
import unittest
from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import nn

from specforge.algorithms.objectives import build_objective_model
from specforge.modeling import build_draft_model
from specforge.modeling.draft.layers.fp8_triton import (
    DelayedFP8State,
    _SharedInputScale,
    collect_fp8_states,
    delayed_fp8_linear,
    delayed_fp8_multi_linear,
    fused_swiglu_down_fp8,
    step_fp8_scales,
)
from specforge.modeling.draft.layers.kernels import (
    configure_kernels,
    fp8_backbone_enabled,
)
from tests.test_algorithms.test_objective_contracts import build_runtime, training_batch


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


class DelayedFP8CPUValidationTest(unittest.TestCase):
    def test_cpu_and_unaligned_configurations_fail_loudly(self):
        cfg = _dflash2_aligned_config()
        model = build_draft_model(cfg, dtype=torch.bfloat16)
        self.assertFalse(fp8_backbone_enabled(model))
        with self.assertRaisesRegex(ValueError, "CUDA FP16/BF16"):
            configure_kernels(model, fp8_backbone=True)
        with self.assertRaisesRegex(ValueError, "at least one"):
            configure_kernels(nn.Linear(32, 32), fp8_backbone=True)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9),
    "Delayed-scale FP8 backbone requires CUDA sm>=8.9",
)
class DelayedFP8BackboneCUDATest(unittest.TestCase):
    def test_delayed_fp8_linear_parity_bias_and_dead_dx_skip(self):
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
                state = DelayedFP8State("cuda")

                x = torch.randn(
                    rows, 128, device="cuda", dtype=torch.bfloat16
                ).requires_grad_(req_x_grad)
                x_ref = x.detach().clone().requires_grad_(req_x_grad)

                y = delayed_fp8_linear(x, lin, state)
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
                    self.assertIsNotNone(state._wqt_cache)
                    cos_dx = F.cosine_similarity(
                        x.grad.float().flatten(), x_ref.grad.float().flatten(), dim=0
                    ).item()
                    self.assertGreater(cos_dx, 0.995)
                else:
                    # Dead-dX skip: transpose of weight is never allocated/computed.
                    self.assertIsNone(x.grad)
                    self.assertIsNone(state._wqt_cache)
                if use_bias:
                    torch.testing.assert_close(
                        lin.bias.grad, lin_ref.bias.grad, rtol=1e-2, atol=1e-2
                    )

    def test_delayed_fp8_multi_linear_and_fused_swiglu_down_parity(self):
        torch.manual_seed(107)
        rows, hidden_size, inter_size = 23, 128, 256
        gate_proj = nn.Linear(
            hidden_size, inter_size, bias=False, device="cuda", dtype=torch.bfloat16
        )
        up_proj = nn.Linear(
            hidden_size, inter_size, bias=False, device="cuda", dtype=torch.bfloat16
        )
        down_proj = nn.Linear(
            inter_size, hidden_size, bias=False, device="cuda", dtype=torch.bfloat16
        )
        gate_ref = copy.deepcopy(gate_proj)
        up_ref = copy.deepcopy(up_proj)
        down_ref = copy.deepcopy(down_proj)

        shared_x = _SharedInputScale.create("cuda")
        st_gate = DelayedFP8State("cuda")
        st_up = DelayedFP8State("cuda")
        st_down = DelayedFP8State("cuda")

        x = torch.randn(
            rows, hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        x_ref = x.detach().clone().requires_grad_()

        gate, up = delayed_fp8_multi_linear(
            x, (gate_proj, up_proj), (st_gate, st_up), shared_x
        )
        out = fused_swiglu_down_fp8(gate, up, down_proj, st_down)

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
        for name, p, p_ref in (
            ("gate", gate_proj.weight, gate_ref.weight),
            ("up", up_proj.weight, up_ref.weight),
            ("down", down_proj.weight, down_ref.weight),
        ):
            cos = F.cosine_similarity(
                p.grad.float().flatten(), p_ref.grad.float().flatten(), dim=0
            ).item()
            self.assertGreater(cos, 0.99, msg=f"{name} grad cos={cos}")

    def test_weight_cache_reuse_across_accum_and_invalidation_on_step(self):
        torch.manual_seed(113)
        lin = nn.Linear(64, 64, bias=False, device="cuda", dtype=torch.bfloat16)
        opt = torch.optim.AdamW(lin.parameters(), lr=1e-2)
        state = DelayedFP8State("cuda")
        x = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)

        # Microbatch 1 populates weight cache.
        delayed_fp8_linear(x, lin, state).sum().backward()
        cached_wq = state._wq_cache
        self.assertIsNotNone(cached_wq)

        # Microbatch 2 (before opt.step) reuses the exact cached FP8 weight tensor.
        delayed_fp8_linear(x, lin, state).sum().backward()
        self.assertIs(state._wq_cache, cached_wq)

        # Optimizer step mutates weight._version -> automatic cache invalidation.
        opt.step()
        opt.zero_grad()
        delayed_fp8_linear(x, lin, state).sum().backward()
        self.assertIsNot(state._wq_cache, cached_wq)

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
            use_liger=True,
            use_fused_conv=True,
            use_fused_qknorm_rope=True,
            fp8_backbone=True,
        )
        self.assertTrue(fp8_backbone_enabled(model_fp8))
        states, shared = collect_fp8_states(model_fp8)
        self.assertGreater(len(states), 0)
        self.assertGreater(len(shared), 0)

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
            updated = step_fp8_scales(model_fp8)
            self.assertEqual(updated, len(states))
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
        # Disabling fp8_backbone clears all attached bundles cleanly.
        configure_kernels(model_fp8, fp8_backbone=False)
        self.assertFalse(fp8_backbone_enabled(model_fp8))


if __name__ == "__main__":
    unittest.main()
