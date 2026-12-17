"""MoE FFN: parity with Transformers, the router contract, the width probe."""

import unittest

import torch
import torch.nn.functional as F
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import (
    Qwen3_5MoeTextConfig,
)
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
    Qwen3_5MoeSparseMoeBlock,
)

from specforge.config.draft.mlp import MoEExpertSpec, MoEFFNSpec, MoERouterSpec
from specforge.modeling.draft.layers.inputs import MoEOutput
from specforge.modeling.draft.layers.kernels import configure_kernels, liger_hidden_act
from specforge.modeling.draft.layers.mlp import MoEFFN
from specforge.modeling.draft.layers.mlp.moe import (
    RoutedExperts,
    SharedExpert,
    TopKRouter,
)

# Widths are multiples of 8: F.grouped_mm needs 16-byte strides in every dtype.
H = 32
CUDA = torch.cuda.is_available()


def router_spec(**overrides):
    values = {
        "scoring": "softmax",
        "normalize_top_k": True,
        "route_scale": 1.0,
        "expert_bias": False,
    }
    return MoERouterSpec(**{**values, **overrides})


def expert_spec(intermediate_size=32, hidden_act="silu", gated=True, swiglu_limit=None):
    return MoEExpertSpec(
        intermediate_size=intermediate_size,
        hidden_act=hidden_act,
        gated=gated,
        swiglu_limit=swiglu_limit,
    )


def moe_spec(**overrides):
    values = {
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "experts": expert_spec(),
        "shared_expert": None,
        "shared_expert_gate": False,
        "router": router_spec(),
    }
    return MoEFFNSpec(**{**values, **overrides})


def qwen_spec(**overrides):
    """Qwen3.5-MoE's block: renormalized softmax top-k, a sigmoid-gated shared expert."""
    return moe_spec(
        shared_expert=expert_spec(),
        shared_expert_gate=True,
        **overrides,
    )


class MoEFFNTest(unittest.TestCase):
    @staticmethod
    def _run(module, x, upstream):
        inputs = x.detach().clone().requires_grad_()
        output = module(inputs)
        output.backward(upstream)
        grads = {name: p.grad for name, p in module.named_parameters()}
        return output.detach(), inputs.grad, grads

    def _assert_qwen_parity(self, device, dtypes):
        config = Qwen3_5MoeTextConfig(
            hidden_size=H,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            num_experts=4,
            num_experts_per_tok=2,
            hidden_act="silu",
        )
        torch.manual_seed(0)
        reference = Qwen3_5MoeSparseMoeBlock(config).to(device)
        with torch.no_grad():
            for parameter in reference.parameters():
                parameter.normal_(std=0.2)  # the router starts at zero
        weights = {k: v.clone() for k, v in reference.state_dict().items()}
        x = torch.randn(2, 5, H, device=device)
        upstream = torch.randn(2, 5, H, device=device)
        truth = self._run(reference, x, upstream)
        for dtype in dtypes:
            with self.subTest(dtype=dtype):
                expected = Qwen3_5MoeSparseMoeBlock(config).to(device, dtype)
                expected.load_state_dict({k: v.to(dtype) for k, v in weights.items()})
                actual = MoEFFN(qwen_spec(), hidden_size=H, device=device, dtype=dtype)
                actual.load_state_dict(expected.state_dict(), strict=True)
                self.assertEqual(set(actual.state_dict()), set(expected.state_dict()))
                left = self._run(expected, x.to(dtype), upstream.to(dtype))
                right = self._run(actual, x.to(dtype), upstream.to(dtype))
                for name, theirs, ours, exact in (
                    ("output", left[0], right[0], truth[0]),
                    ("input grad", left[1], right[1], truth[1]),
                    *(
                        (key, left[2][key], right[2][key], truth[2][key])
                        for key in left[2]
                    ),
                ):
                    self.assertEqual(ours.dtype, theirs.dtype, name)
                    if dtype == torch.float32:
                        # Measured 7e-7 on outputs and 4e-6 on parameter gradients:
                        # Transformers weights each expert after its down projection
                        # and accumulates per expert; the fused path weights before
                        # it and sums once.
                        torch.testing.assert_close(
                            ours, theirs, rtol=1e-5, atol=1e-5, msg=name
                        )
                        continue
                    # In bf16 the two also differ by where they round, so compare
                    # each to the fp32 computation: the fused path must stay as
                    # close as Transformers' own bf16 result (measured 1.2x at most).
                    gap = (ours.float() - exact).abs().max().item()
                    bound = (theirs.float() - exact).abs().max().item()
                    self.assertLessEqual(gap, 2 * bound + 1e-6, name)

    def test_cpu_parity_with_qwen3_5_moe(self):
        self._assert_qwen_parity("cpu", (torch.float32, torch.bfloat16))

    @unittest.skipUnless(CUDA, "CUDA is required")
    def test_cuda_parity_with_qwen3_5_moe(self):
        self._assert_qwen_parity("cuda", (torch.float32, torch.bfloat16))

    def _assert_empty_expert_gets_no_gradient(self, device, dtype):
        experts = RoutedExperts(
            expert_spec(intermediate_size=16),
            num_experts=3,
            hidden_size=H,
            device=device,
            dtype=dtype,
        )
        experts.reset_draft_parameters(initializer_range=0.2)
        x = torch.randn(6, H, device=device, dtype=dtype, requires_grad=True)
        indices = torch.tensor([[0, 2]] * 6, device=device)  # expert 1 is empty
        weights = torch.rand(6, 2, device=device)
        output = experts(x, indices, weights)
        output.square().sum().backward()
        self.assertEqual(output.dtype, torch.float32)
        self.assertEqual(tuple(x.grad.shape), (6, H))
        self.assertEqual(experts.gate_up_proj.grad[1].abs().sum().item(), 0.0)
        self.assertEqual(experts.down_proj.grad[1].abs().sum().item(), 0.0)
        self.assertGreater(experts.gate_up_proj.grad[0].abs().sum().item(), 0.0)

    def test_cpu_empty_expert_gets_no_gradient(self):
        self._assert_empty_expert_gets_no_gradient("cpu", torch.float32)

    @unittest.skipUnless(CUDA, "CUDA is required")
    def test_cuda_empty_expert_gets_no_gradient(self):
        self._assert_empty_expert_gets_no_gradient("cuda", torch.bfloat16)

    def test_router_contract(self):
        spec = router_spec(scoring="sigmoid", route_scale=2.0, expert_bias=True)
        router = TopKRouter(spec, num_experts=4, hidden_size=H, top_k=2)
        router.reset_draft_parameters(initializer_range=0.2)
        self.assertEqual(router.expert_bias.dtype, torch.float32)
        self.assertEqual(torch.count_nonzero(router.expert_bias).item(), 0)
        x = torch.randn(5, H)
        scores, indices, weights = router(x)
        self.assertEqual(tuple(scores.shape), (5, 4))
        self.assertEqual(tuple(indices.shape), (5, 2))
        self.assertEqual((scores.dtype, weights.dtype), (torch.float32, torch.float32))
        # Renormalized then scaled: every row of weights sums to route_scale.
        torch.testing.assert_close(weights.sum(-1), torch.full((5,), 2.0))
        # The bias shifts the choice only; the weights come from the unshifted scores.
        with torch.no_grad():
            router.expert_bias[0] = 10.0
        _, shifted, shifted_weights = router(x)
        self.assertTrue((shifted == 0).any(-1).all())
        torch.testing.assert_close(shifted_weights.sum(-1), torch.full((5,), 2.0))
        self.assertTrue((shifted_weights <= 2.0).all())
        router.validate_draft_state()
        state = dict(router.state_dict())
        self.assertEqual(sorted(state), ["expert_bias", "weight"])
        router.validate_export_state(state)
        for bad, message in (
            ({"weight": state["weight"]}, "router state"),
            ({**state, "expert_bias": state["expert_bias"].bfloat16()}, "fp32"),
            ({**state, "extra": torch.zeros(1)}, "router state"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                router.validate_export_state(bad)
        router.to(torch.bfloat16)
        self.assertEqual(router.weight.dtype, torch.bfloat16)
        self.assertEqual(router.expert_bias.dtype, torch.float32)
        router.validate_draft_state()
        # One DeepSeek-V3 step: under-used experts move up, the delta is zero-mean.
        before = router.expert_bias.clone()
        router.update_expert_bias(torch.tensor([10.0, 0.0, 0.0, 0.0]), rate=0.01)
        delta = router.expert_bias - before
        torch.testing.assert_close(delta, torch.tensor([-0.015, 0.005, 0.005, 0.005]))
        router.update_expert_bias(torch.tensor([10.0, 0.0, 0.0, 0.0]), rate=0.0)
        torch.testing.assert_close(router.expert_bias, before + delta)
        router.expert_bias = None
        with self.assertRaisesRegex(ValueError, "disagrees"):
            router.validate_draft_state()
        plain = TopKRouter(router_spec(), num_experts=4, hidden_size=H, top_k=1)
        self.assertIsNone(plain.expert_bias)
        plain.validate_draft_state()
        plain.validate_export_state(dict(plain.state_dict()))
        self.assertEqual(sorted(plain.state_dict()), ["weight"])

    def test_sqrtsoftplus_gradient_where_softplus_underflows(self):
        """fp32 softplus is 0 below about -104, where sqrt's own backward divides 0 by 0."""
        logits = [-150.0, -110.0, -104.0, -60.0, -20.5, -20.0, -19.5, -3.0, 4.0, 25.0]
        exact = torch.tensor(logits, dtype=torch.float64, requires_grad=True)
        F.softplus(exact).sqrt().sum().backward()
        for device in ("cpu", "cuda") if CUDA else ("cpu",):
            with self.subTest(device=device):

                def run(row, **spec):
                    router = TopKRouter(
                        router_spec(scoring="sqrtsoftplus", **spec),
                        num_experts=len(row),
                        hidden_size=H,
                        top_k=2,
                        device=device,
                    )
                    with torch.no_grad():
                        router.weight.zero_()
                        router.weight[:, 0] = torch.tensor(row)
                    x = torch.zeros(1, H, device=device)
                    x[0, 0] = 1.0  # the logits are the first column of the weight
                    x.requires_grad_()
                    scores, _, weights = router(x)
                    return router, x, scores, weights

                router, _, scores, _ = run(logits)
                scores.sum().backward()
                expected = F.softplus(torch.tensor(logits, device=device)).sqrt()
                torch.testing.assert_close(scores[0], expected, rtol=0, atol=0)
                torch.testing.assert_close(
                    router.weight.grad[:, 0],
                    exact.grad.float().to(device),
                    rtol=1e-5,
                    atol=0,
                )
                # Underflow on the two unselected experts, then on every expert.
                for row, unselected in (
                    ([-110.0, -110.0, 0.5, 1.0], 2),
                    ([-110.0] * 4, 0),
                ):
                    router, x, _, weights = run(row, normalize_top_k=True)
                    weights.sum().backward()
                    self.assertTrue(torch.isfinite(router.weight.grad).all(), row)
                    self.assertTrue(torch.isfinite(x.grad).all(), row)
                    gradient = router.weight.grad[:unselected]
                    self.assertEqual(gradient.abs().sum().item(), 0.0, row)

    def test_return_routing_opt_in_contract(self):
        module = MoEFFN(qwen_spec(), hidden_size=H)
        x = torch.randn(2, 3, H)
        plain = module(x)
        self.assertIsInstance(plain, torch.Tensor)
        routed = module(x, return_routing=True)
        self.assertIsInstance(routed, MoEOutput)
        torch.testing.assert_close(routed.update, plain, rtol=0, atol=0)
        self.assertEqual(tuple(routed.routing.expert_ids.shape), (6, 2))
        self.assertEqual(tuple(routed.routing.scores.shape), (6, 4))
        self.assertEqual(routed.routing.scores.dtype, torch.float32)

    def test_empty_input_runs_forward_and_backward(self):
        """Zero tokens: a [0, H] update, [0, K] routing when requested, and zero gradients."""
        cases = [("cpu", torch.float32)]
        if CUDA:
            cases += [("cuda", torch.float32), ("cuda", torch.bfloat16)]
        for device, dtype in cases:
            with self.subTest(device=device, dtype=dtype):
                module = MoEFFN(qwen_spec(), hidden_size=H, device=device, dtype=dtype)
                x = torch.empty(0, H, device=device, dtype=dtype, requires_grad=True)
                self.assertEqual(tuple(module(x).shape), (0, H))
                output = module(x, return_routing=True)
                self.assertEqual(tuple(output.update.shape), (0, H))
                self.assertEqual(tuple(output.routing.expert_ids.shape), (0, 2))
                self.assertEqual(tuple(output.routing.scores.shape), (0, 4))
                (output.update.sum() + output.routing.scores.sum()).backward()
                self.assertEqual(tuple(x.grad.shape), (0, H))
                for name, parameter in module.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertEqual(parameter.grad.abs().sum().item(), 0.0, name)

    def test_ungated_shared_expert_forward_and_backward(self):
        torch.manual_seed(0)
        expert = SharedExpert(
            expert_spec(intermediate_size=16, hidden_act="relu2", gated=False),
            hidden_size=H,
        )
        self.assertIsNone(expert.gate_proj)
        x = torch.randn(3, 4, H, requires_grad=True)
        output = expert(x)
        expected = expert.down_proj(torch.relu(expert.up_proj(x)).square())
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        output.sum().backward()
        self.assertIsNotNone(x.grad)
        for name, param in expert.named_parameters():
            self.assertIsNotNone(param.grad, name)

    def test_deepseek_v4_scoring_and_swiglu_limit_match_the_inference_moe(self):
        """sqrtsoftplus routing and the SwiGLU clamp against DeepSeek-V4.1's per-expert MoE."""
        torch.manual_seed(0)
        limit, width = 0.5, 16
        spec = moe_spec(
            experts=expert_spec(width, swiglu_limit=limit),
            shared_expert=expert_spec(width, swiglu_limit=limit),
            router=router_spec(
                scoring="sqrtsoftplus", route_scale=1.5, expert_bias=True
            ),
        )
        master = MoEFFN(spec, hidden_size=H)
        with torch.no_grad():
            for parameter in master.parameters():
                parameter.normal_(std=0.2)  # wide enough for the clamp to bind
            master.gate.expert_bias.normal_(std=0.1)
        x = torch.randn(2, 5, H)
        upstream = torch.randn(2, 5, H)

        def expert(gate_proj, up_proj, down_proj, hidden):
            gate = F.linear(hidden, gate_proj).clamp(max=limit)
            up = F.linear(hidden, up_proj).clamp(min=-limit, max=limit)
            return F.linear(F.silu(gate) * up, down_proj)

        def reference(module, hidden):
            tokens = hidden.reshape(-1, H)
            logits = F.linear(tokens, module.gate.weight).float()
            scores = F.softplus(logits).sqrt()
            indices = (scores + module.gate.expert_bias).topk(2, dim=-1).indices
            weights = scores.gather(-1, indices)
            weights = 1.5 * weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
            shared = module.shared_expert
            out = expert(
                shared.gate_proj.weight,
                shared.up_proj.weight,
                shared.down_proj.weight,
                tokens,
            ).float()
            for index in range(spec.num_experts):
                rows, slots = torch.where(indices == index)
                gate_up = module.experts.gate_up_proj[index]
                routed = expert(
                    gate_up[:width],
                    gate_up[width:],
                    module.experts.down_proj[index],
                    tokens[rows],
                )
                out = out.index_add(0, rows, weights[rows, slots, None] * routed)
            return out.to(hidden.dtype).view(hidden.shape)

        def run(module, forward):
            module.zero_grad()
            weight = module.gate.weight
            inputs = x.to(weight.device, weight.dtype, copy=True).requires_grad_()
            output = forward(inputs)
            output.backward(upstream.to(output))
            grads = {name: p.grad.clone() for name, p in module.named_parameters()}
            return output.detach(), inputs.grad, grads

        truth = run(master, master)
        cases = [("cpu", torch.float32)]
        if CUDA:
            cases += [("cuda", torch.float32), ("cuda", torch.bfloat16)]
        for device, dtype in cases:
            with self.subTest(device=device, dtype=dtype):
                module = MoEFFN(spec, hidden_size=H, device=device, dtype=dtype)
                module.load_state_dict(master.state_dict())
                ours = run(module, module)
                theirs = run(module, lambda hidden: reference(module, hidden))
                for name, mine, other, exact in (
                    ("output", ours[0], theirs[0], truth[0]),
                    ("input grad", ours[1], theirs[1], truth[1]),
                    *(
                        (key, ours[2][key], theirs[2][key], truth[2][key])
                        for key in theirs[2]
                    ),
                ):
                    if dtype == torch.float32:
                        torch.testing.assert_close(
                            mine, other, rtol=1e-5, atol=1e-5, msg=name
                        )
                        continue
                    # bf16 rounds elsewhere: each against fp32 (measured 1.0x here)
                    gap = (mine.float().cpu() - exact).abs().max().item()
                    bound = (other.float().cpu() - exact).abs().max().item()
                    self.assertLessEqual(gap, 2 * bound + 1e-6, name)
                inputs = x.to(device, dtype)
                _, _, weights = module.gate(inputs.reshape(-1, H))
                torch.testing.assert_close(
                    weights.sum(-1), torch.full((10,), 1.5, device=device)
                )
                # The clamp binds here: the same weights without a limit give another output.
                unclamped = MoEFFN(
                    moe_spec(
                        experts=expert_spec(width),
                        shared_expert=expert_spec(width),
                        router=spec.router,
                    ),
                    hidden_size=H,
                    device=device,
                    dtype=dtype,
                )
                unclamped.load_state_dict(module.state_dict())
                difference = (unclamped(inputs) - ours[0]).abs().max().item()
                self.assertGreater(difference, 1e-3)
                # A fused SwiGLU kernel receives the clamped gate and up.
                seen = []
                module.shared_expert.liger_swiglu = lambda gate, up: (
                    seen.append((gate, up)) or F.silu(gate) * up
                )
                torch.testing.assert_close(module(inputs), ours[0], rtol=0, atol=0)
                self.assertLessEqual(seen[0][0].max().item(), limit)
                self.assertLessEqual(seen[0][1].abs().max().item(), limit)

    def test_configure_kernels_probes_the_expert_widths(self):
        aligned = torch.nn.Sequential(
            MoEFFN(moe_spec(), hidden_size=H), MoEFFN(qwen_spec(), hidden_size=H)
        )
        configure_kernels(aligned)  # F.grouped_mm accepts multiples of 8
        # Liger's SwiGLU sees gated shared experts only; routed-only FFNs and
        # non-gated shared experts (act(up), never SwiGLU) leave Liger its RMSNorm.
        self.assertEqual(liger_hidden_act(aligned), "silu")
        self.assertIsNone(liger_hidden_act(aligned[0]))
        for hidden_act in ("relu2", "silu"):
            ungated = MoEFFN(
                moe_spec(shared_expert=expert_spec(hidden_act=hidden_act, gated=False)),
                hidden_size=H,
            )
            self.assertIsNone(liger_hidden_act(ungated), hidden_act)
        # torch accepts F.grouped_mm only with 16-byte strides; the probe reports
        # the layer, torch's reason and the width rule.
        for dtype, hidden_size, intermediate_size in (
            (torch.float32, 18, 32),
            (torch.float32, 32, 18),
            (torch.bfloat16, 20, 32),
        ):
            with self.subTest(dtype=dtype, widths=(hidden_size, intermediate_size)):
                misaligned = MoEFFN(
                    moe_spec(experts=expert_spec(intermediate_size)),
                    hidden_size=hidden_size,
                    dtype=dtype,
                )
                with self.assertRaisesRegex(
                    ValueError,
                    rf"F.grouped_mm cannot run a MoE layer \(hidden_size {hidden_size}, "
                    rf"intermediate_size {intermediate_size}, {dtype} on cpu\): .*"
                    r"multiples of 8 \(bf16/fp16\) or 4 \(fp32\)",
                ):
                    configure_kernels(misaligned)


if __name__ == "__main__":
    unittest.main()
