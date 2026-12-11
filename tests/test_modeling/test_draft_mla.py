"""Node-driven MLA matches the existing eager projections and full-QK scaling."""

import copy
import math
import unittest
from dataclasses import dataclass, replace
from typing import ClassVar
from unittest.mock import patch

import torch

from specforge.config.draft.attention import DeepseekV4AttentionSpec, MLASpec
from specforge.config.draft.codec.components import decode_component
from specforge.config.draft.layer import LayerSpec
from specforge.config.draft.norm import RMSNormSpec
from specforge.config.draft.registry import _SCHEMAS, register_component_schema
from specforge.config.draft.residual import StandardResidualSpec
from specforge.config.draft.rope import DefaultRoPESpec, NoRoPESpec, YaRNSpec
from specforge.modeling import build_draft_model
from specforge.modeling.draft.layers import (
    DecoderLayer,
    DeepseekV4Attention,
    MLAAttention,
    build_component,
)
from specforge.modeling.draft.layers.attention.backends import (
    AttentionPreparationScope,
    EagerAttentionBackend,
    FlashAttentionBackend,
    FlexAttentionBackend,
    SDPAAttentionBackend,
    USPAttentionBackend,
)
from specforge.modeling.draft.layers.attention.backends.usp import (
    SequenceAttentionExecutor,
)
from specforge.modeling.draft.layers.attention.masks import (
    AttentionLayout,
    ContextBlocks,
    dense_attention_mask,
)
from specforge.modeling.draft.layers.inputs import LayerInputs
from specforge.modeling.draft.layers.residual import StandardResidualConnection
from specforge.modeling.draft.layers.rope import build_rotary
from tests.test_config.draft_fixtures import UnpairedRoPESpec, draft_config
from tests.test_modeling.attention_reference import context_mla
from tests.test_modeling.test_draft_gqa import layout_for


def mla_node(**changes):
    return MLASpec(
        **(
            dict(
                num_attention_heads=2,
                q_lora_rank=8,
                kv_lora_rank=6,
                qk_nope_head_dim=4,
                qk_rope_head_dim=4,
                v_head_dim=6,
                attention_bias=True,
                is_causal=True,
                sliding_window=3,
                attention_dropout=0.1,
                rope_parameters=None,
            )
            | changes
        )
    )


def build(node, rope, *, backend="eager", **options):
    return build_component(
        "attention",
        node,
        input_size=16,
        hidden_size=16,
        norm=RMSNormSpec(has_weight=True, eps=1e-6, weight_offset=0),
        rope=rope,
        backend=backend,
        **options,
    )


def prepare(module, layout, batch_size):
    with AttentionPreparationScope() as scope:
        return module.prepare(layout, scope, batch_size=batch_size)


def deepseek_v4_node(**changes):
    return DeepseekV4AttentionSpec(
        **(
            dict(
                num_attention_heads=4,
                head_dim=16,
                qk_rope_head_dim=8,
                q_lora_rank=6,
                o_groups=2,
                o_lora_rank=3,
                q_head_norm=False,
                is_causal=True,
                sliding_window=3,
                attention_dropout=0.0,
                rope_parameters=None,
            )
            | changes
        )
    )


def deepseek_v4_reference(module, hidden, context, embeddings, mask):
    """DeepSeek-V4.1's inference attention: softmax over [keys, sink], one group at a time."""
    node, (batch, length) = module.config, hidden.shape[:2]
    heads, dim, rope = node.num_attention_heads, node.head_dim, node.qk_rope_head_dim

    def rotate(states, cos, sin):
        pairs = states[..., dim - rope :].float().unflatten(-1, (-1, 2)).contiguous()
        angle = torch.complex(cos[..., : rope // 2], sin[..., : rope // 2])
        rotated = torch.view_as_real(torch.view_as_complex(pairs) * angle).flatten(-2)
        return torch.cat((states[..., : dim - rope], rotated.to(states.dtype)), dim=-1)

    query = module.q_b_proj(module.q_a_norm(module.q_a_proj(hidden)))
    query = query.view(batch, length, heads, dim)
    if node.q_head_norm:
        scale = torch.rsqrt(query.float().square().mean(-1, keepdim=True) + 1e-6)
        query = query * scale.to(query.dtype)
    kv = module.kv_norm(module.kv_proj(torch.cat((context, hidden), dim=1)))
    if embeddings is not None:
        cos, sin = embeddings
        query_cos, query_sin = cos[:, -length:, None], sin[:, -length:, None]
        query, kv = rotate(query, query_cos, query_sin), rotate(kv, cos, sin)
    logits = torch.einsum("blhd,bkd->bhlk", query, kv) * dim**-0.5
    logits = logits.masked_fill(~mask, -torch.inf)
    sink = module.sinks.view(1, heads, 1, 1).expand(batch, heads, length, 1)
    weights = torch.cat((logits, sink), dim=-1).softmax(dim=-1)[..., :-1]
    output = torch.einsum("bhlk,bkd->blhd", weights, kv)
    if embeddings is not None:
        output = rotate(output, query_cos, -query_sin)
    grouped = output.reshape(batch, length, node.o_groups, -1)
    weight = module.o_a_proj.weight.view(node.o_groups, node.o_lora_rank, -1)
    projected = torch.stack(
        [grouped[:, :, group] @ weight[group].T for group in range(node.o_groups)],
        dim=2,
    )
    output = module.o_b_proj(projected.flatten(2))
    return output.masked_fill(~mask.any(-1).any(1).unsqueeze(-1), 0)


class DeepseekV4AttentionTest(unittest.TestCase):
    ROPE = DefaultRoPESpec(
        interleaved=True, rope_theta=10000.0, partial_rotary_factor=1.0
    )

    def test_backends_without_lse_fail_before_allocation(self):
        class _FakeGroup:
            def __init__(self, size):
                self._size = size

            def size(self):
                return self._size

            def rank(self):
                return 0

        class _FakeSP:
            def __init__(self, ulysses_size=1, ring_size=1):
                self.ulysses_group = _FakeGroup(ulysses_size)
                self.ring_group = _FakeGroup(ring_size)

        class _DummyRingExecutor(SequenceAttentionExecutor):
            def validate(self, **kwargs):
                pass

            def prepare(self, *args, **kwargs):
                raise AssertionError("not called")

            def attend(self, *args, **kwargs):
                raise AssertionError("not called")

        self.assertTrue(EagerAttentionBackend().supports_lse_grad)
        self.assertTrue(FlexAttentionBackend().supports_lse_grad)
        self.assertFalse(SDPAAttentionBackend().supports_lse_grad)
        self.assertFalse(FlashAttentionBackend().supports_lse_grad)
        usp_eager = USPAttentionBackend(
            _FakeSP(ulysses_size=2, ring_size=1),
            local_backend=EagerAttentionBackend(),
        )
        usp_sdpa = USPAttentionBackend(
            _FakeSP(ulysses_size=2, ring_size=1),
            local_backend=SDPAAttentionBackend(),
        )
        usp_ring = USPAttentionBackend(
            _FakeSP(ulysses_size=1, ring_size=2),
            local_backend=EagerAttentionBackend(),
            ring_executor=_DummyRingExecutor(),
        )
        self.assertTrue(usp_eager.supports_lse_grad)
        self.assertFalse(usp_sdpa.supports_lse_grad)
        self.assertFalse(usp_ring.supports_lse_grad)
        self.assertIsInstance(
            build(deepseek_v4_node(), NoRoPESpec(), backend=usp_eager),
            DeepseekV4Attention,
        )
        for node, backend, message in (
            (deepseek_v4_node(), "sdpa", "differentiable attention LSE"),
            (deepseek_v4_node(), "fa", "differentiable attention LSE"),
            (deepseek_v4_node(), usp_sdpa, "differentiable attention LSE"),
            (deepseek_v4_node(), usp_ring, "differentiable attention LSE"),
            (deepseek_v4_node(attention_dropout=0.1), "flex_attention", "dropout"),
        ):
            with patch("torch.nn.Linear") as allocate:
                with self.assertRaisesRegex(ValueError, message):
                    build(node, NoRoPESpec(), backend=backend)
                allocate.assert_not_called()

    def test_rope_restrictions_fail_before_allocation(self):
        yarn_defaults = dict(
            interleaved=True,
            rope_theta=10000.0,
            partial_rotary_factor=1.0,
            factor=4.0,
            original_max_position_embeddings=32,
            attention_factor=1.0,
            beta_fast=32.0,
            beta_slow=1.0,
            truncate=True,
            mscale_all_dim=0.0,
        )
        # Unit-amplitude YaRN with no mscale_all_dim scaling is accepted.
        self.assertIsInstance(
            build(deepseek_v4_node(), YaRNSpec(**yarn_defaults)),
            DeepseekV4Attention,
        )
        for rope, message in (
            (
                YaRNSpec(**(yarn_defaults | {"attention_factor": 1.277})),
                "attention_factor=1.0",
            ),
            (
                YaRNSpec(**(yarn_defaults | {"mscale_all_dim": 0.707})),
                "mscale_all_dim",
            ),
            (
                DefaultRoPESpec(
                    interleaved=True, rope_theta=10000.0, partial_rotary_factor=0.5
                ),
                "partial_rotary_factor=1.0",
            ),
        ):
            with self.subTest(rope=rope):
                with patch("torch.nn.Linear") as allocate:
                    with self.assertRaisesRegex(ValueError, message):
                        build(deepseek_v4_node(), rope)
                    allocate.assert_not_called()

    def test_o_a_proj_runs_as_module_so_hooks_fire(self):
        node = deepseek_v4_node()
        module = build(node, self.ROPE)
        called = []
        handle = module.o_a_proj.register_forward_hook(
            lambda mod, inp, out: called.append((inp[0].shape, out.shape))
        )
        try:
            hidden = torch.randn(2, 4, 16)
            layout = layout_for(hidden, 3)
            embeddings = build_rotary(self.ROPE, head_dim=node.qk_rope_head_dim)(
                hidden, layout.key_positions
            )
            module(
                hidden,
                attention=prepare(module, layout, 2),
                position_embeddings=embeddings,
                target_context=torch.randn(2, 3, 16),
            )
        finally:
            handle.remove()
        self.assertEqual(called, [((2, 4, 2, 32), (2, 4, 6))])

    def _decoder_bf16_and_autocast(self, device):
        node = deepseek_v4_node(is_causal=False, sliding_window=None)
        norm = RMSNormSpec(has_weight=True, eps=1e-6, weight_offset=0)
        for autocast in (False, True):
            with self.subTest(device=device, autocast=autocast):
                dtype = torch.float32 if autocast else torch.bfloat16
                attn = build(node, self.ROPE, device=device, dtype=dtype)
                self._randomize(attn)
                layer = DecoderLayer(
                    attn,
                    torch.nn.Linear(16, 16, device=device, dtype=dtype),
                    attention_connection=StandardResidualConnection(
                        StandardResidualSpec()
                    ),
                    mlp_connection=StandardResidualConnection(StandardResidualSpec()),
                    hidden_size=16,
                    norm=norm,
                    device=device,
                    dtype=dtype,
                )
                hidden = torch.randn(
                    1, 4, 16, device=device, dtype=dtype, requires_grad=True
                )
                context = torch.randn(
                    1, 3, 16, device=device, dtype=torch.bfloat16, requires_grad=True
                )
                layout = layout_for(hidden, 3)
                layout.visibility[:, :, -1] = False
                embeddings = build_rotary(self.ROPE, head_dim=node.qk_rope_head_dim)(
                    hidden, layout.key_positions
                )
                entry = LayerInputs(
                    attention=prepare(layer.self_attn, layout, 1),
                    target_context=context,
                    position_embeddings=embeddings,
                )
                with torch.autocast(device, dtype=torch.bfloat16, enabled=autocast):
                    output = layer(hidden, entry)
                output.float().square().mean().backward()
                self.assertEqual(
                    output.dtype, torch.float32 if autocast else torch.bfloat16
                )
                self.assertTrue(torch.isfinite(output).all())
                for name, parameter in layer.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                # Direct attention parity under autocast/bf16 against fp32 reference.
                mask = dense_attention_mask(
                    layout,
                    is_causal=node.is_causal,
                    sliding_window=node.sliding_window,
                )
                with torch.autocast(device, dtype=torch.bfloat16, enabled=autocast):
                    attn_out = attn(
                        hidden.detach(),
                        attention=prepare(attn, layout, 1),
                        position_embeddings=embeddings,
                        target_context=context.detach(),
                    )
                self.assertEqual(attn_out.dtype, torch.bfloat16)
                with torch.no_grad():
                    fp32_attn = copy.deepcopy(attn).float()
                    ref_out = deepseek_v4_reference(
                        fp32_attn,
                        hidden.detach().float(),
                        context.detach().float(),
                        embeddings,
                        mask,
                    )
                torch.testing.assert_close(
                    attn_out.float(), ref_out, rtol=3e-2, atol=3e-2
                )
                if device == "cuda":
                    flex = build(
                        node,
                        self.ROPE,
                        backend="flex_attention",
                        device=device,
                        dtype=dtype,
                    )
                    flex.load_state_dict(attn.state_dict())
                    flex_layout = replace(
                        layout,
                        active_queries=torch.ones(
                            1, 4, device=device, dtype=torch.bool
                        ),
                    )
                    x_eager = hidden.detach().clone().requires_grad_()
                    x_flex = hidden.detach().clone().requires_grad_()
                    c_eager = context.detach().clone().requires_grad_()
                    c_flex = context.detach().clone().requires_grad_()
                    attn.zero_grad()
                    flex.zero_grad()
                    with torch.autocast(device, dtype=torch.bfloat16, enabled=autocast):
                        out_eager = attn(
                            x_eager,
                            attention=prepare(attn, flex_layout, 1),
                            position_embeddings=embeddings,
                            target_context=c_eager,
                        )
                        out_flex = flex(
                            x_flex,
                            attention=prepare(flex, flex_layout, 1),
                            position_embeddings=embeddings,
                            target_context=c_flex,
                        )
                    out_eager.float().square().sum().backward()
                    out_flex.float().square().sum().backward()
                    torch.testing.assert_close(
                        out_eager, out_flex, rtol=2e-2, atol=2e-2
                    )
                    torch.testing.assert_close(
                        x_eager.grad, x_flex.grad, rtol=3e-2, atol=3e-2
                    )

    def test_cpu_decoder_bf16_and_autocast(self):
        self._decoder_bf16_and_autocast("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_decoder_bf16_and_autocast(self):
        self._decoder_bf16_and_autocast("cuda")

    def test_context_blocks_and_draft_model_wiring(self):
        node = deepseek_v4_node(is_causal=False, sliding_window=None)
        module = build(node, self.ROPE)
        self._randomize(module)
        blocks = ContextBlocks(
            block_size=2,
            context_lengths=torch.tensor([[2, 3]]),
            context_valid=torch.tensor([[True, True, True]]),
            active_blocks=torch.tensor([[True, False]]),
        )
        layout = AttentionLayout(
            query_positions=torch.tensor([[2, 3, 3, 4]]),
            key_positions=torch.tensor([[0, 1, 2, 2, 3, 3, 4]]),
            visibility=blocks,
            active_queries=blocks.compute_active_queries(),
        )
        hidden = torch.randn(1, 4, 16)
        context = torch.randn(1, 3, 16)
        embeddings = build_rotary(self.ROPE, head_dim=node.qk_rope_head_dim)(
            hidden, layout.key_positions
        )
        mask = dense_attention_mask(
            layout, is_causal=node.is_causal, sliding_window=node.sliding_window
        )
        actual = module(
            hidden,
            attention=prepare(module, layout, 1),
            position_embeddings=embeddings,
            target_context=context,
        )
        expected = deepseek_v4_reference(module, hidden, context, embeddings, mask)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        self.assertEqual(actual[:, 2:].count_nonzero().item(), 0)

        config = draft_config(
            hidden_size=16,
            attention_configs={"v4": node},
            layer_configs={"v4": LayerSpec(attention="v4", mlp="dense")},
            layer_types=("v4",),
            rope_parameters=self.ROPE,
        )
        model = build_draft_model(config)
        self.assertIsInstance(model.backbone.layers[0].self_attn, DeepseekV4Attention)

    @staticmethod
    def _randomize(module):
        torch.manual_seed(0)
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.normal_(std=0.5)

    def test_outputs_and_gradients_match_the_inference_attention(self):
        for q_head_norm, rope in (
            (False, self.ROPE),
            (True, self.ROPE),
            (False, NoRoPESpec()),
        ):
            with self.subTest(q_head_norm=q_head_norm, rope=type(rope).__name__):
                node = deepseek_v4_node(q_head_norm=q_head_norm)
                module = build(node, rope)
                self._randomize(module)
                # Transformers' DeepseekV4Attention names; o_a_proj keeps the checkpoint's 2-D layout.
                self.assertEqual(
                    {
                        name: tuple(value.shape)
                        for name, value in module.state_dict().items()
                    },
                    {
                        "q_a_proj.weight": (6, 16),
                        "q_a_norm.weight": (6,),
                        "q_b_proj.weight": (64, 6),
                        "kv_proj.weight": (16, 16),
                        "kv_norm.weight": (16,),
                        "o_a_proj.weight": (6, 32),
                        "o_b_proj.weight": (16, 6),
                        "sinks": (4,),
                    },
                )
                hidden, context = torch.randn(2, 4, 16), torch.randn(2, 3, 16)
                upstream = torch.randn(2, 4, 16)
                layout = layout_for(hidden, 3)
                layout.visibility[:, :, -1] = False
                mask = dense_attention_mask(
                    layout, is_causal=node.is_causal, sliding_window=node.sliding_window
                )
                rotary = build_rotary(rope, head_dim=node.qk_rope_head_dim)
                embeddings = (
                    None if rotary is None else rotary(hidden, layout.key_positions)
                )

                def run(forward):
                    module.zero_grad()
                    x = hidden.clone().requires_grad_()
                    c = context.clone().requires_grad_()
                    output = forward(x, c)
                    output.backward(upstream)
                    grads = {n: p.grad.clone() for n, p in module.named_parameters()}
                    return {
                        "output": output.detach(),
                        "hidden": x.grad,
                        "context": c.grad,
                    } | grads

                ours = run(
                    lambda x, c: module(
                        x,
                        attention=prepare(module, layout, 2),
                        position_embeddings=embeddings,
                        target_context=c,
                    )
                )
                theirs = run(
                    lambda x, c: deepseek_v4_reference(module, x, c, embeddings, mask)
                )
                for name, expected in theirs.items():
                    torch.testing.assert_close(
                        ours[name], expected, rtol=1e-4, atol=1e-5, msg=name
                    )
                self.assertEqual(ours["output"][:, -1].count_nonzero().item(), 0)
                self.assertGreater(ours["sinks"].abs().sum().item(), 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_flex_matches_eager_outputs_and_gradients(self):
        node = deepseek_v4_node()
        eager = build(node, self.ROPE, device="cuda")
        self._randomize(eager)
        flex = build(node, self.ROPE, backend="flex_attention", device="cuda")
        flex.load_state_dict(eager.state_dict())
        hidden = torch.randn(1, 4, 16, device="cuda")
        context = torch.randn(1, 3, 16, device="cuda")
        layout = replace(
            layout_for(hidden, 3),
            active_queries=torch.ones(1, 4, device="cuda", dtype=torch.bool),
        )
        layout.visibility[:, :, -1] = False
        rotary = build_rotary(self.ROPE, head_dim=node.qk_rope_head_dim)
        embeddings = rotary(hidden, layout.key_positions)
        results = []
        for module in (eager, flex):
            x = hidden.clone().requires_grad_()
            output = module(
                x,
                attention=prepare(module, layout, 1),
                position_embeddings=embeddings,
                target_context=context,
            )
            output.square().sum().backward()
            self.assertEqual(output[:, -1].count_nonzero().item(), 0)
            self.assertGreater(module.sinks.grad.abs().sum().item(), 0)
            results.append((output, x.grad, *(p.grad for p in module.parameters())))
        torch.testing.assert_close(results[0], results[1], rtol=3e-4, atol=3e-5)


class MLATest(unittest.TestCase):
    def test_backend_limits_fail_before_allocation(self):
        for backend, message in (
            ("flex_attention", "dropout"),
            ("fa", "head dimensions"),
        ):
            with patch("torch.nn.Linear") as allocate:
                with self.assertRaisesRegex(ValueError, message):
                    build(mla_node(), NoRoPESpec(), backend=backend)
                allocate.assert_not_called()
        module = build(
            mla_node(), NoRoPESpec(), backend="flex_attention", training=False
        )
        with self.assertRaisesRegex(ValueError, "dropout"):
            module.train()

    def _parity(self, device, dtypes, autocast=False):
        for rank, interleaved, rope_kind in (
            (None, False, "default"),
            (8, True, "default"),
            (None, True, "yarn"),
            (8, False, "yarn"),
            (8, True, "none"),
        ):
            node = mla_node(q_lora_rank=rank)
            rope_dict = dict(rope_type="default", rope_theta=10000.0)
            rope = DefaultRoPESpec(
                interleaved=interleaved, rope_theta=10000.0, partial_rotary_factor=1.0
            )
            if rope_kind == "yarn":
                rope_dict.update(rope_type="yarn", factor=4.0, mscale_all_dim=0.707)
                rope = YaRNSpec(
                    interleaved=interleaved,
                    rope_theta=10000.0,
                    partial_rotary_factor=1.0,
                    factor=4.0,
                    original_max_position_embeddings=32,
                    attention_factor=1.2,
                    beta_fast=32.0,
                    beta_slow=1.0,
                    truncate=True,
                    mscale_all_dim=0.707,
                )
            elif rope_kind == "none":
                rope = NoRoPESpec()
            for dtype in dtypes:
                with self.subTest(
                    device=device,
                    dtype=dtype,
                    rank=rank,
                    rope=rope_kind,
                    autocast=autocast,
                ):
                    actual = build(node, rope, device=device, dtype=dtype)
                    reference = copy.deepcopy(actual)
                    # Full-QK scaling, written out here so a wrong production
                    # value cannot agree with itself.
                    scaling = (node.qk_nope_head_dim + node.qk_rope_head_dim) ** -0.5
                    if rope_kind == "yarn":
                        scaling *= (1.0 + 0.1 * 0.707 * math.log(4.0)) ** 2
                    self.assertAlmostEqual(actual.scaling, scaling, places=12)
                    hidden = torch.randn(
                        2, 4, 16, device=device, dtype=dtype, requires_grad=True
                    )
                    other = hidden.detach().clone().requires_grad_()
                    context = torch.randn(
                        2,
                        3,
                        16,
                        device=device,
                        dtype=torch.bfloat16 if autocast else dtype,
                        requires_grad=True,
                    )
                    other_context = context.detach().clone().requires_grad_()
                    layout = layout_for(hidden, 3)
                    layout.visibility[:, :, -1] = False
                    mask = dense_attention_mask(
                        layout,
                        is_causal=node.is_causal,
                        sliding_window=node.sliding_window,
                    )
                    rotary = build_rotary(rope, head_dim=node.qk_rope_head_dim)
                    embeddings = (
                        None if rotary is None else rotary(hidden, layout.key_positions)
                    )
                    reference_embeddings = embeddings or (
                        # Emulate disabled rotation without promoting autocast
                        # projections: FP32 identity tensors would change the
                        # softmax/dropout dtype compared with no rotation.
                        torch.ones(
                            2,
                            7,
                            4,
                            device=device,
                            dtype=torch.bfloat16 if autocast else dtype,
                        ),
                        torch.zeros(
                            2,
                            7,
                            4,
                            device=device,
                            dtype=torch.bfloat16 if autocast else dtype,
                        ),
                    )
                    torch.manual_seed(79)
                    with torch.autocast(device, dtype=torch.bfloat16, enabled=autocast):
                        expected = context_mla(
                            reference, other, other_context, reference_embeddings, mask
                        )
                    torch.manual_seed(79)
                    with torch.autocast(device, dtype=torch.bfloat16, enabled=autocast):
                        output = actual(
                            hidden,
                            attention=prepare(actual, layout, hidden.shape[0]),
                            position_embeddings=embeddings,
                            target_context=context,
                        )
                    torch.testing.assert_close(output, expected, rtol=0, atol=0)
                    self.assertEqual(torch.count_nonzero(output[:, -1]).item(), 0)
                    upstream = torch.randn_like(output)
                    output.backward(upstream)
                    expected.backward(upstream)
                    for left, right in ((hidden, other), (context, other_context)):
                        torch.testing.assert_close(
                            left.grad, right.grad, rtol=0, atol=0
                        )
                    for name, parameter in actual.named_parameters():
                        self.assertIsNotNone(parameter.grad, name)
                        torch.testing.assert_close(
                            parameter.grad,
                            dict(reference.named_parameters())[name].grad,
                            rtol=0,
                            atol=0,
                        )
                    self.assertIs(actual.config, node)

    def test_cpu_outputs_and_gradients_match(self):
        self._parity("cpu", (torch.float32,))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_outputs_and_gradients_match(self):
        self._parity("cuda", (torch.float32,))

    def test_registered_rope_controls_mla_score_scale(self):
        @dataclass(frozen=True, kw_only=True)
        class ScaledRoPE(DefaultRoPESpec):
            rope_type: ClassVar[str] = "test_scaled_rope"

            @property
            def mla_qk_scale_multiplier(self):
                return 1.75

        with patch.dict(_SCHEMAS):
            register_component_schema("rope", ScaledRoPE)
            rope = decode_component(
                "rope",
                dict(
                    rope_type=ScaledRoPE.rope_type,
                    rope_theta=10000.0,
                    partial_rotary_factor=1.0,
                    interleaved=True,
                ),
            )
            node = mla_node()
            self.assertEqual(build(node, rope).scaling, node.qk_head_dim**-0.5 * 1.75)
            self.assertEqual(build(node, NoRoPESpec()).scaling, node.qk_head_dim**-0.5)

    def _decoder_backends(self, device):
        node = mla_node(attention_dropout=0)
        rope = DefaultRoPESpec(
            interleaved=True, rope_theta=10000.0, partial_rotary_factor=1.0
        )
        norm = RMSNormSpec(has_weight=True, eps=1e-6, weight_offset=0)
        for autocast in (False, True):
            dtype = torch.float32 if autocast else torch.bfloat16
            eager = DecoderLayer(
                build(node, rope, device=device, dtype=dtype),
                torch.nn.Linear(16, 16, device=device, dtype=dtype),
                attention_connection=StandardResidualConnection(StandardResidualSpec()),
                mlp_connection=StandardResidualConnection(StandardResidualSpec()),
                hidden_size=16,
                norm=norm,
                device=device,
                dtype=dtype,
            )
            sdpa = DecoderLayer(
                build(node, rope, backend="sdpa", device=device, dtype=dtype),
                torch.nn.Linear(16, 16, device=device, dtype=dtype),
                attention_connection=StandardResidualConnection(StandardResidualSpec()),
                mlp_connection=StandardResidualConnection(StandardResidualSpec()),
                hidden_size=16,
                norm=norm,
                device=device,
                dtype=dtype,
            )
            sdpa.load_state_dict(eager.state_dict())
            hidden = torch.randn(1, 4, 16, device=device, dtype=dtype)
            context = torch.randn(1, 3, 16, device=device, dtype=torch.bfloat16)
            layout = layout_for(hidden, 3)
            layout.visibility[:, :, -1] = False
            embeddings = build_rotary(rope, head_dim=node.rotary_input_dim)(
                hidden, layout.key_positions
            )
            self.assertEqual(embeddings[0].dtype, torch.float32)
            results = []
            for layer in (eager, sdpa):
                x, ctx = (
                    hidden.clone().requires_grad_(),
                    context.clone().requires_grad_(),
                )
                entry = LayerInputs(
                    attention=prepare(layer.self_attn, layout, 1),
                    target_context=ctx,
                    position_embeddings=embeddings,
                )
                with torch.autocast(device, dtype=torch.bfloat16, enabled=autocast):
                    output = layer(x, entry)
                output.float().square().mean().backward()
                results.append((output, x.grad, ctx.grad))
                for parameter in layer.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())
            torch.testing.assert_close(results[0], results[1], rtol=0.04, atol=0.01)

    def test_decoder_fp32_rope_bf16_and_autocast_backends(self):
        self._decoder_backends("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_decoder_fp32_rope_bf16_and_autocast_backends(self):
        self._decoder_backends("cuda")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_flex_mla_outputs_and_gradients(self):
        node = mla_node(
            qk_nope_head_dim=16, qk_rope_head_dim=16, v_head_dim=16, attention_dropout=0
        )
        eager = build(node, NoRoPESpec(), device="cuda")
        flex = build(node, NoRoPESpec(), backend="flex_attention", device="cuda")
        flex.load_state_dict(eager.state_dict())
        hidden = torch.randn(1, 4, 16, device="cuda")
        layout = replace(
            layout_for(hidden),
            active_queries=torch.ones(1, 4, device="cuda", dtype=torch.bool),
        )
        layout.visibility[:, :, -1] = False
        results = []
        for module in (eager, flex):
            x = hidden.clone().requires_grad_()
            output = module(
                x, attention=prepare(module, layout, 1), position_embeddings=None
            )
            output.square().sum().backward()
            self.assertEqual(output[:, -1].count_nonzero().item(), 0)
            results.append((output, x.grad, *(p.grad for p in module.parameters())))
        torch.testing.assert_close(results[0], results[1], rtol=3e-4, atol=3e-5)

    def test_gqa_and_mla_share_preparation(self):
        from tests.test_modeling.test_draft_gqa import build as build_gqa
        from tests.test_modeling.test_draft_gqa import make_node

        gqa = build_gqa(make_node(sliding_window=3))
        mla = build(mla_node(), NoRoPESpec())
        layout = layout_for(torch.randn(1, 4, 16))
        with AttentionPreparationScope() as scope:
            self.assertIs(
                gqa.prepare(layout, scope, batch_size=1),
                mla.prepare(layout, scope, batch_size=1),
            )

    def test_self_attention_partial_rotation_zero_nope_and_bias_rules(self):
        node = mla_node(
            qk_nope_head_dim=0,
            q_lora_rank=None,
            attention_bias=False,
            attention_dropout=0.0,
        )
        rope = DefaultRoPESpec(
            interleaved=True, rope_theta=10000.0, partial_rotary_factor=0.5
        )
        module = build(node, rope)
        self.assertFalse(
            any(name.endswith("bias") for name, _ in module.named_parameters())
        )
        hidden = torch.randn(2, 4, 16, requires_grad=True)
        layout = layout_for(hidden)
        embeddings = build_rotary(rope, head_dim=4)(hidden, layout.key_positions)
        result = module(
            hidden,
            attention=prepare(module, layout, hidden.shape[0]),
            position_embeddings=embeddings,
        )
        # Empty context is equivalent to no context; neither projects query features into context.
        expected = module(
            hidden,
            attention=prepare(module, layout, hidden.shape[0]),
            position_embeddings=embeddings,
            target_context=hidden[:, :0],
        )
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        result.square().sum().backward()
        self.assertTrue(
            all(parameter.grad is not None for parameter in module.parameters())
        )
        # Rotation changes only the declared prefix of the MLA rotary subspace.
        from specforge.modeling.draft.layers.attention.backends.dense import (
            eager_attention,
        )

        disabled = build(node, NoRoPESpec())
        disabled.load_state_dict(module.state_dict(), strict=True)
        with patch(
            "specforge.modeling.draft.layers.attention.backends.dense.eager_attention",
            wraps=eager_attention,
        ) as backend:
            module(
                hidden,
                attention=prepare(module, layout, hidden.shape[0]),
                position_embeddings=embeddings,
            )
            rotated_q, rotated_k = backend.call_args.args[:2]
            disabled(
                hidden,
                attention=prepare(disabled, layout, hidden.shape[0]),
                position_embeddings=None,
            )
            plain_q, plain_k = backend.call_args.args[:2]
        for rotated, plain in ((rotated_q, plain_q), (rotated_k, plain_k)):
            torch.testing.assert_close(rotated[..., 2:], plain[..., 2:], rtol=0, atol=0)
            self.assertFalse(torch.equal(rotated[..., :2], plain[..., :2]))

    def test_constructor_checks_precede_allocation_and_inputs_use_shared_contract(self):
        node, rope = mla_node(), NoRoPESpec()
        with patch("torch.nn.Linear") as allocate:
            for changes in (
                {"input_size": 0},
                {"hidden_size": True},
                {"backend": "unknown"},
                {"rope": {}},
                {"norm": {}},
            ):
                with self.assertRaises((ValueError, TypeError)):
                    MLAAttention(
                        node,
                        **(
                            dict(
                                input_size=16,
                                hidden_size=16,
                                norm=RMSNormSpec(
                                    has_weight=True, eps=1e-6, weight_offset=0
                                ),
                                rope=rope,
                                backend="eager",
                            )
                            | changes
                        ),
                    )
            with self.assertRaisesRegex(ValueError, "override"):
                build(
                    replace(
                        node,
                        rope_parameters=DefaultRoPESpec(
                            interleaved=True,
                            rope_theta=10000.0,
                            partial_rotary_factor=1.0,
                        ),
                    ),
                    rope,
                )
            with self.assertRaisesRegex(ValueError, "not a RotarySpec"):
                build(node, UnpairedRoPESpec())
            allocate.assert_not_called()
        module = build(node, rope, device="meta")
        self.assertTrue(all(parameter.is_meta for parameter in module.parameters()))
        module = build(node, rope)
        hidden = torch.randn(1, 3, 16)
        with self.assertRaisesRegex(ValueError, "context-then-query"):
            module(
                hidden,
                attention=prepare(module, layout_for(hidden, 2), hidden.shape[0]),
                position_embeddings=None,
            )
        with self.assertRaisesRegex(ValueError, "disabled RoPE"):
            module(
                hidden,
                attention=prepare(module, layout_for(hidden), hidden.shape[0]),
                position_embeddings=(hidden, hidden),
            )


if __name__ == "__main__":
    unittest.main()
