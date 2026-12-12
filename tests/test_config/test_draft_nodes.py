"""Structural nodes reject ambiguity without loading model implementations."""

import dataclasses
import subprocess
import sys
import unittest

from specforge.config.draft.attention import DeepseekV4AttentionSpec, GQASpec, MHASpec
from specforge.config.draft.conv import GroupedCausalConvSpec
from specforge.config.draft.layer import LayerSpec
from specforge.config.draft.mlp import (
    DenseFFNSpec,
    MoEExpertSpec,
    MoEFFNSpec,
    MoERouterSpec,
)
from specforge.config.draft.norm import RMSNormSpec
from specforge.config.draft.residual import MHCResidualSpec, StandardResidualSpec


def gqa(**overrides):
    return GQASpec(
        **{
            "qk_norm_position": "before_rope",
            "qk_norm_scope": "head",
            "qk_norm_config": None,
            "rope_parameters": None,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "qk_norm": True,
            "attention_bias": False,
            "output_gate": False,
            "is_causal": False,
            "sliding_window": None,
            "attention_dropout": 0.0,
            **overrides,
        }
    )


def moe(**overrides):
    values = {
        "num_experts": 8,
        "num_experts_per_tok": 1,
        "experts": MoEExpertSpec(
            intermediate_size=96, hidden_act="silu", gated=True, swiglu_limit=None
        ),
        "shared_expert": None,
        "shared_expert_gate": False,
        "router": MoERouterSpec(
            scoring="softmax", normalize_top_k=False, route_scale=1.0, expert_bias=True
        ),
    }
    return MoEFFNSpec(**{**values, **overrides})


MHC = dict(num_streams=4, sinkhorn_iters=20, eps=1e-6, rms_eps=1e-6, pre_from_prev=True)
DEEPSEEK_V4 = dict(
    rope_parameters=None,
    num_attention_heads=8,
    head_dim=16,
    qk_rope_head_dim=8,
    q_lora_rank=12,
    o_groups=4,
    o_lora_rank=6,
    q_head_norm=False,
    is_causal=False,
    sliding_window=None,
    attention_dropout=0.0,
)


class DraftNodesTest(unittest.TestCase):
    def test_nodes_are_immutable_hashable_values(self):
        nodes = (
            gqa(),
            DeepseekV4AttentionSpec(**DEEPSEEK_V4),
            moe(),
            DenseFFNSpec(intermediate_size=256, hidden_act="silu"),
            RMSNormSpec(has_weight=True, eps=1e-6, weight_offset=0),
            StandardResidualSpec(),
            MHCResidualSpec(**MHC),
            GroupedCausalConvSpec(kernel_size=3, group_size=16),
            LayerSpec(attention="full", mlp="dense"),
        )
        for node in nodes:
            with self.subTest(node=node):
                clone = dataclasses.replace(node)
                self.assertEqual(node, clone)
                self.assertEqual(hash(node), hash(clone))
                with self.assertRaises(dataclasses.FrozenInstanceError):
                    node.type = "target"

    def test_scalar_types_are_not_coerced(self):
        for name in ("num_attention_heads", "num_key_value_heads", "head_dim"):
            for value in (True, 0, -1, 2.0, "2", None):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        gqa(**{name: value})
        for name in ("qk_norm", "attention_bias", "output_gate", "is_causal"):
            for value in (None, 0, 1, "false"):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        gqa(**{name: value})

    def test_attention_geometry(self):
        self.assertEqual(gqa().num_key_value_groups, 4)
        with self.assertRaisesRegex(ValueError, "divisible"):
            gqa(num_key_value_heads=3)
        values = dataclasses.asdict(gqa())
        with self.assertRaisesRegex(ValueError, "equal"):
            MHASpec(**values)
        values["num_key_value_heads"] = 8
        self.assertEqual(MHASpec(**values).num_key_value_groups, 1)
        # DeepSeek-V4: RoPE on a trailing slice, heads grouped for the output projection
        node = DeepseekV4AttentionSpec(**DEEPSEEK_V4)
        self.assertEqual(node.rotary_input_dim, 8)
        self.assertEqual(node.capabilities(), {"target_context_kv"})
        causal = DeepseekV4AttentionSpec(**{**DEEPSEEK_V4, "is_causal": True})
        self.assertEqual(causal.capabilities(), {"target_context_kv", "causal"})
        for changes, message in (
            ({"qk_rope_head_dim": 7}, "qk_rope_head_dim"),
            ({"qk_rope_head_dim": 18}, "qk_rope_head_dim"),
            ({"o_groups": 3}, "divisible by o_groups"),
            ({"q_lora_rank": 0}, "q_lora_rank"),
            ({"o_lora_rank": True}, "o_lora_rank"),
            ({"q_head_norm": 1}, "q_head_norm"),
            ({"attention_dropout": 1.0}, "attention_dropout"),
        ):
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(ValueError, message):
                    DeepseekV4AttentionSpec(**{**DEEPSEEK_V4, **changes})

    def test_window_and_causality_are_independent(self):
        for causal in (True, False):
            for window in (None, 128):
                node = gqa(is_causal=causal, sliding_window=window)
                self.assertIs(node.is_causal, causal)
                self.assertEqual(node.sliding_window, window)
        for value in (False, 0, -1, 2.0, "128"):
            with self.assertRaisesRegex(ValueError, "sliding_window"):
                gqa(sliding_window=value)

    def test_missing_and_unknown_fields_are_rejected(self):
        values = dataclasses.asdict(gqa())
        for name in values:
            with self.subTest(name=name), self.assertRaisesRegex(TypeError, name):
                GQASpec(**{key: value for key, value in values.items() if key != name})
        for factory, values in (
            (GQASpec, values),
            (DenseFFNSpec, {"intermediate_size": 64, "hidden_act": "silu"}),
            (RMSNormSpec, {"eps": 1e-6, "weight_offset": 0}),
            (StandardResidualSpec, {}),
            (MHCResidualSpec, MHC),
            (GroupedCausalConvSpec, {"kernel_size": 3, "group_size": 8}),
            (LayerSpec, {"attention": "full", "mlp": "dense"}),
        ):
            with (
                self.subTest(factory=factory),
                self.assertRaisesRegex(TypeError, "typo"),
            ):
                factory(**values, typo=True)

    def test_numeric_semantics_are_explicit(self):
        for value in (True, "0.1", float("nan"), float("inf"), -0.1, 1):
            with self.assertRaisesRegex(ValueError, "attention_dropout"):
                gqa(attention_dropout=value)
        for value in (True, 0, -1, "1e-6", float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "eps"):
                RMSNormSpec(has_weight=True, eps=value, weight_offset=0)
        for value in (True, -1, 2, 0.0, "0", None):
            with self.assertRaisesRegex(ValueError, "weight_offset"):
                RMSNormSpec(has_weight=True, eps=1e-6, weight_offset=value)
        ordinary = RMSNormSpec(has_weight=True, eps=1e-6, weight_offset=0)
        shifted = RMSNormSpec(has_weight=True, eps=1e-6, weight_offset=1)
        self.assertNotEqual(ordinary, shifted)

    def test_moe_ffn_node(self):
        expert = dict(
            intermediate_size=48, hidden_act="silu", gated=True, swiglu_limit=None
        )
        router = dict(
            scoring="softmax", normalize_top_k=False, route_scale=1.0, expert_bias=True
        )
        for build, message in (
            (lambda: moe(num_experts_per_tok=9), "exceeds num_experts"),
            (
                lambda: moe(experts=MoEExpertSpec(**{**expert, "gated": False})),
                "gated FFNs only",
            ),
            (lambda: moe(num_experts=0), "num_experts must be a positive integer"),
            (lambda: moe(num_experts_per_tok=True), "num_experts_per_tok"),
            (
                lambda: MoEExpertSpec(**{**expert, "intermediate_size": -1}),
                "intermediate_size",
            ),
            (
                lambda: MoEExpertSpec(**{**expert, "hidden_act": "gelu_new"}),
                "hidden_act",
            ),
            (lambda: MoEExpertSpec(**{**expert, "gated": 1}), "gated"),
            (lambda: MoEExpertSpec(**{**expert, "swiglu_limit": 0}), "swiglu_limit"),
            (lambda: MoEExpertSpec(**{**expert, "swiglu_limit": True}), "swiglu_limit"),
            (
                lambda: MoEExpertSpec(
                    **{**expert, "gated": False, "swiglu_limit": 10.0}
                ),
                "requires a SwiGLU expert",
            ),
            (
                lambda: MoEExpertSpec(
                    **{**expert, "hidden_act": "gelu", "swiglu_limit": 10.0}
                ),
                "requires a SwiGLU expert",
            ),
            (lambda: moe(shared_expert_gate=True), "requires a shared expert"),
            (lambda: MoERouterSpec(**{**router, "scoring": "relu"}), "scoring"),
            (lambda: MoERouterSpec(**{**router, "route_scale": 0}), "route_scale"),
            (
                lambda: MoERouterSpec(**{**router, "route_scale": float("inf")}),
                "route_scale",
            ),
            (
                lambda: MoERouterSpec(**{**router, "normalize_top_k": 1}),
                "normalize_top_k",
            ),
            # top-1 with renormalization: the one weight is always 1
            (
                lambda: moe(
                    router=MoERouterSpec(**{**router, "normalize_top_k": True})
                ),
                "normalizes to 1",
            ),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    build()
        # DeepSeek-V4: sqrtsoftplus scores and a clamped SwiGLU
        self.assertEqual(
            MoERouterSpec(**{**router, "scoring": "sqrtsoftplus"}).scoring,
            "sqrtsoftplus",
        )
        for act in ("silu", "swish"):
            limited = {**expert, "hidden_act": act, "swiglu_limit": 10.0}
            self.assertEqual(MoEExpertSpec(**limited).swiglu_limit, 10.0)
        normalized = MoERouterSpec(**{**router, "normalize_top_k": True})
        self.assertEqual(
            moe(num_experts_per_tok=2, router=normalized).router, normalized
        )
        for build, message in (
            (lambda: moe(router=None), "router"),
            (lambda: moe(shared_expert=expert), "shared_expert"),
            (lambda: moe(experts=expert), "experts"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(TypeError, message):
                    build()

    def test_ffn_convolution_and_references(self):
        for value in (True, 0, -1, 2.0, "2", None):
            with self.assertRaisesRegex(ValueError, "intermediate_size"):
                DenseFFNSpec(intermediate_size=value, hidden_act="silu")
            for name in ("kernel_size", "group_size"):
                with self.assertRaisesRegex(ValueError, name):
                    GroupedCausalConvSpec(
                        **{"kernel_size": 3, "group_size": 8, name: value}
                    )
        for value in (None, 3, "", " "):
            with self.assertRaisesRegex(ValueError, "hidden_act"):
                DenseFFNSpec(intermediate_size=64, hidden_act=value)
            for name in ("attention", "mlp"):
                with self.assertRaisesRegex(ValueError, name):
                    LayerSpec(**{"attention": "full", "mlp": "dense", name: value})
        for value in (3, "", " "):
            with self.assertRaisesRegex(ValueError, "sublayer_conv"):
                LayerSpec(attention="full", mlp="dense", sublayer_conv=value)
        layer = LayerSpec(attention="full", mlp="dense")
        self.assertFalse(hasattr(layer, "type"))
        with self.assertRaisesRegex(TypeError, "type"):
            LayerSpec(attention="full", mlp="dense", type="decoder")

    def test_no_draft_module_loads_run_schema_or_compute_packages(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                """
import importlib
import pkgutil
import sys
import specforge.config.draft as draft
for module in pkgutil.walk_packages(draft.__path__, draft.__name__ + '.'):
    importlib.import_module(module.name)
for name in ('torch', 'transformers', 'pydantic', 'specforge.runtime',
             'specforge.config.schema', 'specforge.modeling',
             'specforge.algorithms'):
    assert name not in sys.modules, name
""",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_existing_run_config_exports_still_work(self):
        import specforge.config as config
        from specforge.config import schema

        for name in config.__all__:
            self.assertIs(getattr(config, name), getattr(schema, name))
        with self.assertRaises(AttributeError):
            config.not_a_config_export


if __name__ == "__main__":
    unittest.main()
