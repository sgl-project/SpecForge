"""Modeling dispatch is extensible without linking algorithms or formats."""

import ast
import inspect
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, get_type_hints
from unittest.mock import patch

import torch
from torch import nn

from specforge.config.draft.attention import GQASpec, MHASpec, MLASpec
from specforge.config.draft.conv import GroupedCausalConvSpec
from specforge.config.draft.logits import MuPLogitTransformSpec, NoLogitTransformSpec
from specforge.config.draft.mlp import DenseFFNSpec, MoEFFNSpec
from specforge.config.draft.norm import NormSpec, RMSNormSpec
from specforge.config.draft.registry import _SCHEMAS, register_component_schema
from specforge.config.draft.residual import MHCResidualSpec, StandardResidualSpec
from specforge.modeling.draft import layers
from specforge.modeling.draft.layers import (
    build_component,
    component_builder,
    register_component_builder,
)
from specforge.modeling.draft.layers.registry import _BUILDERS


@dataclass(frozen=True, kw_only=True)
class TestNormSpec(NormSpec):
    __test__ = False
    type: ClassVar[str] = "test_builder_norm"


class TestNorm(nn.Module):
    __test__ = False

    def __init__(self, config: TestNormSpec, *, hidden_size: int):
        super().__init__()
        self.config = config
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, hidden):
        return hidden * self.weight


MHC = dict(num_streams=4, sinkhorn_iters=20, eps=1e-6, rms_eps=1e-6)


def mhc_reference(streams, module, *, rms_eps=1e-6, eps=1e-6, iters=20):
    """mHC coefficients on [tokens, streams, hidden], after SGLang's torch reference."""
    tokens, n, _ = streams.shape
    flat = streams.reshape(tokens, -1)
    mixes = nn.functional.linear(flat, module.fn)
    mixes = mixes * torch.rsqrt(flat.square().mean(-1, keepdim=True) + rms_eps)
    pre = torch.sigmoid(mixes[:, :n] * module.scale[0] + module.base[:n]) + eps
    if module.fn.shape[0] == n:  # the head only reads
        return pre
    post = mixes[:, n : 2 * n] * module.scale[1] + module.base[n : 2 * n]
    comb = mixes[:, 2 * n :] * module.scale[2] + module.base[2 * n :]
    comb = comb.view(tokens, n, n).softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, 2 * torch.sigmoid(post), comb


class ComponentBuilderTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(_SCHEMAS))
        self.enterContext(patch.dict(_BUILDERS))
        register_component_schema("norm", TestNormSpec)

    def test_builtin_schemas_have_matching_builders(self):
        schemas = {
            key: schema
            for key, schema in _SCHEMAS.items()
            if schema.__module__.startswith("specforge.config.draft.")
        }
        exceptions = {
            ("rope", "none"),  # build_rotary returns None; there is no module.
        }
        self.assertLessEqual(exceptions, schemas.keys())
        self.assertLessEqual(_BUILDERS.keys(), _SCHEMAS.keys())
        self.assertEqual(schemas.keys() - exceptions, _BUILDERS.keys() & schemas.keys())
        for key in schemas.keys() - exceptions:
            with self.subTest(component=key):
                builder = component_builder(*key)
                annotation = get_type_hints(builder.__init__)["config"]
                self.assertTrue(issubclass(schemas[key], annotation))

    def test_builtins_keep_nodes_and_support_composition(self):
        norm_node = RMSNormSpec(has_weight=True, eps=1e-6, weight_offset=1)
        mlp_node = DenseFFNSpec(intermediate_size=24, hidden_act="silu")
        residual_node = StandardResidualSpec()
        norm = build_component("norm", norm_node, hidden_size=16)
        mlp = build_component("mlp", mlp_node, hidden_size=16)
        residual = build_component("residual", residual_node)
        self.assertIs(norm.config, norm_node)
        self.assertIs(mlp.config, mlp_node)
        self.assertIs(residual.config, residual_node)
        hidden = torch.randn(2, 3, 16, requires_grad=True)
        output = norm(residual.reduce(mlp(residual.expand(hidden))))
        output.square().sum().backward()
        for parameter in (*norm.parameters(), *mlp.parameters(), hidden):
            self.assertIsNotNone(parameter.grad)

    def test_standard_residual_connections_are_independent_and_preserve_gradients(self):
        residual = build_component("residual", StandardResidualSpec())
        attention = residual.build_connection(
            hidden_size=4, layer_index=0, sublayer="attention"
        )
        ffn = residual.build_connection(hidden_size=4, layer_index=0, sublayer="mlp")
        self.assertIsNot(attention, ffn)
        self.assertIs(attention.config, residual.config)
        self.assertIs(ffn.config, residual.config)
        self.assertEqual(list(residual.children()), [])
        self.assertEqual(attention.state_dict(), {})
        hidden = torch.randn(2, 3, 4, requires_grad=True)
        sublayer = nn.Linear(4, 4)
        expected = hidden + sublayer(hidden)
        actual = attention(hidden, sublayer)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "input shape"):
            attention(hidden, lambda x: x[:, :1])
        tensors = (hidden, *sublayer.parameters())
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), tensors),
            torch.autograd.grad(expected.sum(), tensors),
            rtol=0,
            atol=0,
        )

    def test_mhc_residual_matches_the_reference_and_trains_its_coefficients(self):
        for carried in (False, True):  # DeepSeek-V4, then V4.1
            with self.subTest(pre_from_prev=carried):
                node = MHCResidualSpec(**MHC, pre_from_prev=carried)
                residual = build_component("residual", node, hidden_size=8)
                connections = [
                    residual.build_connection(
                        hidden_size=8, layer_index=0, sublayer=name
                    )
                    for name in ("attention", "mlp")
                ]
                self.assertIsNot(connections[0], connections[1])
                self.assertEqual(residual.head is None, carried)
                modules = [*connections, *([] if carried else [residual.head])]
                n = node.num_streams

                def expected_base(module):
                    base = torch.zeros_like(module.base)
                    if base.numel() == (n + 2) * n:
                        base[2 * n :].view(n, n).fill_diagonal_(4.0)
                    return base

                for module in modules:
                    torch.testing.assert_close(
                        module.scale,
                        torch.full_like(module.scale, 0.01),
                        rtol=0,
                        atol=0,
                    )
                    torch.testing.assert_close(
                        module.base, expected_base(module), rtol=0, atol=0
                    )
                # Move off the fresh values so every term counts.
                with torch.no_grad():
                    for module in modules:
                        module.scale.normal_()
                        module.base.normal_(std=0.5)
                sublayers = (nn.Linear(8, 8), nn.Linear(8, 8))
                hidden = torch.randn(2, 3, 8)
                streams = residual.expand(hidden)
                self.assertEqual(streams.shape, (2, 3, 4 + carried, 8))
                expected, mix = hidden.reshape(6, 1, 8).repeat(1, 4, 1), None
                for connection, sublayer in zip(connections, sublayers):
                    streams = connection(streams, sublayer)
                    pre, post, comb = mhc_reference(expected, connection)
                    if not carried:
                        read = (pre.unsqueeze(-1) * expected).sum(1)
                    elif mix is None:  # V4.1's first read is stream 0
                        read = expected[:, 0]
                    else:
                        read = (mix.unsqueeze(-1) * expected).sum(1)
                    mixed = (comb.unsqueeze(-1) * expected.unsqueeze(2)).sum(1)
                    update = sublayer(read)
                    expected = mixed + post.unsqueeze(-1) * update.unsqueeze(1)
                    mix = pre
                actual = residual.reduce(streams)
                if not carried:
                    mix = mhc_reference(expected, residual.head)
                expected = (mix.unsqueeze(-1) * expected).sum(1).reshape(2, 3, 8)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                actual.sum().backward()
                for module in modules:
                    for parameter in module.parameters():
                        self.assertGreater(parameter.grad.abs().sum().item(), 0)
                with self.assertRaisesRegex(ValueError, "read shape"):
                    connections[0](
                        residual.expand(hidden), lambda stream: stream[:, :1]
                    )
                with self.assertRaisesRegex(ValueError, "mHC reduces"):
                    residual.reduce(hidden)
                # The streams keep their dtype when a sublayer returns another.
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    written = connections[0](residual.expand(hidden), sublayers[0])
                    reduced = residual.reduce(written)
                self.assertEqual(written.dtype, torch.float32)
                # In float32 a mix rounded by autocast would show in the collapse.
                torch.testing.assert_close(
                    reduced, residual.reduce(written), rtol=0, atol=0
                )
                # A loaded tensor survives a reset; the others restore defaults.
                targets = (connections[0], *([] if carried else [residual.head]))
                for module in targets:
                    for loaded in ("fn", "scale", "base"):
                        with torch.no_grad():
                            for name, parameter in module.named_parameters():
                                parameter.fill_(7)
                                parameter._is_hf_initialized = name == loaded
                        module.reset_draft_parameters(initializer_range=0.02)
                        for name, parameter in module.named_parameters():
                            if name == loaded:
                                self.assertTrue(bool((parameter == 7).all()))
                            elif name == "scale":
                                torch.testing.assert_close(
                                    parameter,
                                    torch.full_like(parameter, 0.01),
                                    rtol=0,
                                    atol=0,
                                )
                            elif name == "base":
                                torch.testing.assert_close(
                                    parameter, expected_base(module), rtol=0, atol=0
                                )
                            else:
                                self.assertFalse(bool((parameter == 7).all()))
                                self.assertTrue(torch.isfinite(parameter).all())
                # Build dtype for parameters; float32 coefficients under autocast.
                half = dict(hidden_size=8, dtype=torch.bfloat16)
                residual = build_component("residual", node, **half)
                connection = residual.build_connection(
                    layer_index=0, sublayer="mlp", **half
                )
                stored = {
                    p.dtype for m in (residual, connection) for p in m.parameters()
                }
                self.assertEqual(stored, {torch.bfloat16})
                streams = torch.randn(2, 3, 4, 8, dtype=torch.bfloat16)
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    coefficients = connection.coefficients(streams)
                self.assertEqual({v.dtype for v in coefficients}, {torch.float32})
                torch.testing.assert_close(
                    coefficients, connection.coefficients(streams), rtol=0, atol=0
                )
                if not carried:
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        reduced = residual.reduce(streams)
                    self.assertEqual(reduced.dtype, torch.bfloat16)
                    torch.testing.assert_close(
                        reduced, residual.reduce(streams), rtol=0, atol=0
                    )

    def test_external_schema_and_builder_can_register_without_shared_edits(self):
        register_component_builder("norm", TestNormSpec, TestNorm)
        register_component_builder("norm", TestNormSpec, TestNorm)
        node = TestNormSpec()
        module = build_component("norm", node, hidden_size=4)
        self.assertIs(module.config, node)
        self.assertIs(component_builder("norm", node.type), TestNorm)
        with self.assertRaisesRegex(ValueError, "already registered"):
            register_component_builder(
                "norm", TestNormSpec, lambda config: nn.Identity()
            )

    def test_unknown_or_unimplemented_kinds_fail_before_allocation(self):
        with patch("torch.nn.Parameter") as allocate:
            with self.assertRaisesRegex(ValueError, "no modeling builder"):
                build_component(
                    "norm",
                    TestNormSpec(),
                    hidden_size=32,
                )
            with self.assertRaises(ValueError):
                component_builder("norm", "missing")
            with self.assertRaises(ValueError):
                component_builder("layer", "decoder")
            allocate.assert_not_called()

    def test_wrong_nodes_schemas_and_builder_results_are_rejected(self):
        with self.assertRaises(TypeError):
            register_component_builder("norm", RMSNormSpec, None)

        class Impostor:
            type = "rms"

        with self.assertRaises(ValueError):
            register_component_builder("norm", Impostor, nn.Identity)
        with self.assertRaises(TypeError):
            build_component("norm", Impostor(), hidden_size=4)
        for builder, error in (
            (lambda config: object(), TypeError),
            (lambda config: nn.Identity(), ValueError),
        ):
            with patch.dict(_BUILDERS):
                register_component_builder("norm", TestNormSpec, builder)
                with self.assertRaises(error):
                    build_component("norm", TestNormSpec())

    def test_builtin_constructor_and_package_boundaries(self):
        for kind, node_type, extras in (
            ("norm", RMSNormSpec, {"hidden_size", "device", "dtype"}),
            ("mlp", DenseFFNSpec, {"hidden_size", "device", "dtype"}),
            ("mlp", MoEFFNSpec, {"hidden_size", "device", "dtype"}),
            *(
                ("residual", node, {"hidden_size", "device", "dtype"})
                for node in (StandardResidualSpec, MHCResidualSpec)
            ),
            ("logits", NoLogitTransformSpec, set()),
            ("logits", MuPLogitTransformSpec, set()),
            *(
                (
                    "attention",
                    node,
                    {
                        "input_size",
                        "hidden_size",
                        "norm",
                        "rope",
                        "backend",
                        "training",
                        "device",
                        "dtype",
                    },
                )
                for node in (GQASpec, MHASpec, MLASpec)
            ),
            (
                "conv",
                GroupedCausalConvSpec,
                {"hidden_size", "block_size", "device", "dtype"},
            ),
        ):
            constructor = component_builder(kind, node_type.type)
            parameters = inspect.signature(constructor).parameters
            self.assertEqual(set(parameters), {"config"} | extras)
            self.assertTrue(issubclass(node_type, parameters["config"].annotation))
            for name in extras:
                self.assertEqual(parameters[name].kind, inspect.Parameter.KEYWORD_ONLY)
        root = Path(layers.__file__).parent
        forbidden = (
            "specforge.algorithms",
            "specforge.training",
            "specforge.checkpoint",
            "specforge.loading",
            "transformers.models",
        )
        for path in root.rglob("*.py"):
            for item in ast.walk(ast.parse(path.read_text())):
                if isinstance(item, ast.ImportFrom):
                    imports = [item.module or ""]
                elif isinstance(item, ast.Import):
                    imports = [alias.name for alias in item.names]
                else:
                    continue
                for name in imports:
                    self.assertFalse(name.startswith(forbidden), (path, name))
                    self.assertNotIn("architecture", name.split("."), (path, name))
                    self.assertNotIn("heads", name.split("."), (path, name))
                    self.assertNotIn("models", name.split("."), (path, name))


if __name__ == "__main__":
    unittest.main()
