"""Full DSpark composition preserves head math and recurrent block boundaries."""

import copy
import json
import math
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml
from safetensors.torch import load_file, save_file

from specforge.config.draft.architecture.block import DraftOnlyBlockSpec
from specforge.config.draft.architecture.dspark import (
    ConfidenceHeadSpec,
    MarkovHeadSpec,
)
from specforge.config.draft.attention import DeepseekV4AttentionSpec
from specforge.config.draft.codec import parse_draft
from specforge.config.draft.layer import LayerSpec
from specforge.config.draft.mlp import DenseFFNSpec
from specforge.config.draft.residual import MHCResidualSpec
from specforge.config.draft.rope import DefaultRoPESpec
from specforge.loading import load_draft
from specforge.modeling import build_draft_model
from specforge.modeling.draft.layers.inputs import LayerInputs
from specforge.modeling.draft.layers.mlp import MoEFFN
from specforge.modeling.draft.layers.mlp.moe import TopKRouter
from specforge.modeling.draft.models import DSparkDraftModel
from tests.test_config.draft_fixtures import draft_config
from tests.test_config.test_draft_dspark_spec import dspark_spec
from tests.test_modeling.test_draft_gqa import layout_for
from tests.test_modeling.test_draft_moe_ffn import expert_spec, moe_spec, router_spec


def model_config(kind="rnn", *, confidence=True, with_markov=True, bound=False):
    return draft_config(
        architecture="DSparkDraftModel",
        spec_config=dspark_spec(
            block=DraftOnlyBlockSpec(block_size=4),
            markov=None if kind is None else MarkovHeadSpec(type=kind, rank=4),
            confidence=(
                ConfidenceHeadSpec(
                    with_markov=with_markov, input="post_norm", bias=True
                )
                if confidence
                else None
            ),
        ),
        **({} if bound else {"target_bindings": (), "target_logit_transform": None}),
    )


def model_inputs(config, device="cpu", dtype=torch.float32):
    ids = torch.arange(16, device=device).reshape(2, 8)
    features = torch.randn(2, 3, 64, device=device, dtype=dtype, requires_grad=True)
    layout = layout_for(torch.empty(2, 8, 32, device=device), context_length=3)
    entries = [
        LayerInputs(attention_layout=layout, position_ids=layout.key_positions)
        for _ in config.layer_types
    ]
    return (ids, features, entries), torch.randint(64, (2, 8), device=device)


def moe_model_config(expert_bias=True):
    """A dense layer followed by a MoE layer, as drafts of DeepSeek-style targets."""
    node = moe_spec(
        experts=expert_spec(16),
        shared_expert=expert_spec(16),
        shared_expert_gate=True,
        router=router_spec(expert_bias=expert_bias),
    )
    return replace(
        model_config(),
        mlp_configs={
            "dense": DenseFFNSpec(intermediate_size=64, hidden_act="silu"),
            "moe": node,
        },
        layer_configs={
            "full_dense": LayerSpec(attention="full", mlp="dense"),
            "full_moe": LayerSpec(attention="full", mlp="moe"),
        },
        layer_types=("full_dense", "full_moe"),
    )


def deepseek_v41_model_config():
    """DeepSeek-V4.1's own draft in miniature: its attention, mHC, MoE and DSpark options."""
    limited = expert_spec(16, swiglu_limit=10.0)
    config = model_config(kind="vanilla")
    return replace(
        config,
        attention_configs={
            "full": DeepseekV4AttentionSpec(
                rope_parameters=None,
                num_attention_heads=4,
                head_dim=8,
                qk_rope_head_dim=4,
                q_lora_rank=8,
                o_groups=2,
                o_lora_rank=4,
                q_head_norm=False,
                is_causal=False,
                sliding_window=None,
                attention_dropout=0.0,
            )
        },
        mlp_configs={
            "dense": moe_spec(
                num_experts=4,
                num_experts_per_tok=2,
                experts=limited,
                shared_expert=limited,
                router=router_spec(
                    scoring="sqrtsoftplus", route_scale=1.5, expert_bias=True
                ),
            )
        },
        residual_config=MHCResidualSpec(
            num_streams=4,
            sinkhorn_iters=20,
            eps=1e-6,
            rms_eps=1e-20,
            pre_from_prev=True,
        ),
        rope_parameters=DefaultRoPESpec(
            interleaved=True, rope_theta=10000.0, partial_rotary_factor=1.0
        ),
        spec_config=replace(
            config.spec_config,
            context_window=2,
            confidence=replace(
                config.spec_config.confidence, input="pre_norm", bias=False
            ),
        ),
    )


def moe_layers(model):
    return [module for module in model.modules() if isinstance(module, MoEFFN)]


class CanonicalDSparkTest(unittest.TestCase):

    def test_recurrence_resets_at_block_boundaries(self):
        actual = build_draft_model(model_config())
        args, previous = model_inputs(actual.config.draft)
        output = actual(*args, predecessor_ids=previous)
        changed = previous.clone()
        changed[:, :4] = (changed[:, :4] + 1) % 64
        other = actual(*args, predecessor_ids=changed)
        torch.testing.assert_close(
            other.logits[:, 4:], output.logits[:, 4:], rtol=0, atol=0
        )
        torch.testing.assert_close(
            other.confidence_scores[:, 4:],
            output.confidence_scores[:, 4:],
            rtol=0,
            atol=0,
        )
        self.assertFalse(torch.equal(other.logits[:, :4], output.logits[:, :4]))

    def test_confidence_scores_the_pre_norm_readout_without_a_bias(self):
        config = model_config()
        args, previous = model_inputs(config)
        default = build_draft_model(config)(*args, predecessor_ids=previous)
        self.assertIsNone(default.pre_norm_hidden_states)
        head = replace(config.spec_config.confidence, input="pre_norm", bias=False)
        spec = replace(config.spec_config, confidence=head)
        model = build_draft_model(replace(config, spec_config=spec))
        self.assertIsNone(model.confidence_head.proj.bias)
        with torch.no_grad():
            model.confidence_head.proj.weight.normal_()
        output = model(*args, predecessor_ids=previous)
        readout = output.pre_norm_hidden_states
        # The readout is the final norm's input; the head projects it in fp32.
        torch.testing.assert_close(
            model.backbone.final_norm(readout), output.hidden_states, rtol=0, atol=0
        )
        embedded = model.markov_head.get_prev_embeddings(previous.reshape(2, 2, 4))
        features = torch.cat((readout.reshape(2, 2, 4, 32), embedded), dim=-1)
        expected = features.float() @ model.confidence_head.proj.weight.float()[0]
        torch.testing.assert_close(
            output.confidence_scores, expected.reshape(2, 8), rtol=0, atol=0
        )
        hidden_only = model(*args, output_logits=False)
        self.assertIsNotNone(hidden_only.pre_norm_hidden_states)
        with self.assertRaisesRegex(ValueError, "pre_norm_hidden"):
            model.project(output.hidden_states, predecessor_ids=previous)
        # The fp32 projection also runs on a meta build, where autocast is refused.
        meta = build_draft_model(replace(config, spec_config=spec), device="meta")
        empty = torch.empty(2, 8, meta.confidence_head.proj.in_features, device="meta")
        self.assertEqual(meta.confidence_head(empty).shape, (2, 8))
        # Markov embeddings follow pre_norm_hidden's dtype, not post-norm hidden's dtype.
        captured = []
        hook = model.confidence_head.register_forward_pre_hook(
            lambda mod, inp: captured.append(inp[0].dtype)
        )
        try:
            model.project(
                output.hidden_states.float(),
                predecessor_ids=previous,
                pre_norm_hidden=readout.bfloat16(),
            )
        finally:
            hook.remove()
        self.assertEqual(captured, [torch.bfloat16])
        bf16_model = copy.deepcopy(model).bfloat16()
        captured_bf16 = []
        hook_bf16 = bf16_model.confidence_head.register_forward_pre_hook(
            lambda mod, inp: captured_bf16.append(inp[0].dtype)
        )
        try:
            bf16_model.project(
                output.hidden_states.bfloat16(),
                predecessor_ids=previous,
                pre_norm_hidden=readout.float(),
            )
        finally:
            hook_bf16.remove()
        self.assertEqual(captured_bf16, [torch.float32])

    def test_deepseek_v41_preset_has_the_checkpoint_draft_layout(self):
        """On meta: the 75 tensors and 14,225,362,146 values of the checkpoint's mtp.* draft."""
        path = Path(__file__).parents[2] / "specforge/config/draft/presets"
        payload = yaml.safe_load((path / "deepseek-v4.1-flash-dspark.yaml").read_text())
        config = parse_draft(payload, target_config=None)
        model = build_draft_model(config, device="meta", dtype=torch.bfloat16)
        shapes = {name: tuple(v.shape) for name, v in model.state_dict().items()}
        self.assertEqual(len(shapes), 75)
        self.assertEqual(sum(map(math.prod, shapes.values())), 14_225_362_146)
        for name, shape in {
            "backbone.layers.2.self_attn.o_a_proj.weight": (8192, 4096),
            "backbone.layers.2.self_attn.sinks": (64,),
            "backbone.layers.2.attention_connection.fn": (24, 20480),
            "backbone.layers.2.mlp.experts.gate_up_proj": (128, 4608, 5120),
            "backbone.layers.2.mlp.gate.expert_bias": (128,),
            "fusion.fc.weight": (5120, 15360),
            "markov_head.markov_w1.weight": (129280, 256),
            "confidence_head.proj.weight": (1, 5376),
        }.items():
            self.assertEqual(shapes[name], shape, name)

    def test_deepseek_v41_components_run_together(self):
        torch.manual_seed(0)
        config = deepseek_v41_model_config()
        model = build_draft_model(config)
        with torch.no_grad():
            model.confidence_head.proj.weight.normal_()
        args, previous = model_inputs(config)
        output = model(*args, predecessor_ids=previous)
        self.assertEqual(tuple(output.logits.shape), (2, 8, 64))
        self.assertEqual(len(output.expert_routing), 2)
        self.assertTrue(torch.isfinite(output.confidence_scores).all())
        (output.logits.sum() + output.confidence_scores.sum()).backward()
        for name, parameter in model.named_parameters():
            self.assertEqual(parameter.grad is not None, parameter.requires_grad, name)

    def test_binding_checkpoint_and_hf_restore(self):
        config = model_config(bound=True)
        actual = build_draft_model(config)
        weights = {name: torch.randn(64, 32) for name in config.target_bindings}
        for name, value in weights.items():
            getattr(actual, name).load_target_weight(value)
        checkpointed = copy.deepcopy(actual)
        checkpointed.gradient_checkpointing_enable()
        args, previous = model_inputs(config)
        output = actual(*args, predecessor_ids=previous)
        expected = checkpointed(*args, predecessor_ids=previous)
        torch.testing.assert_close(
            (output.logits, output.confidence_scores),
            (expected.logits, expected.confidence_scores),
            rtol=0,
            atol=0,
        )
        (output.logits.sum() + output.confidence_scores.sum()).backward()
        (expected.logits.sum() + expected.confidence_scores.sum()).backward()
        for name, parameter in actual.named_parameters():
            self.assertEqual(parameter.grad is not None, parameter.requires_grad, name)
            if parameter.requires_grad:
                torch.testing.assert_close(
                    parameter.grad,
                    dict(checkpointed.named_parameters())[name].grad,
                    rtol=0,
                    atol=0,
                )
        with TemporaryDirectory() as path:
            actual.save_pretrained(path)
            restored = DSparkDraftModel.from_pretrained(path)
        for name, value in weights.items():
            module = getattr(restored, name)
            if module.weight.is_meta:
                module.to_empty(device="cpu")
            module.load_target_weight(value)
        result = restored(*args, predecessor_ids=previous)
        torch.testing.assert_close(result.logits, output.logits, rtol=0, atol=0)
        torch.testing.assert_close(
            result.confidence_scores, output.confidence_scores, rtol=0, atol=0
        )
        self.assertNotIn("lm_head.weight", actual.state_dict())

    def test_optional_heads_hidden_only_meta_and_input_contract(self):
        config = model_config(None, confidence=False)
        actual = build_draft_model(config)
        args, _ = model_inputs(config)
        output = actual(*args)
        self.assertIsNone(actual.markov_head)
        self.assertIsNone(actual.confidence_head)
        self.assertIsNone(output.confidence_scores)
        torch.testing.assert_close(
            output.logits, actual.lm_head(output.hidden_states), rtol=0, atol=0
        )
        headed = build_draft_model(model_config())
        hidden = headed(*args, output_logits=False)
        self.assertIsNone(hidden.logits)
        self.assertIsNone(hidden.confidence_scores)
        with self.assertRaisesRegex(ValueError, "requires predecessor_ids"):
            headed(*args)
        with self.assertRaisesRegex(ValueError, "whole draft blocks"):
            headed(args[0][:, :-1], args[1], args[2])
        with self.assertRaisesRegex(ValueError, "integer IDs"):
            headed(*args, predecessor_ids=args[0].float())
        meta = build_draft_model(model_config(), device="meta", dtype=torch.bfloat16)
        self.assertTrue(
            all(p.is_meta and p.dtype == torch.bfloat16 for p in meta.parameters())
        )
        tied = build_draft_model(replace(config, tie_word_embeddings=True))
        self.assertIs(tied.embed_tokens.weight, tied.lm_head.weight)

    def test_moe_layer_build_forward_backward_and_activation_checkpointing(self):
        config = moe_model_config()
        model = build_draft_model(config)
        (layer,) = moe_layers(model)
        self.assertIs(layer.config, config.mlp_configs["moe"])
        checkpointed = copy.deepcopy(model)
        checkpointed.gradient_checkpointing_enable()
        args, previous = model_inputs(config)
        output = model(*args, predecessor_ids=previous)
        expected = checkpointed(*args, predecessor_ids=previous)
        torch.testing.assert_close(
            (expected.logits, expected.confidence_scores),
            (output.logits, output.confidence_scores),
            rtol=0,
            atol=0,
        )
        # The MoE layer's routing travels out as a typed output; dense layers add none.
        (routing,) = output.expert_routing
        (expected_routing,) = expected.expert_routing
        self.assertEqual(tuple(routing.expert_ids.shape), (16, 2))
        self.assertEqual(tuple(routing.scores.shape), (16, 4))
        self.assertTrue(routing.scores.requires_grad)
        self.assertTrue(torch.equal(routing.expert_ids, expected_routing.expert_ids))
        torch.testing.assert_close(
            routing.scores, expected_routing.scores, rtol=0, atol=0
        )
        # Backprop through routing.scores too so checkpointing covers aux-loss gradients.
        (
            output.logits.sum()
            + output.confidence_scores.sum()
            + routing.scores.square().sum()
        ).backward()
        (
            expected.logits.sum()
            + expected.confidence_scores.sum()
            + expected_routing.scores.square().sum()
        ).backward()
        dense = build_draft_model(model_config())
        self.assertEqual(dense(*args, predecessor_ids=previous).expert_routing, ())
        others = dict(checkpointed.named_parameters())
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            self.assertIsNotNone(parameter.grad, name)
            torch.testing.assert_close(
                parameter.grad, others[name].grad, rtol=0, atol=0
            )

    def test_moe_restore_keeps_the_fp32_expert_bias_and_checks_the_node(self):
        config = moe_model_config()
        model = build_draft_model(config)
        (layer,) = moe_layers(model)
        with torch.no_grad():
            # Non-bf16-exact values verify fp32 precision survives a bf16 restore.
            layer.gate.expert_bias.copy_(
                torch.tensor([0.001, -0.002, 0.1234567, -0.0001])
            )
        args, previous = model_inputs(config)
        output = model(*args, predecessor_ids=previous).logits
        with TemporaryDirectory() as path:
            model.save_pretrained(path)
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(dtype=dtype):
                    restored = DSparkDraftModel.from_pretrained(path, dtype=dtype)
                    (restored_layer,) = moe_layers(restored)
                    self.assertEqual(restored_layer.gate.weight.dtype, dtype)
                    self.assertEqual(
                        restored_layer.gate.expert_bias.dtype, torch.float32
                    )
                    torch.testing.assert_close(
                        restored_layer.gate.expert_bias,
                        layer.gate.expert_bias,
                        rtol=0,
                        atol=0,
                    )
                    if dtype == torch.float32:
                        result = restored(*args, predecessor_ids=previous).logits
                        torch.testing.assert_close(result, output, rtol=0, atol=0)
            # A node without the bias rejects a checkpoint that carries one.
            config_path = Path(path, "config.json")
            payload = json.loads(config_path.read_text())
            payload["mlp_configs"]["moe"]["router"]["expert_bias"] = False
            config_path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "unexpected_keys"):
                DSparkDraftModel.from_pretrained(path)

    def test_moe_load_infers_the_dtype_past_the_fixed_fp32_expert_bias(self):
        self.assertEqual(TopKRouter.fixed_dtype_buffers, ("expert_bias",))
        model = build_draft_model(moe_model_config(), dtype=torch.bfloat16)
        with TemporaryDirectory() as path:
            model.save_pretrained(path)
            restored = load_draft(path)
            (layer,) = moe_layers(restored)
            self.assertEqual(layer.gate.weight.dtype, torch.bfloat16)
            self.assertEqual(layer.gate.expert_bias.dtype, torch.float32)
            self.assertEqual({p.dtype for p in restored.parameters()}, {torch.bfloat16})
            # One bf16 weight rewritten as fp16 leaves no single dtype to follow.
            (file,) = Path(path).glob("*.safetensors")
            tensors = load_file(file)
            name = next(k for k, t in tensors.items() if t.dtype == torch.bfloat16)
            tensors[name] = tensors[name].half()
            save_file(tensors, file, metadata={"format": "pt"})
            with self.assertRaisesRegex(ValueError, "pass dtype explicitly"):
                load_draft(path)
            explicit = load_draft(path, dtype=torch.bfloat16)
            self.assertEqual(explicit.state_dict()[name].dtype, torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
