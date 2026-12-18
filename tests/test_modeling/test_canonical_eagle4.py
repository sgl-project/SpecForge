"""Full-vocabulary EAGLE3 retrieval-head, fusion, feedback-norm and serving export tests."""

import copy
import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file

from specforge.algorithms.objectives import build_objective_model
from specforge.checkpoint.draft_dir import write_artifact
from specforge.checkpoint.formats.sglang import convert_config
from specforge.checkpoint.formats.sglang.converters import serving_weights
from specforge.config.draft.architecture import RetrievalHeadSpec
from specforge.config.draft.codec import decode_config, encode_config
from specforge.config.draft.rope import NoRoPESpec
from specforge.export.model import export_draft
from specforge.modeling import build_draft_model
from tests.test_modeling.test_canonical_eagle3 import model_config


def eagle4_style_config(
    *,
    fusion=True,
    norm_output=True,
    post_mlp_norm=False,
    no_rope=False,
    retrieval_head=RetrievalHeadSpec(rank=4, num_candidates=8, learned=False),
):
    base = model_config(normalize=True, norm_output=norm_output, target_width=32)
    return replace(
        base,
        draft_vocab_size=base.vocab_size,
        rope_parameters=NoRoPESpec() if no_rope else base.rope_parameters,
        attention_configs={
            k: replace(v, sliding_window=3) for k, v in base.attention_configs.items()
        },
        spec_config=replace(
            base.spec_config,
            attention_fusion=fusion,
            post_mlp_norm=post_mlp_norm,
            retrieval_head=retrieval_head,
        ),
    )


class Eagle3RetrievalHeadAndServingTest(unittest.TestCase):
    def check_stage1_kl_training_and_serving_export(
        self, fusion, norm_output, post_mlp_norm
    ):
        torch.manual_seed(21)
        config = eagle4_style_config(
            fusion=fusion, norm_output=norm_output, post_mlp_norm=post_mlp_norm
        )
        self.assertEqual(decode_config(encode_config(config)), config)
        model = build_draft_model(config, backend="sdpa")
        self.assertTrue(model.vocabulary.ready)
        self.assertFalse(
            any("efficient_lm_head" in name for name in model.state_dict())
        )
        runtime = build_objective_model(
            model,
            loss={"terms": {"token": {"kind": "kl"}}},
            options={"ttt_length": 2},
            target_head=torch.nn.Linear(32, config.vocab_size, bias=False),
        )
        batch = dict(
            input_ids=torch.arange(8)[None],
            loss_mask=torch.ones(1, 8),
            attention_mask=torch.ones(1, 8),
            hidden_states=torch.randn(1, 8, 96),
            target_last_hidden_states=torch.randn(1, 8, 32),
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        before = model.lm_head.weight.detach().clone()
        result = runtime(batch, step=0, total_steps=1)
        self.assertTrue(torch.isfinite(result.loss))
        result.loss.backward()
        if post_mlp_norm:
            grad = model.backbone.layers[0].post_mlp_layernorm.weight.grad
            self.assertIsNotNone(grad)
            self.assertGreater(grad.abs().sum().item(), 0)
        optimizer.step()
        self.assertFalse(torch.equal(before, model.lm_head.weight))
        state = {k: v.clone() for k, v in model.state_dict().items()}
        serving_config = convert_config(
            replace(config, target_bindings=("embed_tokens",))
        )
        exported = serving_weights(config, state)
        self.assertEqual(serving_config["architectures"], ["LlamaForCausalLMEagle4"])
        self.assertEqual(serving_config["attn_norm"], fusion)
        self.assertEqual(serving_config["enable_post_mlp_norm"], post_mlp_norm)
        self.assertEqual(serving_config["sliding_window"], 3)
        torch.testing.assert_close(
            exported["lm_head.weight"], state["lm_head.weight"], rtol=0, atol=0
        )
        torch.testing.assert_close(
            exported["fc.weight"], state["fusion.fc.weight"], rtol=0, atol=0
        )
        self.assertIn("midlayer.self_attn.q_proj.weight", exported)
        if post_mlp_norm:
            self.assertIn("midlayer.post_mlp_layernorm.weight", exported)
        u, s, vh = torch.linalg.svd(state["lm_head.weight"], full_matrices=False)
        torch.testing.assert_close(
            exported["efficient_lm_head.weight"]
            @ exported["efficient_lm_head_down_proj.weight"],
            (u[:, :4] * s[:4]) @ vh[:4],
        )

    def test_stage1_kl_and_serving_export_matrix(self):
        cases = (
            (True, True, False),
            (True, False, False),
            (True, False, True),
            (False, True, False),
            (False, False, True),
        )
        for fusion, norm_output, post_mlp_norm in cases:
            with self.subTest(
                fusion=fusion, norm_output=norm_output, post_mlp_norm=post_mlp_norm
            ):
                self.check_stage1_kl_training_and_serving_export(
                    fusion, norm_output, post_mlp_norm
                )

    def test_fusion_residual_is_unnormalized_projection(self):
        model = build_draft_model(eagle4_style_config(), backend="sdpa")
        stage = model.backbone.layers[0]
        embeds, features = torch.randn(2, 4, 32), torch.randn(2, 4, 32)
        attention_input, residual = stage.prepare_fusion(embeds, features)
        expected = stage.eh_proj(
            torch.cat((stage.input_layernorm(embeds), stage.hidden_norm(features)), -1)
        )
        torch.testing.assert_close(residual, expected)
        torch.testing.assert_close(
            attention_input, stage.pre_attention_layernorm(expected)
        )

    def test_post_mlp_norm_applies_only_to_feedback_hidden(self):
        config = eagle4_style_config(norm_output=False, post_mlp_norm=True)
        model = build_draft_model(config, backend="sdpa")
        hidden = torch.randn(2, 4, 32)
        torch.testing.assert_close(
            model.feedback_hidden(hidden),
            model.backbone.layers[0].post_mlp_layernorm(hidden),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            model.compute_logits(hidden),
            model.lm_head(model.backbone.final_norm(hidden)),
            rtol=0,
            atol=0,
        )

    def test_meta_device_and_dtype_construction(self):
        config = eagle4_style_config(fusion=True, norm_output=False, post_mlp_norm=True)
        model = build_draft_model(
            config, backend="eager", device="meta", dtype=torch.bfloat16
        )
        for parameter in model.parameters():
            self.assertEqual(parameter.device.type, "meta")
            self.assertEqual(parameter.dtype, torch.bfloat16)

    def test_cached_rollout_matches_explicit_prefix_with_window(self):
        from specforge.algorithms.objectives.inputs import sequence_inputs

        for no_rope in (False, True):
            with self.subTest(no_rope=no_rope):
                model = build_draft_model(
                    eagle4_style_config(no_rope=no_rope), backend="sdpa"
                )
                other = copy.deepcopy(model)
                ids = torch.arange(8)[None]
                features = torch.randn(1, 8, 96)
                hidden, expected = model.fusion(features), other.fusion(features)
                cache = model.new_rollout("sdpa")
                anchor = torch.arange(8)
                positions, prefix = [], None
                for depth in range(3):
                    actual = cache.step(ids, hidden, torch.ones_like(ids), anchor[None])
                    positions.append((anchor + depth)[None])
                    keys = anchor.repeat(depth + 1)
                    depths = torch.arange(depth + 1).repeat_interleave(8)
                    visible = (
                        (depths[None] == 0) & (anchor[:, None] >= keys[None])
                    ) | (anchor[:, None] == keys[None])
                    valid = anchor < 8 - depth
                    visible = visible & valid[:, None] & valid.repeat(depth + 1)[None]
                    out = other(
                        ids,
                        None,
                        sequence_inputs(
                            other.config.draft,
                            positions[-1],
                            visible[None],
                            key_positions=torch.cat(positions, 1),
                        ),
                        recurrent_hidden=expected,
                        kv_prefix=prefix,
                        output_logits=False,
                    )
                    torch.testing.assert_close(actual, out.hidden_states)
                    hidden = model.feedback_hidden(actual)
                    expected = other.feedback_hidden(out.hidden_states)
                    prefix = out.kv.prepend(prefix)

    def test_plain_eagle3_keeps_eagle3_serving_format(self):
        plain = model_config(bound=True, target_width=32)
        serving_config = convert_config(plain)
        self.assertEqual(serving_config["architectures"], ["LlamaForCausalLMEagle3"])

    def test_canonical_checkpoint_to_serving_directory(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        tmp_path = Path(temporary.name)

        config = eagle4_style_config()
        model = build_draft_model(config)
        state = {
            k: v for k, v in model.state_dict().items() if k != "embed_tokens.weight"
        }
        bound_config = replace(config, target_bindings=("embed_tokens",))
        source, output = tmp_path / "checkpoint", tmp_path / "serving"
        write_artifact(source, encode_config(bound_config), state)
        export_draft(str(source), str(output), converter="sglang")
        saved = load_file(str(output / "model.safetensors"))
        self.assertEqual(
            json.loads((output / "config.json").read_text())["architectures"],
            ["LlamaForCausalLMEagle4"],
        )
        torch.testing.assert_close(
            saved["lm_head.weight"], model.lm_head.weight, rtol=0, atol=0
        )
        self.assertIn("efficient_lm_head.weight", saved)
        self.assertNotIn("embed_tokens.weight", saved)


if __name__ == "__main__":
    unittest.main()
