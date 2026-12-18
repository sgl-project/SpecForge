"""IQuest-Q1 target config compatibility, draft presets, and SGLang export."""

import unittest
from dataclasses import replace
from pathlib import Path

import yaml

from specforge.checkpoint.formats.sglang import convert_config
from specforge.checkpoint.formats.sglang.converters import serving_weights
from specforge.config.draft.codec import encode_config, parse_draft
from specforge.config.draft.codec.target import resolve_target_logits, validate_target
from specforge.config.draft.logits import NoLogitTransformSpec
from specforge.modeling import build_draft_model

ROOT = Path(__file__).resolve().parents[2]
PRESETS = ROOT / "specforge/config/draft/presets"

# Mirrors IQuestLab/IQuest-Q1 config.json (320B-A15B MoE, 88 layers).
IQUEST_Q1_TARGET_CONFIG = {
    "architectures": ["IQuestQ1ForCausalLM"],
    "model_type": "iquest_q1",
    "dtype": "bfloat16",
    "hidden_size": 3072,
    "dense_intermediate_size": 12288,
    "intermediate_size": 1536,
    "num_hidden_layers": 88,
    "num_attention_heads": 48,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "vocab_size": 160000,
    "max_position_embeddings": 524288,
    "rms_norm_eps": 1e-06,
    "rope_theta": 1000000,
    "rotary_dim": 32,
    "sliding_window": 4096,
    "swa_rope_theta": 10000.0,
    "enable_sink_attention": True,
    "fuse_sink_attention": True,
    "moe_router_dtype": "fp32",
    "enable_lm_head_fp32": True,
    "embed_scale": 1.0,
    "attn_out_scale": 1.0,
    "ffn_out_scale": 0.53881590608,
    "logit_scale": 1.0,
    "tie_word_embeddings": False,
}


def _shrink_preset(config, *, vocab_size: int = 512, draft_vocab_size: int = 512):
    """Scale preset widths down for fast CPU weight materialization and export checks."""
    return replace(
        config,
        hidden_size=64,
        vocab_size=vocab_size,
        draft_vocab_size=draft_vocab_size,
        max_position_embeddings=1024,
        attention_configs={
            name: replace(
                node,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
            )
            for name, node in config.attention_configs.items()
        },
        mlp_configs={
            name: replace(node, intermediate_size=128)
            for name, node in config.mlp_configs.items()
        },
        spec_config=replace(
            config.spec_config,
            target_features=replace(
                config.spec_config.target_features,
                hidden_size=64,
            ),
        ),
    )


class IQuestQ1SupportTest(unittest.TestCase):
    def test_target_logit_transform_is_neutral(self):
        self.assertEqual(
            resolve_target_logits(IQUEST_Q1_TARGET_CONFIG), NoLogitTransformSpec()
        )

    def test_dflash2_preset_validates_builds_and_exports_for_sglang(self):
        raw = yaml.safe_load((PRESETS / "iquest-q1-dflash2.yaml").read_text())
        config = parse_draft(raw, target_config=IQUEST_Q1_TARGET_CONFIG)
        validate_target(config, IQUEST_Q1_TARGET_CONFIG)
        self.assertEqual(
            parse_draft(encode_config(config), target_config=IQUEST_Q1_TARGET_CONFIG),
            config,
        )

        model = build_draft_model(config, device="meta")
        self.assertEqual(model.config.draft.hidden_size, 3072)
        self.assertEqual(model.config.draft.vocab_size, 160000)

        exported = convert_config(config)
        self.assertEqual(exported["architectures"], ["DFlash2DraftModel"])
        self.assertEqual(exported["hidden_size"], 3072)
        self.assertEqual(exported["vocab_size"], 160000)
        self.assertEqual(exported["dflash_config"]["mask_token_id"], 511)
        self.assertEqual(
            exported["dflash_config"]["target_layer_ids"], [1, 22, 43, 64, 85]
        )

        # Keep vocab_size=512 so mask_token_id=511 stays valid during weight export.
        small = _shrink_preset(config, vocab_size=512, draft_vocab_size=512)
        small_model = build_draft_model(small)
        weights = serving_weights(small, small_model.state_dict())
        self.assertIn("fc.weight", weights)
        self.assertIn("norm.weight", weights)
        self.assertIn("layers.0.self_attn.q_proj.weight", weights)
        self.assertIn("layers.4.mlp.down_proj.weight", weights)

    def test_eagle3_preset_validates_builds_and_exports_for_sglang(self):
        raw = yaml.safe_load((PRESETS / "iquest-q1-eagle3.yaml").read_text())
        config = parse_draft(raw, target_config=IQUEST_Q1_TARGET_CONFIG)
        validate_target(config, IQUEST_Q1_TARGET_CONFIG)
        self.assertEqual(
            parse_draft(encode_config(config), target_config=IQUEST_Q1_TARGET_CONFIG),
            config,
        )

        model = build_draft_model(config, device="meta")
        self.assertEqual(model.config.draft.hidden_size, 3072)
        self.assertEqual(model.config.draft.vocab_size, 160000)
        self.assertEqual(model.config.draft.draft_vocab_size, 32000)

        exported = convert_config(config)
        self.assertEqual(exported["architectures"], ["LlamaForCausalLMEagle3"])
        self.assertEqual(exported["hidden_size"], 3072)
        self.assertEqual(exported["vocab_size"], 160000)
        self.assertEqual(exported["draft_vocab_size"], 32000)
        self.assertEqual(
            exported["eagle_config"]["eagle_aux_hidden_state_layer_ids"], [1, 43, 84]
        )

        small = _shrink_preset(config, vocab_size=512, draft_vocab_size=128)
        small_model = build_draft_model(small)
        weights = serving_weights(small, small_model.state_dict())
        self.assertIn("fc.weight", weights)
        self.assertIn("norm.weight", weights)
        self.assertIn("layers.0.self_attn.q_proj.weight", weights)
        self.assertIn("lm_head.weight", weights)
        self.assertIn("d2t", weights)
        self.assertIn("t2d", weights)


if __name__ == "__main__":
    unittest.main()
