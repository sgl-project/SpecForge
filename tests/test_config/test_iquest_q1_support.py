"""IQuest-Q1 target config compatibility, draft presets, and SGLang export."""

import unittest
from pathlib import Path

import yaml

from specforge.checkpoint.formats.sglang import convert_config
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
    "logit_scale": 1.0,
    "tie_word_embeddings": False,
}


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
        self.assertEqual(exported["hidden_size"], 3072)
        self.assertEqual(exported["vocab_size"], 160000)
        self.assertEqual(exported["dflash_config"]["mask_token_id"], 511)
        self.assertEqual(
            exported["dflash_config"]["target_layer_ids"], [1, 22, 43, 64, 85]
        )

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
        self.assertEqual(exported["hidden_size"], 3072)
        self.assertEqual(exported["vocab_size"], 160000)
        self.assertEqual(exported["draft_vocab_size"], 32000)
        self.assertEqual(
            exported["eagle_config"]["eagle_aux_hidden_state_layer_ids"], [1, 43, 84]
        )


if __name__ == "__main__":
    unittest.main()
