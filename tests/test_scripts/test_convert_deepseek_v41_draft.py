"""DeepSeek-V4.1's official draft tensors convert to a canonical directory the package loads."""

import unittest
from pathlib import Path

import torch
import yaml

from scripts.convert_deepseek_v41_draft import (
    dequantize_fp4,
    dequantize_fp8,
    draft_values,
)
from specforge.config.draft.codec import parse_draft

REPO_ROOT = Path(__file__).resolve().parents[2]
PRESET = REPO_ROOT / "specforge/config/draft/presets/deepseek-v4.1-flash-dspark.yaml"
# What the draft reads from the official text_config (revision 314113f8).
OFFICIAL_TEXT = {
    "model_type": "deepseek_v41_text",
    "vocab_size": 129280,
    "hidden_size": 5120,
    "moe_intermediate_size": 2304,
    "num_hidden_layers": 40,
    "num_attention_heads": 64,
    "head_dim": 512,
    "qk_rope_head_dim": 64,
    "q_lora_rank": 1280,
    "o_lora_rank": 1024,
    "o_groups": 8,
    "hidden_act": "silu",
    "swiglu_limit": 10.0,
    "rms_norm_eps": 1e-20,
    "attention_dropout": 0.0,
    "initializer_range": 0.02,
    "tie_word_embeddings": False,
    "max_position_embeddings": 1048576,
    "rope_theta": 10000,
    "n_shared_experts": 1,
    "scoring_func": "sqrtsoftplus",
    "norm_topk_prob": True,
    "routed_scaling_factor": 1.5,
    "sliding_window": 128,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hc_eps": 1e-06,
    "num_nextn_predict_layers": 3,
    "dspark_block_size": 5,
    "dspark_noise_token_id": 128799,
    "dspark_target_layer_ids": [37, 38, 39],
    "dspark_markov_rank": 256,
    "dspark_n_routed_experts": 128,
    "dspark_num_experts_per_tok": 3,
}


def _scales(*shape):
    """e8m0 scales: powers of two from 1/8 to 2."""
    return torch.randint(124, 129, shape, dtype=torch.uint8).view(torch.float8_e8m0fnu)


class ConvertDeepseekV41DraftTest(unittest.TestCase):
    def test_official_configuration_derives_the_preset(self):
        derived = parse_draft(draft_values(OFFICIAL_TEXT), target_config=OFFICIAL_TEXT)
        preset = parse_draft(yaml.safe_load(PRESET.read_text()), target_config=None)
        self.assertEqual(derived, preset)

    def test_scales_that_do_not_tile_their_weight_are_refused(self):
        for dequantize, weight, scale in (
            (
                dequantize_fp8,
                torch.zeros(33, 64).to(torch.float8_e4m3fn),
                _scales(1, 2),
            ),
            (dequantize_fp4, torch.zeros(2, 17, dtype=torch.int8), _scales(2, 1)),
        ):
            with self.assertRaisesRegex(ValueError, "does not fit"):
                dequantize(weight, scale)


if __name__ == "__main__":
    unittest.main()
