"""Composite targets whose text decoder sits under a thinker."""

import json
import tempfile
import unittest
from pathlib import Path

from specforge.checkpoint.resolve import target_configuration


class ThinkerConfigTest(unittest.TestCase):
    def test_the_thinker_text_config_is_the_target(self):
        """A sibling talker must not supply the size or tie flag."""
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen3_omni_moe",
                        "talker_config": {"text_config": {"hidden_size": 1}},
                        "thinker_config": {
                            "text_config": {
                                "hidden_size": 2048,
                                "tie_word_embeddings": True,
                            }
                        },
                    }
                )
            )
            self.assertEqual(
                target_configuration(directory),
                {"hidden_size": 2048, "tie_word_embeddings": True},
            )

    def test_outer_wrapper_tie_word_embeddings_precedence(self):
        for payload, expected in (
            (
                {
                    "model_type": "qwen2_5_omni",
                    "thinker_config": {
                        "tie_word_embeddings": False,
                        "text_config": {
                            "hidden_size": 2048,
                            "tie_word_embeddings": True,
                        },
                    },
                },
                False,
            ),
            (
                {
                    "model_type": "composite_omni",
                    "tie_word_embeddings": True,
                    "thinker_config": {
                        "tie_word_embeddings": False,
                        "text_config": {
                            "hidden_size": 2048,
                            "tie_word_embeddings": False,
                        },
                    },
                },
                True,
            ),
        ):
            with self.subTest(model_type=payload["model_type"]):
                with tempfile.TemporaryDirectory() as directory:
                    Path(directory, "config.json").write_text(json.dumps(payload))
                    self.assertIs(
                        target_configuration(directory)["tie_word_embeddings"],
                        expected,
                    )

    def test_target_weights_resolves_thinker_embed_tokens_and_lm_head(self):
        import torch
        from safetensors.torch import save_file

        from specforge.checkpoint.target import TargetWeights

        embed = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        head = torch.arange(12, 24, dtype=torch.float32).reshape(4, 3)

        # Untied thinker checkpoint with both thinker.model.embed_tokens and thinker.lm_head.
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen3_omni_moe",
                        "thinker_config": {
                            "text_config": {
                                "hidden_size": 3,
                                "vocab_size": 4,
                                "tie_word_embeddings": False,
                            }
                        },
                    }
                )
            )
            save_file(
                {
                    "thinker.model.embed_tokens.weight": embed,
                    "thinker.lm_head.weight": head,
                    "talker.lm_head.weight": torch.zeros(2, 3),
                },
                str(Path(directory, "model.safetensors")),
            )
            weights = TargetWeights(directory)
            self.assertTrue(torch.equal(weights.resolve("embed_tokens").read(), embed))
            self.assertTrue(torch.equal(weights.resolve("lm_head").read(), head))

        # Tied Qwen3-ASR checkpoint storing thinker.model.embed_tokens.weight only.
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen3_asr",
                        "thinker_config": {
                            "text_config": {
                                "hidden_size": 3,
                                "vocab_size": 4,
                                "tie_word_embeddings": True,
                            }
                        },
                    }
                )
            )
            save_file(
                {"thinker.model.embed_tokens.weight": embed},
                str(Path(directory, "model.safetensors")),
            )
            weights = TargetWeights(directory)
            self.assertTrue(torch.equal(weights.resolve("embed_tokens").read(), embed))
            self.assertTrue(torch.equal(weights.resolve("lm_head").read(), embed))


if __name__ == "__main__":
    unittest.main()
