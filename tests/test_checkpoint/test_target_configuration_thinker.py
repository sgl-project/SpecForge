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


if __name__ == "__main__":
    unittest.main()
