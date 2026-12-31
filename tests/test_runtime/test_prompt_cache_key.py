"""Prompt-cache identity: keys must change when any tokenization input changes."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from specforge.training.assembly import _prompt_cache_key


def _cache_config(path: str):
    return SimpleNamespace(
        draft="specforge/config/draft/presets/llama3-8B-eagle3.yaml",
        initialization=None,
        data=SimpleNamespace(
            prompts_path="",
            train_data_path=path,
            max_length=4096,
            chat_template="llama3",
            is_preformatted=False,
            train_only_last_turn=False,
            max_prompts=None,
            media_kinds=[],
        ),
        model=SimpleNamespace(
            target_model_path="org/target-model",
            input_modality="text",
        ),
        training=SimpleNamespace(objective="eagle3"),
    )


class TestPromptCacheKey(unittest.TestCase):
    def test_tracks_source_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "prompts.jsonl")
            path.write_text('{"text":"first"}\n', encoding="utf-8")
            config = _cache_config(str(path))
            first = _prompt_cache_key(config)
            path.write_text('{"text":"second"}\n', encoding="utf-8")
            second = _prompt_cache_key(config)

        self.assertNotEqual(first, second)

    def test_does_not_track_weight_initialization(self):
        # A resume clears `initialization`; the prompts it needs are the same.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "prompts.jsonl")
            path.write_text('{"text":"same"}\n', encoding="utf-8")
            config = _cache_config(str(path))
            started = _prompt_cache_key(config)
            config.initialization = SimpleNamespace(
                model_dump=lambda: {"checkpoint": "weights"}
            )
            self.assertEqual(_prompt_cache_key(config), started)

    def test_tracks_enabled_media_kinds_independent_of_list_order(self):
        """Rows cached without a kind would keep no reference to its media."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "prompts.jsonl")
            path.write_text('{"text":"same"}\n', encoding="utf-8")
            config = _cache_config(str(path))
            keys = {}
            for label, kinds in (
                ("none", []),
                ("image", ["image"]),
                ("iv", ["image", "video"]),
                ("vi", ["video", "image"]),
            ):
                config.data.media_kinds = kinds
                keys[label] = _prompt_cache_key(config)
        self.assertEqual(keys["iv"], keys["vi"])
        self.assertEqual(len({keys["none"], keys["image"], keys["iv"]}), 3)

    def test_tracks_tokenizer_chat_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "prompts.jsonl")
            path.write_text('{"text":"same"}\n', encoding="utf-8")
            config = _cache_config(str(path))
            first = _prompt_cache_key(
                config, tokenizer=SimpleNamespace(chat_template="template-a")
            )
            second = _prompt_cache_key(
                config, tokenizer=SimpleNamespace(chat_template="template-b")
            )
            missing = _prompt_cache_key(config, tokenizer=None)

        self.assertNotEqual(first, second)
        self.assertNotEqual(first, missing)


if __name__ == "__main__":
    unittest.main()
