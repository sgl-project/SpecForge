"""Which runs may set ``data.media_kinds``."""

import unittest

from pydantic import ValidationError

from specforge.application import resolve_run
from specforge.config import Config

_PRESETS = "specforge/config/draft/presets"


def _payload(draft="qwen3.5-4b-dflash.yaml", *, data=None, training=None, **transport):
    return {
        "draft": f"{_PRESETS}/{draft}",
        "model": {
            "target_model_path": "target",
            "target_backend": "sglang",
            "sglang_disable_radix_cache": not transport,
        },
        "data": {
            "train_data_path": "train.jsonl",
            "media_kinds": ["image", "video"],
            **(data or {}),
        },
        "training": {"max_steps": 1} if training is None else training,
        "deployment": {
            "mode": "disaggregated",
            "disaggregated": {
                "control_dir": "outputs/test/control",
                "backend": "mooncake",
                "server_urls": ["http://127.0.0.1:30000"],
                "mooncake_metadata_server": "http://127.0.0.1:35880/metadata",
                "mooncake_master_server_addr": "127.0.0.1:35551",
                **transport,
            },
        },
    }


class MediaTrainingTest(unittest.TestCase):
    def test_block_drafts_accept_media(self):
        for draft in (
            "qwen3.5-4b-dflash.yaml",
            "qwen3.5-4b-dflash2.yaml",
            "qwen3.5-4b-domino.yaml",
            "qwen3.6-27b-dspark.yaml",
        ):
            with self.subTest(draft):
                resolve_run(Config.model_validate(_payload(draft)))

    def test_drafts_that_read_prompt_embeddings_reject_media(self):
        """They would train on embeddings of placeholder tokens."""
        for draft in (
            "qwen3-8b-eagle3.yaml",
            "qwen3-8b-peagle.yaml",
            "qwen3.6-27b-dmtp.yaml",
        ):
            with self.subTest(draft):
                config = Config.model_validate(_payload(draft))
                with self.assertRaisesRegex(ValueError, "does not support data.media"):
                    resolve_run(config)

    def test_the_schedule_must_not_depend_on_the_number_of_prompts(self):
        config = Config.model_validate(_payload(training={"num_epochs": 1}))
        with self.assertRaisesRegex(ValueError, "requires training.max_steps"):
            resolve_run(config)

    def test_prefix_cached_capture_is_rejected(self):
        config = Config.model_validate(_payload(server_capture_prefix_cache=True))
        with self.assertRaisesRegex(ValueError, "server_capture_prefix_cache=true"):
            resolve_run(config)

    def test_sources_without_conversations_are_rejected(self):
        for data in (
            {"is_preformatted": True},
            {"train_data_path": "", "prompts_path": "prompts.jsonl"},
        ):
            with self.subTest(data):
                with self.assertRaisesRegex(ValidationError, "requires conversations"):
                    Config.model_validate(_payload(data=data))


class SpeechTrainingTest(unittest.TestCase):
    """``model.target_backend: sglang_omni``."""

    def _resolve(
        self, *, backend="sglang_omni", kinds=("audio",), data=None, **managed
    ):
        payload = _payload("qwen3-asr-1.7b-dflash.yaml", data=data)
        payload["data"]["media_kinds"] = list(kinds)
        payload["model"] = {"target_model_path": "target", "target_backend": backend}
        if managed:
            transport = payload["deployment"]["disaggregated"]
            for name in ("server_urls", "mooncake_metadata_server"):
                del transport[name]
            del transport["mooncake_master_server_addr"]
            transport["managed_local"] = {
                "trainer_cuda_visible_devices": ["1"],
                "capture_servers": [
                    {"port": 30000, "cuda_visible_devices": ["0"], **managed["server"]}
                ],
            }
        return resolve_run(Config.model_validate(payload))

    def test_audio_and_the_omni_backend_require_each_other(self):
        self._resolve()
        for backend, kinds in (
            ("sglang", ["audio"]),
            ("sglang_omni", []),
            ("sglang_omni", ["image"]),
        ):
            with self.subTest(backend=backend, kinds=kinds):
                with self.assertRaisesRegex(ValueError, "require each other"):
                    self._resolve(backend=backend, kinds=kinds)
        with self.assertRaisesRegex(ValueError, "audio only"):
            self._resolve(kinds=["audio", "image"])

    def test_the_reply_source_applies_to_speech_only(self):
        self._resolve(data={"speech_reply_source": "dataset"})
        config = Config.model_validate(
            _payload(data={"speech_reply_source": "dataset"})
        )
        with self.assertRaisesRegex(ValueError, "speech_reply_source applies to"):
            resolve_run(config)

    def test_sglang_settings_the_omni_server_would_ignore_are_rejected(self):
        self._resolve(server={"mem_fraction_static": 0.5})
        for setting in (
            {"tp_size": 2, "cuda_visible_devices": ["0", "2"]},
            {"attention_backend": "fa3"},
        ):
            with self.subTest(setting):
                with self.assertRaisesRegex(ValueError, "ignored by SGLang-Omni"):
                    self._resolve(server=setting)


if __name__ == "__main__":
    unittest.main()
