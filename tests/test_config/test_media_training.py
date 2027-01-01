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

    def test_managed_local_prefix_cache_budget_is_rejected_with_media(self):
        payload = {
            "draft": f"{_PRESETS}/qwen3.5-4b-dflash.yaml",
            "model": {
                "target_model_path": "target",
                "target_backend": "sglang",
                "sglang_disable_radix_cache": False,
            },
            "data": {
                "train_data_path": "train.jsonl",
                "media_kinds": ["image"],
            },
            "training": {"max_steps": 1},
            "deployment": {
                "mode": "disaggregated",
                "disaggregated": {
                    "control_dir": "outputs/test/control",
                    "backend": "mooncake",
                    "managed_local": {
                        "trainer_cuda_visible_devices": ["1"],
                        "capture_servers": [
                            {
                                "port": 30000,
                                "cuda_visible_devices": ["0"],
                                "prefix_cache_bytes": 1048576,
                            }
                        ],
                    },
                },
            },
        }
        config = Config.model_validate(payload)
        with self.assertRaisesRegex(ValueError, "prefix_cache_bytes"):
            resolve_run(config)

    def test_custom_server_input_adapter_is_rejected_with_media(self):
        from dataclasses import replace

        from specforge.algorithms.registry import AlgorithmRegistration
        from specforge.application.planning import validate_resolved_run

        config = Config.model_validate(_payload("qwen3.5-4b-dflash.yaml"))
        resolved = resolve_run(config)
        streaming = resolved.algorithm.providers.server_streaming_for("text")
        with_adapter = replace(
            streaming,
            build_input_adapter=lambda _cfg: object(),
        )
        providers = replace(
            resolved.algorithm.providers,
            server_streaming=(with_adapter,),
        )
        custom_alg = AlgorithmRegistration(
            spec=resolved.algorithm.spec,
            providers=providers,
        )
        with self.assertRaisesRegex(ValueError, "custom ServerInputAdapter"):
            validate_resolved_run(config, custom_alg)

    def test_resolve_run_media_and_qwen3_vl_template_normalize_media_kinds(self):
        import json
        import tempfile
        from pathlib import Path

        from specforge.training.assembly import resolve_run_media
        from specforge.training.model_loading import resolve_draft_config
        from tests.test_data.test_media import _make_tokenizer

        tokenizer = _make_tokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp, "qwen3_vl_target")
            target.mkdir()
            (target / "config.json").write_text(
                json.dumps({"model_type": "qwen3_vl"}), encoding="utf-8"
            )
            results = []
            for kinds in (["image", "video"], ["video", "image"]):
                raw = _payload(
                    "qwen3.5-4b-dflash.yaml",
                    data={"chat_template": "qwen3-vl", "media_kinds": kinds},
                )
                raw["model"]["target_model_path"] = str(target)
                cfg = Config.model_validate(raw)
                resolved = resolve_run(cfg)
                draft_cfg = resolve_draft_config(cfg)
                support, options = resolve_run_media(
                    cfg, resolved.algorithm, draft_cfg, tokenizer
                )
                results.append((support, options))

        (support_iv, options_iv), (support_vi, options_vi) = results
        self.assertEqual(support_iv.kinds, ("image", "video"))
        self.assertEqual(support_iv, support_vi)
        self.assertEqual(list(options_iv.expansion_rules), ["image", "video"])
        self.assertEqual(options_iv, options_vi)

    def test_online_producer_assembly_wires_media_adapter_without_eager_server_probe(
        self,
    ):
        import json
        import os
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest import mock

        from specforge.inference.adapters.media_capture import (
            MediaProcessingConsistency,
            MediaServerCaptureAdapter,
        )
        from specforge.training.assembly import build_training_run
        from tests.test_data.test_media import _make_tokenizer

        tokenizer = _make_tokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp, "qwen3_5_target")
            target.mkdir()
            (target / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen3_5",
                        "text_config": {
                            "hidden_size": 2560,
                            "num_hidden_layers": 36,
                            "vocab_size": 248320,
                        },
                    }
                ),
                encoding="utf-8",
            )
            dataset = Path(tmp, "train.jsonl")
            dataset.write_text(
                json.dumps(
                    {
                        "conversations": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image", "image": "/data/a.png"},
                                    {"type": "text", "text": "Describe."},
                                ],
                            },
                            {
                                "role": "assistant",
                                "content": "A clear chart from start to end.",
                            },
                        ]
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            control_dir = Path(tmp, "control")
            control_dir.mkdir()
            raw = _payload(
                "qwen3.5-4b-dflash.yaml",
                data={
                    "train_data_path": str(dataset),
                    "chat_template": "qwen3-vl",
                    "media_kinds": ["video", "image"],
                    "cache_dir": str(Path(tmp, "cache")),
                    "max_skipped_fraction": 0.25,
                    "build_dataset_num_proc": 1,
                },
                training={"max_steps": 2, "role": "producer"},
                control_dir=str(control_dir),
                server_urls=["http://127.0.0.1:30000", "http://127.0.0.1:30001"],
            )
            raw["model"]["target_model_path"] = str(target)
            raw["model"]["sglang_disable_radix_cache"] = False
            cfg = Config.model_validate(raw)
            resolved = resolve_run(cfg)

            fake_store = SimpleNamespace(
                adopt=mock.Mock(),
                discard_external_attempts=mock.Mock(),
                store_id="run0",
                track_external_attempt=mock.Mock(),
                stop_external_attempts=mock.Mock(),
                close=mock.Mock(),
            )
            captured_producer_kwargs = {}

            def fake_build_producer(**kwargs):
                captured_producer_kwargs.update(kwargs)
                return [], lambda **_kw: 1

            with (
                mock.patch.dict(
                    os.environ,
                    {"DISAGG_REF_CHANNEL": str(control_dir / "refs.jsonl")},
                ),
                mock.patch(
                    "specforge.training.assembly._load_input_tools",
                    return_value=tokenizer,
                ),
                mock.patch(
                    "specforge.training.disaggregated._mooncake_store",
                    return_value=fake_store,
                ),
                mock.patch(
                    "specforge.inference.adapters.server_capture._get_server_info",
                    side_effect=AssertionError("eager /server_info called at assembly"),
                ),
                mock.patch(
                    "specforge.launch.build_disagg_online_producer",
                    side_effect=fake_build_producer,
                ),
            ):
                build_training_run(cfg, algorithm=resolved.algorithm, topology=None)

            adapters = captured_producer_kwargs["feature_source"]
            self.assertEqual(len(adapters), 2)
            for adapter in adapters:
                self.assertIsInstance(adapter, MediaServerCaptureAdapter)
                self.assertFalse(adapter._prefix_cache_mode)
                self.assertIsInstance(
                    adapter._media_processing, MediaProcessingConsistency
                )
            self.assertIs(adapters[0]._media_processing, adapters[1]._media_processing)
            self.assertEqual(captured_producer_kwargs["max_skipped_fraction"], 0.25)
            prompts = captured_producer_kwargs["prompts"]
            self.assertEqual(len(prompts), 1)
            self.assertEqual(prompts[0]["payload"]["slots"][0]["kind"], "image")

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
            {"prefix_cache_bytes": 0},
        ):
            with self.subTest(setting=setting):
                with self.assertRaisesRegex(ValueError, "ignored by SGLang-Omni"):
                    self._resolve(server=setting)

        # Managed and external runs reject plain-SGLang model.sglang_* fields.
        for model_extra, managed in (
            ({"sglang_extra_args": ["--enable-metrics"]}, True),
            ({"sglang_extra_args": []}, True),
            ({"sglang_attention_backend": "fa3"}, True),
            ({"sglang_mem_fraction_static": 0.5}, False),
            ({"sglang_context_length": 4096}, False),
        ):
            with self.subTest(model_extra=model_extra, managed=managed):
                payload = _payload("qwen3-asr-1.7b-dflash.yaml")
                payload["data"]["media_kinds"] = ["audio"]
                payload["model"] = {
                    "target_model_path": "target",
                    "target_backend": "sglang_omni",
                    **model_extra,
                }
                if managed:
                    transport = payload["deployment"]["disaggregated"]
                    for name in (
                        "server_urls",
                        "mooncake_metadata_server",
                        "mooncake_master_server_addr",
                    ):
                        del transport[name]
                    transport["managed_local"] = {
                        "trainer_cuda_visible_devices": ["1"],
                        "capture_servers": [
                            {"port": 30000, "cuda_visible_devices": ["0"]}
                        ],
                    }
                with self.assertRaisesRegex(
                    (ValidationError, ValueError), "ignored by SGLang-Omni"
                ):
                    resolve_run(Config.model_validate(payload))

    def test_omni_extra_args_follow_sgl_omni_cli_rules(self):
        self._resolve(
            server={
                "extra_args": [
                    "--allowed-local-media-path",
                    "/data",
                    "--allowed-media-domain",
                    "a.example.com",
                    "--allowed-media-domain",
                    "b.example.com",
                    "--variant",
                    "v1",
                    "--asr.engine.max_running_requests",
                    "8",
                    "--thinker.engine.chunked_prefill_size",
                    "-1",
                ]
            }
        )
        for bad_args, pattern in (
            (["--mps", "on"], "must not set --mps"),
            (["--layer-ids", "0,1"], "must not set --layer-ids"),
            (["--method", "DFLASH"], "must not set --method"),
            (["--model-path", "other"], "must not set --model-path"),
            (["--model_path", "other"], "must not set --model_path"),
            (["--mem_fraction_static", "0.5"], "must not set --mem_fraction_static"),
            (["--host", "0.0.0.0"], "must not set --host"),
            (["--port", "30001"], "must not set --port"),
            (["--config", "pipeline.yaml"], "must not set --config"),
            (["--text-only", "-c", "pipeline.yaml"], "must use long --flags"),
            (["--api-key", "secret"], "must not set --api-key"),
            (["--variant", "v1", "--variant", "v2"], "repeats --variant"),
        ):
            with self.subTest(bad_args=bad_args):
                with self.assertRaisesRegex(ValidationError, pattern):
                    self._resolve(server={"extra_args": bad_args})

    def test_hidden_source_is_rejected_on_omni_backend(self):
        import yaml

        with open(f"{_PRESETS}/qwen3-asr-1.7b-dflash.yaml", encoding="utf-8") as f:
            draft = yaml.safe_load(f)
        draft["spec_config"]["target_features"]["hidden_source"] = "post_next_hc_mix"
        payload = _payload()
        payload["draft"] = draft
        payload["data"]["media_kinds"] = ["audio"]
        payload["model"] = {
            "target_model_path": "target",
            "target_backend": "sglang_omni",
        }
        with self.assertRaisesRegex(ValueError, "hidden_source"):
            resolve_run(Config.model_validate(payload))

    def test_online_producer_assembly_wires_omni_adapter_without_tokenizer(self):
        import json
        import os
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest import mock

        from specforge.inference.adapters.omni_capture import (
            OmniModelConsistency,
            OmniServerCaptureAdapter,
        )
        from specforge.training.assembly import build_training_run

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp, "qwen3_asr_target")
            target.mkdir()
            (target / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen3_asr",
                        "thinker_config": {
                            "text_config": {
                                "hidden_size": 2048,
                                "num_hidden_layers": 28,
                                "vocab_size": 151936,
                                "tie_word_embeddings": True,
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            dataset = Path(tmp, "speech.jsonl")
            dataset.write_text(
                json.dumps(
                    {
                        "audio": "/data/clips/0001.wav",
                        "language": "English",
                        "transcript": "hello world",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            control_dir = Path(tmp, "control")
            control_dir.mkdir()
            payload = _payload(
                "qwen3-asr-1.7b-dflash.yaml",
                data={
                    "train_data_path": str(dataset),
                    "media_kinds": ["audio"],
                    "speech_reply_source": "dataset",
                },
                training={"max_steps": 2, "role": "producer"},
                control_dir=str(control_dir),
                server_urls=["http://127.0.0.1:30000", "http://127.0.0.1:30001"],
            )
            payload["model"] = {
                "target_model_path": str(target),
                "target_backend": "sglang_omni",
            }
            cfg = Config.model_validate(payload)
            resolved = resolve_run(cfg)

            fake_store = SimpleNamespace(
                adopt=mock.Mock(),
                discard_external_attempts=mock.Mock(),
                store_id="run0",
                track_external_attempt=mock.Mock(),
                stop_external_attempts=mock.Mock(),
                close=mock.Mock(),
            )
            captured_producer_kwargs = {}

            def fake_build_producer(**kwargs):
                captured_producer_kwargs.update(kwargs)
                return [], lambda **_kw: 1

            with (
                mock.patch.dict(
                    os.environ,
                    {"DISAGG_REF_CHANNEL": str(control_dir / "refs.jsonl")},
                ),
                mock.patch(
                    "specforge.training.assembly._load_text_tokenizer",
                    side_effect=AssertionError(
                        "speech producer must not load a local text tokenizer"
                    ),
                ),
                mock.patch(
                    "specforge.training.disaggregated._mooncake_store",
                    return_value=fake_store,
                ),
                mock.patch(
                    "specforge.launch.build_disagg_online_producer",
                    side_effect=fake_build_producer,
                ),
            ):
                build_training_run(cfg, algorithm=resolved.algorithm, topology=None)

            adapters = captured_producer_kwargs["feature_source"]
            self.assertEqual(len(adapters), 2)
            for adapter in adapters:
                self.assertIsInstance(adapter, OmniServerCaptureAdapter)
                self.assertFalse(adapter._prefix_cache_mode)
                self.assertIsInstance(adapter._model_consistency, OmniModelConsistency)
            self.assertIs(
                adapters[0]._model_consistency, adapters[1]._model_consistency
            )
            prompts = captured_producer_kwargs["prompts"]
            self.assertEqual(len(prompts), 1)
            self.assertEqual(prompts[0]["payload"]["audio"], "/data/clips/0001.wav")
            self.assertEqual(prompts[0]["payload"]["reply"], "hello world")

    def test_worker_role_projection_preserves_unset_sglang_defaults_on_omni_recipe(
        self,
    ):
        from specforge.application import bind_run
        from specforge.cli import _config_for_role
        from specforge.config.schema import apply_overrides

        recipe = (
            "examples/configs/online/disaggregated/managed-local/"
            "qwen3-asr-1.7b-dflash.yaml"
        )
        target_cfg = {
            "hidden_size": 2048,
            "num_hidden_layers": 28,
            "vocab_size": 151936,
            "tie_word_embeddings": True,
        }
        for overrides in ((), ("model.sglang_mem_fraction_static=0.55",)):
            cfg = Config.from_file(recipe)
            if overrides:
                cfg = apply_overrides(cfg, list(overrides))
            resolved = resolve_run(cfg, target_config=target_cfg)
            for role in ("producer", "consumer"):
                with self.subTest(overrides=overrides, role=role):
                    role_cfg = _config_for_role(resolved.config, role)
                    self.assertEqual(
                        role_cfg.model.model_fields_set,
                        resolved.config.model.model_fields_set,
                    )
                    self.assertIsNone(role_cfg.deployment.disaggregated.managed_local)
                    bound = bind_run(role_cfg, resolved.algorithm)
                    self.assertEqual(bound.config.training.role, role)


if __name__ == "__main__":
    unittest.main()
