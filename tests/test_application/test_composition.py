from __future__ import annotations

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from specforge.algorithms.contracts import FeatureMode
from specforge.application import resolve_run
from specforge.application.planning import _validate_training_topology
from specforge.config import Config, TrainingConfig


def _payload(
    algorithm: str = "eagle3",
    *,
    mode: str = "online",
    modality: str = "text",
) -> dict:
    model = {
        "target_model_path": "target",
        "input_modality": modality,
    }
    if algorithm in {"eagle3", "peagle"} and mode == "online":
        model["vocab_mapping_path"] = "mapping.pt"
    training = {
        "max_steps": 1,
        "attention_backend": "flex_attention",
        "batch_size": 1,
    }
    draft = f"specforge/config/draft/presets/qwen3-8b-{algorithm}.yaml"
    if mode == "offline":
        return {
            "draft": draft,
            "model": model,
            "data": {"hidden_states_path": "features"},
            "training": training,
        }
    return {
        "draft": draft,
        "model": model,
        "data": {"train_data_path": "prompts.jsonl"},
        "training": training,
        "deployment": {
            "mode": "disaggregated",
            "disaggregated": {
                "control_dir": "outputs/test/control",
                "backend": "mooncake",
                "server_urls": ["http://capture:30000"],
            },
        },
    }


class ApplicationCompositionTest(unittest.TestCase):
    def test_legacy_execution_options_are_rejected_with_or_without_resume(self):
        for resume in (False, True):
            payload = _payload("dflash", mode="offline")
            payload["training"]["loss_execution"] = {"chunk_size": 7}
            if resume:
                payload["resume"] = "checkpoint"
            with self.assertRaisesRegex(ValueError, "loss_execution"):
                Config.model_validate(payload)

    def test_resolve_run_pairs_config_with_one_registration(self):
        config = Config.model_validate(_payload())

        resolved = resolve_run(config)

        self.assertEqual(config.model, resolved.config.model)
        self.assertEqual("eagle3", resolved.algorithm.name)

    def test_unknown_algorithm_fails_at_the_composition_root(self):
        payload = _payload()
        payload["training"]["objective"] = "unknown"
        config = Config.model_validate(payload)

        with self.assertRaisesRegex(ValueError, "unknown objective"):
            resolve_run(config)

    def test_training_domain_has_no_duplicate_deployment_fields(self):
        fields = set(TrainingConfig.model_fields)

        self.assertTrue(
            {"deployment_mode", "server_urls", "metadata_db_path"}.isdisjoint(fields)
        )

    def test_unsupported_modality_fails_through_generic_provider_boundary(self):
        config = Config.model_validate(_payload(modality="future_vision_language"))

        with self.assertRaisesRegex(
            ValueError,
            "no streaming feature contract and provider",
        ):
            resolve_run(config)

    def test_peagle_offline_is_supported(self):
        config = Config.model_validate(_payload("peagle", mode="offline"))

        self.assertIsNotNone(
            resolve_run(config).algorithm.providers.offline_for("text")
        )

    def test_dspark_offline_resolves_its_registered_provider(self):
        resolved = resolve_run(
            Config.model_validate(_payload("dspark", mode="offline"))
        )

        provider = resolved.algorithm.providers.offline_for("text")
        self.assertEqual("canonical_unshifted_v1", provider.normalizer_id)

    def test_application_planning_defends_offline_data_parallelism(self):
        config = Config.model_validate(_payload(mode="offline"))
        invalid_training = config.training.model_copy(update={"tp_size": 2})
        invalid_config = config.model_copy(update={"training": invalid_training})

        with self.assertRaisesRegex(
            ValueError, "do not implement trainer tensor parallelism"
        ):
            _validate_training_topology(invalid_config, FeatureMode.OFFLINE)

    def test_online_usp_is_scoped_to_dspark(self):
        dspark = Config.model_validate(_payload("dspark"))
        dspark = dspark.model_copy(
            update={
                "training": dspark.training.model_copy(
                    update={
                        "attention_backend": "usp",
                        "sp_ulysses_size": 2,
                        "sp_ring_size": 1,
                    }
                )
            }
        )
        _validate_training_topology(
            dspark, FeatureMode.STREAMING, SimpleNamespace(name="dspark")
        )

        eagle3 = Config.model_validate(_payload("eagle3"))
        eagle3 = eagle3.model_copy(
            update={
                "training": eagle3.training.model_copy(
                    update={
                        "attention_backend": "usp",
                        "sp_ulysses_size": 2,
                        "sp_ring_size": 1,
                    }
                )
            }
        )
        with self.assertRaisesRegex(ValueError, "only for DSpark"):
            _validate_training_topology(
                eagle3, FeatureMode.STREAMING, SimpleNamespace(name="eagle3")
            )

    def test_peagle_remains_server_streaming_capable(self):
        resolved = resolve_run(Config.model_validate(_payload("peagle")))

        stream = resolved.algorithm.providers.server_streaming_for("text")
        self.assertEqual("eagle3", stream.capture_method)

    def test_algorithm_draft_override_constraints_are_planned(self):
        payload = _payload("eagle3")
        payload["model"]["draft_num_hidden_layers"] = 2

        with self.assertRaisesRegex(ValueError, "draft_num_hidden_layers"):
            resolve_run(Config.model_validate(payload))

        domino = _payload("domino")
        domino["model"]["draft_block_size"] = 8
        with self.assertRaisesRegex(ValueError, "draft_block_size"):
            resolve_run(Config.model_validate(domino))

    def test_disaggregated_vocab_mapping_is_provider_owned(self):
        payload = _payload("peagle")
        payload["model"].pop("vocab_mapping_path")

        with self.assertRaisesRegex(ValueError, "require model.vocab_mapping_path"):
            resolve_run(Config.model_validate(payload))

    def test_local_model_identity_tracks_large_same_size_artifact_changes(self):
        from specforge.training.provenance import model_source_identity

        with TemporaryDirectory(prefix="model-identity-") as directory:
            shard = Path(directory) / "model-00001-of-00001.safetensors"
            with shard.open("wb") as stream:
                stream.seek(64 * 1024 * 1024)
                stream.write(b"a")
            original = model_source_identity(directory)

            original_stat = shard.stat()
            with shard.open("r+b") as stream:
                stream.seek(-1, 2)
                stream.write(b"b")
            os.utime(
                shard,
                ns=(
                    original_stat.st_atime_ns,
                    original_stat.st_mtime_ns + 1_000_000_000,
                ),
            )
            changed = model_source_identity(directory)

        self.assertNotEqual(original, changed)

    def test_model_resume_provenance_records_resolved_capture_layers(self):
        from specforge.training.provenance import (
            model_resume_provenance as _model_resume_provenance,
        )

        config = Config.model_validate(_payload())
        provenance = _model_resume_provenance(
            config,
            SimpleNamespace(_name_or_path="draft.json", _commit_hash="draft-rev"),
            SimpleNamespace(_commit_hash="target-rev"),
            capture_layers=[1, 7, 15],
        )

        self.assertEqual(provenance["capture_layers"], (1, 7, 15))


if __name__ == "__main__":
    unittest.main()
