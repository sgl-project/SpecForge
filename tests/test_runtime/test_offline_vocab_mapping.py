# coding=utf-8
"""Offline EAGLE vocab mapping is derivable from canonical feature files."""

import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from specforge.config import Config
from specforge.modeling.draft.models.vocabulary import DraftVocabulary
from specforge.training.assembly import (
    _ensure_offline_vocab_mapping,
    _install_dataset_vocab_mapping,
    _prompt_cache_key,
)
from specforge.training.vocab_mapping import count_effective_feature_tokens
from tests.test_algorithms.fixtures import builtin_algorithm_registry

ALGORITHM = builtin_algorithm_registry().resolve("eagle3")


class _DraftWithMapping(torch.nn.Module):
    def __init__(self, target_vocab_size=8, draft_vocab_size=4):
        super().__init__()
        self.vocabulary = DraftVocabulary(
            vocab_size=target_vocab_size, draft_vocab_size=draft_vocab_size
        )


class OfflineVocabMappingTest(unittest.TestCase):
    def test_vocab_sizes_only_change_the_mapping_cache_namespace(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = Config.model_validate(
                {
                    "draft": "specforge/config/draft/presets/qwen3-8b-eagle3.yaml",
                    "model": {
                        "target_model_path": "target/model",
                        "target_backend": "sglang",
                    },
                    "data": {
                        "train_data_path": "train.jsonl",
                        "cache_dir": directory,
                    },
                    "training": {"max_steps": 1},
                    "deployment": {
                        "mode": "disaggregated",
                        "disaggregated": {
                            "control_dir": f"{directory}/control",
                            "backend": "mooncake",
                            "server_urls": ["http://capture.invalid:30000"],
                            "mooncake_metadata_server": (
                                "http://metadata.invalid:35880/metadata"
                            ),
                            "mooncake_master_server_addr": "master.invalid:35551",
                            "mooncake_protocol": "tcp",
                        },
                    },
                }
            )
            prompt_key = _prompt_cache_key(cfg)
            counts = Counter({1: 3, 2: 2, 3: 1})

            for target_vocab_size, draft_vocab_size in ((8, 4), (9, 4), (8, 5)):
                bundle = SimpleNamespace(
                    draft_model=_DraftWithMapping(
                        target_vocab_size=target_vocab_size,
                        draft_vocab_size=draft_vocab_size,
                    ),
                    target_vocab_size=target_vocab_size,
                    draft_vocab_size=draft_vocab_size,
                )
                _install_dataset_vocab_mapping(
                    cfg,
                    bundle,
                    counts=counts,
                    dataset_identity=prompt_key,
                )
                self.assertEqual(_prompt_cache_key(cfg), prompt_key)

            mapping_files = list((Path(directory) / "vocab_mapping").glob("*.pt"))

        self.assertEqual(len(mapping_files), 3)

    def test_counts_only_loss_bearing_tokens_across_feature_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            torch.save(
                {
                    "input_ids": torch.tensor([1, 2, 2, 3]),
                    "loss_mask": torch.tensor([0, 1, 1, 1]),
                },
                root / "000.ckpt",
            )
            torch.save(
                {
                    "input_ids": torch.tensor([[2, 4, 4, 5]]),
                    "loss_mask": torch.tensor([[1, 1, 0, 1]]),
                },
                root / "001.ckpt",
            )

            counts = count_effective_feature_tokens(
                directory, max_length=3, target_vocab_size=8
            )

        self.assertEqual(counts, {2: 3, 4: 1})

    def test_counts_follow_the_training_mask_after_truncation(self):
        with tempfile.TemporaryDirectory() as directory:
            torch.save(
                {
                    "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6]]),
                    "loss_mask": torch.tensor([[-1, 0.5, 0.75, 1, 1, 1]]),
                    "attention_mask": torch.tensor([[1, 1, 1, 0, 1, 1]]),
                },
                Path(directory) / "000.ckpt",
            )
            counts = count_effective_feature_tokens(directory, max_length=5)

        self.assertEqual(counts, {3: 1, 5: 1})

    def test_rejects_out_of_range_token_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            torch.save(
                {
                    "input_ids": torch.tensor([0, 8]),
                    "loss_mask": torch.tensor([1, 1]),
                },
                Path(directory) / "bad.ckpt",
            )
            with self.assertRaisesRegex(ValueError, "outside target vocab"):
                count_effective_feature_tokens(directory, target_vocab_size=8)

    def test_rejects_empty_feature_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "no offline feature files"):
                count_effective_feature_tokens(directory)

    def test_local_offline_assembly_builds_and_reuses_cached_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            feature_dir = root / "features"
            feature_dir.mkdir()
            torch.save(
                {
                    "input_ids": torch.tensor([1, 2, 2, 3, 6, 7, 0, 0, 0]),
                    "loss_mask": torch.tensor([0, 1, 1, 1, 1, 1, 1, 1, 1]),
                    "attention_mask": torch.tensor([1, 1, 1, 1, 1, 1, 0, 0, 0]),
                },
                feature_dir / "000.ckpt",
            )
            cfg = Config.model_validate(
                {
                    "draft": "specforge/config/draft/presets/qwen3-8b-eagle3.yaml",
                    "model": {
                        "target_model_path": "target/model",
                    },
                    "data": {
                        "hidden_states_path": str(feature_dir),
                        "cache_dir": str(root / "cache"),
                    },
                }
            )
            first_draft = _DraftWithMapping()
            first = SimpleNamespace(
                draft_model=first_draft,
                target_vocab_size=8,
                draft_vocab_size=4,
            )
            _ensure_offline_vocab_mapping(cfg, first, ALGORITHM)
            cached = list((root / "cache" / "vocab_mapping").glob("*.pt"))
            self.assertEqual(len(cached), 1)
            self.assertTrue(first_draft.vocabulary.ready)
            self.assertEqual(first_draft.vocabulary.target_ids().tolist(), [2, 3, 6, 7])

            second_draft = _DraftWithMapping()
            second = SimpleNamespace(
                draft_model=second_draft,
                target_vocab_size=8,
                draft_vocab_size=4,
            )
            _ensure_offline_vocab_mapping(cfg, second, ALGORITHM)

        self.assertTrue(second_draft.vocabulary.ready)
        self.assertTrue(
            torch.equal(first_draft.vocabulary.t2d, second_draft.vocabulary.t2d)
        )
        self.assertTrue(
            torch.equal(first_draft.vocabulary.d2t, second_draft.vocabulary.d2t)
        )

    def test_install_dataset_vocab_mapping_cleans_temp_file_on_save_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = Config.model_validate(
                {
                    "draft": "specforge/config/draft/presets/qwen3-8b-eagle3.yaml",
                    "model": {"target_model_path": "target/model"},
                    "data": {
                        "hidden_states_path": directory,
                        "cache_dir": directory,
                    },
                }
            )
            bundle = SimpleNamespace(
                draft_model=_DraftWithMapping(target_vocab_size=8, draft_vocab_size=4),
                target_vocab_size=8,
                draft_vocab_size=4,
            )
            written_tmp = []

            def partial_save(_obj, path):
                tmp_file = Path(path)
                tmp_file.write_bytes(b"partial")
                written_tmp.append(tmp_file)
                raise OSError("disk full")

            with (
                mock.patch(
                    "specforge.data.preprocessing.torch.save",
                    side_effect=partial_save,
                ),
                self.assertRaisesRegex(OSError, "disk full"),
            ):
                _install_dataset_vocab_mapping(
                    cfg,
                    bundle,
                    counts=Counter({1: 5, 2: 4, 3: 3}),
                    dataset_identity="save-failure-test",
                )
            self.assertEqual(len(written_tmp), 1)
            self.assertFalse(written_tmp[0].exists())
            mapping_dir = Path(directory) / "vocab_mapping"
            self.assertEqual(list(mapping_dir.glob("*")), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
