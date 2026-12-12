"""Mask-token embedding liveness checks on real loading paths."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from specforge.checkpoint import save_draft
from specforge.loading import (
    _mask_token_id,
    _warn_if_mask_token_weight_is_dead,
    initialize_draft,
    load_draft,
)
from tests.test_config.draft_fixtures import draft_config
from tests.test_config.test_draft_eagle3_spec import eagle_config
from tests.test_config.test_draft_mtp_spec import mtp_config
from tests.test_config.test_draft_peagle_spec import peagle_config


def write_target(path, extra=None):
    path.mkdir()
    (path / "config.json").write_text(
        json.dumps({"hidden_size": 32, "vocab_size": 64, "num_hidden_layers": 128})
    )
    tensors = {
        "model.embed_tokens.weight": torch.randn(64, 32),
        "lm_head.weight": torch.randn(64, 32),
    } | (extra or {})
    save_file(tensors, path / "model.safetensors")
    return tensors


class MaskTokenEmbeddingTest(unittest.TestCase):
    def test_dead_mask_token_weight_warns(self):
        embedding_weight = torch.randn(16, 8)
        embedding_weight[3] = 0.0

        with self.assertLogs("specforge.loading", "WARNING") as logs:
            self.assertTrue(_warn_if_mask_token_weight_is_dead(embedding_weight, 3))

        self.assertIn("mask_token_id=3", logs.output[0])
        self.assertIn("may be untrained", logs.output[0])

    def test_live_mask_token_weight_does_not_warn(self):
        embedding_weight = torch.randn(16, 8)

        with self.assertNoLogs("specforge.loading", "WARNING"):
            self.assertFalse(_warn_if_mask_token_weight_is_dead(embedding_weight, 3))

    def test_meta_mask_token_weight_is_skipped(self):
        embedding_weight = torch.empty(16, 8, device="meta")

        self.assertFalse(_warn_if_mask_token_weight_is_dead(embedding_weight, 3))

    def test_mask_token_id_is_resolved_by_spec_type(self):
        self.assertEqual(_mask_token_id(draft_config()), 63)
        self.assertIsNone(_mask_token_id(eagle_config()))
        self.assertEqual(_mask_token_id(peagle_config()), 1)
        self.assertIsNone(_mask_token_id(mtp_config()))

    def test_initialize_draft_warns_for_dead_bound_mask_row(self):
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "target"
            tensors = write_target(target)
            tensors["model.embed_tokens.weight"][63].zero_()
            save_file(tensors, target / "model.safetensors")

            with self.assertLogs("specforge.loading", "WARNING") as logs:
                initialize_draft(draft_config(), target=target)

            self.assertIn("mask_token_id=63", logs.output[0])

    def test_initialize_draft_is_silent_for_live_mask_row(self):
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "target"
            write_target(target)

            with self.assertNoLogs("specforge.loading", "WARNING"):
                initialize_draft(draft_config(), target=target)

    def test_load_draft_warns_for_dead_target_mask_row(self):
        with TemporaryDirectory() as tmp:
            live_target = Path(tmp) / "live-target"
            write_target(live_target)
            source = Path(tmp) / "draft"
            save_draft(initialize_draft(draft_config(), target=live_target), source)

            dead_target = Path(tmp) / "dead-target"
            tensors = write_target(dead_target)
            tensors["model.embed_tokens.weight"][63].zero_()
            save_file(tensors, dead_target / "model.safetensors")

            with self.assertLogs("specforge.loading", "WARNING") as logs:
                load_draft(source, target=dead_target)

            self.assertIn("mask_token_id=63", logs.output[0])

    def test_load_draft_is_silent_for_live_target_mask_row(self):
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "target"
            write_target(target)
            source = Path(tmp) / "draft"
            save_draft(initialize_draft(draft_config(), target=target), source)

            with self.assertNoLogs("specforge.loading", "WARNING"):
                load_draft(source, target=target)

    def test_architectures_without_mask_token_do_not_crash(self):
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "target"
            write_target(target)
            for name, config in (
                ("eagle3", eagle_config()),
                ("mtp", mtp_config()),
            ):
                with self.subTest(name=name):
                    with self.assertNoLogs("specforge.loading", "WARNING"):
                        model = initialize_draft(config, target=target)

                    source = Path(tmp) / f"{name}-draft"
                    save_draft(model, source)
                    with self.assertNoLogs("specforge.loading", "WARNING"):
                        load_draft(source, target=target)


if __name__ == "__main__":
    unittest.main()
