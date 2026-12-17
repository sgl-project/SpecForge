"""Offline training must respect the padding recorded in each capture."""

import unittest
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from specforge.algorithms.objectives import build_objective_model
from specforge.modeling import build_draft_model
from specforge.runtime.data_plane import FeatureDataLoader, LocalFeatureStore
from specforge.runtime.data_plane.disagg_ingest import ingest_offline_features
from specforge.runtime.data_plane.disaggregated import SharedDirFeatureStore
from specforge.training.canonical_data import (
    build_collator,
    build_normalizer,
    build_reader,
)
from tests.test_config.draft_fixtures import draft_config


def load_batch(records, *, strategy, shared=False, varlen=False):
    keys = ("input_ids", "loss_mask", "hidden_states")
    if strategy == "peagle":
        keys += ("target_last_hidden_states",)
    reader = partial(build_reader, strategy=strategy, keys=keys)
    with TemporaryDirectory() as directory:
        for i, record in enumerate(records):
            torch.save(record, Path(directory) / f"{i}.ckpt")
        if shared:
            store = SharedDirFeatureStore(directory, store_id="shared")
            refs = ingest_offline_features(
                store, directory, algorithm_name=strategy, build_reader=reader
            )
        else:
            store = LocalFeatureStore()
            refs = reader(directory).read()
        loader = FeatureDataLoader(
            store,
            refs=refs,
            strategy=strategy,
            batch_size=len(records),
            per_sample_transform=build_normalizer(2048, keys=keys),
            collate_fn=build_collator(keys=keys, varlen=varlen),
        )
        return next(iter(loader)).tensors


class OfflineAttentionMaskTest(unittest.TestCase):
    def test_dflash_gradients_ignore_masked_context(self):
        config = draft_config(target_bindings=(), target_logit_transform=None)
        model = build_draft_model(config, device="cpu", backend="eager")
        objective = build_objective_model(
            model, options={"num_anchors": 8}, attention_backend="eager"
        )
        record = {
            "input_ids": torch.tensor([0, 0, 7, 8, 9, 10]),
            "attention_mask": torch.tensor([0, 0, 1, 1, 1, 1]),
            "loss_mask": torch.tensor([0, 0, 0, 1, 1, 1]),
            "hidden_states": torch.randn(
                6, config.spec_config.target_features.input_width()
            ),
        }

        def forward_backward():
            batch = load_batch([record], strategy="dflash")
            torch.testing.assert_close(
                batch["attention_mask"], record["attention_mask"][None].bool()
            )
            objective.zero_grad(set_to_none=True)
            loss = objective(batch, step=1, total_steps=10).loss
            loss.backward()
            return loss.detach(), [
                p.grad for p in model.parameters() if p.grad is not None
            ]

        loss, grads = forward_backward()
        self.assertTrue(any(grad.count_nonzero() for grad in grads))
        record["hidden_states"][:2] += 10
        new_loss, new_grads = forward_backward()
        torch.testing.assert_close(new_loss, loss)
        torch.testing.assert_close(new_grads, grads)

    def test_peagle_varlen_uses_real_document_lengths(self):
        records = []
        for length, docs in [(4, [2, 2]), (5, [5])]:
            mask = torch.arange(6) < length
            records.append(
                {
                    "input_ids": torch.arange(6),
                    "attention_mask": mask,
                    "loss_mask": mask.long(),
                    "hidden_states": torch.randn(6, 8),
                    "target_last_hidden_states": torch.randn(6, 4),
                    "lengths": torch.tensor(docs),
                }
            )
        for shared in (False, True):
            with self.subTest(shared=shared):
                batch = load_batch(
                    records, strategy="peagle", shared=shared, varlen=True
                )
                self.assertEqual(
                    batch["input_ids"].tolist(), [[0, 1, 2, 3, 0, 1, 2, 3, 4]]
                )
                self.assertEqual(batch["sample_lengths"].tolist(), [4, 5])
                self.assertEqual(batch["lengths"].tolist(), [2, 2, 5])

    def test_local_reader_defaults_only_missing_masks(self):
        row = {
            "input_ids": torch.arange(4)[None],
            "loss_mask": torch.ones(1, 4),
            "hidden_states": torch.randn(1, 4, 8),
            "target_last_hidden_states": torch.randn(1, 4, 4),
        }
        rows = [row, dict(row, attention_mask=torch.tensor([[1, 1, 1, 0]]))]
        batch = load_batch(rows, strategy="peagle", varlen=True)
        self.assertEqual(batch["sample_lengths"].tolist(), [4, 3])
