"""Varlen collation packs a micro-batch into one row with sequence metadata."""

import unittest

import torch

from specforge.algorithms.objectives.varlen import packed_row
from specforge.training import canonical_data
from tests.test_modeling.test_canonical_eagle3 import model_config as eagle_config

KEYS = ("input_ids", "hidden_states", "target_last_hidden_states", "loss_mask")
# mixed lengths: one shorter than the EAGLE rollout, one unsupervised sample
LENGTHS = (9, 3, 12, 6)


def make_sample(config, length, *, seed, supervised=True, documents=None):
    generator = torch.Generator().manual_seed(seed)
    width = config.spec_config.target_features.input_width
    mask = (torch.rand(1, length, generator=generator) > 0.3).float()
    mask[:, 0] = 0
    if not supervised:
        mask.zero_()
    sample = {
        "input_ids": torch.randint(
            config.draft_vocab_size, (1, length), generator=generator
        ),
        "loss_mask": mask,
        "hidden_states": torch.randn(1, length, width, generator=generator),
        "target_last_hidden_states": torch.randn(
            1, length, config.hidden_size, generator=generator
        ),
    }
    if documents is not None:
        sample["lengths"] = torch.tensor(documents)
    return sample


def make_samples(config, lengths=LENGTHS, unsupervised=(3,)):
    return [
        make_sample(config, length, seed=index, supervised=index not in unsupervised)
        for index, length in enumerate(lengths)
    ]


class PackCollatorTest(unittest.TestCase):
    def test_packs_samples_into_one_row_with_sequence_metadata(self):
        config = eagle_config()
        samples = make_samples(config)
        batch = canonical_data.collate(samples, keys=KEYS, varlen=True)
        total = sum(LENGTHS)
        self.assertEqual(batch["input_ids"].shape, (1, total))
        self.assertEqual(batch["hidden_states"].shape[:2], (1, total))
        self.assertTrue(batch["attention_mask"].all())
        torch.testing.assert_close(batch["sample_lengths"], torch.tensor(LENGTHS))
        torch.testing.assert_close(batch["lengths"], torch.tensor(LENGTHS))
        expected = torch.cat([torch.arange(n) for n in LENGTHS])[None]
        torch.testing.assert_close(batch["position_ids"], expected)
        for key in KEYS:
            torch.testing.assert_close(
                batch[key], torch.cat([sample[key] for sample in samples], dim=1)
            )
        padded = canonical_data.collate(samples, keys=KEYS)
        self.assertEqual(padded["input_ids"].shape, (len(LENGTHS), max(LENGTHS)))
        self.assertNotIn("sample_lengths", padded)

    def test_truncation_records_and_rejections(self):
        config = eagle_config()
        normalize = canonical_data.build_normalizer(4, keys=KEYS)
        long_sample = make_sample(config, 9, seed=0, documents=[3, 6])
        batch = canonical_data.collate(
            [normalize(long_sample), normalize(make_sample(config, 2, seed=1))],
            keys=KEYS,
            varlen=True,
        )
        # truncation keeps each sample's prefix, and its documents in it
        torch.testing.assert_close(batch["sample_lengths"], torch.tensor([4, 2]))
        torch.testing.assert_close(batch["lengths"], torch.tensor([3, 1, 2]))
        torch.testing.assert_close(
            batch["input_ids"][:, :4], long_sample["input_ids"][:, :4]
        )
        # right-padded streaming records contribute only their real tokens
        padded = {
            **make_sample(config, 5, seed=2),
            "attention_mask": torch.tensor([[1, 1, 1, 0, 0]]),
        }
        batch = canonical_data.collate([padded], keys=KEYS, varlen=True)
        torch.testing.assert_close(batch["sample_lengths"], torch.tensor([3]))
        for bad, message in (
            ({"position_ids": torch.arange(5)[None]}, "position_ids"),
            ({"attention_mask": torch.tensor([[1, 0, 1, 0, 0]])}, "right-padded"),
            ({"lengths": torch.tensor([2, 2])}, "partition"),
        ):
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                sample = {**make_sample(config, 5, seed=3), **bad}
                canonical_data.collate([sample], keys=KEYS, varlen=True)

    def test_packed_row_layout(self):
        batch = {
            "input_ids": torch.zeros(1, 10, dtype=torch.long),
            "sample_lengths": torch.tensor([4, 6]),
            "lengths": torch.tensor([4, 2, 4]),
        }
        row = packed_row(batch)
        self.assertEqual(row.sample_bounds, ((0, 4), (4, 10)))
        torch.testing.assert_close(
            row.document_ids, torch.tensor([0] * 4 + [1] * 2 + [2] * 4)
        )
        torch.testing.assert_close(
            row.document_ends, torch.tensor([4] * 4 + [6] * 2 + [10] * 4)
        )
        torch.testing.assert_close(row.sample_documents[1], torch.tensor([2, 4]))
        self.assertIsNone(packed_row({"input_ids": batch["input_ids"]}))
        for bad in (
            {"lengths": torch.tensor([5, 5])},  # sample boundary inside a document
            {"sample_lengths": torch.tensor([4, 5])},  # does not cover the row
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                packed_row({**batch, **bad})


if __name__ == "__main__":
    unittest.main()
