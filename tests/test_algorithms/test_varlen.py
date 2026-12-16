"""Varlen collation, layout, configuration, and planning contract tests."""

import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import torch
from pydantic import ValidationError

from specforge.algorithms.contracts import AlgorithmCapabilities
from specforge.algorithms.objectives import (
    TrainingRequirements,
    register_protocol,
    registry,
)
from specforge.algorithms.objectives.protocols.dflash import DFlashObjective
from specforge.algorithms.objectives.varlen import packed_row
from specforge.application.composition import resolve_run
from specforge.config.draft.codec import encode_config
from specforge.config.schema import Config, TrainingConfig
from specforge.training import canonical_data
from tests.test_config.draft_fixtures import draft_config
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


def make_run_config(
    draft, *, online=False, data_overrides=None, training_overrides=None
):
    data = (
        {"train_data_path": "train.jsonl"}
        if online
        else {"hidden_states_path": "features", "dataloader_num_workers": 0}
    )
    if data_overrides:
        data.update(data_overrides)
    training = {"attention_backend": "flex_attention", "max_steps": 1}
    if training_overrides:
        training.update(training_overrides)
    raw = {
        "model": {"target_model_path": str(Path("target")), "torch_dtype": "float32"},
        "data": data,
        "training": training,
        "draft": encode_config(draft),
        "output_dir": "output",
    }
    if online:
        raw["deployment"] = {
            "mode": "disaggregated",
            "disaggregated": {
                "control_dir": "/control",
                "backend": "mooncake",
                "server_urls": ["http://127.0.0.1:30000"],
            },
        }
    return Config.model_validate(raw)


class PackCollatorTest(unittest.TestCase):
    def test_packs_samples_into_one_row_with_sequence_metadata(self):
        config = eagle_config()
        samples = make_samples(config)
        collator = canonical_data.build_collator(keys=KEYS, varlen=True)
        batch = collator(samples)
        total = sum(LENGTHS)
        self.assertEqual(batch["input_ids"].shape, (1, total))
        self.assertEqual(batch["hidden_states"].shape[:2], (1, total))
        self.assertEqual(batch["attention_mask"].dtype, torch.bool)
        self.assertTrue(batch["attention_mask"].all())
        self.assertEqual(batch["sample_lengths"].dtype, torch.long)
        self.assertEqual(batch["lengths"].dtype, torch.long)
        torch.testing.assert_close(batch["sample_lengths"], torch.tensor(LENGTHS))
        torch.testing.assert_close(batch["lengths"], torch.tensor(LENGTHS))
        expected = torch.cat([torch.arange(n) for n in LENGTHS])[None]
        torch.testing.assert_close(batch["position_ids"], expected)
        for key in KEYS:
            torch.testing.assert_close(
                batch[key], torch.cat([sample[key] for sample in samples], dim=1)
            )
        padded = canonical_data.build_collator(keys=KEYS)(samples)
        self.assertEqual(padded["input_ids"].shape, (len(LENGTHS), max(LENGTHS)))
        self.assertNotIn("sample_lengths", padded)
        if torch.cuda.is_available():
            cuda_samples = [
                {k: v.cuda() for k, v in sample.items()} for sample in samples
            ]
            cuda_batch = canonical_data.collate(cuda_samples, keys=KEYS, varlen=True)
            for value in cuda_batch.values():
                self.assertEqual(value.device.type, "cuda")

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

        # right-padded multi-document records work whether lengths cover real tokens
        # or the pre-masked width
        padded_real_docs = {
            **make_sample(config, 5, seed=4, documents=[2, 1]),
            "attention_mask": torch.tensor([[1, 1, 1, 0, 0]]),
        }
        batch = canonical_data.collate([padded_real_docs], keys=KEYS, varlen=True)
        torch.testing.assert_close(batch["sample_lengths"], torch.tensor([3]))
        torch.testing.assert_close(batch["lengths"], torch.tensor([2, 1]))

        padded_full_docs = {
            **make_sample(config, 5, seed=5, documents=[2, 3]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 0]]),
        }
        batch = canonical_data.collate([padded_full_docs], keys=KEYS, varlen=True)
        torch.testing.assert_close(batch["sample_lengths"], torch.tensor([4]))
        torch.testing.assert_close(batch["lengths"], torch.tensor([2, 2]))

        with self.assertRaisesRegex(ValueError, "empty feature batch"):
            canonical_data.collate([], keys=KEYS, varlen=True)

        base = make_sample(config, 5, seed=3)
        for bad, message in (
            ({"position_ids": torch.arange(5)[None]}, "position_ids"),
            ({"shard_loss_denominator": torch.tensor(2.5)}, "position_ids"),
            ({"input_ids": torch.zeros(2, 5, dtype=torch.long)}, r"\[1, length\]"),
            ({"input_ids": torch.zeros(5, dtype=torch.long)}, r"\[1, length\]"),
            ({"attention_mask": torch.zeros(1, 5, dtype=torch.bool)}, "nonempty"),
            ({"attention_mask": torch.tensor([[1, 0, 1, 0, 0]])}, "right-padded"),
            (
                {"attention_mask": torch.ones(1, 8, dtype=torch.bool)},
                "attention_mask must align",
            ),
            (
                {"attention_mask": torch.ones(1, 3, dtype=torch.bool)},
                "attention_mask must align",
            ),
            (
                {"attention_mask": torch.ones(5, dtype=torch.bool)},
                "attention_mask must align",
            ),
            (
                {"hidden_states": base["hidden_states"][:, :4]},
                "hidden_states must align",
            ),
            ({"lengths": torch.tensor([2, 2])}, "partition"),
            ({"lengths": torch.tensor([3, 6])}, "partition"),
            (
                {
                    "attention_mask": torch.tensor([[1, 1, 1, 0, 0]]),
                    "lengths": torch.tensor([3, 6]),
                },
                "partition",
            ),
            ({"lengths": torch.tensor([6, -1])}, "partition"),
            ({"lengths": torch.tensor([5, 0])}, "partition"),
            ({"lengths": torch.tensor([], dtype=torch.long)}, "partition"),
        ):
            with (
                self.subTest(message=message, keys=tuple(bad)),
                self.assertRaisesRegex(ValueError, message),
            ):
                canonical_data.collate([{**base, **bad}], keys=KEYS, varlen=True)

    def test_packed_row_layout(self):
        batch = {
            "input_ids": torch.zeros(1, 10, dtype=torch.long),
            "sample_lengths": torch.tensor([4, 6]),
            "lengths": torch.tensor([4, 2, 4]),
        }
        row = packed_row(batch)
        self.assertEqual(row.num_samples, 2)
        self.assertEqual(row.document_host, (4, 2, 4))
        self.assertEqual(row.sample_bounds, ((0, 4), (4, 10)))
        torch.testing.assert_close(
            row.document_ids, torch.tensor([0] * 4 + [1] * 2 + [2] * 4)
        )
        torch.testing.assert_close(
            row.document_ends, torch.tensor([4] * 4 + [6] * 2 + [10] * 4)
        )
        torch.testing.assert_close(row.sample_documents[1], torch.tensor([2, 4]))

        # omitted "lengths" treats each sample as one document without duplicating
        plain = {
            "input_ids": batch["input_ids"],
            "sample_lengths": batch["sample_lengths"],
        }
        plain_row = packed_row(plain)
        self.assertIs(plain_row.document_lengths, plain_row.sample_lengths)
        self.assertEqual(plain_row.document_host, (4, 6))
        self.assertEqual(plain_row.sample_bounds, ((0, 4), (4, 10)))

        self.assertIsNone(packed_row({"input_ids": batch["input_ids"]}))
        for bad, message in (
            ({"input_ids": torch.zeros(2, 5, dtype=torch.long)}, r"\[1, total\]"),
            ({"input_ids": torch.zeros(10, dtype=torch.long)}, r"\[1, total\]"),
            ({"lengths": torch.tensor([5, 5])}, "document boundaries"),
            ({"sample_lengths": torch.tensor([4, 5])}, "sample lengths"),
            ({"sample_lengths": torch.tensor([], dtype=torch.long)}, "sample lengths"),
            ({"sample_lengths": torch.tensor([4, 0, 6])}, "sample lengths"),
            ({"sample_lengths": torch.tensor([12, -2])}, "sample lengths"),
            ({"lengths": torch.tensor([4, 2, 3])}, "document lengths"),
            ({"lengths": torch.tensor([4, 0, 6])}, "document lengths"),
        ):
            with (
                self.subTest(bad=bad),
                self.assertRaisesRegex(ValueError, message),
            ):
                packed_row({**batch, **bad})

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_packed_row_cuda_avoids_roundtrip_on_host_metadata(self):
        cuda_ids = torch.zeros(1, 10, dtype=torch.long, device="cuda")
        cpu_samples = torch.tensor([4, 6])
        cpu_docs = torch.tensor([4, 2, 4])
        pinned_samples = cpu_samples.pin_memory()
        pinned_docs = cpu_docs.pin_memory()
        gpu_samples = cpu_samples.cuda()
        gpu_docs = cpu_docs.cuda()

        def count_syncs(caught):
            return len(
                [
                    w
                    for w in caught
                    if "synchronizing" in str(w.message)
                    and "prototype feature" not in str(w.message)
                ]
            )

        torch.cuda.synchronize()
        previous_mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("warn")
        try:
            # Pinned CPU metadata uses non_blocking H2D and zero D2H syncs.
            with warnings.catch_warnings(record=True) as pinned_caught:
                warnings.simplefilter("always")
                pinned_row = packed_row(
                    {
                        "input_ids": cuda_ids,
                        "sample_lengths": pinned_samples,
                        "lengths": pinned_docs,
                    }
                )
                plain_pinned_row = packed_row(
                    {"input_ids": cuda_ids, "sample_lengths": pinned_samples}
                )
            self.assertEqual(count_syncs(pinned_caught), 0)

            # Pageable CPU metadata coalesces H2D into 1 copy with no D2H round-trip.
            with warnings.catch_warnings(record=True) as pageable_caught:
                warnings.simplefilter("always")
                host_meta_row = packed_row(
                    {
                        "input_ids": cuda_ids,
                        "sample_lengths": cpu_samples,
                        "lengths": cpu_docs,
                    }
                )
            self.assertEqual(count_syncs(pageable_caught), 1)

            # Device metadata coalesces D2H into 1 host read.
            with warnings.catch_warnings(record=True) as gpu_caught:
                warnings.simplefilter("always")
                gpu_meta_row = packed_row(
                    {
                        "input_ids": cuda_ids,
                        "sample_lengths": gpu_samples,
                        "lengths": gpu_docs,
                    }
                )
            self.assertEqual(count_syncs(gpu_caught), 1)
        finally:
            torch.cuda.set_sync_debug_mode(previous_mode)

        self.assertEqual(pinned_row.document_ids.device.type, "cuda")
        self.assertEqual(plain_pinned_row.document_ids.device.type, "cuda")
        self.assertIs(
            plain_pinned_row.document_lengths, plain_pinned_row.sample_lengths
        )
        torch.testing.assert_close(
            host_meta_row.document_ids, gpu_meta_row.document_ids
        )
        torch.testing.assert_close(pinned_row.document_ends, gpu_meta_row.document_ends)


class VarlenConfigAndPlanningTest(unittest.TestCase):
    def test_training_config_batching_validation(self):
        self.assertEqual(TrainingConfig().batching, "padded")
        self.assertEqual(TrainingConfig(batching="varlen").batching, "varlen")
        with self.assertRaises(ValidationError):
            TrainingConfig(batching="dynamic")
        with self.assertRaisesRegex(
            ValidationError,
            "does not support attention_backend=usp; use fa or flex_attention",
        ):
            TrainingConfig(
                attention_backend="usp",
                batching="varlen",
                sp_ulysses_size=2,
            )

    def test_algorithm_capabilities_varlen_subset(self):
        caps = AlgorithmCapabilities(
            attention_backends=frozenset({"eager", "flex_attention"}),
            varlen_attention_backends=frozenset({"flex_attention"}),
        )
        self.assertEqual(caps.varlen_attention_backends, frozenset({"flex_attention"}))
        with self.assertRaisesRegex(ValueError, "subset of attention_backends"):
            AlgorithmCapabilities(
                attention_backends=frozenset({"eager"}),
                varlen_attention_backends=frozenset({"flex_attention"}),
            )

    def test_planning_and_canonical_varlen_resolution(self):
        draft = draft_config()
        # Built-in objectives default to empty varlen_attention_backends here.
        unsupported = make_run_config(
            draft,
            training_overrides={
                "batching": "varlen",
                "attention_backend": "flex_attention",
            },
        )
        with self.assertRaisesRegex(
            ValueError, "does not support training.batching=varlen"
        ):
            resolve_run(unsupported)

        with patch.dict(registry._PROTOCOLS), patch.dict(registry._DEFAULTS):
            register_protocol(
                "varlen_custom",
                architectures=("DFlashDraftModel",),
                inputs=("input_ids", "hidden_states", "loss_mask"),
                provides=("logits", "labels", "chain_positions"),
                trains=("backbone", "fusion"),
                training=TrainingRequirements(
                    capture_method="dflash",
                    attention_backends=frozenset({"eager", "sdpa", "flex_attention"}),
                    varlen_attention_backends=frozenset({"sdpa", "flex_attention"}),
                    required_batch_size=1,
                ),
                default=False,
            )(DFlashObjective)

            # Backend supported for padded, but excluded from varlen_attention_backends
            wrong_backend = make_run_config(
                draft,
                training_overrides={
                    "objective": "varlen_custom",
                    "batching": "varlen",
                    "attention_backend": "eager",
                },
            )
            with self.assertRaisesRegex(
                ValueError,
                r"attention_backend='eager'; supported: \['flex_attention', 'sdpa'\]",
            ):
                resolve_run(wrong_backend)

            # Online / streaming mode is rejected for varlen
            online_varlen = make_run_config(
                draft,
                online=True,
                training_overrides={
                    "objective": "varlen_custom",
                    "batching": "varlen",
                    "attention_backend": "flex_attention",
                },
            )
            with self.assertRaisesRegex(ValueError, "requires offline features"):
                resolve_run(online_varlen)

            # Padded mode still enforces required_batch_size=1
            padded_bs4 = make_run_config(
                draft,
                training_overrides={
                    "objective": "varlen_custom",
                    "batching": "padded",
                    "attention_backend": "flex_attention",
                    "batch_size": 4,
                },
            )
            with self.assertRaisesRegex(ValueError, "requires training.batch_size=1"):
                resolve_run(padded_bs4)

            # Varlen relaxes required_batch_size=1 and warns on dense sdpa masks
            sdpa_varlen = make_run_config(
                draft,
                data_overrides={"max_length": 128},
                training_overrides={
                    "objective": "varlen_custom",
                    "batching": "varlen",
                    "attention_backend": "sdpa",
                    "batch_size": 4,
                },
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                resolve_run(sdpa_varlen)
            runtime_warnings = [
                str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)
            ]
            self.assertEqual(len(runtime_warnings), 1)
            self.assertIn("up to 512 tokens", runtime_warnings[0])
            self.assertIn("use fa or flex_attention", runtime_warnings[0])

            # Varlen with flex_attention emits no dense-mask warning and wires varlen=True
            flex_varlen = make_run_config(
                draft,
                training_overrides={
                    "objective": "varlen_custom",
                    "batching": "varlen",
                    "attention_backend": "flex_attention",
                    "batch_size": 4,
                },
            )
            with warnings.catch_warnings(record=True) as flex_caught:
                warnings.simplefilter("always")
                resolved_varlen = resolve_run(flex_varlen)
            self.assertEqual(
                [w for w in flex_caught if issubclass(w.category, RuntimeWarning)],
                [],
            )

            resolved_padded = resolve_run(
                make_run_config(
                    draft,
                    training_overrides={
                        "objective": "varlen_custom",
                        "batching": "padded",
                        "attention_backend": "flex_attention",
                        "batch_size": 1,
                    },
                )
            )
            custom_keys = ("input_ids", "hidden_states", "loss_mask")
            samples = [
                {key: sample[key] for key in custom_keys}
                for sample in make_samples(eagle_config(), lengths=(5, 3))
            ]
            packed_out = resolved_varlen.algorithm.providers.offline_for(
                "text"
            ).build_collator()(samples)
            padded_out = resolved_padded.algorithm.providers.offline_for(
                "text"
            ).build_collator()(samples)
            self.assertEqual(packed_out["input_ids"].shape, (1, 8))
            torch.testing.assert_close(
                packed_out["sample_lengths"], torch.tensor([5, 3])
            )
            self.assertEqual(padded_out["input_ids"].shape[0], 2)
            self.assertNotIn("sample_lengths", padded_out)


if __name__ == "__main__":
    unittest.main()
