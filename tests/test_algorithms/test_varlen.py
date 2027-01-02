"""Varlen batching matches micro-batches of one sample each.

A packed micro-batch of B samples must train exactly like B unpadded
micro-batches of size one: the same per-sample losses and their mean, the same
gradients and metrics, and no attention or rollout across sample boundaries.
"""

import copy
import unittest
import warnings
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from pydantic import ValidationError
from torch import nn

from specforge.algorithms.contracts import AlgorithmCapabilities
from specforge.algorithms.objectives import (
    TrainingRequirements,
    build_objective_model,
    register_protocol,
    registry,
)
from specforge.algorithms.objectives.protocols.dflash import DFlashObjective
from specforge.algorithms.objectives.protocols.eagle3 import depth_acceptance
from specforge.algorithms.objectives.registry import protocol_registrations
from specforge.algorithms.objectives.varlen import packed_row
from specforge.application.composition import resolve_run
from specforge.config.draft.codec import encode_config
from specforge.config.schema import Config, TrainingConfig
from specforge.modeling import build_draft_model
from specforge.runtime.contracts import TrainBatch
from specforge.training import canonical_data
from tests.test_config.draft_fixtures import draft_config
from tests.test_modeling.test_canonical_eagle3 import install_mapping
from tests.test_modeling.test_canonical_eagle3 import model_config as eagle_config
from tests.test_modeling.test_canonical_peagle import model_config as peagle_config

CUDA = torch.cuda.is_available()
DEVICE = "cuda" if CUDA else "cpu"
KEYS = ("input_ids", "hidden_states", "target_last_hidden_states", "loss_mask")
# mixed lengths: one shorter than the EAGLE rollout, one unsupervised sample
LENGTHS = (9, 3, 12, 6)


def flex_config(config):
    # FlexAttention's CUDA kernel needs head dimensions of at least 16.
    return replace(
        config,
        attention_configs={
            name: replace(node, head_dim=16)
            for name, node in config.attention_configs.items()
        },
    )


def make_runtime(config, backend, *, model_backend=None, **selection):
    # FlashAttention runs in half precision only; everything else in float32.
    dtype = torch.bfloat16 if backend == "fa" else torch.float32
    torch.manual_seed(0)
    model = build_draft_model(
        config, backend=model_backend or backend, device=DEVICE
    ).to(dtype)
    if not model.vocabulary.ready:
        install_mapping(model)
    torch.manual_seed(1)
    head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    runtime = build_objective_model(
        model, target_head=head.to(DEVICE, dtype), **selection
    )
    runtime.attention_backend = backend
    return runtime


def assert_matches(test, actual, expected, *, half=False):
    """Packed (loss, gradients, ratios) against the micro-batch reference.

    Float32 agrees to rtol=2e-4/atol=2e-5. In bfloat16 the packed and separate
    rows round differently, so gradients are compared by relative error and
    direction instead.
    """
    loss, grads, ratios = actual
    expected_loss, expected_grads, expected_ratios = expected
    tolerance = dict(rtol=2e-2, atol=2e-3) if half else dict(rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(loss.float(), expected_loss.float(), **tolerance)
    test.assertEqual(grads.keys(), expected_grads.keys())
    for name, grad in grads.items():
        want = expected_grads[name]
        if half:
            grad, want = grad.float().flatten(), want.float().flatten()
            scale = want.norm().clamp_min(1e-6)
            test.assertLess(((grad - want).norm() / scale).item(), 5e-2, name)
            if want.norm() > 1e-4:
                cosine = torch.nn.functional.cosine_similarity(grad, want, dim=0)
                test.assertGreater(cosine.item(), 0.998, name)
        else:
            torch.testing.assert_close(grad, want, **tolerance, msg=name)
    for name, (n, d) in expected_ratios.items():
        got = ratios[name][0].float() / ratios[name][1].float().clamp_min(1e-12)
        torch.testing.assert_close(
            got, n.float() / d.float().clamp_min(1e-12), **tolerance, msg=name
        )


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


def to_device(batch):
    return {key: value.to(DEVICE) for key, value in batch.items()}


def single(sample):
    batch = dict(sample)
    batch["attention_mask"] = torch.ones_like(batch["input_ids"], dtype=torch.bool)
    return to_device(batch)


def packed(samples):
    return to_device(canonical_data.collate(samples, keys=KEYS, varlen=True))


def gradients(runtime):
    return {
        name: parameter.grad.detach().clone()
        for name, parameter in runtime.draft_model.named_parameters()
        if parameter.grad is not None
    }


def run_reference(runtime, samples, seed=7):
    """B micro-batches of one sample, as the trainer would accumulate them."""
    torch.manual_seed(seed)
    results = [runtime(single(sample), step=0, total_steps=1) for sample in samples]
    numerator = sum(result.numerator for result in results)
    denominator = sum(result.denominator for result in results)
    (numerator / denominator).backward()
    ratios = {}
    for result in results:
        for name, (n, d) in result.ratios.items():
            previous = ratios.get(name, (0, 0))
            ratios[name] = (previous[0] + n.detach(), previous[1] + d.detach())
    ratios["denominator"] = (denominator.detach(), torch.ones(()))
    return (numerator / denominator).detach(), gradients(runtime), ratios


def run_packed(runtime, samples, seed=7):
    torch.manual_seed(seed)
    result = runtime(packed(samples), step=0, total_steps=1)
    (result.numerator / result.denominator).backward()
    ratios = {
        name: tuple(t.detach() for t in pair) for name, pair in result.ratios.items()
    }
    # the trainer normalizes by the summed denominators, as for micro-batches
    ratios["denominator"] = (result.denominator.detach(), torch.ones(()))
    return (result.numerator / result.denominator).detach(), gradients(runtime), ratios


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

        # Built-in EAGLE3 supports varlen across eager, sdpa, flex_attention, flex_flash, and fa.
        eagle_varlen = resolve_run(
            make_run_config(
                eagle_config(),
                training_overrides={
                    "batching": "varlen",
                    "attention_backend": "flex_flash",
                    "batch_size": 4,
                },
            )
        )
        self.assertEqual(
            eagle_varlen.algorithm.spec.capabilities.varlen_attention_backends,
            frozenset({"eager", "sdpa", "flex_attention", "flex_flash", "fa"}),
        )

    def test_builtin_varlen_support_and_rejections(self):
        registrations = protocol_registrations()
        self.assertEqual(
            registrations["eagle3"].training.varlen_attention_backends,
            frozenset({"eager", "sdpa", "flex_attention", "flex_flash", "fa"}),
        )
        self.assertEqual(
            registrations["eagle4_candidates"].training.varlen_attention_backends,
            frozenset({"eager", "sdpa", "flex_attention", "flex_flash", "fa"}),
        )
        self.assertEqual(
            registrations["peagle"].training.varlen_attention_backends,
            frozenset({"eager", "sdpa", "flex_attention", "flex_flash"}),
        )
        supported = {
            name
            for name, registration in registrations.items()
            if registration.training.varlen_attention_backends
        }
        self.assertEqual(supported, {"eagle3", "eagle4_candidates", "peagle"})

        for name, draft, backend, batch_size in (
            ("eagle3", eagle_config(), "fa", 8),
            ("eagle3", eagle_config(), "flex_attention", 4),
            ("eagle3", eagle_config(), "flex_flash", 4),
            ("peagle", peagle_config(), "flex_attention", 4),
            ("peagle", peagle_config(), "flex_flash", 4),
        ):
            with self.subTest(name=name, backend=backend):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    resolved = resolve_run(
                        make_run_config(
                            draft,
                            training_overrides={
                                "batching": "varlen",
                                "attention_backend": backend,
                                "batch_size": batch_size,
                            },
                        )
                    )
                self.assertFalse(any("dense mask" in str(w.message) for w in caught))
                samples = make_samples(draft, lengths=(5, 3))
                packed_out = resolved.algorithm.providers.offline_for(
                    "text"
                ).build_collator()(samples)
                self.assertEqual(packed_out["input_ids"].shape, (1, 8))
                torch.testing.assert_close(
                    packed_out["sample_lengths"], torch.tensor([5, 3])
                )

        # Dense reference backends are allowed under varlen with a quadratic-mask warning.
        for name, draft, backend in (
            ("eagle3", eagle_config(), "sdpa"),
            ("peagle", peagle_config(), "eager"),
        ):
            with self.subTest(name=name, backend=backend):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    resolve_run(
                        make_run_config(
                            draft,
                            data_overrides={"max_length": 2048},
                            training_overrides={
                                "batching": "varlen",
                                "attention_backend": backend,
                                "batch_size": 4,
                            },
                        )
                    )
                messages = [
                    str(w.message)
                    for w in caught
                    if issubclass(w.category, RuntimeWarning)
                ]
                self.assertTrue(
                    any("up to 8192 tokens" in m for m in messages), messages
                )

        for label, draft, online, training, message in (
            (
                "peagle_padded_bs4",
                peagle_config(),
                False,
                {"batching": "padded", "batch_size": 4},
                "requires training.batch_size=1",
            ),
            (
                "peagle_varlen_fa",
                peagle_config(),
                False,
                {"batching": "varlen", "attention_backend": "fa"},
                "attention_backend='fa'",
            ),
            (
                "eagle3_online_varlen",
                eagle_config(),
                True,
                {"batching": "varlen"},
                "requires offline features",
            ),
            (
                "peagle_online_varlen",
                peagle_config(),
                True,
                {"batching": "varlen"},
                "requires offline features",
            ),
            (
                "dflash_varlen",
                draft_config(),
                False,
                {"batching": "varlen"},
                "does not support training.batching=varlen",
            ),
        ):
            with (
                self.subTest(case=label),
                self.assertRaisesRegex(ValueError, message),
            ):
                resolve_run(
                    make_run_config(draft, online=online, training_overrides=training)
                )


class Eagle3VarlenTest(unittest.TestCase):
    """Packed EAGLE3 rows against unpadded micro-batches of one sample."""

    def backends(self):
        # (objective backend, model backend, patched cached-rollout backend)
        cases = [("eager", "eager", None), ("sdpa", "sdpa", None)]
        # The cached rollout's document-aware mask on CPU: its dense backends
        # stand in for Flex, as test_eagle_backends does.
        cases += [
            ("flex_attention", "sdpa", "sdpa"),
            ("flex_flash", "sdpa", "sdpa"),
        ]
        if CUDA:
            cases += [
                ("flex_attention", "flex_attention", None),
                ("fa", "eager", None),
            ]
            try:
                import flash_attn.cute  # noqa: F401
            except Exception:
                pass
            else:
                cases.append(("flex_flash", "flex_flash", None))
        return cases

    def assert_equivalent(
        self, backend, model_backend, rollout, samples, *, config=None, **selection
    ):
        config = flex_config(eagle_config() if config is None else config)
        runtime = make_runtime(
            config, backend, model_backend=model_backend, **selection
        )
        reference = copy.deepcopy(runtime)
        context = nullcontext()
        if rollout is not None:
            new_rollout = runtime.draft_model.new_rollout
            context = patch.object(
                runtime.draft_model,
                "new_rollout",
                lambda requested, **groups: new_rollout(rollout, **groups),
            )
            reference_rollout = reference.draft_model.new_rollout
            self.enterContext(
                patch.object(
                    reference.draft_model,
                    "new_rollout",
                    lambda requested, **groups: reference_rollout(rollout, **groups),
                )
            )
        expected = run_reference(reference, samples)
        with context:
            actual = run_packed(runtime, samples)
        assert_matches(self, actual, expected, half=backend == "fa")
        return actual[0]

    def test_matches_single_sample_microbatches_on_each_backend(self):
        samples = make_samples(eagle_config())
        for backend, model_backend, rollout in self.backends():
            with self.subTest(backend=backend, model=model_backend, rollout=rollout):
                self.assert_equivalent(backend, model_backend, rollout, samples)

    def test_acceptance_weights_each_packed_sample_by_its_own_length(self):
        config = eagle_config()
        samples = make_samples(config, lengths=(3, 7))
        samples[0]["loss_mask"][:] = torch.tensor([0, 1, 0])
        samples[1]["loss_mask"][:] = torch.tensor([0, 1, 1, 1, 1, 0, 1])
        runtime = make_runtime(config, "eager", options={"ttt_length": 3})
        # Make all teacher top tokens eligible, including the short sample's
        # only supervised position. Its later depths still contribute length 3.
        for sample in samples:
            sample["target_last_hidden_states"].zero_()

        objective = runtime.objective

        def deferred(model, batch, **context):
            prepared = objective(
                model, batch, collect_detailed_metrics=False, **context
            )
            builds = []
            return replace(
                prepared,
                predictions=objective.rollout(model, batch, builds, packed_row(batch)),
                diagnostics=lambda: depth_acceptance(model, builds, len(samples)),
            )

        expected = run_reference(runtime, samples)
        rng = torch.get_rng_state()
        self.assertEqual(expected[2]["acceptance_rate_2"][1].item(), 10)
        for chunk, trim, tile in (
            (0, False, None),
            (7, False, None),
            (3, False, None),
            (1, False, None),
            (2, True, None),
            (3, True, 8),
        ):
            for checkpoint in (False, True):
                with self.subTest(
                    chunk=chunk, trim=trim, tile=tile, checkpoint=checkpoint
                ):
                    runtime.execution = replace(
                        runtime.execution,
                        chunk_size=chunk,
                        checkpoint=checkpoint,
                        trim=trim,
                        teacher_chunk_size=tile,
                    )
                    runtime.zero_grad(set_to_none=True)
                    actual = run_packed(runtime, samples)
                    torch.testing.assert_close(torch.get_rng_state(), rng)
                    assert_matches(self, actual, expected)
                    torch.testing.assert_close(
                        actual[2], expected[2], rtol=2e-4, atol=2e-5
                    )
                    runtime.zero_grad(set_to_none=True)
                    with patch.object(runtime, "objective", deferred):
                        previous = run_packed(runtime, samples)
                    torch.testing.assert_close(torch.get_rng_state(), rng)
                    torch.testing.assert_close(actual, previous, rtol=2e-4, atol=2e-5)

    def test_matches_with_contextual_losses_dpace_and_chunking(self):
        samples = make_samples(eagle_config())
        selections = {
            "lk_lambda": dict(
                loss={"terms": {"token": {"kind": "lk_lambda", "options": {}}}}
            ),
            "dpace": dict(weighting={"kind": "dpace"}),
            "chunked": dict(
                loss={"execution": {"chunk_size": 4, "checkpoint": True, "trim": True}}
            ),
            "compact_teacher": dict(
                loss={"execution": {"chunk_size": 4, "teacher_chunk_size": 8}}
            ),
        }
        for name, selection in selections.items():
            for backend, model_backend, rollout in self.backends():
                with self.subTest(selection=name, backend=backend, rollout=rollout):
                    self.assert_equivalent(
                        backend, model_backend, rollout, samples, **selection
                    )

    def test_unsupervised_batches_are_finite_and_have_no_gradient(self):
        config = flex_config(eagle_config())
        samples = make_samples(config, unsupervised=range(len(LENGTHS)))
        for backend, model_backend, rollout in self.backends():
            with self.subTest(backend=backend, rollout=rollout):
                loss = self.assert_equivalent(backend, model_backend, rollout, samples)
                self.assertEqual(loss.item(), 0)

    def test_loss_implementation_keys_stay_invariant_across_batch_sizes_and_layouts(
        self,
    ):
        config = flex_config(eagle_config())
        samples = make_samples(config)
        expected_keys = {f"{depth}:0" for depth in range(7)}
        padded_batch = to_device(
            canonical_data.collate(samples, keys=KEYS, varlen=False)
        )

        # Varlen B=2 -> resume with varlen B=4 (including trim=True on short/unsupervised samples).
        small = make_runtime(
            config,
            "eager",
            loss={"execution": {"trim": True}},
        )
        small(
            packed(samples[:2]), step=0, total_steps=2, collect_detailed_metrics=False
        )
        self.assertEqual(set(small.loss_implementations.names), expected_keys)

        resumed_wider = copy.deepcopy(small)
        resumed_wider.loss_implementations.restore(small.loss_implementations.names)
        resumed_wider(
            packed(samples), step=1, total_steps=2, collect_detailed_metrics=False
        )
        self.assertEqual(
            resumed_wider.loss_implementations.names, small.loss_implementations.names
        )

        # Padded B=4 <-> varlen B=4 resume parity.
        padded_runtime = make_runtime(config, "eager")
        padded_runtime(
            padded_batch, step=0, total_steps=2, collect_detailed_metrics=False
        )
        self.assertEqual(set(padded_runtime.loss_implementations.names), expected_keys)

        resumed_varlen = copy.deepcopy(padded_runtime)
        resumed_varlen.loss_implementations.restore(
            padded_runtime.loss_implementations.names
        )
        resumed_varlen(
            packed(samples), step=1, total_steps=2, collect_detailed_metrics=False
        )
        self.assertEqual(
            resumed_varlen.loss_implementations.names,
            padded_runtime.loss_implementations.names,
        )

    def test_samples_cannot_see_each_other(self):
        config = flex_config(eagle_config())
        for backend, model_backend, rollout in self.backends():
            with self.subTest(backend=backend, rollout=rollout):
                runtime = make_runtime(config, backend, model_backend=model_backend)
                context = nullcontext()
                if rollout is not None:
                    new_rollout = runtime.draft_model.new_rollout
                    context = patch.object(
                        runtime.draft_model,
                        "new_rollout",
                        lambda requested, **groups: new_rollout(rollout, **groups),
                    )
                self.assert_isolated(runtime, config, context)

    def assert_isolated(self, runtime, config, context):
        # Only the second sample is supervised. Its fused features must get no
        # gradient through other samples, and changing every other sample,
        # including the one right after it, must not change its loss.
        captured = []

        def retain(module, args, output):
            output.retain_grad()
            captured.append(output)

        hook = runtime.draft_model.fusion.register_forward_hook(retain)
        self.addCleanup(hook.remove)
        start, end = LENGTHS[0], LENGTHS[0] + LENGTHS[1]
        outcomes = []
        with context:
            for variant in isolation_variants(config):
                captured.clear()
                runtime.zero_grad(set_to_none=True)
                result = runtime(packed(variant), step=0, total_steps=1)
                result.numerator.backward()
                grad = captured[0].grad
                self.assertGreater(grad[:, start:end].abs().sum().item(), 0)
                self.assertEqual(grad[:, :start].count_nonzero().item(), 0)
                self.assertEqual(grad[:, end:].count_nonzero().item(), 0)
                outcomes.append((result.numerator.detach(), gradients(runtime)))
        assert_same_outcome(self, *outcomes, half=runtime.attention_backend == "fa")

    def test_eagle4_stage1_decoupled_feedback_matches_single_samples(self):
        from tests.test_modeling.test_canonical_eagle4 import eagle4_style_config

        base_e4 = eagle4_style_config(
            fusion=True, norm_output=True, post_mlp_norm=False
        )
        config = replace(
            base_e4,
            attention_configs={
                k: replace(v, sliding_window=None)
                for k, v in base_e4.attention_configs.items()
            },
        )
        samples = make_samples(config)
        for backend, model_backend, rollout in self.backends():
            with self.subTest(backend=backend, rollout=rollout):
                self.assert_equivalent(
                    backend, model_backend, rollout, samples, config=config
                )

    def test_rejects_multi_document_samples_and_usp(self):
        config = eagle_config()
        runtime = make_runtime(config, "eager")
        samples = [make_sample(config, 6, seed=0, documents=[3, 3])]
        with self.assertRaisesRegex(ValueError, "one document per sample"):
            runtime(packed(samples), step=0, total_steps=1)
        runtime.attention_backend = "usp"
        with self.assertRaisesRegex(ValueError, "USP"):
            runtime(packed(make_samples(config)), step=0, total_steps=1)


class PEagleVarlenTest(unittest.TestCase):
    """Packed P-EAGLE rows against unpadded micro-batches of one sample.

    COD sampling draws each sample's positions in sample order, so a shared
    seed gives the packed row and the sequential micro-batches the same draws.
    """

    def backends(self):
        # The flex paths build a callable mask; the dense model backend
        # evaluates it without requiring Flex/CuTe kernels.
        cases = [
            ("eager", "eager"),
            ("sdpa", "sdpa"),
            ("flex_attention", "sdpa"),
            ("flex_flash", "sdpa"),
        ]
        if CUDA:
            cases.append(("flex_attention", "flex_attention"))
            try:
                import flash_attn.cute  # noqa: F401
            except Exception:
                pass
            else:
                cases.append(("flex_flash", "flex_flash"))
        return cases

    def assert_equivalent(self, backend, model_backend, samples, **selection):
        config = flex_config(peagle_config())
        options = selection.pop("options", {})
        runtime = make_runtime(
            config, backend, model_backend=model_backend, options=options, **selection
        )
        reference = copy.deepcopy(runtime)
        expected = run_reference(reference, samples)
        actual = run_packed(runtime, samples)
        assert_matches(self, actual, expected)
        return actual[0]

    def samples(self, config, **kwargs):
        samples = make_samples(config, **kwargs)
        # a pre-packed record keeps its own documents inside the varlen row
        samples.append(make_sample(config, 8, seed=50, documents=[5, 3]))
        return samples

    def test_matches_single_sample_microbatches(self):
        config = peagle_config()
        for selection_name, selection in (
            ("default", {}),
            ("dpace", dict(weighting={"kind": "dpace"})),
            (
                "lk_lambda",
                dict(loss={"terms": {"token": {"kind": "lk_lambda", "options": {}}}}),
            ),
            ("full_sampling", dict(options={"down_sample_ratio_min": 0.8})),
            (
                "chunked",
                dict(
                    loss={
                        "execution": {
                            "chunk_size": 4,
                            "checkpoint": True,
                            "trim": True,
                        }
                    }
                ),
            ),
            (
                "compact_teacher",
                dict(
                    loss={
                        "execution": {
                            "chunk_size": 4,
                            "teacher_chunk_size": 8,
                        }
                    }
                ),
            ),
        ):
            for backend, model_backend in self.backends():
                with self.subTest(selection=selection_name, backend=backend):
                    self.assert_equivalent(
                        backend,
                        model_backend,
                        self.samples(config),
                        **copy.deepcopy(selection),
                    )

    def test_unsupervised_batch(self):
        config = peagle_config()
        samples = make_samples(config, unsupervised=range(len(LENGTHS)))
        for backend, model_backend in self.backends():
            with self.subTest(backend=backend):
                loss = self.assert_equivalent(backend, model_backend, samples)
                self.assertEqual(loss.item(), 0)

    def test_loss_implementation_keys_stay_invariant_across_batch_sizes_and_layouts(
        self,
    ):
        config = flex_config(peagle_config())
        samples = self.samples(config)
        expected_keys = {"0:0"}

        # Varlen B=2 -> resume with varlen B=5 (including trim=True and unsupervised sample).
        small = make_runtime(
            config,
            "eager",
            loss={"execution": {"trim": True}},
        )
        small(
            packed(samples[:2]), step=0, total_steps=2, collect_detailed_metrics=False
        )
        self.assertEqual(set(small.loss_implementations.names), expected_keys)

        resumed_wider = copy.deepcopy(small)
        resumed_wider.loss_implementations.restore(small.loss_implementations.names)
        resumed_wider(
            packed(samples), step=1, total_steps=2, collect_detailed_metrics=False
        )
        self.assertEqual(
            resumed_wider.loss_implementations.names, small.loss_implementations.names
        )

        # Padded B=1 <-> varlen B=5 resume parity.
        padded_runtime = make_runtime(config, "eager")
        padded_runtime(
            single(samples[0]), step=0, total_steps=2, collect_detailed_metrics=False
        )
        self.assertEqual(set(padded_runtime.loss_implementations.names), expected_keys)

        resumed_varlen = copy.deepcopy(padded_runtime)
        resumed_varlen.loss_implementations.restore(
            padded_runtime.loss_implementations.names
        )
        resumed_varlen(
            packed(samples), step=1, total_steps=2, collect_detailed_metrics=False
        )
        self.assertEqual(
            resumed_varlen.loss_implementations.names,
            padded_runtime.loss_implementations.names,
        )

    def test_samples_cannot_see_each_other(self):
        config = flex_config(peagle_config())
        start, end = LENGTHS[0], LENGTHS[0] + LENGTHS[1]
        for backend, model_backend in self.backends():
            with self.subTest(backend=backend):
                runtime = make_runtime(config, backend, model_backend=model_backend)
                captured = []

                def differentiable_features(module, args):
                    # COD features in unit order, with each unit's row position
                    features = args[1].detach().requires_grad_()
                    positions = args[2][0].attention_layout.query_positions
                    captured.append((features, positions))
                    return (args[0], features, *args[2:])

                hook = runtime.draft_model.register_forward_pre_hook(
                    differentiable_features
                )
                self.addCleanup(hook.remove)
                outcomes = []
                for variant in isolation_variants(config):
                    captured.clear()
                    runtime.zero_grad(set_to_none=True)
                    torch.manual_seed(3)
                    result = runtime(packed(variant), step=0, total_steps=1)
                    result.numerator.backward()
                    features, positions = captured[0]
                    inside = (positions >= start) & (positions < end)
                    grad = features.grad.abs().sum(-1)
                    self.assertGreater(grad[inside].sum().item(), 0)
                    self.assertEqual(grad[~inside].count_nonzero().item(), 0)
                    outcomes.append((result.numerator.detach(), gradients(runtime)))
                assert_same_outcome(self, *outcomes)


def isolation_variants(config):
    """The same supervised second sample between two different neighbourhoods."""
    samples = make_samples(config, unsupervised=(0, 2, 3))
    changed = [
        make_sample(config, length, seed=100 + index, supervised=False)
        for index, length in enumerate(LENGTHS)
    ]
    changed[1] = samples[1]
    return samples, changed


def assert_same_outcome(test, first, second, half=False):
    # FlashAttention's backward accumulates in a nondeterministic order
    loose = dict(rtol=1e-2, atol=1e-4) if half else dict(rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(first[0], second[0], rtol=1e-6, atol=1e-7)
    test.assertEqual(first[1].keys(), second[1].keys())
    for name in first[1]:
        torch.testing.assert_close(first[1][name], second[1][name], **loose, msg=name)


class VarlenAccumulationTest(unittest.TestCase):
    def test_packed_windows_match_single_sample_accumulation(self):
        from tests.test_modeling.test_dspine_accumulation import training_runner
        from tests.test_runtime._fixtures import train_window

        config = flex_config(eagle_config())
        samples = make_samples(config, lengths=(9, 3, 12, 6, 5, 8), unsupervised=(3,))
        packed_model = make_runtime(config, "eager")
        single_model = copy.deepcopy(packed_model)
        packed_runner, packed_optimizer = training_runner(packed_model)
        single_runner, single_optimizer = training_runner(single_model)
        # one optimizer window: two packed micro-batches of three samples
        packed_result = train_window(
            packed_runner,
            [
                TrainBatch(
                    [str(start)],
                    "eagle3",
                    canonical_data.collate(
                        samples[start : start + 3], keys=KEYS, varlen=True
                    ),
                )
                for start in (0, 3)
            ],
        )
        # against six micro-batches of one sample each
        single_result = train_window(
            single_runner,
            [
                TrainBatch([str(index)], "eagle3", single(sample))
                for index, sample in enumerate(samples)
            ],
        )
        self.assertEqual(len(packed_optimizer.gradients), 1)
        self.assertEqual(len(single_optimizer.gradients), 1)
        self.assertAlmostEqual(packed_result.loss, single_result.loss, places=5)
        for got, want in zip(
            packed_optimizer.gradients[-1], single_optimizer.gradients[-1]
        ):
            torch.testing.assert_close(got, want, rtol=2e-4, atol=2e-5)

    def test_peagle_packed_windows_match_single_sample_accumulation(self):
        from tests.test_modeling.test_dspine_accumulation import training_runner
        from tests.test_runtime._fixtures import train_window

        config = flex_config(peagle_config())
        samples = make_samples(config, lengths=(9, 3, 12, 6, 5), unsupervised=(3,))
        samples.append(make_sample(config, 8, seed=50, documents=[5, 3]))
        packed_model = make_runtime(config, "eager")
        single_model = copy.deepcopy(packed_model)
        packed_runner, packed_optimizer = training_runner(packed_model)
        single_runner, single_optimizer = training_runner(single_model)

        torch.manual_seed(7)
        packed_result = train_window(
            packed_runner,
            [
                TrainBatch(
                    [str(start)],
                    "peagle",
                    canonical_data.collate(
                        samples[start : start + 3], keys=KEYS, varlen=True
                    ),
                )
                for start in (0, 3)
            ],
        )

        torch.manual_seed(7)
        single_result = train_window(
            single_runner,
            [
                TrainBatch([str(index)], "peagle", single(sample))
                for index, sample in enumerate(samples)
            ],
        )
        self.assertEqual(len(packed_optimizer.gradients), 1)
        self.assertEqual(len(single_optimizer.gradients), 1)
        self.assertAlmostEqual(packed_result.loss, single_result.loss, places=5)
        for got, want in zip(
            packed_optimizer.gradients[-1], single_optimizer.gradients[-1]
        ):
            torch.testing.assert_close(got, want, rtol=2e-4, atol=2e-5)


class VocabularyTargetIdsTest(unittest.TestCase):
    def test_target_ids_are_the_mask_columns_without_a_host_read(self):
        from specforge.modeling.draft.models.vocabulary import DraftVocabulary

        vocabulary = DraftVocabulary(vocab_size=8, draft_vocab_size=3)
        with self.assertRaisesRegex(RuntimeError, "mapping"):
            vocabulary.target_ids()
        t2d = torch.tensor([False, True, False, False, True, True, False, False])
        selected = t2d.nonzero().flatten()
        vocabulary.load_mapping(t2d=t2d, d2t=selected - torch.arange(3))
        torch.testing.assert_close(vocabulary.target_ids(), selected)
        values = torch.randn(2, 8)
        torch.testing.assert_close(
            values.index_select(-1, vocabulary.target_ids()), values[..., t2d]
        )
        # an equal vocabulary is the identity mapping
        identity = DraftVocabulary(vocab_size=4, draft_vocab_size=4)
        torch.testing.assert_close(identity.target_ids(), torch.arange(4))

    def test_predictions_reject_invalid_prediction_index(self):
        config = eagle_config()
        runtime = make_runtime(config, "eager")
        batch = single(make_sample(config, 4, seed=0))
        hidden = torch.zeros(1, 4, config.hidden_size, device=DEVICE)
        positions = torch.zeros(1, 4, dtype=torch.long, device=DEVICE)
        mask = torch.ones(1, 4, dtype=torch.bool, device=DEVICE)
        for bad in (-1, True, 1.5):
            with (
                self.subTest(bad=bad),
                self.assertRaisesRegex(ValueError, "prediction_index"),
            ):
                runtime.predictions(
                    hidden, batch, positions, mask=mask, prediction_index=bad
                )

        from specforge.algorithms.objectives.predictions import PredictionBatch

        for bad_samples in (0, -1, True, 1.5):
            with (
                self.subTest(bad_samples=bad_samples),
                self.assertRaisesRegex(
                    ValueError, "samples must be a positive integer"
                ),
            ):
                PredictionBatch((), samples=bad_samples)

        vocab = runtime.draft_model.vocabulary
        with self.assertRaisesRegex(ValueError, "pass both"):
            runtime.predictions(
                hidden, batch, positions, mask=mask, vocab_columns=vocab.target_ids()
            )
        for bad_cols, pattern in (
            (vocab.target_ids()[None], "1D integer index tensor"),
            (vocab.target_ids().float(), "1D integer index tensor"),
            (vocab.target_ids().bool(), "1D integer index tensor"),
            (vocab.target_ids()[:-1], "align with draft_to_target"),
        ):
            with (
                self.subTest(
                    pattern=pattern, shape=tuple(bad_cols.shape), dtype=bad_cols.dtype
                ),
                self.assertRaisesRegex(ValueError, pattern),
            ):
                runtime.predictions(
                    hidden,
                    batch,
                    positions,
                    mask=mask,
                    vocab_mask=vocab.t2d,
                    draft_to_target=vocab.d2t,
                    vocab_columns=bad_cols,
                )
        if CUDA:
            with self.assertRaisesRegex(ValueError, "vocab_mask's device"):
                runtime.predictions(
                    hidden,
                    batch,
                    positions,
                    mask=mask,
                    vocab_mask=vocab.t2d,
                    draft_to_target=vocab.d2t,
                    vocab_columns=vocab.target_ids().cpu(),
                )


if __name__ == "__main__":
    unittest.main()
