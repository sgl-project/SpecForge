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
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from specforge.algorithms.contracts import AlgorithmCapabilities, FeatureMode
from specforge.algorithms.objectives import build_objective_model
from specforge.algorithms.objectives.registry import protocol_registrations
from specforge.algorithms.objectives.varlen import packed_row
from specforge.application.planning import _validate_algorithm_capabilities
from specforge.config.schema import TrainingConfig
from specforge.modeling import build_draft_model
from specforge.runtime.contracts import TrainBatch
from specforge.training import canonical_data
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


class Eagle3VarlenTest(unittest.TestCase):
    """Packed EAGLE3 rows against unpadded micro-batches of one sample."""

    def backends(self):
        # (objective backend, model backend, patched cached-rollout backend)
        cases = [("eager", "eager", None), ("sdpa", "sdpa", None)]
        # The cached rollout's document-aware mask on CPU: its dense backends
        # stand in for Flex, as test_eagle_backends does.
        cases.append(("flex_attention", "sdpa", "sdpa"))
        if CUDA:
            cases += [
                ("flex_attention", "flex_attention", None),
                ("fa", "eager", None),
            ]
        return cases

    def assert_equivalent(self, backend, model_backend, rollout, samples, **selection):
        config = flex_config(eagle_config())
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
        }
        for name, selection in selections.items():
            for backend, model_backend, rollout in self.backends()[:3]:
                with self.subTest(selection=name, backend=backend, rollout=rollout):
                    self.assert_equivalent(
                        backend, model_backend, rollout, samples, **selection
                    )

    def test_unsupervised_batches_are_finite_and_have_no_gradient(self):
        config = flex_config(eagle_config())
        samples = make_samples(config, unsupervised=range(len(LENGTHS)))
        for backend, model_backend, rollout in self.backends()[:3]:
            with self.subTest(backend=backend):
                loss = self.assert_equivalent(backend, model_backend, rollout, samples)
                self.assertEqual(loss.item(), 0)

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
        # The flex path builds a callable mask; the dense model backend
        # evaluates it on CPU.
        cases = [("eager", "eager"), ("sdpa", "sdpa"), ("flex_attention", "sdpa")]
        if CUDA:
            cases.append(("flex_attention", "flex_attention"))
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


class VarlenConfigurationTest(unittest.TestCase):
    def cfg(self, **training):
        return SimpleNamespace(
            training=TrainingConfig(**training),
            model=SimpleNamespace(use_liger_kernel=None, input_modality="text"),
        )

    def algorithm(self, name):
        requirements = protocol_registrations()[name].training
        return SimpleNamespace(
            name=name,
            spec=SimpleNamespace(
                capabilities=AlgorithmCapabilities(
                    attention_backends=requirements.attention_backends,
                    required_batch_size=requirements.required_batch_size,
                    varlen_attention_backends=requirements.varlen_attention_backends,
                )
            ),
        )

    def test_supported_combinations(self):
        registrations = protocol_registrations()
        self.assertEqual(
            registrations["eagle3"].training.varlen_attention_backends,
            {"eager", "sdpa", "flex_attention", "fa"},
        )
        self.assertEqual(
            registrations["peagle"].training.varlen_attention_backends,
            {"eager", "sdpa", "flex_attention"},
        )
        others = {
            name
            for name, registration in registrations.items()
            if registration.training.varlen_attention_backends
        }
        self.assertEqual(others, {"eagle3", "peagle"})
        offline = FeatureMode.OFFLINE
        for name, backend, batch_size in (
            ("eagle3", "fa", 8),
            ("eagle3", "flex_attention", 4),
            ("peagle", "flex_attention", 4),
        ):
            cfg = self.cfg(
                batching="varlen", attention_backend=backend, batch_size=batch_size
            )
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                _validate_algorithm_capabilities(cfg, self.algorithm(name), offline)
            # sparse backends do not warn
            self.assertFalse(any("dense mask" in str(w.message) for w in caught))
        # dense masks are quadratic in the packed row: allowed, with a warning
        for name, backend in (("eagle3", "sdpa"), ("peagle", "eager")):
            cfg = self.cfg(batching="varlen", attention_backend=backend, batch_size=4)
            cfg.data = SimpleNamespace(max_length=2048)
            # assertWarns would import every lazy module while it scans them
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                _validate_algorithm_capabilities(cfg, self.algorithm(name), offline)
            messages = [str(w.message) for w in caught if w.category is RuntimeWarning]
            self.assertTrue(any("up to 8192 tokens" in m for m in messages), messages)

    def test_rejections(self):
        offline, streaming = FeatureMode.OFFLINE, FeatureMode.STREAMING
        with self.assertRaisesRegex(ValueError, "usp"):
            TrainingConfig(batching="varlen", attention_backend="usp")
        for name, training, mode, message in (
            ("peagle", dict(batch_size=4), offline, "batch_size=1"),
            (
                "peagle",
                dict(batching="varlen", attention_backend="fa"),
                offline,
                "attention_backend='fa'",
            ),
            ("eagle3", dict(batching="varlen"), streaming, "offline"),
            ("dflash", dict(batching="varlen"), offline, "does not support"),
        ):
            with (
                self.subTest(name=name, training=training),
                self.assertRaisesRegex(ValueError, message),
            ):
                _validate_algorithm_capabilities(
                    self.cfg(**training), self.algorithm(name), mode
                )


if __name__ == "__main__":
    unittest.main()
