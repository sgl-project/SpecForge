"""Diagnostics are free, chunk invariant and absent on non-logging steps."""

import unittest
from dataclasses import replace
from functools import partial
from pkgutil import resolve_name
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode

from specforge.algorithms.metrics.domino import measure as domino_measure
from specforge.algorithms.metrics.dspark import measure as dspark_measure
from specforge.algorithms.objectives.diagnostics import (
    collect_block_metrics,
    collect_prediction_metrics,
    diagnostic_slices,
)
from specforge.algorithms.objectives.inputs import prepare_blocks
from specforge.algorithms.objectives.losses import PositionWeighting, TokenLoss
from specforge.algorithms.objectives.plan import LossPlan, LossTerm
from specforge.algorithms.objectives.predictions import Predictions, Teacher
from specforge.algorithms.objectives.projection import Projection
from specforge.training.runner import _reduce_ratio_metrics
from tests.test_algorithms.test_objective_contracts import build_runtime
from tests.test_algorithms.test_objectives import training_batch


def rng_states(device):
    """Every generator a forward on this device can advance."""
    states = [torch.get_rng_state()]
    if device.type == "cuda":
        states.append(torch.cuda.get_rng_state(device))
    return states


def wide_batch(config, *, rows=2, length=140):
    """Fully supervised rows, long enough for more than 128 anchors each."""
    reference = training_batch(config)
    return dict(
        input_ids=torch.randint(0, config.vocab_size, (rows, length)),
        loss_mask=torch.ones(rows, length),
        attention_mask=torch.ones(rows, length, dtype=torch.long),
        **{
            name: torch.randn(rows, length, reference[name].shape[-1])
            for name in ("hidden_states", "target_last_hidden_states")
        },
    )


class _VocabularyStorage(TorchDispatchMode):
    """Observe live vocabulary outputs without retaining tensors or double-counting views."""

    def __init__(self, vocab_size):
        super().__init__()
        self.vocab_size = vocab_size
        self.storages = {}
        self.peak = 0

    def live_bytes(self):
        return sum(size for ref, size in self.storages.items() if not ref.expired())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        for tensor in result if isinstance(result, tuple) else (result,):
            if isinstance(tensor, torch.Tensor) and tensor.shape[-1:] == (
                self.vocab_size,
            ):
                storage = tensor.untyped_storage()
                self.storages[StorageWeakRef(storage)] = storage.nbytes()
                self.peak = max(self.peak, self.live_bytes())
        return result


def _block_report(units, chunk_size, teacher_metrics, *, weighting_kind="uniform"):
    # Uniform predictions over a power-of-two vocabulary keep chunk sums exact.
    vocab = 64
    mask = torch.ones(units, 4, dtype=torch.float32)
    labels = torch.arange(mask.numel()).view_as(mask) % vocab
    positions = torch.arange(4).unsqueeze(0).expand_as(labels)
    trace = _VocabularyStorage(vocab)
    before_projection = []

    def project(hidden):
        before_projection.append(trace.live_bytes())
        return {"logits": hidden.new_zeros((*hidden.shape[:2], vocab))}

    predictions = Predictions(
        hidden=mask.unsqueeze(-1),
        labels=labels,
        mask=mask,
        positions=positions,
        projection=Projection(project),
        teacher=Teacher(mask, lambda x: x.new_zeros((*x.shape, vocab))),
        plan=LossPlan((LossTerm(loss=TokenLoss(kind="ce")),)),
        chain_ids=torch.arange(units).unsqueeze(1).expand_as(labels),
        sequence_ids=torch.zeros_like(labels),
    )
    blocks = SimpleNamespace(
        weights=mask[None], predecessors=labels, anchors=torch.arange(units)[None]
    )
    runtime = SimpleNamespace(
        weighting=PositionWeighting(kind=weighting_kind),
        execution=SimpleNamespace(chunk_size=None),
        sequence_parallel=None,
    )
    with trace:
        report = collect_block_metrics(
            runtime,
            predictions,
            blocks,
            chunk_size=chunk_size,
            top_k=4,
            selector=None,
            teacher_metrics=teacher_metrics,
        )
    return report, before_projection, trace.peak


class BlockDiagnosticsTest(unittest.TestCase):
    def test_exact_chunked_block_metrics(self):
        for teacher in (False, True):
            for units in (0, 2, 5):
                with self.subTest(teacher=teacher, units=units):
                    expected, _, _ = _block_report(units, 0, teacher)
                    actual, _, _ = _block_report(units, 2, teacher)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_vocabulary_storage_is_released_between_chunks(self):
        chunk_bytes = 2 * 4 * 64 * 4
        for weighting_kind, expected_calls in (("uniform", 3), ("dpace", 6)):
            for teacher in (False, True):
                _, before, peak = _block_report(
                    5, 2, teacher, weighting_kind=weighting_kind
                )
                with self.subTest(
                    weighting=weighting_kind, teacher=teacher, check="projection"
                ):
                    self.assertEqual(before, [0] * expected_calls)
                with self.subTest(
                    weighting=weighting_kind, teacher=teacher, check="peak"
                ):
                    # Draft logits + probabilities, or draft probabilities with
                    # teacher probabilities, difference and absolute value (teacher
                    # logits are freed before the L1 difference).
                    self.assertGreaterEqual(peak, chunk_bytes)
                    self.assertLessEqual(peak, chunk_bytes * (4 if teacher else 2))

    def test_prediction_metrics_release_vocabulary_storage_between_chunks(self):
        vocab = 64
        units = 5
        mask = torch.ones(units, 4, dtype=torch.float32)
        labels = torch.arange(mask.numel()).view_as(mask) % vocab
        blocks = SimpleNamespace(
            weights=mask[None], predecessors=labels, anchors=torch.arange(units)[None]
        )
        runtime = SimpleNamespace(
            weighting=PositionWeighting(),
            execution=SimpleNamespace(chunk_size=None),
            sequence_parallel=None,
        )
        fp32_chunk_bytes = 2 * 4 * vocab * 4

        # 1. DSpark with BF16 draft & teacher logits across chunks
        dspark_trace = _VocabularyStorage(vocab)
        before_teacher = []

        def dspark_project(hidden):
            return {
                "logits": hidden.new_zeros(
                    (*hidden.shape[:2], vocab), dtype=torch.bfloat16
                )
            }

        def dspark_teacher(x):
            before_teacher.append(dspark_trace.live_bytes())
            return x.new_zeros((*x.shape, vocab), dtype=torch.bfloat16)

        dspark_preds = Predictions(
            hidden=mask.unsqueeze(-1),
            labels=labels,
            mask=mask,
            positions=labels,
            projection=Projection(dspark_project),
            teacher=Teacher(mask, dspark_teacher),
            plan=LossPlan((LossTerm(loss=TokenLoss(kind="ce")),)),
        )
        with dspark_trace:
            collect_prediction_metrics(
                runtime,
                dspark_preds,
                blocks,
                partial(dspark_measure, pred_slice=slice(1, None)),
                chunk_size=2,
                slots=slice(1, None),
            )
        self.assertEqual(before_teacher, [0, 0, 0])
        # BF16 draft + BF16 teacher (= 1x FP32 chunk) + 4x FP32 (probs, target, diff, abs),
        # while dead FP32 logits are freed after cross_entropy before teacher L1 distance.
        self.assertLessEqual(dspark_trace.peak, 5 * fp32_chunk_bytes)

        # 2. Domino with dual draft logits across chunks
        domino_trace = _VocabularyStorage(vocab)
        before_domino = []

        def domino_project(hidden):
            before_domino.append(domino_trace.live_bytes())
            zeros = hidden.new_zeros((*hidden.shape[:2], vocab), dtype=torch.bfloat16)
            return {"logits": zeros, "base_logits": zeros.clone()}

        domino_preds = Predictions(
            hidden=mask.unsqueeze(-1),
            labels=labels,
            mask=mask,
            positions=labels,
            projection=Projection(domino_project),
            teacher=None,
            plan=LossPlan((LossTerm(loss=TokenLoss(kind="ce")),)),
        )
        with domino_trace:
            collect_prediction_metrics(
                runtime,
                domino_preds,
                blocks,
                partial(domino_measure, base_weight=0.5),
                chunk_size=2,
                slots=slice(None),
            )
        self.assertEqual(before_domino, [0, 0, 0])
        # 2x BF16 outputs (= 1x FP32 chunk) + FP32 logits + FP32 log_softmax inside cross_entropy,
        # freeing "final" FP32 logits before casting "base" to FP32.
        self.assertLessEqual(domino_trace.peak, 3 * fp32_chunk_bytes)

    def test_diagnostics_preserve_loss_gradients_and_rng(self):
        for architecture, weighting in (
            ("DFlashDraftModel", None),
            ("DFlash2DraftModel", None),
            # D-PACE diagnostics project a second time for the chain weights.
            ("DFlash2DraftModel", {"kind": "dpace"}),
            ("DominoDraftModel", None),
            ("DSparkDraftModel", None),
        ):
            with self.subTest(architecture=architecture, weighting=weighting):
                options = {"num_anchors": 4}
                if architecture in ("DFlashDraftModel", "DFlash2DraftModel"):
                    options["teacher_metrics"] = True
                config, runtime = build_runtime(
                    architecture, options=options, weighting=weighting
                )
                batch = training_batch(config)
                device = next(runtime.parameters()).device
                results, gradients, generators = [], [], []
                for enabled in (False, True):
                    runtime.zero_grad(set_to_none=True)
                    torch.manual_seed(48)
                    result = runtime(
                        batch,
                        step=0,
                        total_steps=10,
                        collect_detailed_metrics=enabled,
                    )
                    generators.append(rng_states(device))
                    result.loss.backward()
                    results.append(result)
                    gradients.append(
                        {
                            name: p.grad.clone()
                            for name, p in runtime.named_parameters()
                            if p.grad is not None
                        }
                    )
                # Identical, not close: the report runs after the loss graph
                # is built and may neither touch it nor draw random numbers.
                exact = dict(rtol=0, atol=0)
                torch.testing.assert_close(results[0].loss, results[1].loss, **exact)
                torch.testing.assert_close(gradients[0], gradients[1], **exact)
                torch.testing.assert_close(generators[0], generators[1], **exact)
                self.assertFalse(results[0].sums)
                self.assertTrue(
                    any(
                        name.endswith("/walk_accepted_length")
                        for name in results[1].ratios
                    )
                )
                self.assertTrue(
                    all(not v.requires_grad for v in results[1].sums.values())
                )
                runtime.execution = replace(runtime.execution, chunk_size=1)
                torch.manual_seed(48)
                chunked = runtime(batch, step=0, total_steps=10)
                torch.testing.assert_close(chunked.ratios, results[1].ratios)
                torch.testing.assert_close(chunked.sums, results[1].sums)

    def test_diagnostic_chunks_follow_the_loss_chunk(self):
        """Unset is the protocol's 128 blocks per row; an explicit zero is unsplit."""
        for architecture, target, units in (
            (
                "DFlashDraftModel",
                "specforge.algorithms.objectives.diagnostics.dflash_unary_diagnostics",
                lambda call: call.args[0].shape[1],
            ),
            (
                "DSparkDraftModel",
                "specforge.algorithms.objectives.protocols.dspark.measure",
                lambda call: call.args[1].shape[0],
            ),
        ):
            config, runtime = build_runtime(architecture, options={"num_anchors": 130})
            batch = wide_batch(config)
            for chunk_size, expected in (
                (None, [256, 4]),
                (0, [260]),
                (100, [100, 100, 60]),
            ):
                with self.subTest(architecture=architecture, chunk_size=chunk_size):
                    runtime.execution = replace(
                        runtime.execution, chunk_size=chunk_size
                    )
                    function = resolve_name(target)
                    with patch(target, wraps=function) as measured, torch.no_grad():
                        runtime(batch, step=0, total_steps=10)
                    self.assertEqual(
                        [units(call) for call in measured.call_args_list], expected
                    )

    def test_teacher_metrics_extend_the_capture_contract(self):
        from specforge.algorithms.objectives.registry import resolve_objective

        for architecture in ("DFlashDraftModel", "DFlash2DraftModel"):
            for enabled in (False, True):
                resolved = resolve_objective(
                    architecture, options={"teacher_metrics": enabled}
                )
                self.assertEqual(resolved.requires_teacher, enabled)
                self.assertEqual(
                    "target_last_hidden_states" in resolved.registration.inputs, enabled
                )

    def test_disabled_diagnostics_do_not_project_and_teacher_is_opt_in(self):
        config, runtime = build_runtime("DFlashDraftModel", options={"num_anchors": 4})
        batch = training_batch(config)
        with patch(
            "specforge.algorithms.objectives.diagnostics.collect_block_metrics"
        ) as report:
            runtime(batch, step=0, total_steps=10, collect_detailed_metrics=False)
            report.assert_not_called()
        result = runtime(batch, step=0, total_steps=10)
        self.assertFalse(
            any(name.startswith("dflash/teacher/") for name in result.ratios)
        )

    def test_zero_unit_block_diagnostics(self):
        for architecture, teacher_metrics, weighting in (
            ("DFlashDraftModel", False, None),
            ("DFlashDraftModel", True, {"kind": "dpace"}),
            ("DFlash2DraftModel", True, None),
            ("DFlash2DraftModel", False, {"kind": "dpace"}),
        ):
            with self.subTest(
                architecture=architecture,
                teacher_metrics=teacher_metrics,
                weighting=weighting,
            ):
                config, runtime = build_runtime(
                    architecture,
                    options={"num_anchors": 4, "teacher_metrics": teacher_metrics},
                    weighting=weighting,
                )
                batch = training_batch(config)
                blocks = prepare_blocks(config, batch, num_anchors=4)
                output = runtime.draft_model(
                    blocks.input_ids,
                    batch["hidden_states"],
                    blocks.layer_inputs,
                    output_logits=False,
                )
                selector = getattr(runtime.draft_model, "candidate_selector", None)
                extra = (
                    {"predecessors": blocks.predecessors}
                    if selector is not None
                    else {}
                )
                plan_kwargs = (
                    {"plan": LossPlan((LossTerm(), LossTerm("selector", 1.0)))}
                    if selector is not None
                    else {}
                )
                predictions = runtime.block_predictions(
                    output, blocks, batch, context_inputs=extra, **plan_kwargs
                )
                kwargs = dict(
                    chunk_size=0,
                    top_k=selector.top_k if selector is not None else 16,
                    selector=selector,
                    selector_alpha=0.5 if selector is not None else None,
                    teacher_metrics=teacher_metrics,
                )
                nonempty_ratios, nonempty_sums = collect_block_metrics(
                    runtime, predictions, blocks, **kwargs
                )
                empty_predictions = predictions.select(slice(0, 0))
                empty_blocks = replace(
                    blocks,
                    anchors=blocks.anchors[:, :0],
                    weights=blocks.weights[:, :0],
                    predecessors=blocks.predecessors[:, :0],
                )
                for chunk_size in (0, 4):
                    self.assertEqual(
                        diagnostic_slices(runtime, empty_predictions, chunk_size), []
                    )
                ratios, sums = collect_block_metrics(
                    runtime, empty_predictions, empty_blocks, **kwargs
                )
                self.assertEqual(set(ratios), set(nonempty_ratios))
                self.assertEqual(set(sums), set(nonempty_sums))
                for name, (num, den) in ratios.items():
                    self.assertEqual(num.shape, nonempty_ratios[name][0].shape)
                    self.assertEqual(den.shape, nonempty_ratios[name][1].shape)
                    self.assertTrue(torch.isfinite(num).all())
                    self.assertTrue(torch.isfinite(den).all())
                    if name != "selector_loss_alpha":
                        self.assertEqual(den.sum().item(), 0.0, name)
                        self.assertEqual(num.sum().item(), 0.0, name)
                for name, count in sums.items():
                    self.assertEqual(count.shape, nonempty_sums[name].shape)
                    self.assertEqual(count.sum().item(), 0.0, name)

    def test_dspark_reuses_vocabulary_distance(self):
        class VocabularyOps(TorchDispatchMode):
            sub_count = 0
            argmax_count = 0

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if (
                    args
                    and isinstance(args[0], torch.Tensor)
                    and args[0].shape[-1:] == (8,)
                ):
                    if func is torch.ops.aten.sub.Tensor:
                        self.sub_count += 1
                    elif func is torch.ops.aten.argmax.default:
                        self.argmax_count += 1
                return func(*args, **(kwargs or {}))

        for units in (0, 3):
            for confidence in (False, True):
                for pred_slice in (slice(None), slice(1, None)):
                    with self.subTest(
                        units=units, confidence=confidence, pred_slice=pred_slice
                    ):
                        # Uniform draft vs. one-hot teacher gives L1 = 7/4 and acceptance = 1/8.
                        logits = torch.zeros(units, 3, 8)
                        if pred_slice == slice(1, None):
                            logits[:, 0, 5] = 1.0
                        teacher = torch.full_like(logits, -torch.inf)
                        teacher[..., 0] = 0
                        labels = torch.zeros(units, 3, dtype=torch.long)
                        weights = torch.ones(units, 3)
                        outputs = {"logits": logits}
                        if confidence:
                            outputs["confidence_scores"] = torch.zeros_like(weights)
                        with VocabularyOps() as trace:
                            ratios, ids = dspark_measure(
                                outputs,
                                labels,
                                weights,
                                teacher,
                                weights,
                                pred_slice=pred_slice,
                            )

                        slots = 3 if pred_slice == slice(None) else 2
                        count = slots * units
                        tau_per_unit = sum((1 / 8) ** k for k in range(slots + 1))
                        expected = {
                            "l1_loss": (count * 1.75, count),
                            "tau_probabilistic": (units * tau_per_unit, units),
                        }
                        if confidence:
                            expected["confidence_abs_error"] = (count * 0.375, count)
                        self.assertEqual("confidence_loss" in ratios, confidence)
                        for key, pair in expected.items():
                            torch.testing.assert_close(
                                torch.stack(ratios[key]),
                                torch.tensor(pair, dtype=torch.float32),
                                atol=0,
                                rtol=0,
                            )
                        expected_full_ids = labels.clone()
                        if pred_slice == slice(1, None):
                            expected_full_ids[:, 0] = 5
                        torch.testing.assert_close(
                            torch.stack(ratios["teacher_agreement"]),
                            torch.tensor((count, count), dtype=torch.float32),
                            atol=0,
                            rtol=0,
                        )
                        torch.testing.assert_close(
                            ratios["accuracy_position"][0],
                            torch.full((slots,), float(units)),
                            atol=0,
                            rtol=0,
                        )
                        torch.testing.assert_close(
                            ids["dspark/hard_label"], expected_full_ids, atol=0, rtol=0
                        )
                        self.assertEqual(trace.sub_count, 1)
                        # Exactly 1 argmax over draft logits (reused via pred_slice) + 1 over teacher.
                        self.assertEqual(trace.argmax_count, 2)

    def test_zero_unit_prediction_diagnostics(self):
        for architecture, weighting, prefix, plan, measure_fn, slots in (
            (
                "DSparkDraftModel",
                {"kind": "dpace"},
                True,
                LossPlan((LossTerm(), LossTerm("confidence"))),
                dspark_measure,
                slice(None),
            ),
            (
                "DominoDraftModel",
                None,
                False,
                LossPlan(
                    (
                        LossTerm("base_logits", 0.5, name="base"),
                        LossTerm("logits", 0.5, name="final"),
                    ),
                    joint_groups=((0, 1),),
                ),
                partial(domino_measure, base_weight=0.5),
                slice(1, None),
            ),
        ):
            with self.subTest(architecture=architecture):
                config, runtime = build_runtime(
                    architecture, options={"num_anchors": 4}, weighting=weighting
                )
                batch = training_batch(config)
                blocks = prepare_blocks(
                    config,
                    batch,
                    num_anchors=4,
                    prefix=prefix,
                )
                output = runtime.draft_model(
                    blocks.input_ids,
                    batch["hidden_states"],
                    blocks.layer_inputs,
                    predecessor_ids=blocks.predecessors.flatten(1),
                    output_logits=False,
                )
                predictions = runtime.block_predictions(
                    output,
                    blocks,
                    batch,
                    projection_inputs={"predecessor_ids": blocks.predecessors},
                    plan=plan,
                )
                runtime.execution = replace(runtime.execution, chunk_size=0)
                nonempty_ratios, nonempty_sums = collect_prediction_metrics(
                    runtime, predictions, blocks, measure_fn, chunk_size=0, slots=slots
                )
                empty_ratios, empty_sums = collect_prediction_metrics(
                    runtime,
                    predictions.select(slice(0, 0)),
                    replace(blocks, anchors=blocks.anchors[:, :0]),
                    measure_fn,
                    chunk_size=0,
                    slots=slots,
                )
                self.assertEqual(set(empty_ratios), set(nonempty_ratios))
                self.assertEqual(empty_sums, nonempty_sums)
                for name, (num, den) in empty_ratios.items():
                    self.assertEqual(num.shape, nonempty_ratios[name][0].shape, name)
                    self.assertEqual(den.shape, nonempty_ratios[name][1].shape, name)
                    self.assertTrue(torch.isfinite(num).all(), name)
                    self.assertTrue(torch.isfinite(den).all(), name)
                    self.assertEqual(num.sum().item(), 0.0, name)
                    self.assertEqual(den.sum().item(), 0.0, name)
                reduce_kwargs = dict(
                    device=torch.device("cpu"), process_group=None, reduce=False
                )
                self.assertEqual(
                    set(_reduce_ratio_metrics(empty_ratios, **reduce_kwargs)),
                    set(_reduce_ratio_metrics(nonempty_ratios, **reduce_kwargs)),
                )


if __name__ == "__main__":
    unittest.main()
