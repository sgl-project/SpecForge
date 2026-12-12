"""Rollout diagnostics are free, chunk invariant and absent on non-logging steps."""

import unittest
import warnings
from dataclasses import replace
from itertools import islice
from unittest.mock import patch

import torch

from specforge.algorithms.objectives.losses import PositionWeighting
from specforge.runtime.contracts import TrainBatch
from specforge.training.contracts import StepContext
from specforge.training.frame import run_window
from tests.test_algorithms.test_block_diagnostics import rng_states
from tests.test_algorithms.test_metric_goldens import (
    ROLLOUT_CASES,
    ROLLOUT_DEPTHS,
    STEP,
    TOTAL_STEPS,
    NullBackend,
    RolloutCase,
    evaluation_batches,
    prepared_rollout,
)
from tests.test_runtime._fixtures import build_runner


def run(runtime, tensors, *, detailed=True):
    # P-EAGLE samples its positions: every run draws the same ones.
    torch.manual_seed(48)
    return runtime(
        tensors, step=STEP, total_steps=TOTAL_STEPS, collect_detailed_metrics=detailed
    )


def ratio(result, name):
    numerator, denominator = result.ratios[name]
    return (numerator / denominator).item()


def step_metrics(runtime, batches, *, accumulation):
    """What each optimizer step reports over windows of ``accumulation`` batches."""
    runner = build_runner(runtime, NullBackend())
    ctx = StepContext(
        global_step=STEP, total_steps=TOTAL_STEPS, accumulation_steps=accumulation
    )
    stream = (
        TrainBatch(sample_ids=["a"], strategy=runner.spec.name, tensors=tensors)
        for tensors in batches
    )
    torch.manual_seed(11)
    return [
        run_window(runner, islice(stream, accumulation), ctx).materialize()
        for _ in range(len(batches) // accumulation)
    ]


class RolloutDiagnosticsTest(unittest.TestCase):
    def test_diagnostics_preserve_loss_gradients_and_rng(self):
        for case in ROLLOUT_CASES:
            with self.subTest(case=case.name):
                runtime, tensors = prepared_rollout(case)
                device = next(runtime.parameters()).device
                results, gradients, generators = [], [], []
                for detailed in (False, True):
                    runtime.zero_grad(set_to_none=True)
                    result = run(runtime, tensors, detailed=detailed)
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
                detailed = set(results[1].ratios) - set(results[0].ratios)
                self.assertTrue(detailed)
                self.assertTrue(
                    all(
                        not value.requires_grad
                        for pair in results[1].ratios.values()
                        for value in pair
                    )
                )
                # what both steps report is the same
                torch.testing.assert_close(
                    {name: results[1].ratios[name] for name in results[0].ratios},
                    results[0].ratios,
                    **exact,
                )

    def test_diagnostics_do_not_depend_on_how_the_loss_executes(self):
        for case in ROLLOUT_CASES:
            runtime, tensors = prepared_rollout(case)
            reference = run(runtime, tensors).ratios
            execution = runtime.execution
            for options in (
                dict(chunk_size=5, checkpoint=False),
                # Exercise actual EAGLE3 chunking (its unit count is B * length).
                dict(chunk_size=1, checkpoint=False),
                dict(trim=True),
                # the teacher projected in vocabulary tiles, never whole
                dict(teacher_chunk_size=24),
            ):
                with self.subTest(case=case.name, options=options):
                    runtime.execution = replace(execution, **options)
                    with warnings.catch_warnings():
                        # LK-lambda reads the whole set and declines to chunk
                        warnings.simplefilter("ignore", RuntimeWarning)
                        actual = run(runtime, tensors).ratios
                    torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-6)

    def test_non_logging_step_does_not_project_a_second_time(self):
        for case in ROLLOUT_CASES:
            with self.subTest(case=case.name):
                runtime, tensors = prepared_rollout(case)
                model = runtime.draft_model
                sets = ROLLOUT_DEPTHS if case.kind == "eagle3" else 1
                for detailed, projections in (
                    (False, sets),
                    # Both objectives share their detailed counts with the loss.
                    (True, sets),
                ):
                    with (
                        patch.object(model, "project", wraps=model.project) as project,
                        patch.object(model, "forward", wraps=model.forward) as forward,
                    ):
                        run(runtime, tensors, detailed=detailed)
                    self.assertEqual(project.call_count, projections)
                    # the diagnostics never run the draft again
                    self.assertEqual(forward.call_count, sets)

    def test_eagle3_inline_acceptance_matches_deferred_diagnostics(self):
        from specforge.algorithms.objectives.protocols.eagle3 import depth_acceptance

        for case in ROLLOUT_CASES:
            if case.kind != "eagle3":
                continue
            with self.subTest(case=case.name):
                runtime, tensors = prepared_rollout(case)
                deferred = []
                list(runtime.objective.rollout(runtime, tensors, deferred))
                expected, _ = depth_acceptance(runtime, deferred)
                actual = run(runtime, tensors).ratios
                torch.testing.assert_close(
                    {name: actual[name] for name in expected},
                    expected,
                    rtol=1e-5,
                    atol=1e-6,
                )

    def test_inline_acceptance_runs_only_without_actual_loss_chunking(self):
        for case in ROLLOUT_CASES:
            if case.kind != "eagle3":
                continue
            with self.subTest(case=case.name):
                runtime, tensors = prepared_rollout(case)
                ids = tensors["input_ids"]
                length = ids.shape[1] - (
                    runtime.objective.ttt_length
                    if runtime.attention_backend == "usp"
                    else 0
                )
                units = ids.shape[0] * length
                for chunk_size, deferred in ((2, True), (units, False)):
                    runtime.execution = replace(
                        runtime.execution, chunk_size=chunk_size
                    )
                    prepared = runtime.objective(
                        runtime, tensors, collect_detailed_metrics=True
                    )
                    first = next(iter(prepared.predictions))
                    self.assertEqual(first.compute is None, deferred)
                    self.assertEqual(prepared.diagnostics is not None, deferred)

    def test_eagle3_usp_acceptance_uses_full_sequence_counts(self):
        from types import SimpleNamespace

        from specforge.algorithms.objectives.base import ObjectiveResult
        from specforge.algorithms.objectives.diagnostics import measure_predictions
        from specforge.algorithms.objectives.execution_options import LossExecution
        from specforge.algorithms.objectives.predictions import Predictions, Teacher
        from specforge.algorithms.objectives.projection import Projection
        from specforge.algorithms.objectives.reductions import PlanResult
        from specforge.algorithms.objectives.protocols.eagle3 import (
            depth_acceptance,
            depth_metrics,
        )
        from specforge.algorithms.metrics.rollout import expected_acceptance
        from specforge.training.sequence_parallel import SequenceParallel

        class TwoRanks:
            def size(self):
                return 2

        sequence_group = TwoRanks()
        groups = SequenceParallel("ring", "ulysses", sequence_group)
        runtime = SimpleNamespace(
            attention_backend="usp",
            sequence_parallel=groups,
            execution=LossExecution(),
            weighting=PositionWeighting(kind="uniform"),
            loss_configuration=SimpleNamespace(
                terms={"token": SimpleNamespace(loss=SimpleNamespace(kind="soft_ce"))}
            ),
        )
        # Target token 3 is outside the draft vocabulary. It is supervised in
        # the raw mask but excluded from both measured sums, as in the loss.
        shards = [
            {
                "mask": [1, 1, 1, 0],
                "draft": [
                    [0.50, 0.25, 0.25],
                    [0.30, 0.30, 0.40],
                    [0.25, 0.15, 0.60],
                    [0.20, 0.30, 0.50],
                ],
                "teacher": [
                    [0.60, 0.20, 0.10, 0.10],
                    [0.10, 0.10, 0.10, 0.70],
                    [0.40, 0.30, 0.20, 0.10],
                    [0.20, 0.30, 0.40, 0.10],
                ],
                # 0.8 + 0.6 over two eligible positions, without the helper.
                "accepted": 1.4,
                "supervised": 2.0,
            },
            {
                "mask": [1, 0],
                "draft": [[0.20, 0.30, 0.50], [0.30, 0.30, 0.40]],
                "teacher": [[0.05, 0.05, 0.10, 0.80], [0.30, 0.40, 0.20, 0.10]],
                "accepted": 0.0,
                "supervised": 0.0,
            },
        ]
        vocab_mask = torch.tensor([True, True, True, False])
        for shard in shards:
            mask = torch.tensor(shard["mask"], dtype=torch.float32)[:, None]
            shard["denominator"] = torch.tensor(8.0)
            predictions = Predictions(
                hidden=torch.tensor(shard["draft"]).log()[:, None],
                projection=Projection(lambda hidden: {"logits": hidden}),
                mask=mask,
                positions=torch.zeros_like(mask, dtype=torch.long),
                labels=torch.zeros_like(mask, dtype=torch.long),
                teacher=Teacher(torch.tensor(shard["teacher"]).log()[:, None]),
                vocab_mask=vocab_mask,
                requires=frozenset({"teacher_logits"}),
                denominator=shard["denominator"],
                reduce_statistics=groups.reduce_statistics,
            )
            measured = measure_predictions(runtime, predictions, expected_acceptance)
            torch.testing.assert_close(
                measured["accepted"], torch.tensor(shard["accepted"])
            )
            torch.testing.assert_close(
                measured["supervised"], torch.tensor(shard["supervised"])
            )
            shard.update(predictions=predictions, measured=measured)
            shard["stack"] = torch.stack(
                (
                    torch.tensor(shard["accepted"]),
                    torch.tensor(shard["supervised"]),
                    torch.tensor(shard["supervised"]),
                )
            )

        ratio_names = {
            "acceptance_rate",
            "expected_acceptance",
            "acceptance_rate_0",
            "expected_acceptance_0",
        }
        # Independent full-sequence reference: (0.8 + 0.6) / (1 + 1).
        expected_pair = (torch.tensor(5.6), torch.tensor(8.0))
        for path in ("inline", "deferred"):
            with self.subTest(path=path):
                collectives = []

                def all_reduce(values, group=None):
                    rank = len(collectives)
                    self.assertLess(rank, 2)
                    self.assertIs(group, sequence_group)
                    self.assertEqual(values.shape, (3,))
                    self.assertEqual(values.dtype, torch.float32)
                    self.assertEqual(values.device.type, "cpu")
                    torch.testing.assert_close(values, shards[rank]["stack"])
                    collectives.append(values.detach().clone())
                    values.add_(shards[1 - rank]["stack"])

                pairs = []
                with patch(
                    "specforge.training.sequence_parallel.dist.all_reduce",
                    side_effect=all_reduce,
                ):
                    for shard in shards:
                        if path == "inline":
                            result = PlanResult(
                                terms=(
                                    ObjectiveResult(
                                        torch.tensor(0.0), shard["denominator"]
                                    ),
                                ),
                                coefficients=(1.0,),
                                shared_reduction=True,
                                ratios={},
                                partials=shard["measured"],
                            )
                            reported = depth_metrics(runtime, [result])
                        else:
                            reported, _ = depth_acceptance(
                                runtime, [lambda shard=shard: shard["predictions"]]
                            )
                        self.assertEqual(
                            ratio_names,
                            {
                                name
                                for name in reported
                                if name.startswith(
                                    ("acceptance_rate", "expected_acceptance")
                                )
                            },
                        )
                        for name in ratio_names:
                            torch.testing.assert_close(
                                reported[name], expected_pair, rtol=1e-6, atol=1e-6
                            )
                        pairs.append(reported["expected_acceptance"])
                self.assertEqual(len(collectives), 2)
                # The outer runner sums corresponding pairs over SP ranks.
                numerator = sum(pair[0] for pair in pairs)
                denominator = sum(pair[1] for pair in pairs)
                torch.testing.assert_close(
                    numerator / denominator, torch.tensor(0.7), rtol=1e-6, atol=1e-6
                )

    def test_peagle_counts_reuse_existing_accuracy(self):
        from specforge.algorithms.objectives.protocols.peagle import depth_counts

        case = RolloutCase("peagle", "peagle")
        runtime, tensors = prepared_rollout(case)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(48)
            prepared = runtime.objective(
                runtime,
                tensors,
                step=STEP,
                total_steps=TOTAL_STEPS,
                collect_detailed_metrics=True,
            )
        prediction = next(iter(prepared.predictions))
        expected, _ = depth_counts(runtime, prediction, ROLLOUT_DEPTHS)
        with patch.object(
            runtime.target_head,
            "forward",
            wraps=runtime.target_head.forward,
        ) as teacher_projection:
            result = run(runtime, tensors)
        self.assertEqual(teacher_projection.call_count, 1)
        torch.testing.assert_close(
            {name: result.ratios[name] for name in expected},
            expected,
            rtol=0,
            atol=0,
        )

    def test_depth_losses_do_not_carry_the_depth_weight(self):
        runtime, tensors = prepared_rollout(RolloutCase("eagle3", "eagle3"))
        reported = {}
        for weighting in (
            PositionWeighting(kind="geometric", factor=0.8),
            PositionWeighting(kind="geometric", factor=0.3),
            PositionWeighting(kind="exponential", gamma=2.0),
            PositionWeighting(kind="uniform"),
        ):
            runtime.weighting = weighting
            result = run(runtime, tensors, detailed=False)
            losses = [ratio(result, f"ploss_{depth}") for depth in range(3)]
            weights = weighting(torch.ones(3), torch.arange(3))
            reported[weighting] = losses
            # the weighted depths add up to the objective, under its own name
            self.assertAlmostEqual(
                ratio(result, "kl_loss"), result.loss.item(), places=5
            )
            self.assertAlmostEqual(
                (torch.tensor(losses) * weights).sum().item(),
                result.loss.item(),
                places=5,
            )
            for depth in range(3):
                self.assertEqual(
                    result.ratios[f"kl_loss_{depth}"], result.ratios[f"ploss_{depth}"]
                )
        first, *others = reported.values()
        for losses in others:
            for actual, expected in zip(losses, first):
                self.assertAlmostEqual(actual, expected, places=5)
        # a depth the weighting zeroes has no loss to report
        runtime.weighting = PositionWeighting(kind="geometric", factor=0.0)
        result = run(runtime, tensors, detailed=False)
        self.assertAlmostEqual(ratio(result, "ploss_0"), first[0], places=5)
        for depth in (1, 2):
            numerator, denominator = result.ratios[f"ploss_{depth}"]
            self.assertEqual((numerator.item(), denominator.item()), (0, 0))

    def test_micro_batches_combine_as_the_wrappers_combined_ranks(self):
        """The trainer sums a window as it sums ranks, so a window shows the rule.

        The wrappers weighted a rank's depth means by its loss token count,
        rows times rollout length, and averaged its P-EAGLE counts.
        """
        for case in ROLLOUT_CASES:
            with self.subTest(case=case.name):
                runtime, tensors = prepared_rollout(case)
                batches = evaluation_batches(tensors)
                separate = step_metrics(runtime, batches, accumulation=1)
                (combined,) = step_metrics(runtime, batches, accumulation=2)
                if case.kind == "eagle3":
                    weights = [batch["input_ids"].numel() for batch in batches]
                    names = [
                        name
                        for name in combined
                        if name not in ("loss", "acc") and not name.startswith("acc_")
                    ]
                    # depth losses under two names, acceptance under two, totals
                    self.assertEqual(len(names), 4 * ROLLOUT_DEPTHS + 3)
                else:
                    weights = [1, 1]
                    names = [name for name in combined if name.startswith("position_")]
                    self.assertEqual(len(names), 2 * ROLLOUT_DEPTHS)
                for name in names:
                    expected = sum(
                        weight * step[name] for weight, step in zip(weights, separate)
                    ) / sum(weights)
                    self.assertAlmostEqual(
                        combined[name], expected, delta=1e-6 + 1e-5 * expected, msg=name
                    )

    def test_chain_weighting_reports_no_depth_losses(self):
        """D-PACE weights whole chains: its loss is not a sum of depth means."""
        runtime, tensors = prepared_rollout(RolloutCase("eagle3", "eagle3"))
        runtime.weighting = PositionWeighting(kind="dpace", alpha=0.5)
        result = run(runtime, tensors)
        self.assertTrue(torch.isfinite(result.loss))
        self.assertFalse(
            [name for name in result.ratios if name.startswith(("ploss", "kl_loss"))]
        )
        self.assertIn("acceptance_rate_2", result.ratios)
        self.assertIn("acc_2", result.ratios)

    def test_only_the_objective_that_reports_them_measures_in_evaluation(self):
        from specforge.algorithms.objectives import objective_registrations

        measured = {
            name
            for name, entry in objective_registrations().items()
            if entry.training.evaluation_diagnostics
        }
        self.assertEqual(measured, {"eagle3"})


if __name__ == "__main__":
    unittest.main()
