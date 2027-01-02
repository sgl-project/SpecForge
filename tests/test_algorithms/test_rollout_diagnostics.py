"""Rollout diagnostics are free, chunk invariant and absent on non-logging steps."""

import unittest
import warnings
from dataclasses import replace
from itertools import islice
from unittest.mock import patch

import torch

from specforge.algorithms.metrics.rollout import expected_acceptance
from specforge.algorithms.objectives import teacher
from specforge.algorithms.objectives.execution import evaluate_chunks
from specforge.algorithms.objectives.implementations.registry import GroupResult
from specforge.algorithms.objectives.losses import PositionWeighting, TokenLoss
from specforge.algorithms.objectives.predictions import Predictions, Teacher
from specforge.algorithms.objectives.projection import Projection
from specforge.algorithms.objectives.protocols.eagle3 import depth_metrics
from specforge.runtime.contracts import TrainBatch
from specforge.training.contracts import StepContext
from specforge.training.frame import run_window
from specforge.training.sequence_parallel import SequenceParallel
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
                # Identical, not close: diagnostics may neither change the loss
                # graph nor draw random numbers.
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

    def test_rollout_metrics_reuse_loss_projections(self):
        for case in ROLLOUT_CASES:
            with self.subTest(case=case.name):
                runtime, tensors = prepared_rollout(case)
                model = runtime.draft_model
                sets = ROLLOUT_DEPTHS if case.kind == "eagle3" else 1
                head = runtime.target_head
                for detailed in (False, True):
                    with (
                        patch.object(head, "forward", wraps=head.forward) as target,
                        patch.object(model, "project", wraps=model.project) as project,
                        patch.object(model, "forward", wraps=model.forward) as forward,
                    ):
                        run(runtime, tensors, detailed=detailed)
                    self.assertEqual(project.call_count, sets)
                    self.assertEqual(target.call_count, sets)
                    # the diagnostics never run the draft again
                    self.assertEqual(forward.call_count, sets)

    def test_chunk_projections_and_checkpoint_replay(self):
        # 32 units split into four chunks per depth. Only contextual LK-TV
        # needs a separate pass for the vocabulary-eligible supervised count.
        for token, tile, checkpoint in (
            (None, None, False),
            (None, None, True),
            (None, 24, True),
            ("lk_tv", None, False),
            ("lk_lambda", None, True),
        ):
            with self.subTest(token=token, tile=tile, checkpoint=checkpoint):
                runtime, tensors = prepared_rollout(
                    RolloutCase("eagle3", "eagle3", token)
                )
                runtime.execution = replace(
                    runtime.execution,
                    chunk_size=8,
                    checkpoint=checkpoint,
                    teacher_chunk_size=tile,
                )
                model, head = runtime.draft_model, runtime.target_head
                chunks = ROLLOUT_DEPTHS * (1 if token == "lk_lambda" else 4)
                with (
                    patch.object(model, "forward", wraps=model.forward) as forward,
                    patch.object(model, "project", wraps=model.project) as project,
                    patch.object(head, "forward", wraps=head.forward) as target,
                    patch.object(
                        teacher,
                        "tiled_logsumexp_argmax",
                        wraps=teacher.tiled_logsumexp_argmax,
                    ) as tiled,
                    warnings.catch_warnings(),
                ):
                    warnings.filterwarnings("ignore", "Loss chunking is disabled")
                    result = run(runtime, tensors)
                    projections = tiled if tile else target
                    self.assertEqual(forward.call_count, ROLLOUT_DEPTHS)
                    self.assertEqual(project.call_count, chunks)
                    before = projections.call_count
                    self.assertEqual(before, chunks * (2 if token == "lk_tv" else 1))
                    result.loss.backward()
                    replay = chunks if checkpoint and token != "lk_lambda" else 0
                    self.assertEqual(project.call_count - chunks, replay)
                    self.assertEqual(projections.call_count - before, replay)
                    self.assertEqual((target if tile else tiled).call_count, 0)

    def test_argmax_only_loss_projects_on_demand_for_acceptance(self):
        runtime, tensors = prepared_rollout(RolloutCase("eagle3", "eagle3"))
        model = runtime.draft_model

        def argmax_only(request, group, **kwargs):
            return GroupResult(
                {0: request.teacher.new_zeros(())}, {"logits": request.labels}
            )

        with (
            patch(
                "specforge.algorithms.objectives.computation.compute_loss", argmax_only
            ),
            patch.object(model, "project", wraps=model.project) as project,
        ):
            run(runtime, tensors, detailed=False)
            project.assert_not_called()
            result = run(runtime, tensors)
            self.assertEqual(project.call_count, ROLLOUT_DEPTHS)
            self.assertGreater(ratio(result, "expected_acceptance"), 0)

    def test_usp_reduces_each_set_before_normalizing_acceptance(self):
        runtime, _ = prepared_rollout(RolloutCase("eagle3", "eagle3"))
        group = object()
        runtime.sequence_parallel = SequenceParallel(object(), object(), group)

        # A uniform draft keeps 0.5 + 0.2 of the teacher distribution.
        # The second shard has only prompt tokens or an out-of-vocabulary top token.
        def evaluate(probabilities, supervised):
            predictions = Predictions(
                hidden=torch.zeros(2, 1, 2, requires_grad=True),
                projection=Projection(lambda hidden: {"logits": hidden}),
                mask=torch.full((2, 1), supervised),
                positions=torch.zeros(2, 1, dtype=torch.long),
                teacher=Teacher(torch.tensor(probabilities).log().expand(2, 1, 3)),
                vocab_mask=torch.tensor([True, True, False]),
                denominator=torch.tensor(8.0),
                chunk_metric=expected_acceptance,
            )
            return evaluate_chunks(
                predictions, TokenLoss("soft_ce"), runtime.weighting, 1
            )

        full = torch.tensor([1.4, 2.0, 2.0])
        empty = torch.zeros(3)
        with patch("torch.distributed.all_reduce") as reduce:
            active = evaluate([0.6, 0.2, 0.2], True)
            prompt = evaluate([0.6, 0.2, 0.2], False)
            oov = evaluate([0.1, 0.1, 0.8], True)
            self.assertFalse(active.partials["accepted"].requires_grad)
            runtime.attention_backend = "eager"
            depth_metrics(runtime, [active])
            reduce.assert_not_called()
            runtime.attention_backend = "usp"
            for results, local in (
                ([active, oov], [full, empty]),
                ([prompt, active], [empty, full]),
            ):
                calls = []
                remote = iter(reversed(local))

                def all_reduce(values, *, group):
                    calls.append((values.clone(), group))
                    values.add_(next(remote))

                reduce.side_effect = all_reduce
                ratios = depth_metrics(runtime, results)
                self.assertEqual([g for _, g in calls], [group, group])
                torch.testing.assert_close([v for v, _ in calls], local)
                for key in ("acceptance_rate", "expected_acceptance"):
                    for suffix, denominator in (("_0", 8), ("_1", 8), ("", 16)):
                        n, d = ratios[key + suffix]
                        self.assertEqual(d.item(), denominator)
                        self.assertAlmostEqual((n / d).item(), 0.7)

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
        quiet = run(runtime, tensors, detailed=False)
        self.assertNotIn("acceptance_rate", quiet.ratios)
        torch.testing.assert_close(result.loss, quiet.loss)

    def test_only_the_objective_that_reports_them_measures_in_evaluation(self):
        from specforge.algorithms.objectives import objective_registrations

        measured = {
            name
            for name, entry in objective_registrations().items()
            if entry.training.evaluation_diagnostics
        }
        self.assertEqual(measured, {"eagle3", "eagle4_candidates"})


if __name__ == "__main__":
    unittest.main()
