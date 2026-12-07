"""Frozen teacher supervision need not be recomputed by chunk checkpointing."""

import unittest
from unittest.mock import patch

import torch

from specforge.algorithms.objectives.execution_options import LossExecution
from tests.test_algorithms.test_objective_contracts import build_runtime
from tests.test_algorithms.test_objectives import training_batch


class TeacherCheckpointTest(unittest.TestCase):
    def run_dspark(self, checkpoint, *, device=None, dtype=None, force_fallback=False):
        is_cuda = device is not None and torch.device(device).type == "cuda"
        _, runtime = build_runtime(
            "DSparkDraftModel", dtype=dtype, options={"num_anchors": 3}
        )
        runtime.execution = LossExecution(chunk_size=1, checkpoint=checkpoint)
        if device is not None:
            runtime.draft_model.to(device=device, dtype=dtype)
            runtime.target_head.to(device=device, dtype=dtype)
        if force_fallback:
            runtime.target_head.register_forward_hook(lambda *_args: None)
        torch.manual_seed(0)
        batch = training_batch(runtime.draft_model.config.draft, device=device)
        if dtype is not None:
            batch = {
                key: value.to(dtype=dtype) if value.is_floating_point() else value
                for key, value in batch.items()
            }
        with patch.object(
            runtime.target_head, "forward", wraps=runtime.target_head.forward
        ) as teacher_calls:
            torch.manual_seed(19)
            result = runtime(
                batch,
                step=1,
                total_steps=10,
                collect_detailed_metrics=False,
            )
            result.loss.backward()
        if is_cuda:
            torch.cuda.synchronize(device)
        state = (
            torch.random.get_rng_state(),
            torch.cuda.get_rng_state(device) if is_cuda else None,
        )
        actual = (result.loss.detach(), result.denominator, result.ratios)
        gradients = {
            name: parameter.grad.detach().clone()
            for name, parameter in runtime.named_parameters()
            if parameter.grad is not None
        }
        return actual, gradients, teacher_calls.call_count, state

    def test_frozen_teacher_is_not_replayed(self):
        expected, expected_gradients, _, expected_state = self.run_dspark(False)
        actual, actual_gradients, teacher_calls, actual_state = self.run_dspark(True)
        # Three unit chunks must project the frozen teacher once each, not twice.
        self.assertEqual(teacher_calls, 3)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(actual_gradients.keys(), expected_gradients.keys())
        for name in actual_gradients:
            torch.testing.assert_close(actual_gradients[name], expected_gradients[name])
        for actual_rng, expected_rng in zip(actual_state, expected_state, strict=True):
            if actual_rng is None or expected_rng is None:
                self.assertIs(actual_rng, expected_rng)
            else:
                self.assertTrue(torch.equal(actual_rng, expected_rng))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_bf16_fused_dspark_matches_the_replay_fallback(self):
        expected_values, expected_gradients, expected_calls, expected_state = (
            self.run_dspark(
                True,
                device="cuda",
                dtype=torch.bfloat16,
                force_fallback=True,
            )
        )
        actual_values, actual_gradients, actual_calls, actual_state = self.run_dspark(
            True, device="cuda", dtype=torch.bfloat16
        )
        self.assertEqual(expected_calls, 6)
        self.assertEqual(actual_calls, 3)
        torch.testing.assert_close(actual_values, expected_values, rtol=5e-4, atol=3e-5)
        self.assertEqual(actual_gradients.keys(), expected_gradients.keys())
        for name in actual_gradients:
            torch.testing.assert_close(
                actual_gradients[name],
                expected_gradients[name],
                rtol=5e-4,
                atol=3e-5,
            )
        for actual_rng, expected_rng in zip(actual_state, expected_state, strict=True):
            self.assertTrue(torch.equal(actual_rng, expected_rng))

    def test_vocabulary_mapping_and_compact_teacher_keep_their_fallbacks(self):
        from torch import nn

        from specforge.algorithms.objectives.execution import execute_batch
        from specforge.algorithms.objectives.losses import PositionWeighting, TokenLoss
        from specforge.algorithms.objectives.predictions import (
            PredictionBatch,
            Predictions,
            Teacher,
        )
        from specforge.algorithms.objectives.projection import Projection

        torch.manual_seed(23)
        hidden = torch.randn(4, 2, 5, requires_grad=True)
        captured = torch.randn(4, 2, 5)
        draft = nn.Linear(5, 3, bias=False)
        teacher = nn.Linear(5, 7, bias=False)
        vocab_mask = torch.tensor([False, True, False, True, False, False, True])
        predictions = Predictions(
            hidden=hidden,
            projection=Projection(lambda value: {"logits": draft(value)}),
            mask=torch.ones(4, 2),
            positions=torch.arange(2).expand(4, 2),
            labels=torch.randint(7, (4, 2)),
            teacher=Teacher(captured, teacher),
            default_loss=TokenLoss("ce_l1"),
            vocab_mask=vocab_mask,
            draft_to_target=torch.tensor([1, 2, 3]),
        )

        def run(checkpoint, teacher_chunk_size):
            with patch.object(teacher, "forward", wraps=teacher.forward) as calls:
                result = execute_batch(
                    PredictionBatch((predictions,)),
                    None,
                    PositionWeighting(),
                    training=True,
                    execution=LossExecution(
                        chunk_size=2,
                        checkpoint=checkpoint,
                        teacher_chunk_size=teacher_chunk_size,
                    ),
                )
                gradients = torch.autograd.grad(result.loss, (hidden, draft.weight))
            return (
                (result.loss.detach(), result.denominator, result.ratios),
                gradients,
                calls.call_count,
            )

        for compact in (None, 3):
            with self.subTest(teacher_chunk_size=compact):
                expected, expected_gradients, _ = run(False, compact)
                actual, actual_gradients, calls = run(True, compact)
                self.assertEqual(calls, 0 if compact else 4)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(actual_gradients, expected_gradients)

    def test_unused_teacher_is_not_newly_projected(self):
        from torch import nn

        from specforge.algorithms.objectives.execution import execute_batch
        from specforge.algorithms.objectives.losses import PositionWeighting, TokenLoss
        from specforge.algorithms.objectives.predictions import (
            PredictionBatch,
            Predictions,
            Teacher,
        )
        from specforge.algorithms.objectives.projection import Projection

        hidden = torch.randn(4, 2, 5, requires_grad=True)
        draft = nn.Linear(5, 3, bias=False)
        teacher = nn.Linear(5, 3, bias=False)
        predictions = Predictions(
            hidden=hidden,
            projection=Projection(lambda value: {"logits": draft(value)}),
            mask=torch.ones(4, 2),
            positions=torch.arange(2).expand(4, 2),
            labels=torch.randint(3, (4, 2)),
            teacher=Teacher(torch.randn(4, 2, 5), teacher),
        )
        for checkpoint in (False, True):
            with (
                self.subTest(checkpoint=checkpoint),
                patch.object(teacher, "forward", wraps=teacher.forward) as calls,
            ):
                loss = execute_batch(
                    PredictionBatch((predictions,)),
                    TokenLoss("ce"),
                    PositionWeighting(),
                    training=True,
                    execution=LossExecution(chunk_size=2, checkpoint=checkpoint),
                ).loss
                loss.backward()
            self.assertEqual(calls.call_count, 0)
        self.assertIsNone(teacher.weight.grad)


if __name__ == "__main__":
    unittest.main()
