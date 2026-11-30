"""D-PAL uses distribution overlap for credit and recorded tokens for CE."""

import unittest

import torch

from specforge.algorithms.objectives import resolve_objective
from specforge.algorithms.objectives.execution import execute_batch
from specforge.algorithms.objectives.execution_options import LossExecution
from specforge.algorithms.objectives.losses import PositionWeighting, TokenLoss
from specforge.algorithms.objectives.predictions import (
    PredictionBatch,
    Predictions,
    Teacher,
)
from specforge.algorithms.objectives.projection import Projection
from tests.test_algorithms.test_objective_contracts import build_runtime
from tests.test_algorithms.test_objectives import training_batch


class DPALTest(unittest.TestCase):
    def test_actor_gradient_and_sequence_denominator(self):
        torch.manual_seed(7)
        logits = torch.randn(4, 3, 5, requires_grad=True)
        teacher = torch.randn_like(logits)
        labels = torch.randint(5, (4, 3))
        mask = torch.tensor([[1, 0, 1], [1, 1, 0], [0, 1, 1], [0, 0, 0]])
        sequence = torch.tensor([0, 0, 1, 2])
        prediction = Predictions(
            hidden=logits,
            projection=Projection(lambda x: {"logits": x}),
            teacher=Teacher(teacher),
            labels=labels,
            mask=mask,
            positions=torch.arange(3).expand_as(labels),
            chain_ids=torch.arange(4)[:, None].expand_as(labels),
            sequence_ids=sequence[:, None].expand_as(labels),
        )
        p, q = teacher.softmax(-1), logits.softmax(-1)
        overlap = torch.minimum(p, q).sum(-1)
        weights = torch.zeros_like(overlap)
        for i, row in enumerate(mask):
            prefix = 1
            for j in range(len(row)):
                if row[j]:
                    prefix *= 0.3 + 0.7 * overlap[i, j].detach().item()
                    weights[i, : j + 1] += prefix * row[: j + 1]
        weights[:2] /= 2  # sequence 0 has two valid anchors
        ce = -q.log().gather(-1, labels[..., None]).squeeze(-1)
        for loss, actor in (
            (TokenLoss("kl"), (p * (p.log() - q.log())).sum(-1)),
            (TokenLoss("neg_log_overlap"), -overlap.log()),
            (TokenLoss("renyi_half"), -2 * (p * q).sqrt().sum(-1).log()),
            (
                TokenLoss("ce_l1", {"ce_weight": 0.1, "l1_weight": 0.45}),
                0.1 * ce + 0.45 * (p - q).abs().sum(-1),
            ),
        ):
            reference = (actor * weights).sum() / 2
            (grad,) = torch.autograd.grad(reference, logits, retain_graph=True)
            for size in (0, 1):
                with self.subTest(kind=loss.kind, chunk=size):
                    actual = execute_batch(
                        PredictionBatch([prediction]),
                        loss,
                        PositionWeighting("dpal"),
                        training=False,
                        execution=LossExecution(chunk_size=size),
                    )
                    torch.testing.assert_close(actual.denominator, torch.tensor(2.0))
                    torch.testing.assert_close(actual.loss, reference)
                    torch.testing.assert_close(
                        torch.autograd.grad(actual.loss, logits)[0], grad
                    )

    def test_extreme_distributions(self):
        logits = torch.tensor([[1000.0, -1000.0]], requires_grad=True)
        teacher = torch.tensor([[-float("inf"), 0.0]])
        labels = torch.tensor([1])
        for kind in ("kl", "neg_log_overlap", "renyi_half"):
            loss = TokenLoss(kind)(logits, labels, teacher=teacher)
            torch.testing.assert_close(loss, torch.tensor([2000.0]))
            torch.testing.assert_close(
                torch.autograd.grad(loss.sum(), logits)[0], torch.tensor([[1.0, -1.0]])
            )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_fused_distribution_losses_match_eager(self):
        from specforge.losses.fused import (
            fused_kl_div_loss,
            fused_neg_log_overlap_loss,
            fused_renyi_half_loss,
            kl_div_loss,
            neg_log_overlap_loss,
            renyi_half_loss,
        )

        torch.manual_seed(11)
        # V > MAX_FUSED_SIZE (131072) exercises multi-tile online rescaling and tail masking.
        normal_logits = torch.randn(1, 2, 135000, device="cuda")
        normal_teacher = torch.randn_like(normal_logits)
        extreme_logits = torch.tensor(
            [[[1000.0, -1000.0]]], device="cuda", dtype=torch.float32
        )
        extreme_teacher = torch.tensor(
            [[[-float("inf"), 0.0]]], device="cuda", dtype=torch.float32
        )
        zero_mass_logits = torch.randn(1, 2, 135000, device="cuda")
        zero_mass_teacher = torch.full_like(zero_mass_logits, -float("inf"))
        zero_mass_teacher[..., -1] = 0

        for name, eager_fn, fused_fn, x, y in (
            (
                "kl_zero_mass",
                kl_div_loss,
                fused_kl_div_loss,
                zero_mass_logits,
                zero_mass_teacher,
            ),
            (
                "renyi_normal",
                renyi_half_loss,
                fused_renyi_half_loss,
                normal_logits,
                normal_teacher,
            ),
            (
                "renyi_zero_mass",
                renyi_half_loss,
                fused_renyi_half_loss,
                zero_mass_logits,
                zero_mass_teacher,
            ),
            (
                "renyi_extreme",
                renyi_half_loss,
                fused_renyi_half_loss,
                extreme_logits,
                extreme_teacher,
            ),
            (
                "nlo_normal",
                neg_log_overlap_loss,
                fused_neg_log_overlap_loss,
                normal_logits,
                normal_teacher,
            ),
            (
                "nlo_zero_mass",
                neg_log_overlap_loss,
                fused_neg_log_overlap_loss,
                zero_mass_logits,
                zero_mass_teacher,
            ),
            (
                "nlo_extreme",
                neg_log_overlap_loss,
                fused_neg_log_overlap_loss,
                extreme_logits,
                extreme_teacher,
            ),
        ):
            with self.subTest(case=name):
                x_ref = x.clone().requires_grad_(True)
                x_act = x.clone().requires_grad_(True)
                reference = eager_fn(x_ref, y)
                actual = fused_fn(x_act, y)
                torch.testing.assert_close(actual, reference, atol=1e-4, rtol=1e-3)
                torch.testing.assert_close(
                    torch.autograd.grad(actual.sum(), x_act)[0],
                    torch.autograd.grad(reference.sum(), x_ref)[0],
                    atol=1e-4,
                    rtol=1e-3,
                )

    def test_cpu_training(self):
        self.check_forward("cpu", torch.float32)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_bf16_training(self):
        self.check_forward("cuda", torch.bfloat16)

    def check_forward(self, device, dtype):
        cfg, runtime = build_runtime(
            "DFlashDraftModel",
            options={"teacher_metrics": True, "num_anchors": 3},
            loss={
                "terms": {"token": {"kind": "renyi_half"}},
                "execution": {"chunk_size": 1},
            },
            weighting={"kind": "dpal"},
        )
        runtime.to(device=device, dtype=dtype)
        batch = training_batch(cfg, device)
        result = runtime(batch, step=0, total_steps=1, collect_detailed_metrics=True)
        result.loss.backward()
        self.assertIn("renyi_half_loss", result.ratios)
        self.assertTrue(torch.isfinite(result.loss))
        self.assertTrue(
            any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in runtime.draft_model.parameters()
            )
        )
        self.assertIsNone(batch["target_last_hidden_states"].grad)

    def test_diagnostics_projects_once_per_slice_for_dpal(self):
        from unittest import mock

        cfg, runtime = build_runtime(
            "DFlashDraftModel",
            options={"teacher_metrics": True, "num_anchors": 3},
            loss={
                "terms": {"token": {"kind": "renyi_half"}},
                "execution": {"chunk_size": 1},
            },
            weighting={"kind": "dpal"},
        )
        batch = training_batch(cfg, "cpu")
        with (
            mock.patch.object(
                runtime.draft_model,
                "project",
                wraps=runtime.draft_model.project,
            ) as draft_project,
            mock.patch.object(
                runtime.target_head,
                "forward",
                wraps=runtime.target_head.forward,
            ) as teacher_forward,
        ):
            runtime(batch, step=0, total_steps=1, collect_detailed_metrics=False)
            loss_draft_calls = draft_project.call_count
            loss_teacher_calls = teacher_forward.call_count

            draft_project.reset_mock()
            teacher_forward.reset_mock()
            runtime(batch, step=0, total_steps=1, collect_detailed_metrics=True)
            diag_draft_calls = draft_project.call_count - loss_draft_calls
            diag_teacher_calls = teacher_forward.call_count - loss_teacher_calls

        # Single-pass diagnostics projects draft and teacher once per chunk (vs 2x with two passes).
        expected_chunks = batch["input_ids"].shape[0] * 3
        self.assertEqual(diag_draft_calls, expected_chunks)
        self.assertEqual(diag_teacher_calls, expected_chunks)

    def test_diagnostic_weights_respects_vocab_mask(self):
        from types import SimpleNamespace

        from specforge.algorithms.objectives.diagnostics import diagnostic_weights

        torch.manual_seed(13)
        vocab_mask = torch.tensor([True, False, True, False, True])
        logits = torch.randn(2, 3, 3)
        teacher = torch.randn(2, 3, 5)
        labels = torch.randint(3, (2, 3))
        mask = torch.ones(2, 3, dtype=torch.long)
        prediction = Predictions(
            hidden=logits,
            projection=Projection(lambda x: {"logits": x}),
            teacher=Teacher(teacher),
            labels=labels,
            mask=mask,
            positions=torch.arange(3).expand_as(labels),
            chain_ids=torch.arange(2)[:, None].expand_as(labels),
            sequence_ids=torch.arange(2)[:, None].expand_as(labels),
            vocab_mask=vocab_mask,
        )
        runtime = SimpleNamespace(weighting=PositionWeighting("dpal"))
        weights = diagnostic_weights(runtime, prediction, [slice(0, 1), slice(1, 2)])
        self.assertEqual(weights.shape, mask.shape)
        self.assertTrue(torch.isfinite(weights).all())

    def test_incompatible_selections(self):
        from specforge.algorithms.objectives.registry import (
            refuse_chain_weighting_over_sequence_shards,
        )

        with self.assertRaisesRegex(ValueError, "lacks required capabilities"):
            resolve_objective("MTPDraftModel", weighting={"kind": "dpal"})
        with self.assertRaisesRegex(ValueError, "cannot be combined with losses.*lk"):
            resolve_objective(
                "DFlashDraftModel",
                loss={"terms": {"token": {"kind": "lk"}}},
                weighting={"kind": "dpal"},
            )
        with self.assertRaisesRegex(ValueError, "D-PAL weighting is not supported"):
            refuse_chain_weighting_over_sequence_shards(
                PositionWeighting("dpal"), sp_size=2
            )
        resolved = resolve_objective("DFlash2DraftModel", weighting={"kind": "dpal"})
        self.assertEqual(resolved.weighting.kind, "dpal")
