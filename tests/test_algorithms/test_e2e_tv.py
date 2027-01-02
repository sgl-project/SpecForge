"""End-to-end TV weighting matches the exact gradient of expected accepted length."""

import unittest

import torch

from specforge.algorithms.objectives import (
    ChainWeightingSpec,
    chain_weighting_registrations,
    register_chain_weighting,
    resolve_objective,
)
from specforge.algorithms.objectives.execution import execute_batch
from specforge.algorithms.objectives.execution_options import LossExecution
from specforge.algorithms.objectives.losses import PositionWeighting, TokenLoss
from specforge.algorithms.objectives.predictions import (
    PredictionBatch,
    Predictions,
    Teacher,
)
from specforge.algorithms.objectives.projection import Projection
from specforge.algorithms.objectives.registry import (
    refuse_chain_weighting_over_sequence_shards,
)
from specforge.losses.position_weights import dpace_weights, e2e_tv_weights
from tests.test_algorithms.test_objective_contracts import build_runtime
from tests.test_algorithms.test_objectives import training_batch


class E2ETVTest(unittest.TestCase):
    def test_exact_gradient_matches_direct_expected_accepted_length(self):
        torch.manual_seed(13)
        logits = torch.randn(5, 4, 6, requires_grad=True)
        teacher = torch.randn_like(logits)
        labels = torch.randint(6, (5, 4))
        mask = torch.tensor(
            [
                [1, 1, 1, 1],
                [1, 0, 1, 1],
                [1, 1, 0, 0],
                [0, 1, 1, 0],
                [0, 0, 0, 0],
            ]
        )
        sequence = torch.tensor([0, 0, 1, 2, 3])
        prediction = Predictions(
            hidden=logits,
            projection=Projection(lambda x: {"logits": x}),
            teacher=Teacher(teacher),
            labels=labels,
            mask=mask,
            positions=torch.arange(4).expand_as(labels),
            chain_ids=torch.arange(5)[:, None].expand_as(labels),
            sequence_ids=sequence[:, None].expand_as(labels),
        )

        # Direct differentiable end-to-end expected accepted length:
        #   L_e2e = -mean_{valid seqs} mean_{valid anchors} sum_k m_k prod_{i<=k} (1 - TV_i)
        p = teacher.float().softmax(-1)
        q = logits.float().softmax(-1)
        overlap = torch.minimum(p, q).sum(-1)
        step_prob = torch.where(mask > 0, overlap, torch.ones_like(overlap))
        expected_len = (torch.cumprod(step_prob, dim=-1) * mask.float()).sum(-1)
        anchor_scale = torch.tensor([0.5, 0.5, 1.0, 1.0, 0.0])
        direct_loss = -(expected_len * anchor_scale).sum() / 3.0
        (direct_grad,) = torch.autograd.grad(direct_loss, logits, retain_graph=True)

        for chunk_size in (0, 1, 2):
            with self.subTest(chunk_size=chunk_size):
                actual = execute_batch(
                    PredictionBatch([prediction]),
                    TokenLoss("tv"),
                    PositionWeighting("e2e_tv"),
                    training=False,
                    execution=LossExecution(chunk_size=chunk_size),
                )
                torch.testing.assert_close(actual.denominator, torch.tensor(3.0))
                (actual_grad,) = torch.autograd.grad(actual.loss, logits)
                torch.testing.assert_close(actual_grad, direct_grad)

        # Cross-check: lk_tv(target="teacher") + e2e_tv and
        # D-PAL(alpha=0) + neg_log_overlap have the same first-order gradient.
        lk_tv_out = execute_batch(
            PredictionBatch([prediction]),
            TokenLoss("lk_tv", {"target": "teacher"}),
            PositionWeighting("e2e_tv"),
            training=False,
        )
        (lk_tv_grad,) = torch.autograd.grad(lk_tv_out.loss, logits)
        torch.testing.assert_close(lk_tv_grad, direct_grad)

        dpal_la = execute_batch(
            PredictionBatch([prediction]),
            TokenLoss("neg_log_overlap"),
            PositionWeighting("dpal", alpha=0.0),
            training=False,
        )
        (dpal_la_grad,) = torch.autograd.grad(dpal_la.loss, logits)
        torch.testing.assert_close(dpal_la_grad, direct_grad)

    def test_chain_credit_matches_serial_recurrence(self):
        torch.manual_seed(41)
        for size in (1, 3, 8, 17, 65):
            with self.subTest(size=size):
                probability = torch.rand(size, 4, dtype=torch.float64).T
                probability[0, 1::4] = 0
                probability[1] = 1e-8
                mask = torch.rand_like(probability) > 0.25
                mask[2] = False
                smooth = probability.masked_fill(~mask, 1)
                current = torch.zeros_like(smooth[:, 0])
                values = torch.empty_like(smooth)
                prefix = torch.ones_like(smooth)
                for j in reversed(range(size)):
                    values[:, j] = mask[:, j] + current
                    current = smooth[:, j] * values[:, j]
                for j in range(1, size):
                    prefix[:, j] = prefix[:, j - 1] * smooth[:, j - 1]
                torch.testing.assert_close(
                    e2e_tv_weights(probability, mask), prefix * values
                )
                torch.testing.assert_close(
                    dpace_weights(
                        probability,
                        mask,
                        alpha=0.0,
                        mode="dpace-continuation-value-only",
                    ),
                    values.masked_fill((smooth == 0).cumsum(-1) > 0, 0),
                )

    def test_zero_acceptance_slot_remains_exact_and_finite(self):
        # Slot 0 has zero overlap; slots 1 and 2 have positive overlap.
        probs = torch.tensor([[0.0, 0.8, 0.5], [0.2, 0.9, 0.9]])
        mask = torch.tensor([[1, 1, 1], [1, 1, 1]])
        weights = e2e_tv_weights(probs, mask, alpha=0.0)
        expected = torch.tensor(
            [
                [1.0 + 0.8 + 0.8 * 0.5, 0.0, 0.0],
                [1.0 + 0.9 + 0.9 * 0.9, 0.2 * (1.0 + 0.9), 0.2 * 0.9],
            ]
        )
        torch.testing.assert_close(weights, expected)

        # Full autograd check when overlap hits zero at slot 0.
        logits = torch.tensor(
            [[[100.0, -100.0], [0.5, -0.5], [-0.2, 0.2]]], requires_grad=True
        )
        teacher = torch.tensor([[[-100.0, 100.0], [0.4, -0.4], [0.1, -0.1]]])
        labels = torch.tensor([[1, 0, 0]])
        slot_mask = torch.ones_like(labels)
        prediction = Predictions(
            hidden=logits,
            projection=Projection(lambda x: {"logits": x}),
            teacher=Teacher(teacher),
            labels=labels,
            mask=slot_mask,
            positions=torch.arange(3).expand_as(labels),
            chain_ids=torch.zeros_like(labels),
            sequence_ids=torch.zeros_like(labels),
        )
        actual = execute_batch(
            PredictionBatch([prediction]),
            TokenLoss("tv"),
            PositionWeighting("e2e_tv"),
            training=False,
        )
        (grad,) = torch.autograd.grad(actual.loss, logits)
        self.assertTrue(torch.isfinite(actual.loss))
        self.assertTrue(torch.isfinite(grad).all())

    def test_smoothing_floor_matches_suffix_divided_by_smooth_prob(self):
        probs = torch.tensor([[0.0, 0.8, 0.5], [0.4, 0.7, 0.9]])
        mask = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 1.0]])
        alpha = 0.3
        actual = e2e_tv_weights(probs, mask, alpha=alpha)
        smooth = torch.where(mask > 0, (1.0 - alpha) * probs + alpha, 1.0)
        # Pre-mask weights match dpace_weights / smooth on every slot (including mask == 0).
        expected = dpace_weights(probs, mask, alpha=alpha) / smooth
        torch.testing.assert_close(actual, expected)
        # Smoothing keeps deep slots active even when slot 0 has zero overlap.
        self.assertTrue((actual[0] > 0).all())

        # Verify masked slot omits +1.0 even before final masking.
        unmasked = e2e_tv_weights(
            torch.tensor([[0.5, 0.9, 0.8]]), torch.tensor([[1, 0, 1]]), alpha=0.0
        )
        torch.testing.assert_close(unmasked, torch.tensor([[1.8, 0.4, 0.5]]))

    def test_single_slot_and_shuffled_positions(self):
        single = e2e_tv_weights(torch.tensor([[0.3]]), torch.tensor([[1]]))
        torch.testing.assert_close(single, torch.tensor([[1.0]]))

        torch.manual_seed(21)
        logits = torch.randn(1, 3, 5, requires_grad=True)
        teacher = torch.randn_like(logits)
        labels = torch.randint(5, (1, 3))
        mask = torch.ones(1, 3, dtype=torch.long)
        perm = torch.tensor([2, 0, 1])

        def run(x, t, y, pos):
            pred = Predictions(
                hidden=x,
                projection=Projection(lambda h: {"logits": h}),
                teacher=Teacher(t),
                labels=y,
                mask=mask,
                positions=pos[None],
                chain_ids=torch.zeros_like(y),
                sequence_ids=torch.zeros_like(y),
            )
            out = execute_batch(
                PredictionBatch([pred]),
                TokenLoss("tv"),
                PositionWeighting("e2e_tv"),
                training=False,
            )
            return torch.autograd.grad(out.loss, x)[0]

        ordered_grad = run(logits, teacher, labels, torch.arange(3))
        shuffled_logits = logits[:, perm].detach().requires_grad_(True)
        shuffled_grad = run(shuffled_logits, teacher[:, perm], labels[:, perm], perm)
        torch.testing.assert_close(shuffled_grad, ordered_grad[:, perm])

    def test_cpu_training(self):
        self.check_forward("cpu", torch.float32)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_bf16_cuda_fused_training(self):
        self.check_forward("cuda", torch.bfloat16)

    def check_forward(self, device, dtype):
        cfg, runtime = build_runtime(
            "DFlashDraftModel",
            options={"teacher_metrics": True, "num_anchors": 3},
            loss={
                "terms": {"token": {"kind": "tv"}},
                "execution": {"chunk_size": 1},
            },
            weighting={"kind": "e2e_tv"},
        )
        runtime.to(device=device, dtype=dtype)
        batch = training_batch(cfg, device)
        result = runtime(batch, step=0, total_steps=1, collect_detailed_metrics=True)
        result.loss.backward()
        self.assertIn("tv_loss", result.ratios)
        self.assertTrue(torch.isfinite(result.loss))
        self.assertTrue(
            any(
                p.grad is not None and p.grad.abs().sum() > 0
                for p in runtime.draft_model.parameters()
            )
        )
        self.assertIsNone(batch["target_last_hidden_states"].grad)

    def test_contracts_and_registry_validation(self):
        self.assertEqual(PositionWeighting("e2e_tv").alpha, 0.0)
        self.assertIn("e2e_tv", chain_weighting_registrations())

        with self.assertRaises(ValueError):
            PositionWeighting("e2e_tv", alpha=-0.1)
        with self.assertRaisesRegex(ValueError, "D-PACE / D-PAL / E2E-TV"):
            PositionWeighting("uniform", alpha=0.1)
        with self.assertRaisesRegex(ValueError, "lacks required capabilities"):
            resolve_objective("MTPDraftModel", weighting={"kind": "e2e_tv"})
        for arch in ("Eagle3DraftModel", "PEagleDraftModel"):
            with self.subTest(architecture=arch):
                with self.assertRaisesRegex(ValueError, "vocabulary mapping"):
                    resolve_objective(arch, weighting={"kind": "e2e_tv"})
        with self.assertRaisesRegex(ValueError, "E2E-TV weighting is not supported"):
            refuse_chain_weighting_over_sequence_shards(
                PositionWeighting("e2e_tv"), sp_size=2
            )

        spec = chain_weighting_registrations()["e2e_tv"]
        with self.assertRaisesRegex(ValueError, "already registered"):
            register_chain_weighting("e2e_tv", spec)
        with self.assertRaisesRegex(ValueError, "static weighting"):
            register_chain_weighting(
                "uniform",
                ChainWeightingSpec("Bad", 0.0, e2e_tv_weights, spec.probability),
            )

        # Reject mismatched log-acceptance losses (including omitted default CE).
        with self.assertRaisesRegex(ValueError, "only compatible with token losses"):
            resolve_objective("DFlashDraftModel", weighting={"kind": "e2e_tv"})
        for bad_loss in ("ce", "kl", "neg_log_overlap", "renyi_half", "lk_alpha"):
            with self.subTest(rejected_loss=bad_loss):
                with self.assertRaisesRegex(
                    ValueError, "only compatible with token losses"
                ):
                    resolve_objective(
                        "DFlashDraftModel",
                        loss={"terms": {"token": {"kind": bad_loss}}},
                        weighting={"kind": "e2e_tv"},
                    )

        # Reject label-targeted lk_tv / lk_lambda (default target="labels").
        for lk_kind in ("lk_tv", "lk_lambda"):
            with self.subTest(rejected_label_lk=lk_kind):
                with self.assertRaisesRegex(ValueError, "target='teacher'"):
                    resolve_objective(
                        "DFlashDraftModel",
                        loss={"terms": {"token": {"kind": lk_kind}}},
                        weighting={"kind": "e2e_tv"},
                    )

        # Accept teacher-overlap TV and TV-hybrid token losses.
        for token_cfg in (
            {"kind": "tv"},
            {"kind": "lk_tv", "options": {"target": "teacher"}},
            {"kind": "lk"},
            {"kind": "lk_lambda", "options": {"target": "teacher"}},
            {"kind": "ce_l1"},
        ):
            with self.subTest(accepted_loss=token_cfg):
                resolved = resolve_objective(
                    "DFlashDraftModel",
                    loss={"terms": {"token": token_cfg}},
                    weighting={"kind": "e2e_tv"},
                )
                self.assertEqual(resolved.weighting.kind, "e2e_tv")
                self.assertIn("target_last_hidden_states", resolved.registration.inputs)


if __name__ == "__main__":
    unittest.main()
