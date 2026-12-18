"""Ascend token losses and checkpointed draft training."""

import unittest
from dataclasses import replace

import torch

from specforge.algorithms.objectives import build_objective_model
from specforge.algorithms.objectives.base import ObjectiveResult
from specforge.algorithms.objectives.execution_options import LossExecution
from specforge.algorithms.objectives.implementations.registry import (
    ExecutionRequest,
    ExecutionSelection,
    TermInputs,
    compute_loss,
)
from specforge.algorithms.objectives.losses import LossContext, TokenLoss
from specforge.losses.fused import ce_l1_loss, fused_ce_l1_loss, triton_available
from specforge.modeling import build_draft_model
from tests.test_algorithms.test_objective_contracts import build_runtime
from tests.test_algorithms.test_objectives import training_batch
from tests.test_modeling.test_canonical_dflash2 import dflash2_config


@unittest.skipUnless(
    hasattr(torch, "npu") and torch.npu.is_available() and triton_available("npu"),
    "Ascend NPU and Triton Ascend required",
)
class NPUTokenLossTest(unittest.TestCase):
    def test_ce_l1(self):
        torch.manual_seed(7)
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for vocab in (777, 151936):
                with self.subTest(dtype=dtype, vocab=vocab):
                    logits = (
                        torch.randn(2, 3, vocab, dtype=dtype).to("npu").requires_grad_()
                    )
                    teacher = torch.randn_like(logits, requires_grad=True)
                    labels = torch.randint(vocab, (2, 3), device="npu")
                    weights = torch.rand_like(labels, dtype=torch.float32)
                    weights[:, 0] = 0
                    expected = ce_l1_loss(logits, labels, teacher_logits=teacher)
                    actual = fused_ce_l1_loss(logits, labels, teacher_logits=teacher)
                    for name in (
                        "cross_entropy",
                        "teacher_l1",
                        "argmax_ids",
                        "top1_probability",
                        "teacher_argmax_ids",
                        "teacher_top1_probability",
                    ):
                        torch.testing.assert_close(
                            getattr(actual, name),
                            getattr(expected, name),
                            rtol=2e-5,
                            atol=2e-5,
                        )

                    def gradient(terms):
                        loss = terms.cross_entropy * 0.1 + terms.teacher_l1 * 0.9
                        grad, teacher_grad = torch.autograd.grad(
                            (loss * weights).sum(), (logits, teacher), allow_unused=True
                        )
                        self.assertIsNone(teacher_grad)
                        return grad.float()

                    reference = gradient(expected)
                    grad = gradient(actual)
                    error = (grad - reference).norm() / reference.norm()
                    self.assertLess(
                        error.item(), 1e-5 if dtype == torch.float32 else 0.002
                    )
                    self.assertTrue((grad[:, 0] == 0).all())
                    self.assertFalse(actual.top1_probability.requires_grad)
                    self.assertFalse(actual.teacher_top1_probability.requires_grad)

    def test_weighted_ce_l1_routing(self):
        torch.manual_seed(17)
        vocab = 64
        # The last four rows of the large case start a second Ascend launch.
        for rows, masked in ((7, False), (65539, False), (7, True), (0, True)):
            logits = torch.randn(
                rows, vocab, device="npu", dtype=torch.bfloat16, requires_grad=True
            )
            teacher = torch.randn_like(logits)
            labels = torch.arange(rows, device="npu") % 2 * (vocab - 1)
            weights = torch.full((rows,), 0.0 if masked else 1.0, device="npu")
            weights[1::5] = 0
            denominator = weights.sum()

            def evaluate(fused, ce, l1):
                loss = TokenLoss("ce_l1", {"ce_weight": ce, "l1_weight": l1})
                term = TermInputs(
                    loss, weights, weights, denominator, LossContext(weights)
                )
                request = ExecutionRequest(
                    None, (term,), labels, teacher, None, {}, tensors={0: logits}
                )
                selection = ExecutionSelection()
                result = compute_loss(request, fused=fused, selection=selection)
                if fused is not False:
                    self.assertEqual(selection.names["0:0"], "token_ce_l1")
                mean = ObjectiveResult(result.numerators[0], denominator).loss
                grad = torch.autograd.grad(mean, logits)[0].float()
                return (mean.detach(), result.statistics[0]), grad

            for ce, l1 in ((0.1, 0.9), (1.0, 0.0), (0.0, 1.0)):
                expected, reference = evaluate(False, ce, l1)
                for mode in (None, True):
                    with self.subTest(
                        rows=rows, masked=masked, ce=ce, l1=l1, fused=mode
                    ):
                        actual, grad = evaluate(mode, ce, l1)
                        torch.testing.assert_close(
                            actual, expected, rtol=2e-5, atol=2e-5
                        )
                        if masked:
                            self.assertEqual(actual[0].item(), 0)
                            self.assertEqual(grad.count_nonzero().item(), 0)
                        else:
                            self.assertTrue((grad[1::5] == 0).all())
                            torch.testing.assert_close(
                                grad[-5:] * denominator,
                                reference[-5:] * denominator,
                                rtol=0.01,
                                atol=1e-5,
                            )
                            self.assertLess(
                                ((grad - reference).norm() / reference.norm()).item(),
                                0.002,
                            )

    def test_target_across_int32_offset(self):
        # IDs must be less than vocab. Cross INT32_MAX in the flat address,
        # using the last legal ID before the boundary and ID zero after it.
        vocab = 1 << 17
        rows = (1 << 31) // vocab + 1
        logits = torch.zeros(rows, vocab, device="npu", dtype=torch.bfloat16)
        labels = torch.zeros(rows, device="npu", dtype=torch.long)
        labels[-2] = vocab - 1
        logits[-2, -1] = 2
        logits[-1, 0] = 3
        logits.requires_grad_()
        sample = logits[-2:].detach().clone().requires_grad_()
        expected = ce_l1_loss(sample, labels[-2:]).cross_entropy
        actual = fused_ce_l1_loss(logits, labels).cross_entropy[-2:]
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
        actual.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(logits.grad[-2:], sample.grad)
        self.assertTrue((logits.grad[0] == 0).all())

    def test_dflash_training(self):
        for kind in ("ce", "ce_l1"):
            with self.subTest(kind=kind):
                config, runtime = build_runtime(
                    "DFlashDraftModel",
                    options={"num_anchors": 3},
                    loss={"terms": {"token": {"kind": kind}}},
                )
                runtime.to("npu")
                batch = training_batch(config, device="npu")

                self._check_training(runtime, batch, kind)

    def _check_training(self, runtime, batch, kind, *, chunk_size=1):
        def run(fused):
            runtime.execution = LossExecution(
                chunk_size=chunk_size, checkpoint=True, fused=fused
            )
            runtime.zero_grad(set_to_none=True)
            torch.manual_seed(31)
            result = runtime(
                batch, step=1, total_steps=10, collect_detailed_metrics=False
            )
            result.loss.backward()
            return result.loss.detach(), {
                n: p.grad.clone()
                for n, p in runtime.named_parameters()
                if p.grad is not None
            }

        expected = run(False)
        actual = run(True)
        self.assertEqual(runtime.loss_implementations.names["0:0"], "token_" + kind)
        self.assertTrue(actual[1])
        torch.testing.assert_close(actual, expected, rtol=8e-4, atol=3e-5)

    def test_candidate_gradients(self):
        torch.manual_seed(9)
        for k, dtype in (
            (1, torch.float16),
            (16, torch.bfloat16),
            (65, torch.float32),
            (4097, torch.float32),
        ):
            with self.subTest(k=k, dtype=dtype):
                logits = torch.randn(4, 4133, dtype=dtype)
                logits[0, :4] = 7  # Include ties across the selection boundary.
                logits = logits.to("npu").requires_grad_()
                teacher = torch.randn_like(logits, requires_grad=True)
                labels = torch.tensor([0, 2, 8, 33], device="npu")
                weights = torch.randn(k, 4, device="npu").t()
                for detached in (False, True):
                    options = dict(
                        top_k=k, teacher_logits=teacher, teacher_l1_grad=not detached
                    )
                    actual = fused_ce_l1_loss(logits, labels, **options)
                    expected = ce_l1_loss(logits, labels, **options)
                    torch.testing.assert_close(actual.topk_values, expected.topk_values)
                    torch.testing.assert_close(actual.topk_ids, expected.topk_ids)
                    self.assertEqual(actual.teacher_l1.requires_grad, not detached)
                    torch.testing.assert_close(
                        (actual.cross_entropy, actual.teacher_l1),
                        (expected.cross_entropy, expected.teacher_l1),
                        rtol=2e-5,
                        atol=2e-5,
                    )

                    def gradient(out):
                        loss = (out.topk_values * weights).sum()
                        if detached and k == 16:
                            # DSpine requests CE with detached teacher L1.
                            loss += out.cross_entropy.sum()
                        elif not detached:
                            loss += (out.cross_entropy + out.teacher_l1).sum()
                        return torch.autograd.grad(loss, logits)[0]

                    torch.testing.assert_close(gradient(actual), gradient(expected))

        identical = fused_ce_l1_loss(
            logits, labels, top_k=16, teacher_logits=logits.detach()
        )
        self.assertTrue((identical.teacher_l1 == 0).all())
        self.assertTrue(
            (
                torch.autograd.grad(
                    identical.teacher_l1.sum(), logits, retain_graph=True
                )[0]
                == 0
            ).all()
        )

        # Zero candidate weights and empty-row inputs with top_k > 0.
        zero_weights = torch.zeros_like(identical.topk_values)
        zero_grad = torch.autograd.grad(
            (identical.topk_values * zero_weights).sum(), logits
        )[0]
        self.assertTrue((zero_grad == 0).all())

        empty_logits = torch.empty(
            0, 4133, device="npu", dtype=torch.bfloat16, requires_grad=True
        )
        empty_labels = torch.empty(0, device="npu", dtype=torch.long)
        empty_out = fused_ce_l1_loss(
            empty_logits,
            empty_labels,
            teacher_logits=torch.empty_like(empty_logits),
            top_k=16,
        )
        self.assertEqual(empty_out.topk_values.shape, (0, 16))
        self.assertEqual(empty_out.topk_ids.shape, (0, 16))
        (empty_out.cross_entropy.sum() + empty_out.topk_values.sum()).backward()
        self.assertEqual(empty_logits.grad.shape, (0, 4133))

    def test_dspine_bf16_detached_teacher_l1(self):
        config, runtime = build_runtime(
            "DSpineDraftModel",
            dtype=torch.bfloat16,
            options={"num_anchors": 3, "top_k": 16},
            loss={"terms": {"token": {"kind": "ce"}}},
        )
        runtime.to(device="npu", dtype=torch.bfloat16)
        batch = training_batch(config, device="npu")
        batch = {
            k: v.bfloat16() if v.is_floating_point() else v for k, v in batch.items()
        }
        self._check_training(runtime, batch, "ce", chunk_size=None)

    def test_dflash2_training(self):
        for kind in ("ce", "ce_l1"):
            with self.subTest(kind=kind):
                torch.manual_seed(0)
                config = dflash2_config()
                config = replace(
                    config, spec_config=replace(config.spec_config, selector_top_k=16)
                )
                runtime = build_objective_model(
                    build_draft_model(config),
                    options={"num_anchors": 3},
                    target_head=torch.nn.Linear(
                        config.hidden_size, config.vocab_size, bias=False
                    ),
                    loss={"terms": {"token": {"kind": kind}}},
                ).to("npu")
                batch = {k: v.to("npu") for k, v in training_batch(config).items()}
                self._check_training(runtime, batch, kind)
                names = runtime.loss_implementations.names
                self.assertNotIn("0/compute/candidates:0", names)
                selector = runtime.draft_model.candidate_selector
                self.assertGreater(
                    selector.successor_codebook.grad.abs().max().item(), 0
                )
