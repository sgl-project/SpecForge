"""Ascend token losses and checkpointed draft training."""

import unittest

import torch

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
from tests.test_algorithms.test_objective_contracts import build_runtime
from tests.test_algorithms.test_objectives import training_batch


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
                    with self.assertRaisesRegex(ValueError, "top_k=0"):
                        fused_ce_l1_loss(logits, labels, top_k=1)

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

    def _check_training(self, runtime, batch, kind):
        def run(fused):
            runtime.execution = LossExecution(
                chunk_size=1, checkpoint=True, fused=fused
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
