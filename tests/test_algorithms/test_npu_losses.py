"""Ascend token losses and checkpointed draft training."""

import unittest

import torch

from specforge.algorithms.objectives.execution_options import LossExecution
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

    def test_large_batch_spans_multiple_launches(self):
        # Exceed Ascend's 65,535-program grid limit by a partial block.
        torch.manual_seed(17)
        rows, vocab = 65539, 64
        logits = torch.randn(
            rows, vocab, device="npu", dtype=torch.bfloat16, requires_grad=True
        )
        teacher = torch.randn_like(logits)
        labels = torch.randint(vocab, (rows,), device="npu")
        weights = torch.rand(rows, device="npu")
        actual = fused_ce_l1_loss(logits, labels, teacher_logits=teacher)
        ((actual.cross_entropy + actual.teacher_l1) * weights).sum().backward()

        # Check both sides of the launch boundary without a full FP32 reference.
        ids = torch.tensor([0, 65534, 65535, rows - 1], device="npu")
        sample = logits.detach()[ids].requires_grad_()
        expected = ce_l1_loss(sample, labels[ids], teacher_logits=teacher[ids])
        ((expected.cross_entropy + expected.teacher_l1) * weights[ids]).sum().backward()
        torch.testing.assert_close(actual.cross_entropy[ids], expected.cross_entropy)
        torch.testing.assert_close(actual.teacher_l1[ids], expected.teacher_l1)
        torch.testing.assert_close(logits.grad[ids], sample.grad)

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
