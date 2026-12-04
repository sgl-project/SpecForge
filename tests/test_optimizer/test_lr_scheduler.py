import copy
import math
import unittest

import torch

from specforge.lr_scheduler import (
    CosineAnnealingWarmupLR,
    _WarmupScheduler,
    validate_scheduler_spec,
    warmup_steps_from_ratio,
)
from specforge.optimizer import BF16Optimizer
from specforge.training.contracts import SchedulerSpec


def _optimizer(*, scheduler="cosine", total_steps=4, warmup_ratio=0.0):
    model = torch.nn.Linear(2, 2, bias=False)
    optimizer = BF16Optimizer(
        model,
        lr=1e-3,
        max_grad_norm=1.0,
        total_steps=total_steps,
        warmup_ratio=warmup_ratio,
        lr_scheduler=scheduler,
    )
    return model, optimizer


class TestLearningRateScheduler(unittest.TestCase):
    def test_constant_scheduler_keeps_base_lr_without_warmup(self):
        model, optimizer = _optimizer(scheduler="constant")
        observed = [optimizer.get_learning_rate()]
        for _ in range(4):
            model.weight.grad = torch.ones_like(model.weight)
            optimizer.step()
            observed.append(optimizer.get_learning_rate())
        self.assertEqual(observed, [1e-3] * 5)

    def test_constant_scheduler_supports_linear_warmup(self):
        _model, optimizer = _optimizer(
            scheduler="constant", total_steps=4, warmup_ratio=0.5
        )
        self.assertAlmostEqual(optimizer.get_learning_rate(), 5e-4)
        optimizer.scheduler.step()
        self.assertAlmostEqual(optimizer.get_learning_rate(), 1e-3)
        optimizer.scheduler.step()
        self.assertAlmostEqual(optimizer.get_learning_rate(), 1e-3)

    def test_cosine_stage_transition_does_not_consume_a_decay_step(self):
        for warmup_steps in (0, 1, 2):
            with self.subTest(warmup_steps=warmup_steps):
                optimizer = torch.optim.SGD([torch.ones(())], lr=1.0)
                scheduler = CosineAnnealingWarmupLR(
                    optimizer, total_steps=4, warmup_steps=warmup_steps
                )
                observed = [optimizer.param_groups[0]["lr"]]
                for _ in range(3):
                    optimizer.step()
                    scheduler.step()
                    observed.append(optimizer.param_groups[0]["lr"])

                if warmup_steps == 0:
                    expected = [
                        1.0,
                        0.5 * (1.0 + math.cos(math.pi / 4)),
                        0.5,
                        0.5 * (1.0 + math.cos(3 * math.pi / 4)),
                    ]
                elif warmup_steps == 1:
                    # One warmup update can finish at the base LR. The first
                    # two applications therefore form a legitimate plateau.
                    expected = [
                        1.0,
                        1.0,
                        0.75,
                        0.5 * (1.0 + math.cos(2 * math.pi / 3)),
                    ]
                else:
                    expected = [0.5, 1.0, 1.0, 0.5]
                for actual, wanted in zip(observed, expected, strict=True):
                    self.assertAlmostEqual(actual, wanted)

    def test_resume_reproduces_the_remaining_schedule(self):
        for warmup_steps, save_after in ((2, 1), (2, 3), (0, 2)):
            with self.subTest(warmup_steps=warmup_steps, save_after=save_after):
                optimizer = torch.optim.SGD([torch.ones(())], lr=1.0)
                scheduler = CosineAnnealingWarmupLR(
                    optimizer, total_steps=5, warmup_steps=warmup_steps
                )
                for _ in range(save_after):
                    optimizer.step()
                    scheduler.step()
                saved_state = copy.deepcopy(scheduler.state_dict())
                saved_lr = optimizer.param_groups[0]["lr"]
                expected = []
                for _ in range(5 - save_after + 1):
                    optimizer.step()
                    scheduler.step()
                    expected.append(optimizer.param_groups[0]["lr"])

                restored_optimizer = torch.optim.SGD([torch.ones(())], lr=1.0)
                restored_scheduler = CosineAnnealingWarmupLR(
                    restored_optimizer, total_steps=5, warmup_steps=warmup_steps
                )
                restored_scheduler.load_state_dict(saved_state)
                self.assertAlmostEqual(
                    restored_optimizer.param_groups[0]["lr"], saved_lr
                )
                actual = []
                for _ in range(5 - save_after + 1):
                    restored_optimizer.step()
                    restored_scheduler.step()
                    actual.append(restored_optimizer.param_groups[0]["lr"])
                self.assertEqual(actual, expected)

    def test_zero_warmup_advances_a_general_after_scheduler(self):
        optimizer = torch.optim.SGD([torch.ones(())], lr=0.1)
        after = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: epoch + 1)
        scheduler = _WarmupScheduler(optimizer, warmup_epochs=0, after_scheduler=after)
        self.assertEqual(after.last_epoch, 0)
        for epoch in (1, 2):
            optimizer.step()
            scheduler.step()
            self.assertEqual(after.last_epoch, epoch)
            self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 0.1 * (epoch + 1))

    def test_short_run_and_full_warmup_validation(self):
        self.assertEqual(warmup_steps_from_ratio(0.015, 0), 0)
        self.assertEqual(warmup_steps_from_ratio(0.015, 1), 0)
        self.assertEqual(warmup_steps_from_ratio(0.01, 10), 1)
        _optimizer(total_steps=1)
        for value in (1.0, 0.5):
            spec = SchedulerSpec(
                kind="cosine",
                total_steps=4 if value == 1.0 else 1,
                warmup_ratio=value,
            )
            if value == 1.0:
                with self.assertRaisesRegex(ValueError, "warmup_steps"):
                    validate_scheduler_spec(spec)
            else:
                validate_scheduler_spec(spec)

    def test_legacy_eta_min_is_restored_from_the_nested_scheduler(self):
        optimizer = torch.optim.SGD([torch.ones(())], lr=1.0)
        scheduler = CosineAnnealingWarmupLR(
            optimizer, total_steps=5, warmup_steps=2, eta_min=0.2
        )
        saved = copy.deepcopy(scheduler.state_dict())
        del saved["eta_min"]
        restored_optimizer = torch.optim.SGD([torch.ones(())], lr=1.0)
        restored = CosineAnnealingWarmupLR(
            restored_optimizer, total_steps=5, warmup_steps=2
        )
        restored.load_state_dict(saved)
        self.assertEqual(restored.eta_min, 0.2)

    def test_small_positive_warmup_ratio_gets_one_step(self):
        for kind in ("cosine", "constant", "linear", "wsd"):
            with self.subTest(scheduler=kind):
                spec = SchedulerSpec(kind=kind, total_steps=10, warmup_ratio=0.01)
                validate_scheduler_spec(spec)
                self.assertEqual(warmup_steps_from_ratio(0.01, 10), 1)
                _optimizer(scheduler=kind, total_steps=10, warmup_ratio=0.01)

    def test_warmup_cannot_consume_the_whole_cosine_schedule(self):
        optimizer = torch.optim.SGD([torch.ones(())], lr=1.0)
        with self.assertRaisesRegex(ValueError, "warmup_steps"):
            CosineAnnealingWarmupLR(optimizer, total_steps=1, warmup_steps=1)

    def test_unknown_scheduler_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unsupported lr_scheduler"):
            _optimizer(scheduler="unknown_schedule")

    def test_resume_rejects_scheduler_change(self):
        _model, cosine = _optimizer(scheduler="cosine")
        _other_model, constant = _optimizer(scheduler="constant")
        with self.assertRaisesRegex(ValueError, "checkpoint optimizer used"):
            constant.load_state_dict(cosine.state_dict())

    def test_legacy_checkpoint_defaults_to_cosine(self):
        _model, cosine = _optimizer(scheduler="cosine")
        state = cosine.state_dict()
        state.pop("lr_scheduler_type")
        self.assertEqual(state.get("lr_scheduler_type", "cosine"), "cosine")


if __name__ == "__main__":
    unittest.main()
