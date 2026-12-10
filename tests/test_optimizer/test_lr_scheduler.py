import copy
import math
import unittest
import warnings

import torch

from specforge.lr_scheduler import (
    CosineAnnealingWarmupLR,
    _WarmupScheduler,
    build_lr_scheduler,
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

    def test_cosine_stage_transition_endpoints_and_horizon_clamp(self):
        for eta_min in (0.0, 0.2):
            for warmup_steps in (0, 1, 2):
                with self.subTest(eta_min=eta_min, warmup_steps=warmup_steps):
                    optimizer = torch.optim.SGD([torch.ones(())], lr=1.0)
                    scheduler = CosineAnnealingWarmupLR(
                        optimizer,
                        total_steps=4,
                        warmup_steps=warmup_steps,
                        eta_min=eta_min,
                    )
                    observed = [optimizer.param_groups[0]["lr"]]
                    # Step through step=4 (horizon endpoint) and step=5 (beyond horizon).
                    for _ in range(5):
                        optimizer.step()
                        scheduler.step()
                        observed.append(optimizer.param_groups[0]["lr"])

                    decay_steps = 4 - warmup_steps
                    expected = []
                    for step in range(6):
                        if warmup_steps > 0 and step < warmup_steps:
                            expected.append((step + 1) / warmup_steps)
                        else:
                            progress = min(1.0, (step - warmup_steps) / decay_steps)
                            decay = 0.5 * (1.0 + math.cos(math.pi * progress))
                            expected.append(eta_min + (1.0 - eta_min) * decay)

                    self.assertAlmostEqual(observed[4], eta_min)
                    self.assertAlmostEqual(observed[5], eta_min)
                    for actual, wanted in zip(observed, expected, strict=True):
                        self.assertAlmostEqual(actual, wanted)

    def test_cosine_functional_warmup_matches_linear_ramp_with_min_lr_ratio(self):
        optimizer = torch.optim.SGD([torch.ones(())], lr=1.0)
        spec = SchedulerSpec(
            kind="cosine", total_steps=4, warmup_ratio=0.5, min_lr_ratio=0.2
        )
        scheduler = build_lr_scheduler(optimizer, spec)
        observed = [optimizer.param_groups[0]["lr"]]
        for _ in range(5):
            optimizer.step()
            scheduler.step()
            observed.append(optimizer.param_groups[0]["lr"])
        expected = [0.5, 1.0, 1.0, 0.6, 0.2, 0.2]
        for actual, wanted in zip(observed, expected, strict=True):
            self.assertAlmostEqual(actual, wanted)

    def test_resume_reproduces_the_remaining_schedule(self):
        for eta_min in (0.0, 0.2):
            for warmup_steps, save_after in ((2, 1), (2, 3), (0, 2)):
                with self.subTest(
                    eta_min=eta_min, warmup_steps=warmup_steps, save_after=save_after
                ):
                    optimizer = torch.optim.SGD([torch.ones(())], lr=1.0)
                    scheduler = CosineAnnealingWarmupLR(
                        optimizer,
                        total_steps=5,
                        warmup_steps=warmup_steps,
                        eta_min=eta_min,
                    )
                    for _ in range(save_after):
                        optimizer.step()
                        scheduler.step()
                    saved_state = copy.deepcopy(scheduler.state_dict())
                    self.assertNotIn("after_scheduler_dict", saved_state)
                    saved_lr = optimizer.param_groups[0]["lr"]
                    expected = []
                    for _ in range(5 - save_after + 1):
                        optimizer.step()
                        scheduler.step()
                        expected.append(optimizer.param_groups[0]["lr"])

                    restored_optimizer = torch.optim.SGD([torch.ones(())], lr=1.0)
                    restored_scheduler = CosineAnnealingWarmupLR(
                        restored_optimizer,
                        total_steps=5,
                        warmup_steps=warmup_steps,
                        eta_min=0.0,
                    )
                    restored_scheduler.load_state_dict(saved_state)
                    self.assertEqual(restored_scheduler.last_epoch, save_after)
                    self.assertEqual(restored_scheduler.eta_min, eta_min)
                    self.assertAlmostEqual(
                        restored_optimizer.param_groups[0]["lr"], saved_lr
                    )
                    actual = []
                    for _ in range(5 - save_after + 1):
                        restored_optimizer.step()
                        restored_scheduler.step()
                        actual.append(restored_optimizer.param_groups[0]["lr"])
                    self.assertEqual(actual, expected)

    def test_general_after_scheduler_advances_without_warnings(self):
        for warmup_epochs in (0, 2):
            with self.subTest(warmup_epochs=warmup_epochs):
                optimizer = torch.optim.SGD([torch.ones(())], lr=0.1)
                after = torch.optim.lr_scheduler.LambdaLR(
                    optimizer, lambda epoch: epoch + 1
                )
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    scheduler = _WarmupScheduler(
                        optimizer, warmup_epochs=warmup_epochs, after_scheduler=after
                    )
                    self.assertEqual(after.last_epoch, 0)
                    observed = [optimizer.param_groups[0]["lr"]]
                    for _ in range(warmup_epochs + 2):
                        optimizer.step()
                        scheduler.step()
                        observed.append(optimizer.param_groups[0]["lr"])
                user_warnings = [
                    w for w in caught if issubclass(w.category, UserWarning)
                ]
                self.assertEqual(user_warnings, [])
                self.assertEqual(after.last_epoch, 2)
                if warmup_epochs == 0:
                    expected = [0.1, 0.2, 0.3]
                else:
                    expected = [0.05, 0.1, 0.1, 0.2, 0.3]
                for actual, wanted in zip(observed, expected, strict=True):
                    self.assertAlmostEqual(actual, wanted)

    def test_short_run_and_full_warmup_validation(self):
        self.assertEqual(warmup_steps_from_ratio(0.015, 0), 0)
        self.assertEqual(warmup_steps_from_ratio(0.015, 1), 0)
        self.assertEqual(warmup_steps_from_ratio(0.01, 10), 0)
        self.assertEqual(warmup_steps_from_ratio(0.5, 3), 1)
        _optimizer(total_steps=1)
        for kind in ("cosine", "constant", "linear", "wsd"):
            with self.subTest(scheduler=kind):
                validate_scheduler_spec(
                    SchedulerSpec(kind=kind, total_steps=1, warmup_ratio=0.5)
                )
                with self.assertRaisesRegex(ValueError, "warmup_steps"):
                    validate_scheduler_spec(
                        SchedulerSpec(kind=kind, total_steps=4, warmup_ratio=1.0)
                    )

    def test_cosine_rejects_nonpositive_total_steps_and_full_warmup(self):
        optimizer = torch.optim.SGD([torch.ones(())], lr=1.0)
        with self.assertRaisesRegex(ValueError, "total_steps"):
            CosineAnnealingWarmupLR(optimizer, total_steps=0, warmup_steps=0)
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
