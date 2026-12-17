# coding=utf-8
"""DFlash-family micro-steps and optimizer boundaries stay off the host.

A synchronizing CUDA call blocks the Python thread until every queued kernel
drains, so the next micro-step cannot be enqueued behind the current backward.
These tests pin the synchronizations the trainer hot path is allowed:

* none in a micro-step whose integer features arrive on the host, including
  batches delivered by a pinned Mooncake receive pool to a CUDA consumer;
* exactly one per optimizer step (grad norm and loss denominator together).
"""

import unittest
import warnings
from unittest import mock

import torch
from torch import nn

from specforge.algorithms.objectives.base import ObjectiveModel, ObjectiveResult
from specforge.runtime.contracts import TrainBatch
from specforge.training.contracts import StepContext
from tests.test_runtime._fixtures import (
    FakeProgram,
    fake_spec,
    forward_program,
    train_window,
)

CUDA = torch.cuda.is_available()
_CTX = StepContext(global_step=5, total_steps=100, collect_detailed_metrics=False)


def _tiny_dflash2(attention_backend, *, sliding):
    from dataclasses import replace

    from specforge.algorithms.objectives import build_objective_model
    from specforge.modeling import build_draft_model
    from tests.test_modeling.test_canonical_dflash2 import dflash2_config

    config = dflash2_config()
    config = replace(
        config,
        hidden_size=64,
        attention_configs={
            "full": replace(
                config.attention_configs["full"],
                head_dim=16,
                is_causal=sliding,
                sliding_window=32 if sliding else None,
            )
        },
        mlp_configs={
            "dense": replace(config.mlp_configs["dense"], intermediate_size=128)
        },
        spec_config=replace(
            config.spec_config,
            target_features=replace(config.spec_config.target_features, hidden_size=64),
            block=replace(config.spec_config.block, block_size=4),
        ),
    )
    draft = build_draft_model(
        config, backend=attention_backend, device="cuda", dtype=torch.bfloat16
    )
    return build_objective_model(draft, options=dict(num_anchors=16))


def _features(seq_len=256, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return {
        "input_ids": torch.randint(0, 63, (1, seq_len), generator=generator),
        "loss_mask": (torch.rand(1, seq_len, generator=generator) > 0.2).long(),
        "hidden_states": torch.randn(1, seq_len, 128, generator=generator).to(
            torch.bfloat16
        ),
    }


def _batch(loss_mask_device):
    features = [_features(seed=0), _features(seed=1)]
    tensors = {
        name: torch.cat([feature[name] for feature in features]) for name in features[0]
    }
    tensors["hidden_states"] = tensors["hidden_states"].cuda()
    tensors["loss_mask"] = tensors["loss_mask"].to(loss_mask_device)
    return TrainBatch(
        sample_ids=["a", "b"], strategy="dflash", tensors=tensors, metadata={}
    )


def _tiny_dspark(attention_backend="sdpa"):
    import copy
    from dataclasses import replace

    from specforge.algorithms.objectives import build_objective_model
    from specforge.modeling import build_draft_model
    from tests.test_modeling.test_canonical_dspark import model_config

    config = model_config()
    config = replace(
        config,
        hidden_size=64,
        attention_configs={
            k: replace(v, head_dim=16) for k, v in config.attention_configs.items()
        },
        mlp_configs={
            "dense": replace(config.mlp_configs["dense"], intermediate_size=128)
        },
        spec_config=replace(
            config.spec_config,
            target_features=replace(config.spec_config.target_features, hidden_size=64),
            block=replace(config.spec_config.block, block_size=4),
        ),
    )
    draft = build_draft_model(
        config, backend=attention_backend, device="cuda", dtype=torch.bfloat16
    )
    return build_objective_model(
        draft,
        options=dict(num_anchors=16),
        target_head=copy.deepcopy(draft.lm_head),
    )


def _dspark_batch(loss_mask_device="cpu", seed=0):
    batch = _batch(loss_mask_device)
    generator = torch.Generator().manual_seed(seed + 10)
    batch.tensors["target_last_hidden_states"] = torch.randn(
        2, 256, 64, generator=generator, dtype=torch.bfloat16
    ).cuda()
    return TrainBatch(
        sample_ids=batch.sample_ids,
        strategy="dspark",
        tensors=batch.tensors,
        metadata=batch.metadata,
    )


def _micro_step(model, batch):
    forward_program(model, batch, _CTX).loss.backward()


class _CountSyncs:
    """Count synchronizing CUDA calls (``set_sync_debug_mode('warn')``)."""

    def __enter__(self):
        torch.cuda.synchronize()
        self._warnings = warnings.catch_warnings(record=True)
        self.caught = self._warnings.__enter__()
        warnings.simplefilter("always")
        torch.cuda.set_sync_debug_mode("warn")
        return self

    def __exit__(self, *exc):
        torch.cuda.set_sync_debug_mode("default")
        self._warnings.__exit__(*exc)
        return False

    @property
    def count(self):
        return sum(
            "synchronizing CUDA operation" in str(w.message) for w in self.caught
        )


class _RecordingModel(ObjectiveModel):
    """Captures the batch a DFlash-family objective model is handed."""

    def __init__(self):
        from types import SimpleNamespace

        from specforge.algorithms.objectives.inputs import prepare_anchor_capacity
        from specforge.algorithms.objectives.registry import TrainingRequirements
        from tests.test_config.draft_fixtures import draft_config

        draft = nn.Linear(4, 4)
        draft.config = SimpleNamespace(draft=draft_config())
        draft._no_split_modules = []
        draft.delayed_scales = None
        super().__init__(
            draft,
            objective=None,
            registration=SimpleNamespace(
                inputs=("input_ids", "loss_mask", "hidden_states"),
                training=TrainingRequirements(host_inputs=prepare_anchor_capacity),
            ),
            name="dflash",
            loss_configuration=None,
        )
        self.kwargs = None

    def forward(self, batch, **kwargs):
        self.kwargs = batch
        loss = self.draft_model(batch["hidden_states"]).sum()
        return ObjectiveResult(loss, loss.new_ones(()))


class TestHostAnchorSizing(unittest.TestCase):
    def test_host_anchor_width_includes_padding(self):
        device = "cuda" if CUDA else "cpu"
        tensors = dict(
            input_ids=torch.zeros(2, 6, dtype=torch.long),
            loss_mask=torch.tensor([[1, 1, 0, 1, 1, 1], [1, 0, 1, 0, 1, 1]]),
            hidden_states=torch.randn(2, 6, 4, device=device),
        )
        model = _RecordingModel().to(device)
        forward_program(model, TrainBatch(["a", "b"], "dflash", tensors), _CTX)
        self.assertEqual(model.kwargs["anchor_capacity"].numel(), 3)
        self.assertEqual(model.kwargs["loss_mask"].device.type, device)


@unittest.skipUnless(CUDA, "requires CUDA")
class TestDFlashMicroStepSyncs(unittest.TestCase):
    def test_micro_step_is_sync_free_with_host_loss_mask(self):
        for backend, sliding in (("sdpa", False), ("flex_attention", True)):
            with self.subTest(backend=backend, sliding=sliding):
                model = _tiny_dflash2(backend, sliding=sliding)
                for _ in range(2):  # compile / allocator warm-up
                    _micro_step(model, _batch("cpu"))
                batch = _batch("cpu")
                torch.cuda.synchronize()
                torch.cuda.set_sync_debug_mode("error")
                try:
                    _micro_step(model, batch)
                finally:
                    torch.cuda.set_sync_debug_mode("default")

    def test_dspark_micro_step_is_sync_free_with_host_loss_mask(self):
        model = _tiny_dspark("sdpa")
        for seed in range(2):  # compile / allocator warm-up
            _micro_step(model, _dspark_batch("cpu", seed=seed))
        batch = _dspark_batch("cpu", seed=2)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            _micro_step(model, batch)
        finally:
            torch.cuda.set_sync_debug_mode("default")

    def test_device_loss_mask_still_falls_back_to_a_detected_sync(self):
        model = _tiny_dflash2("sdpa", sliding=False)
        _micro_step(model, _batch("cpu"))
        batch = _batch("cuda")
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            with self.assertRaisesRegex(RuntimeError, "synchronizing"):
                forward_program(model, batch, _CTX)
        finally:
            torch.cuda.set_sync_debug_mode("default")

    def test_pinned_mooncake_batches_feed_a_sync_free_micro_step(self):
        from specforge.runtime.data_plane.feature_dataloader import FeatureDataLoader
        from specforge.runtime.data_plane.mooncake_store import MooncakeFeatureStore
        from specforge.training.canonical_data import build_collator
        from tests.test_runtime.test_mooncake_store import _FakeMooncakeStore, _meta

        store = MooncakeFeatureStore(
            store=_FakeMooncakeStore(), receive_buffers="pinned", retain_on_release=True
        )
        refs = [
            store.put(
                _features(seed=seed),
                sample_id=f"s{seed}",
                metadata={**_meta(), "strategy": "dflash"},
            )
            for seed in range(2)
        ]
        # The Trainer's loader for this store: device consumer, pinning
        # workers, and no redundant clone.
        loader = FeatureDataLoader(
            store,
            refs=refs,
            batch_size=2,
            collate_fn=build_collator(keys=("input_ids", "hidden_states", "loss_mask")),
            device=store.consumer_device(),
            num_workers=1,
            pin_memory=True,
            strategy="dflash",
        )
        self.assertFalse(loader.clone_on_fetch)
        try:
            batch = next(iter(loader))
        finally:
            loader.close()
            store.close()

        tensors = batch.tensors
        self.assertTrue(tensors["hidden_states"].is_cuda)
        for name in ("input_ids", "loss_mask"):
            self.assertEqual(tensors[name].device.type, "cpu")
            self.assertTrue(tensors[name].is_pinned())
        expected = [_features(seed=seed) for seed in range(2)]
        for name in ("input_ids", "loss_mask", "hidden_states"):
            torch.testing.assert_close(
                tensors[name].cpu(),
                torch.cat([feature[name] for feature in expected]),
                rtol=0,
                atol=0,
            )

        model = _tiny_dflash2("sdpa", sliding=False)
        _micro_step(model, _batch("cpu"))
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            _micro_step(model, batch)
        finally:
            torch.cuda.set_sync_debug_mode("default")


class _WeightedProgram(FakeProgram):
    """Loss terms with their own denominator and a host schedule value.

    The schedule value is reported as a ratio over the loss denominator, so it
    is formed on the device.
    """

    def __init__(self, denominator):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 8))
        self.denominator = denominator

    def forward(
        self, tensors, *, step, total_steps, collect_detailed_metrics, **replay
    ):
        numerator = self.layers(tensors["x"]).float().square().sum()
        denominator = torch.full_like(numerator, self.denominator).detach()
        return ObjectiveResult(
            numerator,
            denominator,
            ratios={
                "acc": (numerator.detach(), denominator),
                "lambda_base": (0.25 * denominator, denominator),
            },
        )


def _boundary_runner(*, denominator=4.0):
    from specforge.optimizer import BF16Optimizer
    from specforge.training.backend import FSDPTrainingBackend, ParallelConfig
    from specforge.training.runner import DataParallelRunner

    torch.manual_seed(0)
    program = _WeightedProgram(denominator).to("cuda", torch.bfloat16)
    backend = FSDPTrainingBackend(
        ParallelConfig(),
        optimizer_factory=lambda module: BF16Optimizer(
            module, lr=1e-3, max_grad_norm=0.05, total_steps=10, warmup_ratio=0.0
        ),
    )
    backend.prepare_model(program, wrap=False)
    return DataParallelRunner(program, backend, fake_spec("x", name="weighted"))


def _x_batch():
    return TrainBatch(
        sample_ids=["s"],
        strategy="weighted",
        tensors={"x": torch.randn(4, 16, device="cuda", dtype=torch.bfloat16)},
        metadata={},
    )


@unittest.skipUnless(CUDA, "requires CUDA")
class TestOptimizerBoundarySyncs(unittest.TestCase):
    def _boundary_syncs(self, runner):
        """Count the synchronizations inside a window and at its boundary."""
        ctx = StepContext(accumulation_steps=2)
        for _ in range(2):  # warm up fused AdamW state and the allocator
            train_window(runner, [_x_batch(), _x_batch()])
        batches = [_x_batch(), _x_batch()]
        with _CountSyncs() as micro:
            inside = runner.forward_backward(batches[0], ctx, is_boundary=False)
        with _CountSyncs() as boundary:
            pending = runner.forward_backward(batches[1], ctx, is_boundary=True)
            runner.apply_step(pending)
        self.assertIsNone(inside)
        self.assertIsNotNone(pending)
        return micro.count, boundary.count

    def test_optimizer_step_synchronizes_the_host_once(self):
        runner = _boundary_runner()
        self.assertTrue(runner.backend.checks_loss_denominator)
        self.assertEqual(self._boundary_syncs(runner), (0, 1))

    def test_dp_boundary_reduces_device_metrics_without_extra_syncs(self):
        runner = _boundary_runner()
        with (
            mock.patch("torch.distributed.is_available", return_value=True),
            mock.patch("torch.distributed.is_initialized", return_value=True),
            mock.patch("torch.distributed.get_world_size", return_value=2),
            mock.patch("torch.distributed.all_reduce"),
        ):
            self.assertEqual(self._boundary_syncs(runner), (0, 1))

    def test_invalid_denominator_still_refuses_to_step(self):
        for denominator in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(denominator=denominator):
                runner = _boundary_runner(denominator=denominator)
                optimizer = runner.backend.optimizer
                weights = [p.detach().clone() for p in optimizer.model_params]
                scheduler_epoch = optimizer.scheduler.last_epoch
                with self.assertRaisesRegex(ValueError, "finite and positive"):
                    train_window(runner, [_x_batch()])
                self.assertFalse(optimizer.optimizer.state)
                self.assertEqual(optimizer.scheduler.last_epoch, scheduler_epoch)
                for before, param in zip(weights, optimizer.model_params):
                    torch.testing.assert_close(param, before, rtol=0, atol=0)
                    self.assertIsNone(param.grad)


if __name__ == "__main__":
    unittest.main()
