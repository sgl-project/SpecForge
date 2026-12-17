"""Delayed scales travel with training state and are pooled by the runner."""

import importlib.util
import unittest

import torch
import torch.distributed as dist

from specforge.runtime.contracts import TrainBatch
from specforge.training.backend import FSDPTrainingBackend, ParallelConfig
from specforge.training.contracts import StepContext
from specforge.training.frame import run_window
from specforge.training.program import program_spec
from specforge.training.runner import DataParallelRunner
from tests.test_algorithms.test_objective_contracts import build_runtime, training_batch
from tests.test_runtime._fixtures import spawn_gloo

requires_triton = unittest.skipUnless(
    importlib.util.find_spec("triton"), "the FP8 kernels module requires Triton"
)


def _runner(scales):
    cfg, runtime = build_runtime("DFlash2DraftModel")
    runtime.draft_model.delayed_scales = scales
    backend = FSDPTrainingBackend(ParallelConfig())
    backend.prepare_model(runtime, wrap=False)
    backend.set_optimizer(torch.optim.SGD(runtime.parameters(), lr=0.0))
    runner = DataParallelRunner(runtime, backend, program_spec(runtime))
    return runner, [TrainBatch(["s"], "dflash2", training_batch(cfg))]


def _fp8_scales():
    """One projection's input, weight and gradient scales, and their owner.

    The CUDA projections' scale buffers, on the CPU: the forward stays eager,
    so Gloo can pool them.
    """
    from specforge.modeling.draft.layers.fp8_triton import (
        DelayedFP8Projections,
        DelayedFP8Scales,
        DelayedFP8Weight,
    )

    projection = DelayedFP8Projections((DelayedFP8Weight("cpu"),), "cpu")
    scales = DelayedFP8Scales([projection])
    return (
        scales,
        projection.input_scale,
        projection.weights[0].scale,
        projection.grad_scales[0],
    )


class _StandInScales:
    """Local maxima the test sets; saturation is the largest pooled one."""

    def __init__(self, maxima):
        self.local = torch.tensor(maxima)
        self.updates = 0

    def maxima(self):
        return self.local.clone()

    def saturation(self, maxima):
        return maxima.amax()

    def update(self, maxima):
        self.updates += 1


def _pool_maxima(rank, world, out_dir):
    scales, inputs, weight, gradient = _fp8_scales()
    runner, window = _runner(scales)
    inputs.value.fill_(1.0)
    inputs.initialized = True
    inputs.amax[0] = 448 * (rank + 1)
    weight.value.fill_(2.0)
    weight.initialized = True
    weight.amax[1] = 448 * (world - rank)
    # Only the first rank ran the projection whose gradient this scales; rank 1
    # still holds the uninitialized 1/448 placeholder, which must not inflate
    # saturation when rank 0 experienced no clamping (1792 / (4 * 448) == 1).
    if rank == 0:
        gradient.value.fill_(4.0)
        gradient.initialized = True
        gradient.amax[2] = 448 * 4
    metrics = run_window(runner, window, StepContext(accumulation_steps=1))
    return (
        inputs.value.item(),
        weight.value.item(),
        gradient.value.item(),
        gradient.initialized,
        metrics.materialize()["fp8/max_saturation"],
    )


def _pool_single_rank_nan(rank, world, out_dir):
    scales = _StandInScales([0.5, float("nan") if rank == world - 1 else 1.0])
    runner, window = _runner(scales)
    try:
        run_window(runner, window, StepContext(accumulation_steps=1))
    except FloatingPointError:
        return ("raised", scales.updates)
    return ("ok", scales.updates)


class DelayedScalesTest(unittest.TestCase):
    def test_step_reports_saturation_and_refuses_a_non_finite_maximum(self):
        scales = _StandInScales([0.5, 2.0])
        runner, window = _runner(scales)
        metrics = run_window(runner, window, StepContext(accumulation_steps=1))
        self.assertEqual(metrics.materialize()["fp8/max_saturation"], 2.0)
        self.assertEqual(scales.updates, 1)
        for value in (float("inf"), float("nan")):
            with self.subTest(maximum=value):
                scales = _StandInScales([0.5, value])
                runner, window = _runner(scales)
                with self.assertRaisesRegex(FloatingPointError, "non-finite"):
                    run_window(runner, window, StepContext(accumulation_steps=1))
                self.assertEqual(scales.updates, 0)

    @requires_triton
    def test_a_weight_projected_from_two_inputs_is_pooled_once(self):
        from specforge.modeling.draft.layers.fp8_triton import (
            DelayedFP8Projections,
            DelayedFP8Scales,
            DelayedFP8Weight,
        )

        # Like k_proj, read by the hidden states and by the target context.
        query, key = DelayedFP8Weight("cpu"), DelayedFP8Weight("cpu")
        hidden = DelayedFP8Projections((query, key), "cpu")
        context = DelayedFP8Projections((key,), "cpu")
        scales = DelayedFP8Scales([hidden, context])
        self.assertEqual(scales.weights, [query, key])
        self.assertEqual(
            scales.scales,
            [
                query.scale,
                key.scale,
                hidden.input_scale,
                *hidden.grad_scales,
                context.input_scale,
                *context.grad_scales,
            ],
        )

    @requires_triton
    def test_saturation_is_the_maximum_over_the_range_its_scale_covers(self):
        scales, inputs, weight, gradient = _fp8_scales()
        inputs.value.fill_(0.5)
        maxima = torch.zeros(3)
        maxima[1] = 448
        maxima[2] = 0.5
        self.assertEqual(scales.saturation(maxima).item(), 2.0)
        # A tiny initial scale paired with a large finite spike stays finite.
        gradient.value.fill_(1e-12 / 448.0)
        maxima[2] = 1e28
        self.assertTrue(scales.saturation(maxima).isfinite())
        maxima[0] = float("inf")
        self.assertFalse(scales.saturation(maxima).isfinite())

    @requires_triton
    @unittest.skipUnless(
        dist.is_available() and dist.is_gloo_available(), "requires Gloo"
    )
    def test_optimizer_step_pools_each_maximum_across_ranks(self):
        self.assertEqual(spawn_gloo(_pool_maxima), [(2, 2, 4, True, 2.0)] * 2)
        self.assertEqual(spawn_gloo(_pool_single_rank_nan), [("raised", 0)] * 2)

    @requires_triton
    def test_a_pooled_maximum_sets_a_scale_this_rank_has_not_used(self):
        scales, inputs, weight, gradient = _fp8_scales()
        # Pooled from another rank: nothing here has been used yet.
        maxima = torch.zeros(3)
        maxima[scales.scales.index(inputs)] = 896
        scales.update(maxima)
        self.assertTrue(inputs.initialized)
        self.assertEqual(inputs.value, 2)
        # A scale no rank used still waits for its first use.
        self.assertFalse(weight.initialized)
        self.assertFalse(gradient.initialized)

    @requires_triton
    def test_evaluation_and_resume_preserve_training_scales(self):
        scales, inputs, weight, gradient = _fp8_scales()
        runner, _ = _runner(scales)
        inputs.initialized = True
        inputs.amax[0] = 448
        gradient.amax[2] = 896
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with runner.evaluation():
                inputs.amax.fill_(1e6)
                gradient.amax.fill_(1e6)
                weight.initialized = True
                weight.value.fill_(42)
                raise RuntimeError("interrupted")
        scales.update(scales.maxima())
        self.assertEqual(inputs.value, 1)
        self.assertEqual(gradient.value, 2)
        self.assertAlmostEqual(weight.value.item(), 1 / 448)
        saved = runner.checkpoint_state()
        self.assertFalse(any("delayed_scales" in k for k in saved.draft))
        inputs.value.zero_()
        restored_scales, *restored = _fp8_scales()
        resumed, _ = _runner(restored_scales)
        resumed.load_resume(saved.rank)
        self.assertEqual([s.initialized for s in restored], [True, False, True])
        torch.testing.assert_close(
            torch.stack([s.value for s in restored]), torch.tensor([1, 1 / 448, 2])
        )
        # A weights-only step-0 checkpoint has no rank state to restore.
        resumed.load_resume({})
        self.assertEqual(restored[0].value, 1)
