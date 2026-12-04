"""The MoE balancer through the step runner: one rank, and two ranks under DDP, FSDP1 and FSDP2."""

import contextlib
import tempfile
import unittest

import torch
import torch.distributed as dist
from torch import nn

from specforge.algorithms.objectives import build_objective_model
from specforge.algorithms.objectives.moe_balance import EXPERT_COUNTS, dispatch_balance
from specforge.modeling import build_draft_model
from specforge.modeling.draft.layers.mlp import MoEFFN
from specforge.runtime.contracts import TrainBatch
from specforge.training.backend import FSDPTrainingBackend, ParallelConfig
from specforge.training.backends.fsdp2 import FSDP2TrainingBackend
from specforge.training.contracts import (
    OptimizerSpec,
    PrecisionSpec,
    SchedulerSpec,
    StepContext,
)
from specforge.training.frame import run_window
from specforge.training.program import program_spec
from specforge.training.runner import DataParallelRunner
from tests.test_algorithms.test_objectives import training_batch
from tests.test_modeling.test_canonical_dspark import moe_model_config
from tests.test_runtime._fixtures import on_host_fsdp1, spawn_gloo

_GLOO = dist.is_available() and dist.is_gloo_available()
RATE = 0.01


class CountingRunner(DataParallelRunner):
    """Keeps what each training forward returned, to check the pooled counts against."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.counts = []

    def _forward(self, batch, ctx, **replay):
        result = super()._forward(batch, ctx, **replay)
        if self.program.training:
            self.counts.append(result.statistics[EXPERT_COUNTS])
        return result


def balanced_runtime(seed=0, *, coefficient=0.0):
    """A DSpark MoE draft with bias balancing on, the same on every rank for `seed`."""
    torch.manual_seed(seed)
    config = moe_model_config()
    model = build_draft_model(config)
    loss = (
        {"terms": {"moe_balance": {"coefficient": coefficient}}}
        if coefficient
        else None
    )
    runtime = build_objective_model(
        model,
        options={"num_anchors": 2, "bias_update_rate": RATE},
        target_head=nn.Linear(32, config.vocab_size, bias=False),
        loss=loss,
    )
    (layer,) = [m for m in model.modules() if isinstance(m, MoEFFN)]
    return config, runtime, layer.gate


def batches(config, seed, count=2):
    torch.manual_seed(seed)
    return [
        TrainBatch([f"s{seed}-{index}"], "dspark", training_batch(config))
        for index in range(count)
    ]


def sign_step(pooled):
    load = pooled.float()
    delta = RATE * torch.sign(load.mean() - load)
    return delta - delta.mean()


class MoEBalancingRunnerTest(unittest.TestCase):
    def test_a_window_moves_the_bias_once_and_evaluation_leaves_it(self):
        config, runtime, router = balanced_runtime()
        backend = FSDPTrainingBackend(ParallelConfig())
        backend.prepare_model(runtime, wrap=False)
        backend.set_optimizer(torch.optim.SGD(runtime.parameters(), lr=0.0))
        runner = CountingRunner(runtime, backend, program_spec(runtime))
        self.assertEqual(runner.spec.after_step_statistics, (EXPERT_COUNTS,))
        ctx = StepContext(global_step=1, total_steps=10, accumulation_steps=2)
        for seed in (1, 2):  # two windows: each moves the bias on its own counts
            before = router.expert_bias.clone()
            metrics = run_window(runner, batches(config, seed), ctx).materialize()
            pooled = runner.counts[-2] + runner.counts[-1]
            torch.testing.assert_close(router.expert_bias - before, sign_step(pooled))
            self.assertAlmostEqual(
                metrics["moe/step_balance"], dispatch_balance(pooled).item(), places=5
            )
        self.assertEqual(len(runner.counts), 4)
        before = router.expert_bias.clone()
        with runner.evaluation():
            result = runner.evaluate(batches(config, 3, count=1)[0], StepContext())
        self.assertEqual(result.statistics, {})  # an evaluation forward reports none
        torch.testing.assert_close(router.expert_bias, before)
        self.assertEqual(len(runner.counts), 4)


def _balanced_worker(rank, world, workdir, mode, coefficient=0.0):
    sharding = "NO_SHARD" if mode == "ddp" else "SHARD_GRAD_OP"
    runtime_name = "fsdp2" if mode == "fsdp2" else "fsdp"
    backend_cls = FSDP2TrainingBackend if mode == "fsdp2" else FSDPTrainingBackend
    config, runtime, router = balanced_runtime(
        coefficient=coefficient
    )  # the same weights on every rank
    backend = backend_cls(
        ParallelConfig(
            world_size=world,
            sharding_strategy=sharding,
            fsdp_process_group=dist.group.WORLD,
        ),
        optimizer_spec=OptimizerSpec(kind="adamw", lr=1e-2),
        scheduler_spec=SchedulerSpec(kind="constant", total_steps=10, warmup_ratio=0.0),
        max_grad_norm=1.0,
        precision=PrecisionSpec.resolve(
            runtime=runtime_name,
            model_dtype=torch.float32,
            sharding_strategy=sharding,
        ),
    )
    with on_host_fsdp1() if mode == "fsdp1" else contextlib.nullcontext():
        wrapped = backend.prepare_model(runtime, frozen_modules=runtime.frozen_modules)
    runner = CountingRunner(wrapped, backend, program_spec(runtime))
    window = batches(config, 100 + rank)  # different tokens on each rank
    metrics = run_window(runner, window, StepContext(accumulation_steps=2))
    materialized = metrics.materialize()
    pooled = runner.counts[0] + runner.counts[1]
    dist.all_reduce(pooled)  # what the runner summed: both ranks, both micro-batches
    state = runner.checkpoint_state()  # rank 0 gathers the draft; the bias is in it
    ckpt_bias = None
    if rank == 0:
        bias_key = next(key for key in state.draft if key.endswith("gate.expert_bias"))
        ckpt_bias = state.draft[bias_key].detach().cpu().tolist()
    return {
        "pooled": pooled.tolist(),
        "bias": router.expert_bias.detach().cpu().tolist(),
        "step_balance": materialized["moe/step_balance"],
        "moe_balance": materialized.get("moe_balance"),
        "ckpt_bias": ckpt_bias,
    }


@unittest.skipUnless(_GLOO, "requires torch.distributed gloo backend")
class MoEBalancingTwoRankTest(unittest.TestCase):
    def test_two_ranks_pool_the_counts_and_move_the_same_bias(self):
        for mode in ("ddp", "fsdp1", "fsdp2"):
            with self.subTest(mode=mode):
                with tempfile.TemporaryDirectory(
                    prefix=f"moe_balance_{mode}_"
                ) as workdir:
                    reports = spawn_gloo(_balanced_worker, mode, workdir=workdir)
                self.assertEqual(len(reports), 2)
                first, second = reports
                self.assertEqual(first["pooled"], second["pooled"])
                self.assertEqual(first["bias"], second["bias"])
                pooled = torch.tensor(first["pooled"])
                self.assertGreater(pooled.sum().item(), 0)
                torch.testing.assert_close(
                    torch.tensor(first["bias"]), sign_step(pooled)
                )
                self.assertEqual(first["ckpt_bias"], first["bias"])
                for report in reports:
                    self.assertAlmostEqual(
                        report["step_balance"],
                        dispatch_balance(pooled).item(),
                        places=5,
                    )

    def test_two_ranks_agree_on_the_balance_term_and_bias(self):
        for mode in ("ddp", "fsdp1", "fsdp2"):
            with self.subTest(mode=mode):
                with tempfile.TemporaryDirectory(
                    prefix=f"moe_balance_aux_{mode}_"
                ) as workdir:
                    reports = spawn_gloo(_balanced_worker, mode, 0.05, workdir=workdir)
                first, second = reports
                self.assertEqual(first["pooled"], second["pooled"])
                self.assertEqual(first["bias"], second["bias"])
                self.assertIsNotNone(first["moe_balance"])
                self.assertGreater(first["moe_balance"], 0.0)
                self.assertAlmostEqual(
                    first["moe_balance"], second["moe_balance"], places=6
                )
                torch.testing.assert_close(
                    torch.tensor(first["bias"]),
                    sign_step(torch.tensor(first["pooled"])),
                )


if __name__ == "__main__":
    unittest.main()
