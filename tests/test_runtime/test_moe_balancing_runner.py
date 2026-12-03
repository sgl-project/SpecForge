"""The MoE balancer through the step runner: one rank, and two ranks under DDP, FSDP1 and FSDP2."""

import contextlib
import tempfile
import unittest

import torch
import torch.distributed as dist
from torch import nn

from specforge.algorithms.objectives import build_objective_model
from specforge.algorithms.objectives.moe_balance import (
    BALANCE_LOAD,
    EXPERT_COUNTS,
    dispatch_balance,
)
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
        self.counts, self.prepasses, self.results, self.loads = [], [], [], []

    def _forward(self, batch, ctx, **replay):
        result = super()._forward(batch, ctx, **replay)
        if replay.get("prepass"):
            self.prepasses.append(result)
        elif self.program.training:
            self.counts.append(result.statistics[EXPERT_COUNTS])
            self.results.append(result)
        return result

    def forward_backward(self, batch, ctx, *, is_boundary):
        if BALANCE_LOAD in ctx.replay_values:
            self.loads.append(ctx.replay_values[BALANCE_LOAD])
        return super().forward_backward(batch, ctx, is_boundary=is_boundary)


def balanced_runtime(seed=0, **options):
    """A DSpark MoE draft with bias balancing on, the same on every rank for `seed`."""
    coefficient = options.pop("coefficient", 0.0)
    torch.manual_seed(seed)
    config = moe_model_config()
    model = build_draft_model(config)
    runtime = build_objective_model(
        model,
        options={"num_anchors": 2, "bias_update_rate": RATE, **options},
        loss={"terms": {"moe_balance": {"coefficient": coefficient}}},
        target_head=nn.Linear(32, config.vocab_size, bias=False),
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

    def test_batch_wise_pools_the_window_in_a_prepass_and_replays_it(self):
        config, runtime, router = balanced_runtime(
            aux_loss_type="batch_wise", coefficient=0.5
        )
        backend = FSDPTrainingBackend(ParallelConfig())
        backend.prepare_model(runtime, wrap=False)
        backend.set_optimizer(torch.optim.SGD(runtime.parameters(), lr=0.0))
        runner = CountingRunner(runtime, backend, program_spec(runtime))
        self.assertEqual(runner.spec.replay_statistics, (BALANCE_LOAD,))
        window = batches(config, 1)
        ctx = StepContext(global_step=1, total_steps=10, accumulation_steps=2)
        initial_rng = torch.get_rng_state().clone()
        before = router.expert_bias.clone()
        metrics = run_window(runner, window, ctx).materialize()
        # Two prepasses pooled into one load, then two replays that saw it.
        self.assertEqual((len(runner.prepasses), len(runner.results)), (2, 2))
        pooled = sum(r.statistics[BALANCE_LOAD] for r in runner.prepasses)
        self.assertEqual(len(runner.loads), 2)
        for load in runner.loads:
            self.assertTrue(torch.equal(load, pooled))
        # The replay drew the same anchors as its prepass: the same counts.
        for prepass, replay in zip(runner.prepasses, runner.results):
            self.assertTrue(
                torch.equal(
                    prepass.statistics[BALANCE_LOAD], replay.statistics[EXPERT_COUNTS]
                )
            )
        torch.testing.assert_close(router.expert_bias - before, sign_step(pooled))
        self.assertAlmostEqual(
            metrics["moe/step_balance"], dispatch_balance(pooled).item(), places=5
        )
        # The first replay equals a forward from the window's generator state with the pooled load.
        with torch.random.fork_rng():
            torch.set_rng_state(initial_rng)
            runtime.train()
            expected = runtime(
                window[0].tensors, step=1, total_steps=10, **{BALANCE_LOAD: pooled}
            )
        torch.testing.assert_close(
            runner.results[0].ratios["moe_balance"][0],
            expected.ratios["moe_balance"][0],
        )
        self.assertGreater(expected.ratios["moe_balance"][0].item(), 0.0)
        # Evaluation balances against its own load and reports no statistic.
        with runner.evaluation():
            result = runner.evaluate(batches(config, 3, count=1)[0], StepContext())
        self.assertIn("moe_balance", result.ratios)
        self.assertEqual(result.statistics, {})


def _balanced_worker(
    rank, world, workdir, mode, aux_loss_type="microbatch_wise", coefficient=0.0
):
    sharding = "NO_SHARD" if mode == "ddp" else "SHARD_GRAD_OP"
    runtime_name = "fsdp2" if mode == "fsdp2" else "fsdp"
    backend_cls = FSDP2TrainingBackend if mode == "fsdp2" else FSDPTrainingBackend
    config, runtime, router = balanced_runtime(  # the same weights on every rank
        aux_loss_type=aux_loss_type, coefficient=coefficient
    )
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
    report = {
        "pooled": pooled.tolist(),
        "bias": router.expert_bias.detach().cpu().tolist(),
        "step_balance": materialized["moe/step_balance"],
        "ckpt_bias": ckpt_bias,
        "aux": materialized.get("moe_balance"),
    }
    if runner.spec.replay_statistics:
        # batch_wise: the window's prepass counts over both ranks reached every replay.
        load = sum(result.statistics[BALANCE_LOAD] for result in runner.prepasses)
        dist.all_reduce(load)
        report["load"] = load.tolist()
        report["replays_saw_the_load"] = len(runner.loads) == 2 and all(
            torch.equal(seen, load) for seen in runner.loads
        )
        report["replays_recount_the_prepass"] = all(
            torch.equal(p.statistics[BALANCE_LOAD], q.statistics[EXPERT_COUNTS])
            for p, q in zip(runner.prepasses, runner.results)
        )
    return report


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

    def test_two_ranks_pool_the_balance_load_for_batch_wise(self):
        for mode in ("ddp", "fsdp1", "fsdp2"):
            with self.subTest(mode=mode):
                with tempfile.TemporaryDirectory(
                    prefix=f"moe_batch_wise_{mode}_"
                ) as workdir:
                    reports = spawn_gloo(
                        _balanced_worker, mode, "batch_wise", 0.5, workdir=workdir
                    )
                self.assertEqual(len(reports), 2)
                first, second = reports
                self.assertEqual(first["load"], second["load"])
                self.assertEqual(
                    first["load"], first["pooled"]
                )  # the replay recounts it
                for report in reports:
                    self.assertTrue(report["replays_saw_the_load"])
                    self.assertTrue(report["replays_recount_the_prepass"])
                    self.assertGreater(report["aux"], 0.0)
                self.assertAlmostEqual(first["aux"], second["aux"], places=5)
                self.assertEqual(first["bias"], second["bias"])
                torch.testing.assert_close(
                    torch.tensor(first["bias"]),
                    sign_step(torch.tensor(first["pooled"])),
                )


if __name__ == "__main__":
    unittest.main()
