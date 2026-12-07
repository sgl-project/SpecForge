"""The MoE balancer through the step runner: one rank, and two ranks under DDP, FSDP1 and FSDP2."""

import contextlib
import tempfile
import unittest
from dataclasses import replace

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
from tests.test_config.draft_fixtures import draft_config
from tests.test_modeling.test_canonical_dspark import moe_model_config
from tests.test_modeling.test_draft_moe_ffn import expert_spec, moe_spec, router_spec
from tests.test_runtime._fixtures import on_host_fsdp1, spawn_gloo

_GLOO = dist.is_available() and dist.is_gloo_available()
RATE = 0.01


class CountingRunner(DataParallelRunner):
    """Keeps what each training forward returned, to check pooled counts and loss terms."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.counts = []
        self.denominators = []
        self.aux_ratios = []
        self.terms = []

    def _forward(self, batch, ctx, **replay):
        result = super()._forward(batch, ctx, **replay)
        if self.program.training:
            self.counts.append(result.statistics[EXPERT_COUNTS])
            self.denominators.append(result.denominator.detach().clone())
            if "moe_balance" in result.ratios:
                num, den = result.ratios["moe_balance"]
                self.aux_ratios.append((num.detach().clone(), den.detach().clone()))
            if result.terms:
                self.terms.append(
                    tuple(
                        (c, n.detach().clone(), d.detach().clone())
                        for c, n, d in result.terms
                    )
                )
        return result


def dflash_moe_config():
    base = draft_config(target_bindings=(), target_logit_transform=None)
    node = moe_spec(experts=expert_spec(16), router=router_spec(expert_bias=True))
    return replace(
        base,
        mlp_configs={"moe": node},
        layer_configs={
            name: replace(layer, mlp="moe")
            for name, layer in base.layer_configs.items()
        },
    )


def balanced_runtime(seed=0, *, coefficient=0.0, rate=RATE):
    """A DSpark MoE draft with balancing configured, the same on every rank for `seed`."""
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
        options={"num_anchors": 2, "bias_update_rate": rate},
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

    def test_dflash_window_aux_loss_matches_weighted_ratio_across_microbatches(self):
        coef = 0.05
        torch.manual_seed(0)
        config = dflash_moe_config()
        model = build_draft_model(config)
        runtime = build_objective_model(
            model,
            options={"num_anchors": 2},
            target_head=nn.Linear(32, config.vocab_size, bias=False),
            loss={"terms": {"moe_balance": {"coefficient": coef}}},
        )
        backend = FSDPTrainingBackend(ParallelConfig())
        backend.prepare_model(runtime, wrap=False)
        backend.set_optimizer(torch.optim.SGD(runtime.parameters(), lr=0.0))
        runner = CountingRunner(runtime, backend, program_spec(runtime))
        torch.manual_seed(11)
        wide = training_batch(config)
        narrow = {
            **training_batch(config),
            "loss_mask": torch.tensor([[0, 0, 0, 0, 1, 1, 0, 0, 0]]),
        }
        window = [
            TrainBatch(["wide"], "dflash", wide),
            TrainBatch(["narrow"], "dflash", narrow),
        ]
        metrics = run_window(
            runner,
            window,
            StepContext(global_step=1, total_steps=10, accumulation_steps=2),
        ).materialize()
        d0, d1 = (d.item() for d in runner.denominators)
        self.assertNotEqual(d0, d1)
        (n0, r0), (n1, r1) = runner.aux_ratios
        self.assertAlmostEqual(r0.item(), d0, places=5)
        self.assertAlmostEqual(r1.item(), d1, places=5)
        v0, v1 = (n0 / r0).item(), (n1 / r1).item()
        self.assertNotAlmostEqual(v0, v1, places=4)
        expected_weighted = (v0 * d0 + v1 * d1) / (d0 + d1)
        self.assertAlmostEqual(metrics["moe_balance"], expected_weighted, places=5)
        self.assertAlmostEqual(
            metrics["loss"],
            metrics["ce_loss"] + coef * metrics["moe_balance"],
            places=5,
        )


def _balanced_worker(rank, world, workdir, mode, coefficient=0.0, rate=RATE):
    sharding = "NO_SHARD" if mode == "ddp" else "SHARD_GRAD_OP"
    runtime_name = "fsdp2" if mode == "fsdp2" else "fsdp"
    backend_cls = FSDP2TrainingBackend if mode == "fsdp2" else FSDPTrainingBackend
    config, runtime, router = balanced_runtime(
        coefficient=coefficient, rate=rate
    )  # the same weights on every rank
    initial_weight = router.weight.detach().cpu().clone()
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
    expected_loss = None
    if coefficient:
        microbatch_base = []
        for mb_terms in runner.terms:
            mb_loss = 0.0
            for term_coef, num, den in mb_terms[:-1]:
                num_sum = num.clone()
                den_sum = den.clone()
                dist.all_reduce(num_sum)
                dist.all_reduce(den_sum)
                mb_loss += term_coef * (num_sum / den_sum.clamp(min=1)).item()
            microbatch_base.append(mb_loss)
        expected_loss = (
            sum(microbatch_base) / len(microbatch_base)
            + coefficient * materialized["moe_balance"]
        )
    # Evaluate the same batch on both ranks to verify identical updated weights.
    eval_batch = batches(config, 999, count=1)[0]
    with runner.evaluation():
        torch.manual_seed(999)
        eval_result = runner.evaluate(eval_batch, StepContext())
    eval_moe_balance = None
    if "moe_balance" in eval_result.ratios:
        ev_num, ev_den = eval_result.ratios["moe_balance"]
        eval_moe_balance = (ev_num / ev_den).item()
    state = (
        runner.checkpoint_state()
    )  # rank 0 gathers the draft; bias & router live in it
    ckpt_bias = None
    weight_changed = None
    if rank == 0:
        bias_key = next(key for key in state.draft if key.endswith("gate.expert_bias"))
        ckpt_bias = state.draft[bias_key].detach().cpu().tolist()
        weight_key = next(key for key in state.draft if key.endswith("gate.weight"))
        ckpt_weight = state.draft[weight_key].detach().cpu()
        weight_changed = not torch.allclose(ckpt_weight, initial_weight)
    return {
        "pooled": pooled.tolist(),
        "bias": router.expert_bias.detach().cpu().tolist(),
        "step_balance": materialized["moe/step_balance"],
        "loss": materialized["loss"],
        "expected_loss": expected_loss,
        "moe_balance": materialized.get("moe_balance"),
        "eval_loss": eval_result.loss.item(),
        "eval_moe_balance": eval_moe_balance,
        "ckpt_bias": ckpt_bias,
        "weight_changed": weight_changed,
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

    def _assert_aux_reports_agree(self, first, second):
        self.assertEqual(first["pooled"], second["pooled"])
        self.assertEqual(first["bias"], second["bias"])
        self.assertIsNotNone(first["moe_balance"])
        self.assertGreater(first["moe_balance"], 0.0)
        self.assertAlmostEqual(first["moe_balance"], second["moe_balance"], places=6)
        self.assertAlmostEqual(first["loss"], second["loss"], places=5)
        self.assertAlmostEqual(first["loss"], first["expected_loss"], places=5)
        self.assertTrue(first["weight_changed"])
        self.assertAlmostEqual(first["eval_loss"], second["eval_loss"], places=5)
        self.assertAlmostEqual(
            first["eval_moe_balance"], second["eval_moe_balance"], places=5
        )

    def test_two_ranks_agree_on_the_balance_term_and_bias(self):
        for mode in ("ddp", "fsdp1", "fsdp2"):
            with self.subTest(mode=mode):
                with tempfile.TemporaryDirectory(
                    prefix=f"moe_balance_aux_{mode}_"
                ) as workdir:
                    reports = spawn_gloo(_balanced_worker, mode, 0.05, workdir=workdir)
                first, second = reports
                self._assert_aux_reports_agree(first, second)
                torch.testing.assert_close(
                    torch.tensor(first["bias"]),
                    sign_step(torch.tensor(first["pooled"])),
                )

    def test_two_ranks_aux_only_updates_router_weight_without_moving_bias(self):
        for mode in ("ddp", "fsdp1", "fsdp2"):
            with self.subTest(mode=mode):
                with tempfile.TemporaryDirectory(
                    prefix=f"moe_balance_aux_only_{mode}_"
                ) as workdir:
                    reports = spawn_gloo(
                        _balanced_worker, mode, 0.05, 0.0, workdir=workdir
                    )
                first, second = reports
                self._assert_aux_reports_agree(first, second)
                self.assertEqual(first["bias"], [0.0] * len(first["bias"]))


if __name__ == "__main__":
    unittest.main()
