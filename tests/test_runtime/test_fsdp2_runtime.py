"""The FSDP2 runtime: fp32 masters, bf16 compute, fp32 gradient accumulation,
direct registry-built optimizers/schedulers, and conformance checks."""

from __future__ import annotations

import copy
import os
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor

from specforge.algorithms.objectives import build_objective_model
from specforge.config import Config
from specforge.modeling import build_draft_model
from specforge.optimizer import (
    _OPTIMIZERS,
    FSDP2_OPTIMIZER_FORMAT_KEY,
    BF16Optimizer,
    local_tensor,
    register_optimizer,
)
from specforge.runtime.contracts import TrainBatch
from specforge.training.backend import FSDPTrainingBackend, ParallelConfig
from specforge.training.backends.fsdp2 import FSDP2TrainingBackend, _store_in_fp32
from specforge.training.contracts import (
    OptimizerSpec,
    PrecisionSpec,
    SchedulerSpec,
    StepContext,
)
from specforge.training.frame import run_window
from specforge.training.program import program_spec
from specforge.training.runner import DataParallelRunner
from tests.test_algorithms.test_objectives import configurations, training_batch
from tests.test_runtime._fixtures import (
    gloo_single_rank,
    on_host_fsdp1,
    spawn_gloo,
    train_window,
)
from tests.test_runtime.conformance import (
    KitProgram,
    ProtocolChecks,
    batch,
    reference_runner,
)

_GLOO = dist.is_available() and dist.is_gloo_available()
_FSDP2_BF16 = PrecisionSpec.resolve(runtime="fsdp2", model_dtype=torch.bfloat16)
_FSDP2_FP32 = PrecisionSpec.resolve(runtime="fsdp2", model_dtype=torch.float32)


def _opt_spec(**overrides):
    defaults = dict(kind="adamw", lr=1e-3, weight_decay=0.0)
    defaults.update(overrides)
    return OptimizerSpec(**defaults)


def _sched_spec(**overrides):
    defaults = dict(kind="cosine", total_steps=10, warmup_ratio=0.0)
    defaults.update(overrides)
    return SchedulerSpec(**defaults)


def _program(dtype=torch.bfloat16):
    """A DFlash program built as ``build_bundle`` builds one: one dtype, and the
    bound tables and the teacher head declared frozen."""
    config = next(c for c in configurations() if c.architecture == "DFlashDraftModel")
    torch.manual_seed(0)
    draft = build_draft_model(config, dtype=dtype)
    bound = [draft.get_submodule(name) for name in config.target_bindings]
    for module in bound:
        module.load_target_weight(
            torch.randn(config.vocab_size, config.hidden_size, dtype=dtype)
        )
    width = training_batch(config)["target_last_hidden_states"].shape[-1]
    head = nn.Linear(width, config.vocab_size, bias=False, dtype=dtype)
    return build_objective_model(draft, target_head=head, frozen_modules=bound + [head])


def _batches(program, count, seed):
    torch.manual_seed(seed)
    config = program.draft_model.config.draft
    out = []
    for index in range(count):
        tensors = training_batch(config)
        out.append(TrainBatch([f"{seed}-{index}"], "dflash", tensors))
    return out


def _runner(
    program,
    sharding,
    *,
    opt_spec=None,
    sched_spec=None,
    max_grad_norm=1.0,
    retain_reference_layout=False,
):
    backend = FSDP2TrainingBackend(
        ParallelConfig(sharding_strategy=sharding, fsdp_process_group=dist.group.WORLD),
        optimizer_spec=opt_spec or _opt_spec(),
        scheduler_spec=sched_spec or _sched_spec(),
        max_grad_norm=max_grad_norm,
        precision=_FSDP2_BF16,
    )
    spec = program_spec(program)
    wrapped = backend.prepare_model(
        program,
        optimizer_target=program.draft_model,
        frozen_modules=program.frozen_modules,
        blocks=spec.partition.blocks,
        retain_reference_layout=retain_reference_layout,
    )
    return DataParallelRunner(wrapped, backend, spec), backend


def _worker(rank, world, out_dir, sharding):
    del world
    backend = None
    try:
        torch.manual_seed(0)
        program = _program()
        bound = {
            name: program.draft_model.get_submodule(name).weight.dtype
            for name in program.draft_model.config.draft.target_bindings
        }
        runner, backend = _runner(program, sharding)
        report = {"bound_dtypes": bound}
        report["optimizer_type"] = type(backend.optimizer).__name__
        report["fresh_has_reference_layout"] = backend._reference_layout is not None
        report["trainable_dtypes"] = sorted(
            {str(p.dtype) for p in program.draft_model.parameters() if p.requires_grad}
        )
        report["bound_after"] = {
            name: program.draft_model.get_submodule(name).weight.dtype for name in bound
        }
        report["bound_is_plain"] = all(
            type(program.draft_model.get_submodule(name).weight) is nn.Parameter
            for name in bound
        )
        metrics = []
        for window in range(2):
            batches = _batches(program, 2, seed=100 * window + rank)
            metrics.append(train_window(runner, batches))
        report["losses"] = [m.loss for m in metrics]
        report["grad_norms"] = [float(m.grad_norm) for m in metrics]
        state = backend.state_dict()
        # What the generator draws next: a resumed run must draw the same.
        report["rng_draw"] = torch.rand(4)
        if rank == 0:
            report["model_dtypes"] = sorted(
                {
                    str(value.dtype)
                    for name, value in state["model"].items()
                    if name.startswith("draft_model.") and value.is_floating_point()
                }
            )
        torch.save(state, os.path.join(out_dir, f"state{rank}.pt"))
        # One more window, kept to compare with a resumed run.
        batches = _batches(program, 2, seed=300 + rank)
        report["next_loss"] = train_window(runner, batches).loss
        report["next_weights"] = {
            name: value.full_tensor().detach().clone()
            for name, value in program.draft_model.named_parameters()
            if value.requires_grad
        }
        return report
    finally:
        if backend is not None:
            backend.close()


def _resume_worker(rank, world, out_dir, sharding):
    del world
    backend = None
    try:
        torch.manual_seed(0)
        program = _program()
        saved = torch.load(os.path.join(out_dir, f"state{rank}.pt"), weights_only=False)
        shared = torch.load(os.path.join(out_dir, "state0.pt"), weights_only=False)
        # Draft weights load before the wrap, as the trainer does; the masters
        # come back with this rank's optimizer state.
        program.load_state_dict(shared["model"], strict=False)
        runner, backend = _runner(program, sharding)
        backend.load_state_dict({"optimizer": saved["optimizer"], "rng": saved["rng"]})
        report = {"rng_draw": torch.rand(4)}
        batches = _batches(program, 2, seed=300 + rank)
        report["next_loss"] = train_window(runner, batches).loss
        report["next_weights"] = {
            name: value.full_tensor().detach().clone()
            for name, value in program.draft_model.named_parameters()
            if value.requires_grad
        }
        return report
    finally:
        if backend is not None:
            backend.close()


def _reference_backend(sharding, *, opt_spec=None):
    return FSDPTrainingBackend(
        ParallelConfig(sharding_strategy=sharding, fsdp_process_group=dist.group.WORLD),
        precision=PrecisionSpec.resolve(
            runtime="fsdp", model_dtype=torch.bfloat16, sharding_strategy=sharding
        ),
        optimizer_spec=opt_spec or _opt_spec(),
        scheduler_spec=_sched_spec(),
        max_grad_norm=1.0,
    )


def _written(backend, shapes):
    """What the reference wrote, whole, from the writer's own shards."""
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    optimizer = backend.optimizer
    spans = {}
    for unit in backend.module.modules():
        if isinstance(unit, FSDP) and unit._handle is not None:
            flat = unit._handle.flat_param
            for param, info in zip(flat._params, flat._shard_param_infos):
                spans[id(param)] = (
                    (info.intra_param_start_idx, info.intra_param_end_idx + 1)
                    if info.in_shard
                    else None
                )
    mine = []
    for param, master in zip(optimizer.model_params, optimizer.fp32_params):
        span = spans.get(id(param), (0, param.numel())) if spans else (0, param.numel())
        state = optimizer.optimizer.state.get(master, {})
        mine.append((tuple(param.shape) if not spans else None, span, master, state))
    everyone = [None] * dist.get_world_size()
    dist.all_gather_object(everyone, mine, group=dist.group.WORLD)
    if dist.get_rank() != 0:
        return None
    whole = []
    for index, shape in enumerate(shapes):
        numel = int(torch.Size(shape).numel())
        master = torch.zeros(numel)
        moments = {name: torch.zeros(numel) for name in ("exp_avg", "exp_avg_sq")}
        steps = set()
        for rank_parts in everyone:
            _, span, values, state = rank_parts[index]
            if span is None:
                continue
            master[span[0] : span[1]] = values.reshape(-1)
            if state:
                steps.add(float(state["step"]))
                for name in moments:
                    moments[name][span[0] : span[1]] = state[name].reshape(-1)
        whole.append(
            {
                "master": master.view(shape),
                "step": steps.pop() if steps else None,
                **{name: value.view(shape) for name, value in moments.items()},
            }
        )
    holds_nothing = any(
        rank_parts[index][1] is None
        for rank_parts in everyone
        for index in range(len(shapes))
    )
    return {"whole": whole, "some_rank_holds_no_slice": holds_nothing}


def _reference_worker(rank, world, out_dir, sharding, policy="default"):
    """Train with the reference runtime and write its optimizer state."""
    del world
    torch.manual_seed(0)
    program = _program()
    shapes = [p.shape for p in program.draft_model.parameters() if p.requires_grad]
    opt_spec = _opt_spec(
        weight_decay=0.05 if policy == "no_decay_1d" else 0.0,
        param_group_policy=policy,
    )
    backend = _reference_backend(sharding, opt_spec=opt_spec)
    spec = program_spec(program)
    with on_host_fsdp1():
        wrapped = backend.prepare_model(
            program,
            optimizer_target=program.draft_model,
            frozen_modules=program.frozen_modules,
            blocks=spec.partition.blocks,
        )
    runner = DataParallelRunner(wrapped, backend, spec)
    for window in range(2):
        train_window(runner, _batches(program, 2, seed=50 * window + rank))
    torch.save(
        {
            "saved": backend.optimizer.state_dict(),
            "written": _written(backend, shapes),
            "group_wds": [
                g["weight_decay"] for g in backend.optimizer.optimizer.param_groups
            ],
        },
        os.path.join(out_dir, f"reference{rank}.pt"),
    )


def _read_reference_worker(rank, world, out_dir, sharding, policy="default"):
    del world, sharding
    backend = None
    try:
        torch.manual_seed(0)
        program = _program()
        reference = torch.load(
            os.path.join(out_dir, f"reference{rank}.pt"), weights_only=False
        )
        written = torch.load(
            os.path.join(out_dir, "reference0.pt"), weights_only=False
        )["written"]
        opt_spec = _opt_spec(
            weight_decay=0.05 if policy == "no_decay_1d" else 0.0,
            param_group_policy=policy,
        )
        runner, backend = _runner(
            program,
            "SHARD_GRAD_OP",
            opt_spec=opt_spec,
            retain_reference_layout=True,
        )
        retained_before_load = backend._reference_layout is not None
        backend.load_state_dict({"optimizer": reference["saved"]})
        cleared_after_load = backend._reference_layout is None
        trainable = [p for p in program.draft_model.parameters() if p.requires_grad]
        report = {
            "some_rank_holds_no_slice": written["some_rank_holds_no_slice"],
            "retained_before_load": retained_before_load,
            "cleared_after_load": cleared_after_load,
            "mismatches": _mismatches(backend, trainable, written["whole"]),
            "ref_group_wds": reference["group_wds"],
            "resumed_group_wds": [
                g["weight_decay"] for g in backend.optimizer.param_groups
            ],
        }
        batches = _batches(program, 2, seed=7 + rank)
        report["loss"] = train_window(runner, batches).loss
        return report
    finally:
        if backend is not None:
            backend.close()


def _mismatches(backend, trainable, whole):
    """Each trainable parameter whose restored master or state differs."""
    wrong = []
    for index, (param, expected) in enumerate(zip(trainable, whole)):
        state = backend.optimizer.state.get(param, {})
        same = torch.equal(param.full_tensor(), expected["master"])
        if expected["step"] is None:
            same = same and not state
        else:
            same = (
                same
                and float(state["step"]) == expected["step"]
                and torch.equal(state["exp_avg"].full_tensor(), expected["exp_avg"])
                and torch.equal(
                    state["exp_avg_sq"].full_tensor(), expected["exp_avg_sq"]
                )
            )
        if not same:
            wrong.append(index)
    return wrong


class _Pair(nn.Module):
    """A trainable vector one rank's FSDP1 shard holds whole, beside a frozen
    one in the same unit: that rank's masters look like DDP's."""

    def __init__(self):
        super().__init__()
        self.vector = nn.Parameter(torch.randn(8))
        self.fixed = nn.Parameter(torch.randn(8), requires_grad=False)

    def forward(self, x):
        return (self.vector * self.fixed * x).sum()


def _pair_worker(rank, world, out_dir):
    del world, out_dir
    resumed = None
    try:
        torch.manual_seed(0)
        program = _Pair().to(torch.bfloat16)
        shape = program.vector.shape
        backend = _reference_backend("SHARD_GRAD_OP")
        with on_host_fsdp1():
            backend.prepare_model(program)
        x = torch.full((8,), 1.0 + rank, dtype=torch.bfloat16)
        backend.backward(backend.module(x).float())
        backend.step()
        saved = backend.optimizer.state_dict()
        written = [_written(backend, [shape])]
        dist.broadcast_object_list(written, src=0)
        torch.manual_seed(0)
        again = _Pair().to(torch.bfloat16)
        resumed = _toy_backend("SHARD_GRAD_OP")
        resumed.prepare_model(again, retain_reference_layout=True)
        resumed.load_state_dict({"optimizer": saved})
        report = {
            "whole_master_here": tuple(saved["fp32_params"][0].shape) == (8,),
            "cleared_after_load": resumed._reference_layout is None,
            "mismatches": _mismatches(resumed, [again.vector], written[0]["whole"]),
        }
        resumed.backward(again(x).float())
        resumed.step()
        return report
    finally:
        if resumed is not None:
            resumed.close()


@unittest.skipUnless(_GLOO, "needs gloo")
class FSDP2RuntimeTest(unittest.TestCase):
    def test_two_ranks_train_resume_and_write_the_draft_in_its_dtype(self):
        for sharding in ("SHARD_GRAD_OP", "FULL_SHARD", "NO_SHARD"):
            with self.subTest(sharding=sharding), tempfile.TemporaryDirectory() as d:
                reports = spawn_gloo(_worker, sharding, workdir=d)
                report = reports[0]
                # Drives PyTorch AdamW directly — no separate FP32Optimizer wrapper.
                self.assertEqual(report["optimizer_type"], "AdamW")
                # Fresh training retains no FSDP1 meta-structure copy.
                self.assertFalse(report["fresh_has_reference_layout"])
                # The trainable draft is fp32; bound target tables stay as built,
                # replicated, outside FSDP.
                self.assertEqual(report["trainable_dtypes"], ["torch.float32"])
                self.assertEqual(report["bound_after"], report["bound_dtypes"])
                self.assertTrue(report["bound_is_plain"])
                # The checkpoint's draft weights keep the draft's dtype.
                self.assertEqual(report["model_dtypes"], ["torch.bfloat16"])
                self.assertTrue(all(torch.isfinite(torch.tensor(report["losses"]))))
                # A resumed run continues bit for bit.
                resumed_reports = spawn_gloo(_resume_worker, sharding, workdir=d)
                for kept, resumed in zip(reports, resumed_reports):
                    self.assertTrue(torch.equal(resumed["rng_draw"], kept["rng_draw"]))
                    self.assertEqual(resumed["next_loss"], kept["next_loss"])
                    for name, value in kept["next_weights"].items():
                        self.assertTrue(
                            torch.equal(resumed["next_weights"][name], value), name
                        )

    def test_reads_the_reference_runtimes_optimizer_state_exactly(self):
        for sharding in ("SHARD_GRAD_OP", "NO_SHARD"):
            for policy in ("default", "no_decay_1d"):
                with (
                    self.subTest(sharding=sharding, policy=policy),
                    tempfile.TemporaryDirectory() as d,
                ):
                    spawn_gloo(_reference_worker, sharding, policy, workdir=d)
                    reads = spawn_gloo(
                        _read_reference_worker, sharding, policy, workdir=d
                    )
                    for read in reads:
                        self.assertTrue(read["retained_before_load"])
                        self.assertTrue(read["cleared_after_load"])
                        self.assertEqual(read["mismatches"], [])
                        self.assertTrue(torch.isfinite(torch.tensor(read["loss"])))
                        if policy == "no_decay_1d":
                            self.assertEqual(read["ref_group_wds"], [0.05, 0.0])
                            self.assertEqual(read["resumed_group_wds"], [0.05, 0.0])
                    # Under FSDP1 some rank holds no slice of some parameter, and
                    # so no optimizer state for it.
                    self.assertEqual(
                        reads[-1]["some_rank_holds_no_slice"],
                        sharding == "SHARD_GRAD_OP",
                    )

    def test_ranks_agree_on_a_layout_one_rank_cannot_tell(self):
        reports = spawn_gloo(_pair_worker)
        self.assertEqual([r["whole_master_here"] for r in reports], [True, False])
        for report in reports:
            self.assertTrue(report["cleared_after_load"])
            self.assertEqual(report["mismatches"], [])


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 5, bias=False)  # five rows: uneven on two ranks
        self.table = nn.Embedding(3, 4)  # frozen, inside a sharded block
        self.table.weight.requires_grad_(False)

    def forward(self, x):
        return self.proj(x + self.table.weight.sum(0))


class _Uneven(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = _Block()
        self.head = nn.Linear(5, 3, bias=False)

    def forward(self, x):
        return self.head(self.block(x))


def _toy_backend(sharding, group=None, *, opt_spec=None, sched_spec=None):
    return FSDP2TrainingBackend(
        ParallelConfig(
            sharding_strategy=sharding, fsdp_process_group=group or dist.group.WORLD
        ),
        optimizer_spec=opt_spec or _opt_spec(),
        scheduler_spec=sched_spec or _sched_spec(),
        max_grad_norm=1.0,
        precision=_FSDP2_BF16,
    )


def _wrapped_toy(sharding, weights=None, *, opt_spec=None, sched_spec=None):
    program = _Uneven().to(torch.bfloat16)
    if weights is not None:
        program.load_state_dict(weights)
    backend = _toy_backend(sharding, opt_spec=opt_spec, sched_spec=sched_spec)
    backend.prepare_model(
        program, frozen_modules=(program.block.table,), blocks=("_Block",)
    )
    return program, backend


def _toy_step(program, backend, x):
    backend.backward(program(x).float().pow(2).mean(), is_boundary=True)
    backend.step()


def _full(program):
    return {
        name: value.full_tensor().detach().clone()
        for name, value in program.named_parameters()
        if value.requires_grad
    }


def _toy_worker(rank, world, out_dir, sharding):
    del world, out_dir
    backend = None
    resumed = None
    try:
        # Each rank builds its own initialization: NO_SHARD must replace it with
        # rank 0's, as DDP does.
        torch.manual_seed(rank)
        program, backend = _wrapped_toy(sharding)
        report = {
            "table_is_plain": type(program.block.table.weight) is nn.Parameter,
            "replicated": backend.optimizer_state_is_replicated,
            "owned_groups_before_close": len(backend._owned_groups),
            "local": {
                name: value.to_local().detach().clone()
                for name, value in program.named_parameters()
                if value.requires_grad
            },
        }
        inputs = torch.randn(2, 2, 4, generator=torch.Generator().manual_seed(7))
        _toy_step(program, backend, inputs[0].to(torch.bfloat16))
        weights = {
            name: value.to(torch.bfloat16) for name, value in _full(program).items()
        }
        weights["block.table.weight"] = program.block.table.weight.detach().clone()
        saved = copy.deepcopy(backend.state_dict())
        _toy_step(program, backend, inputs[1].to(torch.bfloat16))
        report["continued"] = _full(program)
        # A new program from the checkpoint's weights and this rank's optimizer
        # state continues exactly, uneven shards included.
        again, resumed = _wrapped_toy(sharding, weights)
        resumed.load_state_dict({"optimizer": saved["optimizer"], "rng": saved["rng"]})
        _toy_step(again, resumed, inputs[1].to(torch.bfloat16))
        report["resumed"] = _full(again)
        # close() destroys NO_SHARD mesh subgroups idempotently without harming WORLD.
        backend.close()
        backend.close()
        report["owned_groups_after_close"] = len(backend._owned_groups)
        report["world_still_alive"] = dist.is_initialized()
        # Non-fp32 factor scaling and NO_SHARD reuse after close() (size-1 shard dim).
        reused = None
        try:
            again2, reused = _wrapped_toy(sharding, weights)
            reused.backward(again2(inputs[0].to(torch.bfloat16)).float().pow(2).mean())
            reused.scale_gradients(torch.tensor(1.0, dtype=torch.float64))
            report["reused_grad_norm_finite"] = bool(torch.isfinite(reused.step()))
        finally:
            if reused is not None:
                reused.close()
        if sharding == "NO_SHARD":
            # Replicating over part of the job is refused.
            part = dist.new_group([0])
            if rank == 0:
                try:
                    _toy_backend(sharding, part)._mesh(torch.device("cpu"))
                except ValueError as error:
                    report["part_refused"] = str(error)
            dist.destroy_process_group(part)
        return report
    finally:
        if resumed is not None:
            resumed.close()
        if backend is not None:
            backend.close()


@unittest.skipUnless(_GLOO, "needs gloo")
class FSDP2LayoutTest(unittest.TestCase):
    def test_uneven_shards_resume_frozen_blocks_and_aligned_replicas(self):
        for sharding in ("SHARD_GRAD_OP", "NO_SHARD"):
            with self.subTest(sharding=sharding):
                reports = spawn_gloo(_toy_worker, sharding)
                for report in reports:
                    self.assertTrue(report["table_is_plain"])
                    self.assertEqual(report["replicated"], sharding == "NO_SHARD")
                    self.assertEqual(report["owned_groups_after_close"], 0)
                    self.assertTrue(report["world_still_alive"])
                    self.assertTrue(report["reused_grad_norm_finite"])
                    for name, value in report["continued"].items():
                        self.assertTrue(
                            torch.equal(report["resumed"][name], value), name
                        )
                if sharding == "NO_SHARD":
                    self.assertGreater(reports[0]["owned_groups_before_close"], 0)
                    for name, value in reports[0]["local"].items():
                        self.assertTrue(torch.equal(reports[1]["local"][name], value))
                    self.assertIn("every rank of the job", reports[0]["part_refused"])


class _Aliased(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
        self.b = self.a
        self.register_buffer("codes", torch.ones(2, dtype=torch.bfloat16))
        self.register_buffer(
            "cache", torch.ones(2, dtype=torch.bfloat16), persistent=False
        )
        self.frozen = nn.Linear(2, 2).to(torch.bfloat16).requires_grad_(False)


class StoreInFP32Test(unittest.TestCase):
    def test_aliases_stay_one_tensor_and_buffers_are_written_as_built(self):
        module = _Aliased()
        module.frozen.register_buffer("scale", torch.ones(2, dtype=torch.bfloat16))
        written = _store_in_fp32(
            module, frozen_modules=(module.frozen,), artifact_dtype=torch.float16
        )
        self.assertIs(module.a, module.b)
        self.assertEqual(module.a.dtype, torch.float32)
        self.assertEqual(module.codes.dtype, torch.float32)
        self.assertEqual(module.cache.dtype, torch.float32)
        self.assertEqual(module.frozen.weight.dtype, torch.bfloat16)
        self.assertEqual(module.frozen.scale.dtype, torch.bfloat16)
        # Parameters leave in the artifact dtype, buffers as they were built.
        self.assertEqual(
            written,
            {"a": torch.float16, "b": torch.float16, "codes": torch.bfloat16},
        )


class _Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(64, 64, bias=False)

    def forward(self, x):
        return self.layer(x)


@unittest.skipUnless(_GLOO, "needs gloo")
class AccumulationPrecisionTest(unittest.TestCase):
    """Micro-batch gradients accumulate in fp32, not in the compute dtype."""

    def test_window_gradient_is_the_fp32_sum_of_the_bf16_gradients(self):
        with gloo_single_rank() as group:
            torch.manual_seed(0)
            reference = _Toy().to(torch.bfloat16)
            program = _Toy().to(torch.bfloat16)
            program.load_state_dict(reference.state_dict())
            backend = FSDP2TrainingBackend(
                ParallelConfig(
                    sharding_strategy="SHARD_GRAD_OP",
                    fsdp_process_group=group,
                ),
                precision=_FSDP2_BF16,
            )
            backend.prepare_model(program)
            micro_batches = [
                torch.randn(8, 64, dtype=torch.bfloat16) * (1 + 3 * index)
                for index in range(32)
            ]
            exact = torch.zeros(64, 64, dtype=torch.float64)
            in_bf16 = torch.zeros(64, 64, dtype=torch.bfloat16)
            for index, x in enumerate(micro_batches):
                # The reference computes each gradient in bf16, as the
                # runtime does, then sums exactly and in bf16.
                reference.zero_grad()
                reference(x).float().pow(2).mean().backward()
                exact += reference.layer.weight.grad.double()
                in_bf16 += reference.layer.weight.grad
                backend.backward(
                    program(x).float().pow(2).mean(),
                    is_boundary=index == len(micro_batches) - 1,
                )
            grad = program.layer.weight.grad.full_tensor()
            self.assertEqual(grad.dtype, torch.float32)
            fp32_error = (grad.double() - exact).abs().max() / exact.abs().max()
            bf16_error = (in_bf16.double() - exact).abs().max() / exact.abs().max()
            self.assertLess(float(fp32_error), 1e-6)
            self.assertGreater(float(bf16_error), 100 * float(fp32_error))


class FSDP2PrecisionAndConfigTest(unittest.TestCase):
    def test_refuses_a_precision_it_does_not_hold(self):
        reference = PrecisionSpec.resolve(runtime="fsdp", model_dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "fp32 parameters as the masters"):
            FSDP2TrainingBackend(ParallelConfig(), precision=reference)
        with self.assertRaisesRegex(ValueError, "fp32 floating buffers"):
            FSDP2TrainingBackend(
                ParallelConfig(), precision=replace(_FSDP2_BF16, buffer_dtype=None)
            )

    def test_refuses_wrap_false_and_loading_model_state(self):
        backend = FSDP2TrainingBackend(ParallelConfig(), precision=_FSDP2_BF16)
        with self.assertRaisesRegex(ValueError, "requires wrap=True"):
            backend.prepare_model(nn.Linear(2, 2), wrap=False)
        with self.assertRaisesRegex(ValueError, "before the wrap"):
            backend.load_state_dict({"model": {}})

    def test_refuses_bf16_optimizer_and_cross_runtime_optimizer_states(self):
        backend = FSDP2TrainingBackend(
            ParallelConfig(),
            optimizer_spec=_opt_spec(),
            scheduler_spec=_sched_spec(),
            max_grad_norm=1.0,
            precision=_FSDP2_BF16,
        )
        with self.assertRaisesRegex(ValueError, "master_dtype=None"):
            backend.set_optimizer(
                BF16Optimizer(nn.Linear(2, 2), lr=1e-3, total_steps=2)
            )
        backend.set_optimizer(torch.optim.AdamW(nn.Linear(2, 2).parameters(), lr=1e-3))
        with self.assertRaisesRegex(ValueError, "not written by the fsdp2 runtime"):
            backend._load_optimizer_state_dict({"lr_scheduler_type": "cosine"})

        from specforge.training.contracts import RankFailure

        reference = FSDPTrainingBackend(
            ParallelConfig(),
            precision=PrecisionSpec.resolve(runtime="fsdp", model_dtype=torch.bfloat16),
        )
        with self.assertRaisesRegex(
            RankFailure, "resume it with training.runtime=fsdp2"
        ) as raised:
            reference.load_state_dict({"optimizer": {FSDP2_OPTIMIZER_FORMAT_KEY: True}})
        self.assertIsInstance(raised.exception.__cause__, ValueError)

    def test_config_allows_fsdp2_cpu_offload_and_refuses_usp(self):
        base = {
            "model": {"target_model_path": "target"},
            "data": {"hidden_states_path": "features"},
            "draft": "specforge/config/draft/presets/qwen3-8b-dflash.yaml",
        }
        cfg = Config.model_validate(
            {
                **base,
                "training": {"runtime": "fsdp2", "optimizer_cpu_offload": True},
            }
        )
        self.assertTrue(cfg.training.optimizer_cpu_offload)
        with self.assertRaisesRegex(ValueError, "sequence parallelism"):
            Config.model_validate(
                {
                    **base,
                    "training": {
                        "runtime": "fsdp2",
                        "attention_backend": "usp",
                        "sp_ulysses_size": 2,
                    },
                }
            )
        backend = FSDP2TrainingBackend(
            ParallelConfig(),
            optimizer_spec=_opt_spec(offload_master=True),
            scheduler_spec=_sched_spec(),
            max_grad_norm=1.0,
            precision=_FSDP2_BF16,
        )
        self.assertTrue(backend.cpu_offload)
        with self.assertRaisesRegex(ValueError, "conflicts with"):
            FSDP2TrainingBackend(
                ParallelConfig(),
                optimizer_spec=_opt_spec(offload_master=True),
                scheduler_spec=_sched_spec(),
                max_grad_norm=1.0,
                precision=_FSDP2_BF16,
                cpu_offload=False,
            )

    def test_reference_state_without_retained_layout_is_refused(self):
        from specforge.training.contracts import RankFailure

        backend = FSDP2TrainingBackend(
            ParallelConfig(),
            optimizer_spec=_opt_spec(),
            scheduler_spec=_sched_spec(),
            max_grad_norm=1.0,
            precision=_FSDP2_BF16,
        )
        self.assertIsNone(backend._reference_layout)
        with self.assertRaisesRegex(
            RankFailure, "retain_reference_layout=True"
        ) as raised:
            backend.load_state_dict({"optimizer": {"lr_scheduler_type": "cosine"}})
        self.assertIsInstance(raised.exception.__cause__, ValueError)

    def test_trainer_allows_fsdp_to_fsdp2_migration_and_refuses_reverse(self):
        from types import SimpleNamespace

        import specforge.training.backends.fsdp2 as fsdp2_mod
        import specforge.training.trainer as tr
        from specforge.distributed import Topology
        from specforge.training.contracts import TrainingRuntime
        from tests.test_runtime._fixtures import reference_runtime

        fsdp_bf16 = reference_runtime(torch.bfloat16)
        fsdp_fp32 = reference_runtime(torch.float32)
        fsdp2_bf16 = TrainingRuntime.resolve("fsdp2", model_dtype=torch.bfloat16)

        base_state = {
            "strategy": "eagle3",
            "world_size": 1,
            "dataset_size": 2,
            "batch_size": 1,
            "accumulation_steps": 1,
            "num_epochs": 1,
            "effective_total_steps": 2,
            "tp_size": 1,
            "sp_ulysses_size": 1,
            "sp_ring_size": 1,
            "runtime": "fsdp",
            "precision": fsdp_bf16.precision.to_record(),
            "fsdp_sharding": "NO_SHARD",
            "draft_state_dict": {"weight": torch.zeros(1, 1, dtype=torch.bfloat16)},
            "backend": {"optimizer": {"lr_scheduler_type": "cosine"}},
            "global_step": 1,
            "epoch": 0,
            "epoch_samples": 1,
            "epoch_batch": 1,
        }

        def build_trainer(runtime, state, *, sharding="SHARD_GRAD_OP"):
            captured = {}

            class FakeFSDP2:
                def __init__(self, parallel, **kw):
                    captured["init_kw"] = kw

                def prepare_model(self, model, **kw):
                    captured["prepare_kw"] = kw
                    return model

                def load_state_dict(self, s):
                    captured["loaded"] = s

                def close(self):
                    pass

            class FakeRunner:
                def __init__(self, program, backend, spec):
                    self.backend = backend

                def load_resume(self, s):
                    self.backend.load_state_dict(s)

                def agree(self, err, value=None):
                    if err:
                        raise RuntimeError(err)

            model = SimpleNamespace(
                draft_model=nn.Linear(1, 1, bias=False).to(torch.bfloat16),
                frozen_modules=(),
            )
            declared = SimpleNamespace(
                name="eagle3",
                inputs=("x",),
                partition=SimpleNamespace(blocks=()),
            )
            dfc = SimpleNamespace(register_trainer=lambda _meta: "t0")
            with (
                mock.patch.object(fsdp2_mod, "FSDP2TrainingBackend", FakeFSDP2),
                mock.patch.object(tr, "DataParallelRunner", FakeRunner),
            ):
                tr.Trainer(
                    algorithm_name="eagle3",
                    controller=dfc,
                    store="STORE",
                    ref_source={"refs": ["r0", "r1"]},
                    model=model,
                    program_spec=declared,
                    optimizer_spec=_opt_spec(),
                    scheduler_spec=_sched_spec(total_steps=2),
                    max_grad_norm=1.0,
                    runtime=runtime,
                    run_id="run",
                    output_dir="/tmp/out",
                    batch_size=1,
                    accumulation_steps=1,
                    num_epochs=1,
                    max_steps=None,
                    total_steps=2,
                    save_interval=0,
                    logger=None,
                    log_interval=1,
                    collate_fn=lambda x: x,
                    dataset_size=2,
                    resume_from="/tmp/ckpt",
                    resume_state=state,
                    topology=Topology(),
                    fsdp_sharding=sharding,
                )
            return captured

        # 1. fsdp -> fsdp2 (even across sharding strategy) succeeds and sets retain_reference_layout=True.
        cap = build_trainer(fsdp2_bf16, base_state, sharding="SHARD_GRAD_OP")
        self.assertIs(cap["prepare_kw"].get("retain_reference_layout"), True)

        # 1b. Legacy pre-runtime checkpoints (no runtime/precision keys) also
        # migrate to fsdp2 and retain the reference layout.
        legacy_state = {
            k: v for k, v in base_state.items() if k not in ("runtime", "precision")
        }
        cap_legacy = build_trainer(fsdp2_bf16, legacy_state, sharding="SHARD_GRAD_OP")
        self.assertIs(cap_legacy["prepare_kw"].get("retain_reference_layout"), True)

        # 2. fsdp2 -> fsdp2 does NOT retain reference layout.
        fsdp2_state = {
            **base_state,
            "runtime": "fsdp2",
            "precision": fsdp2_bf16.precision.to_record(),
            "fsdp_sharding": "SHARD_GRAD_OP",
        }
        cap_same = build_trainer(fsdp2_bf16, fsdp2_state, sharding="SHARD_GRAD_OP")
        self.assertNotIn("retain_reference_layout", cap_same["prepare_kw"])

        # 3. fsdp (fp32) -> fsdp2 (bf16) is refused before wrapping (dtype mismatch).
        wrong_dtype_state = {
            **base_state,
            "precision": fsdp_fp32.precision.to_record(),
        }
        with self.assertRaisesRegex(ValueError, "precision="):
            build_trainer(fsdp2_bf16, wrong_dtype_state)

        # 4. fsdp2 -> fsdp is refused before wrapping.
        with self.assertRaisesRegex(ValueError, "runtime=fsdp2"):
            build_trainer(fsdp_bf16, fsdp2_state, sharding="SHARD_GRAD_OP")

    def test_config_and_backend_gradient_dtype_opt_in(self):
        from specforge.training.assembly import _training_runtime

        base = {
            "model": {"target_model_path": "target", "torch_dtype": "bfloat16"},
            "data": {"hidden_states_path": "features"},
            "draft": "specforge/config/draft/presets/qwen3-8b-dflash.yaml",
        }
        cfg = Config.model_validate(
            {**base, "training": {"runtime": "fsdp2", "gradient_dtype": "bfloat16"}}
        )
        runtime = _training_runtime(cfg)
        self.assertEqual(runtime.precision.gradient_dtype, torch.bfloat16)
        self.assertEqual(runtime.precision.parameter_dtype, torch.float32)

        with self.assertRaisesRegex(ValueError, "training.gradient_dtype"):
            Config.model_validate(
                {**base, "training": {"runtime": "fsdp2", "gradient_dtype": "float16"}}
            )
        with self.assertRaisesRegex(ValueError, "model.torch_dtype"):
            Config.model_validate(
                {**base, "training": {"runtime": "fsdp", "gradient_dtype": "float32"}}
            )
        with self.assertRaisesRegex(ValueError, "fp32 or compute-dtype gradients"):
            FSDP2TrainingBackend(
                ParallelConfig(),
                precision=replace(_FSDP2_BF16, gradient_dtype=torch.float16),
            )

    def test_backward_reshard_strategy_and_finally_restore(self):
        for strategy, expected_reshard in (
            ("FULL_SHARD", True),
            ("SHARD_GRAD_OP", False),
            ("NO_SHARD", False),
        ):
            with self.subTest(sharding_strategy=strategy):
                backend = FSDP2TrainingBackend(
                    ParallelConfig(sharding_strategy=strategy),
                    precision=_FSDP2_BF16,
                )
                calls = []

                class _FakeModule:
                    def set_requires_gradient_sync(self, flag: bool) -> None:
                        calls.append(("sync", flag))

                    def set_reshard_after_backward(self, flag: bool) -> None:
                        calls.append(("reshard", flag))

                class _FailingLoss:
                    def backward(self) -> None:
                        calls.append(("backward", None))
                        raise RuntimeError("boom")

                backend.module = _FakeModule()
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    backend.backward(_FailingLoss(), is_boundary=False)
                self.assertEqual(
                    calls,
                    [
                        ("sync", False),
                        ("reshard", expected_reshard),
                        ("backward", None),
                        ("sync", True),
                        ("reshard", True),
                    ],
                )


class _MixedShapeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 6, bias=True)
        self.norm = nn.LayerNorm(6)

    def forward(self, x):
        return self.norm(self.proj(x))


class _MatrixAwareOptimizer(torch.optim.Optimizer):
    """Muon-style probe optimizer verifying 2-D DTensor geometry is preserved."""

    def __init__(self, param_groups, lr: float):
        super().__init__(param_groups, {"lr": lr})
        self.observed_shapes = []

    @torch.no_grad()
    def step(self, closure=None):
        del closure
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.observed_shapes.append(
                    (isinstance(p, DTensor), tuple(p.shape), p.ndim)
                )
                local_tensor(p).add_(local_tensor(p.grad), alpha=-lr)
        return None


def _registry_worker(rank, world, out_dir):
    del world, out_dir
    backend = None
    backend_b = None
    muon_backend = None
    try:
        # 1. WSD scheduler + no_decay_1d param groups + bit-exact resume on FSDP2.
        torch.manual_seed(11)
        model = _MixedShapeModel().to(torch.bfloat16)
        opt_spec = OptimizerSpec(
            kind="adamw",
            lr=1e-2,
            weight_decay=0.05,
            param_group_policy="no_decay_1d",
        )
        sched_spec = SchedulerSpec(
            kind="wsd",
            total_steps=6,
            warmup_ratio=0.0,
            min_lr_ratio=0.1,
            extra={"decay_ratio": 0.5, "decay_style": "cosine"},
        )
        backend = FSDP2TrainingBackend(
            ParallelConfig(
                sharding_strategy="SHARD_GRAD_OP", fsdp_process_group=dist.group.WORLD
            ),
            optimizer_spec=opt_spec,
            scheduler_spec=sched_spec,
            max_grad_norm=0.5,
            precision=_FSDP2_BF16,
        )
        backend.prepare_model(model)
        x = torch.randn(2, 4, generator=torch.Generator().manual_seed(3 + rank)).to(
            torch.bfloat16
        )
        _toy_step(model, backend, x)
        saved = copy.deepcopy(backend.state_dict())
        lrs_a = [backend.learning_rate()]
        for _ in range(3):
            _toy_step(model, backend, x)
            lrs_a.append(backend.learning_rate())

        torch.manual_seed(11)
        model_b = _MixedShapeModel().to(torch.bfloat16)
        backend_b = FSDP2TrainingBackend(
            ParallelConfig(
                sharding_strategy="SHARD_GRAD_OP", fsdp_process_group=dist.group.WORLD
            ),
            optimizer_spec=opt_spec,
            scheduler_spec=sched_spec,
            max_grad_norm=0.5,
            precision=_FSDP2_BF16,
        )
        backend_b.prepare_model(model_b)
        backend_b.load_state_dict(
            {"optimizer": saved["optimizer"], "rng": saved["rng"]}
        )
        lrs_b = [backend_b.learning_rate()]
        for _ in range(3):
            _toy_step(model_b, backend_b, x)
            lrs_b.append(backend_b.learning_rate())

        # 2. Custom Muon-style registered optimizer receives preserved 2-D DTensor shapes.
        with mock.patch.dict(_OPTIMIZERS, dict(_OPTIMIZERS), clear=True):
            register_optimizer(
                "muon_probe",
                lambda groups, spec: _MatrixAwareOptimizer(groups, lr=spec.lr),
            )
            torch.manual_seed(11)
            muon_model = _MixedShapeModel().to(torch.bfloat16)
            muon_backend = FSDP2TrainingBackend(
                ParallelConfig(
                    sharding_strategy="SHARD_GRAD_OP",
                    fsdp_process_group=dist.group.WORLD,
                ),
                optimizer_spec=OptimizerSpec(kind="muon_probe", lr=1e-2),
                scheduler_spec=SchedulerSpec(
                    kind="linear", total_steps=4, warmup_ratio=0.0
                ),
                max_grad_norm=1.0,
                precision=_FSDP2_BF16,
            )
            muon_backend.prepare_model(muon_model)
            _toy_step(muon_model, muon_backend, x)
            observed_shapes = list(muon_backend.optimizer.observed_shapes)

        return {
            "group_wds": [g["weight_decay"] for g in backend.optimizer.param_groups],
            "lrs_a": lrs_a,
            "lrs_b": lrs_b,
            "weights_match": all(
                torch.equal(pa.full_tensor(), pb.full_tensor())
                for pa, pb in zip(model.parameters(), model_b.parameters())
            ),
            "observed_shapes": observed_shapes,
        }
    finally:
        for b in (muon_backend, backend_b, backend):
            if b is not None:
                b.close()


@unittest.skipUnless(_GLOO, "needs gloo")
class FSDP2RegistryIntegrationTest(unittest.TestCase):
    def test_wsd_no_decay_and_custom_matrix_optimizer_on_sharded_fsdp2(self):
        for report in spawn_gloo(_registry_worker):
            self.assertEqual(report["group_wds"], [0.05, 0.0])
            self.assertEqual(report["lrs_a"], report["lrs_b"])
            self.assertLess(report["lrs_a"][-1], report["lrs_a"][0])
            self.assertTrue(report["weights_match"])
            # proj.weight arrives as a 2-D DTensor with full global shape (6, 4).
            self.assertIn((True, (6, 4), 2), report["observed_shapes"])


@unittest.skipUnless(_GLOO, "needs gloo")
class FSDP2ProtocolTest(ProtocolChecks, unittest.TestCase):
    """Conformance kit ProtocolChecks over DataParallelRunner + FSDP2TrainingBackend."""

    @classmethod
    def setUpClass(cls):
        cls._gloo = gloo_single_rank()
        cls._group = cls._gloo.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._gloo.__exit__(None, None, None)

    @classmethod
    def make_runner(cls, program, spec):
        backend = FSDP2TrainingBackend(
            ParallelConfig(
                sharding_strategy="SHARD_GRAD_OP",
                fsdp_process_group=cls._group,
            ),
            optimizer_spec=OptimizerSpec(kind="adamw", lr=0.05),
            scheduler_spec=SchedulerSpec(
                kind="cosine", total_steps=4, warmup_ratio=0.5
            ),
            max_grad_norm=1.0,
            precision=_FSDP2_FP32,
        )
        wrapped = backend.prepare_model(
            program,
            frozen_modules=program.frozen_modules,
            blocks=spec.partition.blocks,
        )
        return DataParallelRunner(wrapped, backend, spec)


@unittest.skipUnless(_GLOO, "needs gloo")
class FSDP2EquivalentUpdateTest(unittest.TestCase):
    """Equivalent first-update parity between FSDP2 and the reference runtime."""

    @classmethod
    def setUpClass(cls):
        cls._gloo = gloo_single_rank()
        cls._group = cls._gloo.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._gloo.__exit__(None, None, None)

    def test_window_and_microbatch_first_update_match_reference(self):
        for reduction in ("window", "microbatch"):
            for dtype, atol in ((torch.float32, 1e-6), (torch.bfloat16, 2e-2)):
                with self.subTest(reduction=reduction, dtype=dtype):
                    torch.manual_seed(17)
                    ref_prog = KitProgram(reduction=reduction, dtype=dtype)
                    fsdp2_prog = copy.deepcopy(ref_prog)
                    spec = ref_prog.spec()

                    ref_runner = reference_runner(ref_prog, spec)
                    fsdp2_backend = FSDP2TrainingBackend(
                        ParallelConfig(
                            sharding_strategy="SHARD_GRAD_OP",
                            fsdp_process_group=self._group,
                        ),
                        optimizer_spec=OptimizerSpec(kind="adamw", lr=0.05),
                        scheduler_spec=SchedulerSpec(
                            kind="cosine", total_steps=4, warmup_ratio=0.5
                        ),
                        max_grad_norm=1.0,
                        precision=PrecisionSpec.resolve(
                            runtime="fsdp2", model_dtype=dtype
                        ),
                    )
                    wrapped = fsdp2_backend.prepare_model(
                        fsdp2_prog,
                        frozen_modules=fsdp2_prog.frozen_modules,
                        blocks=spec.partition.blocks,
                    )
                    fsdp2_runner = DataParallelRunner(wrapped, fsdp2_backend, spec)

                    ctx = StepContext(
                        global_step=0, total_steps=4, accumulation_steps=2
                    )
                    batches = [batch(0), batch(1)]
                    torch.manual_seed(99)
                    ref_metrics = run_window(ref_runner, batches, ctx)
                    torch.manual_seed(99)
                    fsdp2_metrics = run_window(fsdp2_runner, batches, ctx)

                    self.assertAlmostEqual(
                        fsdp2_metrics.loss, ref_metrics.loss, delta=atol
                    )
                    self.assertAlmostEqual(
                        fsdp2_metrics.grad_norm, ref_metrics.grad_norm, delta=atol
                    )
                    self.assertAlmostEqual(
                        fsdp2_metrics.learning_rate,
                        ref_metrics.learning_rate,
                        places=12,
                    )
                    for (name, ref_p), (_, f2_p) in zip(
                        ref_prog.named_parameters(),
                        fsdp2_prog.named_parameters(),
                    ):
                        diff = (
                            (
                                f2_p.detach().full_tensor().float()
                                - ref_p.detach().float()
                            )
                            .abs()
                            .max()
                        )
                        self.assertLessEqual(float(diff), atol, name)


class _InnerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)

    def forward(self, x):
        return self.proj(x)


class _OuterBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = _InnerBlock()
        self.out = nn.Linear(4, 4, bias=False)

    def forward(self, x):
        return self.out(self.inner(x))


class _NestedProgram(nn.Module):
    def __init__(self):
        super().__init__()
        self.root_proj = nn.Linear(4, 4, bias=False)
        self.outer = _OuterBlock()

    def forward(self, x):
        return self.outer(self.root_proj(x))


class _ConditionalBranchModel(nn.Module):
    """Parameter ``branch_b`` receives no grad on micro-batch 0 and one on 1."""

    def __init__(self):
        super().__init__()
        self.branch_a = nn.Linear(4, 4, bias=False)
        self.branch_b = nn.Linear(4, 4, bias=False)

    def forward(self, x, *, use_b: bool):
        out = self.branch_a(x)
        if use_b:
            out = out + self.branch_b(x)
        return out


def _nested_and_bf16_grad_worker(rank, world, out_dir):
    del rank, world, out_dir
    from torch.distributed.fsdp import fully_shard

    # 1. Nested _no_split_modules under FULL_SHARD: bottom-up wrap succeeds,
    # blocks reshard after forward, root keeps reshard_after_forward=False,
    # and A=2 accumulation runs cleanly.
    torch.manual_seed(0)
    nested = _NestedProgram().to(torch.bfloat16)
    backend = FSDP2TrainingBackend(
        ParallelConfig(
            sharding_strategy="FULL_SHARD",
            fsdp_process_group=dist.group.WORLD,
        ),
        optimizer_spec=_opt_spec(lr=1e-2),
        scheduler_spec=_sched_spec(),
        max_grad_norm=1.0,
        precision=_FSDP2_BF16,
    )
    backend.prepare_model(
        nested,
        blocks=("_OuterBlock", "_InnerBlock"),
    )
    x0 = torch.randn(2, 4, dtype=torch.bfloat16)
    x1 = torch.randn(2, 4, dtype=torch.bfloat16)
    backend.backward(nested(x0).float().pow(2).mean(), is_boundary=False)
    backend.backward(nested(x1).float().pow(2).mean(), is_boundary=True)
    norm_full = backend.step()

    root_state = fully_shard.state(nested)
    outer_state = fully_shard.state(nested.outer)
    inner_state = fully_shard.state(nested.outer.inner)
    root_reshards = any(
        g.post_forward_mesh_info is not None for g in root_state._fsdp_param_groups
    )
    outer_reshards = all(
        g.post_forward_mesh_info is not None for g in outer_state._fsdp_param_groups
    )
    inner_reshards = all(
        g.post_forward_mesh_info is not None for g in inner_state._fsdp_param_groups
    )

    # 2. gradient_dtype=bf16 opt-in avoids torch 2.14 uniform-dtype assert
    # when a parameter receives grad only on the boundary micro-batch, and
    # still delivers fp32 grads to the fp32 DTensor masters.
    torch.manual_seed(1)
    cond = _ConditionalBranchModel().to(torch.bfloat16)
    bf16_grad_precision = PrecisionSpec.resolve(
        runtime="fsdp2",
        model_dtype=torch.bfloat16,
        gradient_dtype=torch.bfloat16,
    )
    cond_backend = FSDP2TrainingBackend(
        ParallelConfig(
            sharding_strategy="FULL_SHARD",
            fsdp_process_group=dist.group.WORLD,
        ),
        optimizer_spec=_opt_spec(lr=1e-2),
        scheduler_spec=_sched_spec(),
        max_grad_norm=1.0,
        precision=bf16_grad_precision,
    )
    cond_backend.prepare_model(cond)
    cond_backend.backward(
        cond(x0, use_b=False).float().pow(2).mean(), is_boundary=False
    )
    cond_backend.backward(cond(x1, use_b=True).float().pow(2).mean(), is_boundary=True)
    grad_dtypes = sorted(
        {str(p.grad.dtype) for p in cond.parameters() if p.grad is not None}
    )
    norm_bf16 = cond_backend.step()

    return {
        "norm_full_finite": bool(torch.isfinite(norm_full)),
        "root_reshards": root_reshards,
        "outer_reshards": outer_reshards,
        "inner_reshards": inner_reshards,
        "nested_prefetch_chains": len(backend._prefetch_chains),
        "grad_dtypes": grad_dtypes,
        "norm_bf16_finite": bool(torch.isfinite(norm_bf16)),
    }


@unittest.skipUnless(_GLOO, "needs gloo")
class FSDP2NestedBlocksAndBF16GradTest(unittest.TestCase):
    def test_nested_blocks_full_shard_and_bf16_gradient_dtype_opt_in(self):
        for report in spawn_gloo(_nested_and_bf16_grad_worker):
            self.assertTrue(report["norm_full_finite"])
            self.assertFalse(report["root_reshards"])
            self.assertTrue(report["outer_reshards"])
            self.assertTrue(report["inner_reshards"])
            self.assertEqual(report["nested_prefetch_chains"], 0)
            self.assertEqual(report["grad_dtypes"], ["torch.float32"])
            self.assertTrue(report["norm_bf16_finite"])

    def test_unknown_blocks_fails_before_fp32_mutation_or_mesh_creation(self):
        model = nn.Linear(4, 4, bias=False).to(torch.bfloat16)
        backend = FSDP2TrainingBackend(
            ParallelConfig(sharding_strategy="NO_SHARD"),
            precision=_FSDP2_BF16,
        )
        with self.assertRaisesRegex(ValueError, "name no module class"):
            backend.prepare_model(model, blocks=("DoesNotExist",))
        self.assertEqual(model.weight.dtype, torch.bfloat16)
        self.assertEqual(backend._owned_groups, ())


class _StackBlock(nn.Module):
    def __init__(self, *, freeze_first: bool = False):
        super().__init__()
        self.first = nn.Linear(8, 8, bias=False)
        self.second = nn.Linear(8, 8, bias=False)
        if freeze_first:
            self.first.requires_grad_(False)

    def forward(self, x):
        return self.second(self.first(x))


class _FrozenStackModel(nn.Module):
    """3-layer stack with one fully frozen block, one partially frozen block,
    and one trainable block (modeling ``training.frozen`` prefixes)."""

    def __init__(self):
        super().__init__()
        layer0 = _StackBlock()
        layer0.requires_grad_(False)
        self.layers = nn.ModuleList(
            [layer0, _StackBlock(freeze_first=True), _StackBlock()]
        )

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def _frozen_and_prefetch_worker(rank, world, out_dir, sharding):
    del world, out_dir
    from torch.distributed.fsdp import FSDPModule
    from torch.distributed.tensor import DTensor

    torch.manual_seed(7)
    base = _FrozenStackModel().to(torch.bfloat16)
    init_weights = {k: v.detach().clone() for k, v in base.state_dict().items()}
    inputs = [
        torch.randn(2, 8, generator=torch.Generator().manual_seed(10 * step + rank)).to(
            torch.bfloat16
        )
        for step in range(4)
    ]

    backend = resumed = ref_backend = migrated = None
    try:
        model = _FrozenStackModel().to(torch.bfloat16)
        model.load_state_dict(init_weights)
        backend = FSDP2TrainingBackend(
            ParallelConfig(
                sharding_strategy=sharding, fsdp_process_group=dist.group.WORLD
            ),
            optimizer_spec=_opt_spec(lr=1e-2, weight_decay=0.01),
            scheduler_spec=_sched_spec(total_steps=6),
            max_grad_norm=1.0,
            precision=_FSDP2_BF16,
        )
        backend.prepare_model(model, blocks=("_StackBlock",))

        frozen_plain_bf16 = all(
            not isinstance(p, DTensor) and p.dtype == torch.bfloat16
            for p in model.parameters()
            if not p.requires_grad
        )
        layer0_unwrapped = not isinstance(model.layers[0], FSDPModule)
        prefetch_chain_ids = [
            [
                next(i for i, layer in enumerate(model.layers) if layer is m)
                for m in chain
            ]
            for chain in backend._prefetch_chains
        ]

        backend.backward(model(inputs[0]).float().pow(2).mean(), is_boundary=False)
        backend.backward(model(inputs[1]).float().pow(2).mean(), is_boundary=True)
        gn1 = backend.step()
        saved = copy.deepcopy(backend.state_dict())

        # Frozen parameters must remain bit-identical after stepping.
        frozen_unchanged = all(
            torch.equal(model.state_dict()[k].cpu(), init_weights[k])
            for k, p in model.named_parameters()
            if not p.requires_grad
        )
        saved_dtypes = sorted({str(v.dtype) for v in saved["model"].values()})

        # Continue one more window and compare with a resumed FSDP2 backend.
        backend.backward(model(inputs[2]).float().pow(2).mean(), is_boundary=False)
        backend.backward(model(inputs[3]).float().pow(2).mean(), is_boundary=True)
        backend.step()
        continued = {k: v.clone() for k, v in _full(model).items()}

        again = _FrozenStackModel().to(torch.bfloat16)
        again.load_state_dict(init_weights)
        resumed = FSDP2TrainingBackend(
            ParallelConfig(
                sharding_strategy=sharding, fsdp_process_group=dist.group.WORLD
            ),
            optimizer_spec=_opt_spec(lr=1e-2, weight_decay=0.01),
            scheduler_spec=_sched_spec(total_steps=6),
            max_grad_norm=1.0,
            precision=_FSDP2_BF16,
        )
        resumed.prepare_model(again, blocks=("_StackBlock",))
        resumed.load_state_dict({"optimizer": saved["optimizer"], "rng": saved["rng"]})
        resumed.backward(again(inputs[2]).float().pow(2).mean(), is_boundary=False)
        resumed.backward(again(inputs[3]).float().pow(2).mean(), is_boundary=True)
        resumed.step()
        resumed_weights = {k: v.clone() for k, v in _full(again).items()}

        # FSDP1/DDP -> FSDP2 migration with training.frozen parameters.
        ref_model = _FrozenStackModel().to(torch.bfloat16)
        ref_model.load_state_dict(init_weights)
        trainable_shapes = [p.shape for p in ref_model.parameters() if p.requires_grad]
        ref_backend = FSDPTrainingBackend(
            ParallelConfig(
                sharding_strategy=sharding, fsdp_process_group=dist.group.WORLD
            ),
            optimizer_spec=_opt_spec(lr=1e-2, weight_decay=0.01),
            scheduler_spec=_sched_spec(total_steps=6),
            max_grad_norm=1.0,
            precision=PrecisionSpec.resolve(
                runtime="fsdp", model_dtype=torch.bfloat16, sharding_strategy=sharding
            ),
        )
        with on_host_fsdp1():
            ref_wrapped = ref_backend.prepare_model(ref_model, blocks=("_StackBlock",))
        with ref_backend.accumulation_context(is_boundary=False):
            ref_backend.backward(
                ref_wrapped(inputs[0]).float().pow(2).mean(), is_boundary=False
            )
        with ref_backend.accumulation_context(is_boundary=True):
            ref_backend.backward(
                ref_wrapped(inputs[1]).float().pow(2).mean(), is_boundary=True
            )
        ref_backend.step()
        ref_saved = copy.deepcopy(ref_backend.state_dict())
        ref_written = _written(ref_backend, trainable_shapes)

        mig_model = _FrozenStackModel().to(torch.bfloat16)
        mig_model.load_state_dict(init_weights)
        migrated = FSDP2TrainingBackend(
            ParallelConfig(
                sharding_strategy=sharding, fsdp_process_group=dist.group.WORLD
            ),
            optimizer_spec=_opt_spec(lr=1e-2, weight_decay=0.01),
            scheduler_spec=_sched_spec(total_steps=6),
            max_grad_norm=1.0,
            precision=_FSDP2_BF16,
        )
        migrated.prepare_model(
            mig_model, blocks=("_StackBlock",), retain_reference_layout=True
        )
        migrated.load_state_dict(
            {"optimizer": ref_saved["optimizer"], "rng": ref_saved["rng"]}
        )
        migrated_masters = [p.full_tensor().cpu() for p in migrated._trainable]
        migrated_m1 = [
            migrated.optimizer.state[p]["exp_avg"].full_tensor().cpu()
            for p in migrated._trainable
        ]
        migrated_m2 = [
            migrated.optimizer.state[p]["exp_avg_sq"].full_tensor().cpu()
            for p in migrated._trainable
        ]
        migrated_exact = True
        if rank == 0:
            migrated_exact = all(
                torch.equal(m, exp["master"])
                and torch.equal(m1, exp["exp_avg"])
                and torch.equal(m2, exp["exp_avg_sq"])
                for m, m1, m2, exp in zip(
                    migrated_masters, migrated_m1, migrated_m2, ref_written["whole"]
                )
            )
        migrated.backward(mig_model(inputs[2]).float().pow(2).mean(), is_boundary=False)
        migrated.backward(mig_model(inputs[3]).float().pow(2).mean(), is_boundary=True)
        mig_gn = migrated.step()

        return {
            "frozen_plain_bf16": frozen_plain_bf16,
            "layer0_unwrapped": layer0_unwrapped,
            "prefetch_chain_ids": prefetch_chain_ids,
            "gn1_finite": bool(torch.isfinite(gn1) and float(gn1) > 0),
            "frozen_unchanged": frozen_unchanged,
            "saved_dtypes": saved_dtypes,
            "resume_exact": all(
                torch.equal(continued[k], resumed_weights[k]) for k in continued
            ),
            "migrated_exact": migrated_exact,
            "migrated_gn_finite": bool(torch.isfinite(mig_gn) and float(mig_gn) > 0),
        }
    finally:
        for b in (migrated, ref_backend, resumed, backend):
            if b is not None:
                b.close()


@unittest.skipUnless(_GLOO, "needs gloo")
class FSDP2FrozenParamsAndPrefetchTest(unittest.TestCase):
    def test_training_frozen_params_prefetch_resume_and_fsdp1_migration(self):
        for sharding in ("SHARD_GRAD_OP", "FULL_SHARD", "NO_SHARD"):
            with self.subTest(sharding=sharding):
                reports = spawn_gloo(_frozen_and_prefetch_worker, sharding)
                expected_chains = [] if sharding == "NO_SHARD" else [[1, 2]]
                for rank, report in enumerate(reports):
                    self.assertTrue(report["frozen_plain_bf16"])
                    self.assertTrue(report["layer0_unwrapped"])
                    self.assertEqual(report["prefetch_chain_ids"], expected_chains)
                    self.assertTrue(report["gn1_finite"])
                    self.assertTrue(report["frozen_unchanged"])
                    if rank == 0:
                        self.assertEqual(report["saved_dtypes"], ["torch.bfloat16"])
                    self.assertTrue(report["resume_exact"])
                    self.assertTrue(report["migrated_exact"])
                    self.assertTrue(report["migrated_gn_finite"])


def _cpu_offload_worker(rank, world, out_dir, sharding):
    del world, out_dir
    torch.manual_seed(13)
    base = _FrozenStackModel().to(torch.bfloat16)
    init_weights = {k: v.detach().clone() for k, v in base.state_dict().items()}
    inputs = [
        torch.randn(2, 8, generator=torch.Generator().manual_seed(20 * step + rank)).to(
            torch.bfloat16
        )
        for step in range(4)
    ]

    resident = offloaded = toggled_off = toggled_on = None
    try:
        m_res = _FrozenStackModel().to(torch.bfloat16)
        m_res.load_state_dict(init_weights)
        resident = FSDP2TrainingBackend(
            ParallelConfig(
                sharding_strategy=sharding, fsdp_process_group=dist.group.WORLD
            ),
            optimizer_spec=_opt_spec(lr=1e-2, offload_master=False),
            scheduler_spec=_sched_spec(total_steps=6),
            max_grad_norm=1.0,
            precision=_FSDP2_BF16,
        )
        resident.prepare_model(m_res, blocks=("_StackBlock",))

        m_off = _FrozenStackModel().to(torch.bfloat16)
        m_off.load_state_dict(init_weights)
        offloaded = FSDP2TrainingBackend(
            ParallelConfig(
                sharding_strategy=sharding, fsdp_process_group=dist.group.WORLD
            ),
            optimizer_spec=_opt_spec(lr=1e-2, offload_master=True),
            scheduler_spec=_sched_spec(total_steps=6),
            max_grad_norm=1.0,
            precision=_FSDP2_BF16,
        )
        offloaded.prepare_model(m_off, blocks=("_StackBlock",))

        # Step 1 on both resident and offloaded
        for m, b in ((m_res, resident), (m_off, offloaded)):
            b.backward(m(inputs[0]).float().pow(2).mean(), is_boundary=False)
            b.backward(m(inputs[1]).float().pow(2).mean(), is_boundary=True)
        gn_res_1 = resident.step()
        gn_off_1 = offloaded.step()
        saved_res = copy.deepcopy(resident.state_dict())
        saved_off = copy.deepcopy(offloaded.state_dict())

        # Step 2 on both
        for m, b in ((m_res, resident), (m_off, offloaded)):
            b.backward(m(inputs[2]).float().pow(2).mean(), is_boundary=False)
            b.backward(m(inputs[3]).float().pow(2).mean(), is_boundary=True)
        resident.step()
        offloaded.step()
        w_res = {k: v.clone() for k, v in _full(m_res).items()}
        w_off = {k: v.clone() for k, v in _full(m_off).items()}

        # Resume offloaded checkpoint with offload_master=False
        m_t_off = _FrozenStackModel().to(torch.bfloat16)
        m_t_off.load_state_dict(init_weights)
        toggled_off = FSDP2TrainingBackend(
            ParallelConfig(
                sharding_strategy=sharding, fsdp_process_group=dist.group.WORLD
            ),
            optimizer_spec=_opt_spec(lr=1e-2, offload_master=False),
            scheduler_spec=_sched_spec(total_steps=6),
            max_grad_norm=1.0,
            precision=_FSDP2_BF16,
        )
        toggled_off.prepare_model(m_t_off, blocks=("_StackBlock",))
        toggled_off.load_state_dict(
            {"optimizer": saved_off["optimizer"], "rng": saved_off["rng"]}
        )
        toggled_off.backward(
            m_t_off(inputs[2]).float().pow(2).mean(), is_boundary=False
        )
        toggled_off.backward(m_t_off(inputs[3]).float().pow(2).mean(), is_boundary=True)
        toggled_off.step()
        w_t_off = {k: v.clone() for k, v in _full(m_t_off).items()}

        # Resume resident checkpoint with offload_master=True
        m_t_on = _FrozenStackModel().to(torch.bfloat16)
        m_t_on.load_state_dict(init_weights)
        toggled_on = FSDP2TrainingBackend(
            ParallelConfig(
                sharding_strategy=sharding, fsdp_process_group=dist.group.WORLD
            ),
            optimizer_spec=_opt_spec(lr=1e-2, offload_master=True),
            scheduler_spec=_sched_spec(total_steps=6),
            max_grad_norm=1.0,
            precision=_FSDP2_BF16,
        )
        toggled_on.prepare_model(m_t_on, blocks=("_StackBlock",))
        toggled_on.load_state_dict(
            {"optimizer": saved_res["optimizer"], "rng": saved_res["rng"]}
        )
        toggled_on.backward(m_t_on(inputs[2]).float().pow(2).mean(), is_boundary=False)
        toggled_on.backward(m_t_on(inputs[3]).float().pow(2).mean(), is_boundary=True)
        toggled_on.step()
        w_t_on = {k: v.clone() for k, v in _full(m_t_on).items()}

        return {
            "compute_device": str(offloaded.compute_device),
            "gn_match": bool(torch.equal(gn_res_1, gn_off_1)),
            "weights_match": all(torch.equal(w_res[k], w_off[k]) for k in w_res),
            "toggle_off_match": all(torch.equal(w_res[k], w_t_off[k]) for k in w_res),
            "toggle_on_match": all(torch.equal(w_res[k], w_t_on[k]) for k in w_res),
        }
    finally:
        for b in (toggled_on, toggled_off, offloaded, resident):
            if b is not None:
                b.close()


@unittest.skipUnless(_GLOO, "needs gloo")
class FSDP2CpuOffloadTest(unittest.TestCase):
    def test_cpu_offload_matches_resident_and_toggles_across_resume(self):
        for sharding in ("SHARD_GRAD_OP", "FULL_SHARD", "NO_SHARD"):
            with self.subTest(sharding=sharding):
                for report in spawn_gloo(_cpu_offload_worker, sharding):
                    self.assertEqual(report["compute_device"], "cpu")
                    self.assertTrue(report["gn_match"])
                    self.assertTrue(report["weights_match"])
                    self.assertTrue(report["toggle_off_match"])
                    self.assertTrue(report["toggle_on_match"])

    def test_runner_prefers_backend_compute_device_over_offloaded_parameters(self):
        prog = KitProgram(dtype=torch.bfloat16)
        fake_backend = mock.MagicMock()
        fake_backend.compute_device = torch.device("meta")
        runner = DataParallelRunner(prog, fake_backend, prog.spec())
        self.assertEqual(runner._device(), torch.device("meta"))

    def test_global_grad_norm_stages_offloaded_scalar_to_compute_device_before_reduce(
        self,
    ):
        with gloo_single_rank() as group:
            model = nn.Linear(4, 4, bias=False).to(torch.bfloat16)
            backend = FSDP2TrainingBackend(
                ParallelConfig(
                    sharding_strategy="SHARD_GRAD_OP", fsdp_process_group=group
                ),
                optimizer_spec=_opt_spec(lr=1e-2, offload_master=True),
                scheduler_spec=_sched_spec(),
                max_grad_norm=1.0,
                precision=_FSDP2_BF16,
            )
            backend.prepare_model(model)
            backend.backward(
                model(torch.ones(2, 4, dtype=torch.bfloat16)).float().sum()
            )
            # Simulate an accelerator compute_device (meta) distinct from the CPU
            # offloaded DTensor shard and a multi-rank shard mesh, then verify the
            # scalar sum-of-squares is moved to compute_device BEFORE all_reduce.
            mesh = backend._trainable[0].device_mesh
            reduce_devices = []

            def fake_all_reduce(tensor, op=dist.ReduceOp.SUM, group=None):
                del op, group
                reduce_devices.append(tensor.device)

            backend._compute_device = torch.device("meta")
            with (
                mock.patch.object(mesh, "size", return_value=2),
                mock.patch.object(mesh, "get_group", return_value=group),
                mock.patch.object(dist, "all_reduce", side_effect=fake_all_reduce),
            ):
                norm = backend._global_grad_norm(list(backend._trainable))
            self.assertEqual(reduce_devices, [torch.device("meta")])
            self.assertEqual(norm.device, torch.device("meta"))
            backend.close()


def _nan_recovery_worker(rank, world, out_dir, sharding, grad_dtype):
    del world, out_dir
    torch.manual_seed(31)
    base = nn.Sequential(_StackBlock(), _StackBlock()).to(torch.bfloat16)
    init_weights = {k: v.detach().clone() for k, v in base.state_dict().items()}
    clean_x0 = torch.randn(
        2, 8, generator=torch.Generator().manual_seed(100 + rank)
    ).to(torch.bfloat16)
    clean_x1 = torch.randn(
        2, 8, generator=torch.Generator().manual_seed(200 + rank)
    ).to(torch.bfloat16)
    precision = PrecisionSpec.resolve(
        runtime="fsdp2", model_dtype=torch.bfloat16, gradient_dtype=grad_dtype
    )

    backend = control = None
    try:
        m = nn.Sequential(_StackBlock(), _StackBlock()).to(torch.bfloat16)
        m.load_state_dict(init_weights)
        backend = FSDP2TrainingBackend(
            ParallelConfig(
                sharding_strategy=sharding, fsdp_process_group=dist.group.WORLD
            ),
            optimizer_spec=_opt_spec(lr=1e-2),
            scheduler_spec=_sched_spec(total_steps=6),
            max_grad_norm=1.0,
            precision=precision,
        )
        backend.prepare_model(m, blocks=("_StackBlock",))

        m_ctrl = nn.Sequential(_StackBlock(), _StackBlock()).to(torch.bfloat16)
        m_ctrl.load_state_dict(init_weights)
        control = FSDP2TrainingBackend(
            ParallelConfig(
                sharding_strategy=sharding, fsdp_process_group=dist.group.WORLD
            ),
            optimizer_spec=_opt_spec(lr=1e-2),
            scheduler_spec=_sched_spec(total_steps=6),
            max_grad_norm=1.0,
            precision=precision,
        )
        control.prepare_model(m_ctrl, blocks=("_StackBlock",))

        before_lr = backend.learning_rate()
        before_weights = {k: v.clone() for k, v in _full(m).items()}

        # Asymmetric single-rank NaN on boundary micro-batch (rank 1 only).
        bad_x1 = clean_x1.clone()
        if rank == 1:
            bad_x1[0, 0] = float("nan")
        backend.backward(m(clean_x0).float().pow(2).mean(), is_boundary=False)
        backend.backward(m(bad_x1).float().pow(2).mean(), is_boundary=True)
        raised_boundary = False
        try:
            backend.step()
        except FloatingPointError:
            raised_boundary = True
        grads_cleared_1 = all(p.grad is None for p in backend._trainable)
        lr_unchanged_1 = backend.learning_rate() == before_lr

        # Asymmetric single-rank Inf on non-boundary micro-batch 0 (rank 1 only).
        bad_x0 = clean_x0.clone()
        if rank == 1:
            bad_x0[0, 0] = float("inf")
        backend.backward(m(bad_x0).float().pow(2).mean(), is_boundary=False)
        backend.backward(m(clean_x1).float().pow(2).mean(), is_boundary=True)
        raised_early = False
        try:
            backend.step()
        except FloatingPointError:
            raised_early = True
        grads_cleared_2 = all(p.grad is None for p in backend._trainable)
        weights_unchanged = all(
            torch.equal(_full(m)[k], before_weights[k]) for k in before_weights
        )
        state_empty = len(backend.optimizer.state) == 0

        # Subsequent clean window must match a fresh control backend bit-for-bit.
        backend.backward(m(clean_x0).float().pow(2).mean(), is_boundary=False)
        backend.backward(m(clean_x1).float().pow(2).mean(), is_boundary=True)
        gn_recovered = backend.step()

        control.backward(m_ctrl(clean_x0).float().pow(2).mean(), is_boundary=False)
        control.backward(m_ctrl(clean_x1).float().pow(2).mean(), is_boundary=True)
        gn_control = control.step()

        w_rec = _full(m)
        w_ctrl = _full(m_ctrl)
        return {
            "raised_boundary": raised_boundary,
            "raised_early": raised_early,
            "grads_cleared": grads_cleared_1 and grads_cleared_2,
            "lr_unchanged": lr_unchanged_1,
            "weights_unchanged": weights_unchanged,
            "state_empty": state_empty,
            "gn_recovered_exact": bool(torch.equal(gn_recovered, gn_control)),
            "weights_recovered_exact": all(
                torch.equal(w_rec[k], w_ctrl[k]) for k in w_ctrl
            ),
        }
    finally:
        for b in (control, backend):
            if b is not None:
                b.close()


@unittest.skipUnless(_GLOO, "needs gloo")
class FSDP2NonFiniteGradRecoveryTest(unittest.TestCase):
    def test_asymmetric_nan_and_inf_reject_cleanly_and_recover_on_next_window(self):
        for sharding in ("SHARD_GRAD_OP", "FULL_SHARD", "NO_SHARD"):
            for grad_dtype in (torch.float32, torch.bfloat16):
                with self.subTest(sharding=sharding, grad_dtype=grad_dtype):
                    for report in spawn_gloo(
                        _nan_recovery_worker, sharding, grad_dtype
                    ):
                        self.assertTrue(report["raised_boundary"])
                        self.assertTrue(report["raised_early"])
                        self.assertTrue(report["grads_cleared"])
                        self.assertTrue(report["lr_unchanged"])
                        self.assertTrue(report["weights_unchanged"])
                        self.assertTrue(report["state_empty"])
                        self.assertTrue(report["gn_recovered_exact"])
                        self.assertTrue(report["weights_recovered_exact"])


if __name__ == "__main__":
    unittest.main()
