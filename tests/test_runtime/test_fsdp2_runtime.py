"""The FSDP2 runtime: fp32 masters, bf16 compute, fp32 gradient accumulation,
direct registry-built optimizers/schedulers, and conformance checks."""

from __future__ import annotations

import copy
import dataclasses
import math
import os
import tempfile
import unittest
import warnings
from dataclasses import replace
from pathlib import Path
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
from specforge.training.backends.fsdp2 import (
    FSDP2TrainingBackend,
    _bitwise_checksum,
    _store_in_fp32,
)
from specforge.training.contracts import (
    OptimizerSpec,
    PrecisionSpec,
    SchedulerSpec,
    StepContext,
    TrainingRuntime,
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
from tests.test_runtime.test_canonical_end_to_end import (
    drafts,
    process_group,
    train,
    write_run,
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


def _deepseek_v41_worker(rank, world, out_dir):
    """The miniature DeepSeek-V4.1 draft: one bf16-gradient window, then the saved state."""
    from tests.test_modeling.test_canonical_dspark import deepseek_v41_model_config

    del world
    backend = None
    try:
        torch.manual_seed(0)
        config = deepseek_v41_model_config()
        draft = build_draft_model(config, dtype=torch.bfloat16)
        head = nn.Linear(32, config.vocab_size, bias=False, dtype=torch.bfloat16)
        program = build_objective_model(
            draft, options={"num_anchors": 2}, target_head=head, frozen_modules=[head]
        )
        backend = FSDP2TrainingBackend(
            ParallelConfig(
                sharding_strategy="FULL_SHARD", fsdp_process_group=dist.group.WORLD
            ),
            optimizer_spec=_opt_spec(),
            scheduler_spec=_sched_spec(),
            max_grad_norm=1.0,
            precision=PrecisionSpec.resolve(
                runtime="fsdp2",
                model_dtype=torch.bfloat16,
                gradient_dtype=torch.bfloat16,
            ),
        )
        spec = program_spec(program)
        wrapped = backend.prepare_model(
            program,
            optimizer_target=program.draft_model,
            frozen_modules=program.frozen_modules,
            blocks=spec.partition.blocks,
        )
        runner = DataParallelRunner(wrapped, backend, spec)
        # Grouped einsum, fp32 projection, sinks, and mHC without weight decay.
        names = (
            "backbone.layers.0.self_attn.o_a_proj.weight",
            "backbone.layers.0.self_attn.sinks",
            "backbone.layers.0.attention_connection.fn",
            "confidence_head.proj.weight",
        )
        parameters = dict(program.draft_model.named_parameters())
        before = {name: parameters[name].full_tensor().clone() for name in names}
        torch.manual_seed(10 + rank)
        batches = [
            TrainBatch([f"{rank}-{index}"], "dspark", training_batch(config))
            for index in range(2)
        ]
        loss = train_window(runner, batches).loss
        moved = {
            name: not torch.equal(parameters[name].full_tensor(), before[name])
            for name in names
        }
        state = backend.state_dict()
        report = {"loss": float(loss), "moved": moved}
        if rank == 0:
            path = os.path.join(out_dir, "deepseek_v41_state.pt")
            torch.save(state, path)
            saved = torch.load(path, weights_only=False)["model"]
            report["saved"] = {
                name: str(saved["draft_model." + name].dtype) for name in names
            }
        return report
    finally:
        if backend is not None:
            backend.close()


@unittest.skipUnless(_GLOO, "needs gloo")
class FSDP2RuntimeTest(unittest.TestCase):
    def test_deepseek_v41_stack_steps_and_saves_with_bf16_gradients(self):
        with tempfile.TemporaryDirectory() as workdir:
            reports = spawn_gloo(_deepseek_v41_worker, workdir=workdir)
        self.assertEqual(len(reports), 2)
        for report in reports:
            self.assertTrue(math.isfinite(report["loss"]))
            self.assertEqual(set(report["moved"].values()), {True}, report["moved"])
        self.assertEqual(set(reports[0]["saved"].values()), {"torch.bfloat16"})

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


def _replica_drift_worker(rank, world, out_dir, device="cpu"):
    del world, out_dir
    program = _Uneven().to(device, torch.bfloat16)
    backend = FSDP2TrainingBackend(
        ParallelConfig(
            sharding_strategy="NO_SHARD", fsdp_process_group=dist.group.WORLD
        ),
        optimizer_spec=_opt_spec(),
        scheduler_spec=_sched_spec(),
        max_grad_norm=1.0,
        precision=_FSDP2_BF16,
        replica_check_interval=1,
    )
    try:
        backend.prepare_model(
            program, frozen_modules=(program.block.table,), blocks=("_Block",)
        )
        x = torch.ones(3, 4, dtype=torch.bfloat16, device=device)
        _toy_step(program, backend, x)  # identical copies pass the check
        if rank == 1:
            with torch.no_grad():
                program.head.weight.to_local()[0, 0] += 1.0
        try:
            _toy_step(program, backend, x)
        except RuntimeError as error:
            return {"refused": str(error)}
        return {"refused": ""}
    finally:
        backend.close()


class ReplicaCheckTest(unittest.TestCase):
    def test_the_checksum_tells_one_ulp_in_one_element(self):
        torch.manual_seed(0)
        weights = torch.randn(7, 5)
        nudged = weights.clone()
        nudged[3, 2] = torch.nextafter(nudged[3, 2], torch.tensor(float("inf")))
        same = torch.stack(_bitwise_checksum(weights.clone()))
        self.assertTrue(torch.equal(torch.stack(_bitwise_checksum(weights)), same))
        for word, other in zip(_bitwise_checksum(weights), _bitwise_checksum(nudged)):
            self.assertNotEqual(word.item(), other.item())
        with self.assertRaisesRegex(ValueError, "float32"):
            _bitwise_checksum(weights.to(torch.bfloat16))

    def test_chunked_checksum_matches_full_tensor_and_handles_empty(self):
        torch.manual_seed(1)
        weights = torch.randn(23, 29)  # 667 elements, spans multiple mod-251 cycles
        full = torch.stack(_bitwise_checksum(weights, chunk_size=weights.numel()))
        for chunk_size in (1, 7, 131, 251, 257, 1000):
            with self.subTest(chunk_size=chunk_size):
                chunked = torch.stack(_bitwise_checksum(weights, chunk_size=chunk_size))
                self.assertTrue(torch.equal(chunked, full))
        nudged = weights.clone()
        nudged[20, 17] = torch.nextafter(nudged[20, 17], torch.tensor(float("inf")))
        for word, other in zip(
            _bitwise_checksum(weights, chunk_size=37),
            _bitwise_checksum(nudged, chunk_size=37),
        ):
            self.assertNotEqual(word.item(), other.item())
        empty_sum, empty_weighted = _bitwise_checksum(torch.empty(0, 4))
        self.assertEqual((empty_sum.item(), empty_weighted.item()), (0, 0))

    @unittest.skipUnless(_GLOO, "needs gloo")
    def test_differing_no_shard_replicas_stop_every_rank(self):
        for report in spawn_gloo(_replica_drift_worker):
            self.assertIn("replicas differ", report["refused"])
            self.assertIn("head.weight", report["refused"])
            self.assertNotIn("block.proj.weight", report["refused"])

    def test_the_interval_is_refused_where_each_parameter_has_one_copy(self):
        with self.assertRaisesRegex(ValueError, "replica_check_interval"):
            FSDP2TrainingBackend(
                ParallelConfig(sharding_strategy="SHARD_GRAD_OP"),
                precision=_FSDP2_BF16,
                replica_check_interval=1,
            )
        for bad_interval in (-1, -5, True, False, 1.5):
            with self.subTest(replica_check_interval=bad_interval):
                with self.assertRaisesRegex(ValueError, "replica_check_interval"):
                    FSDP2TrainingBackend(
                        ParallelConfig(sharding_strategy="NO_SHARD"),
                        precision=_FSDP2_BF16,
                        replica_check_interval=bad_interval,
                    )
                with self.assertRaisesRegex(ValueError, "replica_check_interval"):
                    TrainingRuntime.resolve(
                        "fsdp2",
                        model_dtype=torch.bfloat16,
                        sharding_strategy="NO_SHARD",
                        replica_check_interval=bad_interval,
                    )
        with self.assertRaisesRegex(ValueError, "replica_check_interval"):
            TrainingRuntime.resolve(
                "fsdp",
                model_dtype=torch.bfloat16,
                sharding_strategy="NO_SHARD",
                replica_check_interval=1,
            )
        base = {
            "model": {"target_model_path": "target"},
            "data": {"hidden_states_path": "features"},
            "draft": "specforge/config/draft/presets/qwen3-8b-dflash.yaml",
        }
        accepted = Config.model_validate(
            {
                **base,
                "training": {"fsdp_sharding": "NO_SHARD", "replica_check_interval": 5},
            }
        )
        self.assertEqual(accepted.training.replica_check_interval, 5)
        for training in (
            {"replica_check_interval": 5},
            {
                "runtime": "fsdp",
                "fsdp_sharding": "NO_SHARD",
                "replica_check_interval": 5,
            },
        ):
            with self.assertRaisesRegex(ValueError, "replica_check_interval"):
                Config.model_validate({**base, "training": training})

    @unittest.skipUnless(_GLOO, "needs gloo")
    def test_the_configured_interval_reaches_the_backend(self):
        draft = next(d for d in drafts() if d.architecture == "Eagle3DraftModel")
        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(
                FSDP2TrainingBackend, "_assert_replicas_identical", autospec=True
            ) as check,
        ):
            root = Path(tmp)
            config = write_run(root, draft, records=3)
            with process_group(root):
                train(
                    config,
                    "training.fsdp_sharding=NO_SHARD",
                    "training.replica_check_interval=2",
                    "training.save_interval=2",
                    "training.max_steps=4",
                )
        self.assertEqual(check.call_count, 2)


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

    def test_config_refuses_fsdp2_with_cpu_offload_and_allows_usp(self):
        base = {
            "model": {"target_model_path": "target"},
            "data": {"hidden_states_path": "features"},
            "draft": "specforge/config/draft/presets/qwen3-8b-dflash.yaml",
        }
        with self.assertRaisesRegex(ValueError, "optimizer_cpu_offload"):
            Config.model_validate(
                {
                    **base,
                    "training": {"runtime": "fsdp2", "optimizer_cpu_offload": True},
                }
            )
        # The default is fsdp2 too, and the refusal names the way out.
        with self.assertRaisesRegex(ValueError, "training.runtime=fsdp to keep"):
            Config.model_validate({**base, "training": {"optimizer_cpu_offload": True}})
        offloaded = Config.model_validate(
            {**base, "training": {"runtime": "fsdp", "optimizer_cpu_offload": True}}
        )
        self.assertTrue(offloaded.training.optimizer_cpu_offload)
        cfg = Config.model_validate(
            {
                **base,
                "training": {
                    "runtime": "fsdp2",
                    "attention_backend": "usp",
                    "sp_ulysses_size": 2,
                },
            }
        )
        self.assertEqual(cfg.training.runtime, "fsdp2")
        self.assertEqual(cfg.training.attention_backend, "usp")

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
        with (
            self.assertNoLogs("specforge.training.trainer", "WARNING"),
            self.assertRaisesRegex(ValueError, "precision="),
        ):
            build_trainer(fsdp2_bf16, wrong_dtype_state)

        # 4. fsdp2 -> fsdp is refused before wrapping.
        with self.assertRaisesRegex(ValueError, "runtime=fsdp2"):
            build_trainer(fsdp_bf16, fsdp2_state, sharding="SHARD_GRAD_OP")

        # 5. A default is not a decision to migrate: an fsdp checkpoint (or a
        # legacy one) under an unnamed fsdp2 is refused, a named one is logged.
        by_default = replace(fsdp2_bf16, named=False)
        for state in (base_state, legacy_state):
            with self.assertRaisesRegex(ValueError, "leaves training.runtime"):
                build_trainer(by_default, state)
        build_trainer(by_default, fsdp2_state)
        with self.assertLogs("specforge.training.trainer", "WARNING") as logged:
            build_trainer(fsdp2_bf16, base_state)
        self.assertEqual(len(logged.output), 1)
        self.assertIn("migrating /tmp/ckpt", logged.output[0])

    def test_an_unnamed_runtime_is_fsdp2_and_stays_unnamed_in_a_role_config(self):
        """A worker revalidates a full dump; the default must not read as a choice there."""
        from specforge.cli import _config_for_role
        from specforge.training.assembly import _training_runtime

        base = {
            "model": {"target_model_path": "target"},
            "data": {"hidden_states_path": "features"},
            "draft": "specforge/config/draft/presets/qwen3-8b-dflash.yaml",
        }
        for named, expected in ((None, "fsdp2"), ("fsdp2", "fsdp2"), ("fsdp", "fsdp")):
            with (
                self.subTest(runtime=named),
                warnings.catch_warnings(record=True) as caught,
            ):
                warnings.simplefilter("always")
                training = {} if named is None else {"runtime": named}
                cfg = _config_for_role(
                    Config.model_validate({**base, "training": training}), "all"
                )
                runtime = _training_runtime(cfg)
                self.assertEqual(runtime.name, expected)
                self.assertEqual(runtime.named, named is not None)
                # validation runs in every process of a run: it announces nothing
                self.assertFalse(
                    [w for w in caught if "training.runtime" in str(w.message)]
                )

    def test_the_previous_runtime_is_announced_once_by_rank_zero(self):
        from specforge.distributed import Topology
        from specforge.training.assembly import _warn_previous_runtime

        base = {
            "model": {"target_model_path": "target"},
            "data": {"hidden_states_path": "features"},
            "draft": "specforge/config/draft/presets/qwen3-8b-dflash.yaml",
        }

        def notices(topology, **training):
            cfg = Config.model_validate({**base, "training": training})
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                _warn_previous_runtime(cfg, topology)
            self.assertTrue(all(w.category is FutureWarning for w in caught))
            return [str(w.message) for w in caught]

        (notice,) = notices(Topology(), runtime="fsdp")
        self.assertIn("can leave training.runtime unset", notice)
        # An offloading run has nowhere else to go: it is not told to leave.
        (notice,) = notices(Topology(), runtime="fsdp", optimizer_cpu_offload=True)
        self.assertIn("optimizer_cpu_offload", notice)
        self.assertNotIn("unset", notice)
        self.assertEqual(notices(Topology(rank=1, world_size=2), runtime="fsdp"), [])
        self.assertEqual(notices(Topology(), runtime="fsdp2"), [])
        self.assertEqual(notices(Topology()), [])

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
        # The same rules hold when the runtime is left to its default.
        by_default = _training_runtime(
            Config.model_validate({**base, "training": {"gradient_dtype": "bfloat16"}})
        )
        self.assertEqual(by_default.name, "fsdp2")
        self.assertEqual(by_default.precision.gradient_dtype, torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "training.gradient_dtype"):
            Config.model_validate({**base, "training": {"gradient_dtype": "float16"}})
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


@dataclasses.dataclass
class _NonGradMeta:
    tag: str

    def __init__(self, tag: str):
        # Custom signature incompatible with register_dataclass unflatten if touched.
        self.tag = f"meta:{tag}"


@dataclasses.dataclass(frozen=True, kw_only=True)
class _CustomBlockInput:
    meta: _NonGradMeta
    context: torch.Tensor
    cache: Tuple[torch.Tensor, ...] = ()


@dataclasses.dataclass(frozen=True)
class _CustomRouting:
    expert_ids: torch.Tensor
    scores: torch.Tensor


@dataclasses.dataclass(frozen=True)
class _CustomBlockOutput:
    hidden: torch.Tensor
    routing: _CustomRouting


@dataclasses.dataclass
class _CustomRootOutput:
    numerator: torch.Tensor
    denominator: torch.Tensor
    terms: Tuple[Tuple[float, torch.Tensor, torch.Tensor], ...] = ()


class _CustomDataclassBlock(nn.Module):
    def __init__(self, width: int = 4):
        super().__init__()
        self.proj = nn.Linear(width, width, bias=False)
        self.gate = nn.Linear(width, 2, bias=False)

    def forward(
        self, hidden: torch.Tensor, inputs: _CustomBlockInput
    ) -> _CustomBlockOutput:
        mixed = hidden + inputs.context
        for cached in inputs.cache:
            mixed = mixed + cached
        out = self.proj(mixed)
        scores = self.gate(out).softmax(dim=-1)
        ids = scores.argmax(dim=-1, keepdim=True)
        return _CustomBlockOutput(
            hidden=out,
            routing=_CustomRouting(expert_ids=ids, scores=scores),
        )


class _CustomDataclassProgram(nn.Module):
    def __init__(self, width: int = 4):
        super().__init__()
        self.fusion = nn.Linear(width, width, bias=False)
        self.blocks = nn.ModuleList([_CustomDataclassBlock(width) for _ in range(2)])

    def forward(self, x: torch.Tensor) -> _CustomRootOutput:
        # Step into block 0 with a non-grad hidden tensor; only inputs.context
        # carries gradients on the first call, while block 1 also passes a
        # grad-requiring tensor inside inputs.cache.
        meta = _NonGradMeta("step")
        context = self.fusion(x)
        first = self.blocks[0](
            x.detach(), _CustomBlockInput(meta=meta, context=context)
        )
        second = self.blocks[1](
            first.hidden,
            _CustomBlockInput(meta=meta, context=context, cache=(first.hidden,)),
        )
        num = (
            second.hidden.float().pow(2).sum()
            + 0.1
            * (first.routing.scores[..., 0] + second.routing.scores[..., 0])
            .float()
            .sum()
        )
        den = torch.tensor(float(second.hidden.numel()), device=x.device)
        return _CustomRootOutput(
            numerator=num, denominator=den, terms=((1.0, num, den),)
        )


def _collect_all_grad_tensor_ids(value, seen=None):
    if seen is None:
        seen = set()
    if torch.is_tensor(value):
        if value.requires_grad:
            seen.add(id(value))
    elif isinstance(value, dict):
        for item in value.values():
            _collect_all_grad_tensor_ids(item, seen)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_all_grad_tensor_ids(item, seen)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            if field.init:
                _collect_all_grad_tensor_ids(getattr(value, field.name), seen)
    return seen


def _pytree_dataclass_compat_worker(rank: int, world_size: int, out_dir: Path) -> dict:
    from torch.utils._pytree import SUPPORTED_NODES, tree_flatten, tree_unflatten

    import specforge.training.backends.fsdp2 as fsdp2_mod
    from specforge.algorithms.objectives.base import ObjectiveResult
    from specforge.modeling.draft.layers.inputs import (
        ExpertRouting,
        LayerInputs,
        MoELayerOutput,
    )
    from tests.test_modeling.test_canonical_dspark import moe_model_config

    # Fresh spawned process: none of these classes are pre-registered in modeling/algorithms.
    initially_unregistered = all(
        cls not in SUPPORTED_NODES
        for cls in (
            _NonGradMeta,
            _CustomBlockInput,
            _CustomRouting,
            _CustomBlockOutput,
            _CustomRootOutput,
            ObjectiveResult,
            LayerInputs,
            ExpertRouting,
            MoELayerOutput,
        )
    )

    with mock.patch.object(fsdp2_mod, "_NEEDS_PYTREE_DATACLASS_HOOKS", True):
        # 1. Arbitrary custom nested dataclasses + non-grad metadata dataclass.
        torch.manual_seed(0)
        custom = _CustomDataclassProgram(width=4).to(torch.bfloat16)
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
        wrapped = backend.prepare_model(custom, blocks=("_CustomDataclassBlock",))

        # Verify hook ordering: input registration sits at index 0 (before FSDP2
        # _pre_forward) and output registration sits before FSDP2 _post_forward.
        for unit in (custom, *custom.blocks):
            pre_hooks = list(unit._forward_pre_hooks.values())
            post_hooks = list(unit._forward_hooks.values())
            assert pre_hooks[0] is fsdp2_mod._register_input_dataclasses
            assert (
                post_hooks.index(fsdp2_mod._register_output_dataclasses)
                < len(post_hooks) - 1
            )

        # Verify pytree roundtrip sees every grad tensor at the point FSDP2 runs.
        def check_pytree_complete(container):
            expected = _collect_all_grad_tensor_ids(container)
            flat, spec = tree_flatten(container)
            actual = {id(t) for t in flat if torch.is_tensor(t) and t.requires_grad}
            assert actual == expected, f"missed grad tensors: {expected - actual}"
            tree_unflatten(flat, spec)

        for unit in (custom, *custom.blocks):
            unit.register_forward_pre_hook(
                lambda mod, args, kwargs: check_pytree_complete((args, kwargs)),
                prepend=False,
                with_kwargs=True,
            )
            unit.register_forward_hook(
                lambda mod, inp, out: check_pytree_complete(out),
                prepend=False,
            )

        before = [p.full_tensor().detach().clone() for p in backend._trainable]
        x = torch.randn(2, 3, 4, dtype=torch.bfloat16)
        out = wrapped(x)
        loss = out.numerator / out.denominator
        backend.backward(loss, is_boundary=True)
        norm_custom = backend.step()
        after = [p.full_tensor().detach().clone() for p in backend._trainable]
        custom_updated = sum(not torch.equal(a, b) for a, b in zip(before, after))

        # 2. Real Eagle3 (single root ObjectiveResult) and MoE DSpark (LayerInputs + MoELayerOutput).
        eagle_cfg = next(
            c for c in configurations() if c.architecture == "Eagle3DraftModel"
        )
        moe_cfg = moe_model_config()
        real_updated = {}
        for tag, cfg in (("eagle3", eagle_cfg), ("dspark_moe", moe_cfg)):
            torch.manual_seed(7)
            draft = build_draft_model(cfg, dtype=torch.bfloat16)
            if hasattr(draft, "vocabulary"):
                from tests.test_modeling.test_canonical_eagle3 import install_mapping

                install_mapping(draft)
            for name in cfg.target_bindings:
                draft.get_submodule(name).load_target_weight(
                    torch.randn(cfg.vocab_size, cfg.hidden_size)
                )
            raw_batch = training_batch(cfg)
            width = raw_batch["target_last_hidden_states"].shape[-1]
            head = nn.Linear(width, cfg.vocab_size, bias=False)
            frozen = [draft.get_submodule(n) for n in cfg.target_bindings] + [head]
            rt = build_objective_model(draft, target_head=head, frozen_modules=frozen)
            rt.train()
            rt_backend = FSDP2TrainingBackend(
                ParallelConfig(
                    sharding_strategy="FULL_SHARD",
                    fsdp_process_group=dist.group.WORLD,
                ),
                optimizer_spec=_opt_spec(lr=1e-2),
                scheduler_spec=_sched_spec(),
                max_grad_norm=1.0,
                precision=_FSDP2_BF16,
            )
            blocks = program_spec(rt).partition.blocks
            wrapped_rt = rt_backend.prepare_model(
                rt,
                optimizer_target=rt.draft_model,
                frozen_modules=rt.frozen_modules,
                blocks=blocks,
            )
            sharded_units = [rt] + [
                m
                for m in rt.modules()
                if m is not rt and type(m).__name__ in set(blocks)
            ]
            for unit in sharded_units:
                unit.register_forward_pre_hook(
                    lambda mod, args, kwargs: check_pytree_complete((args, kwargs)),
                    prepend=False,
                    with_kwargs=True,
                )
                unit.register_forward_hook(
                    lambda mod, inp, out: check_pytree_complete(out),
                    prepend=False,
                )
            p_before = [p.full_tensor().detach().clone() for p in rt_backend._trainable]
            res = wrapped_rt(raw_batch, step=0, total_steps=10)
            step_loss = (
                sum(c * (num / den.clamp_min(1)) for c, num, den in res.terms)
                if res.terms
                else res.loss
            )
            rt_backend.backward(step_loss, is_boundary=True)
            rt_backend.step()
            p_after = [p.full_tensor().detach().clone() for p in rt_backend._trainable]
            real_updated[tag] = (
                sum(not torch.equal(a, b) for a, b in zip(p_before, p_after)),
                len(p_before),
            )

    return {
        "initially_unregistered": initially_unregistered,
        "non_grad_meta_untouched": _NonGradMeta not in SUPPORTED_NODES,
        "grad_dataclasses_registered": all(
            cls in SUPPORTED_NODES
            for cls in (
                _CustomBlockInput,
                _CustomRouting,
                _CustomBlockOutput,
                _CustomRootOutput,
                ObjectiveResult,
                LayerInputs,
                ExpertRouting,
                MoELayerOutput,
            )
        ),
        "norm_custom_finite": bool(torch.isfinite(norm_custom)),
        "custom_updated": (custom_updated, len(before)),
        "real_updated": real_updated,
    }


@unittest.skipUnless(_GLOO, "needs gloo")
class FSDP2PytreeDataclassHookTest(unittest.TestCase):
    def test_torch_2_12_plus_installs_no_pytree_compat_hooks(self):
        import specforge.training.backends.fsdp2 as fsdp2_mod

        if torch.__version__ < (2, 12):
            self.skipTest("runs on PyTorch >= 2.12")
        self.assertFalse(fsdp2_mod._NEEDS_PYTREE_DATACLASS_HOOKS)
        with gloo_single_rank():
            model = nn.Linear(4, 4, bias=False).to(torch.bfloat16)
            backend = FSDP2TrainingBackend(
                ParallelConfig(
                    sharding_strategy="FULL_SHARD",
                    fsdp_process_group=dist.group.WORLD,
                ),
                precision=_FSDP2_BF16,
            )
            backend.prepare_model(model)
            self.assertNotIn(
                fsdp2_mod._register_input_dataclasses,
                model._forward_pre_hooks.values(),
            )
            self.assertNotIn(
                fsdp2_mod._register_output_dataclasses,
                model._forward_hooks.values(),
            )

    def test_pytree_compat_hooks_register_grad_dataclasses_automatically(self):
        for report in spawn_gloo(_pytree_dataclass_compat_worker):
            self.assertTrue(report["initially_unregistered"])
            self.assertTrue(report["non_grad_meta_untouched"])
            self.assertTrue(report["grad_dataclasses_registered"])
            self.assertTrue(report["norm_custom_finite"])
            self.assertEqual(report["custom_updated"][0], report["custom_updated"][1])
            self.assertEqual(
                report["real_updated"]["eagle3"][0],
                report["real_updated"]["eagle3"][1],
            )
            self.assertEqual(
                report["real_updated"]["dspark_moe"][0],
                report["real_updated"]["dspark_moe"][1],
            )


if __name__ == "__main__":
    unittest.main()
