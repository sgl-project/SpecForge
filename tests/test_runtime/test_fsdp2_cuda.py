# coding=utf-8
"""Focused 2-GPU CUDA/NCCL tests for FSDP2 paths not covered by Gloo or trajectories.

`test_fsdp2_runtime.py` exercises FSDP2 on CPU Gloo, and `test_trajectories.py`
runs every draft family on 2-GPU CUDA with reference (`eager`) kernels. This
module covers the two remaining CUDA-only paths:
1. Production CUDA kernels (`flex_attention`, `fa`/`sdpa`, Liger, Triton
   `GroupedCausalConv`, fused loss, gradient checkpointing) under sharded FSDP2.
2. Live NCCL FSDP1-to-FSDP2 checkpoint migration, which exercises the temporary
   Gloo replay subgroup branch (`dist.get_backend(group) != "gloo"`).
"""

from __future__ import annotations

import math
import os
import socket
import tempfile
import unittest
import uuid
from dataclasses import replace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from specforge.algorithms.objectives import build_objective_model
from specforge.modeling import build_draft_model
from specforge.modeling.draft.layers.kernels import configure_kernels
from specforge.runtime.contracts import TrainBatch
from specforge.training.backend import FSDPTrainingBackend, ParallelConfig
from specforge.training.backends.fsdp2 import FSDP2TrainingBackend
from specforge.training.contracts import (
    OptimizerSpec,
    PrecisionSpec,
    SchedulerSpec,
    StepContext,
)
from specforge.training.program import program_spec
from specforge.training.runner import DataParallelRunner
from tests.test_algorithms.test_objectives import training_batch
from tests.test_runtime import _fixtures as fx
from tests.test_runtime.test_canonical_end_to_end import drafts

CUDA = torch.cuda.is_available()
NGPU = torch.cuda.device_count() if CUDA else 0


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _has_flash_attention() -> bool:
    try:
        from flash_attn import flash_attn_varlen_func  # noqa: F401
    except Exception:
        return False
    return True


def _has_liger() -> bool:
    try:
        from specforge.modeling.draft.layers.kernels import load_liger_kernels

        load_liger_kernels()
    except Exception:
        return False
    return True


def _nccl_worker_entry(rank, world, port, out_dir, prefix, worker, args):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
        device_id=torch.device("cuda", rank),
    )
    try:
        result = worker(rank, world, out_dir, *args)
        if result is not None:
            torch.save(result, os.path.join(out_dir, f"{prefix}_{rank}.pt"))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _spawn_nccl(worker, *args, world=2):
    with tempfile.TemporaryDirectory(prefix="fsdp2_cuda_") as directory:
        prefix = f"nccl_{worker.__name__}_{uuid.uuid4().hex[:8]}"
        mp.spawn(
            _nccl_worker_entry,
            args=(world, _free_port(), directory, prefix, worker, args),
            nprocs=world,
            join=True,
        )
        return [
            torch.load(
                os.path.join(directory, f"{prefix}_{rank}.pt"),
                map_location="cpu",
                weights_only=False,
            )
            for rank in range(world)
        ]


def _build_program(
    config,
    *,
    device,
    backend="sdpa",
    use_liger=False,
    use_fused_conv=False,
    fused_loss=False,
    gradient_checkpointing=False,
    extra_options=None,
):
    model_backend = "sdpa" if backend == "fa" else backend
    draft = build_draft_model(
        config, backend=model_backend, device=device, dtype=torch.bfloat16
    )
    if hasattr(draft, "vocabulary"):
        selected = torch.arange(config.draft_vocab_size, device=device)
        draft.vocabulary.load_mapping(
            t2d=torch.arange(config.vocab_size, device=device)
            < config.draft_vocab_size,
            d2t=torch.zeros_like(selected),
        )
    bound = [draft.get_submodule(name) for name in config.target_bindings]
    for module in bound:
        module.load_target_weight(
            torch.randn(
                config.vocab_size,
                config.hidden_size,
                device=device,
                dtype=torch.bfloat16,
            )
        )
    configure_kernels(draft, use_liger=use_liger, use_fused_conv=use_fused_conv)
    if gradient_checkpointing and hasattr(draft, "backbone"):
        draft.backbone.gradient_checkpointing = True
    options = {"num_anchors": 2} if config.spec_config.protocol else {}
    if extra_options:
        options.update(extra_options)
    width = training_batch(config)["target_last_hidden_states"].shape[-1]
    head = nn.Linear(
        width, config.vocab_size, bias=False, device=device, dtype=torch.bfloat16
    )
    return build_objective_model(
        draft,
        options=options,
        target_head=head,
        frozen_modules=bound + [head],
        loss={"fused": fused_loss},
        attention_backend=backend,
    )


def _make_batches(config, count, seed, device, *, seq_len=32):
    with torch.random.fork_rng(devices=[device]):
        torch.manual_seed(seed)
        batches = []
        for idx in range(count):
            tensors = {
                k: v.detach().to(device) for k, v in training_batch(config).items()
            }
            orig = tensors["input_ids"].shape[1]
            if orig != seq_len:
                reps = (seq_len + orig - 1) // orig
                tensors = {
                    k: (
                        v.repeat(1, reps)[:, :seq_len].contiguous()
                        if v.ndim == 2
                        else (
                            v.repeat(1, reps, 1)[:, :seq_len, :].contiguous()
                            if v.ndim == 3
                            else v
                        )
                    )
                    for k, v in tensors.items()
                }
                tensors["loss_mask"] = torch.ones_like(tensors["input_ids"])
                tensors["loss_mask"][:, :2] = 0
                tensors["loss_mask"][:, -1] = 0
                tensors["attention_mask"] = torch.ones_like(tensors["input_ids"])
            batches.append(TrainBatch([f"{seed}-{idx}"], config.architecture, tensors))
        return batches


def _head_dim_16(config):
    """Inductor FlexAttention requires head_dim >= 16; keep hidden_size=32 intact."""
    return replace(
        config,
        attention_configs={
            name: replace(
                node, num_attention_heads=2, num_key_value_heads=1, head_dim=16
            )
            for name, node in config.attention_configs.items()
        },
    )


def _production_kernels_worker(rank, world, out_dir):
    del world, out_dir
    device = torch.device("cuda", rank)
    by_arch = {cfg.architecture: cfg for cfg in drafts()}
    cases = [
        (
            "dflash2_flex_liger_conv_sgo_fp32",
            _head_dim_16(by_arch["DFlash2DraftModel"]),
            "SHARD_GRAD_OP",
            torch.float32,
            dict(
                backend="flex_attention",
                use_liger=_has_liger(),
                use_fused_conv=True,
                fused_loss=True,
            ),
        ),
        (
            "eagle3_fa_gc_full_bf16",
            _head_dim_16(by_arch["Eagle3DraftModel"]),
            "FULL_SHARD",
            torch.bfloat16,
            dict(
                backend="fa" if _has_flash_attention() else "sdpa",
                fused_loss=True,
                gradient_checkpointing=True,
                extra_options={"ttt_length": 4},
            ),
        ),
    ]
    report = {}
    for label, cfg, sharding, grad_dtype, opts in cases:
        backend = None
        try:
            torch.manual_seed(21)
            torch.cuda.manual_seed_all(21)
            prog = _build_program(cfg, device=device, **opts)
            backend = FSDP2TrainingBackend(
                ParallelConfig(
                    sharding_strategy=sharding, fsdp_process_group=dist.group.WORLD
                ),
                optimizer_spec=OptimizerSpec(
                    kind="adamw",
                    lr=5e-3,
                    weight_decay=0.01,
                    param_group_policy="no_decay_1d",
                ),
                scheduler_spec=SchedulerSpec(kind="cosine", total_steps=10),
                max_grad_norm=1.0,
                precision=PrecisionSpec.resolve(
                    runtime="fsdp2",
                    model_dtype=torch.bfloat16,
                    gradient_dtype=grad_dtype,
                ),
            )
            spec = program_spec(prog)
            wrapped = backend.prepare_model(
                prog,
                optimizer_target=prog.draft_model,
                frozen_modules=prog.frozen_modules,
                blocks=spec.partition.blocks,
            )
            runner = DataParallelRunner(wrapped, backend, spec)
            metrics = fx.train_window(
                runner,
                _make_batches(cfg, 2, seed=100 + rank, device=device),
                ctx=StepContext(global_step=0, total_steps=10, accumulation_steps=2),
            )
            report[label] = {
                "loss": float(metrics.loss),
                "grad_norm": float(metrics.grad_norm),
                "fused": all(
                    g.get("fused") is True for g in backend.optimizer.param_groups
                ),
            }
        finally:
            if backend is not None:
                backend.close()
    return report


def _nccl_fsdp1_to_fsdp2_worker(rank, world, out_dir):
    del world, out_dir
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    device = torch.device("cuda", rank)
    cfg = next(c for c in drafts() if c.architecture == "DFlashDraftModel")
    opt_spec = OptimizerSpec(
        kind="adamw", lr=1e-2, weight_decay=0.05, param_group_policy="no_decay_1d"
    )
    sched_spec = SchedulerSpec(kind="cosine", total_steps=10)
    ref_backend = None
    f2_backend = None
    try:
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        ref_prog = _build_program(cfg, device=device)
        shapes = [p.shape for p in ref_prog.draft_model.parameters() if p.requires_grad]
        ref_backend = FSDPTrainingBackend(
            ParallelConfig(
                sharding_strategy="SHARD_GRAD_OP", fsdp_process_group=dist.group.WORLD
            ),
            precision=PrecisionSpec.resolve(
                runtime="fsdp",
                model_dtype=torch.bfloat16,
                sharding_strategy="SHARD_GRAD_OP",
            ),
            optimizer_spec=opt_spec,
            scheduler_spec=sched_spec,
            max_grad_norm=1.0,
        )
        spec = program_spec(ref_prog)
        ref_wrapped = ref_backend.prepare_model(
            ref_prog,
            optimizer_target=ref_prog.draft_model,
            frozen_modules=ref_prog.frozen_modules,
            blocks=spec.partition.blocks,
        )
        ref_runner = DataParallelRunner(ref_wrapped, ref_backend, spec)
        for window in range(2):
            fx.train_window(
                ref_runner,
                _make_batches(cfg, 2, seed=50 * window + rank, device=device),
            )

        spans = {}
        for unit in ref_backend.module.modules():
            if isinstance(unit, FSDP) and unit._handle is not None:
                flat = unit._handle.flat_param
                for param, info in zip(flat._params, flat._shard_param_infos):
                    spans[id(param)] = (
                        (info.intra_param_start_idx, info.intra_param_end_idx + 1)
                        if info.in_shard
                        else None
                    )
        opt = ref_backend.optimizer
        mine = [
            (
                spans[id(p)],
                m.detach().cpu().clone(),
                {
                    k: v.detach().cpu().clone() if torch.is_tensor(v) else v
                    for k, v in opt.optimizer.state.get(m, {}).items()
                },
            )
            for p, m in zip(opt.model_params, opt.fp32_params)
        ]
        everyone = [None] * dist.get_world_size()
        dist.all_gather_object(everyone, mine, group=dist.group.WORLD)
        expected = []
        for idx, shape in enumerate(shapes):
            numel = int(torch.Size(shape).numel())
            master, m1, m2 = torch.zeros(numel), torch.zeros(numel), torch.zeros(numel)
            step_val = None
            for parts in everyone:
                span, vals, st = parts[idx]
                if span is None:
                    continue
                master[span[0] : span[1]] = vals.reshape(-1)
                if st:
                    step_val = float(st["step"])
                    m1[span[0] : span[1]] = st["exp_avg"].reshape(-1)
                    m2[span[0] : span[1]] = st["exp_avg_sq"].reshape(-1)
            expected.append(
                (master.view(shape), step_val, m1.view(shape), m2.view(shape))
            )

        saved_state = ref_backend.state_dict()

        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        f2_prog = _build_program(cfg, device=device)
        f2_backend = FSDP2TrainingBackend(
            ParallelConfig(
                sharding_strategy="SHARD_GRAD_OP", fsdp_process_group=dist.group.WORLD
            ),
            optimizer_spec=opt_spec,
            scheduler_spec=sched_spec,
            max_grad_norm=1.0,
            precision=PrecisionSpec.resolve(
                runtime="fsdp2", model_dtype=torch.bfloat16
            ),
        )
        f2_wrapped = f2_backend.prepare_model(
            f2_prog,
            optimizer_target=f2_prog.draft_model,
            frozen_modules=f2_prog.frozen_modules,
            blocks=spec.partition.blocks,
            retain_reference_layout=True,
        )
        f2_runner = DataParallelRunner(f2_wrapped, f2_backend, spec)
        f2_backend.load_state_dict(
            {"optimizer": saved_state["optimizer"], "rng": saved_state["rng"]}
        )

        trainable = [p for p in f2_prog.draft_model.parameters() if p.requires_grad]
        mismatches = []
        for idx, (param, (exp_m, exp_step, exp_m1, exp_m2)) in enumerate(
            zip(trainable, expected)
        ):
            st = f2_backend.optimizer.state.get(param, {})
            ok = torch.equal(param.full_tensor().cpu(), exp_m)
            if exp_step is None:
                ok = ok and not st
            else:
                ok = (
                    ok
                    and float(st["step"]) == exp_step
                    and torch.equal(st["exp_avg"].full_tensor().cpu(), exp_m1)
                    and torch.equal(st["exp_avg_sq"].full_tensor().cpu(), exp_m2)
                )
            if not ok:
                mismatches.append(idx)

        next_metrics = fx.train_window(
            f2_runner, _make_batches(cfg, 2, seed=300 + rank, device=device)
        )
        return {
            "mismatches": mismatches,
            "cleared_layout": f2_backend._reference_layout is None,
            "next_loss": float(next_metrics.loss),
            "next_grad_norm": float(next_metrics.grad_norm),
        }
    finally:
        if f2_backend is not None:
            f2_backend.close()
        if ref_backend is not None:
            ref_backend.close()


def _cuda_cpu_offload_worker(rank, world, out_dir):
    del world, out_dir
    from specforge.optimizer import local_tensor

    device = torch.device("cuda", rank)
    cfg = _head_dim_16(
        next(c for c in drafts() if c.architecture == "DFlashDraftModel")
    )
    report = {}
    for sharding in ("SHARD_GRAD_OP", "FULL_SHARD", "NO_SHARD"):
        off_backend = res_backend = None
        try:
            torch.manual_seed(19)
            torch.cuda.manual_seed_all(19)
            prog = _build_program(cfg, device=device, backend="sdpa", fused_loss=True)
            off_backend = FSDP2TrainingBackend(
                ParallelConfig(
                    sharding_strategy=sharding, fsdp_process_group=dist.group.WORLD
                ),
                optimizer_spec=OptimizerSpec(
                    kind="adamw", lr=5e-3, offload_master=True
                ),
                scheduler_spec=SchedulerSpec(kind="cosine", total_steps=10),
                max_grad_norm=1.0,
                precision=PrecisionSpec.resolve(
                    runtime="fsdp2", model_dtype=torch.bfloat16
                ),
            )
            spec = program_spec(prog)
            wrapped = off_backend.prepare_model(
                prog,
                optimizer_target=prog.draft_model,
                frozen_modules=prog.frozen_modules,
                blocks=spec.partition.blocks,
            )
            runner = DataParallelRunner(wrapped, off_backend, spec)
            param_devices = sorted(
                {local_tensor(p).device.type for p in off_backend._trainable}
            )
            all_pinned = all(
                local_tensor(p).is_pinned() for p in off_backend._trainable
            )
            metrics = fx.train_window(
                runner,
                _make_batches(cfg, 2, seed=400 + rank, device=device),
                ctx=StepContext(global_step=0, total_steps=10, accumulation_steps=2),
            )
            saved = off_backend.state_dict()

            # Resume the offloaded checkpoint back onto resident CUDA fused AdamW.
            torch.manual_seed(19)
            torch.cuda.manual_seed_all(19)
            res_prog = _build_program(
                cfg, device=device, backend="sdpa", fused_loss=True
            )
            res_backend = FSDP2TrainingBackend(
                ParallelConfig(
                    sharding_strategy=sharding, fsdp_process_group=dist.group.WORLD
                ),
                optimizer_spec=OptimizerSpec(
                    kind="adamw", lr=5e-3, offload_master=False
                ),
                scheduler_spec=SchedulerSpec(kind="cosine", total_steps=10),
                max_grad_norm=1.0,
                precision=PrecisionSpec.resolve(
                    runtime="fsdp2", model_dtype=torch.bfloat16
                ),
            )
            res_wrapped = res_backend.prepare_model(
                res_prog,
                optimizer_target=res_prog.draft_model,
                frozen_modules=res_prog.frozen_modules,
                blocks=spec.partition.blocks,
            )
            res_runner = DataParallelRunner(res_wrapped, res_backend, spec)
            res_backend.load_state_dict(
                {"optimizer": saved["optimizer"], "rng": saved["rng"]}
            )
            res_metrics = fx.train_window(
                res_runner,
                _make_batches(cfg, 2, seed=500 + rank, device=device),
                ctx=StepContext(global_step=1, total_steps=10, accumulation_steps=2),
            )
            report[sharding] = {
                "compute_device": str(off_backend.compute_device),
                "runner_device": str(runner._device()),
                "param_devices": param_devices,
                "all_pinned": all_pinned,
                "offload_unfused": all(
                    g.get("fused") is None for g in off_backend.optimizer.param_groups
                ),
                "resumed_fused": all(
                    g.get("fused") is True for g in res_backend.optimizer.param_groups
                ),
                "loss": float(metrics.loss),
                "grad_norm": float(metrics.grad_norm),
                "resumed_loss": float(res_metrics.loss),
                "resumed_grad_norm": float(res_metrics.grad_norm),
            }
        finally:
            if res_backend is not None:
                res_backend.close()
            if off_backend is not None:
                off_backend.close()
    return report


def _cuda_frozen_prefetch_and_nan_worker(rank, world, out_dir):
    del world, out_dir
    from torch.distributed.tensor import DTensor

    device = torch.device("cuda", rank)
    base_cfg = _head_dim_16(
        next(c for c in drafts() if c.architecture == "DFlashDraftModel")
    )
    # Build a 3-layer draft so freezing layer 0 still leaves 2 trainable sibling
    # DecoderLayers to exercise explicit FSDP2 forward/backward prefetch.
    cfg = replace(base_cfg, layer_types=(base_cfg.layer_types[0],) * 3)
    backend = None
    try:
        torch.manual_seed(29)
        torch.cuda.manual_seed_all(29)
        prog = _build_program(cfg, device=device, backend="sdpa", fused_loss=True)
        # Simulate training.frozen on layer 0 plus one projection inside layer 1.
        prog.draft_model.backbone.layers[0].requires_grad_(False)
        first_layer1_param = next(prog.draft_model.backbone.layers[1].parameters())
        first_layer1_param.requires_grad_(False)
        frozen_before = {
            name: p.detach().clone()
            for name, p in prog.draft_model.named_parameters()
            if not p.requires_grad
        }

        backend = FSDP2TrainingBackend(
            ParallelConfig(
                sharding_strategy="FULL_SHARD", fsdp_process_group=dist.group.WORLD
            ),
            optimizer_spec=OptimizerSpec(kind="adamw", lr=5e-3),
            scheduler_spec=SchedulerSpec(kind="cosine", total_steps=10),
            max_grad_norm=1.0,
            precision=PrecisionSpec.resolve(
                runtime="fsdp2", model_dtype=torch.bfloat16
            ),
        )
        spec = program_spec(prog)
        wrapped = backend.prepare_model(
            prog,
            optimizer_target=prog.draft_model,
            frozen_modules=prog.frozen_modules,
            blocks=spec.partition.blocks,
        )
        runner = DataParallelRunner(wrapped, backend, spec)
        frozen_plain_cuda_bf16 = all(
            not isinstance(p, DTensor)
            and p.device == device
            and p.dtype == torch.bfloat16
            for p in prog.draft_model.parameters()
            if not p.requires_grad
        )
        prefetch_chain_lens = [len(chain) for chain in backend._prefetch_chains]

        # Window 1: clean step with frozen params + multi-layer FULL_SHARD prefetch.
        batches = _make_batches(cfg, 2, seed=600 + rank, device=device)
        metrics = fx.train_window(
            runner,
            batches,
            ctx=StepContext(global_step=0, total_steps=10, accumulation_steps=2),
        )
        frozen_unchanged = all(
            torch.equal(prog.draft_model.get_parameter(name).detach(), before)
            for name, before in frozen_before.items()
        )

        # Window 2: asymmetric single-rank NaN on boundary micro-batch, then clean step.
        bad_batches = _make_batches(cfg, 2, seed=700 + rank, device=device)
        if rank == 1:
            bad_batches[1].tensors["hidden_states"] = (
                bad_batches[1].tensors["hidden_states"].clone()
            )
            bad_batches[1].tensors["hidden_states"].fill_(float("nan"))
        nan_raised = False
        try:
            fx.train_window(
                runner,
                bad_batches,
                ctx=StepContext(global_step=1, total_steps=10, accumulation_steps=2),
            )
        except FloatingPointError:
            nan_raised = True
        grads_cleared = all(p.grad is None for p in backend._trainable)

        # Reset runner pending handle by building a fresh runner over the same
        # backend (DataParallelRunner intentionally refuses to step past a failed
        # handle, while the backend itself must remain cleanly reusable).
        clean_runner = DataParallelRunner(wrapped, backend, spec)
        rec_metrics = fx.train_window(
            clean_runner,
            _make_batches(cfg, 2, seed=800 + rank, device=device),
            ctx=StepContext(global_step=1, total_steps=10, accumulation_steps=2),
        )
        return {
            "frozen_plain_cuda_bf16": frozen_plain_cuda_bf16,
            "prefetch_chain_lens": prefetch_chain_lens,
            "loss": float(metrics.loss),
            "grad_norm": float(metrics.grad_norm),
            "frozen_unchanged": frozen_unchanged,
            "nan_raised": nan_raised,
            "grads_cleared": grads_cleared,
            "rec_loss": float(rec_metrics.loss),
            "rec_grad_norm": float(rec_metrics.grad_norm),
        }
    finally:
        if backend is not None:
            backend.close()


@unittest.skipUnless(CUDA and NGPU >= 2, "requires >=2 CUDA GPUs")
class FSDP2CudaTest(unittest.TestCase):
    def test_production_kernels_under_sharded_fsdp2(self):
        reports = _spawn_nccl(_production_kernels_worker, world=2)
        for label, info in reports[0].items():
            with self.subTest(case=label):
                self.assertTrue(math.isfinite(info["loss"]))
                self.assertTrue(
                    math.isfinite(info["grad_norm"]) and info["grad_norm"] > 0
                )
                self.assertTrue(info["fused"])

    def test_live_nccl_fsdp1_to_fsdp2_migration(self):
        reports = _spawn_nccl(_nccl_fsdp1_to_fsdp2_worker, world=2)
        for res in reports:
            self.assertTrue(res["cleared_layout"])
            self.assertEqual(res["mismatches"], [])
            self.assertTrue(math.isfinite(res["next_loss"]))
            self.assertTrue(math.isfinite(res["next_grad_norm"]))

    def test_cpu_offload_policy_end_to_end_on_cuda(self):
        reports = _spawn_nccl(_cuda_cpu_offload_worker, world=2)
        for rank, rep in enumerate(reports):
            for sharding, info in rep.items():
                with self.subTest(rank=rank, sharding=sharding):
                    self.assertEqual(info["compute_device"], f"cuda:{rank}")
                    self.assertEqual(info["runner_device"], f"cuda:{rank}")
                    self.assertEqual(info["param_devices"], ["cpu"])
                    self.assertTrue(info["all_pinned"])
                    self.assertTrue(info["offload_unfused"])
                    self.assertTrue(info["resumed_fused"])
                    self.assertTrue(math.isfinite(info["loss"]))
                    self.assertTrue(
                        math.isfinite(info["grad_norm"]) and info["grad_norm"] > 0
                    )
                    self.assertTrue(math.isfinite(info["resumed_loss"]))
                    self.assertTrue(
                        math.isfinite(info["resumed_grad_norm"])
                        and info["resumed_grad_norm"] > 0
                    )

    def test_frozen_params_prefetch_and_asymmetric_nan_recovery_on_cuda(self):
        reports = _spawn_nccl(_cuda_frozen_prefetch_and_nan_worker, world=2)
        for rank, info in enumerate(reports):
            with self.subTest(rank=rank):
                self.assertTrue(info["frozen_plain_cuda_bf16"])
                self.assertEqual(info["prefetch_chain_lens"], [2])
                self.assertTrue(math.isfinite(info["loss"]))
                self.assertTrue(
                    math.isfinite(info["grad_norm"]) and info["grad_norm"] > 0
                )
                self.assertTrue(info["frozen_unchanged"])
                self.assertTrue(info["nan_raised"])
                self.assertTrue(info["grads_cleared"])
                self.assertTrue(math.isfinite(info["rec_loss"]))
                self.assertTrue(
                    math.isfinite(info["rec_grad_norm"]) and info["rec_grad_norm"] > 0
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
