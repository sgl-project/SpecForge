# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""The FSDP2 runtime: fp32 masters, low-precision compute, fp32 gradients."""

from __future__ import annotations

import contextlib
import dataclasses
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import torch
import torch.distributed as dist
from torch import nn
from torch.utils._pytree import SUPPORTED_NODES

from specforge.optimizer import FSDP2_OPTIMIZER_FORMAT_KEY, local_tensor
from specforge.training.backend import (
    FSDPTrainingBackend,
    ParallelConfig,
    _foreach_scale_,
    _optimizer_params,
)
from specforge.training.contracts import (
    OptimizerSpec,
    PrecisionSpec,
    RankFailure,
    SchedulerSpec,
)

#: Sharding strategy names (``training.fsdp_sharding``) and what they mean here.
#: ``NO_SHARD`` replicates (hybrid sharding with one rank per shard group).
_RESHARD_AFTER_FORWARD = {
    "FULL_SHARD": True,
    "SHARD_GRAD_OP": False,
    "NO_SHARD": False,
}

#: Before PyTorch 2.12 (pytorch/pytorch#174692), FSDP2 traversed forward inputs
#: and outputs via pytree and missed grad tensors inside unregistered dataclasses.
_NEEDS_PYTREE_DATACLASS_HOOKS = torch.__version__ < (2, 12)


class FSDP2TrainingBackend(FSDPTrainingBackend):
    """Data-parallel runtime on FSDP2 with fp32 masters.

    The trainable draft is stored in fp32: its parameters are the optimizer's
    masters, so any optimizer from the shared registry (``torch.optim.AdamW``,
    ``Muon``, custom optimizers) updates the sharded DTensor parameters
    directly without a separate master-copy wrapper. Forward and backward run
    in the spec's compute dtype; gradients are upcast to fp32 as they are
    produced, accumulate across micro-batches in fp32 and are reduced across
    ranks in fp32. Frozen modules stay as built, replicated and outside the
    optimizer. The wrapper never casts the program's inputs.

    The runner sees the reference backend's contract: one call per
    micro-batch, the window's gradient collective at its boundary, gradients
    averaged over the ranks (FSDP2's default), and a runtime-owned step that
    clips, validates scalars in one host read, steps, clears and schedules.

    Limit (torch 2.14, with ``gradient_dtype=fp32``): a parameter that receives
    no gradient on an earlier micro-batch of a window but one on its last fails
    FSDP2's reduce-scatter, which then holds that gradient in the compute dtype
    beside the others' fp32 accumulators ("FSDP reduce-scatter expects uniform
    gradient dtype"). Opting into ``gradient_dtype=compute_dtype`` avoids this
    by accumulating and reducing uniformly in the compute dtype (with sharded
    grads still cast to the fp32 masters after reduction).
    """

    name = "fsdp2"
    FORMAT_KEY = FSDP2_OPTIMIZER_FORMAT_KEY

    def __init__(
        self,
        parallel: ParallelConfig,
        *,
        optimizer_factory: Optional[Callable[[nn.Module], Any]] = None,
        optimizer_spec: Optional[OptimizerSpec] = None,
        scheduler_spec: Optional[SchedulerSpec] = None,
        max_grad_norm: Optional[float] = None,
        precision: PrecisionSpec,
        replica_check_interval: int = 0,
    ) -> None:
        """
        Args:
            replica_check_interval: ``NO_SHARD`` only. Every that many optimizer
                steps, raise on every rank when the ranks' copies of a trainable
                parameter differ; 0 never checks.

        Raises:
            ValueError: An unknown sharding strategy, a precision this runtime
                does not hold (fp32 parameters as masters, fp32 or compute-dtype
                gradients and fp32 floating buffers), a negative or non-integer
                ``replica_check_interval``, or a replica check under a strategy
                that keeps one copy of each parameter.
        """
        if parallel.sharding_strategy not in _RESHARD_AFTER_FORWARD:
            raise ValueError(
                f"unknown sharding strategy {parallel.sharding_strategy!r}; "
                f"expected one of {sorted(_RESHARD_AFTER_FORWARD)}"
            )
        if (
            isinstance(replica_check_interval, bool)
            or not isinstance(replica_check_interval, int)
            or replica_check_interval < 0
        ):
            raise ValueError(
                "replica_check_interval must be an int >= 0, "
                f"got {replica_check_interval!r}"
            )
        if replica_check_interval and parallel.sharding_strategy != "NO_SHARD":
            raise ValueError(
                "replica_check_interval compares the copies NO_SHARD keeps on "
                f"every rank; {parallel.sharding_strategy} keeps one copy of each "
                "parameter"
            )
        super().__init__(
            parallel,
            optimizer_factory=optimizer_factory,
            optimizer_spec=optimizer_spec,
            scheduler_spec=scheduler_spec,
            max_grad_norm=max_grad_norm,
            precision=precision,
        )
        self.compute_dtype = precision.compute_dtype
        self._trainable: Tuple[nn.Parameter, ...] = ()
        self._artifact_dtypes: Dict[str, torch.dtype] = {}
        self._owned_groups: Tuple[Any, ...] = ()
        self._reference_layout: Optional[dict] = None
        self._replica_check_interval = replica_check_interval
        self._replica_group: Any = None
        self._optimizer_steps = 0

    def _validate_precision(self, precision: PrecisionSpec) -> None:
        if not (
            precision.parameter_dtype == torch.float32
            and precision.gradient_dtype in (torch.float32, precision.compute_dtype)
            and precision.master_dtype is None
            and precision.buffer_dtype == torch.float32
        ):
            raise ValueError(
                "the fsdp2 runtime holds fp32 parameters as the masters, fp32 or "
                "compute-dtype gradients and fp32 floating buffers; "
                f"{precision} asks otherwise"
            )

    @property
    def optimizer_state_is_replicated(self) -> bool:
        # NO_SHARD replicates every parameter, so every rank holds the same
        # masters and moments; sharded states are each rank's own.
        return self.parallel_config.sharding_strategy == "NO_SHARD"

    def close(self) -> None:
        """Destroy any auxiliary mesh subgroups created for ``NO_SHARD``."""
        groups, self._owned_groups = self._owned_groups, ()
        for group in groups:
            dist.destroy_process_group(group)

    def prepare_model(
        self,
        model: nn.Module,
        *,
        wrap: bool = True,
        optimizer_target: Optional[nn.Module] = None,
        frozen_modules: Tuple[nn.Module, ...] = (),
        blocks: Tuple[str, ...] = (),
        retain_reference_layout: bool = False,
    ) -> nn.Module:
        """Store the trainable draft in fp32 and shard it with FSDP2.

        Args:
            model: The program.
            wrap: Must be True; FSDP2 always wraps the program.
            optimizer_target: The module whose parameters the optimizer takes;
                the program when omitted.
            frozen_modules: Frozen modules of ``model``: kept as built,
                replicated.
            blocks: Class names of the modules sharded as one unit each.
            retain_reference_layout: Capture a meta-device copy of the
                unwrapped module tree so ``load_state_dict`` can translate an
                ``fsdp`` (FSDP1/DDP) checkpoint. Kept False on fresh runs so no
                extra module graph is retained, and freed as soon as
                ``load_state_dict`` finishes.

        Raises:
            ValueError: A frozen module holds a trainable parameter, or
                ``wrap`` is False.
        """
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        if not wrap:
            raise ValueError("the FSDP2 runtime requires wrap=True")
        if any(
            p.requires_grad for module in frozen_modules for p in module.parameters()
        ):
            raise ValueError("frozen modules must contain only frozen parameters")
        block_classes = {
            type(module)
            for module in model.modules()
            if type(module).__name__ in blocks
        }
        # As the reference runtime: names that match nothing would train the
        # program as one root unit. Validate before mutating model dtypes or
        # creating mesh subgroups so failure is side-effect-free.
        if blocks and not block_classes:
            raise ValueError(
                f"blocks {sorted(blocks)} name no module class of the model"
            )
        target = model if optimizer_target is None else optimizer_target
        if retain_reference_layout:
            from .reference_state import empty_structure

            names = {id(module): name for name, module in model.named_modules()}
            self._reference_layout = dict(
                structure=empty_structure(model),
                trainable=names[id(target)],
                frozen=tuple(names[id(module)] for module in frozen_modules),
                blocks=tuple(blocks),
            )
        else:
            self._reference_layout = None
        self._artifact_dtypes = _store_in_fp32(
            model,
            frozen_modules=frozen_modules,
            artifact_dtype=self.precision.artifact_dtype,
        )
        mesh = self._mesh(next(model.parameters()).device)
        policy = MixedPrecisionPolicy(
            param_dtype=self.compute_dtype,
            reduce_dtype=self.precision.gradient_dtype,
            cast_forward_inputs=False,
        )
        reshard = _RESHARD_AFTER_FORWARD[self.parallel_config.sharding_strategy]
        common_options = dict(
            mesh=mesh,
            mp_policy=policy,
            # Every unit, not only the root: a frozen table inside a block is
            # otherwise taken by that block's unit before the root sees it.
            ignored_params={
                p for module in frozen_modules for p in module.parameters()
            },
        )
        # Wrap blocks bottom-up so nested _no_split_modules claim inner blocks
        # before their enclosing modules, and keep root reshard_after_forward=False
        # so FULL_SHARD does not immediately re-gather the root group for backward.
        block_modules = [
            module
            for module in model.modules()
            if module is not model and type(module) in block_classes
        ]
        for module in reversed(block_modules):
            _shard_unit(
                module, fully_shard, reshard_after_forward=reshard, **common_options
            )
        _shard_unit(model, fully_shard, reshard_after_forward=False, **common_options)
        if self.parallel_config.sharding_strategy == "NO_SHARD":
            self._replica_group = mesh.get_group("replicate")
            _broadcast_replicas(model, self._replica_group)
        self.module = model
        self._wrapped = True
        self._wrapper_kind = "fsdp2"
        self.auto_wrap_block_classes = block_classes
        self.ignored_frozen_modules = frozen_modules
        self._trainable = tuple(p for p in target.parameters() if p.requires_grad)
        if self._optimizer_spec is not None:
            self._build_configured_optimizer(target)
        elif self._optimizer_factory is not None:
            self.set_optimizer(self._optimizer_factory(target))
        return self.module

    def _build_configured_optimizer(self, target: nn.Module) -> None:
        from specforge.lr_scheduler import build_lr_scheduler
        from specforge.optimizer import build_optimizer

        if self._max_grad_norm is None:
            raise ValueError("optimizer_spec requires max_grad_norm")
        if self._scheduler_spec is None:
            raise ValueError("optimizer_spec requires scheduler_spec")
        optimizer = build_optimizer(target, self._optimizer_spec)
        self.set_optimizer(
            optimizer, scheduler=build_lr_scheduler(optimizer, self._scheduler_spec)
        )

    def _mesh(self, device: torch.device):
        from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

        group = self.parallel_config.fsdp_process_group
        world = dist.get_world_size(group)
        if self.parallel_config.sharding_strategy == "NO_SHARD":
            if world != dist.get_world_size():
                raise ValueError(
                    "the fsdp2 runtime replicates (NO_SHARD) over every rank of the "
                    f"job; its group has {world} of {dist.get_world_size()}"
                )
            # Replicated: hybrid sharding with one rank per shard group. The
            # meshes create their groups here, on every rank in one order.
            mesh = init_device_mesh(
                device.type, (world, 1), mesh_dim_names=("replicate", "shard")
            )
            owned = []
            seen = {id(dist.group.WORLD)}
            for dim in ("replicate", "shard"):
                sub = mesh.get_group(dim)
                if id(sub) not in seen:
                    seen.add(id(sub))
                    owned.append(sub)
            self._owned_groups = tuple(owned)
            return mesh
        return DeviceMesh.from_group(group or dist.group.WORLD, device.type)

    def backward(self, loss: torch.Tensor, *, is_boundary: bool = True) -> None:
        """Backward one micro-batch; the gradient collective runs at the boundary.

        Between boundaries FSDP2 skips the gradient collective so a window
        reduces once. ``SHARD_GRAD_OP`` and ``NO_SHARD`` keep parameters
        gathered across micro-batches, whereas ``FULL_SHARD`` reshards after
        each backward to preserve its lower parameter-memory peak. Sync and
        reshard flags are restored in ``finally``.
        """
        if is_boundary:
            loss.backward()
            return
        reshard = _RESHARD_AFTER_FORWARD[self.parallel_config.sharding_strategy]
        self.module.set_requires_gradient_sync(False)
        self.module.set_reshard_after_backward(reshard)
        try:
            loss.backward()
        finally:
            self.module.set_requires_gradient_sync(True)
            self.module.set_reshard_after_backward(True)

    def accumulation_context(self, *, is_boundary: bool = True):
        return contextlib.nullcontext()

    def scale_gradients(self, factor: torch.Tensor) -> None:
        if self.module is None:
            raise RuntimeError("scale_gradients called before prepare_model")
        grads = [local_tensor(p.grad) for p in self._trainable if p.grad is not None]
        if grads:
            with torch.no_grad():
                _foreach_scale_(grads, factor.to(grads[0].device))

    def step(
        self, *, loss_denominator: Optional[torch.Tensor] = None
    ) -> Optional[torch.Tensor]:
        grad_norm = super().step(loss_denominator=loss_denominator)
        if self._replica_check_interval:
            self._optimizer_steps += 1
            if self._optimizer_steps % self._replica_check_interval == 0:
                self._assert_replicas_identical()
        return grad_norm

    @torch.no_grad()
    def _assert_replicas_identical(self) -> None:
        """Raise on every rank when the ranks' copies of a trainable parameter differ.

        ``NO_SHARD`` broadcasts the parameters once and never again, so the
        copies stay equal only while every rank computes bit-identical updates.
        Each rank reduces the MIN and the MAX of a checksum per parameter over
        the replicate group. Every rank runs both collectives before any raises,
        and all of them see the same result, so they stop together.
        """
        if not self._trainable:
            return
        checksums = torch.stack(
            [
                word
                for param in self._trainable
                for word in _bitwise_checksum(local_tensor(param))
            ]
        )
        lowest, highest = checksums.clone(), checksums.clone()
        dist.all_reduce(lowest, op=dist.ReduceOp.MIN, group=self._replica_group)
        dist.all_reduce(highest, op=dist.ReduceOp.MAX, group=self._replica_group)
        differs = (lowest != highest).view(-1, 2).any(dim=1).tolist()
        if any(differs):
            names = {id(p): name for name, p in self.module.named_parameters()}
            drifted = [
                names[id(param)] for param, bad in zip(self._trainable, differs) if bad
            ]
            raise RuntimeError(
                f"NO_SHARD replicas differ after {self._optimizer_steps} optimizer "
                f"steps of this run: {drifted}"
            )

    def _optimizer_state_dict(self) -> Any:
        if self.optimizer is None:
            return None
        return self._torch_optimizer_state_dict(
            include_params=True, format_key=self.FORMAT_KEY
        )

    def _load_optimizer_state_dict(self, state: Mapping[str, Any]) -> None:
        self._load_torch_optimizer_state_dict(
            state, restore_params=True, format_key=self.FORMAT_KEY
        )

    def state_dict(self) -> dict:
        """``{"model", "optimizer", "rng"}``: the program's full state on rank 0.

        The model's entries the runtime stored in fp32 leave in their artifact
        dtype; the fp32 masters travel in the optimizer's state, this rank's
        shards (the whole state under ``NO_SHARD``).
        """
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            get_model_state_dict,
        )

        if self.module is None:
            raise RuntimeError("state_dict called before prepare_model")
        # A collective: a rank that fails inside it is already apart.
        model = get_model_state_dict(
            self.module,
            options=StateDictOptions(full_state_dict=True, cpu_offload=True),
        )
        if dist.get_rank() != 0:
            model = {}
        try:
            # Rounded as a cast rounds. This rank's own work, past the gather.
            model = {
                name: (
                    value.to(self._artifact_dtypes[name])
                    if name in self._artifact_dtypes
                    else value
                )
                for name, value in model.items()
            }
            optimizer = self._optimizer_state_dict()
            rng = self._rng_state()
        except Exception as error:
            raise RankFailure(f"{type(error).__name__}: {error}") from error
        return {"model": model, "optimizer": optimizer, "rng": rng}

    def load_state_dict(self, state: dict) -> None:
        """Restore optimizer and RNG state; reads the reference runtime's too.

        An optimizer state without :attr:`FORMAT_KEY` is the reference
        runtime's (``BF16Optimizer`` under DDP or FSDP1): every rank reads it,
        one parameter at a time, and keeps its own shard. Any retained
        reference layout is released as soon as loading completes.
        """
        try:
            saved = state.get("optimizer")
            if saved is not None and self.FORMAT_KEY not in saved:
                try:
                    # Past the conversion's collectives: a failure is this rank's.
                    converted = self._from_reference(saved)
                except ValueError as error:
                    raise RankFailure(f"{type(error).__name__}: {error}") from error
                state = {**state, "optimizer": converted}
            super().load_state_dict(state)
        finally:
            self._reference_layout = None

    def _from_reference(self, saved: Mapping[str, Any]) -> dict:
        from .reference_state import read_reference_state

        if self._reference_layout is None:
            raise ValueError(
                "resuming from the fsdp runtime's optimizer state requires "
                "retain_reference_layout=True in prepare_model"
            )
        # Align named_parameters() order (used by BF16Optimizer.fp32_params and
        # FSDP1 layout replay) with flattened param_groups order (used by
        # optimizer_state_dict["state"] and _load_torch_optimizer_state_dict).
        by_id = {id(p): i for i, p in enumerate(self._trainable)}
        if self.optimizer is None:
            raise ValueError(
                "reading the fsdp runtime's optimizer state needs this runtime's "
                "optimizer to read it into"
            )
        opt_params = _optimizer_params(self.optimizer)
        if len(opt_params) != len(self._trainable) or any(
            id(p) not in by_id for p in opt_params
        ):
            raise ValueError(
                "optimizer parameters do not match trainable draft parameters"
            )
        opt_to_named = [by_id[id(p)] for p in opt_params]
        saved_groups = saved["optimizer_state_dict"]["param_groups"]
        saved_sizes = [len(g["params"]) for g in saved_groups]
        current_sizes = [len(g["params"]) for g in self.optimizer.param_groups]
        if saved_sizes != current_sizes:
            raise ValueError(
                f"checkpoint param_groups sizes {saved_sizes} do not match "
                f"current optimizer param_groups {current_sizes}"
            )
        named_to_opt = {ni: oi for oi, ni in enumerate(opt_to_named)}
        state_indices = [named_to_opt[i] for i in range(len(self._trainable))]

        group = self.parallel_config.fsdp_process_group or dist.group.WORLD
        replay_group = None
        if dist.get_world_size(group) != dist.get_world_size():
            raise ValueError(
                "reading the fsdp runtime's optimizer state needs this runtime's "
                "group to be the whole job, as the reference's was"
            )
        if dist.get_backend(group) != "gloo":
            # The replay runs FSDP1 on the host. Over the whole job, in its
            # rank order: the order the reference sharded in.
            replay_group = group = dist.new_group(backend="gloo")
        try:
            state = read_reference_state(
                saved,
                shapes=[p.shape for p in self._trainable],
                group=group,
                keep=lambda index, full: _local_part(full, self._trainable[index]),
                state_indices=state_indices,
                **self._reference_layout,
            )
        finally:
            if replay_group is not None:
                dist.destroy_process_group(replay_group)
        converted = {
            "optimizer_state_dict": {
                # A parameter the reference never stepped starts afresh.
                "state": {
                    oi: dict(state.states[ni])
                    for oi, ni in enumerate(opt_to_named)
                    if state.states[ni]
                },
                "param_groups": state.param_groups,
            },
            "scheduler_state_dict": state.scheduler_state_dict,
            "lr_scheduler_type": state.lr_scheduler_type,
            "max_grad_norm": state.max_grad_norm,
            "fp32_params": [state.masters[ni] for ni in opt_to_named],
            self.FORMAT_KEY: True,
        }
        for key in (
            "optimizer_type",
            "param_group_policy",
            "optimizer_options",
            "lr_scheduler_min_lr_ratio",
            "lr_scheduler_options",
        ):
            if key in saved:
                converted[key] = saved[key]
        return converted

    def _load_module_state_dict(self, model_state: dict) -> None:
        raise ValueError(
            "the fsdp2 runtime restores optimizer and RNG state; the program's "
            "weights load into it before the wrap"
        )


def _store_in_fp32(
    program: nn.Module, *, frozen_modules, artifact_dtype: torch.dtype
) -> Dict[str, torch.dtype]:
    """Store the trainable parameters and floating buffers of ``program`` in fp32.

    Each trainable parameter is replaced by an exact fp32 copy, in place, and
    each floating buffer by an fp32 copy, as FSDP1's ``buffer_dtype`` casts
    them; a tensor registered under several names (tied, aliased) stays one
    tensor. Frozen modules, and everything inside them, are left as built.

    Returns:
        For each state-dict name now stored in fp32, the dtype it is written
        in: ``artifact_dtype`` for parameters, the built dtype for buffers
        (FSDP1's full state dict restores buffers to it).
    """
    inside_frozen = {id(m) for module in frozen_modules for m in module.modules()}
    artifact: Dict[str, torch.dtype] = {}
    replaced: Dict[int, torch.Tensor] = {}
    for prefix, owner in program.named_modules(remove_duplicate=False):
        if id(owner) in inside_frozen:
            continue
        # ``_parameters`` / ``_buffers`` directly: ``named_*`` drops a second
        # name for the same tensor, which would then keep the old one.
        for name, param in list(owner._parameters.items()):
            if param is None or not param.requires_grad:
                continue
            if id(param) not in replaced:
                replaced[id(param)] = nn.Parameter(
                    param.detach().to(torch.float32), requires_grad=True
                )
            owner._parameters[name] = replaced[id(param)]
            artifact[f"{prefix}.{name}" if prefix else name] = artifact_dtype
        for name, buffer in list(owner._buffers.items()):
            if buffer is None or not buffer.is_floating_point():
                continue
            built = buffer.dtype
            if id(buffer) not in replaced:
                replaced[id(buffer)] = buffer.to(torch.float32)
            owner._buffers[name] = replaced[id(buffer)]
            if name not in owner._non_persistent_buffers_set:
                artifact[f"{prefix}.{name}" if prefix else name] = built
    return artifact


def _local_part(full: torch.Tensor, param) -> torch.Tensor:
    """This rank's part of the whole tensor ``full``, cut on the host as
    ``param`` is sharded (``torch.chunk`` per sharded mesh dimension, empty
    parts last, as ``Shard`` splits)."""
    from torch.distributed.tensor import Shard

    part = full
    coordinate = param.device_mesh.get_coordinate()
    for mesh_dim, placement in enumerate(param.placements):
        if isinstance(placement, Shard):
            chunks = torch.chunk(
                part, param.device_mesh.size(mesh_dim), dim=placement.dim
            )
            index = coordinate[mesh_dim]
            part = (
                chunks[index]
                if index < len(chunks)
                else part.narrow(placement.dim, 0, 0)
            )
    if part.shape != param.to_local().shape:
        raise ValueError(
            f"a part of shape {tuple(part.shape)} for this rank's shard of shape "
            f"{tuple(param.to_local().shape)}"
        )
    return part.contiguous()


#: Elements processed per chunk in :func:`_bitwise_checksum`. Four million
#: elements keep the two live ``int64`` temporaries at ~64 MiB regardless of
#: parameter size (e.g. a large fp32 embedding or LM head).
_CHECKSUM_CHUNK_ELEMENTS = 4 * 1024 * 1024


def _bitwise_checksum(
    tensor: torch.Tensor, *, chunk_size: int = _CHECKSUM_CHUNK_ELEMENTS
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Two int64 sums over an fp32 tensor's bit patterns, one position-weighted.

    Each pattern is split into 16-bit halves so that every weighted term stays
    below ``2**32`` and the sums cannot overflow for up to ``4 * 10**9``
    elements. Processing elements in chunks bounds temporary ``int64`` memory
    while producing the exact same sums. A one-ULP change to one element
    changes both sums.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if tensor.dtype != torch.float32:
        raise ValueError(
            f"_bitwise_checksum requires a float32 tensor, got {tensor.dtype}"
        )
    bits = tensor.detach().contiguous().view(torch.int32).reshape(-1)
    total = torch.zeros((), dtype=torch.int64, device=tensor.device)
    weighted = torch.zeros((), dtype=torch.int64, device=tensor.device)
    for start in range(0, bits.numel(), chunk_size):
        chunk = bits[start : start + chunk_size]
        halves = (chunk & 0xFFFF).to(torch.int64)
        hi = ((chunk >> 16) & 0xFFFF).to(torch.int64)
        halves.add_(hi, alpha=131)
        del hi
        total.add_(halves.sum())
        positions = torch.arange(
            start + 1,
            start + chunk.numel() + 1,
            dtype=torch.int64,
            device=tensor.device,
        )
        positions.remainder_(251).add_(1)
        weighted.add_(halves.mul_(positions).sum())
    return total, weighted


def _broadcast_replicas(program: nn.Module, group) -> None:
    """Give every replica rank 0's parameters and buffers, as DDP does at wrap."""
    source = dist.get_global_rank(group, 0)
    with torch.no_grad():
        for tensor in [*program.parameters(), *program.buffers()]:
            dist.broadcast(local_tensor(tensor), src=source, group=group)


def _shard_unit(
    module: nn.Module, shard_fn: Callable[..., Any], **options: Any
) -> None:
    """Shard one module and, on PyTorch < 2.12, expose boundary dataclasses to pytree."""
    if not _NEEDS_PYTREE_DATACLASS_HOOKS:
        shard_fn(module, **options)
        return
    # Attach the output hook before fully_shard so it runs after user hooks and
    # immediately before FSDPState._post_forward; prepend the input hook after
    # fully_shard so it runs immediately before FSDPState._pre_forward.
    module.register_forward_hook(_register_output_dataclasses, prepend=False)
    shard_fn(module, **options)
    module.register_forward_pre_hook(
        _register_input_dataclasses, prepend=True, with_kwargs=True
    )


def _register_input_dataclasses(
    module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> None:
    if torch.is_grad_enabled():
        _register_grad_dataclasses((args, kwargs))


def _register_output_dataclasses(module: nn.Module, inputs: Any, output: Any) -> None:
    if torch.is_grad_enabled():
        _register_grad_dataclasses(output)


def _register_grad_dataclasses(value: Any) -> bool:
    """Register any dataclass enclosing a grad-requiring tensor as a pytree node."""
    if torch.is_tensor(value):
        return bool(value.requires_grad)
    if isinstance(value, dict):
        has_grad = False
        for item in value.values():
            if _register_grad_dataclasses(item):
                has_grad = True
        return has_grad
    if isinstance(value, (list, tuple)):
        has_grad = False
        for item in value:
            if _register_grad_dataclasses(item):
                has_grad = True
        return has_grad
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        has_grad = False
        for field in dataclasses.fields(value):
            if field.init and _register_grad_dataclasses(getattr(value, field.name)):
                has_grad = True
        cls = type(value)
        if has_grad and cls not in SUPPORTED_NODES:
            torch.export.register_dataclass(cls)
        return has_grad
    return False


__all__ = ["FSDP2TrainingBackend"]
