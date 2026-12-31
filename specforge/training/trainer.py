# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Domain ``Trainer``: the caller-facing training object.

Composes (ref source + FeatureStore) -> FeatureDataLoader (the data path) and
model -> FSDPTrainingBackend -> DataParallelRunner -> TrainerController (the
run loop) behind one object with a ``.fit()``.
Online / offline / disaggregated is invisible here: it is fully absorbed by the
ref source + store the Trainer is handed — the loader IS the stream.
"""

from __future__ import annotations

import logging
import sys
from contextlib import nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, Callable, Mapping, Optional

import torch

from specforge.algorithms.common.providers import (
    MODEL_PROVENANCE_CONTRACT_KEY,
    OMITTED_STATE_FINGERPRINT_CONTRACT_KEY,
    STEP_OPTIONS_CONTRACT_KEY,
    StepRuntimeConfig,
    checkpoint_key_fingerprint,
)
from specforge.runtime.data_plane import FeatureDataLoader, FeatureStore
from specforge.training.backend import FSDPTrainingBackend, ParallelConfig
from specforge.training.checkpoint import CheckpointManager, unnamed_migration
from specforge.training.contracts import (
    RUNTIMES,
    OptimizerSpec,
    ProgramSpec,
    RankFailure,
    SchedulerSpec,
    TrainingRuntime,
)
from specforge.training.controller import TrainerController
from specforge.training.runner import DataParallelRunner

if TYPE_CHECKING:
    from specforge.distributed import Topology

logger = logging.getLogger(__name__)


class Trainer:
    """Domain training lifecycle wrapping the runtime controller/core seam."""

    @staticmethod
    def build_backend(
        runtime: TrainingRuntime, parallel: ParallelConfig, **options
    ) -> FSDPTrainingBackend:
        """The backend of the runtime a run chose, with that runtime's own options."""
        if runtime.name == "fsdp":
            backend_class = FSDPTrainingBackend
        elif runtime.name == "fsdp2":
            from specforge.training.backends.fsdp2 import FSDP2TrainingBackend

            backend_class = FSDP2TrainingBackend
            options["replica_check_interval"] = runtime.replica_check_interval
        else:
            raise ValueError(f"unknown training runtime {runtime.name!r}")
        return backend_class(parallel, precision=runtime.precision, **options)

    def __init__(
        self,
        *,
        algorithm_name: str,
        controller,  # runtime.control_plane.DataFlowController (metadata only)
        store: FeatureStore,
        ref_source: dict,  # {"refs": [...]} (offline) | {"queue": q} (online)
        model,  # the program; its ``draft_model`` is what the optimizer trains
        program_spec: ProgramSpec,  # what ``model`` declares
        optimizer_factory=None,
        optimizer_spec: Optional[OptimizerSpec] = None,
        scheduler_spec: Optional[SchedulerSpec] = None,
        max_grad_norm: Optional[float] = None,
        runtime: TrainingRuntime,  # which runtime trains, with what precision
        run_id: str,
        output_dir: str,
        batch_size: int,
        accumulation_steps: int,
        num_epochs: int,
        max_steps: Optional[int],
        save_interval: int,
        eval_interval: int = 0,
        eval_data_factory: Optional[Callable[[], object]] = None,
        logger,
        log_interval: int,
        collate_fn,
        strategy_kwargs: Optional[Mapping[str, object]] = None,
        total_steps: Optional[int] = None,
        per_sample_transform=None,
        durable_ack: bool = True,
        async_ack: bool = False,
        resume_from: Optional[str] = None,
        resume_state: Optional[dict] = None,
        dataset_size: Optional[int] = None,
        checkpoint_extra: Optional[dict] = None,
        max_checkpoints: int = 0,
        topology: Topology,
        fsdp_sharding: str = "SHARD_GRAD_OP",
        ddp_bucket_cap_mb: Optional[float] = None,
        dataloader_num_workers: int = 0,
        profiling_options=None,
        fit_context=None,
        on_fit_success: Optional[Callable[[int], None]] = None,
        on_fit_failure: Optional[Callable[[BaseException], None]] = None,
        on_fit_finally: Optional[Callable[[], None]] = None,
    ):
        if runtime.name not in RUNTIMES:
            raise ValueError(f"unknown training runtime {runtime.name!r}")
        ref_source = dict(ref_source)
        data_prepositioned = bool(ref_source.pop("prepositioned", False))
        defer_queue_ack = bool(ref_source.pop("defer_ack_until_durable", False))
        if data_prepositioned and "queue" not in ref_source:
            raise ValueError("prepositioned data is valid only for a queue source")
        if defer_queue_ack and "queue" not in ref_source:
            raise ValueError("deferred queue ack is valid only for a queue source")
        if defer_queue_ack and not durable_ack:
            raise ValueError("deferred queue ack requires durable_ack=True")

        # Fixed offline refs never enter an online staging queue. The loader
        # releases each feature as it consumes it and can re-iterate the same
        # refs on later epochs.
        if "refs" in ref_source:
            from specforge.runtime.contracts import assert_no_tensors

            for ref in ref_source["refs"]:
                assert_no_tensors(ref)
        pack_plan = ref_source.pop("pack_plan", None)
        if pack_plan is not None:
            ref_source["ref_batches"] = pack_plan.epochs
            if total_steps is None and max_steps is None:
                total_steps = pack_plan.total_steps
        refs_for_epoch = ref_source.pop("refs_for_epoch", None)
        if refs_for_epoch is not None and (
            "refs" not in ref_source or not callable(refs_for_epoch)
        ):
            raise ValueError(
                "refs_for_epoch must be callable and accompany a refs source"
            )
        trainer_id = controller.register_trainer({"role": "trainer", "run_id": run_id})
        # Pooled reads finish their device copies before yielding to the trainer.
        # Under sequence parallelism (sp_size > 1), keep raw captures on CPU so
        # per_sample_transform slices this rank's 1/sp_size shard before H2D copy.
        loader_device: torch.device | str = "cpu"
        if topology.sp_size <= 1:
            consumer_device = getattr(store, "consumer_device", None)
            resolved_device = consumer_device() if callable(consumer_device) else None
            if isinstance(resolved_device, torch.device):
                loader_device = resolved_device
        loader = FeatureDataLoader(
            store,
            **ref_source,
            device=loader_device,
            batch_size=batch_size,
            collate_fn=collate_fn,
            per_sample_transform=per_sample_transform,
            drop_last=True,
            strategy=algorithm_name,
            ack=not defer_queue_ack,
            num_workers=dataloader_num_workers,
            # Pin in the existing loader workers so Domino's non-blocking H2D
            # copies do not add pinning work to the training thread.
            pin_memory=dataloader_num_workers > 0 and torch.cuda.is_available(),
        )
        if refs_for_epoch is not None:
            expected_refs = len(ref_source["refs"])

            def set_epoch(epoch):
                planned = list(refs_for_epoch(epoch))
                if len(planned) != expected_refs:
                    raise ValueError(
                        f"epoch {epoch} ref plan has {len(planned)} refs; "
                        f"expected {expected_refs}"
                    )
                loader._refs = planned
                loader._seek_batches = 0

            loader.set_epoch = set_epoch

        inferred_dataset_size = (
            len(ref_source["refs"]) if "refs" in ref_source else None
        )
        if dataset_size is None:
            dataset_size = inferred_dataset_size
        elif (
            inferred_dataset_size is not None and dataset_size != inferred_dataset_size
        ):
            raise ValueError(
                f"dataset_size={dataset_size} does not match the "
                f"{inferred_dataset_size} supplied refs"
            )
        # A variable-sized plan has already trimmed its final optimizer window.
        if dataset_size is not None and pack_plan is None:
            from specforge.training.schedule import validate_fixed_accumulation_plan

            validate_fixed_accumulation_plan(
                num_samples=dataset_size,
                batch_size=batch_size,
                accumulation_steps=accumulation_steps,
                num_epochs=num_epochs,
                max_steps=max_steps,
            )
        # The step options are recorded for resume. They used to construct
        # the step; each still has to describe the program that trains.
        options = dict(strategy_kwargs or {})
        expected = {
            "name": algorithm_name,
            "objective": program_spec.name,
            "required_features": set(program_spec.inputs),
        }
        unknown = sorted(set(options) - set(expected))
        if unknown:
            raise ValueError(
                f"step options {unknown} configure nothing: the step reads what "
                "its program declares"
            )
        for option, value in options.items():
            described = expected[option]
            if (set(value) if option == "required_features" else value) != described:
                raise ValueError(
                    f"step option {option}={value!r} does not describe this run, "
                    f"whose {option} is {described!r}"
                )
        if isinstance(strategy_kwargs, StepRuntimeConfig):
            algorithm_checkpoint_extra = dict(strategy_kwargs.resume_contract)
            allowed_missing_checkpoint_keys = set(
                strategy_kwargs.allowed_missing_checkpoint_keys
            )
        else:
            algorithm_checkpoint_extra = {}
            allowed_missing_checkpoint_keys = set()

        if allowed_missing_checkpoint_keys:
            draft_state_keys = set(model.draft_model.state_dict())
            unknown_allowed_missing = allowed_missing_checkpoint_keys - draft_state_keys
            if unknown_allowed_missing:
                raise ValueError(
                    "algorithm checkpoint policy allows unknown draft keys: "
                    f"{sorted(unknown_allowed_missing)}"
                )
            recorded_fingerprint = algorithm_checkpoint_extra[
                OMITTED_STATE_FINGERPRINT_CONTRACT_KEY
            ]
            live_fingerprint = checkpoint_key_fingerprint(
                model.draft_model,
                allowed_missing_checkpoint_keys,
            )
            if recorded_fingerprint != live_fingerprint:
                raise ValueError(
                    f"{OMITTED_STATE_FINGERPRINT_CONTRACT_KEY!r} does not match "
                    "the live draft model and complete allowed-missing-key policy"
                )

        effective_total_steps = None
        if total_steps is not None or max_steps is not None or dataset_size is not None:
            from specforge.training.schedule import resolve_total_steps

            effective_total_steps = resolve_total_steps(
                total_steps=total_steps,
                max_steps=max_steps,
                num_samples=dataset_size,
                batch_size=batch_size,
                accumulation_steps=accumulation_steps,
                num_epochs=num_epochs,
            )

        if (optimizer_factory is None) == (optimizer_spec is None):
            raise ValueError("pass exactly one of optimizer_factory or optimizer_spec")
        if optimizer_spec is not None:
            if scheduler_spec is None:
                raise ValueError("optimizer_spec requires scheduler_spec")
            if max_grad_norm is None:
                raise ValueError("optimizer_spec requires max_grad_norm")
            if effective_total_steps is None:
                if scheduler_spec.total_steps is None:
                    raise ValueError(
                        "a configured optimizer on a streaming source requires "
                        "total_steps or max_steps"
                    )
            elif scheduler_spec.total_steps is None:
                scheduler_spec = replace(
                    scheduler_spec, total_steps=effective_total_steps
                )
            elif scheduler_spec.total_steps != effective_total_steps:
                raise ValueError(
                    "optimizer/controller schedule mismatch: "
                    f"{scheduler_spec.total_steps} != {effective_total_steps}"
                )
        elif scheduler_spec is not None or max_grad_norm is not None:
            raise ValueError(
                "scheduler_spec and max_grad_norm come with optimizer_spec; an "
                "optimizer_factory builds its own schedule and clipping"
            )

        standard_checkpoint_extra = {
            "dataset_size": dataset_size,
            "batch_size": batch_size,
            "accumulation_steps": accumulation_steps,
            "num_epochs": num_epochs,
            "effective_total_steps": effective_total_steps,
            "tp_size": topology.tp_size,
            "sp_ulysses_size": topology.sp_ulysses_size,
            "sp_ring_size": topology.sp_ring_size,
            "runtime": runtime.name,
            "precision": runtime.precision.to_record(),
            "fsdp_sharding": fsdp_sharding,
        }
        explicit_checkpoint_extra = dict(checkpoint_extra or {})
        duplicate_algorithm_keys = (
            algorithm_checkpoint_extra.keys() & explicit_checkpoint_extra.keys()
        )
        if duplicate_algorithm_keys:
            raise ValueError(
                "checkpoint_extra cannot override algorithm-owned fields: "
                f"{sorted(duplicate_algorithm_keys)}"
            )
        custom_checkpoint_extra = {
            **algorithm_checkpoint_extra,
            **explicit_checkpoint_extra,
        }
        reserved = standard_checkpoint_extra.keys() & custom_checkpoint_extra.keys()
        if reserved:
            raise ValueError(
                "checkpoint_extra cannot override trainer-owned fields: "
                f"{sorted(reserved)}"
            )
        persisted_contract = {**standard_checkpoint_extra, **custom_checkpoint_extra}
        # Resume: draft weights load BEFORE the FSDP wrap so the optimizer's fp32
        # masters (cloned at build) start from them; this rank's own optimizer/RNG
        # shard (``state['backend']``) loads after the wrap builds the optimizer.
        resume = None
        resuming_from_fsdp = False
        if resume_from:
            state = (
                resume_state
                if resume_state is not None
                else CheckpointManager.read_resume_state(resume_from)
            )
            saved_strategy = state.get("strategy")
            if saved_strategy != algorithm_name:
                raise ValueError(
                    f"checkpoint {resume_from} was written by strategy "
                    f"{saved_strategy!r}; this run trains {algorithm_name!r}"
                )
            resume_contract = {
                "world_size": topology.world_size,
                **persisted_contract,
            }
            # One-way migration: an fsdp2 run may resume a checkpoint written
            # by the reference fsdp runtime (or a legacy checkpoint without a
            # recorded runtime), provided compute_dtype and artifact_dtype
            # match. The reverse (fsdp2 -> fsdp) is refused below.
            saved_runtime = state.get("runtime")
            resuming_from_fsdp = runtime.name == "fsdp2" and saved_runtime in (
                None,
                "fsdp",
            )
            if resuming_from_fsdp and not runtime.named:
                raise unnamed_migration(resume_from)
            saved_options = state.get("canonical_objective_options")
            if "canonical_objective" in resume_contract and isinstance(
                saved_options, dict
            ):
                from specforge.algorithms.objectives import objective_record

                # Older runs passed LR warmup through the strategy. Reconstruct
                # objective defaults from the saved settings before comparison.
                step_options = dict(state.get(STEP_OPTIONS_CONTRACT_KEY, ()))
                state = {
                    **state,
                    "canonical_objective_options": objective_record(
                        resume_contract["canonical_objective"],
                        saved_options,
                        training=step_options,
                    ),
                }
                if "warmup_ratio" in step_options and "warmup_ratio" not in dict(
                    resume_contract.get(STEP_OPTIONS_CONTRACT_KEY, ())
                ):
                    del step_options["warmup_ratio"]
                    state[STEP_OPTIONS_CONTRACT_KEY] = tuple(
                        sorted(step_options.items())
                    )
            # Checkpoints written before the Triton QK-Norm+RoPE, RMSNorm and
            # split-attention kernels ran without them; checkpoints written
            # before anchor_sampling existed drew anchors on the device;
            # pre-registry checkpoints used AdamW, the default param-group
            # policy, min_lr_ratio=0.0, and no extra options.
            for legacy_key, legacy_default in (
                ("canonical_use_fused_qknorm_rope", False),
                ("canonical_use_fused_rmsnorm", False),
                ("canonical_use_split_context_attention", False),
                ("canonical_fp8_backbone", False),
                ("canonical_draft_gradient_checkpointing", False),
                ("canonical_anchor_sampling", "device"),
                ("canonical_optimizer", "adamw"),
                ("canonical_param_group_policy", "default"),
                ("canonical_optimizer_options", {}),
                ("canonical_lr_scheduler_min_lr_ratio", 0.0),
                ("canonical_lr_scheduler_options", {}),
            ):
                if legacy_key not in state:
                    state = {**state, legacy_key: legacy_default}
            if "canonical_loss_execution" in state:
                from specforge.algorithms.objectives.execution_options import (
                    fill_absent_execution,
                )

                state = {
                    **state,
                    "canonical_loss_execution": fill_absent_execution(
                        state["canonical_loss_execution"]
                    ),
                }
            # Every checkpoint written before named loss terms stores a flat
            # canonical_loss, whatever else its record holds.
            saved_loss = state.get("canonical_loss")
            if (
                resume_contract.get("canonical_loss") is not None
                and isinstance(saved_loss, dict)
                and "terms" not in saved_loss
            ):
                raise ValueError(
                    "checkpoint uses an old canonical_loss record; convert it with "
                    "scripts/convert_canonical_checkpoint.py before resuming"
                )
            saved_draft = state.get("canonical_draft_config")
            if isinstance(saved_draft, dict):
                from specforge.config.draft.codec import fill_absent_mtp

                upgraded_draft = fill_absent_mtp(saved_draft)
                if upgraded_draft != saved_draft:
                    state = {**state, "canonical_draft_config": upgraded_draft}
            for key, current in resume_contract.items():
                if key == "canonical_loss_implementations":
                    saved = state.get(key)
                    if saved is None:
                        raise ValueError(
                            "checkpoint does not record resolved loss implementations"
                        )
                    # Compare on real inputs before the first kernel execution.
                    model.loss_implementations.restore(saved)
                    continue
                persisted = state.get(key)
                persisted_available = key in state
                if (
                    key == "canonical_loss_execution"
                    and persisted_available
                    and persisted != current
                ):
                    # An unset fused follows the checkpoint, and the checkpoints
                    # this run writes keep recording what it follows.
                    current = model.adopt_recorded_execution(persisted)
                    persisted_contract[key] = current
                if resuming_from_fsdp and key in ("runtime", "fsdp_sharding"):
                    continue
                comparison_current = current
                comparison_persisted = persisted
                if resuming_from_fsdp and key == "precision" and persisted_available:
                    # Migration preserves compute and artifact dtypes; parameter,
                    # gradient, master and buffer dtypes change by design.
                    comparison_current = {
                        field: current[field]
                        for field in ("compute_dtype", "artifact_dtype")
                    }
                    comparison_persisted = {
                        field: persisted.get(field)
                        for field in ("compute_dtype", "artifact_dtype")
                    }
                if key == MODEL_PROVENANCE_CONTRACT_KEY and key in state:
                    from specforge.training.provenance import (
                        model_provenance_for_resume_comparison,
                    )

                    (
                        comparison_current,
                        comparison_persisted,
                    ) = model_provenance_for_resume_comparison(
                        current,
                        persisted,
                    )
                if key == "effective_total_steps" and key not in state:
                    raise ValueError(
                        f"checkpoint {resume_from} does not record effective_total_steps"
                    )
                if key in custom_checkpoint_extra and not persisted_available:
                    raise ValueError(
                        f"checkpoint {resume_from} does not record required "
                        f"algorithm resume semantic {key}; start a fresh run "
                        "rather than guessing the prior objective"
                    )
                if persisted_available and comparison_persisted != comparison_current:
                    raise ValueError(
                        f"checkpoint {resume_from} was written with "
                        f"{key}={comparison_persisted} but this run has "
                        f"{key}={comparison_current}; "
                        f"resume with the original configuration"
                    )
            if resuming_from_fsdp and topology.rank == 0:
                logging.getLogger(__name__).warning(
                    "migrating %s from training.runtime=fsdp to fsdp2: fsdp cannot "
                    "resume the checkpoints this run writes",
                    resume_from,
                )
            saved_weights = state["draft_state_dict"]
            if "canonical_draft_config" in algorithm_checkpoint_extra:
                # Canonical artifacts store shared parameters once. Expand only
                # aliases already established by model construction; missing
                # independent parameters still fail the strict check below.
                saved_weights = dict(saved_weights)
                aliases = {}
                for name, parameter in model.draft_model.named_parameters(
                    remove_duplicate=False
                ):
                    aliases.setdefault(id(parameter), []).append(name)
                for names in aliases.values():
                    source = next(
                        (
                            saved_weights[name]
                            for name in names
                            if name in saved_weights
                        ),
                        None,
                    )
                    if source is not None:
                        for name in names:
                            saved_weights.setdefault(name, source)
            load_result = model.draft_model.load_state_dict(saved_weights, strict=False)
            loaded = len(saved_weights) - len(load_result.unexpected_keys)
            missing_keys = set(load_result.missing_keys)
            disallowed_missing = missing_keys - allowed_missing_checkpoint_keys
            # strict=False exists solely for provider-declared omissions such as
            # EAGLE3's frozen target-copied embedding. Every other mismatch is
            # checkpoint corruption or a different model contract.
            if load_result.unexpected_keys or disallowed_missing or loaded == 0:
                raise ValueError(
                    f"checkpoint {resume_from} draft weights do not match this "
                    f"model: {loaded}/{len(saved_weights)} keys loaded, "
                    f"unexpected={sorted(load_result.unexpected_keys)}, "
                    f"missing={sorted(disallowed_missing)}, "
                    "provider_allowed_missing="
                    f"{sorted(allowed_missing_checkpoint_keys)}"
                )
            # Mid-epoch position persists in SAMPLES (batch-size independent);
            # Offline refs are rebuilt for the saved epoch before seek; a local
            # online queue arrives prepositioned from its deterministic prompt
            # plan. A batch-size drift that does not divide the count fails fast.
            start_batch = start_samples = 0
            samples = int(state.get("epoch_samples", 0))
            if samples < 0:
                raise ValueError(
                    f"checkpoint {resume_from} has negative epoch_samples={samples}"
                )
            if dataset_size is not None and samples > dataset_size:
                raise ValueError(
                    f"checkpoint {resume_from} stopped after {samples} samples, "
                    f"past this run's dataset_size={dataset_size}"
                )
            saved_epoch = int(state.get("epoch", 0))
            if not 0 <= saved_epoch <= num_epochs:
                raise ValueError(
                    f"checkpoint {resume_from} has epoch={saved_epoch}, outside "
                    f"this run's [0, {num_epochs}] epoch range"
                )
            if saved_epoch == num_epochs and samples:
                raise ValueError(
                    f"checkpoint {resume_from} is complete at epoch={saved_epoch} "
                    f"but still records epoch_samples={samples}"
                )
            if pack_plan is not None:
                # All replicas resume at the same round, even when their local
                # batches contained different numbers of documents.
                start_batch = int(state["epoch_batch"])
                start_samples = samples
                pack_plan.validate_cursor(
                    saved_epoch, start_batch, samples, state["global_step"]
                )
            elif "refs" in ref_source or data_prepositioned:
                if samples % batch_size:
                    raise ValueError(
                        f"checkpoint {resume_from} stopped mid-epoch after "
                        f"{samples} samples, which is not a whole number of "
                        f"batches at batch_size={batch_size}; resume with the "
                        f"batch size the checkpoint was written with"
                    )
                start_batch, start_samples = samples // batch_size, samples
                persisted_batch = state.get("epoch_batch")
                if persisted_batch is not None and int(persisted_batch) != start_batch:
                    raise ValueError(
                        f"checkpoint {resume_from} has epoch_batch="
                        f"{persisted_batch} but epoch_samples={samples} implies "
                        f"{start_batch} batches at batch_size={batch_size}"
                    )
            elif samples:
                raise ValueError(
                    f"checkpoint {resume_from} has a streamed mid-epoch position, "
                    "but the queue was not rebuilt as prepositioned"
                )
            resume = {
                "backend": state["backend"],
                "global_step": state["global_step"],
                "epoch": saved_epoch,
                "epoch_batch": start_batch,
                "epoch_samples": start_samples,
            }
            # drop the full draft state before the wrap
            del state, saved_weights

        parallel = ParallelConfig.from_topology(
            topology,
            sharding_strategy=fsdp_sharding,
            ddp_bucket_cap_mb=ddp_bucket_cap_mb,
        )
        backend = self.build_backend(
            runtime,
            parallel,
            optimizer_factory=optimizer_factory,
            optimizer_spec=optimizer_spec,
            scheduler_spec=scheduler_spec,
            max_grad_norm=max_grad_norm,
        )
        # FSDP-wrap the composite model and build the optimizer over the inner draft
        # AFTER wrapping; the runner MUST run forward through the wrapped module so
        # FSDP is actually in the forward/backward path (not bypassed at >1 rank).
        prepare_kwargs: dict[str, object] = dict(
            optimizer_target=model.draft_model,
            frozen_modules=model.frozen_modules,
            blocks=program_spec.partition.blocks,
        )
        if resuming_from_fsdp:
            prepare_kwargs["retain_reference_layout"] = True
        wrapped = backend.prepare_model(model, **prepare_kwargs)
        runner = DataParallelRunner(wrapped, backend, program_spec)
        if resume is not None:
            # A rank whose own state does not restore tells the others, which
            # would otherwise wait for it in the first step's collectives.
            failure = None
            try:
                runner.load_resume(resume["backend"])
            except RankFailure as error:
                failure = error
            try:
                runner.agree(None if failure is None else str(failure))
            except Exception:
                if failure is not None:
                    # The rank that failed raises what it failed with.
                    raise failure.__cause__ or failure
                raise
        ack_fn = None
        if durable_ack:

            def ack_fn(ids, step):
                controller.ack_train_refs(
                    trainer_id, ids, global_step=step, optimizer_durable=True
                )
                if defer_queue_ack:
                    ack_ids = getattr(ref_source["queue"], "ack_ids", None)
                    if not callable(ack_ids):
                        raise TypeError(
                            "deferred queue ack requires queue.ack_ids(sample_ids)"
                        )
                    ack_ids(ids)

        controller_obj = TrainerController(
            runner,
            strategy_name=algorithm_name,
            rank=topology.rank,
            world_size=topology.world_size,
            accumulation_steps=accumulation_steps,
            data_parallel_size=topology.data_parallel_size,
            sequence_parallel_size=topology.sp_size,
            run_id=run_id,
            output_dir=output_dir,
            num_epochs=num_epochs,
            max_steps=max_steps,
            total_steps=effective_total_steps,
            save_interval=save_interval,
            eval_interval=eval_interval,
            eval_data_factory=eval_data_factory,
            log_interval=log_interval,
            logger=logger,
            ack_fn=ack_fn,
            checkpoint_manager=CheckpointManager(
                output_dir, run_id, max_checkpoints=max_checkpoints
            ),
            checkpoint_extra=persisted_contract,
            start_step=resume["global_step"] if resume else 0,
            start_epoch=resume["epoch"] if resume else 0,
            start_batch=resume["epoch_batch"] if resume else 0,
            start_samples=resume["epoch_samples"] if resume else 0,
            data_prepositioned=data_prepositioned,
            profiling_options=profiling_options,
            # Overlap each optimizer boundary's durable ack with the next step
            # (TrainerController flushes it before eval/checkpoint/return).
            async_ack=bool(async_ack and ack_fn is not None),
        )
        if resume is not None:
            # The loaded checkpoint already represents this durable step. If a
            # completed run or max_steps cap makes fit() a no-op, do not rewrite
            # it as a new checkpoint with altered epoch counters.
            controller_obj.last_checkpoint_step = resume["global_step"]

        # Runtime pieces remain inspectable behind the single Trainer lifecycle.
        self.algorithm_name = algorithm_name
        self.run_id = run_id
        self.output_dir = output_dir
        self.batch_size = batch_size
        self.accumulation_steps = accumulation_steps
        self.max_steps = max_steps
        self.max_checkpoints = max_checkpoints
        self.dataflow_controller = controller
        self.trainer_id = trainer_id
        self.backend = backend
        self.runner = runner
        self._controller = controller_obj
        self._loader = loader
        self._fit_context = fit_context
        self._logger = logger
        self._on_fit_success = on_fit_success
        self._on_fit_failure = on_fit_failure
        self._on_fit_finally = on_fit_finally

    @property
    def global_step(self) -> int:
        return self._controller.global_step

    @property
    def micro_step(self) -> int:
        return self._controller.micro_step

    @property
    def last_checkpoint_step(self) -> Optional[int]:
        return self._controller.last_checkpoint_step

    def fit(self) -> int:
        """Run training and configured evaluation through one lifecycle."""
        loader_close_attempted = False

        def close_loader() -> None:
            nonlocal loader_close_attempted
            loader_close_attempted = True
            close = getattr(self._loader, "close", None)
            if callable(close):
                close()

        try:
            context = (
                self._fit_context if self._fit_context is not None else nullcontext()
            )
            with context:
                step = self._controller.fit(self._loader)
            if step > 0 and self.last_checkpoint_step != step:
                self.save_checkpoint()
            # A distributed consumer is not successful until prefetch has
            # stopped and every never-yielded lease has an explicit outcome.
            # Run this before on_fit_success publishes consumer_done.
            close_loader()
            if self._on_fit_success is not None:
                self._on_fit_success(step)
            return step
        except BaseException as exc:
            if self._on_fit_failure is not None:
                self._on_fit_failure(exc)
            raise
        finally:
            primary_exception = sys.exc_info()[1]
            cleanup_errors: list[tuple[str, BaseException]] = []

            def capture_cleanup(label: str, action) -> None:
                try:
                    action()
                except BaseException as cleanup_error:
                    cleanup_errors.append((label, cleanup_error))

            if not loader_close_attempted:
                capture_cleanup("FeatureDataLoader.close", close_loader)
            capture_cleanup(
                "TrainerController.close_profiler",
                self._controller.close_profiler,
            )
            capture_cleanup("TrainingBackend.close", self.backend.close)
            if self._on_fit_finally is not None:
                capture_cleanup("on_fit_finally", self._on_fit_finally)
            close_logger = getattr(self._logger, "close", None)
            if callable(close_logger):
                capture_cleanup("logger.close", close_logger)

            if cleanup_errors and primary_exception is not None:
                for label, cleanup_error in cleanup_errors:
                    note = (
                        f"{label} also failed during cleanup: "
                        f"{type(cleanup_error).__name__}: {cleanup_error}"
                    )
                    primary_exception.add_note(note)
                    logger.error(
                        "%s",
                        note,
                        exc_info=(
                            type(cleanup_error),
                            cleanup_error,
                            cleanup_error.__traceback__,
                        ),
                    )
            elif cleanup_errors:
                label, cleanup_error = cleanup_errors[0]
                for other_label, other_error in cleanup_errors[1:]:
                    cleanup_error.add_note(
                        f"{other_label} also failed during cleanup: "
                        f"{type(other_error).__name__}: {other_error}"
                    )
                cleanup_error.add_note(f"cleanup owner: {label}")
                raise cleanup_error

    def save_checkpoint(self):
        """Persist the current optimizer step through the one trainer surface."""
        return self._controller.save_checkpoint(self.global_step)

    def evaluate(self, data=None):
        """Run one eval pass, defaulting to the configured eval source.

        The training loader remains the compatibility fallback when a caller
        assembled ``Trainer`` directly without a separate eval source.
        """
        if data is not None:
            return self._controller.evaluate(data)
        if self._controller.eval_data_factory is not None:
            return self._controller.evaluate_configured()
        return self._controller.evaluate(self._loader)


__all__ = ["Trainer"]
