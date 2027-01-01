"""Score one draft checkpoint on captured features, without training it."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Sequence

if TYPE_CHECKING:
    from specforge.config import Config
    from specforge.distributed import Topology


@dataclass(frozen=True)
class PreparedEvaluation:
    """Validated evaluation run paired with its resolved checkpoint metadata."""

    run: Any
    checkpoint_dir: Path
    recorded_state: Optional[Dict[str, Any]]

    @property
    def config(self) -> Config:
        return self.run.config

    @property
    def algorithm(self):
        return self.run.algorithm


def _validate_hidden_states(hidden_states: Sequence[str]) -> list[str]:
    paths = list(hidden_states)
    if not paths:
        raise ValueError("evaluation requires at least one --hidden-states directory")
    if len(set(paths)) != len(paths):
        raise ValueError(f"duplicate --hidden-states directories: {paths}")
    return paths


def _checkpoint_training_state(
    checkpoint: str, cache_dir: Optional[str]
) -> tuple[Path, Optional[Dict[str, Any]]]:
    """Return ``(checkpoint_dir, recorded_state)`` when ``training_state.pt`` exists."""
    from specforge.checkpoint.resolve import resolve_checkpoint_path
    from specforge.training.checkpoint import CheckpointManager

    path = resolve_checkpoint_path(checkpoint, cache_dir=cache_dir)
    directory = path.parent if path.is_file() else path
    if path.is_file() and path.name != "training_state.pt":
        return directory, None
    if not (directory / "training_state.pt").is_file():
        return directory, None
    return directory, CheckpointManager.recorded_state(str(directory))


_RECORDED_COMPUTE_DTYPES = {
    "torch.bfloat16": "bfloat16",
    "torch.float16": "float16",
    "torch.float32": "float32",
}

_TRAINING_ONLY_FIELDS = frozenset(
    {
        "role",
        "resume_from",
        "eval_interval",
        "save_interval",
        "max_checkpoints",
        "gradient_dtype",
        "replica_check_interval",
        "optimizer",
        "optimizer_options",
        "param_group_policy",
        "optimizer_cpu_offload",
        "lr_scheduler",
        "lr_scheduler_options",
    }
)


def _adopt_recorded_config(cfg: Config, recorded: Dict[str, Any]) -> Config:
    """Follow unset precision, objective, loss, sampling and kernel settings in a checkpoint.

    The checkpoint is the single source of truth for any model or objective
    execution setting left unset in the evaluation config, preventing silent
    precision or kernel drift. Explicit values in the config or CLI overrides
    always take precedence.
    """
    from specforge.algorithms.objectives.execution_options import fill_absent_execution
    from specforge.algorithms.objectives.registry import protocol_registrations
    from specforge.config.schema import LossConfig, LossExecutionConfig

    model_updates: Dict[str, Any] = {}
    model_fields_set = cfg.model.model_fields_set
    saved_precision = recorded.get("precision")
    if "torch_dtype" not in model_fields_set and isinstance(saved_precision, Mapping):
        saved_dtype = _RECORDED_COMPUTE_DTYPES.get(saved_precision.get("compute_dtype"))
        if saved_dtype is not None and saved_dtype != cfg.model.torch_dtype:
            model_updates["torch_dtype"] = saved_dtype

    for field, key, legacy_default in (
        ("use_liger_kernel", "canonical_use_liger_kernel", None),
        ("use_fused_conv", "canonical_use_fused_conv", None),
        ("use_fused_qknorm_rope", "canonical_use_fused_qknorm_rope", False),
        ("use_fused_rmsnorm", "canonical_use_fused_rmsnorm", False),
        (
            "use_split_context_attention",
            "canonical_use_split_context_attention",
            False,
        ),
        ("fp8_backbone", "canonical_fp8_backbone", False),
    ):
        if field not in model_fields_set:
            saved_value = recorded.get(key, legacy_default)
            if (
                isinstance(saved_value, bool)
                and getattr(cfg.model, field) != saved_value
            ):
                model_updates[field] = saved_value

    training_updates: Dict[str, Any] = {}
    fields_set = cfg.training.model_fields_set
    saved_runtime = recorded.get("runtime")
    if "runtime" not in fields_set and saved_runtime in ("fsdp", "fsdp2"):
        training_updates["runtime"] = saved_runtime

    saved_objective = recorded.get("canonical_objective")
    effective_objective = cfg.training.objective
    if effective_objective is None and isinstance(saved_objective, str):
        effective_objective = saved_objective
        training_updates["objective"] = saved_objective

    if effective_objective is not None and effective_objective == saved_objective:
        protocols = protocol_registrations()
        factory = (
            protocols[effective_objective].factory
            if effective_objective in protocols
            else None
        )
        default_weight_keys = set(getattr(factory, "default_weighting_options", ()))
        user_options = cfg.training.objective_options
        user_set_default_weight = any(
            user_options.get(key) is not None for key in default_weight_keys
        )

        saved_weighting = recorded.get("canonical_weighting")
        if (
            "weighting" not in fields_set
            and cfg.training.weighting is None
            and not user_set_default_weight
            and isinstance(saved_weighting, Mapping)
        ):
            training_updates["weighting"] = dict(saved_weighting)

        saved_options = recorded.get("canonical_objective_options")
        if isinstance(saved_options, Mapping):
            explicit_weighting = (
                cfg.training.weighting is not None or "weighting" in training_updates
            )
            inherited_options = {
                key: value
                for key, value in saved_options.items()
                if not (explicit_weighting and key in default_weight_keys)
            }
            merged_options = {**inherited_options, **user_options}
            if merged_options != user_options:
                training_updates["objective_options"] = merged_options

        loss_dict = dict(cfg.training.loss)
        saved_loss = recorded.get("canonical_loss")
        saved_exec = recorded.get("canonical_loss_execution")
        loss_changed = False
        if isinstance(saved_loss, Mapping) and isinstance(
            saved_loss.get("terms"), Mapping
        ):
            user_terms = loss_dict.get("terms")
            user_terms_dict = (
                dict(user_terms) if isinstance(user_terms, Mapping) else {}
            )
            merged_terms = {**dict(saved_loss["terms"]), **user_terms_dict}
            if merged_terms != user_terms_dict:
                loss_dict["terms"] = merged_terms
                loss_changed = True
        if isinstance(saved_exec, Mapping):
            normalized_exec = fill_absent_execution(dict(saved_exec))
            if "fused" not in loss_dict and normalized_exec.get("fused") is not None:
                loss_dict["fused"] = normalized_exec["fused"]
                loss_changed = True
            default_exec = LossExecutionConfig().model_dump()
            user_exec = loss_dict.get("execution")
            user_exec_dict = dict(user_exec) if isinstance(user_exec, Mapping) else {}
            merged_exec = dict(user_exec_dict)
            for key, default_val in default_exec.items():
                if key not in merged_exec and key in normalized_exec:
                    if normalized_exec[key] != default_val:
                        merged_exec[key] = normalized_exec[key]
            if merged_exec != user_exec_dict:
                loss_dict["execution"] = merged_exec
                loss_changed = True
        if loss_changed:
            training_updates["loss"] = LossConfig.model_validate(loss_dict).model_dump(
                exclude_unset=True
            )

    saved_anchor = recorded.get("canonical_anchor_sampling")
    if (
        isinstance(saved_anchor, (tuple, list))
        and len(saved_anchor) == 2
        and saved_anchor[0] == "host"
        and (
            "anchor_sampling" not in fields_set
            or cfg.training.anchor_sampling == "host"
        )
    ):
        training_updates["anchor_sampling"] = "host"
        if "seed" not in fields_set:
            training_updates["seed"] = int(saved_anchor[1])

    updates: Dict[str, Any] = {}
    if model_updates:
        updates["model"] = cfg.model.model_copy(update=model_updates)
    if training_updates:
        updates["training"] = cfg.training.model_copy(update=training_updates)
    return cfg.model_copy(update=updates) if updates else cfg


def evaluation_config(
    cfg: Config | Mapping[str, Any],
    checkpoint: str,
    hidden_states: Sequence[str],
) -> Config:
    """Project a run config, offline or online, onto a local evaluation.

    The checkpoint supplies the draft's structure and weights. The training data
    source, the resume state and the services of an online run do not apply.
    """
    from specforge.config import Config

    paths = _validate_hidden_states(hidden_states)
    if isinstance(cfg, Config):
        raw = cfg.model_dump(exclude_unset=True)
    elif isinstance(cfg, Mapping):
        raw = dict(cfg)
    else:
        raise ValueError("configuration must be a mapping or Config")

    init_raw = raw.get("initialization")
    adapter = init_raw.get("adapter") if isinstance(init_raw, Mapping) else None
    for section in ("draft", "resume", "tracking", "profiling", "runtime"):
        raw.pop(section, None)
    raw["initialization"] = {"checkpoint": checkpoint}
    if adapter is not None:
        raw["initialization"]["adapter"] = adapter

    data_raw = raw.get("data")
    if data_raw is None:
        raw["data"] = {"hidden_states_path": paths[0]}
    elif isinstance(data_raw, Mapping):
        data = {
            name: value
            for name, value in data_raw.items()
            if name
            not in (
                "train_data_path",
                "prompts_path",
                "eval_hidden_states_path",
                "eval_data_path",
            )
        }
        data["hidden_states_path"] = paths[0]
        raw["data"] = data

    raw["deployment"] = {"mode": "local_colocated"}
    training_raw = raw.get("training")
    if isinstance(training_raw, Mapping):
        raw["training"] = {
            name: value
            for name, value in training_raw.items()
            if name not in _TRAINING_ONLY_FIELDS
        }
    return Config.model_validate(raw)


def load_evaluation_config(
    config_path: str,
    checkpoint: str,
    hidden_states: Sequence[str],
    overrides: Sequence[str] = (),
) -> Config:
    """Read ``config_path``, project it onto evaluation, and apply CLI overrides."""
    from specforge.config import apply_overrides

    with open(config_path, "r") as handle:
        if config_path.endswith((".yaml", ".yml")):
            import yaml

            raw = yaml.safe_load(handle)
        else:
            raw = json.load(handle)
    if not isinstance(raw, Mapping):
        raise ValueError(f"{config_path} must contain a top-level mapping")
    cfg = evaluation_config(raw, checkpoint, hidden_states)
    if overrides:
        cfg = apply_overrides(cfg, list(overrides))
        if cfg.initialization is None or cfg.initialization.checkpoint != checkpoint:
            raise ValueError(
                "set the checkpoint with --checkpoint, not initialization.checkpoint"
            )
        if cfg.data.hidden_states_path != hidden_states[0]:
            raise ValueError(
                "set feature directories with --hidden-states, not data.hidden_states_path"
            )
        if (
            cfg.deployment.mode != "local_colocated"
            or cfg.training.role != "all"
            or cfg.resume_path is not None
            or cfg.training.eval_interval
        ):
            raise ValueError(
                "overrides cannot set resume, eval_interval, role, or deployment.mode "
                "in specforge eval"
            )
    return cfg


def _preflight_evaluation(run, target_weights) -> None:
    """Validate checkpoint tensor layout and vocabulary readiness before distributed init."""
    import torch

    from specforge.algorithms.contracts import FeatureMode
    from specforge.checkpoint import make_weight_plan
    from specforge.checkpoint.initialization import resolve_bindings
    from specforge.config.draft.codec.target import bound_vocab_size
    from specforge.loading import read_draft
    from specforge.modeling import build_draft_model

    cfg, algorithm = run.config, run.algorithm
    init = cfg.initialization
    checkpoint = read_draft(
        init.checkpoint,
        target=target_weights,
        adapter=init.adapter,
        cache_dir=cfg.model.cache_dir,
    )
    preview = build_draft_model(
        checkpoint.config,
        device="meta",
        dtype=getattr(torch, cfg.model.torch_dtype),
    )
    make_weight_plan(
        preview,
        checkpoint.weights,
        bindings=resolve_bindings(
            checkpoint.config, target_weights, target_weights.config
        ),
    )
    if (
        FeatureMode.OFFLINE in algorithm.providers.vocab_mapping_modes
        and not cfg.model.vocab_mapping_path
        and hasattr(preview, "vocabulary")
        and checkpoint.config.draft_vocab_size
        != bound_vocab_size(target_weights.config)
    ):
        t2d = checkpoint.weights["vocabulary.t2d"].read()
        d2t = checkpoint.weights["vocabulary.d2t"].read()
        if not t2d.any().item() and not d2t.any().item():
            raise ValueError(
                "the checkpoint holds no draft vocabulary mapping; set "
                "model.vocab_mapping_path to the one it was trained with"
            )


def resolve_evaluation_run(
    cfg: Config, hidden_states: Sequence[str]
) -> PreparedEvaluation:
    """Resolve and preflight an evaluation config before initializing distributed groups."""
    from specforge.application import resolve_run
    from specforge.runtime.data_plane.offline_reader import list_feature_files
    from specforge.training.model_loading import training_target_weights

    paths = _validate_hidden_states(hidden_states)
    for path in paths:
        if not os.path.exists(path):
            raise FileNotFoundError(f"feature directory does not exist: {path}")
        if not list_feature_files(path):
            raise ValueError(f"no evaluation samples in {path}")

    ckpt_dir, recorded = _checkpoint_training_state(
        cfg.initialization.checkpoint, cfg.model.cache_dir
    )
    if recorded is not None:
        cfg = _adopt_recorded_config(cfg, recorded)
    target_weights = training_target_weights(cfg)
    resolved = resolve_run(cfg, target_config=target_weights.config)
    _preflight_evaluation(resolved, target_weights)
    return PreparedEvaluation(
        run=resolved, checkpoint_dir=ckpt_dir, recorded_state=recorded
    )


def evaluate_checkpoint(
    prepared: PreparedEvaluation, hidden_states: Sequence[str], *, topology: Topology
) -> Dict[str, Dict[str, Any]]:
    """Return the ``eval/*`` metrics of every feature directory, in order.

    ``prepared`` comes from :func:`resolve_evaluation_run`. No optimizer is
    built and nothing is written.
    """
    from specforge.algorithms.contracts import FeatureMode
    from specforge.eval import Evaluator
    from specforge.launch import _make_offline_eval_data_factory
    from specforge.training.assembly import (
        _dataloader_num_workers,
        _training_runtime,
        build_model_bundle,
    )
    from specforge.training.backend import ParallelConfig
    from specforge.training.contracts import StepContext
    from specforge.training.program import program_spec
    from specforge.training.runner import DataParallelRunner
    from specforge.training.trainer import Trainer

    paths = _validate_hidden_states(hidden_states)
    cfg, algorithm = prepared.config, prepared.algorithm
    ckpt_dir, recorded = prepared.checkpoint_dir, prepared.recorded_state

    options = cfg.training
    factories = [
        (
            path,
            _make_offline_eval_data_factory(
                algorithm=algorithm,
                modality=cfg.model.input_modality,
                hidden_states_path=path,
                run_id=cfg.run_id,
                batch_size=options.batch_size,
                max_len=cfg.data.max_length,
                ttt_length=options.objective_options.get("ttt_length", 7),
                use_usp_preprocess=options.attention_backend == "usp",
                topology=topology,
                dataloader_num_workers=_dataloader_num_workers(cfg, algorithm),
            ),
        )
        for path in paths
    ]
    bundle = build_model_bundle(cfg, algorithm=algorithm, topology=topology)
    if (
        FeatureMode.OFFLINE in algorithm.providers.vocab_mapping_modes
        and hasattr(bundle.draft_model, "vocabulary")
        and not bool(bundle.draft_model.vocabulary.ready)
        and bundle.draft_vocab_size != bundle.target_vocab_size
    ):
        # Training derives a missing map from its own data. Doing that here would
        # score the draft on a vocabulary it was not trained with.
        raise ValueError(
            "the checkpoint holds no draft vocabulary mapping; set "
            "model.vocab_mapping_path to the one it was trained with"
        )
    if recorded is not None and bundle.model.delayed_scales is not None:
        rank0_path = ckpt_dir / "training_state_rank0.pt"
        if rank0_path.is_file():
            import torch

            rank0_state = torch.load(rank0_path, map_location="cpu", weights_only=False)
            if "delayed_scales" in rank0_state:
                bundle.model.delayed_scales.load_state_dict(
                    rank0_state["delayed_scales"]
                )

    backend = Trainer.build_backend(
        _training_runtime(cfg),
        ParallelConfig.from_topology(
            topology,
            sharding_strategy=options.fsdp_sharding,
            ddp_bucket_cap_mb=options.ddp_bucket_cap_mb,
        ),
    )
    try:
        spec = program_spec(bundle.model)
        wrapped = backend.prepare_model(
            bundle.model,
            optimizer_target=bundle.model.draft_model,
            frozen_modules=bundle.model.frozen_modules,
            blocks=spec.partition.blocks,
        )
        runner = DataParallelRunner(wrapped, backend, spec)
        if recorded is not None:
            step = int(recorded.get("global_step", 0) or 0)
            total_steps = recorded.get("effective_total_steps")
        else:
            step = 0
            total_steps = options.total_steps or options.max_steps
        context = StepContext(global_step=step, total_steps=total_steps)

        results = {}
        for path, build_loader in factories:
            loader = build_loader()
            try:
                metrics = Evaluator().run(runner, loader, context)
            finally:
                loader.close()
            if not metrics:
                raise ValueError(f"no evaluation samples in {path}")
            results[path] = metrics
        return results
    finally:
        backend.close()


__all__ = [
    "PreparedEvaluation",
    "evaluate_checkpoint",
    "evaluation_config",
    "load_evaluation_config",
    "resolve_evaluation_run",
]
