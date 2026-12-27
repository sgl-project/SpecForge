"""Score one draft checkpoint on captured features, without training it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Sequence

if TYPE_CHECKING:
    from specforge.config import Config
    from specforge.distributed import Topology


def evaluation_config(
    cfg: Config, checkpoint: str, hidden_states: Sequence[str]
) -> Config:
    """Project a run config, offline or online, onto a local evaluation.

    The checkpoint supplies the draft's structure and weights. The training data
    source, the resume state and the services of an online run do not apply.
    """
    raw = cfg.model_dump(exclude_unset=True)
    for section in ("draft", "resume", "tracking", "profiling", "runtime"):
        raw.pop(section, None)
    raw["initialization"] = {"checkpoint": checkpoint}
    adapter = cfg.initialization.adapter if cfg.initialization else None
    if adapter:
        raw["initialization"]["adapter"] = adapter
    raw["data"] = {
        name: value
        for name, value in raw["data"].items()
        if name not in ("train_data_path", "prompts_path", "eval_hidden_states_path")
    }
    raw["data"]["hidden_states_path"] = hidden_states[0]
    raw["deployment"] = {"mode": "local_colocated"}
    training = raw.setdefault("training", {})
    for name in ("role", "resume_from", "eval_interval"):
        training.pop(name, None)
    return type(cfg).model_validate(raw)


def _recorded_schedule(checkpoint: str, cache_dir) -> tuple[int, Any]:
    """The step a training checkpoint was written at and its schedule length.

    Losses whose weights follow the schedule need both to reproduce the value the
    training run reported. A published draft records neither.
    """
    import torch

    from specforge.checkpoint.resolve import resolve_checkpoint_path

    path = resolve_checkpoint_path(checkpoint, cache_dir=cache_dir)
    state_file = path if path.is_file() else path / "training_state.pt"
    if state_file.name != "training_state.pt" or not state_file.is_file():
        return 0, None
    state = torch.load(state_file, map_location="cpu", weights_only=False, mmap=True)
    return int(state.get("global_step", 0) or 0), state.get("effective_total_steps")


def evaluate_checkpoint(
    run, hidden_states: Sequence[str], *, topology: Topology
) -> Dict[str, Dict[str, Any]]:
    """Return the ``eval/*`` metrics of every feature directory, in order.

    ``run`` is a resolved :func:`evaluation_config`. No optimizer is built and
    nothing is written.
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

    cfg, algorithm = run.config, run.algorithm
    options = cfg.training
    factories = {
        path: _make_offline_eval_data_factory(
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
        )
        for path in hidden_states
    }
    bundle = build_model_bundle(cfg, algorithm=algorithm, topology=topology)
    vocabulary = getattr(bundle.draft_model, "vocabulary", None)
    if (
        FeatureMode.OFFLINE in algorithm.providers.vocab_mapping_modes
        and vocabulary is not None
        and not bool(vocabulary.ready)
        and bundle.draft_vocab_size != bundle.target_vocab_size
    ):
        # Training derives a missing map from its own data. Doing that here would
        # score the draft on a vocabulary it was not trained with.
        raise ValueError(
            "the checkpoint holds no draft vocabulary mapping; set "
            "model.vocab_mapping_path to the one it was trained with"
        )

    backend = Trainer.build_backend(
        _training_runtime(cfg),
        ParallelConfig.from_topology(
            topology,
            sharding_strategy=options.fsdp_sharding,
            ddp_bucket_cap_mb=options.ddp_bucket_cap_mb,
        ),
    )
    spec = program_spec(bundle.model)
    wrapped = backend.prepare_model(
        bundle.model,
        optimizer_target=bundle.model.draft_model,
        frozen_modules=bundle.model.frozen_modules,
        blocks=spec.partition.blocks,
    )
    runner = DataParallelRunner(wrapped, backend, spec)
    step, total_steps = _recorded_schedule(
        cfg.initialization.checkpoint, cfg.model.cache_dir
    )
    context = StepContext(global_step=step, total_steps=total_steps)

    results = {}
    for path, build_loader in factories.items():
        loader = build_loader()
        try:
            metrics = Evaluator().run(runner, loader, context)
        finally:
            loader.close()
        if not metrics:
            raise ValueError(f"no evaluation samples in {path}")
        results[path] = metrics
    return results


__all__ = ["evaluate_checkpoint", "evaluation_config"]
