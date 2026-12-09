"""Algorithm-aware validation between the config and executable layers."""

from __future__ import annotations

from collections.abc import Mapping

from specforge.algorithms.contracts import FeatureMode
from specforge.algorithms.registry import AlgorithmRegistration
from specforge.config import Config
from specforge.config.schema import LossExecutionConfig


def _feature_mode(cfg: Config) -> FeatureMode:
    return FeatureMode.OFFLINE if cfg.mode == "offline" else FeatureMode.STREAMING


def _validate_feature_provider(
    cfg: Config,
    algorithm: AlgorithmRegistration,
    mode: FeatureMode,
) -> None:
    modality = cfg.model.input_modality
    spec = algorithm.spec
    if not spec.supports(mode, modality):
        supported = sorted(
            (contract.mode.value, contract.modality)
            for contract in spec.feature_contracts
        )
        raise ValueError(
            f"algorithm {algorithm.name!r} has no {mode.value} feature contract "
            f"and provider for modality {modality!r}; supported: {supported}"
        )

    # Registration construction enforces contract/provider parity. Resolve the
    # provider here as a defensive assertion and to keep modality failures at
    # this generic application boundary.
    if mode is FeatureMode.OFFLINE:
        algorithm.providers.offline_for(modality)
    else:
        algorithm.providers.server_streaming_for(modality)


def _validate_algorithm_capabilities(
    cfg: Config,
    algorithm: AlgorithmRegistration,
    mode: FeatureMode,
) -> None:
    capabilities = algorithm.spec.capabilities
    training = cfg.training
    if training.attention_backend not in capabilities.attention_backends:
        raise ValueError(
            f"algorithm {algorithm.name!r} does not support attention_backend="
            f"{training.attention_backend!r}; supported: "
            f"{sorted(capabilities.attention_backends)}"
        )
    if (
        algorithm.name == "dspark"
        and training.attention_backend == "usp"
        and training.sp_ring_size != 1
    ):
        raise ValueError(
            "DSpark USP currently supports Ulysses sequence parallelism only; "
            "set training.sp_ring_size=1"
        )
    if (
        capabilities.required_batch_size is not None
        and training.batch_size != capabilities.required_batch_size
    ):
        raise ValueError(
            f"algorithm {algorithm.name!r} requires training.batch_size="
            f"{capabilities.required_batch_size}"
        )

    execution = LossExecutionConfig.model_validate(training.loss.get("execution", {}))
    if execution.teacher_chunk_size and (
        not capabilities.supports_compact_teacher
        or mode is not FeatureMode.OFFLINE
        or cfg.model.input_modality != "text"
    ):
        raise ValueError(
            f"algorithm {algorithm.name!r} does not support compact teacher for "
            f"mode={mode.value!r}, modality={cfg.model.input_modality!r}"
        )

    if execution.trim and not capabilities.supports_trim_loss_positions:
        raise ValueError(
            f"algorithm {algorithm.name!r} does not support "
            "training.loss.execution.trim"
        )

    # Only an explicit true is an error; the default (None) is auto and is off
    # for drafts that do not wire the kernels.
    if cfg.model.use_liger_kernel is True and not capabilities.supports_liger_kernel:
        raise ValueError(
            f"algorithm {algorithm.name!r} does not support "
            "model.use_liger_kernel=true (its draft does not wire Liger "
            "kernels); remove the key or set it to false"
        )


def _validate_training_topology(
    cfg: Config,
    mode: FeatureMode,
    algorithm: AlgorithmRegistration | None = None,
) -> None:
    deployment_mode = cfg.deployment.mode
    if mode is FeatureMode.OFFLINE and cfg.training.tp_size != 1:
        raise ValueError(
            "offline feature consumers do not implement trainer tensor "
            "parallelism; keep training.tp_size=1 so every non-SP rank "
            "receives its own data shard"
        )
    if mode is FeatureMode.STREAMING:
        if deployment_mode != "disaggregated":
            raise ValueError(
                "online training requires deployment.mode=disaggregated; "
                "colocated online training is no longer supported"
            )
        if cfg.model.target_backend != "sglang":
            raise ValueError(
                "online training uses an external SGLang capture server and "
                "requires model.target_backend=sglang"
            )
        deployment = cfg.deployment.disaggregated
        if deployment is None or deployment.backend != "mooncake":
            raise ValueError(
                "online disaggregated training requires "
                "deployment.disaggregated.backend=mooncake"
            )
        if cfg.model.shard_target_output:
            raise ValueError(
                "model.shard_target_output is unavailable with external server capture"
            )
        if cfg.training.tp_size != 1:
            raise ValueError(
                "the disaggregated online consumer does not implement trainer "
                "tensor parallelism; configure target TP on the external server "
                "and keep training.tp_size=1"
            )
        sp_size = cfg.training.sp_ulysses_size * cfg.training.sp_ring_size
        if sp_size > 1 and (algorithm is None or algorithm.name != "dspark"):
            raise ValueError(
                "online sequence parallelism is currently implemented only for DSpark"
            )

    if (
        cfg.training.attention_backend == "usp"
        and mode is FeatureMode.STREAMING
        and (algorithm is None or algorithm.name != "dspark")
    ):
        raise ValueError(
            "online USP attention is currently implemented only for DSpark"
        )


def _uses_full_vocabulary(cfg: Config) -> bool:
    return (
        isinstance(cfg.draft, Mapping)
        and cfg.draft.get("vocab_size") is not None
        and cfg.draft.get("draft_vocab_size") == cfg.draft.get("vocab_size")
    )


def _validate_vocab_mapping(
    cfg: Config,
    algorithm: AlgorithmRegistration,
    mode: FeatureMode,
) -> None:
    if (
        cfg.deployment.mode == "disaggregated"
        and mode in algorithm.providers.vocab_mapping_modes
        and not cfg.model.vocab_mapping_path
        and not _uses_full_vocabulary(cfg)
    ):
        raise ValueError(
            f"algorithm {algorithm.name!r} disaggregated runs require "
            "model.vocab_mapping_path because producer and consumer cannot "
            "derive one shared mapping"
        )


def validate_resolved_run(
    cfg: Config,
    algorithm: AlgorithmRegistration,
) -> None:
    """Validate one config against its resolved pure contract and providers."""

    mode = _feature_mode(cfg)
    _validate_feature_provider(cfg, algorithm, mode)
    _validate_algorithm_capabilities(cfg, algorithm, mode)
    _validate_training_topology(cfg, mode, algorithm)
    _validate_vocab_mapping(cfg, algorithm, mode)


__all__ = ["validate_resolved_run"]
