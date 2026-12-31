"""Algorithm-aware validation between the config and executable layers."""

from __future__ import annotations

import warnings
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
    varlen = training.batching == "varlen"
    if varlen:
        if not capabilities.varlen_attention_backends:
            raise ValueError(
                f"algorithm {algorithm.name!r} does not support "
                "training.batching=varlen"
            )
        if training.attention_backend not in capabilities.varlen_attention_backends:
            raise ValueError(
                f"algorithm {algorithm.name!r} does not support "
                f"training.batching=varlen with attention_backend="
                f"{training.attention_backend!r}; supported: "
                f"{sorted(capabilities.varlen_attention_backends)}"
            )
        if mode is not FeatureMode.OFFLINE:
            raise ValueError(
                "training.batching=varlen currently requires offline features "
                "(data.hidden_states_path)"
            )
        if training.attention_backend in ("eager", "sdpa"):
            tokens = training.batch_size * cfg.data.max_length
            warnings.warn(
                f"varlen with attention_backend={training.attention_backend!r} "
                f"builds a dense mask over up to {tokens} tokens (quadratic "
                "memory); use fa or flex_attention, or lower batch_size and "
                "raise accumulation_steps",
                RuntimeWarning,
                stacklevel=2,
            )
    if (
        not varlen
        and capabilities.required_batch_size is not None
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


def _validate_media(
    cfg: Config,
    algorithm: AlgorithmRegistration,
    mode: FeatureMode,
) -> None:
    if not cfg.data.media_kinds:
        return
    if mode is not FeatureMode.STREAMING:
        raise ValueError("data.media_kinds applies to online capture only")
    if not algorithm.spec.capabilities.supports_media:
        raise ValueError(
            f"algorithm {algorithm.name!r} with this draft config does not support "
            "data.media_kinds: the draft, or its spec_config.mtp conditioning, "
            "depends on embeddings of the whole prompt, and media placeholders have "
            "none"
        )
    if cfg.training.max_steps is None and cfg.training.total_steps is None:
        raise ValueError(
            "data.media_kinds requires training.max_steps or training.total_steps; "
            "prompts can be skipped after their media expands, so the number of "
            "prompts does not determine the schedule"
        )
    streaming = algorithm.providers.server_streaming_for(cfg.model.input_modality)
    if streaming.build_input_adapter is not None:
        raise ValueError(
            f"algorithm {algorithm.name!r} uses a custom ServerInputAdapter, "
            "which is incompatible with data.media_kinds"
        )
    disaggregated = cfg.deployment.disaggregated
    if disaggregated:
        if disaggregated.server_capture_prefix_cache is True:
            raise ValueError(
                "deployment.disaggregated.server_capture_prefix_cache=true is "
                "incompatible with data.media_kinds"
            )
        if disaggregated.managed_local is not None and any(
            (server.prefix_cache_bytes or 0) > 0
            for server in disaggregated.managed_local.capture_servers
        ):
            raise ValueError(
                "capture_servers[].prefix_cache_bytes > 0 is incompatible with "
                "data.media_kinds"
            )


def _validate_training_topology(
    cfg: Config,
    mode: FeatureMode,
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
    _validate_media(cfg, algorithm, mode)
    _validate_training_topology(cfg, mode)
    _validate_vocab_mapping(cfg, algorithm, mode)


__all__ = ["validate_resolved_run"]
