# coding=utf-8
"""One resolved contract shared by server-capture launch and production."""

from __future__ import annotations

from dataclasses import dataclass

from specforge.algorithms.registry import AlgorithmRegistration
from specforge.config import Config
from specforge.inference.capture import validate_mtp_hidden_size


@dataclass(frozen=True)
class ServerCaptureContract:
    method: str
    aux_layer_ids: tuple[int, ...]
    target_hidden_size: int
    target_vocab_size: int
    draft_vocab_size: int
    mtp_hidden_size: int | None = None
    target_hidden_source: str | None = None


def resolve_server_capture_contract(
    cfg: Config,
    *,
    algorithm: AlgorithmRegistration,
) -> ServerCaptureContract:
    """Resolve engine flags and feature dimensions from canonical model config."""
    from specforge.training.model_loading import draft_config_dict

    streaming = algorithm.providers.server_streaming_for(cfg.model.input_modality)

    from specforge.config.draft.codec.target import bound_vocab_size
    from specforge.training.model_loading import training_target_config

    target_cfg = training_target_config(cfg)
    hidden_size, vocab_size = target_cfg["hidden_size"], bound_vocab_size(target_cfg)
    model_provider = algorithm.providers.model
    draft_cfg = draft_config_dict(cfg)
    layers = model_provider.resolve_capture_layers(
        cfg, draft_cfg, target_cfg, backend="sglang"
    )
    if not layers:
        raise ValueError("draft config does not define target capture layer ids")
    if any(
        isinstance(layer, bool) or not isinstance(layer, int) or layer < 0
        for layer in layers
    ):
        raise ValueError(
            "resolved server capture layer ids must be non-negative integers, "
            f"got {layers!r}"
        )
    if len(set(layers)) != len(layers):
        raise ValueError(
            f"resolved server capture layer ids must be unique, got {layers!r}"
        )

    mtp_hidden_size = None
    if streaming.layout.mtp_hidden_feature is not None:
        mtp_hidden_size = validate_mtp_hidden_size(
            draft_cfg["spec_config"]["mtp"]["hidden_size"],
            hidden_size,
            context="server capture",
        )
    target_features = draft_cfg.get("spec_config", {}).get("target_features")
    target_hidden_source = (
        target_features.get("hidden_source")
        if isinstance(target_features, dict)
        else None
    )
    return ServerCaptureContract(
        method=streaming.capture_method,
        aux_layer_ids=tuple(layers),
        target_hidden_size=int(hidden_size),
        target_vocab_size=int(vocab_size),
        draft_vocab_size=int(
            draft_cfg.get("draft_vocab_size") or draft_cfg["vocab_size"]
        ),
        mtp_hidden_size=mtp_hidden_size,
        target_hidden_source=target_hidden_source,
    )


__all__ = [
    "ServerCaptureContract",
    "resolve_server_capture_contract",
    "validate_mtp_hidden_size",
]
