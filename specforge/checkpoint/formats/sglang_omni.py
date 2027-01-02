"""One-way conversions to the speculators layout loaded by SGLang-Omni."""

from dataclasses import dataclass

from specforge.checkpoint.formats.sglang import convert_config

_SELECTOR_FIELDS = (
    "conv_kernel_size",
    "conv_group_size",
    "selector_rank",
    "selector_top_k",
)
_BASE_DFLASH_FIELDS = (
    "block_size",
    "target_layer_ids",
    "mask_token_id",
)
_SUPPORTED_ATTENTION_MODES = ("gqa", "mha")
# Every unforwarded dflash_config key must equal SGLang's omitted default.
_OMITTED_DFLASH_DEFAULTS = {
    **dict.fromkeys(_SELECTOR_FIELDS, 0),
    "num_target_layers": None,
    "mask_token": "<|MASK|>",
    "output_multiplier": 1.0,
    "final_logit_softcapping": None,
    "projector_type": None,
    "attention_sink_bias": False,
    "attention_value_scale": None,
}


@dataclass(frozen=True)
class OmniFormatSpec:
    speculators_model_type: str
    carried_dflash_fields: tuple[str, ...] = ()
    include_target_head: bool = False


_OMNI_FORMATS: dict[str, OmniFormatSpec] = {}


def register_omni_format(architecture: str, spec: OmniFormatSpec) -> OmniFormatSpec:
    if architecture in _OMNI_FORMATS:
        raise ValueError(f"duplicate SGLang-Omni format: {architecture}")
    _OMNI_FORMATS[architecture] = spec
    return spec


register_omni_format(
    "DFlashDraftModel",
    OmniFormatSpec("dflash", include_target_head=True),
)
register_omni_format(
    "DFlash2DraftModel",
    OmniFormatSpec("dflash2", carried_dflash_fields=_SELECTOR_FIELDS),
)


def omni_format_spec(architecture: str) -> OmniFormatSpec:
    if architecture not in _OMNI_FORMATS:
        raise ValueError(
            f"SGLang-Omni export supports {sorted(_OMNI_FORMATS)}, got {architecture}"
        )
    return _OMNI_FORMATS[architecture]


def artifact_metadata() -> dict[str, object]:
    return {"format": "sglang_omni", "version": 1}


def convert_to_speculators(config, *, hf_metadata=None) -> dict[str, object]:
    spec = omni_format_spec(config.architecture)
    carried = spec.carried_dflash_fields
    layer_config = convert_config(config, hf_metadata=hf_metadata)
    del layer_config["architectures"]
    dflash = layer_config.pop("dflash_config")

    expected_keys = (
        set(_BASE_DFLASH_FIELDS)
        | set(carried)
        | _OMITTED_DFLASH_DEFAULTS.keys()
        | {"attention_mode"}
    )
    unexpected = sorted(dflash.keys() - expected_keys)
    if unexpected:
        raise ValueError(
            f"SGLang-Omni export cannot verify unforwarded dflash_config fields: {unexpected}"
        )

    lost = {
        name: dflash[name]
        for name, default in _OMITTED_DFLASH_DEFAULTS.items()
        if name not in carried and dflash[name] != default
    }
    if dflash["attention_mode"] not in _SUPPORTED_ATTENTION_MODES:
        lost["attention_mode"] = dflash["attention_mode"]
    if "target_hidden_size" in layer_config:
        lost["target_hidden_size"] = layer_config["target_hidden_size"]
    if lost:
        raise ValueError(f"SGLang-Omni does not load these draft settings: {lost}")

    return {
        "speculators_model_type": spec.speculators_model_type,
        "transformer_layer_config": layer_config,
        "draft_vocab_size": layer_config.pop("draft_vocab_size"),
        # speculators counts the embedding output as layer 0
        "aux_hidden_state_layer_ids": [i + 1 for i in dflash["target_layer_ids"]],
        "mask_token_id": dflash["mask_token_id"],
        "block_size": dflash["block_size"],
        "sample_from_anchor": False,
        "sliding_window_non_causal": (
            layer_config["is_causal"] is False
            and layer_config["sliding_window"] is not None
        ),
        **{name: dflash[name] for name in carried},
    }
