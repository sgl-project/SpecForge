"""Export a draft in the "speculators" layout that SGLang-Omni loads.

SGLang-Omni copies a fixed list of fields from that layout and ignores the rest.
The export therefore rejects a draft that computes with anything else.
"""

import torch

from specforge.checkpoint.draft_dir import write_artifact
from specforge.checkpoint.formats.sglang import convert_config
from specforge.checkpoint.formats.sglang.converters import serving_weights
from specforge.checkpoint.target import TargetWeights

_SELECTOR_FIELDS = (
    "conv_kernel_size",
    "conv_group_size",
    "selector_rank",
    "selector_top_k",
)
# canonical architecture -> speculators type and the dflash_config fields it carries
_FORMATS = {
    "DFlashDraftModel": ("dflash", ()),
    "DFlash2DraftModel": ("dflash2", _SELECTOR_FIELDS),
}
# what SGLang computes when a dflash_config field is absent
_ABSENT_VALUES = {
    **dict.fromkeys(_SELECTOR_FIELDS, 0),
    "output_multiplier": 1.0,
    "final_logit_softcapping": None,
}


def convert_to_speculators(config, *, hf_metadata=None):
    if config.architecture not in _FORMATS:
        raise ValueError(
            f"SGLang-Omni export supports {sorted(_FORMATS)}, got {config.architecture}"
        )
    model_type, carried = _FORMATS[config.architecture]
    layer_config = convert_config(config, hf_metadata=hf_metadata)
    del layer_config["architectures"]
    dflash = layer_config.pop("dflash_config")
    lost = {
        name: dflash[name]
        for name, value in _ABSENT_VALUES.items()
        if name not in carried and dflash[name] != value
    }
    if dflash["attention_mode"] == "mla":
        lost["attention_mode"] = "mla"
    if "target_hidden_size" in layer_config:
        lost["target_hidden_size"] = layer_config["target_hidden_size"]
    if lost:
        raise ValueError(f"SGLang-Omni does not load these draft settings: {lost}")
    return {
        "speculators_model_type": model_type,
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


def write_sglang_omni(checkpoint, state, output_dir, *, target_model=None):
    config = checkpoint.config
    fields = convert_to_speculators(config, hf_metadata=checkpoint.hf_metadata)
    weights = serving_weights(config, state)
    dtypes = {t.dtype for t in weights.values() if t.is_floating_point()}
    if len(dtypes) != 1:
        raise ValueError("SGLang-Omni export requires one floating-point dtype")
    if fields["speculators_model_type"] == "dflash":
        # SGLang-Omni gives a DFlash draft its own head and vocabulary mapping
        if target_model is None:
            raise ValueError(
                "SGLang-Omni export of a DFlash draft requires --target-model: "
                "the draft directory includes the target's output head"
            )
        head = TargetWeights(target_model).resolve("lm_head").read()
        weights["lm_head.weight"] = head.to(dtypes.pop())
        # offsets from the draft token ID to the target token ID
        weights["d2t"] = torch.zeros(fields["draft_vocab_size"], dtype=torch.long)
    write_artifact(
        output_dir, fields, weights, metadata={"format": "sglang_omni", "version": 1}
    )
    return output_dir
