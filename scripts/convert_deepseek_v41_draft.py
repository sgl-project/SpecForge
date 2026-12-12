"""Convert the draft inside an official DeepSeek-V4.1 checkpoint (its mtp.* tensors) to a canonical directory.

The checkpoint keeps the draft under ``mtp.{stage}.`` with the inference code's names:
FP8 linears with one e8m0 ``.scale`` per 32x32 block, FP4 routed experts (two e2m1 codes
per byte) with one e8m0 ``.scale`` per 32 inputs, one tensor per expert. Only config.json,
the index and the shards that hold ``mtp.*`` are read.
"""

import argparse
import re
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

from specforge.checkpoint.draft_dir import write_artifact
from specforge.checkpoint.layout import read_weight_map_file
from specforge.checkpoint.resolve import read_target_config
from specforge.config.draft.codec import parse_draft
from specforge.modeling import build_draft_model
from specforge.modeling.draft.hf_config import SpecForgeDraftConfig

PREFIX = "mtp."
FP8_BLOCK = 32
FP4_GROUP = 32
# e2m1 codes 0-15; a byte holds two along the input axis, low nibble first.
_FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_FP4_VALUES = torch.tensor(_FP4_VALUES + tuple(-value for value in _FP4_VALUES))
_FP4_PAIRS = torch.stack(
    (_FP4_VALUES[torch.arange(256) & 0xF], _FP4_VALUES[torch.arange(256) >> 4]), dim=-1
)

# Official stage tensor -> canonical tensor under ``backbone.layers.{stage}.``.
_LAYER_NAMES = {
    "attn.wq_a.weight": "self_attn.q_a_proj.weight",
    "attn.q_norm.weight": "self_attn.q_a_norm.weight",
    "attn.wq_b.weight": "self_attn.q_b_proj.weight",
    "attn.wkv.weight": "self_attn.kv_proj.weight",
    "attn.kv_norm.weight": "self_attn.kv_norm.weight",
    "attn.wo_a.weight": "self_attn.o_a_proj.weight",
    "attn.wo_b.weight": "self_attn.o_b_proj.weight",
    "attn.attn_sink": "self_attn.sinks",
    "attn_norm.weight": "input_layernorm.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "ffn.gate.weight": "mlp.gate.weight",
    "ffn.gate.bias": "mlp.gate.expert_bias",
    "ffn.shared_experts.w1.weight": "mlp.shared_expert.gate_proj.weight",
    "ffn.shared_experts.w3.weight": "mlp.shared_expert.up_proj.weight",
    "ffn.shared_experts.w2.weight": "mlp.shared_expert.down_proj.weight",
    "hc_attn_fn": "attention_connection.fn",
    "hc_attn_scale": "attention_connection.scale",
    "hc_attn_base": "attention_connection.base",
    "hc_ffn_fn": "mlp_connection.fn",
    "hc_ffn_scale": "mlp_connection.scale",
    "hc_ffn_base": "mlp_connection.base",
}
# Tensors only the first and only the last stage carry.
_FIRST_STAGE_NAMES = {
    "main_proj.weight": "fusion.fc.weight",
    "main_norm.weight": "fusion.hidden_norm.weight",
}
_LAST_STAGE_NAMES = {
    "norm.weight": "backbone.final_norm.weight",
    "markov_head.embed.weight": "markov_head.markov_w1.weight",
    "markov_head.head.weight": "markov_head.markov_w2.weight",
    "confidence_head.proj.weight": "confidence_head.proj.weight",
}
_EXPERT = re.compile(r"ffn\.experts\.(\d+)\.(w1|w2|w3)\.weight")
# The image-token routing bias has no draft tensor.
_DROPPED = ("ffn.gate.bias_vl",)


def draft_values(text) -> dict:
    """The draft's canonical configuration from the checkpoint's text configuration."""
    if text["n_shared_experts"] != 1:
        raise ValueError("DeepSeek-V4.1's draft has one shared expert")
    expert = {
        "intermediate_size": text["moe_intermediate_size"],
        "hidden_act": text["hidden_act"],
        "gated": True,
        "swiglu_limit": float(text["swiglu_limit"]) or None,
    }
    layers = text["num_nextn_predict_layers"]
    return {
        "architectures": ["DSparkDraftModel"],
        "extensions": [],
        "hidden_size": text["hidden_size"],
        "vocab_size": text["vocab_size"],
        "draft_vocab_size": text["vocab_size"],
        "max_position_embeddings": text["max_position_embeddings"],
        "initializer_range": text["initializer_range"],
        "tie_word_embeddings": False,
        "attention_configs": {
            "deepseek_v4": {
                "type": "deepseek_v4",
                "rope_parameters": None,
                "num_attention_heads": text["num_attention_heads"],
                "head_dim": text["head_dim"],
                "qk_rope_head_dim": text["qk_rope_head_dim"],
                "q_lora_rank": text["q_lora_rank"],
                "o_groups": text["o_groups"],
                "o_lora_rank": text["o_lora_rank"],
                # V4.1 dropped V4's weightless per-head query norm.
                "q_head_norm": False,
                "is_causal": False,
                "sliding_window": None,
                "attention_dropout": float(text["attention_dropout"]),
            }
        },
        "mlp_configs": {
            "moe": {
                "type": "moe",
                "num_experts": text["dspark_n_routed_experts"],
                "num_experts_per_tok": text["dspark_num_experts_per_tok"],
                "experts": expert,
                "shared_expert": expert,
                "shared_expert_gate": False,
                "router": {
                    "scoring": text["scoring_func"],
                    "normalize_top_k": text["norm_topk_prob"],
                    "route_scale": float(text["routed_scaling_factor"]),
                    "expert_bias": True,
                },
            }
        },
        "conv_configs": {},
        "layer_configs": {
            "moe": {"attention": "deepseek_v4", "mlp": "moe", "sublayer_conv": None}
        },
        "layer_types": ["moe"] * layers,
        "num_hidden_layers": layers,
        "norm_config": {
            "type": "rms",
            "has_weight": True,
            "eps": text["rms_norm_eps"],
            "weight_offset": 0,
        },
        "residual_config": {
            "type": "mhc",
            "num_streams": text["hc_mult"],
            "sinkhorn_iters": text["hc_sinkhorn_iters"],
            "eps": text["hc_eps"],
            "rms_eps": text["rms_norm_eps"],
            "pre_from_prev": True,
        },
        # The draft's attention has no compressed keys, so it rotates without YaRN.
        "rope_parameters": {
            "rope_type": "default",
            "interleaved": True,
            "rope_theta": float(text["rope_theta"]),
            "partial_rotary_factor": 1.0,
        },
        "spec_config": {
            "block": {"block_size": text["dspark_block_size"]},
            "context_window": text["sliding_window"],
            "target_features": {
                "hidden_size": text["hidden_size"],
                "mask_token_id": text["dspark_noise_token_id"],
                "target_layer_ids": list(text["dspark_target_layer_ids"]),
            },
            "markov": {"type": "vanilla", "rank": text["dspark_markov_rank"]},
            # The inference code scores the readout before the final norm, without a bias.
            "confidence": {"with_markov": True, "input": "pre_norm", "bias": False},
        },
        "target_bindings": ["embed_tokens", "lm_head"],
        "target_logit_transform": {"type": "none"},
    }


_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_SCALE_DTYPES = (torch.float8_e8m0fnu, torch.float32)


def dequantize_fp8(weight, scale):
    """e4m3 ``[out, in]`` with one e8m0 scale per 32x32 block, as bf16."""
    if weight.ndim != 2 or scale.ndim != 2:
        raise ValueError(
            f"FP8 weight and scale must be 2D, got {weight.ndim}D and {scale.ndim}D"
        )
    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError(f"FP8 weight must be float8_e4m3fn, got {weight.dtype}")
    if scale.dtype not in _SCALE_DTYPES:
        raise ValueError(
            f"FP8 scale must be float8_e8m0fnu or float32, got {scale.dtype}"
        )
    out, width = weight.shape
    if (scale.shape[0] * FP8_BLOCK, scale.shape[1] * FP8_BLOCK) != (out, width):
        raise ValueError(f"FP8 scale {tuple(scale.shape)} does not fit {(out, width)}")
    blocks = weight.float().view(out // FP8_BLOCK, FP8_BLOCK, width // FP8_BLOCK, -1)
    return (blocks * scale.float()[:, None, :, None]).view(out, width).bfloat16()


def dequantize_fp4(weight, scale):
    """e2m1 code pairs ``[out, in / 2]`` with one e8m0 scale per 32 inputs, as bf16."""
    if weight.ndim != 2 or scale.ndim != 2:
        raise ValueError(
            f"FP4 weight and scale must be 2D, got {weight.ndim}D and {scale.ndim}D"
        )
    if weight.dtype != torch.int8:
        raise ValueError(f"FP4 weight must be int8, got {weight.dtype}")
    if scale.dtype not in _SCALE_DTYPES:
        raise ValueError(
            f"FP4 scale must be float8_e8m0fnu or float32, got {scale.dtype}"
        )
    out, half = weight.shape
    if (scale.shape[0], scale.shape[1] * FP4_GROUP) != (out, half * 2):
        raise ValueError(f"FP4 scale {tuple(scale.shape)} does not fit {(out, half)}")
    values = _FP4_PAIRS[weight.view(torch.uint8).int()].view(out, -1, FP4_GROUP)
    return (values * scale.float()[:, :, None]).view(out, -1).bfloat16()


def draft_state(names, read) -> dict:
    """Canonical tensor name -> value; every ``mtp.*`` tensor is used or refused."""
    names = [key for key in names if key.startswith(PREFIX)]
    present = frozenset(names)
    stages = sorted({int(key.split(".")[1]) for key in names})
    if not stages or stages != list(range(len(stages))):
        raise ValueError(f"expected contiguous {PREFIX} stages, got {stages}")

    def value(key):
        tensor, scale = read(key), key.removesuffix(".weight") + ".scale"
        if not key.endswith(".weight") or scale not in present:
            if tensor.dtype not in _FLOAT_DTYPES:
                raise ValueError(
                    f"{key}: quantized {tensor.dtype} weight is missing {scale}"
                )
            return tensor
        if tensor.dtype == torch.float8_e4m3fn:
            return dequantize_fp8(tensor, read(scale))
        if tensor.dtype == torch.int8:
            return dequantize_fp4(tensor, read(scale))
        raise ValueError(f"{key}: no dequantization for a scaled {tensor.dtype}")

    state, experts = {}, {}
    for key in names:
        stage_text, rest = key[len(PREFIX) :].split(".", 1)
        stage = int(stage_text)
        if rest.endswith(".scale"):
            if key.removesuffix(".scale") + ".weight" not in present:
                raise ValueError(f"{key} has no weight")
            continue
        if rest in _DROPPED:
            continue
        match = _EXPERT.fullmatch(rest)
        if match:
            experts.setdefault((stage, match[2]), {})[int(match[1])] = key
        elif rest in _LAYER_NAMES:
            state[f"backbone.layers.{stage}.{_LAYER_NAMES[rest]}"] = value(key)
        elif stage == 0 and rest in _FIRST_STAGE_NAMES:
            state[_FIRST_STAGE_NAMES[rest]] = value(key)
        elif stage == stages[-1] and rest in _LAST_STAGE_NAMES:
            state[_LAST_STAGE_NAMES[rest]] = value(key)
        else:
            raise ValueError(f"unexpected DeepSeek-V4.1 draft tensor {key}")
    for stage in stages:
        w1, w2, w3 = (experts.get((stage, name), {}) for name in ("w1", "w2", "w3"))
        count = len(w1)
        if not count or any(sorted(w) != list(range(count)) for w in (w1, w2, w3)):
            raise ValueError(f"stage {stage} has an incomplete set of routed experts")
        layer = f"backbone.layers.{stage}.mlp.experts."
        # w1 is the gate projection and w3 the up projection, fused as [gate; up].
        state[layer + "gate_up_proj"] = torch.stack(
            [torch.cat([value(w1[e]), value(w3[e])]) for e in range(count)]
        )
        state[layer + "down_proj"] = torch.stack([value(w2[e]) for e in range(count)])
    return state


def convert_checkpoint(source, output):
    """Write the official checkpoint's draft as a new canonical directory; the source is only read."""
    source, output = Path(source), Path(output)
    if not source.is_dir():
        raise FileNotFoundError(source)
    resolved_source, resolved_output = source.resolve(), output.resolve()
    if resolved_source in (resolved_output, *resolved_output.parents):
        raise ValueError("Output must be outside the source checkpoint")
    if output.exists():
        raise FileExistsError(output)
    text = read_target_config(source)
    if text.get("model_type") not in ("deepseek_v41", "deepseek_v41_text"):
        raise ValueError(f"{source} is not a DeepSeek-V4.1 checkpoint")
    config = parse_draft(draft_values(text), target_config=text)
    shards = read_weight_map_file(str(source / "model.safetensors.index.json"))

    with ExitStack() as stack:
        handles = {}

        def read(key):
            shard = shards[key]
            handle = handles.get(shard)
            if handle is None:
                handle = stack.enter_context(
                    safe_open(source / shard, framework="pt", device="cpu")
                )
                handles[shard] = handle
            return handle.get_tensor(key)

        state = draft_state(shards, read)
    # The meta model names every tensor the draft owns, with its shape and stored dtype.
    expected = build_draft_model(
        config, device="meta", dtype=torch.bfloat16
    ).state_dict()
    if state.keys() != expected.keys():
        raise ValueError(
            f"draft tensors differ: {sorted(state.keys() ^ expected.keys())[:6]}"
        )
    for name, tensor in state.items():
        if tensor.shape != expected[name].shape:
            raise ValueError(
                f"{name}: {tuple(tensor.shape)} != {tuple(expected[name].shape)}"
            )
        state[name] = tensor.to(expected[name].dtype)
    write_artifact(output, SpecForgeDraftConfig(config).to_dict(), state)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--checkpoint", required=True, help="official checkpoint directory"
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    convert_checkpoint(args.checkpoint, args.output_dir)


if __name__ == "__main__":
    main()
