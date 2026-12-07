"""Convert the draft inside an official DeepSeek-V4.1 checkpoint (its mtp.* tensors) to a canonical directory.

The checkpoint keeps the draft under ``mtp.{stage}.`` with the inference code's names:
FP8 linears with one e8m0 ``.scale`` per 32x32 block, FP4 routed experts (two e2m1 codes
per byte) with one e8m0 ``.scale`` per 32 inputs, one tensor per expert. Only config.json,
the index and the shards that hold ``mtp.*`` are read.
"""

import torch

FP8_BLOCK = 32
FP4_GROUP = 32
# e2m1 codes 0-15; a byte holds two along the input axis, low nibble first.
_FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_FP4_VALUES = torch.tensor(_FP4_VALUES + tuple(-value for value in _FP4_VALUES))
_FP4_PAIRS = torch.stack(
    (_FP4_VALUES[torch.arange(256) & 0xF], _FP4_VALUES[torch.arange(256) >> 4]), dim=-1
)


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


def dequantize_fp8(weight, scale):
    """e4m3 ``[out, in]`` with one e8m0 scale per 32x32 block, as bf16."""
    out, width = weight.shape
    if (scale.shape[0] * FP8_BLOCK, scale.shape[1] * FP8_BLOCK) != (out, width):
        raise ValueError(f"FP8 scale {tuple(scale.shape)} does not fit {(out, width)}")
    blocks = weight.float().view(out // FP8_BLOCK, FP8_BLOCK, width // FP8_BLOCK, -1)
    return (blocks * scale.float()[:, None, :, None]).view(out, width).bfloat16()


def dequantize_fp4(weight, scale):
    """e2m1 code pairs ``[out, in / 2]`` with one e8m0 scale per 32 inputs, as bf16."""
    out, half = weight.shape
    if (scale.shape[0], scale.shape[1] * FP4_GROUP) != (out, half * 2):
        raise ValueError(f"FP4 scale {tuple(scale.shape)} does not fit {(out, half)}")
    values = _FP4_PAIRS[weight.view(torch.uint8).int()].view(out, -1, FP4_GROUP)
    return (values * scale.float()[:, :, None]).view(out, -1).bfloat16()
