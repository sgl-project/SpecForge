"""One-way EAGLE-4 serving export for Eagle3DraftModel configurations."""

from dataclasses import asdict

import torch

from specforge.config.draft.attention import GQASpec
from specforge.config.draft.mlp import DenseFFNSpec
from specforge.config.draft.norm import RMSNormSpec
from specforge.config.draft.residual import StandardResidualSpec
from specforge.config.draft.rope import DefaultRoPESpec, NoRoPESpec


def uses_eagle4_serving(config) -> bool:
    """Select LlamaForCausalLMEagle4 when an EAGLE3 draft uses EAGLE-4 features."""
    spec = config.spec_config
    layer = config.layer_configs[config.layer_types[0]]
    attention = config.attention_configs[layer.attention]
    rope = attention.rope_parameters or config.rope_parameters
    return bool(
        spec.retrieval_head is not None
        or spec.attention_fusion
        or spec.post_mlp_norm
        or attention.sliding_window is not None
        or type(rope) is NoRoPESpec
    )


def eagle4_serving_config(config):
    from .converters import require

    layer = config.layer_configs[config.layer_types[0]]
    attention = config.attention_configs[layer.attention]
    mlp = config.mlp_configs[layer.mlp]
    rope = attention.rope_parameters or config.rope_parameters
    require(
        config.draft_vocab_size == config.vocab_size,
        "EAGLE-4 serving export requires the full vocabulary",
    )
    require(
        type(config.residual_config) is StandardResidualSpec,
        f"residual kind {config.residual_config.type}",
    )
    require(
        not config.tie_word_embeddings,
        "tied draft token tables are not representable",
    )
    require(type(attention) is GQASpec, "EAGLE-4 export requires GQA")
    require(
        not attention.qk_norm
        and not attention.output_gate
        and not attention.attention_bias,
        "unsupported EAGLE-4 attention transforms",
    )
    require(
        attention.is_causal and attention.attention_dropout == 0,
        "requires causal dropout-free attention",
    )
    require(type(rope) in (DefaultRoPESpec, NoRoPESpec), "unsupported EAGLE-4 RoPE")
    require(
        type(rope) is NoRoPESpec or not rope.interleaved,
        "requires half-split rotary pairing",
    )
    require(
        type(config.norm_config) is RMSNormSpec
        and config.norm_config.has_weight
        and config.norm_config.weight_offset == 0,
        "requires ordinary weighted RMSNorm",
    )
    require(type(mlp) is DenseFFNSpec, "unsupported EAGLE-4 MLP")
    require(
        config.target_bindings == ("embed_tokens",),
        "requires bound target embeddings only",
    )
    spec = config.spec_config
    result = dict(
        architectures=["LlamaForCausalLMEagle4"],
        model_type="llama",
        hidden_size=config.hidden_size,
        vocab_size=config.vocab_size,
        draft_vocab_size=config.vocab_size,
        num_hidden_layers=1,
        max_position_embeddings=config.max_position_embeddings,
        initializer_range=config.initializer_range,
        tie_word_embeddings=False,
        num_attention_heads=attention.num_attention_heads,
        num_key_value_heads=attention.num_key_value_heads,
        head_dim=attention.head_dim,
        attention_bias=False,
        attention_dropout=0.0,
        mlp_bias=False,
        rms_norm_eps=config.norm_config.eps,
        hidden_act=mlp.hidden_act,
        intermediate_size=mlp.intermediate_size,
        target_hidden_size=spec.target_features.hidden_size,
        num_aux_hidden_states=len(spec.target_features.target_layer_ids),
        eagle_config={
            "eagle_aux_hidden_state_layer_ids": list(
                spec.target_features.target_layer_ids
            ),
            "use_aux_hidden_state": True,
        },
        fc_norm=spec.normalize_features,
        norm_output=spec.norm_output,
        attn_norm=spec.attention_fusion,
        enable_post_mlp_norm=spec.post_mlp_norm,
        use_rope=type(rope) is not NoRoPESpec,
        use_sliding_window=attention.sliding_window is not None,
        sliding_window=attention.sliding_window,
        layer_types=[
            "sliding_attention" if attention.sliding_window else "full_attention"
        ],
        enable_moe=False,
    )
    if type(rope) is DefaultRoPESpec:
        result["rope_parameters"] = {
            "rope_type": "default",
            "rope_theta": rope.rope_theta,
            "partial_rotary_factor": rope.partial_rotary_factor,
        }
        result["rope_theta"] = rope.rope_theta
    if spec.retrieval_head is not None:
        result["efficient_lm_head_config"] = {
            "type": "low_rank",
            **asdict(spec.retrieval_head),
        }
    return result


@torch.no_grad()
def eagle4_serving_weights(config, state):
    result = {}
    for key, value in state.items():
        for prefix, replacement in (
            ("backbone.layers.0.", "midlayer."),
            ("backbone.final_norm.", "norm."),
            ("fusion.", ""),
            ("vocabulary.", ""),
        ):
            if key.startswith(prefix):
                key = replacement + key[len(prefix) :]
                break
        if key in result:
            raise ValueError(f"EAGLE-4 serving key collision: {key}")
        result[key] = value
    head = config.spec_config.retrieval_head
    if head is not None:
        weight = result["lm_head.weight"]
        if not torch.isfinite(weight).all():
            raise ValueError("cannot SVD-export a non-finite head")
        svd_device = (
            weight.device
            if weight.is_cuda
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        u, singular, vh = torch.linalg.svd(
            weight.to(device=svd_device, dtype=torch.float32), full_matrices=False
        )
        result["efficient_lm_head.weight"] = (
            (u[:, : head.rank] * singular[: head.rank])
            .to(device=weight.device, dtype=weight.dtype)
            .contiguous()
        )
        result["efficient_lm_head_down_proj.weight"] = (
            vh[: head.rank].to(device=weight.device, dtype=weight.dtype).contiguous()
        )
    return result
