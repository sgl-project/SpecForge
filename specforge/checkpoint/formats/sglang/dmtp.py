"""Bidirectional config and weight mapping between sglang-dmtp (Qwen4 / DFlash2) and SpecForge canonical.

Pure format translation (no filesystem I/O or model construction). Intentionally
isolated from the pinned upstream ``SGLANG_COMMIT`` until ``sglang-dmtp`` lands
upstream. Supports Qwen4 (``residual_lowrank_linear_rmsnorm`` + optional Gated
HC + MRoPE) and plain ``DFlash2DraftModel`` (``mtp=None``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import torch
from torch import Tensor

from specforge.config.draft.architecture import DFlash2Spec, MTPConditioningSpec
from specforge.config.draft.architecture.block import AnchoredBlockSpec
from specforge.config.draft.architecture.features import TargetFeatureSpec
from specforge.config.draft.attention import GQASpec
from specforge.config.draft.conv import GroupedCausalConvSpec
from specforge.config.draft.layer import LayerSpec
from specforge.config.draft.logits import NoLogitTransformSpec
from specforge.config.draft.mlp import DenseFFNSpec
from specforge.config.draft.model import DraftConfig
from specforge.config.draft.norm import RMSNormSpec
from specforge.config.draft.residual import GatedHCResidualSpec, StandardResidualSpec
from specforge.config.draft.rope import DefaultRoPESpec, MultiAxisRoPESpec

DMTP_ARTIFACT_METADATA = {"format": "sglang", "version": 1, "variant": "dmtp"}

_QWEN4_MTP_MODE = "residual_lowrank_linear_rmsnorm"
_MTP_WEIGHT_PAIRS = (
    ("mtp_fusion.norm.weight", "mtp_prefix_conditioner.norm.weight"),
    ("mtp_fusion.down.weight", "mtp_prefix_conditioner.down_proj.weight"),
    ("mtp_fusion.up.weight", "mtp_prefix_conditioner.proj.weight"),
)
_PREFIX_PAIRS = (
    ("backbone.residual.hc_mixer.", "hc_mixer."),
    ("backbone.final_norm.", "norm."),
    ("backbone.layers.", "layers."),
    ("fusion.fc.", "fc."),
    ("fusion.hidden_norm.", "hidden_norm."),
)
_HC_SEGS = ((".attention_connection.", ".attn_hc."), (".mlp_connection.", ".mlp_hc."))


def _check_supported(config: DraftConfig) -> DFlash2Spec:
    if not isinstance(config.spec_config, DFlash2Spec):
        raise ValueError(f"requires DFlash2DraftModel, got {config.architecture!r}")
    if config.spec_config.block.shift_label:
        raise ValueError("sglang-dmtp does not support shift_label=True")
    if type(config.residual_config) not in (StandardResidualSpec, GatedHCResidualSpec):
        raise ValueError(f"unsupported residual kind: {config.residual_config.type!r}")
    mtp = config.spec_config.mtp
    if mtp is not None and mtp.conditioning != _QWEN4_MTP_MODE:
        raise ValueError(
            f"only {_QWEN4_MTP_MODE!r} (Qwen4) or mtp=None is supported, "
            f"got {mtp.conditioning!r}"
        )
    return config.spec_config


def pack_gated_q_proj(
    q_weight: Tensor, gate_weight: Tensor, *, num_heads: int, head_dim: int
) -> Tensor:
    """Pack sglang-dmtp ``q_proj`` + ``output_gate_proj`` into head-interleaved layout."""
    rows = num_heads * head_dim
    if (
        q_weight.ndim != 2
        or q_weight.shape != gate_weight.shape
        or q_weight.shape[0] != rows
    ):
        raise ValueError(
            f"expected 2D q/gate [{rows}, H], got "
            f"{tuple(q_weight.shape)} / {tuple(gate_weight.shape)}"
        )
    q_h = q_weight.view(num_heads, head_dim, -1)
    g_h = gate_weight.view(num_heads, head_dim, -1)
    return torch.cat((q_h, g_h), dim=1).reshape(2 * rows, -1).contiguous()


def unpack_gated_q_proj(
    packed: Tensor, *, num_heads: int, head_dim: int
) -> tuple[Tensor, Tensor]:
    """Split head-interleaved SpecForge ``q_proj`` into ``(q_proj, output_gate_proj)``."""
    rows = num_heads * head_dim
    if packed.ndim != 2 or packed.shape[0] != 2 * rows:
        raise ValueError(
            f"expected 2D packed q_proj [{2 * rows}, H], got {tuple(packed.shape)}"
        )
    q_h, g_h = packed.view(num_heads, 2 * head_dim, -1).chunk(2, dim=1)
    return q_h.reshape(rows, -1).contiguous(), g_h.reshape(rows, -1).contiguous()


def _gated_q_layers(config: DraftConfig) -> dict[int, GQASpec]:
    gated: dict[int, GQASpec] = {}
    for idx, lt in enumerate(config.layer_types):
        attn = config.attention_configs[config.layer_configs[lt].attention]
        if not isinstance(attn, GQASpec):
            raise ValueError(f"requires GQA attention, got {attn.type!r}")
        if attn.output_gate:
            gated[idx] = attn
    return gated


def _rename_key(name: str, mtp_map: Mapping[str, str], *, to_dmtp: bool) -> str:
    if name in mtp_map:
        return mtp_map[name]
    for canon_p, dmtp_p in _PREFIX_PAIRS:
        src, dst = (canon_p, dmtp_p) if to_dmtp else (dmtp_p, canon_p)
        if name.startswith(src):
            out = dst + name[len(src) :]
            if canon_p == "backbone.layers.":
                for c_seg, d_seg in _HC_SEGS:
                    out = (
                        out.replace(c_seg, d_seg)
                        if to_dmtp
                        else out.replace(d_seg, c_seg)
                    )
            return out
    return name


def _insert(out: dict[str, Tensor], name: str, tensor: Tensor) -> None:
    if name in out:
        raise ValueError(f"tensor collision at {name!r}")
    out[name] = tensor


def dmtp_state_to_canonical(
    state: Mapping[str, Tensor], config: DraftConfig
) -> dict[str, Tensor]:
    """Rename and pack sglang-dmtp tensors to canonical keys."""
    spec = _check_supported(config)
    mtp_map = {d: c for c, d in _MTP_WEIGHT_PAIRS} if spec.mtp is not None else {}
    remaining, out = dict(state), {}
    for idx, attn in _gated_q_layers(config).items():
        qk = f"layers.{idx}.self_attn.q_proj.weight"
        gk = f"layers.{idx}.self_attn.output_gate_proj.weight"
        if qk not in remaining or gk not in remaining:
            raise ValueError(f"missing gated q/gate: {qk}")
        out[f"backbone.layers.{idx}.self_attn.q_proj.weight"] = pack_gated_q_proj(
            remaining.pop(qk),
            remaining.pop(gk),
            num_heads=attn.num_attention_heads,
            head_dim=attn.head_dim,
        )
    for dmtp_key, tensor in remaining.items():
        _insert(out, _rename_key(dmtp_key, mtp_map, to_dmtp=False), tensor)
    return out


def canonical_state_to_dmtp(
    state: Mapping[str, Tensor], config: DraftConfig
) -> dict[str, Tensor]:
    """Rename and unpack canonical owned tensors to sglang-dmtp keys."""
    spec = _check_supported(config)
    mtp_map = dict(_MTP_WEIGHT_PAIRS) if spec.mtp is not None else {}
    gated = {
        f"backbone.layers.{i}.self_attn.q_proj.weight": (i, a)
        for i, a in _gated_q_layers(config).items()
    }
    out: dict[str, Tensor] = {}
    for canon, tensor in state.items():
        if canon not in gated:
            _insert(out, _rename_key(canon, mtp_map, to_dmtp=True), tensor)
            continue
        idx, attn = gated[canon]
        q_w, g_w = unpack_gated_q_proj(
            tensor, num_heads=attn.num_attention_heads, head_dim=attn.head_dim
        )
        _insert(out, f"layers.{idx}.self_attn.q_proj.weight", q_w)
        _insert(out, f"layers.{idx}.self_attn.output_gate_proj.weight", g_w)
    return out


def _pick(keys: tuple[str, ...], *maps: Mapping[str, Any], default: Any = None) -> Any:
    for m in maps:
        for k in keys:
            if m and m.get(k) is not None:
                return m[k]
    return default


def dmtp_config_to_draft_config(raw: Mapping[str, Any]) -> DraftConfig:
    """Convert a Qwen4/DFlash2 sglang-dmtp ``config.json`` dict into a canonical ``DraftConfig``."""
    dc = raw.get("dflash_config")
    if not isinstance(dc, Mapping):
        raise ValueError("config.json must contain a 'dflash_config' mapping")

    if raw.get("attention_bias"):
        raise ValueError("attention_bias=True is unsupported")
    if raw.get("tie_word_embeddings"):
        raise ValueError("tie_word_embeddings=True is unsupported")
    if raw.get("hidden_act", "silu") != "silu":
        raise ValueError(
            f"only hidden_act='silu' is supported, got {raw.get('hidden_act')!r}"
        )
    hidden_size = raw["hidden_size"]
    vocab_size = raw["vocab_size"]
    num_layers = raw["num_hidden_layers"]
    rms_eps = raw.get("rms_norm_eps", 1e-6)
    block_size = _pick(("block_size",), dc, raw, default=8)

    zc = dc.get("zero_centered_gamma") or {}
    block_zc = bool(_pick(("block_norms", "use_gemma_norm"), zc, raw, default=False))
    hidden_zc = bool(
        _pick(
            ("hidden_norm", "hidden_norm_zero_centered_gamma"),
            zc,
            dc,
            raw,
            default=block_zc,
        )
    )
    if block_zc != hidden_zc:
        raise ValueError(
            f"mismatched DMTP norm centering (block_norms={block_zc}, hidden_norm={hidden_zc})"
        )

    raw_layers = raw.get("layer_types")
    layer_types = tuple(
        ["full_attention"] * num_layers if raw_layers is None else raw_layers
    )
    if len(layer_types) != num_layers:
        raise ValueError(f"layer_types must have length {num_layers}")

    sliding_window = None
    if "sliding_attention" in layer_types:
        top_sw, swa = raw.get("sliding_window"), dc.get("swa_window_size")
        if top_sw is None and swa is None:
            raise ValueError(
                "sliding_attention requires sliding_window or swa_window_size"
            )
        if top_sw is not None and swa is not None and top_sw != swa + 1:
            raise ValueError(
                f"inconsistent sliding_window={top_sw} vs swa_window_size={swa}"
            )
        sliding_window = top_sw if top_sw is not None else swa + 1

    conv_configs: dict[str, GroupedCausalConvSpec] = {}
    conv_name = None
    if dc.get("conv_kernel_size"):
        if dc.get("conv_base_kernel_identity_folded") is False:
            raise ValueError("conv_base_kernel_identity_folded=False is unsupported")
        conv_name = "default"
        conv_configs[conv_name] = GroupedCausalConvSpec(
            kernel_size=dc["conv_kernel_size"], group_size=dc["conv_group_size"]
        )

    is_causal = bool(_pick(("is_causal",), raw, dc, default=False))
    attention_configs: dict[str, GQASpec] = {}
    layer_configs: dict[str, LayerSpec] = {}
    for lt in dict.fromkeys(layer_types):
        if lt not in ("sliding_attention", "full_attention"):
            raise ValueError(f"unsupported layer type: {lt!r}")
        attention_configs[lt] = GQASpec(
            rope_parameters=None,
            num_attention_heads=raw["num_attention_heads"],
            num_key_value_heads=raw["num_key_value_heads"],
            head_dim=raw["head_dim"],
            qk_norm=dc.get("qk_layernorm", True),
            qk_norm_position="before_rope",
            qk_norm_scope="head",
            qk_norm_config=None,
            attention_bias=False,
            output_gate=dc.get("use_attn_output_gate", False),
            is_causal=is_causal,
            sliding_window=sliding_window if lt == "sliding_attention" else None,
            attention_dropout=0.0,
        )
        layer_configs[lt] = LayerSpec(
            attention=lt,
            mlp="default",
            sublayer_conv=conv_name,
            mlp_output_clip=dc.get("clip_mlp_output"),
        )

    if dc.get("use_hc"):
        if dc.get("hc_method") != "gated_residual_simple":
            raise ValueError(f"unsupported hc_method: {dc.get('hc_method')!r}")
        if zc.get("hc_norm", block_zc) is not True:
            raise ValueError(
                "GroupedGemmaRMSNorm requires hc_norm=True (weight_offset=1)"
            )
        residual: StandardResidualSpec | GatedHCResidualSpec = GatedHCResidualSpec(
            num_streams=dc["hc_count"],
            lowrank=dc["hc_lowrank"],
            rms_eps=rms_eps,
            per_branch_norm=dc.get("hc_per_branch_norm", True),
            weight_offset=1,
            final_mixer=dc.get("use_final_hc_mixer", True),
        )
    else:
        residual = StandardResidualSpec()

    rd = raw.get("rope_parameters") or raw.get("rope_scaling") or {}
    rt = rd.get("rope_type", rd.get("type"))
    if rt not in (None, "default") or rd.get("interleaved"):
        raise ValueError(f"unsupported DMTP RoPE config: {rd!r}")
    theta = _pick(("rope_theta",), raw, rd, default=10000.0)
    partial = _pick(
        ("partial_rotary_factor", "rotary_percent"), raw, rd, dc, default=1.0
    )
    mrope = _pick(("mrope_section",), rd, dc)
    rope: DefaultRoPESpec | MultiAxisRoPESpec = (
        MultiAxisRoPESpec(
            interleaved=False,
            rope_theta=theta,
            partial_rotary_factor=partial,
            mrope_section=tuple(mrope),
            mrope_interleaved=bool(
                _pick(("mrope_interleaved",), rd, dc, default=False)
            ),
        )
        if mrope is not None
        else DefaultRoPESpec(
            interleaved=False, rope_theta=theta, partial_rotary_factor=partial
        )
    )

    mtp = None
    if any(
        dc.get(k) for k in ("mtp", "mtp_prefix", "mtp_t1_fusion", "mtp_t1_residual")
    ):
        if (
            dc.get("mtp_t1_fusion")
            or dc.get("mtp_t1_residual_type") != "frozen_t1_lowrank_rmsnorm"
        ):
            raise ValueError(
                f"only Qwen4 frozen_t1_lowrank_rmsnorm MTP is supported, got "
                f"mtp_t1_fusion={dc.get('mtp_t1_fusion')!r}, "
                f"mtp_t1_residual_type={dc.get('mtp_t1_residual_type')!r}"
            )
        if dc.get("mtp_t1_residual_norm_zero_centered_gamma"):
            raise ValueError("mtp_t1_residual_norm_zero_centered_gamma must be False")
        if dc.get("mtp_drop_anchor", False):
            raise ValueError("Qwen4 DMTP requires mtp_drop_anchor=False")
        mtp = MTPConditioningSpec(
            hidden_size=dc.get("target_hidden_size") or hidden_size,
            conditioning=_QWEN4_MTP_MODE,
            residual_rank=dc["mtp_t1_residual_rank"],
            residual_eps=_pick(("mtp_t1_residual_eps",), dc, default=rms_eps),
            drop_anchor=False,
        )

    # A false flag must not mask a true alias at either level.
    for prefix, section in (("dflash_config.", dc), ("", raw)):
        for key in ("sample_from_anchor", "shift_label"):
            value = section.get(key)
            if value is not None and value is not False:
                raise ValueError(
                    "sglang-dmtp does not support shift_label=True "
                    f"(got {prefix}{key}={value!r})"
                )
    spec_config = DFlash2Spec(
        block=AnchoredBlockSpec(block_size=block_size, shift_label=False),
        target_features=TargetFeatureSpec(
            hidden_size=dc.get("target_hidden_size") or hidden_size,
            mask_token_id=dc["mask_token_id"],
            target_layer_ids=tuple(dc["target_layer_ids"]),
            hidden_source=_pick(("target_hidden_source", "feature_source"), dc),
        ),
        mtp=mtp,
        selector_rank=dc["selector_rank"],
        selector_top_k=dc["selector_top_k"],
        output_multiplier=dc.get("output_multiplier", 1.0),
        final_logit_softcapping=dc.get("final_logit_softcapping"),
    )
    protocol = spec_config.protocol
    for key, expected in (
        ("dflash_proposal_token_count", protocol.num_draft_tokens),
        ("total_proposal_token_count", protocol.verify_window),
        ("scored_query_slots", list(protocol.candidate_positions)),
    ):
        if dc.get(key) not in (None, expected):
            raise ValueError(
                f"dflash_config.{key}={dc.get(key)!r} does not match "
                f"unshifted protocol ({expected!r})"
            )

    return DraftConfig(
        architecture="DFlash2DraftModel",
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        draft_vocab_size=vocab_size,
        max_position_embeddings=raw.get("max_position_embeddings", 262144),
        initializer_range=raw.get("initializer_range", 0.02),
        tie_word_embeddings=False,
        attention_configs=attention_configs,
        mlp_configs={
            "default": DenseFFNSpec(
                intermediate_size=raw["intermediate_size"], hidden_act="silu"
            )
        },
        conv_configs=conv_configs,
        layer_configs=layer_configs,
        layer_types=layer_types,
        norm_config=RMSNormSpec(
            has_weight=True, eps=rms_eps, weight_offset=int(block_zc)
        ),
        residual_config=residual,
        rope_parameters=rope,
        spec_config=spec_config,
        target_bindings=("embed_tokens", "lm_head"),
        target_logit_transform=NoLogitTransformSpec(),
    )


def draft_config_to_dmtp_config(
    config: DraftConfig, *, num_target_layers: int | None = None
) -> dict[str, Any]:
    """Convert a canonical Qwen4/DFlash2 ``DraftConfig`` to sglang-dmtp ``config.json``."""
    spec = _check_supported(config)
    if config.target_bindings != ("embed_tokens", "lm_head"):
        raise ValueError("requires bound embed_tokens and lm_head")
    if type(config.target_logit_transform) is not NoLogitTransformSpec:
        raise ValueError(
            f"unsupported target_logit_transform: {type(config.target_logit_transform).__name__}"
        )
    if type(config.norm_config) is not RMSNormSpec or not config.norm_config.has_weight:
        raise ValueError("requires weighted RMSNorm")
    if num_target_layers is not None:
        spec.target_features.validate_target(
            {
                "hidden_size": spec.target_features.hidden_size,
                "num_hidden_layers": num_target_layers,
            }
        )

    layers = [config.layer_configs[lt] for lt in config.layer_types]
    attns = [config.attention_configs[layer.attention] for layer in layers]
    a = attns[0]
    if type(a) is not GQASpec or any(
        type(x) is not GQASpec
        or replace(x, sliding_window=None) != replace(a, sliding_window=None)
        for x in attns
    ):
        raise ValueError("requires uniform GQA attention across layers")
    if a.attention_bias:
        raise ValueError("attention_bias=True is unsupported")
    windows = {x.sliding_window for x in attns} - {None}
    if len(windows) > 1 or (windows and min(windows) <= 1):
        raise ValueError("invalid or differing sliding_window values")
    if any(layer.mlp_output_clip != layers[0].mlp_output_clip for layer in layers):
        raise ValueError("per-layer mlp_output_clip differs")
    mlps = [config.mlp_configs[layer.mlp] for layer in layers]
    mlp = mlps[0]
    if (
        any(m != mlp for m in mlps)
        or type(mlp) is not DenseFFNSpec
        or mlp.hidden_act != "silu"
    ):
        raise ValueError("requires uniform SiLU DenseFFNSpec")
    convs = [
        config.conv_configs[layer.sublayer_conv] if layer.sublayer_conv else None
        for layer in layers
    ]
    conv = convs[0]
    if any(c != conv for c in convs) or (
        conv is not None and type(conv) is not GroupedCausalConvSpec
    ):
        raise ValueError("requires uniform GroupedCausalConvSpec (or none)")
    rope = a.rope_parameters or config.rope_parameters
    if type(rope) not in (DefaultRoPESpec, MultiAxisRoPESpec) or rope.interleaved:
        raise ValueError(f"unsupported RoPE config: {type(rope).__name__}")

    is_hc = isinstance(config.residual_config, GatedHCResidualSpec)
    if is_hc and (
        config.residual_config.weight_offset != 1
        or config.residual_config.rms_eps != config.norm_config.eps
    ):
        raise ValueError(
            "GatedHC requires weight_offset=1 and rms_eps matching norm eps"
        )

    layer_types = [
        "full_attention" if x.sliding_window is None else "sliding_attention"
        for x in attns
    ]
    top_sw = next(iter(windows), None)
    zero_block = config.norm_config.weight_offset == 1
    block_size = spec.block.block_size

    dc: dict[str, Any] = {
        "block_size": block_size,
        "mask_token_id": spec.target_features.mask_token_id,
        "is_causal": a.is_causal,
        "swa_window_size": None if top_sw is None else top_sw - 1,
        "full_attention_layer_ids": [
            i for i, lt in enumerate(layer_types) if lt == "full_attention"
        ],
        "target_layer_ids": list(spec.target_features.target_layer_ids),
        "target_hidden_size": spec.target_features.hidden_size,
        "qk_layernorm": a.qk_norm,
        "use_attn_output_gate": a.output_gate,
        "rope_is_neox_style": True,
        "zero_centered_gamma": {
            "block_norms": zero_block,
            "hidden_norm": zero_block,
            "hc_norm": is_hc,
        },
        "use_hc": is_hc,
        "clip_mlp_output": layers[0].mlp_output_clip,
        "selector_rank": spec.selector_rank,
        "selector_top_k": spec.selector_top_k,
        "output_multiplier": spec.output_multiplier,
        "final_logit_softcapping": spec.final_logit_softcapping,
        "conv_base_kernel_identity_folded": True,
    }
    if is_hc:
        rc = config.residual_config
        dc.update(
            hc_has_parameters=True,
            hc_count=rc.num_streams,
            hc_lowrank=rc.lowrank,
            hc_method="gated_residual_simple",
            hc_final_method="gated_residual_simple" if rc.final_mixer else None,
            hc_per_branch_norm=rc.per_branch_norm,
            use_final_hc_mixer=rc.final_mixer,
            has_final_layernorm=not rc.final_mixer,
        )
    if num_target_layers is not None:
        dc["num_target_layers"] = num_target_layers
    if spec.target_features.hidden_source is not None:
        dc.update(
            target_hidden_source=spec.target_features.hidden_source,
            target_uses_hyper_connection=True,
        )
    if conv is not None:
        dc.update(conv_kernel_size=conv.kernel_size, conv_group_size=conv.group_size)
    if spec.mtp is not None:
        if (
            spec.mtp.drop_anchor
            or spec.mtp.hidden_size != spec.target_features.hidden_size
        ):
            raise ValueError(
                "Qwen4 MTP requires drop_anchor=False and matching hidden_size"
            )
        protocol = spec.protocol
        dc.update(
            mtp=True,
            mtp_prefix=True,
            mtp_drop_anchor=False,
            mtp_t1_input_slot=protocol.t1_input_slot,
            known_prefix_tokens=protocol.known_prefix_tokens,
            mtp_proposal_token_count=protocol.num_external_candidates,
            input_layout=["A", "T1"] + ["MASK"] * protocol.num_draft_tokens,
            mtp_t1_fusion=False,
            mtp_t1_residual=True,
            mtp_t1_residual_type="frozen_t1_lowrank_rmsnorm",
            mtp_injection_mode="frozen_t1_lowrank_rmsnorm",
            mtp_t1_residual_rank=spec.mtp.residual_rank,
            mtp_t1_residual_eps=spec.mtp.residual_eps,
            mtp_t1_residual_norm_zero_centered_gamma=False,
            dflash_proposal_token_count=protocol.num_draft_tokens,
            # Matches Qwen4-35B-A3B-dmtp convention: full verify window including anchor A.
            total_proposal_token_count=protocol.verify_window,
        )

    rope_scaling = None
    if isinstance(rope, MultiAxisRoPESpec):
        rope_scaling = {
            "rope_type": "default",
            "mrope_section": list(rope.mrope_section),
            "mrope_interleaved": rope.mrope_interleaved,
        }
        dc["use_mrope"] = True

    result: dict[str, Any] = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": config.hidden_size,
        "intermediate_size": mlp.intermediate_size,
        "num_hidden_layers": config.num_hidden_layers,
        "num_attention_heads": a.num_attention_heads,
        "num_key_value_heads": a.num_key_value_heads,
        "head_dim": a.head_dim,
        "hidden_act": "silu",
        "rms_norm_eps": config.norm_config.eps,
        "use_gemma_norm": zero_block,
        "vocab_size": config.vocab_size,
        "max_position_embeddings": config.max_position_embeddings,
        "initializer_range": config.initializer_range,
        "tie_word_embeddings": False,
        "attention_bias": False,
        "attention_dropout": 0.0,
        "use_cache": False,
        "is_causal": a.is_causal,
        "block_size": block_size,
        "layer_types": layer_types,
        "sliding_window": top_sw,
        "use_sliding_window": top_sw is not None,
        "max_window_layers": sum(lt == "sliding_attention" for lt in layer_types),
        "rope_theta": rope.rope_theta,
        "partial_rotary_factor": rope.partial_rotary_factor,
        "rope_scaling": rope_scaling,
        "dflash_config": dc,
    }
    if num_target_layers is not None:
        result["num_target_layers"] = num_target_layers
    return result


__all__ = [
    "DMTP_ARTIFACT_METADATA",
    "canonical_state_to_dmtp",
    "dmtp_config_to_draft_config",
    "dmtp_state_to_canonical",
    "draft_config_to_dmtp_config",
    "pack_gated_q_proj",
    "unpack_gated_q_proj",
]
