"""Frozen, text-only native Qwen3.5/3.6 MTP feature capture on canonical MTPDraftModel.

Reads only the native MTP and embedding weights from the target checkpoint via
SpecForge's selective TensorStore and executes canonical MTPDraftModel, never
SGLang runner internals.

Shifted capture contract:
- Row ``a`` consumes ``input_ids[a]`` and ``target_hidden[a - 1]`` with causal
  MTP attention, producing the post-final-norm MTP state predicting ``a + 1``.
- Row ``0`` is zero padding and is never selected for training.
- Position IDs follow SGLang's shifted-prefill convention (``0 .. L - 2`` for
  rows ``1 .. L - 1``).
"""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Mapping
from pathlib import Path

import torch

from specforge.checkpoint.formats.native.models.qwen3_5 import (
    decode_target_rope,
    validate_target,
)
from specforge.checkpoint.resolve import resolve_directory
from specforge.checkpoint.target import resolve_target_tensor
from specforge.checkpoint.tensors import TensorStore
from specforge.checkpoint.weight_plan import _validate_unquantized
from specforge.config.draft import DraftConfig
from specforge.config.draft.architecture import MTPSpec
from specforge.config.draft.architecture.features import FinalHiddenFeatureSpec
from specforge.config.draft.attention import GQASpec
from specforge.config.draft.layer import LayerSpec
from specforge.config.draft.logits import NoLogitTransformSpec
from specforge.config.draft.mlp import DenseFFNSpec
from specforge.config.draft.norm import RMSNormSpec
from specforge.config.draft.residual import StandardResidualSpec
from specforge.modeling.draft.hf_config import SpecForgeDraftConfig
from specforge.modeling.draft.layers.attention.masks import AttentionLayout, PaddingMask
from specforge.modeling.draft.layers.inputs import LayerInputs
from specforge.modeling.draft.models import MTPDraftModel

_MTP_WEIGHT_PREFIXES = (
    ("backbone.layers.", "mtp.layers."),
    ("backbone.final_norm.", "mtp.norm."),
    ("fusion.", "mtp."),
)


def build_native_mtp_config(raw_config: Mapping) -> DraftConfig:
    """Build and validate a canonical MTPDraftModel config from target config.json."""
    text = raw_config.get("text_config", raw_config)
    if raw_config.get("quantization_config") or text.get("quantization_config"):
        raise ValueError(
            "mtp_hidden capture requires an unquantized native MTP checkpoint"
        )
    if text.get("model_type") != "qwen3_5_text" or text.get("num_experts", 0):
        raise ValueError(
            "mtp_hidden capture currently supports dense Qwen3.5/3.6 text MTP"
        )
    if text.get("mtp_num_hidden_layers", 1) != 1:
        raise ValueError("mtp_hidden capture requires a single native MTP layer")
    if text.get("mtp_use_dedicated_embeddings", False):
        raise ValueError("dedicated MTP embeddings are not supported")

    rope = decode_target_rope(text)
    hidden_size = int(text["hidden_size"])
    vocab_size = int(text["vocab_size"])
    norm = RMSNormSpec(
        eps=float(text["rms_norm_eps"]),
        weight_offset=1,
        has_weight=True,
    )
    attention = GQASpec(
        num_attention_heads=int(text["num_attention_heads"]),
        num_key_value_heads=int(text["num_key_value_heads"]),
        head_dim=int(text["head_dim"]),
        qk_norm=True,
        qk_norm_position="before_rope",
        qk_norm_scope="head",
        qk_norm_config=None,
        attention_bias=False,
        output_gate=bool(text["attn_output_gate"]),
        is_causal=bool(text.get("is_causal", True)),
        sliding_window=None,
        attention_dropout=float(text.get("attention_dropout", 0.0)),
        rope_parameters=None,
    )
    mlp = DenseFFNSpec(
        intermediate_size=int(text["intermediate_size"]),
        hidden_act=str(text["hidden_act"]),
    )
    draft_config = DraftConfig(
        architecture="MTPDraftModel",
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        draft_vocab_size=vocab_size,
        max_position_embeddings=int(text["max_position_embeddings"]),
        initializer_range=0.02,
        tie_word_embeddings=False,
        attention_configs={"full_attention": attention},
        mlp_configs={"default": mlp},
        conv_configs={},
        layer_configs={
            "full_attention": LayerSpec(attention="full_attention", mlp="default")
        },
        layer_types=("full_attention",),
        norm_config=norm,
        residual_config=StandardResidualSpec(),
        rope_parameters=rope,
        spec_config=MTPSpec(
            target_features=FinalHiddenFeatureSpec(hidden_size=hidden_size)
        ),
        target_bindings=("embed_tokens", "lm_head"),
        target_logit_transform=NoLogitTransformSpec(),
    )
    # Reuse the canonical native Qwen3.5/3.6 validator as the single source of truth.
    validate_target(draft_config, text)
    return draft_config


def _select_backend(device: torch.device, dtype: torch.dtype) -> str:
    if (
        device.type == "cuda"
        and dtype in (torch.float16, torch.bfloat16)
        and importlib.util.find_spec("flash_attn") is not None
    ):
        return "fa"
    return "sdpa"


def _source_key_for_mtp_param(name: str) -> str:
    for draft_prefix, native_prefix in _MTP_WEIGHT_PREFIXES:
        if name.startswith(draft_prefix):
            return native_prefix + name[len(draft_prefix) :]
    raise ValueError(f"unexpected canonical MTPDraftModel parameter: {name}")


class FrozenMTPCapture:
    """Frozen canonical MTPDraftModel producing shifted post-norm MTP features."""

    def __init__(
        self, model: MTPDraftModel, *, device: torch.device, dtype: torch.dtype
    ):
        self.model = model.eval().requires_grad_(False)
        self.device = device
        self.dtype = dtype
        self.hidden_size = model.config.draft.hidden_size

    @classmethod
    def from_pretrained(
        cls,
        path: str | Path,
        *,
        device: str | torch.device,
        dtype: torch.dtype,
    ) -> "FrozenMTPCapture":
        root = resolve_directory(path)
        raw_config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        draft_config = build_native_mtp_config(raw_config)
        text_config = raw_config.get("text_config", raw_config)

        target_device = torch.device(device)
        backend = _select_backend(target_device, dtype)

        # Construct on meta so the vocab lm_head is never allocated in GPU memory.
        model = MTPDraftModel(
            SpecForgeDraftConfig(draft=draft_config),
            backend=backend,
            device="meta",
            dtype=dtype,
        )
        model.lm_head = None

        store = TensorStore(root)
        refs = store.refs()
        embed_ref = resolve_target_tensor(store, text_config, "embed_tokens")

        weights = {}
        missing = []
        for param_name in model.state_dict():
            src_key = _source_key_for_mtp_param(param_name)
            ref = refs.get(src_key)
            if ref is None:
                missing.append(src_key)
                continue
            _validate_unquantized(param_name, ref)
            weights[param_name] = ref.read().to(device=target_device, dtype=dtype)
        if missing:
            raise ValueError(
                f"checkpoint {root} is missing native MTP tensors: {sorted(missing)}"
            )

        model.load_state_dict(weights, strict=True, assign=True)
        # BoundEmbedding is excluded from state_dict(); materialize and bind it directly.
        model.embed_tokens.to_empty(device=target_device)
        model.embed_tokens.load_target_weight(embed_ref.read().to(dtype=dtype))
        # Move rotary frequencies to target_device while keeping float32 precision.
        model.backbone.rotary.to(device=target_device)
        return cls(model, device=target_device, dtype=dtype)

    @torch.no_grad()
    def __call__(
        self, input_ids: torch.Tensor, target_hidden: torch.Tensor
    ) -> torch.Tensor:
        if input_ids.ndim != 1 or target_hidden.ndim != 2:
            raise ValueError("MTP capture expects one unpadded text sequence")
        if len(input_ids) != len(target_hidden):
            raise ValueError("MTP input_ids and target hidden lengths differ")
        if target_hidden.shape[1] != self.hidden_size:
            raise ValueError(
                f"MTP target hidden width {target_hidden.shape[1]} != {self.hidden_size}"
            )
        seq_len = len(input_ids)
        output = torch.zeros(
            (seq_len, self.hidden_size), device=self.device, dtype=self.dtype
        )
        if seq_len <= 1:
            return output

        # SGLang shifted-prefill convention: row a uses token a, target[a - 1], position a - 1.
        shifted_len = seq_len - 1
        positions = torch.arange(
            shifted_len, device=self.device, dtype=torch.long
        ).unsqueeze(0)
        valid = torch.ones((1, shifted_len), device=self.device, dtype=torch.bool)
        layout = AttentionLayout(
            query_positions=positions,
            key_positions=positions,
            visibility=PaddingMask(valid, valid),
            active_queries=valid,
        )
        layer_inputs = (LayerInputs(position_ids=positions, attention_layout=layout),)
        result = self.model(
            input_ids[1:].to(device=self.device, dtype=torch.long).unsqueeze(0),
            target_hidden[:-1].to(device=self.device, dtype=self.dtype).unsqueeze(0),
            layer_inputs,
            output_logits=False,
        )
        output[1:] = result.hidden_states[0]
        return output


__all__ = ["FrozenMTPCapture", "build_native_mtp_config"]
