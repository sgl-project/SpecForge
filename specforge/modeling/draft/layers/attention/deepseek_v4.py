"""DeepSeek-V4 attention for training: shared KV head, partial RoPE, sinks, grouped output."""

from dataclasses import replace

import torch
from torch import Tensor, nn
from transformers import initialization as init

from specforge.config.draft._validation import boolean, positive_int
from specforge.config.draft.attention import DeepseekV4AttentionSpec
from specforge.config.draft.norm import NormSpec, RMSNormSpec
from specforge.config.draft.rope import RopeSpec, attention_rotary_dim

from ..registry import build_component, register_component_builder
from ..rope import apply_rotary
from .backends import (
    AttentionBackend,
    AttentionPreparationScope,
    EagerAttentionBackend,
    FlexAttentionBackend,
    PreparedAttention,
    resolve_attention_backend,
)
from .masks import AttentionLayout
from .validation import validate_attention_inputs


class DeepseekV4Attention(nn.Module):
    """Parameter names follow Transformers' DeepseekV4Attention; K and V are one tensor."""

    def __init__(
        self,
        config: DeepseekV4AttentionSpec,
        *,
        input_size: int,
        hidden_size: int,
        norm: NormSpec,
        rope: RopeSpec,
        backend: str | AttentionBackend,
        training: bool = True,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if type(config) is not DeepseekV4AttentionSpec:
            raise TypeError("DeepseekV4Attention requires DeepseekV4AttentionSpec")
        positive_int("input_size", input_size)
        positive_int("hidden_size", hidden_size)
        if not isinstance(norm, NormSpec) or not isinstance(rope, RopeSpec):
            raise TypeError("norm and rope must be configuration nodes")
        if config.rope_parameters is not None and rope != config.rope_parameters:
            raise ValueError("rope must match the attention RoPE override")
        if config.q_head_norm and type(norm) is not RMSNormSpec:
            raise ValueError("q_head_norm requires an RMS model norm for its epsilon")
        rotary_dim = attention_rotary_dim(rope, config.rotary_input_dim)
        self.backend = resolve_attention_backend(backend)
        self.rope = rope
        self.config = config
        self.train(training)  # Validate the backend before allocating parameters.
        self.rotary_dim = rotary_dim
        self.scaling = config.head_dim**-0.5
        options = dict(device=device, dtype=dtype)
        width = config.num_attention_heads * config.head_dim
        rank = config.o_groups * config.o_lora_rank
        self.q_a_proj = nn.Linear(input_size, config.q_lora_rank, bias=False, **options)
        self.q_a_norm = build_component(
            "norm", norm, hidden_size=config.q_lora_rank, **options
        )
        self.q_b_proj = nn.Linear(config.q_lora_rank, width, bias=False, **options)
        self.q_b_norm = (
            build_component(
                "norm",
                replace(norm, has_weight=False, weight_offset=0),
                hidden_size=config.head_dim,
                **options,
            )
            if config.q_head_norm
            else None
        )
        self.kv_proj = nn.Linear(input_size, config.head_dim, bias=False, **options)
        self.kv_norm = build_component(
            "norm", norm, hidden_size=config.head_dim, **options
        )
        # Holds the block-diagonal weight [groups * rank, width / groups]; never called.
        self.o_a_proj = nn.Linear(width // config.o_groups, rank, bias=False, **options)
        self.o_b_proj = nn.Linear(rank, hidden_size, bias=False, **options)
        self.sinks = nn.Parameter(torch.empty(config.num_attention_heads, **options))
        self._reset()
        self.train(training)

    def _reset(self) -> None:
        init.zeros_(self.sinks)

    def reset_draft_parameters(self, *, initializer_range: float) -> None:
        self._reset()

    def train(self, mode: bool = True):
        boolean("training", mode)
        if not isinstance(self.backend, (EagerAttentionBackend, FlexAttentionBackend)):
            raise ValueError(
                "deepseek_v4 attention requires the eager or flex_attention backend: "
                "its sinks need the attention LSE"
            )
        self.backend.validate(
            head_dim=self.config.head_dim,
            value_head_dim=self.config.head_dim,
            dropout_p=self.config.attention_dropout if mode else 0.0,
        )
        return super().train(mode)

    def prepare(
        self,
        layout: AttentionLayout,
        preparation: AttentionPreparationScope,
        *,
        batch_size: int,
    ) -> PreparedAttention:
        """Prepare outside the layer loop; equivalent layers share the same result."""
        return preparation.prepare(
            self.backend,
            layout,
            batch_size=batch_size,
            num_heads=self.config.num_attention_heads,
            is_causal=self.config.is_causal,
            sliding_window=self.config.sliding_window,
        )

    def _rotate(self, hidden: Tensor, embeddings, *, inverse: bool = False) -> Tensor:
        """Rotate each head's trailing RoPE slice; `inverse` conjugates the rotation."""
        if embeddings is None:
            return hidden
        cos, sin = embeddings
        width = self.config.qk_rope_head_dim
        split = hidden.shape[-1] - width
        rope = apply_rotary(
            hidden[..., split:],
            (cos, -sin if inverse else sin),
            interleaved=self.rope.interleaved,
        )
        return torch.cat((hidden[..., :split], rope), dim=-1)

    def forward(
        self,
        hidden: Tensor,
        *,
        attention: PreparedAttention,
        position_embeddings: tuple[Tensor, Tensor] | None,
        target_context: Tensor | None = None,
    ) -> Tensor:
        node = self.config
        batch, length, context_length = validate_attention_inputs(
            hidden,
            attention,
            position_embeddings,
            target_context,
            input_size=self.kv_proj.in_features,
            config=node,
            backend=self.backend,
            rotary_dim=self.rotary_dim,
        )
        query = self.q_b_proj(self.q_a_norm(self.q_a_proj(hidden))).view(
            batch, length, node.num_attention_heads, node.head_dim
        )
        if self.q_b_norm is not None:
            query = self.q_b_norm(query)
        query = query.transpose(1, 2)
        # Keep separate context/draft projections to retain existing GEMM shapes.
        kv = self.kv_norm(self.kv_proj(hidden))
        if target_context is not None:
            kv = torch.cat((self.kv_norm(self.kv_proj(target_context)), kv), dim=1)
        kv = kv.unsqueeze(1)
        query_embeddings = None
        if position_embeddings is not None:
            cos, sin = position_embeddings
            query_embeddings = (cos[:, context_length:], sin[:, context_length:])
            query = self._rotate(query, query_embeddings)
            kv = self._rotate(kv, position_embeddings)
        result = attention.attend(
            query,
            kv,
            kv,
            scale=self.scaling,
            dropout_p=node.attention_dropout,
            training=self.training,
            return_lse=True,
        )
        # softmax over [keys, sink] equals softmax over keys times sigmoid(lse - sink).
        gate = torch.sigmoid(result.lse.float() - self.sinks.float().view(1, -1, 1))
        output = result.output * gate.unsqueeze(-1).to(result.output.dtype)
        # V is K, so the output carries the keys' rotation; undo the query's to keep it relative.
        output = self._rotate(output, query_embeddings, inverse=True)
        output = output.transpose(1, 2).reshape(batch, length, node.o_groups, -1)
        weight = self.o_a_proj.weight.view(node.o_groups, node.o_lora_rank, -1)
        output = torch.einsum("blgd,grd->blgr", output, weight).flatten(2)
        return result.mask_output(self.o_b_proj(output))


register_component_builder("attention", DeepseekV4AttentionSpec, DeepseekV4Attention)
