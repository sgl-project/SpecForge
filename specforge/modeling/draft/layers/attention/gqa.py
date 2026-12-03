"""Node-driven GQA/MHA projections over self or context-then-self KV."""

import torch
from torch import Tensor, nn

from specforge.config.draft._validation import boolean, positive_int
from specforge.config.draft.attention import GQASpec, MHASpec
from specforge.config.draft.norm import NormSpec
from specforge.config.draft.rope import RopeSpec, attention_rotary_dim

from ..norm.rms import RMSNorm
from ..registry import build_component, register_component_builder
from ..rope import apply_rotary
from .backends import (
    AttentionBackend,
    AttentionPreparationScope,
    PreparedAttention,
    resolve_attention_backend,
)
from .kv import AttentionKV
from .masks import AttentionLayout
from .validation import validate_attention_inputs


class GQAAttention(nn.Module):
    def __init__(
        self,
        config: GQASpec,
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
        if type(config) not in (GQASpec, MHASpec):
            raise TypeError("GQAAttention requires GQASpec or MHASpec")
        positive_int("input_size", input_size)
        positive_int("hidden_size", hidden_size)
        if not isinstance(norm, NormSpec):
            raise TypeError("norm must be a normalization node")
        if not isinstance(rope, RopeSpec):
            raise TypeError("rope must be the resolved RopeSpec")
        if config.rope_parameters is not None and rope != config.rope_parameters:
            raise ValueError("rope must match the attention RoPE override")
        rotary_dim = attention_rotary_dim(rope, config.rotary_input_dim)
        self.backend = resolve_attention_backend(backend)
        self.config = config
        self.train(training)  # Validate the backend before allocating parameters.
        self.rotary_dim = rotary_dim
        self.rope = rope
        self.use_fused_qknorm_rope = False
        self._fp8_bundle = None
        norm = config.qk_norm_config or norm
        self.q_norm = (
            build_component(
                "norm",
                norm,
                hidden_size=(
                    config.head_dim
                    if config.qk_norm_scope == "head"
                    else config.num_attention_heads * config.head_dim
                ),
                device=device,
                dtype=dtype,
            )
            if config.qk_norm
            else nn.Identity()
        )
        self.k_norm = (
            build_component(
                "norm",
                norm,
                hidden_size=(
                    config.head_dim
                    if config.qk_norm_scope == "head"
                    else config.num_key_value_heads * config.head_dim
                ),
                device=device,
                dtype=dtype,
            )
            if config.qk_norm
            else nn.Identity()
        )
        q_width = config.num_attention_heads * config.head_dim
        kv_width = config.num_key_value_heads * config.head_dim
        options = dict(bias=config.attention_bias, device=device, dtype=dtype)
        self.q_proj = nn.Linear(
            input_size, q_width * (2 if config.output_gate else 1), **options
        )
        self.k_proj = nn.Linear(input_size, kv_width, **options)
        self.v_proj = nn.Linear(input_size, kv_width, **options)
        self.o_proj = nn.Linear(q_width, hidden_size, **options)
        self.train(training)

    def train(self, mode: bool = True):
        boolean("training", mode)
        self.backend.validate(
            head_dim=self.config.head_dim,
            value_head_dim=self.config.head_dim,
            dropout_p=self.config.attention_dropout if mode else 0.0,
        )
        return super().train(mode)

    def _normalize(self, hidden: Tensor, norm: nn.Module) -> Tensor:
        if self.config.qk_norm_scope == "projection":
            shape = hidden.shape
            return (
                norm(hidden.transpose(1, 2).flatten(2))
                .view(shape[0], shape[2], shape[1], shape[3])
                .transpose(1, 2)
            )
        return norm(hidden.transpose(1, 2)).transpose(1, 2)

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

    def supports_fused_qknorm_rope_config(self) -> bool:
        """Whether this attention's static config matches the fused QK-Norm+RoPE kernel."""
        node = self.config
        return (
            node.qk_norm
            and node.qk_norm_scope == "head"
            and node.qk_norm_position == "before_rope"
            and isinstance(self.q_norm, RMSNorm)
            and isinstance(self.k_norm, RMSNorm)
            and self.q_norm.weight is not None
            and self.k_norm.weight is not None
            and not self.rope.interleaved
            and self.rotary_dim == node.head_dim
        )

    def _can_fuse_qknorm_rope(
        self,
        hidden: Tensor,
        position_embeddings: tuple[Tensor, Tensor] | None,
    ) -> bool:
        return (
            self.use_fused_qknorm_rope
            and position_embeddings is not None
            and hidden.is_cuda
            and hidden.dtype in (torch.float16, torch.bfloat16)
            and not torch.compiler.is_compiling()
            and self.supports_fused_qknorm_rope_config()
            and not hasattr(self.q_norm.weight, "_local_tensor")
            and not hasattr(self.k_norm.weight, "_local_tensor")
            and position_embeddings[0].shape[-1] == self.config.head_dim
        )

    def forward(
        self,
        hidden: Tensor,
        *,
        attention: PreparedAttention,
        position_embeddings: tuple[Tensor, Tensor] | None,
        target_context: Tensor | None = None,
        kv_prefix: AttentionKV | None = None,
        output_kv: bool = False,
    ) -> Tensor | tuple[Tensor, AttentionKV]:
        """Use an explicit attention layout and joint context-then-draft RoPE inputs.

        Context is already fused to input_size by the owning architecture. The
        layout's query positions describe hidden; key positions describe context
        followed by hidden. An optional projected K/V prefix stays attached to autograd.
        No mutable cache, algorithm settings, or family config enters
        this component. rotary_dim=0 requires position_embeddings=None. Supplied
        cosine/sine tables must be FP32; rotation casts back to the projected Q/K dtype.
        """
        batch, length, context_length = validate_attention_inputs(
            hidden,
            attention,
            position_embeddings,
            target_context,
            input_size=self.q_proj.in_features,
            config=self.config,
            backend=self.backend,
            rotary_dim=self.rotary_dim,
            kv_prefix=kv_prefix,
        )
        keys = context_length + length
        node = self.config
        if self._fp8_bundle is not None:
            from ..fp8_triton import delayed_fp8_multi_linear

            (
                shared_h,
                shared_ctx,
                st_q,
                st_k,
                st_v,
                st_k_ctx,
                st_v_ctx,
                _st_o,
            ) = self._fp8_bundle
            q_lin, k_lin, v_lin = delayed_fp8_multi_linear(
                hidden,
                (self.q_proj, self.k_proj, self.v_proj),
                (st_q, st_k, st_v),
                shared_h,
            )
            if target_context is not None:
                k_ctx, v_ctx = delayed_fp8_multi_linear(
                    target_context,
                    (self.k_proj, self.v_proj),
                    (st_k_ctx, st_v_ctx),
                    shared_ctx,
                )
                k_lin = torch.cat((k_ctx, k_lin), dim=1)
                v_lin = torch.cat((v_ctx, v_lin), dim=1)
        else:
            q_lin = self.q_proj(hidden)
            k_lin, v_lin = self.k_proj(hidden), self.v_proj(hidden)
            if target_context is not None:
                # Keep separate projections to preserve the existing context path's
                # GEMM shapes and accumulation order, including its input gradients.
                k_lin = torch.cat((self.k_proj(target_context), k_lin), dim=1)
                v_lin = torch.cat((self.v_proj(target_context), v_lin), dim=1)

        if self._can_fuse_qknorm_rope(hidden, position_embeddings):
            from ..kernels_triton import fused_qknorm_rope

            cos, sin = position_embeddings
            q_raw = q_lin.view(
                batch,
                length,
                node.num_attention_heads,
                node.head_dim * (2 if node.output_gate else 1),
            )
            gate = None
            if node.output_gate:
                q_raw, gate = q_raw.chunk(2, dim=-1)
                gate = gate.reshape(
                    batch, length, node.num_attention_heads * node.head_dim
                )
            query = fused_qknorm_rope(
                q_raw,
                self.q_norm.weight,
                cos[:, context_length:],
                sin[:, context_length:],
                self.q_norm.config.eps,
                weight_offset=self.q_norm.config.weight_offset,
            )
            key = fused_qknorm_rope(
                k_lin.view(batch, keys, node.num_key_value_heads, node.head_dim),
                self.k_norm.weight,
                cos,
                sin,
                self.k_norm.config.eps,
                weight_offset=self.k_norm.config.weight_offset,
            )
            value = v_lin.view(
                batch, keys, node.num_key_value_heads, node.head_dim
            ).transpose(1, 2)
        else:
            query, gate = self._shape_query(q_lin, batch, length)
            key = k_lin.view(
                batch, keys, node.num_key_value_heads, node.head_dim
            ).transpose(1, 2)
            value = v_lin.view(
                batch, keys, node.num_key_value_heads, node.head_dim
            ).transpose(1, 2)
            if node.qk_norm_position == "before_rope":
                key = self._normalize(key, self.k_norm)
            if position_embeddings is not None:
                cos, sin = position_embeddings
                query = apply_rotary(
                    query,
                    (cos[:, context_length:], sin[:, context_length:]),
                    interleaved=self.rope.interleaved,
                )
                key = apply_rotary(key, (cos, sin), interleaved=self.rope.interleaved)
            if node.qk_norm_position == "after_rope":
                query, key = self._normalize(query, self.q_norm), self._normalize(
                    key, self.k_norm
                )
        boolean("output_kv", output_kv)
        current_kv = (
            AttentionKV(key, value) if output_kv or kv_prefix is not None else None
        )
        if kv_prefix is not None:
            combined = current_kv.prepend(kv_prefix)
            key, value = combined.key, combined.value
        result = attention.attend(
            query,
            key,
            value,
            scale=node.head_dim**-0.5,
            dropout_p=node.attention_dropout,
            training=self.training,
        )
        output = self.project_output(result.output, gate, result.active_queries)
        return (output, current_kv) if output_kv else output

    def _shape_query(self, projected: Tensor, batch: int, length: int):
        """Reshape and normalize projected queries; return the optional output gate."""
        node = self.config
        query = projected.view(
            batch,
            length,
            node.num_attention_heads,
            node.head_dim * (2 if node.output_gate else 1),
        )
        gate = None
        if node.output_gate:
            query, gate = query.chunk(2, dim=-1)
            gate = gate.reshape(batch, length, node.num_attention_heads * node.head_dim)
        query = query.transpose(1, 2)
        if node.qk_norm_position == "before_rope":
            query = self._normalize(query, self.q_norm)
        return query, gate

    def project_query(self, hidden: Tensor):
        """Project and normalize queries; return the optional output gate."""
        batch, length = hidden.shape[:2]
        return self._shape_query(self.q_proj(hidden), batch, length)

    def project_output(self, output, gate, active_queries):
        """Apply the shared output gate/projection and suppress inactive rows."""
        batch, _, length, _ = output.shape
        node = self.config
        output = output.transpose(1, 2).reshape(
            batch, length, node.num_attention_heads * node.head_dim
        )
        if gate is not None:
            output = output * gate.sigmoid()
        if self._fp8_bundle is not None:
            from ..fp8_triton import delayed_fp8_linear

            output = delayed_fp8_linear(output, self.o_proj, self._fp8_bundle[7])
        else:
            output = self.o_proj(output)
        # Inactive queries must stay zero even when the output projection has bias.
        return output.masked_fill(~active_queries.unsqueeze(-1), 0)


register_component_builder("attention", GQASpec, GQAAttention)
register_component_builder("attention", MHASpec, GQAAttention)
