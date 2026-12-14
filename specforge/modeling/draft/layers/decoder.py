"""Compose pre-norm sublayers through independently owned residual connections."""

import torch
from torch import Tensor, nn

from specforge.config.draft._validation import positive_int, positive_number
from specforge.config.draft.norm import NormSpec

from .attention.backends import PreparedAttention
from .inputs import ExpertRouting, LayerInputs, MoELayerOutput
from .mlp import MoEFFN
from .norm.rms import RMSNorm
from .registry import build_component
from .residual import ResidualConnection, StandardResidualConnection


class DecoderLayer(nn.Module):
    """The caller supplies attention, FFN and one residual connection per sublayer.

    Connections own stream layout and mixing. Their callable includes normalization
    and optional convolution, and consumes one [batch, sequence, hidden_size] stream.
    ``sublayer_conv`` contains independently constructed attention/FFN modules with
    prepare/finish methods; the decoder neither builds nor clones them.
    """

    def __init__(
        self,
        attention: nn.Module,
        mlp: nn.Module,
        *,
        hidden_size: int,
        norm: NormSpec,
        attention_connection: ResidualConnection,
        mlp_connection: ResidualConnection,
        sublayer_conv: tuple[nn.Module, nn.Module] | None = None,
        mlp_output_clip: float | None = None,
        device=None,
        dtype=None,
    ):
        super().__init__()
        positive_int("hidden_size", hidden_size)
        if not isinstance(attention, nn.Module) or not isinstance(mlp, nn.Module):
            raise TypeError("attention and mlp must be constructed modules")
        if not all(
            isinstance(connection, ResidualConnection)
            for connection in (attention_connection, mlp_connection)
        ):
            raise TypeError("sublayer connections must be ResidualConnection modules")
        if attention_connection is mlp_connection:
            raise ValueError(
                "attention and mlp require independent residual connections"
            )
        self.attention_connection = attention_connection
        self.mlp_connection = mlp_connection
        if sublayer_conv is not None:
            if not isinstance(sublayer_conv, tuple) or len(sublayer_conv) != 2:
                raise TypeError("sublayer_conv must be an (attention, mlp) module pair")
            for module in sublayer_conv:
                if not isinstance(module, nn.Module) or not all(
                    callable(getattr(module, method, None))
                    for method in ("prepare", "finish")
                ):
                    raise TypeError(
                        "sublayer convolution modules require prepare/finish"
                    )
            if sublayer_conv[0] is sublayer_conv[1]:
                raise ValueError("attention and mlp require independent convolutions")
        if mlp_output_clip is not None:
            positive_number("mlp_output_clip", mlp_output_clip)
        self.mlp_output_clip = (
            None if mlp_output_clip is None else float(mlp_output_clip)
        )
        self.attention_conv, self.mlp_conv = sublayer_conv or (None, None)
        self.hidden_size = hidden_size
        self.self_attn = attention
        self.mlp = mlp
        self.input_layernorm = (
            None
            if attention_connection.normalizes_input
            else build_component(
                "norm", norm, hidden_size=hidden_size, device=device, dtype=dtype
            )
        )
        self.post_attention_layernorm = (
            None
            if mlp_connection.normalizes_input
            else build_component(
                "norm", norm, hidden_size=hidden_size, device=device, dtype=dtype
            )
        )

    def forward(
        self, hidden: Tensor, inputs: LayerInputs, *, return_routing: bool = False
    ) -> Tensor | MoELayerOutput:
        if not isinstance(inputs, LayerInputs):
            raise TypeError("DecoderLayer requires LayerInputs")
        if not isinstance(inputs.attention, PreparedAttention):
            raise ValueError("DecoderLayer requires prepared attention")
        if self._can_fuse_post_attention_norm(hidden):
            from .kernels_triton import fused_add_rmsnorm

            attn_update = self._attention_update(hidden, inputs)
            norm = self.post_attention_layernorm
            hidden, normed = fused_add_rmsnorm(
                attn_update,
                hidden,
                norm.weight,
                norm.config.eps,
                weight_offset=norm.config.weight_offset,
            )
            routing_out: list[ExpertRouting] = []
            hidden = hidden + self._mlp_update_from_normed(
                normed, hidden, routing_out if return_routing else None
            )
            if not routing_out:
                return hidden
            return MoELayerOutput(hidden=hidden, routing=routing_out[0])
        hidden = self.attention_connection(
            hidden, lambda stream: self._attention_update(stream, inputs)
        )
        routing_out: list[ExpertRouting] = []
        hidden = self.mlp_connection(
            hidden,
            lambda stream: self._mlp_update(
                stream, routing_out if return_routing else None
            ),
        )
        if not routing_out:
            return hidden
        return MoELayerOutput(hidden=hidden, routing=routing_out[0])

    def _can_fuse_post_attention_norm(self, hidden: Tensor) -> bool:
        norm = self.post_attention_layernorm
        return (
            isinstance(self.attention_connection, StandardResidualConnection)
            and isinstance(self.mlp_connection, StandardResidualConnection)
            and isinstance(norm, RMSNorm)
            and norm.use_fused_triton
            and norm.weight is not None
            and not hasattr(norm.weight, "_local_tensor")
            and hidden.is_cuda
            and hidden.dtype in (torch.float16, torch.bfloat16)
            and hidden.ndim == 3
            and hidden.shape[-1] == self.hidden_size
            and not torch.compiler.is_compiling()
        )

    def _check_stream(self, hidden: Tensor) -> None:
        if hidden.ndim != 3 or hidden.shape[-1] != self.hidden_size:
            raise ValueError(
                "Decoder sublayers require a single [batch, sequence, hidden_size] stream"
            )

    @staticmethod
    def _check_update(update: Tensor, stream: Tensor, sublayer: str) -> Tensor:
        # a multi-stream connection would broadcast a mis-shaped update silently
        if not isinstance(update, Tensor) or update.shape != stream.shape:
            raise ValueError(f"{sublayer} output must preserve the stream shape")
        return update

    def _attention_update(self, hidden: Tensor, inputs: LayerInputs) -> Tensor:
        self._check_stream(hidden)
        # Position IDs are consumed by the backbone, not individual layers.
        update = (
            hidden if self.input_layernorm is None else self.input_layernorm(hidden)
        )
        if self.attention_conv is not None:
            update, coefficients = self.attention_conv.prepare(update)
        update = self.self_attn(
            update,
            attention=inputs.attention,
            position_embeddings=inputs.position_embeddings,
            target_context=inputs.target_context,
        )
        if self.attention_conv is not None:
            update = self.attention_conv.finish(update, coefficients)
        return self._check_update(update, hidden, "attention")

    def _mlp_update_from_normed(
        self,
        update: Tensor,
        stream: Tensor,
        routing_out: list[ExpertRouting] | None,
    ) -> Tensor:
        if self.mlp_conv is not None:
            update, coefficients = self.mlp_conv.prepare(update)
        if routing_out is not None and isinstance(self.mlp, MoEFFN):
            result = self.mlp(update, return_routing=True)
            routing_out.append(result.routing)
            update = result.update
        else:
            update = self.mlp(update)
        if self.mlp_conv is not None:
            update = self.mlp_conv.finish(update, coefficients)
        if self.mlp_output_clip is not None:
            update = update.clamp(-self.mlp_output_clip, self.mlp_output_clip)
        return self._check_update(update, stream, "mlp")

    def _mlp_update(
        self, hidden: Tensor, routing_out: list[ExpertRouting] | None
    ) -> Tensor:
        self._check_stream(hidden)
        update = (
            hidden
            if self.post_attention_layernorm is None
            else self.post_attention_layernorm(hidden)
        )
        return self._mlp_update_from_normed(update, hidden, routing_out)
