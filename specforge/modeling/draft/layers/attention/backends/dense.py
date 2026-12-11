"""Dense mask preparation shared by eager and SDPA execution."""

from dataclasses import dataclass

from torch import Tensor
from torch.nn import functional as F

from ..masks import dense_attention_mask
from .base import AttentionBackend
from .eager import eager_attention


@dataclass(frozen=True, eq=False)
class DenseMask:
    visibility: Tensor
    empty_rows: Tensor


class DenseAttentionBackend(AttentionBackend):
    _uses_dense_visibility: bool = True

    def prepare(self, layout, *, batch_size, num_heads, is_causal, sliding_window):
        mask = dense_attention_mask(
            layout,
            batch_size=batch_size,
            num_heads=num_heads,
            is_causal=is_causal,
            sliding_window=sliding_window,
        )
        visible_rows = mask.any(dim=-1, keepdim=True)
        active = visible_rows.squeeze(-1).any(dim=1).expand(batch_size, -1)
        return DenseMask(mask, ~visible_rows), active


class EagerAttentionBackend(DenseAttentionBackend):
    @property
    def supports_lse_grad(self) -> bool:
        return True

    def attend(
        self,
        query,
        key,
        value,
        *,
        mask: DenseMask,
        scale,
        dropout_p,
        training,
        return_lse,
    ):
        result = eager_attention(
            query,
            key,
            value,
            attention_mask=mask.visibility,
            empty_rows=mask.empty_rows,
            scale=scale,
            dropout_p=dropout_p,
            training=training,
            return_lse=return_lse,
        )
        return result if return_lse else (result, None)


class SDPAAttentionBackend(DenseAttentionBackend):
    def prepare(self, layout, **options):
        mask, active = super().prepare(layout, **options)
        # Prepare once per forward. Avoid undefined softmax/backward on empty rows.
        return DenseMask(mask.visibility | mask.empty_rows, mask.empty_rows), active

    def attend(
        self,
        query,
        key,
        value,
        *,
        mask: DenseMask,
        scale,
        dropout_p,
        training,
        return_lse,
    ):
        if return_lse:
            raise NotImplementedError(
                "SDPA does not expose attention LSE; use eager or Flex"
            )
        output = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=mask.visibility,
            scale=scale,
            dropout_p=dropout_p if training else 0.0,
            enable_gqa=query.shape[1] != key.shape[1],
        )
        return output.masked_fill(mask.empty_rows, 0), None
