"""Dense mask preparation shared by eager and SDPA execution."""

from dataclasses import dataclass, replace

import torch
from torch import Tensor
from torch.nn import functional as F

from ..masks import AttentionLayout, dense_attention_mask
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


@dataclass(frozen=True, eq=False)
class DocumentMasks:
    contexts: tuple[int, ...]
    queries: tuple[int, ...]
    masks: tuple[DenseMask, ...]

    def split_kv(self, tensor):
        n = len(self.contexts)
        parts = tensor.split(self.contexts + self.queries, dim=2)
        return (
            torch.cat((context, draft), dim=2)
            for context, draft in zip(parts[:n], parts[n:])
            if draft.shape[2]
        )


class SDPAAttentionBackend(DenseAttentionBackend):
    _supports_document_blocks = True

    def _prepare_documents(self, layout, options):
        """Reuse the ordinary block mask in each local coordinate system."""
        blocks = layout.context_blocks
        contexts, counts = zip(*blocks.documents)
        queries = tuple(n * blocks.block_size for n in counts)
        masks = []
        start = first = 0
        for length, count in blocks.documents:
            context = slice(start, start + length)
            span = slice(first, first + count)
            start += length
            first += count
            if not count:
                continue
            q = layout.query_positions[
                :, span.start * blocks.block_size : span.stop * blocks.block_size
            ]
            local = AttentionLayout(
                query_positions=q,
                key_positions=torch.cat((layout.key_positions[:, context], q), dim=1),
                context_blocks=replace(
                    blocks,
                    documents=None,
                    context_lengths=blocks.context_lengths[:, span],
                    context_valid=blocks.context_valid[:, context],
                    active_blocks=blocks.active_blocks[:, span],
                ),
            )
            mask, _ = self.prepare(local, **options)
            masks.append(mask)
        return DocumentMasks(contexts, queries, tuple(masks)), layout.active_queries

    def prepare(self, layout, **options):
        if (
            layout.context_blocks is not None
            and layout.context_blocks.documents is not None
        ):
            return self._prepare_documents(layout, options)
        mask, active = super().prepare(layout, **options)
        # Prepare once per forward. Avoid undefined softmax/backward on empty rows.
        return DenseMask(mask.visibility | mask.empty_rows, mask.empty_rows), active

    def attend(
        self,
        query,
        key,
        value,
        *,
        mask: DenseMask | DocumentMasks,
        scale,
        dropout_p,
        training,
        return_lse,
    ):
        if return_lse:
            raise NotImplementedError(
                "SDPA does not expose attention LSE; use eager or Flex"
            )
        if isinstance(mask, DocumentMasks):
            pieces = (q for q in query.split(mask.queries, dim=2) if q.shape[2])
            outputs = [
                self.attend(
                    q,
                    k,
                    v,
                    mask=local,
                    scale=scale,
                    dropout_p=dropout_p,
                    training=training,
                    return_lse=False,
                )[0]
                for q, k, v, local in zip(
                    pieces,
                    mask.split_kv(key),
                    mask.split_kv(value),
                    mask.masks,
                    strict=True,
                )
            ]
            return torch.cat(outputs, dim=2), None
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
