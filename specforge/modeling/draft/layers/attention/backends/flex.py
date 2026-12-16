"""BlockMask preparation and compiled FlexAttention execution."""

from dataclasses import dataclass

import torch
from torch.nn.attention.flex_attention import (
    AuxRequest,
    create_block_mask,
    flex_attention,
)

from ...kernel_limits import MAX_BLOCK_MERGE_SIZE, supports_block_merge
from ..masks import AttentionLayout
from .base import AttentionBackend

_compiled_attention = torch.compile(flex_attention)
_compiled_block_mask = torch.compile(create_block_mask)


@dataclass(eq=False)
class _ContextBlockMasks:
    """One forward can share a layout across layers with different head widths."""

    layout: AttentionLayout
    batch_size: int
    num_heads: int
    sliding_window: int | None
    context_mask: object | None = None
    joint_mask: object | None = None


class FlexAttentionBackend(AttentionBackend):
    @property
    def supports_lse_grad(self) -> bool:
        return True

    def __init__(
        self, *, kernel_backend: str = "TRITON", split_context_blocks: bool = False
    ):
        if kernel_backend not in {"TRITON", "FLASH"}:
            raise ValueError("Flex kernel_backend must be TRITON or FLASH")
        # AUTO can select flex-decoding, which rejects sparse short-query batches.
        self.kernel_backend = kernel_backend
        self.split_context_blocks = split_context_blocks

    def validate(self, *, head_dim, value_head_dim, dropout_p):
        if dropout_p:
            raise ValueError("FlexAttention does not support attention dropout")
        if self.kernel_backend == "FLASH":
            try:
                import flash_attn.cute  # noqa: F401
            except ImportError as error:
                raise ValueError(
                    "FlexAttention kernel_backend='FLASH' (attention_backend="
                    "'flex_flash') requires flash_attn.cute (FA4 CuTe-DSL)"
                ) from error

    def _can_split_context_blocks(
        self,
        layout: AttentionLayout,
        *,
        is_causal: bool,
        sliding_window: int | None,
    ) -> bool:
        blocks = layout.context_blocks
        if not self.split_context_blocks or is_causal or blocks is None:
            return False
        if (
            layout.query_positions.device.type != "cuda"
            or blocks.block_size > MAX_BLOCK_MERGE_SIZE
        ):
            return False
        # A block's queries sit at consecutive positions, so a window at least
        # one block wide hides none of its own keys from the merge kernel.
        resolved_window = layout._resolve_window(sliding_window)
        return resolved_window is None or resolved_window >= blocks.block_size

    def _prepare_mask(
        self,
        layout,
        *,
        batch_size,
        num_heads,
        is_causal,
        sliding_window,
        context_only=False,
    ):
        if context_only:
            blocks = layout.context_blocks
            mask_mod = blocks.context_only_mask_mod(
                query_positions=layout.query_positions,
                key_positions=layout.key_positions,
                sliding_window=layout._resolve_window(sliding_window),
            )
            heads, klen = None, blocks.num_context_rows
        else:
            mask_mod = layout.mask_mod(
                is_causal=is_causal, sliding_window=sliding_window
            )
            heads, klen = layout.mask_heads(num_heads), layout.key_positions.shape[1]
        prepare = (
            create_block_mask if torch.compiler.is_compiling() else _compiled_block_mask
        )
        return prepare(
            mask_mod,
            batch_size,
            heads,
            layout.query_positions.shape[1],
            klen,
            device=layout.query_positions.device,
            BLOCK_SIZE=(256, 128) if self.kernel_backend == "FLASH" else 128,
        )

    def prepare(self, layout, *, batch_size, num_heads, is_causal, sliding_window):
        qlen, klen = layout.query_positions.shape[1], layout.key_positions.shape[1]
        if not qlen or not klen:
            raise ValueError("Flex requires nonempty query/key sequences")
        if layout.active_queries is None:
            raise ValueError("Flex preparation requires explicit active_queries")
        active = layout.active_queries.expand(batch_size, -1)
        if self._can_split_context_blocks(
            layout, is_causal=is_causal, sliding_window=sliding_window
        ):
            # The head widths and dtype are only known at attend time.
            return (
                _ContextBlockMasks(layout, batch_size, num_heads, sliding_window),
                active,
            )
        mask = self._prepare_mask(
            layout,
            batch_size=batch_size,
            num_heads=num_heads,
            is_causal=is_causal,
            sliding_window=sliding_window,
        )
        return mask, active

    def attend(
        self, query, key, value, *, mask, scale, dropout_p, training, return_lse
    ):
        self.validate(
            head_dim=query.shape[-1],
            value_head_dim=value.shape[-1],
            dropout_p=dropout_p if training else 0.0,
        )
        compute = (
            flex_attention if torch.compiler.is_compiling() else _compiled_attention
        )
        if isinstance(mask, _ContextBlockMasks):
            blocks = mask.layout.context_blocks
            if supports_block_merge(
                head_dim=query.shape[-1], value_head_dim=value.shape[-1]
            ):
                from ..block_merge import merge_context_and_block_attention

                if mask.context_mask is None:
                    mask.context_mask = self._prepare_mask(
                        mask.layout,
                        batch_size=mask.batch_size,
                        num_heads=mask.num_heads,
                        is_causal=False,
                        sliding_window=mask.sliding_window,
                        context_only=True,
                    )
                num_ctx = blocks.num_context_rows
                ctx_out, ctx_aux = compute(
                    query,
                    key[:, :, :num_ctx],
                    value[:, :, :num_ctx],
                    block_mask=mask.context_mask,
                    scale=scale,
                    enable_gqa=query.shape[1] != key.shape[1],
                    return_aux=AuxRequest(lse=True),
                    kernel_options={"BACKEND": self.kernel_backend},
                )
                return merge_context_and_block_attention(
                    query,
                    key[:, :, num_ctx:],
                    value[:, :, num_ctx:],
                    ctx_out,
                    ctx_aux.lse,
                    scale=scale,
                    block_size=blocks.block_size,
                    active_blocks=blocks.active_blocks,
                )
            if mask.joint_mask is None:
                mask.joint_mask = self._prepare_mask(
                    mask.layout,
                    batch_size=mask.batch_size,
                    num_heads=mask.num_heads,
                    is_causal=False,
                    sliding_window=mask.sliding_window,
                )
            mask = mask.joint_mask
        output, aux = compute(
            query,
            key,
            value,
            block_mask=mask,
            scale=scale,
            enable_gqa=query.shape[1] != key.shape[1],
            return_aux=AuxRequest(lse=True),
            kernel_options={"BACKEND": self.kernel_backend},
        )
        return output, aux.lse
