"""BlockMask preparation and compiled FlexAttention execution."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.attention.flex_attention import (
    AuxRequest,
    create_block_mask,
    flex_attention,
)

from ..block_merge import merge_context_and_block_attention, supports_block_merge
from ..masks import AttentionLayout, ContextBlocks
from .base import AttentionBackend

_COMPILED_ATTENTION_IMPL = torch.compile(flex_attention)
_compiled_block_mask = torch.compile(create_block_mask)


def _compiled_attention(*args, **kwargs):
    if kwargs.get("kernel_options", {}).get("BACKEND") == "FLASH":
        _require_flash_cute()
    return _COMPILED_ATTENTION_IMPL(*args, **kwargs)


@dataclass(frozen=True, eq=False)
class _SplitContextBlockMask:
    """Prepared context-only BlockMask paired with draft-block merge metadata."""

    context_mask: object
    num_context_rows: int
    block_size: int
    active_blocks: Tensor
    full_layout: AttentionLayout
    batch_size: int
    num_heads: int
    is_causal: bool
    sliding_window: int | None


def _require_flash_cute() -> None:
    """Fail loudly when FlexAttention FLASH backend lacks flash_attn.cute."""
    try:
        import flash_attn.cute  # noqa: F401
    except Exception as error:
        raise ValueError(
            "FlexAttention kernel_backend='FLASH' (attention_backend='flex_flash') "
            "requires flash_attn.cute (Blackwell/Hopper FA4 CuTe-DSL)"
        ) from error


class FlexAttentionBackend(AttentionBackend):
    @property
    def supports_lse_grad(self) -> bool:
        return True

    def __init__(
        self, *, kernel_backend: str = "TRITON", split_context_blocks: bool = True
    ):
        if kernel_backend not in {"TRITON", "FLASH"}:
            raise ValueError("Flex kernel_backend must be TRITON or FLASH")
        # AUTO can select flex-decoding, which rejects sparse short-query batches.
        self.kernel_backend = kernel_backend
        self.split_context_blocks = bool(split_context_blocks)

    def validate(self, *, head_dim, value_head_dim, dropout_p):
        if dropout_p:
            raise ValueError("FlexAttention does not support attention dropout")

    def _can_split_context_blocks(
        self,
        layout: AttentionLayout,
        *,
        is_causal: bool,
        sliding_window: int | None,
    ) -> bool:
        if not self.split_context_blocks or is_causal:
            return False
        blocks = layout.context_blocks
        if not isinstance(blocks, ContextBlocks) or blocks.num_context_rows <= 0:
            return False
        if layout.query_positions.device.type != "cuda":
            return False
        if not (1 <= blocks.block_size <= 32):
            return False
        resolved_window = layout._resolve_window(sliding_window)
        if resolved_window is not None and not (
            blocks.contiguous_block_positions and resolved_window >= blocks.block_size
        ):
            return False
        return True

    def _prepare_joint_mask(
        self, layout, *, batch_size, num_heads, is_causal, sliding_window
    ):
        qlen, klen = layout.query_positions.shape[1], layout.key_positions.shape[1]
        prepare = (
            create_block_mask if torch.compiler.is_compiling() else _compiled_block_mask
        )
        return prepare(
            layout.mask_mod(is_causal=is_causal, sliding_window=sliding_window),
            batch_size,
            layout.mask_heads(num_heads),
            qlen,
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
            blocks = layout.context_blocks
            resolved_window = layout._resolve_window(sliding_window)
            prepare = (
                create_block_mask
                if torch.compiler.is_compiling()
                else _compiled_block_mask
            )
            context_mask = prepare(
                blocks.context_only_mask_mod(
                    query_positions=layout.query_positions,
                    key_positions=layout.key_positions,
                    sliding_window=resolved_window,
                ),
                batch_size,
                None,
                qlen,
                blocks.num_context_rows,
                device=layout.query_positions.device,
                BLOCK_SIZE=(256, 128) if self.kernel_backend == "FLASH" else 128,
            )
            return (
                _SplitContextBlockMask(
                    context_mask=context_mask,
                    num_context_rows=blocks.num_context_rows,
                    block_size=blocks.block_size,
                    active_blocks=blocks.active_blocks,
                    full_layout=layout,
                    batch_size=batch_size,
                    num_heads=num_heads,
                    is_causal=is_causal,
                    sliding_window=sliding_window,
                ),
                active,
            )
        mask = self._prepare_joint_mask(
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
        if torch.compiler.is_compiling():
            if self.kernel_backend == "FLASH":
                _require_flash_cute()
            compute = flex_attention
        else:
            compute = _compiled_attention
        if isinstance(mask, _SplitContextBlockMask):
            if supports_block_merge(
                block_size=mask.block_size,
                head_dim=query.shape[-1],
                value_head_dim=value.shape[-1],
                device=query.device,
                dtype=query.dtype,
            ):
                num_ctx = mask.num_context_rows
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
                    block_size=mask.block_size,
                    active_blocks=mask.active_blocks,
                )
            mask = self._prepare_joint_mask(
                mask.full_layout,
                batch_size=mask.batch_size,
                num_heads=mask.num_heads,
                is_causal=mask.is_causal,
                sliding_window=mask.sliding_window,
            )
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
