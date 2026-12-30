"""Projection-independent runtime attention execution."""

from functools import lru_cache

import torch
from transformers.utils import logging

from ..masks import PaddingMask
from .ascend import AscendAttentionBackend, _use_ascendc
from .base import (
    AttentionBackend,
    AttentionPreparationScope,
    AttentionResult,
    PreparedAttention,
)
from .dense import EagerAttentionBackend, SDPAAttentionBackend
from .eager import eager_attention
from .flash import FlashAttentionBackend
from .flex import FlexAttentionBackend
from .usp import (
    LocalSequenceExecutor,
    SequenceAttentionExecutor,
    UnimplementedRingExecutor,
    USPAttentionBackend,
)

logger = logging.get_logger(__name__)


def auto_backend_for_device(device):
    """Only Ascend needs the runtime block layout to finish selection."""
    if device.type == "cuda" and torch.version.hip is None:
        return "flex_attention"
    return "auto" if device.type == "npu" else "sdpa"


@lru_cache(maxsize=16)
def _supported_device(device, *, a3_only=False):
    # Only auto selection uses the hardware validated for these thresholds.
    name = torch.npu.get_device_name(device)
    return name.startswith(("Ascend910_93", "Ascend910C")) or (
        not a3_only and name.startswith("Ascend950DT")
    )


class _AutoAttentionBackend(AttentionBackend):
    """Defer selection until the layout is on its execution device."""

    def __init__(self, *, allow_ascend=True):
        self.allow_ascend = allow_ascend

    def prepare(self, layout, *, batch_size, num_heads, is_causal, sliding_window):
        device = layout.query_positions.device
        name = auto_backend_for_device(device)
        if name == "auto":
            blocks = layout.context_blocks
            dense_a3 = (
                self.allow_ascend
                and not is_causal
                and sliding_window is None
                and _supported_device(device, a3_only=True)
            )
            ascendc = (
                self.allow_ascend
                and _use_ascendc(blocks, num_heads, batch_size, dense_a3=dense_a3)
                and _supported_device(device)
            )
            name = "ascend" if ascendc else "sdpa"
        elif name == "flex_attention" and (
            layout.active_queries is None
            or not layout.query_positions.size(1)
            or not layout.key_positions.size(1)
        ):
            name = "sdpa"
        backend = _BACKENDS[name]
        mask, active = backend.prepare(
            layout,
            batch_size=batch_size,
            num_heads=num_heads,
            is_causal=is_causal,
            sliding_window=sliding_window,
        )
        logger.info_once("Attention auto selected %s", name)
        # Save the choice per layout. A single model may prepare several
        # different shapes before any layer executes its attention.
        return (backend, mask), active

    def attend(self, query, key, value, *, mask, **options):
        backend, prepared = mask
        return backend.attend(query, key, value, mask=prepared, **options)


_AUTO_NO_ASCEND = _AutoAttentionBackend(allow_ascend=False)
_BACKENDS = {
    "eager": EagerAttentionBackend(),
    "sdpa": SDPAAttentionBackend(),
    "ascend": AscendAttentionBackend(),
    "auto": _AutoAttentionBackend(),
    "flex_attention": FlexAttentionBackend(),
    "flex_flash": FlexAttentionBackend(kernel_backend="FLASH"),
    "fa": FlashAttentionBackend(),
}


def resolve_attention_backend(
    backend: str | AttentionBackend, *, config=None
) -> AttentionBackend:
    if config is not None and (backend == "auto" or backend is _BACKENDS["auto"]):
        if config.attention_dropout:
            logger.info_once("Attention auto selected %s", "sdpa")
            return _BACKENDS["sdpa"]
        # Separate QK/V widths (MLA) and other head sizes can still use Flex.
        if getattr(config, "head_dim", None) not in (64, 128):
            return _AUTO_NO_ASCEND
    if isinstance(backend, AttentionBackend):
        return backend
    if backend == "usp":
        raise NotImplementedError(
            "USP canonical attention requires an explicit USPAttentionBackend "
            "constructed with sequence_parallel groups"
        )
    if not isinstance(backend, str) or backend not in _BACKENDS:
        raise ValueError(f"unsupported attention backend {backend!r}")
    return _BACKENDS[backend]


__all__ = [
    "AttentionBackend",
    "AttentionPreparationScope",
    "AttentionResult",
    "PreparedAttention",
    "EagerAttentionBackend",
    "SDPAAttentionBackend",
    "AscendAttentionBackend",
    "FlexAttentionBackend",
    "FlashAttentionBackend",
    "LocalSequenceExecutor",
    "SequenceAttentionExecutor",
    "UnimplementedRingExecutor",
    "USPAttentionBackend",
    "PaddingMask",
    "resolve_attention_backend",
    "eager_attention",
]
