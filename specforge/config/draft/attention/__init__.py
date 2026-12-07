"""Attention structure; runtime backends and model dimensions live elsewhere."""

from .base import AttentionSpec
from .deepseek_v4 import DeepseekV4AttentionSpec
from .gqa import GQASpec, MHASpec
from .mla import MLASpec

__all__ = [
    "AttentionSpec",
    "DeepseekV4AttentionSpec",
    "GQASpec",
    "MHASpec",
    "MLASpec",
]
