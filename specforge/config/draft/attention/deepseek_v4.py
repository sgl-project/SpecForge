"""DeepSeek-V4 attention geometry: low-rank queries, one shared KV head, grouped output."""

from dataclasses import dataclass
from typing import ClassVar

from .._validation import boolean, finite_number, positive_int
from .base import AttentionSpec


@dataclass(frozen=True, kw_only=True)
class DeepseekV4AttentionSpec(AttentionSpec):
    """Every query head reads one KV head as key and value; RoPE covers each head's last dims."""

    type: ClassVar[str] = "deepseek_v4"

    def capabilities(self) -> frozenset[str]:
        flags = {"target_context_kv"}
        if self.is_causal:
            flags.add("causal")
        return frozenset(flags)

    num_attention_heads: int  # Total number of query heads sharing the single KV head (divisible by o_groups).
    head_dim: int  # Per-head width shared by queries and the single key/value head.
    qk_rope_head_dim: int  # Even width of the trailing rotary slice on each head.
    q_lora_rank: int  # Low-rank query bottleneck width between q_a_proj and q_b_proj.
    o_groups: int  # Number of block-diagonal head groups in the grouped output projection o_a_proj.
    o_lora_rank: int  # Per-group low-rank width produced by o_a_proj before o_b_proj.
    # DeepSeek-V4 normalizes each query head without a weight; V4.1 does not.
    q_head_norm: bool
    is_causal: bool  # Apply a causal mask across positions.
    sliding_window: int | None  # Optional per-token sliding-window attention width.
    attention_dropout: float  # Attention dropout probability in [0, 1) for training.

    def __post_init__(self):
        super().__post_init__()
        for name in (
            "num_attention_heads",
            "head_dim",
            "qk_rope_head_dim",
            "q_lora_rank",
            "o_groups",
            "o_lora_rank",
        ):
            positive_int(name, getattr(self, name))
        if self.qk_rope_head_dim % 2 or self.qk_rope_head_dim > self.head_dim:
            raise ValueError("qk_rope_head_dim must be even and at most head_dim")
        if self.num_attention_heads % self.o_groups:
            raise ValueError("num_attention_heads must be divisible by o_groups")
        for name in ("q_head_norm", "is_causal"):
            boolean(name, getattr(self, name))
        if self.sliding_window is not None:
            positive_int("sliding_window", self.sliding_window)
        finite_number("attention_dropout", self.attention_dropout)
        if not 0 <= self.attention_dropout < 1:
            raise ValueError("attention_dropout must be in [0, 1)")

    @property
    def rotary_input_dim(self) -> int:
        return self.qk_rope_head_dim
