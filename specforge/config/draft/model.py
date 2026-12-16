"""The immutable effective draft structure; HF and artifact metadata live outside."""

from collections.abc import Mapping
from dataclasses import dataclass

from ._validation import boolean, finite_number, positive_int
from .architecture import ArchitectureSpec
from .attention import AttentionSpec
from .conv import ConvSpec
from .immutable import FrozenMap
from .layer import LayerSpec
from .logits import TargetLogitSpec
from .mlp import FFNSpec
from .norm import NormSpec
from .residual import ResidualSpec
from .rope import RopeSpec
from .validate import validate


@dataclass(frozen=True, kw_only=True)
class DraftConfig:
    architecture: str  # Registered draft architecture name selecting spec_config.
    hidden_size: int  # Draft decoder hidden width.
    vocab_size: int  # Full target model vocabulary size.
    draft_vocab_size: int  # Output head vocabulary size (equals vocab_size for full-vocab drafts, smaller for pruned EAGLE3).
    max_position_embeddings: int  # Maximum sequence position in draft rotary tables.
    initializer_range: float  # Standard deviation for initializing new draft weights.
    tie_word_embeddings: bool  # Share weights between input token embeddings and the output language-model head.
    attention_configs: FrozenMap[AttentionSpec]  # Named attention component specs.
    mlp_configs: FrozenMap[FFNSpec]  # Named dense FFN or MoE component definitions.
    conv_configs: FrozenMap[ConvSpec]  # Named sublayer convolution component specs.
    layer_configs: FrozenMap[LayerSpec]  # Named decoder layer blueprint definitions.
    layer_types: tuple[str, ...]  # Per-layer blueprint names referencing layer_configs.
    norm_config: NormSpec  # Model-wide normalization component used for layer norms and final norm.
    residual_config: ResidualSpec  # Residual stream layout across decoder sublayers (standard, mhc, or gated_hc).
    rope_parameters: RopeSpec  # Default rotary position embedding configuration for attention layers.
    spec_config: ArchitectureSpec  # Architecture-specific protocol, target feature taps, and prediction head settings.
    target_bindings: tuple[str, ...]  # Target weight names bound into the draft model.
    target_logit_transform: TargetLogitSpec | None  # Target logit scaling transform.

    def __post_init__(self):
        for name in (
            "hidden_size",
            "vocab_size",
            "draft_vocab_size",
            "max_position_embeddings",
        ):
            positive_int(name, getattr(self, name))
        finite_number("initializer_range", self.initializer_range)
        if self.initializer_range < 0:
            raise ValueError("initializer_range must be nonnegative")
        boolean("tie_word_embeddings", self.tie_word_embeddings)
        for name in (
            "attention_configs",
            "mlp_configs",
            "conv_configs",
            "layer_configs",
        ):
            values = getattr(self, name)
            if not isinstance(values, Mapping):
                raise ValueError(f"{name} must be a mapping")
            object.__setattr__(self, name, FrozenMap(values))
        for name, schema in (
            ("norm_config", NormSpec),
            ("residual_config", ResidualSpec),
            ("rope_parameters", RopeSpec),
            ("spec_config", ArchitectureSpec),
        ):
            if not isinstance(getattr(self, name), schema):
                raise ValueError(f"{name} must be a {schema.__name__}")
        if type(self.target_bindings) is not tuple or any(
            type(name) is not str or name not in {"embed_tokens", "lm_head"}
            for name in self.target_bindings
        ):
            raise ValueError(
                "target_bindings must be a tuple containing only embed_tokens and lm_head"
            )
        if len(set(self.target_bindings)) != len(self.target_bindings):
            raise ValueError("target_bindings must not contain duplicates")
        object.__setattr__(self, "target_bindings", tuple(sorted(self.target_bindings)))
        validate(self)
        try:
            hash(self)
        except TypeError as exc:
            raise ValueError(
                "draft configuration nodes must be immutable and hashable"
            ) from exc

    @property
    def num_hidden_layers(self) -> int:
        return len(self.layer_types)
