"""EAGLE3 auxiliary fusion, output normalization, and optional retrieval head."""

from collections.abc import Mapping
from dataclasses import dataclass

from .._validation import boolean, positive_int
from .base import ArchitectureSpec
from .eagle_fusion import (
    AuxiliaryFeatureSpec,
    attention_input_width,
    validate_auxiliary_fusion,
)


@dataclass(frozen=True, kw_only=True)
class RetrievalHeadSpec:
    """Low-rank candidate retrieval head for full-vocabulary serving.

    With ``learned=False`` (stage 1), SGLang serving export computes truncated-SVD
    factors from ``lm_head.weight``. With ``learned=True`` (stage 2), the draft
    model materializes trainable ``efficient_lm_head_down_proj`` and
    ``efficient_lm_head`` factors initialized from SVD when absent and preserved
    verbatim on serving export.
    """

    rank: int
    num_candidates: int
    learned: bool

    def __post_init__(self):
        positive_int("rank", self.rank)
        positive_int("num_candidates", self.num_candidates)
        boolean("learned", self.learned)


@dataclass(frozen=True, kw_only=True)
class Eagle3Spec(ArchitectureSpec):
    target_features: AuxiliaryFeatureSpec
    normalize_features: bool
    norm_output: bool
    attention_fusion: bool
    post_mlp_norm: bool
    retrieval_head: RetrievalHeadSpec | None

    def __post_init__(self):
        if type(self.target_features) is not AuxiliaryFeatureSpec:
            raise ValueError("target_features must be an AuxiliaryFeatureSpec")
        boolean("normalize_features", self.normalize_features)
        boolean("norm_output", self.norm_output)
        boolean("attention_fusion", self.attention_fusion)
        boolean("post_mlp_norm", self.post_mlp_norm)
        if self.norm_output and self.post_mlp_norm:
            raise ValueError("post_mlp_norm requires norm_output=False")
        if (
            self.retrieval_head is not None
            and type(self.retrieval_head) is not RetrievalHeadSpec
        ):
            raise ValueError("retrieval_head must be a RetrievalHeadSpec")

    @classmethod
    def absent_field_defaults(cls) -> Mapping[str, object]:
        return {
            "attention_fusion": False,
            "post_mlp_norm": False,
            "retrieval_head": None,
        }

    @classmethod
    def fill_absent_fields(cls, spec: Mapping) -> dict:
        updated = super().fill_absent_fields(spec)
        head = updated.get("retrieval_head")
        if isinstance(head, Mapping) and "learned" not in head:
            updated["retrieval_head"] = {**head, "learned": False}
        return updated

    def validate_target(self, target: Mapping) -> None:
        self.target_features.validate_target(target)

    @property
    def protocol(self) -> None:
        # Expansion depth is a runtime setting; vocabulary mappings are tensors
        # in the checkpoint, not a second copy of the vocabulary in this node.
        return None

    def attention_input_width(self, hidden_size: int, layer_index: int) -> int:
        width = attention_input_width(hidden_size, layer_index)
        if layer_index != 0:
            raise ValueError("EAGLE3 has exactly one decoder layer")
        return hidden_size if self.attention_fusion else width


def validate_eagle3(config) -> None:
    if config.num_hidden_layers != 1:
        raise ValueError("EAGLE3 requires exactly one decoder layer")
    validate_auxiliary_fusion(config)
    layer = config.layer_configs[config.layer_types[0]]
    if "projected_kv" not in config.attention_configs[layer.attention].capabilities():
        raise ValueError("EAGLE3 requires projected_kv attention support")
    head = config.spec_config.retrieval_head
    if head is not None:
        if config.draft_vocab_size != config.vocab_size:
            raise ValueError("retrieval_head requires the full vocabulary")
        if (
            head.rank > min(config.hidden_size, config.vocab_size)
            or head.num_candidates > config.vocab_size
        ):
            raise ValueError("retrieval head dimensions exceed the dense head")
        if head.learned and not 4 <= head.num_candidates < config.vocab_size:
            raise ValueError(
                "learned retrieval_head requires 4 <= num_candidates < vocab_size"
            )
