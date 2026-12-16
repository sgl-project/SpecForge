"""References composing an ordinary decoder layer, with no type dispatch."""

from dataclasses import dataclass
from types import MappingProxyType

from ._validation import nonempty_string, positive_number


@dataclass(frozen=True, kw_only=True)
class LayerSpec:
    attention: str  # Attention entry name in attention_configs used by this layer.
    mlp: str  # Name of the FFN or MoE entry in mlp_configs used by this layer.
    sublayer_conv: str | None = None  # Optional conv_configs entry name (DFlash2).
    mlp_output_clip: float | None = None  # Optional symmetric magnitude cap on MLP.

    def __post_init__(self):
        nonempty_string("attention", self.attention)
        nonempty_string("mlp", self.mlp)
        if self.sublayer_conv is not None:
            nonempty_string("sublayer_conv", self.sublayer_conv)
        if self.mlp_output_clip is not None:
            positive_number("mlp_output_clip", self.mlp_output_clip)

    @classmethod
    def absent_field_defaults(cls) -> dict:
        return {"mlp_output_clip": None}


KIND_BY_REFERENCE_FIELD = MappingProxyType(
    {"attention": "attention", "mlp": "mlp", "sublayer_conv": "conv"}
)
