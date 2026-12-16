"""Resolved target feature selection; no target-family configuration objects."""

from collections.abc import Mapping
from dataclasses import dataclass

from .._validation import positive_int
from .block import AnchoredBlockSpec

VALID_TARGET_HIDDEN_SOURCES = ("layer_output_mean", "post_next_hc_mix")
# SGLang's DeepSeek-V4 hook takes id k as the state entering layer k, so the final layer is a tap.
LAYER_INPUT_TARGETS = frozenset({"deepseek_v4", "deepseek_v41", "deepseek_v41_text"})


@dataclass(frozen=True, kw_only=True)
class FinalHiddenFeatureSpec:
    """Target final hidden states after its final normalization."""

    hidden_size: int  # Target model final hidden state width fed into the MTP module.

    def __post_init__(self):
        positive_int("target_features.hidden_size", self.hidden_size)

    def validate_target(self, target: Mapping) -> None:
        width = target.get("hidden_size")
        positive_int("target_config.hidden_size", width)
        if self.hidden_size != width:
            raise ValueError(
                "target_features.hidden_size must match target hidden_size"
            )


@dataclass(frozen=True, kw_only=True)
class TargetFeatureSpec:
    """Target intermediate feature tap contract.

    With ``hidden_source=None`` (standard Transformer targets), tap ``k`` is
    decoder layer ``k``'s output before the final norm, read as layer ``k+1``'s
    input, so the final layer ``L - 1`` cannot be captured — except for targets
    in ``LAYER_INPUT_TARGETS``, whose SGLang hook captures the state entering
    layer ``k`` so ``L - 1`` is a valid tap.

    With ``hidden_source`` set for multi-stream hyper-connection (HC) targets:
    - ``"layer_output_mean"``: mean across target HC streams after layer ``k``.
    - ``"post_next_hc_mix"``: mixed single stream from layer ``k + 1``'s HC mix
      (or the target's final ``hc_mixer`` for ``k = L - 1``).
    Both HC sources capture after layer ``k`` and therefore allow ``L - 1``.
    """

    hidden_size: int  # Target model hidden dimension (must match the target config).
    mask_token_id: int  # Token ID placed in unconditioned draft mask slots.
    target_layer_ids: tuple[int, ...]  # Target layer indices tapped for conditioning.
    hidden_source: str | None  # Optional named tap location for target hidden states.

    def __post_init__(self):
        positive_int("target_features.hidden_size", self.hidden_size)
        if type(self.mask_token_id) is not int or self.mask_token_id < 0:
            raise ValueError("mask_token_id must be a nonnegative integer")
        if type(self.target_layer_ids) is not tuple or not self.target_layer_ids:
            raise ValueError("target_layer_ids must be a nonempty tuple")
        if any(type(layer) is not int or layer < 0 for layer in self.target_layer_ids):
            raise ValueError("target_layer_ids must contain nonnegative integers")
        if any(
            a >= b for a, b in zip(self.target_layer_ids, self.target_layer_ids[1:])
        ):
            raise ValueError(
                "target_layer_ids must be strictly increasing, the capture order"
            )
        if (
            self.hidden_source is not None
            and self.hidden_source not in VALID_TARGET_HIDDEN_SOURCES
        ):
            raise ValueError(
                "target_features.hidden_source must be None or one of "
                f"{VALID_TARGET_HIDDEN_SOURCES}, got {self.hidden_source!r}"
            )

    def validate_target(self, target: Mapping) -> None:
        width = target.get("hidden_size")
        positive_int("target_config.hidden_size", width)
        if self.hidden_size != width:
            raise ValueError(
                "target_features.hidden_size must match target hidden_size"
            )
        count = target.get("num_hidden_layers")
        positive_int("target_config.num_hidden_layers", count)
        if any(layer >= count for layer in self.target_layer_ids):
            raise ValueError("target_layer_ids exceed target num_hidden_layers")
        if (
            self.hidden_source is None
            and count - 1 in self.target_layer_ids
            and target.get("model_type") not in LAYER_INPUT_TARGETS
        ):
            # no layer L reads it: SGLang drops the tap, HF returns the normed state
            raise ValueError("target_layer_ids cannot include the final target layer")

    def input_width(self) -> int:
        return len(self.target_layer_ids) * self.hidden_size

    @classmethod
    def absent_field_defaults(cls) -> Mapping[str, object]:
        return {"hidden_source": None}


def validate_anchored_inputs(block, target_features) -> None:
    if type(block) is not AnchoredBlockSpec:
        raise ValueError("block must be an AnchoredBlockSpec")
    if type(target_features) is not TargetFeatureSpec:
        raise ValueError("target_features must be a TargetFeatureSpec")
