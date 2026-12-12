"""Mixture-of-experts feed-forward structure, serialized as mlp_configs."""

from dataclasses import dataclass
from typing import ClassVar

from .._validation import boolean, nonempty_string, positive_int, positive_number
from .base import FFNSpec
from .dense import SUPPORTED_ACTIVATIONS

ROUTER_SCORINGS = frozenset({"softmax", "sigmoid", "sqrtsoftplus"})
EXPERT_ACTIVATIONS = SUPPORTED_ACTIVATIONS | {"relu2"}


@dataclass(frozen=True, kw_only=True)
class MoERouterSpec:
    """Top-k routing on `scoring` affinities; `expert_bias` shifts selection only."""

    scoring: str  # Router affinity function over expert logits (softmax, sigmoid, or sqrtsoftplus).
    normalize_top_k: bool  # Renormalize selected top-k expert weights to sum to 1 before route_scale.
    route_scale: float  # Positive multiplier applied to the selected expert weights.
    expert_bias: bool  # Maintain an FP32 per-expert bias buffer that shifts top-k selection without scaling weights.

    def __post_init__(self):
        nonempty_string("scoring", self.scoring)
        if self.scoring not in ROUTER_SCORINGS:
            raise ValueError(
                f"unsupported router scoring {self.scoring!r}; "
                f"supported: {sorted(ROUTER_SCORINGS)}"
            )
        boolean("normalize_top_k", self.normalize_top_k)
        positive_number("route_scale", self.route_scale)
        boolean("expert_bias", self.expert_bias)


@dataclass(frozen=True, kw_only=True)
class MoEExpertSpec:
    """One expert FFN; `gated` selects `act(gate) * up`, else `act(up)`."""

    intermediate_size: int  # Per-expert intermediate FFN width.
    hidden_act: str  # Expert activation function (silu, swish, gelu, gelu_pytorch_tanh, relu, or relu2).
    gated: bool  # Use gated MLP structure act(gate) * up when true, or plain act(up) when false.
    swiglu_limit: float | None  # Optional SwiGLU clamp limit on gate and up outputs.

    def __post_init__(self):
        positive_int("intermediate_size", self.intermediate_size)
        nonempty_string("hidden_act", self.hidden_act)
        if self.hidden_act not in EXPERT_ACTIVATIONS:
            raise ValueError(
                f"unsupported expert hidden_act {self.hidden_act!r}; "
                f"supported: {sorted(EXPERT_ACTIVATIONS)}"
            )
        boolean("gated", self.gated)
        if self.swiglu_limit is not None:
            positive_number("swiglu_limit", self.swiglu_limit)
            if not (self.gated and self.hidden_act in ("silu", "swish")):
                raise ValueError(
                    "swiglu_limit requires a SwiGLU expert: gated with silu"
                )

    @classmethod
    def absent_field_defaults(cls):
        """Fields that artifacts written before they existed do not carry."""
        return {"swiglu_limit": None}


@dataclass(frozen=True, kw_only=True)
class MoEFFNSpec(FFNSpec):
    """Top-k routed experts plus an optional shared expert."""

    type: ClassVar[str] = "moe"

    num_experts: int  # Total number of routed experts in the layer.
    num_experts_per_tok: int  # Number of routed experts activated per token (top-k).
    experts: MoEExpertSpec  # Per-expert FFN spec shared across all routed experts.
    shared_expert: MoEExpertSpec | None  # Optional always-active shared expert FFN.
    shared_expert_gate: bool  # Gate shared expert output with a per-token sigmoid.
    router: MoERouterSpec  # Top-k router scoring, normalization, scaling, and expert-bias settings.

    def __post_init__(self):
        positive_int("num_experts", self.num_experts)
        positive_int("num_experts_per_tok", self.num_experts_per_tok)
        if self.num_experts_per_tok > self.num_experts:
            raise ValueError(
                f"num_experts_per_tok {self.num_experts_per_tok} exceeds "
                f"num_experts {self.num_experts}"
            )
        if not isinstance(self.experts, MoEExpertSpec):
            raise TypeError("experts must be MoEExpertSpec")
        if not self.experts.gated:
            raise ValueError("routed experts support gated FFNs only")
        if self.shared_expert is not None and not isinstance(
            self.shared_expert, MoEExpertSpec
        ):
            raise TypeError("shared_expert must be MoEExpertSpec or None")
        boolean("shared_expert_gate", self.shared_expert_gate)
        if self.shared_expert_gate and self.shared_expert is None:
            raise ValueError("shared_expert_gate requires a shared expert")
        if not isinstance(self.router, MoERouterSpec):
            raise TypeError("router must be MoERouterSpec")
        if self.num_experts_per_tok == 1 and self.router.normalize_top_k:
            raise ValueError(
                "normalize_top_k requires num_experts_per_tok > 1: "
                "a single weight normalizes to 1"
            )
