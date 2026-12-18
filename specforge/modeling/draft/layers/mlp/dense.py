"""Unfused gated dense FFN, constructed from its node and input width."""

from torch import Tensor, nn
from transformers.activations import ACT2FN

from specforge.config.draft._validation import positive_int
from specforge.config.draft.mlp import DenseFFNSpec

from ..registry import register_component_builder


class DenseFFN(nn.Module):
    def __init__(
        self, config: DenseFFNSpec, *, hidden_size: int, device=None, dtype=None
    ):
        super().__init__()
        if type(config) is not DenseFFNSpec:
            raise TypeError("DenseFFN requires DenseFFNSpec")
        positive_int("hidden_size", hidden_size)
        self.config = config
        self.liger_swiglu = None
        self._fp8_projections = None
        self.act_fn = ACT2FN[config.hidden_act]
        self.gate_proj = nn.Linear(
            hidden_size,
            config.intermediate_size,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.up_proj = nn.Linear(
            hidden_size,
            config.intermediate_size,
            bias=False,
            device=device,
            dtype=dtype,
        )
        self.down_proj = nn.Linear(
            config.intermediate_size,
            hidden_size,
            bias=False,
            device=device,
            dtype=dtype,
        )

    def forward(self, hidden: Tensor) -> Tensor:
        if self._fp8_projections is not None:
            from ..fp8_triton import (
                delayed_fp8_linear,
                delayed_fp8_multi_linear,
                fused_swiglu_down_fp8,
            )

            gate_up_projections, down_projection = self._fp8_projections
            gate, up = delayed_fp8_multi_linear(
                hidden, (self.gate_proj, self.up_proj), gate_up_projections
            )
            if self.config.hidden_act in ("silu", "swish"):
                return fused_swiglu_down_fp8(gate, up, self.down_proj, down_projection)
            return delayed_fp8_linear(
                self.act_fn(gate) * up, self.down_proj, down_projection
            )
        gate, up = self.gate_proj(hidden), self.up_proj(hidden)
        activated = (
            self.liger_swiglu(gate, up)
            if self.liger_swiglu is not None
            else self.act_fn(gate) * up
        )
        return self.down_proj(activated)


register_component_builder("mlp", DenseFFNSpec, DenseFFN)
