"""Fused routed experts via F.grouped_mm and the shared expert FFN."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import initialization as init
from transformers.activations import ACT2FN

from specforge.config.draft._validation import positive_int
from specforge.config.draft.mlp import MoEExpertSpec


def clamp_swiglu(
    gate: Tensor, up: Tensor, limit: float | None
) -> tuple[Tensor, Tensor]:
    """`swiglu_limit`: gate capped at `limit`, up clamped to [-limit, limit]; None is unclamped."""
    if limit is None:
        return gate, up
    return gate.clamp(max=limit), up.clamp(min=-limit, max=limit)


def grouped_mm_experts(
    x_sorted: Tensor,
    w_sorted: Tensor,
    offsets: Tensor,
    *,
    gate_up_proj: Tensor,
    down_proj: Tensor,
    act_fn,
    swiglu_limit: float | None = None,
) -> Tensor:
    """Run fused gated experts on expert-sorted tokens [S, H] with int32 `offsets` [E]."""
    gate_up = F.grouped_mm(x_sorted, gate_up_proj.transpose(-1, -2), offs=offsets)
    gate, up = clamp_swiglu(*gate_up.chunk(2, dim=-1), swiglu_limit)
    # weight before down GEMM so autograd does not retain [S, H]
    hidden = (act_fn(gate) * up * w_sorted).to(gate_up.dtype)
    return F.grouped_mm(hidden, down_proj.transpose(-1, -2), offs=offsets)


class RoutedExperts(nn.Module):
    """Gated experts fused as `gate_up_proj` [E, 2I, H] and `down_proj` [E, H, I]."""

    def __init__(
        self,
        config: MoEExpertSpec,
        *,
        num_experts: int,
        hidden_size: int,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if type(config) is not MoEExpertSpec:
            raise TypeError("RoutedExperts requires MoEExpertSpec")
        positive_int("num_experts", num_experts)
        positive_int("hidden_size", hidden_size)
        self.config = config
        self.num_experts = num_experts
        self.act_fn = ACT2FN[config.hidden_act]
        intermediate_size = config.intermediate_size
        self.gate_up_proj = nn.Parameter(
            torch.empty(
                num_experts,
                2 * intermediate_size,
                hidden_size,
                device=device,
                dtype=dtype,
            )
        )
        self.down_proj = nn.Parameter(
            torch.empty(
                num_experts, hidden_size, intermediate_size, device=device, dtype=dtype
            )
        )
        self.reset_draft_parameters(initializer_range=0.02)

    def reset_draft_parameters(self, *, initializer_range: float) -> None:
        init.normal_(self.gate_up_proj, mean=0.0, std=initializer_range)
        init.normal_(self.down_proj, mean=0.0, std=initializer_range)

    def validate_export_state(self, state) -> None:
        expected = {
            "gate_up_proj": tuple(self.gate_up_proj.shape),
            "down_proj": tuple(self.down_proj.shape),
        }
        shapes = {name: tuple(tensor.shape) for name, tensor in state.items()}
        if shapes != expected:
            raise ValueError(f"expert state {shapes} must be {expected}")

    def forward(self, x: Tensor, indices: Tensor, weights: Tensor) -> Tensor:
        """`x` [T, H], `indices` and `weights` [T, K] -> fp32 [T, H] summed over k."""
        num_tokens, top_k = indices.shape
        expert_ids, order = torch.sort(indices.reshape(-1), stable=True)
        # searchsorted avoids host sync (bincount) and non-deterministic atomics (scatter_add_)
        boundaries = torch.arange(
            1, self.num_experts + 1, device=expert_ids.device, dtype=expert_ids.dtype
        )
        offsets = torch.searchsorted(expert_ids, boundaries, side="left").to(
            torch.int32
        )
        x_sorted = x[order // top_k]
        w_sorted = weights.reshape(-1)[order, None]
        out = grouped_mm_experts(
            x_sorted,
            w_sorted,
            offsets,
            gate_up_proj=self.gate_up_proj,
            down_proj=self.down_proj,
            act_fn=self.act_fn,
            swiglu_limit=self.config.swiglu_limit,
        )
        # index_copy_ is deterministic where index_add_ is not
        out = torch.empty_like(out).index_copy_(0, order, out)
        # explicit width lets 0-token inputs through
        return out.view(num_tokens, top_k, x.shape[-1]).sum(dim=1, dtype=torch.float32)

    @torch.no_grad()
    def probe(self) -> None:
        """Exercise `F.grouped_mm` once at startup so unsupported widths fail early."""
        x = self.gate_up_proj.new_zeros(16, self.gate_up_proj.shape[-1])
        indices = torch.zeros(16, 1, dtype=torch.long, device=x.device)
        weights = torch.ones(16, 1, dtype=torch.float32, device=x.device)
        self(x, indices, weights)


class SharedExpert(nn.Module):
    """Always-on FFN added to routed output; gated (`act(gate) * up`) or `act(up)`."""

    def __init__(
        self,
        config: MoEExpertSpec,
        *,
        hidden_size: int,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if type(config) is not MoEExpertSpec:
            raise TypeError("SharedExpert requires MoEExpertSpec")
        positive_int("hidden_size", hidden_size)
        self.config = config
        self.liger_swiglu = None
        self.act_fn = ACT2FN[config.hidden_act]
        width = config.intermediate_size
        self.gate_proj = (
            nn.Linear(hidden_size, width, bias=False, device=device, dtype=dtype)
            if config.gated
            else None
        )
        self.up_proj = nn.Linear(
            hidden_size, width, bias=False, device=device, dtype=dtype
        )
        self.down_proj = nn.Linear(
            width, hidden_size, bias=False, device=device, dtype=dtype
        )

    def forward(self, x: Tensor) -> Tensor:
        up = self.up_proj(x)
        if self.gate_proj is None:
            return self.down_proj(self.act_fn(up))
        gate, up = clamp_swiglu(self.gate_proj(x), up, self.config.swiglu_limit)
        activated = (
            self.liger_swiglu(gate, up)
            if self.liger_swiglu is not None
            else self.act_fn(gate) * up
        )
        return self.down_proj(activated)
