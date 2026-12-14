"""Top-k MoE router with optional fp32 expert_bias."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import initialization as init

from specforge.config.draft._validation import positive_int
from specforge.config.draft.mlp import MoERouterSpec


class _SqrtSoftplus(torch.autograd.Function):
    """`sqrt(softplus(x))`, with a finite gradient where fp32 softplus underflows to 0."""

    @staticmethod
    def forward(ctx, logits: Tensor) -> Tensor:
        scores = F.softplus(logits).sqrt()
        ctx.save_for_backward(logits, scores)
        return scores

    @staticmethod
    def backward(ctx, grad_output: Tensor) -> Tensor:
        logits, scores = ctx.saved_tensors
        # sigmoid(x) / (2 * scores) is 0 / 0 there; below -20 it is 0.5 * exp(x / 2) in fp32
        derivative = torch.where(
            logits < -20.0,
            0.5 * torch.exp(0.5 * logits.clamp(max=-20.0)),
            torch.sigmoid(logits) / (2.0 * scores.clamp_min(1e-20)),
        )
        return grad_output * derivative


class TopKRouter(nn.Module):
    """Linear gate with biased top-k selection over `scoring` affinities."""

    # Excluded from checkpoint dtype inference in loading.py.
    fixed_dtype_buffers: tuple[str, ...] = ("expert_bias",)

    def __init__(
        self,
        config: MoERouterSpec,
        *,
        num_experts: int,
        hidden_size: int,
        top_k: int,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if type(config) is not MoERouterSpec:
            raise TypeError("TopKRouter requires MoERouterSpec")
        positive_int("num_experts", num_experts)
        positive_int("hidden_size", hidden_size)
        positive_int("top_k", top_k)
        self.config = config
        self.num_experts = num_experts
        self.top_k = top_k
        self.weight = nn.Parameter(
            torch.empty(num_experts, hidden_size, device=device, dtype=dtype)
        )
        # fp32 persistent: serving must apply the same bias
        self.register_buffer(
            "expert_bias",
            (
                torch.zeros(num_experts, dtype=torch.float32, device=device)
                if config.expert_bias
                else None
            ),
        )
        self.reset_draft_parameters(initializer_range=0.02)

    def _apply(self, fn, recurse=True):
        # keep fp32 bias values across model.to(bf16/fp16) casts
        old = self.expert_bias
        super()._apply(fn, recurse)
        new = self.expert_bias
        if old is not None and new.dtype != torch.float32:
            self.expert_bias = new.float() if old.is_meta else old.to(new.device)
        return self

    def reset_draft_parameters(self, *, initializer_range: float) -> None:
        if self.expert_bias is not None:
            init.zeros_(self.expert_bias)
        init.normal_(self.weight, mean=0.0, std=initializer_range)

    def _check_bias(self, bias: Tensor) -> None:
        if bias.dtype != torch.float32 or tuple(bias.shape) != (self.num_experts,):
            raise ValueError("expert_bias must be fp32 with one entry per expert")

    def validate_draft_state(self) -> None:
        if self.config.expert_bias != (self.expert_bias is not None):
            raise ValueError("expert_bias buffer disagrees with the router node")
        if self.expert_bias is not None:
            self._check_bias(self.expert_bias)

    def validate_export_state(self, state) -> None:
        expected = {name for name, _ in self.named_parameters()}
        if self.config.expert_bias:
            expected.add("expert_bias")
        if set(state) != expected:
            raise ValueError(f"router state {sorted(state)} must be {sorted(expected)}")
        if self.config.expert_bias:
            self._check_bias(state["expert_bias"])

    @torch.no_grad()
    def update_expert_bias(self, tokens_per_expert: Tensor, *, rate: float) -> None:
        """Shift fp32 expert_bias toward under-loaded experts with a zero-mean sign step."""
        if self.expert_bias is None or rate == 0:
            return
        load = tokens_per_expert.to(self.expert_bias.device, torch.float32)
        delta = rate * torch.sign(load.mean() - load)
        self.expert_bias += delta - delta.mean()

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """`x` [T, H] -> fp32 scores [T, E], indices [T, K], fp32 weights [T, K]."""
        logits = F.linear(x, self.weight).float()
        if self.config.scoring == "softmax":
            scores = logits.softmax(dim=-1)
        elif self.config.scoring == "sigmoid":
            scores = torch.sigmoid(logits)
        elif self.config.scoring == "sqrtsoftplus":  # DeepSeek-V4
            scores = _SqrtSoftplus.apply(logits)
        else:
            raise ValueError(f"unsupported router scoring {self.config.scoring!r}")
        # bias shifts selection only; weights use unshifted scores
        choice = scores if self.expert_bias is None else scores + self.expert_bias
        indices = choice.topk(self.top_k, dim=-1).indices
        weights = scores.gather(-1, indices)
        if self.config.normalize_top_k:
            # guards zero top-k sum under sigmoid and sqrtsoftplus
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        return scores, indices, weights * self.config.route_scale
