"""Gated low-rank hyper-connections (Qwen4): per-branch RMSNorm, gated mix and inject."""

from collections.abc import Callable
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import initialization as init

from specforge.config.draft._validation import positive_int
from specforge.config.draft.residual import GatedHCResidualSpec

from ..registry import register_component_builder
from .base import ResidualConnection, ResidualStreams


class _GroupedRMSNorm(nn.Module):
    """Per-branch RMSNorm over [..., N, H] with optional per-branch weights and (1 + w) offset."""

    def __init__(
        self,
        *,
        num_streams: int,
        hidden_size: int,
        eps: float,
        per_branch: bool,
        weight_offset: int,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.num_streams = num_streams
        self.hidden_size = hidden_size
        self.eps = eps
        self.per_branch = per_branch
        self.weight_offset = weight_offset
        width = num_streams * hidden_size if per_branch else hidden_size
        self.weight = nn.Parameter(torch.empty(width, device=device, dtype=dtype))
        self._reset()

    def _reset(self) -> None:
        if self.weight_offset:
            init.zeros_(self.weight)
        else:
            init.ones_(self.weight)

    def reset_draft_parameters(self, *, initializer_range: float) -> None:
        self._reset()

    def forward(self, streams: Tensor) -> Tensor:
        wide = streams.float()
        normed = wide * torch.rsqrt(wide.square().mean(dim=-1, keepdim=True) + self.eps)
        if self.weight_offset:
            scale = 1.0 + self.weight.float()
            if self.per_branch:
                scale = scale.view(self.num_streams, self.hidden_size)
            return (normed * scale).to(streams.dtype)
        weight = (
            self.weight.view(self.num_streams, self.hidden_size)
            if self.per_branch
            else self.weight
        )
        return weight * normed.to(streams.dtype)


class _GatedHCMixMixin(nn.Module):
    def _init_mix(
        self,
        config: GatedHCResidualSpec,
        *,
        hidden_size: int,
        device=None,
        dtype=None,
    ) -> None:
        self.config = config
        self.num_streams = config.num_streams
        self.hidden_size = hidden_size
        width = config.num_streams * hidden_size
        options = dict(device=device, dtype=dtype)
        self.hc_norm = _GroupedRMSNorm(
            num_streams=config.num_streams,
            hidden_size=hidden_size,
            eps=config.rms_eps,
            per_branch=config.per_branch_norm,
            weight_offset=config.weight_offset,
            **options,
        )
        self.input_mix_weight_down = nn.Linear(
            width, config.lowrank, bias=False, **options
        )
        self.input_mix_weight_up = nn.Linear(
            config.lowrank, width, bias=False, **options
        )

    def _mix(self, streams: Tensor) -> tuple[Tensor, Tensor]:
        normed = self.hc_norm(streams)
        normed_flat = normed.flatten(-2)
        gate = torch.sigmoid(
            self.input_mix_weight_up(
                F.silu(self.input_mix_weight_down(normed_flat) / self.num_streams)
            )
        ).unflatten(-1, (self.num_streams, self.hidden_size))
        return (gate * normed).mean(dim=-2), normed_flat


class GatedHCMixer(_GatedHCMixMixin):
    """Final hyper-connection mixer reducing [B, L, N, H] to [B, L, H]."""

    def __init__(
        self,
        config: GatedHCResidualSpec,
        *,
        hidden_size: int,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self._init_mix(config, hidden_size=hidden_size, device=device, dtype=dtype)

    def forward(self, streams: Tensor) -> Tensor:
        mixed, _ = self._mix(streams)
        return mixed


class GatedHCConnection(_GatedHCMixMixin, ResidualConnection):
    """Gated low-rank stream mixing before a sublayer and sigmoid injection after it."""

    def __init__(
        self,
        config: GatedHCResidualSpec,
        *,
        hidden_size: int,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self._init_mix(config, hidden_size=hidden_size, device=device, dtype=dtype)
        self.block_inject_weight = nn.Linear(
            config.num_streams * hidden_size,
            config.num_streams,
            bias=False,
            device=device,
            dtype=dtype,
        )

    @property
    def normalizes_input(self) -> bool:
        return True

    def forward(self, hidden: Tensor, sublayer: Callable[[Tensor], Tensor]) -> Tensor:
        if hidden.ndim != 4 or hidden.shape[-2:] != (
            self.num_streams,
            self.hidden_size,
        ):
            raise ValueError(
                f"gated_hc expects [batch, sequence, {self.num_streams}, {self.hidden_size}]"
            )
        mixed, normed_flat = self._mix(hidden)
        update = sublayer(mixed)
        if update.shape != mixed.shape:
            raise ValueError(
                "residual sublayer must return a tensor with the mixed shape"
            )
        inject = 2.0 * torch.sigmoid(
            self.block_inject_weight(normed_flat) / self.num_streams
        )
        return hidden + update.unsqueeze(-2) * inject.unsqueeze(-1)


class GatedHCResidual(ResidualStreams):
    """num_streams copies of the input with gated low-rank mixing and optional final mixer."""

    def __init__(
        self,
        config: GatedHCResidualSpec,
        *,
        hidden_size: int,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if type(config) is not GatedHCResidualSpec:
            raise TypeError("GatedHCResidual requires GatedHCResidualSpec")
        positive_int("hidden_size", hidden_size)
        self.config = config
        self.hidden_size = hidden_size
        self.hc_mixer = (
            GatedHCMixer(config, hidden_size=hidden_size, device=device, dtype=dtype)
            if config.final_mixer
            else None
        )

    @property
    def skips_final_norm(self) -> bool:
        return self.hc_mixer is not None

    def build_connection(
        self,
        *,
        hidden_size: int,
        layer_index: int,
        sublayer: Literal["attention", "mlp"],
        device=None,
        dtype=None,
    ) -> ResidualConnection:
        if hidden_size != self.hidden_size:
            raise ValueError("connections share the residual's hidden_size")
        return GatedHCConnection(
            self.config, hidden_size=hidden_size, device=device, dtype=dtype
        )

    def expand(self, hidden: Tensor) -> Tensor:
        if hidden.ndim != 3 or hidden.shape[-1] != self.hidden_size:
            raise ValueError(
                "gated_hc expands one [batch, sequence, hidden_size] stream"
            )
        return hidden.unsqueeze(-2).expand(-1, -1, self.config.num_streams, -1)

    def reduce(self, hidden: Tensor) -> Tensor:
        if hidden.ndim != 4 or hidden.shape[-2:] != (
            self.config.num_streams,
            self.hidden_size,
        ):
            raise ValueError(
                f"gated_hc reduces [batch, sequence, {self.config.num_streams}, hidden_size]"
            )
        if self.hc_mixer is not None:
            return self.hc_mixer(hidden)
        return hidden.mean(dim=-2)


register_component_builder("residual", GatedHCResidualSpec, GatedHCResidual)
