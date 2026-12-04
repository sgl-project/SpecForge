"""DeepSeek-V4 and V4.1 manifold-constrained hyper-connections (mHC)."""

from collections.abc import Callable
from contextlib import nullcontext
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from transformers import initialization as init

from specforge.config.draft._validation import positive_int
from specforge.config.draft.norm import NormSpec, RMSNormSpec
from specforge.config.draft.residual import MHCResidualSpec

from ..registry import register_component_builder
from .base import ResidualConnection, ResidualStreams


def _float32(tensor: Tensor):
    """Autocast would round the float32 coefficient math to its own dtype."""
    if tensor.is_meta:
        return nullcontext()
    return torch.autocast(device_type=tensor.device.type, enabled=False)


def _scores(streams: Tensor, fn: Tensor, rms_eps: float) -> Tensor:
    """Project the flattened streams, scaled by their joint RMS."""
    flat = streams.flatten(-2).float()
    scale = torch.rsqrt(flat.square().mean(-1, keepdim=True) + rms_eps)
    return F.linear(flat, fn.float()) * scale


def _read(streams: Tensor, weights: Tensor) -> Tensor:
    """Weighted sum over the stream axis, accumulated in float32."""
    return (weights.unsqueeze(-1) * streams.float()).sum(-2).to(streams.dtype)


class MHCConnection(ResidualConnection):
    """Read one stream (pre), run the sublayer, mix the streams (comb), write (post)."""

    def __init__(
        self,
        config: MHCResidualSpec,
        *,
        hidden_size: int,
        norm: RMSNormSpec,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.config = config
        self.norm_config = norm
        n = config.num_streams
        options = dict(device=device, dtype=dtype)
        # Rows of fn and base: n read weights, n write weights, the n x n mixer.
        self.fn = nn.Parameter(torch.empty((n + 2) * n, n * hidden_size, **options))
        self.scale = nn.Parameter(torch.empty(3, **options))
        self.base = nn.Parameter(torch.empty((n + 2) * n, **options))
        self._reset()

    def _reset(self) -> None:
        # Training defaults: unit-variance scores, small scale, near-identity mixing.
        n = self.config.num_streams
        init.normal_(self.fn, mean=0.0, std=self.fn.shape[1] ** -0.5)
        init.constant_(self.scale, 0.01)
        # The full tensor carries HF's loaded flag; a view of it would not.
        if not getattr(self.base, "_is_hf_initialized", False):
            init.zeros_(self.base)
            init.constant_(self.base[2 * n :].view(n, n).diagonal(), 4.0)

    def reset_draft_parameters(self, *, initializer_range: float) -> None:
        self._reset()

    def coefficients(self, streams: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Float32 read weights, write weights and the Sinkhorn-normalized mixer."""
        n, eps = self.config.num_streams, self.config.eps
        with _float32(streams):
            scores = _scores(streams, self.fn, self.norm_config.eps)
            scale, base = self.scale.float(), self.base.float()
            pre = torch.sigmoid(scores[..., :n] * scale[0] + base[:n]) + eps
            post = 2 * torch.sigmoid(
                scores[..., n : 2 * n] * scale[1] + base[n : 2 * n]
            )
            comb = scores[..., 2 * n :] * scale[2] + base[2 * n :]
            comb = comb.unflatten(-1, (n, n)).softmax(-1) + eps
            comb = comb / (comb.sum(-2, keepdim=True) + eps)
            for _ in range(self.config.sinkhorn_iters - 1):
                comb = comb / (comb.sum(-1, keepdim=True) + eps)
                comb = comb / (comb.sum(-2, keepdim=True) + eps)
        return pre, post, comb

    def forward(self, hidden: Tensor, sublayer: Callable[[Tensor], Tensor]) -> Tensor:
        n = self.config.num_streams
        carried = self.config.pre_from_prev
        if hidden.ndim != 4 or hidden.shape[-2] != n + carried:
            raise ValueError(
                f"mHC requires [batch, sequence, {n + carried}, hidden_size] streams"
            )
        # V4.1: row n is the read the previous connection prepared with its mix.
        streams = hidden[..., :n, :] if carried else hidden
        pre, post, comb = self.coefficients(streams)
        stream = hidden[..., n, :].contiguous() if carried else _read(streams, pre)
        update = sublayer(stream)
        if not isinstance(update, Tensor) or update.shape != stream.shape:
            raise ValueError(
                "residual sublayer must return a tensor with the read shape"
            )
        with _float32(streams):
            # comb is indexed [source stream, destination stream].
            written = torch.einsum("...ji,...jh->...ih", comb, streams.float())
            written = written + post.unsqueeze(-1) * update.float().unsqueeze(-2)
        written = written.to(update.dtype)
        if not carried:
            return written
        # The carried read goes stale if anything rewrites the streams in between.
        return torch.cat((written, _read(written, pre).unsqueeze(-2)), dim=-2)


class MHCHead(nn.Module):
    """DeepSeek-V4's hc_head: a learned read that collapses the final streams."""

    def __init__(
        self,
        config: MHCResidualSpec,
        *,
        hidden_size: int,
        norm: RMSNormSpec,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.config = config
        self.norm_config = norm
        n = config.num_streams
        options = dict(device=device, dtype=dtype)
        self.fn = nn.Parameter(torch.empty(n, n * hidden_size, **options))
        self.scale = nn.Parameter(torch.empty(1, **options))
        self.base = nn.Parameter(torch.empty(n, **options))
        self._reset()

    def _reset(self) -> None:
        init.normal_(self.fn, mean=0.0, std=self.fn.shape[1] ** -0.5)
        init.constant_(self.scale, 0.01)
        init.zeros_(self.base)

    def reset_draft_parameters(self, *, initializer_range: float) -> None:
        self._reset()

    def forward(self, streams: Tensor) -> Tensor:
        with _float32(streams):
            scores = _scores(streams, self.fn, self.norm_config.eps)
            pre = torch.sigmoid(scores * self.scale.float() + self.base.float())
        return _read(streams, pre + self.config.eps)


class MHCResidual(ResidualStreams):
    """num_streams copies of the input; V4.1 adds a row carrying the next read."""

    def __init__(
        self,
        config: MHCResidualSpec,
        *,
        hidden_size: int,
        norm: NormSpec,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if type(config) is not MHCResidualSpec:
            raise TypeError("MHCResidual requires MHCResidualSpec")
        positive_int("hidden_size", hidden_size)
        # The mix input's RMS uses the model norm's eps, as DeepSeek-V4 does.
        if type(norm) is not RMSNormSpec:
            raise ValueError("mHC requires an rms norm_config")
        self.config = config
        self.hidden_size = hidden_size
        self.norm_config = norm
        # V4.1 collapses with the last connection's mix and has no head.
        options = dict(hidden_size=hidden_size, norm=norm)
        self.head = (
            None
            if config.pre_from_prev
            else MHCHead(config, device=device, dtype=dtype, **options)
        )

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
        if type(layer_index) is not int or layer_index < 0:
            raise ValueError("layer_index must be a nonnegative integer")
        if sublayer not in {"attention", "mlp"}:
            raise ValueError("sublayer must be attention or mlp")
        return MHCConnection(
            self.config,
            hidden_size=hidden_size,
            norm=self.norm_config,
            device=device,
            dtype=dtype,
        )

    def expand(self, hidden: Tensor) -> Tensor:
        if hidden.ndim != 3 or hidden.shape[-1] != self.hidden_size:
            raise ValueError("mHC expands one [batch, sequence, hidden_size] stream")
        # Every stream starts as the input, and so does V4.1's first read.
        rows = self.config.num_streams + self.config.pre_from_prev
        return hidden.unsqueeze(-2).repeat(1, 1, rows, 1)

    def reduce(self, hidden: Tensor) -> Tensor:
        if self.head is None:
            return hidden[..., self.config.num_streams, :].contiguous()
        return self.head(hidden)


register_component_builder("residual", MHCResidualSpec, MHCResidual)
