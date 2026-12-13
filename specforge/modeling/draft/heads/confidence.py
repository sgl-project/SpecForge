"""Acceptance-rate prediction from prepared draft features."""

from __future__ import annotations

from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F


class AcceptRatePredictor(nn.Module):
    """Predict target/draft distribution acceptance probability per draft step."""

    def __init__(
        self,
        input_dim: int,
        *,
        bias: bool = True,
        fp32: bool = False,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.proj = nn.Linear(int(input_dim), 1, bias=bias, device=device, dtype=dtype)
        self.fp32 = fp32

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if not self.fp32:
            return self.proj(features).squeeze(-1)
        # As DeepSeek does for a readout that is not normalized: project in fp32.
        bias = None if self.proj.bias is None else self.proj.bias.float()
        with (
            nullcontext()
            if features.is_meta
            else torch.autocast(device_type=features.device.type, enabled=False)
        ):
            return F.linear(features.float(), self.proj.weight.float(), bias).squeeze(
                -1
            )
