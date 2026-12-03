"""RMS normalization with explicit stored-weight and casting semantics."""

import torch
from torch import Tensor, nn
from transformers import initialization as init

from specforge.config.draft._validation import positive_int
from specforge.config.draft.norm import RMSNormSpec

from ..registry import register_component_builder


class RMSNorm(nn.Module):
    def __init__(
        self, config: RMSNormSpec, *, hidden_size: int, device=None, dtype=None
    ):
        super().__init__()
        if type(config) is not RMSNormSpec:
            raise TypeError("RMSNorm requires RMSNormSpec")
        positive_int("hidden_size", hidden_size)
        self.config = config
        self.liger_norm = None
        self.use_fused_triton = False
        self.weight = (
            nn.Parameter(torch.empty(hidden_size, device=device, dtype=dtype))
            if config.has_weight
            else None
        )
        self._reset()

    def _reset(self) -> None:
        # HF restoration can mark a loaded tensor before initializing missing ones.
        if self.weight is not None:
            init.constant_(self.weight, 1 - self.config.weight_offset)

    def reset_draft_parameters(self, *, initializer_range: float) -> None:
        self._reset()

    def forward(self, hidden: Tensor) -> Tensor:
        if (
            self.use_fused_triton
            and self.weight is not None
            and hidden.is_cuda
            and hidden.dtype in (torch.float16, torch.bfloat16)
            and not torch.compiler.is_compiling()
            and not hasattr(self.weight, "_local_tensor")
        ):
            from ..kernels_triton import fused_rmsnorm

            return fused_rmsnorm(
                hidden,
                self.weight,
                self.config.eps,
                weight_offset=self.config.weight_offset,
            )
        if self.liger_norm is not None:
            offset = float(self.config.weight_offset)
            return self.liger_norm(
                hidden,
                self.weight,
                self.config.eps,
                offset,
                "gemma" if offset else "llama",
                False,
            )
        input_dtype = hidden.dtype
        hidden = hidden.to(torch.float32)
        variance = hidden.pow(2).mean(-1, keepdim=True)
        hidden = hidden * torch.rsqrt(variance + self.config.eps)
        if self.weight is None:
            return hidden.to(input_dtype)
        if self.config.weight_offset == 0:
            # Ordinary RMSNorm casts the normalized activations before scaling.
            return self.weight * hidden.to(input_dtype)
        # The 1+w parameterization scales in FP32 before the final cast.
        return (hidden * (1.0 + self.weight.float())).to(input_dtype)


register_component_builder("norm", RMSNormSpec, RMSNorm)
