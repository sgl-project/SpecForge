"""GRU correction over aligned token prefixes and decoder suffix states."""

import math
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import initialization as init

from specforge.config.draft._validation import positive_int
from specforge.config.draft.architecture.domino import GRUHeadSpec


class _PrefixGRU(nn.GRU):
    def flatten_parameters(self):
        # cuDNN packing rebinds each weight to a private buffer; a sharding
        # runtime lends views of its own storage, which would then go stale
        return

    def reset_draft_parameters(self, *, initializer_range: float) -> None:
        # Match nn.GRU's uniform initialization while respecting HF load flags.
        bound = 1 / math.sqrt(self.hidden_size)
        for parameter in self.parameters():
            init.uniform_(parameter, -bound, bound)


def _run_gru(gru: nn.GRU, inputs: Tensor, *, device_type: str) -> Tensor:
    if device_type == "npu":
        # Ascend's fused DynamicGRUV2 forward has no FP32 engine and its FP16
        # backward hits a tiling bug for several (lead-batch, seq) shapes
        # (DynamicGRUV2Grad Autotiling failed). A manual single-layer GRU loop is
        # numerically identical, avoids the fused kernel entirely, and works for
        # every shape and dtype (including FP32 embeddings under BF16/FP16
        # autocast). Disable autocast while computing in FP32 so mixed-precision
        # training does not silently downcast F.linear back to BF16/FP16.
        # The GRU here is single-layer (num_layers=1) and the bias may be absent.
        with (
            nullcontext()
            if inputs.is_meta
            else torch.autocast(device_type=inputs.device.type, enabled=False)
        ):
            w_ih = gru.weight_ih_l0.to(torch.float32)
            w_hh = gru.weight_hh_l0.to(torch.float32)
            b_ih = gru.bias_ih_l0.to(torch.float32) if gru.bias else None
            b_hh = gru.bias_hh_l0.to(torch.float32) if gru.bias else None
            x = inputs.to(torch.float32)
            B, _, _ = x.shape
            H = w_hh.shape[1]
            h = x.new_zeros(B, H)
            # Precompute the input projection for every timestep, then combine the
            # three recurrent gate projections into one F.linear per step (r, z, n
            # order, PyTorch convention). This keeps the explicit recurrent loop but
            # cuts matmuls from 6T to T + 1.
            gi = F.linear(x, w_ih, b_ih)
            outs = []
            for gi_t in gi.unbind(dim=1):
                ir, iz, inn = gi_t.chunk(3, dim=-1)
                hr, hz, hn = F.linear(h, w_hh, b_hh).chunk(3, dim=-1)
                r = torch.sigmoid(ir + hr)
                z = torch.sigmoid(iz + hz)
                n = torch.tanh(inn + r * hn)
                h = (1.0 - z) * n + z * h
                outs.append(h)
            output = torch.stack(outs, dim=1)
        return output.to(dtype=inputs.dtype)
    return gru(inputs)[0]


def _correction_logits(
    gru: nn.GRU,
    projection: nn.Module,
    hidden_states: Tensor,
    prefix_embeddings: Tensor,
    *,
    device_type: str,
) -> Tensor:
    if (
        hidden_states.ndim < 3
        or prefix_embeddings.ndim != hidden_states.ndim
        or prefix_embeddings.shape[:-2] != hidden_states.shape[:-2]
        or hidden_states.shape[-1] != gru.input_size
        or prefix_embeddings.shape[-1] != gru.input_size
        or prefix_embeddings.shape[-2] < 1
        or hidden_states.shape[-2] > prefix_embeddings.shape[-2]
    ):
        raise ValueError(
            "aligned prefix and suffix must share batch/hidden dimensions; prefix must cover the suffix"
        )
    length = prefix_embeddings.shape[-2]
    inputs = prefix_embeddings.reshape(-1, length, gru.input_size)
    states = _run_gru(gru, inputs, device_type=device_type).reshape(
        *hidden_states.shape[:-2], length, gru.hidden_size
    )
    # Earlier prefix tokens contribute recurrent state, but only the aligned
    # suffix receives corrections. This also preserves an empty suffix.
    states = states[..., length - hidden_states.shape[-2] :, :]
    return projection(torch.cat([hidden_states, states], dim=-1))


class DominoGRUHead(nn.Module):
    """The model aligns token prefixes and selects the decoder suffix.

    This head owns no block size, label shift, sampling policy, or base logits.
    It returns only the additive correction for the supplied suffix states.
    """

    def __init__(
        self,
        config: GRUHeadSpec,
        *,
        hidden_size: int,
        vocab_size: int,
        device=None,
        dtype=None,
    ):
        super().__init__()
        if type(config) is not GRUHeadSpec:
            raise TypeError("DominoGRUHead requires GRUHeadSpec")
        positive_int("hidden_size", hidden_size)
        positive_int("vocab_size", vocab_size)
        self.config = config
        options = dict(device=device, dtype=dtype)
        self.prefix_gru = _PrefixGRU(
            input_size=hidden_size,
            hidden_size=config.hidden_size,
            num_layers=1,
            batch_first=True,
            bias=False,
            **options,
        )
        self.embed_proj = nn.Sequential(
            nn.Linear(
                config.input_width(hidden_size),
                config.projection_size,
                bias=False,
                **options,
            ),
            nn.SiLU(),
            nn.Linear(config.projection_size, vocab_size, bias=False, **options),
        )

    def forward(self, hidden_states: Tensor, prefix_embeddings: Tensor) -> Tensor:
        return _correction_logits(
            self.prefix_gru,
            self.embed_proj,
            hidden_states,
            prefix_embeddings,
            device_type=prefix_embeddings.device.type,
        )
