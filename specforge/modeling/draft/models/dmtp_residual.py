"""DFlash2 with Megatron's dual-anchor, low-rank linear T1 conditioning."""

import torch
from torch import Tensor, nn
from transformers import initialization as init

from .context import prepare_context_inputs
from .dflash2 import DFlash2DraftModel, DFlash2Output
from .registry import register_draft_model


class _ZeroOutputLinear(nn.Linear):
    def reset_draft_parameters(self):
        init.zeros_(self.weight)


class LowRankMTPResidual(nn.Module):
    """Parameter-free RMS followed by down/up projections, without activation."""

    def __init__(
        self, *, hidden_size, feature_size, rank, eps, device=None, dtype=None
    ):
        super().__init__()
        self.feature_size, self.eps = feature_size, eps
        self.down = nn.Linear(
            feature_size, rank, bias=False, device=device, dtype=dtype
        )
        self.up = _ZeroOutputLinear(
            rank, hidden_size, bias=False, device=device, dtype=dtype
        )

    def forward(self, hidden: Tensor) -> Tensor:
        if hidden.ndim != 3 or hidden.shape[-1] != self.feature_size:
            raise ValueError("MTP features must be [batch, blocks, feature_size]")
        dtype = hidden.dtype
        hidden = hidden.detach().float()
        normalized = (
            hidden * (hidden.square().mean(-1, keepdim=True) + self.eps).rsqrt()
        ).to(dtype)
        return self.up(self.down(normalized))


@register_draft_model
class DMTPResidualDraftModel(DFlash2DraftModel):
    """Retain A and T1, inject only at T1, and predict the masked suffix."""

    def __init__(self, config, *, backend="eager", device=None, dtype=None):
        super().__init__(config, backend=backend, device=device, dtype=dtype)
        draft, spec = config.draft, config.draft.spec_config
        self.mtp_residual = LowRankMTPResidual(
            hidden_size=draft.hidden_size,
            feature_size=spec.mtp_features.hidden_size,
            rank=spec.residual_rank,
            eps=spec.residual_eps,
            device=device,
            dtype=dtype,
        )
        self.post_init()

    def forward(
        self,
        input_ids,
        target_features,
        layer_inputs,
        *,
        mtp_features,
        block_keep_mask=None,
        output_logits=True,
    ) -> DFlash2Output:
        slots = self.config.draft.spec_config.protocol.num_model_slots
        if input_ids.ndim != 2 or input_ids.shape[1] % slots:
            raise ValueError("input_ids must contain whole dual-anchor blocks")
        if type(output_logits) is not bool:
            raise TypeError("output_logits must be boolean")
        shape = (input_ids.shape[0], input_ids.shape[1] // slots)
        if mtp_features.ndim != 3 or mtp_features.shape[:2] != shape:
            raise ValueError("mtp_features must be [batch, blocks, feature_size]")
        if block_keep_mask is not None:
            if block_keep_mask.shape != shape or block_keep_mask.dtype != torch.bool:
                raise ValueError("block_keep_mask must be boolean [batch, blocks]")
            mtp_features = mtp_features.masked_fill(~block_keep_mask[..., None], 0)
        delta = self.mtp_residual(mtp_features)
        if block_keep_mask is not None:
            delta = delta.masked_fill(~block_keep_mask[..., None], 0)
        embeddings = self.embed_tokens(input_ids).reshape(*shape, slots, -1)
        assembled = torch.cat(
            (
                embeddings[..., :1, :],
                embeddings[..., 1:2, :] + delta.unsqueeze(-2),
                embeddings[..., 2:, :],
            ),
            dim=-2,
        ).flatten(1, 2)
        prepared = prepare_context_inputs(
            self.fusion,
            target_features,
            layer_inputs,
            num_layers=self.backbone.num_layers,
        )
        hidden = self.backbone(assembled, prepared)
        return DFlash2Output(
            hidden_states=hidden,
            logits=self.compute_logits(hidden) if output_logits else None,
        )
