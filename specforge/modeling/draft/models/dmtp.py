"""DMTP conditions the external T1 slot before a DFlash/DFlash2 decoder stack."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from transformers.utils import ModelOutput

from ..heads.candidate_selector import CandidateSelector
from ..hf_config import SpecForgeDraftConfig
from ..layers.inputs import LayerInputs
from ..pretrained import DraftPreTrainedModel
from .assembly import build_decoder_backbone
from .context import prepare_context_inputs
from .registry import register_draft_model
from .target_features import TargetFeatureFusion
from .token_feature_fusion import (
    LowRankMTPResidualConditioner,
    NormalizedTokenFeatureFusion,
)
from .tokens import build_token_modules
from .unary_logits import transform_unary_logits, unary_logits_transform_is_identity


@dataclass
class DMTPOutput(ModelOutput):
    hidden_states: Tensor | None = None
    logits: Tensor | None = None


@register_draft_model
class DMTPDraftModel(DraftPreTrainedModel):
    """Consume ``[T1, MASK...]`` or ``[A, T1, MASK...]`` blocks with MTP features.

    The caller supplies post-normalization MTP features at A, prepares target
    context ending strictly before A, and supplies known prefix tokens and
    visibility. ``spec_config.block.mtp_t1_input_slot`` selects which block slot
    holds T1 (slot 0 when ``mtp_drop_anchor=True``, slot 1 when
    ``mtp_drop_anchor=False``). Optional sublayer convolutions and a low-rank
    ``candidate_selector`` compose DFlash2-style parallel drafting on top.
    """

    _no_split_modules = ["DecoderLayer"]

    def __init__(
        self, config: SpecForgeDraftConfig, *, backend="eager", device=None, dtype=None
    ):
        super().__init__(config)
        draft, spec = config.draft, config.draft.spec_config
        self.backbone = build_decoder_backbone(
            draft, backend=backend, device=device, dtype=dtype
        )
        self.fusion = TargetFeatureFusion(
            spec.target_features,
            hidden_size=draft.hidden_size,
            norm=draft.norm_config,
            device=device,
            dtype=dtype,
        )
        mtp_spec = spec.mtp_features
        if mtp_spec.conditioning == "residual_lowrank":
            self.mtp_fusion = LowRankMTPResidualConditioner(
                hidden_size=draft.hidden_size,
                feature_size=mtp_spec.hidden_size,
                rank=mtp_spec.residual_rank,
                eps=mtp_spec.residual_eps,
                device=device,
                dtype=dtype,
            )
        else:
            self.mtp_fusion = NormalizedTokenFeatureFusion(
                hidden_size=draft.hidden_size,
                feature_size=mtp_spec.hidden_size,
                norm=draft.norm_config,
                residual=mtp_spec.conditioning == "residual_fusion",
                device=device,
                dtype=dtype,
            )
        self.embed_tokens, self.lm_head = build_token_modules(
            draft, device=device, dtype=dtype
        )
        self.candidate_selector = (
            CandidateSelector(
                hidden_size=draft.hidden_size,
                vocab_size=draft.vocab_size,
                state_rank=spec.selector_rank,
                top_k=spec.selector_top_k,
                initializer_range=draft.initializer_range,
                device=device,
                dtype=dtype,
            )
            if spec.selector_rank is not None
            else None
        )
        self.post_init()

    def unary_logits_transform_is_identity(self) -> bool:
        """Losses skip the FP32 logit copy when the transform is identity."""
        return unary_logits_transform_is_identity(self.config.draft.spec_config)

    def transform_unary_logits(self, logits: Tensor) -> Tensor:
        return transform_unary_logits(logits, self.config.draft.spec_config)

    def compute_logits(self, hidden: Tensor) -> Tensor:
        logits = self.lm_head(hidden)
        if (
            self.unary_logits_transform_is_identity()
            and self.candidate_selector is None
        ):
            return logits
        return self.transform_unary_logits(logits)

    def forward(
        self,
        input_ids: Tensor,
        target_features: Tensor,
        layer_inputs: Sequence[LayerInputs],
        *,
        mtp_features: Tensor,
        block_keep_mask: Tensor | None = None,
        output_logits: bool = True,
    ) -> DMTPOutput:
        spec = self.config.draft.spec_config
        slots = spec.protocol.num_model_slots
        t1_slot = spec.block.mtp_t1_input_slot
        if input_ids.ndim != 2 or input_ids.shape[1] % slots:
            raise ValueError("input_ids must be [batch, whole DMTP blocks]")
        if type(output_logits) is not bool:
            raise TypeError("output_logits must be boolean")
        shape = (input_ids.shape[0], input_ids.shape[1] // slots)
        if block_keep_mask is not None and (
            block_keep_mask.shape != shape or block_keep_mask.dtype != torch.bool
        ):
            raise ValueError("block_keep_mask must be boolean [batch, blocks]")
        if mtp_features.ndim != 3 or mtp_features.shape[:2] != shape:
            raise ValueError("mtp_features must be [batch, blocks, feature_size]")
        if block_keep_mask is not None:
            # Mask before fusion so padded NaNs cannot contaminate parameter gradients.
            mtp_features = mtp_features.masked_fill(~block_keep_mask[..., None], 0)
        embeddings = self.embed_tokens(input_ids).reshape(
            *shape, slots, self.config.draft.hidden_size
        )
        conditioned = self.mtp_fusion(embeddings[..., t1_slot, :], mtp_features)
        if block_keep_mask is not None:
            conditioned = torch.where(
                block_keep_mask[..., None], conditioned, embeddings[..., t1_slot, :]
            )
        assembled = torch.cat(
            (
                embeddings[..., :t1_slot, :],
                conditioned.unsqueeze(-2),
                embeddings[..., t1_slot + 1 :, :],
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
        return DMTPOutput(
            hidden_states=hidden,
            logits=self.compute_logits(hidden) if output_logits else None,
        )
