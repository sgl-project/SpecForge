"""DFlash2 composition with sublayer convolutions and a candidate selector."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from transformers.utils import ModelOutput

from ..heads.candidate_selector import CandidateSelector
from ..hf_config import SpecForgeDraftConfig
from ..layers.inputs import LayerInputs
from ..pretrained import DraftPreTrainedModel
from .assembly import build_target_context_modules
from .context import prepare_context_inputs
from .registry import register_draft_model
from .token_feature_fusion import apply_mtp_conditioning, build_mtp_conditioner


def _scale_and_softcap(logits: Tensor, multiplier: float, cap: float | None) -> Tensor:
    logits = logits.float() * multiplier
    return torch.tanh(logits / cap) * cap if cap is not None else logits


class MuseTeacherHead(torch.nn.Module):
    """Apply Muse's output transform without changing the draft's shared linear head."""

    def __init__(self, head, multiplier, cap):
        super().__init__()
        self.head = head
        self.multiplier = multiplier
        self.cap = cap

    @property
    def weight(self):
        return self.head.weight

    def forward(self, hidden: Tensor) -> Tensor:
        return _scale_and_softcap(self.head(hidden), self.multiplier, self.cap)


@dataclass
class DFlash2Output(ModelOutput):
    hidden_states: Tensor | None = None
    logits: Tensor | None = None


@register_draft_model
class DFlash2DraftModel(DraftPreTrainedModel):
    """DFlash plus sublayer convolutions and a low-rank candidate selector.

    `logits` are the transformed unary logits. Callers pick candidates from them
    and score those through `candidate_selector` inside the same FSDP-wrapped
    forward; sampling and losses stay theirs.
    """

    _no_split_modules = ["DecoderLayer"]

    def __init__(
        self, config: SpecForgeDraftConfig, *, backend="eager", device=None, dtype=None
    ):
        super().__init__(config)
        draft, spec = config.draft, config.draft.spec_config
        self.backbone, self.fusion, self.embed_tokens, self.lm_head = (
            build_target_context_modules(
                draft, spec.target_features, backend=backend, device=device, dtype=dtype
            )
        )
        self.mtp_fusion = build_mtp_conditioner(
            draft, spec.mtp, device=device, dtype=dtype
        )
        self.candidate_selector = CandidateSelector(
            hidden_size=draft.hidden_size,
            vocab_size=draft.vocab_size,
            state_rank=spec.selector_rank,
            top_k=spec.selector_top_k,
            initializer_range=draft.initializer_range,
            device=device,
            dtype=dtype,
        )
        self.post_init()

    def unary_logits_transform_is_identity(self) -> bool:
        """Losses skip the FP32 logit copy when the transform only upcasts."""
        spec = self.config.draft.spec_config
        return spec.output_multiplier == 1 and spec.final_logit_softcapping is None

    def transform_unary_logits(self, logits: Tensor) -> Tensor:
        spec = self.config.draft.spec_config
        if self.unary_logits_transform_is_identity():
            return logits.float()
        return _scale_and_softcap(
            logits, spec.output_multiplier, spec.final_logit_softcapping
        )

    def compute_logits(self, hidden: Tensor) -> Tensor:
        return self.transform_unary_logits(self.lm_head(hidden))

    def forward(
        self,
        input_ids: Tensor,
        target_features: Tensor,
        layer_inputs: Sequence[LayerInputs],
        *,
        mtp_features: Tensor | None = None,
        output_logits: bool = True,
    ) -> DFlash2Output:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must be [batch, draft_sequence]")
        if type(output_logits) is not bool:
            raise TypeError("output_logits must be boolean")
        protocol = self.config.draft.spec_config.protocol
        embeddings = apply_mtp_conditioning(
            self.embed_tokens(input_ids),
            self.mtp_fusion,
            mtp_features,
            slots=protocol.num_model_slots,
            t1_slot=protocol.t1_input_slot,
        )
        prepared = prepare_context_inputs(
            self.fusion,
            target_features,
            layer_inputs,
            num_layers=self.backbone.num_layers,
        )
        hidden = self.backbone(embeddings, prepared)
        logits = self.compute_logits(hidden) if output_logits else None
        return DFlash2Output(hidden_states=hidden, logits=logits)
