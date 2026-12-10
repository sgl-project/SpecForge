"""Domino composition with aligned, block-local GRU correction."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from transformers.utils import ModelOutput

from ..heads.domino_gru import DominoGRUHead
from ..hf_config import SpecForgeDraftConfig
from ..layers.inputs import LayerInputs
from ..pretrained import DraftPreTrainedModel
from .assembly import build_target_context_modules
from .context import prepare_context_inputs
from .registry import register_draft_model
from .token_feature_fusion import apply_mtp_conditioning, build_mtp_conditioner


@dataclass
class DominoOutput(ModelOutput):
    hidden_states: Tensor | None = None
    logits: Tensor | None = None
    base_logits: Tensor | None = None
    correction_logits: Tensor | None = None


@register_draft_model
class DominoDraftModel(DraftPreTrainedModel):
    """Consume whole blocks and the token preceding each slot's target.

    The configured label offset aligns the GRU prefix with decoder suffix states.
    GRU state resets for every block; sampling and loss construction belong to
    callers. Optional correction logits have [batch, blocks, suffix, vocab] shape.
    output_logits=False skips both the vocabulary projection and GRU head.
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
        self.gru_head = DominoGRUHead(
            spec.gru,
            hidden_size=draft.hidden_size,
            vocab_size=draft.vocab_size,
            device=device,
            dtype=dtype,
        )
        self.post_init()

    def forward(
        self,
        input_ids: Tensor,
        target_features: Tensor,
        layer_inputs: Sequence[LayerInputs],
        *,
        predecessor_ids: Tensor | None = None,
        mtp_features: Tensor | None = None,
        output_logits: bool = True,
        output_correction_logits: bool = False,
    ) -> DominoOutput:
        spec = self.config.draft.spec_config
        slots = spec.protocol.num_model_slots
        if input_ids.ndim != 2 or input_ids.shape[1] % slots:
            raise ValueError("input_ids must be [batch, whole draft blocks]")
        if type(output_logits) is not bool:
            raise TypeError("output_logits must be boolean")
        if output_logits and predecessor_ids is None:
            raise ValueError("Domino GRU head requires predecessor_ids")
        if predecessor_ids is not None and (
            predecessor_ids.shape != input_ids.shape
            or predecessor_ids.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                "predecessor_ids must be integer IDs in input block slot order"
            )
        if type(output_correction_logits) is not bool:
            raise TypeError("output_correction_logits must be boolean")
        prepared = prepare_context_inputs(
            self.fusion,
            target_features,
            layer_inputs,
            num_layers=self.backbone.num_layers,
        )
        embeddings = apply_mtp_conditioning(
            self.embed_tokens(input_ids),
            self.mtp_fusion,
            mtp_features,
            slots=slots,
            t1_slot=spec.protocol.t1_input_slot,
        )
        hidden = self.backbone(embeddings, prepared)
        if not output_logits:
            return DominoOutput(hidden_states=hidden)
        return DominoOutput(
            hidden_states=hidden,
            **self.project(
                hidden,
                predecessor_ids=predecessor_ids,
                output_correction_logits=output_correction_logits,
            ),
        )

    def project_parts(self, hidden: Tensor, *, predecessor_ids: Tensor):
        """Keep GRU context and its suffix in the same projection block."""
        spec = self.config.draft.spec_config
        slots = spec.protocol.num_model_slots
        if hidden.ndim != 3 or hidden.shape[1] % slots:
            raise ValueError("Domino projection requires whole blocks")
        shape = (hidden.shape[0], hidden.shape[1] // slots, slots)
        states = hidden.reshape(*shape, hidden.shape[-1])
        previous = self.embed_tokens(predecessor_ids).reshape_as(states)
        # Leading non-predicted slots precede the GRU prefix.
        prefix = previous[..., spec.protocol.prediction_start :, :]
        correction = self.gru_head(states[..., spec.suffix_start :, :], prefix)
        base = self.lm_head(hidden)
        return base, correction

    def project(
        self, hidden: Tensor, *, predecessor_ids: Tensor, output_correction_logits=False
    ):
        base, correction = self.project_parts(hidden, predecessor_ids=predecessor_ids)
        spec = self.config.draft.spec_config
        slots = spec.protocol.num_model_slots
        shape = (hidden.shape[0], hidden.shape[1] // slots, slots)
        blocks = base.reshape(*shape, base.shape[-1])
        logits = torch.cat(
            (
                blocks[..., : spec.suffix_start, :],
                blocks[..., spec.suffix_start :, :] + correction,
            ),
            dim=-2,
        ).reshape_as(base)
        return {
            "logits": logits,
            "base_logits": base,
            "correction_logits": correction if output_correction_logits else None,
        }
