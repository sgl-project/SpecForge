"""DSpark composition with block-local Markov correction and confidence scores."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from transformers.utils import ModelOutput

from ..heads.confidence import AcceptRatePredictor
from ..heads.markov import build_markov_head
from ..hf_config import SpecForgeDraftConfig
from ..layers.inputs import ExpertRouting, LayerInputs
from ..pretrained import DraftPreTrainedModel
from .assembly import build_target_context_modules
from .context import prepare_context_inputs
from .registry import register_draft_model
from .token_feature_fusion import apply_mtp_conditioning, build_mtp_conditioner


@dataclass
class DSparkOutput(ModelOutput):
    hidden_states: Tensor | None = None
    logits: Tensor | None = None
    confidence_scores: Tensor | None = None
    expert_routing: tuple[ExpertRouting, ...] | None = None
    # The final norm's input, when the confidence head scores it.
    pre_norm_hidden_states: Tensor | None = None


@register_draft_model
class DSparkDraftModel(DraftPreTrainedModel):
    """Consume whole draft-only blocks and the token preceding each slot's target.

    Recurrent Markov state resets for every block. Confidence values are raw
    scores, matching the existing head; loss transforms and sampling belong to
    callers. output_logits=False skips both prediction heads.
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
        self.markov_head = build_markov_head(
            spec.markov,
            vocab_size=draft.vocab_size,
            hidden_size=draft.hidden_size,
            device=device,
            dtype=dtype,
        )
        self.confidence_head = (
            AcceptRatePredictor(
                spec.confidence.input_width(draft.hidden_size, spec.markov),
                bias=spec.confidence.bias,
                fp32=spec.confidence.input == "pre_norm",
                device=device,
                dtype=dtype,
            )
            if spec.confidence is not None
            else None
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
    ) -> DSparkOutput:
        slots = self.config.draft.spec_config.protocol.num_model_slots
        if input_ids.ndim != 2 or input_ids.shape[1] % slots:
            raise ValueError("input_ids must be [batch, whole draft blocks]")
        if type(output_logits) is not bool:
            raise TypeError("output_logits must be boolean")
        if output_logits and self.markov_head is not None and predecessor_ids is None:
            raise ValueError("configured Markov head requires predecessor_ids")
        if predecessor_ids is not None and (
            predecessor_ids.shape != input_ids.shape
            or predecessor_ids.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                "predecessor_ids must be integer IDs aligned with input query positions"
            )
        prepared = prepare_context_inputs(
            self.fusion,
            target_features,
            layer_inputs,
            num_layers=self.backbone.num_layers,
        )
        protocol = self.config.draft.spec_config.protocol
        embeddings = apply_mtp_conditioning(
            self.embed_tokens(input_ids),
            self.mtp_fusion,
            mtp_features,
            slots=protocol.num_model_slots,
            t1_slot=protocol.t1_input_slot,
        )
        hidden, readout, expert_routing = self.backbone(
            embeddings, prepared, return_routing=True, return_readout=True
        )
        confidence = self.config.draft.spec_config.confidence
        if confidence is None or confidence.input != "pre_norm":
            readout = None
        outputs = dict(
            hidden_states=hidden,
            expert_routing=expert_routing,
            pre_norm_hidden_states=readout,
        )
        if output_logits:
            outputs |= self.project(
                hidden, predecessor_ids=predecessor_ids, pre_norm_hidden=readout
            )
        return DSparkOutput(**outputs)

    def project(
        self,
        hidden: Tensor,
        *,
        predecessor_ids: Tensor | None = None,
        pre_norm_hidden: Tensor | None = None,
    ):
        """Project whole blocks so recurrent Markov state never crosses a chunk."""
        slots = self.config.draft.spec_config.protocol.num_model_slots
        if hidden.ndim != 3 or hidden.shape[1] % slots:
            raise ValueError("DSpark projection requires whole blocks")
        if self.markov_head is not None and (
            predecessor_ids is None
            or predecessor_ids.shape != hidden.shape[:2]
            or predecessor_ids.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                "configured Markov head requires integer predecessor_ids "
                "aligned with hidden states"
            )
        spec = self.config.draft.spec_config
        start = spec.protocol.prediction_start
        shape = (hidden.shape[0], hidden.shape[1] // slots, slots)
        # Leading known slots (dual-anchor MTP) are not predictions: the block
        # recurrences start at prediction_start and those slots keep base logits.
        states = hidden.reshape(*shape, hidden.shape[-1])[..., start:, :]
        previous = (
            None
            if predecessor_ids is None
            else predecessor_ids.reshape(shape)[..., start:]
        )
        logits = self.lm_head(hidden)
        vocab = logits.shape[-1]
        logits = logits.reshape(*shape, vocab)
        if self.markov_head is not None:
            corrected = self.markov_head.apply_block_logits(
                logits[..., start:, :], token_ids=previous, hidden_states=states
            )
            logits = _after_known_slots(logits[..., :start, :], corrected, dim=-2)
        logits = logits.reshape(*hidden.shape[:2], vocab)
        confidence = None
        if self.confidence_head is not None:
            features = states
            if spec.confidence.input == "pre_norm":
                if pre_norm_hidden is None or pre_norm_hidden.shape != hidden.shape:
                    raise ValueError(
                        "confidence.input=pre_norm requires pre_norm_hidden "
                        "aligned with hidden states"
                    )
                features = pre_norm_hidden.reshape(*shape, hidden.shape[-1])
                features = features[..., start:, :]
            if spec.confidence.with_markov:
                embedded = self.markov_head.get_prev_embeddings(previous)
                features = torch.cat((features, embedded.to(features.dtype)), dim=-1)
            scores = self.confidence_head(features).float()
            confidence = _after_known_slots(
                scores.new_zeros(*scores.shape[:-1], start), scores, dim=-1
            ).reshape(hidden.shape[:2])
        return {"logits": logits, "confidence_scores": confidence}


def _after_known_slots(known: Tensor, predicted: Tensor, *, dim: int) -> Tensor:
    """Place per-block predictions after the leading known slots (no copy if none)."""
    if known.shape[dim] == 0:
        return predicted
    return torch.cat((known, predicted), dim=dim)
