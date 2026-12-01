"""DFlash2 composition with sublayer convolutions and a candidate selector."""

from collections.abc import Sequence
from dataclasses import dataclass

from torch import Tensor
from transformers.utils import ModelOutput

from ..heads.candidate_selector import CandidateSelector
from ..hf_config import SpecForgeDraftConfig
from ..layers.inputs import LayerInputs
from ..pretrained import DraftPreTrainedModel
from .assembly import build_target_context_modules
from .context import prepare_context_inputs
from .registry import register_draft_model
from .unary_logits import transform_unary_logits, unary_logits_transform_is_identity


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
        return unary_logits_transform_is_identity(self.config.draft.spec_config)

    def transform_unary_logits(self, logits: Tensor) -> Tensor:
        return transform_unary_logits(logits, self.config.draft.spec_config)

    def compute_logits(self, hidden: Tensor) -> Tensor:
        return self.transform_unary_logits(self.lm_head(hidden))

    def forward(
        self,
        input_ids: Tensor,
        target_features: Tensor,
        layer_inputs: Sequence[LayerInputs],
        *,
        output_logits: bool = True,
    ) -> DFlash2Output:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must be [batch, draft_sequence]")
        if type(output_logits) is not bool:
            raise TypeError("output_logits must be boolean")
        prepared = prepare_context_inputs(
            self.fusion,
            target_features,
            layer_inputs,
            num_layers=self.backbone.num_layers,
        )
        hidden = self.backbone(self.embed_tokens(input_ids), prepared)
        logits = self.compute_logits(hidden) if output_logits else None
        return DFlash2Output(hidden_states=hidden, logits=logits)
