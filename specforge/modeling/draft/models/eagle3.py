"""EAGLE3 composition with explicit initial-feature and recurrent-state inputs."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from transformers.utils import ModelOutput

from ..hf_config import SpecForgeDraftConfig
from ..layers.attention.kv import AttentionKV
from ..layers.inputs import LayerInputs
from ..pretrained import DraftPreTrainedModel
from .eagle_backbone import build_eagle_backbone
from .eagle_fusion import AuxiliaryFeatureProjection
from .registry import register_draft_model
from .tokens import build_token_modules
from .vocabulary import DraftVocabulary


@dataclass
class Eagle3Output(ModelOutput):
    hidden_states: Tensor | None = None
    logits: Tensor | None = None
    kv: AttentionKV | None = None


@register_draft_model
class Eagle3DraftModel(DraftPreTrainedModel):
    """Project target features once, or consume an already projected recurrent state.

    hidden_states follows norm_output and can feed the next rollout. Logits are
    normalized exactly once and use draft-vocabulary order. Token alignment,
    rollout scheduling, masks and positions are supplied by the caller. kv_prefix
    contains projected, rotated keys and values from previous depths; returned kv
    contains only this depth and stays attached to autograd. Position inputs cover
    only new tokens, while attention visibility covers prefix plus new tokens.
    """

    def __init__(
        self, config: SpecForgeDraftConfig, *, backend="eager", device=None, dtype=None
    ):
        super().__init__(config)
        draft, spec = config.draft, config.draft.spec_config
        self.backbone = build_eagle_backbone(
            draft, backend=backend, device=device, dtype=dtype
        )
        self.fusion = AuxiliaryFeatureProjection(
            spec.target_features,
            hidden_size=draft.hidden_size,
            normalize_features=spec.normalize_features,
            norm=draft.norm_config,
            device=device,
            dtype=dtype,
        )
        self.embed_tokens, self.lm_head = build_token_modules(
            draft, device=device, dtype=dtype
        )
        self.vocabulary = DraftVocabulary(
            vocab_size=draft.vocab_size,
            draft_vocab_size=draft.draft_vocab_size,
            device=device,
        )
        self.post_init()

    def compute_logits(self, hidden: Tensor) -> Tensor:
        self.vocabulary.require_ready()
        if not self.config.draft.spec_config.norm_output:
            hidden = self.backbone.final_norm(hidden)
        return self.lm_head(hidden)

    def new_rollout(self, backend, *, ring_group=None, ulysses_group=None):
        """Create a cache owned by one caller; it is never saved in model state.

        Args:
            backend: Configured attention backend name. "fa" and "usp" select
                the cached Flash/USP kernels; any other name selects the
                requested backend for the merged cache.
        """
        from ..layers.attention.gqa import GQAAttention
        from .eagle_rollout import EagleRollout

        attention = self.backbone.layers[0].self_attn
        if not isinstance(attention, GQAAttention):
            if backend in ("fa", "usp"):
                raise ValueError("cached Flash/USP requires GQA/MHA")
            raise ValueError("EAGLE3 rollout requires GQA/MHA attention")
        if backend in ("fa", "usp") and (
            not attention.config.is_causal
            or attention.config.sliding_window is not None
            or attention.config.attention_dropout != 0
        ):
            raise ValueError(
                "cached Flash/USP requires causal full attention without dropout"
            )
        return EagleRollout(
            self, backend, ring_group=ring_group, ulysses_group=ulysses_group
        )

    def forward(
        self,
        input_ids: Tensor,
        target_features: Tensor | None,
        layer_inputs: Sequence[LayerInputs],
        *,
        recurrent_hidden: Tensor | None = None,
        kv_prefix: AttentionKV | None = None,
        output_logits: bool = True,
    ) -> Eagle3Output:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must be [batch, sequence]")
        if type(output_logits) is not bool:
            raise TypeError("output_logits must be boolean")
        if (target_features is None) == (recurrent_hidden is None):
            raise ValueError(
                "provide exactly one of target_features and recurrent_hidden"
            )
        features = (
            self.fusion(target_features)
            if target_features is not None
            else recurrent_hidden
        )
        if features.shape != (*input_ids.shape, self.config.draft.hidden_size):
            raise ValueError(
                "features must align with input IDs and draft hidden width"
            )
        return self._decode_embeddings(
            self.embed_tokens(input_ids).to(features.dtype),
            features,
            layer_inputs,
            kv_prefix=kv_prefix,
            output_logits=output_logits,
        )

    def _decode_embeddings(
        self,
        embeddings: Tensor,
        features: Tensor,
        layer_inputs: Sequence[LayerInputs],
        *,
        kv_prefix: AttentionKV | None,
        output_logits: bool,
    ) -> Eagle3Output:
        """Run the shared decoder on aligned [batch, sequence, hidden] streams."""
        # EAGLE3 has one stage. The caller owns depth iteration and K/V lifetime.
        state = self.backbone.begin(
            torch.cat((embeddings, features), dim=-1),
            layer_inputs,
        )
        state = self.backbone.run_next_layer(state, kv_prefix=kv_prefix, output_kv=True)
        hidden = (
            self.backbone.finalize(state)
            if self.config.draft.spec_config.norm_output
            else self.backbone.residual.reduce(state.hidden)
        )
        return Eagle3Output(
            hidden_states=hidden,
            kv=state.layer_output.kv,
            logits=self.compute_logits(hidden) if output_logits else None,
        )
