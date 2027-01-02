"""DFlare layer-wise fusion and heterogeneous K/V (arXiv:2606.02091, §4.1–2)."""

from collections.abc import Sequence
from dataclasses import replace

import torch
from torch import Tensor, nn

from ..hf_config import SpecForgeDraftConfig
from ..layers import GQAAttention, build_component
from ..layers.inputs import LayerInputs
from ..pretrained import DraftPreTrainedModel
from .assembly import build_decoder_backbone
from .dflash import DFlashOutput
from .registry import register_draft_model
from .tokens import build_token_modules


class AdaptiveLayerFusion(nn.Module):
    """Each draft layer learns a distribution over the ordered target layers."""

    def __init__(self, draft, *, device=None, dtype=None):
        super().__init__()
        features = draft.spec_config.target_features
        self.input_size = features.input_width()
        self.weights = nn.Parameter(
            torch.empty(
                draft.num_hidden_layers,
                len(features.target_layer_ids),
                device=device,
                dtype=dtype,
            )
        )
        self.hidden_norm = build_component(
            "norm",
            draft.norm_config,
            hidden_size=draft.hidden_size,
            device=device,
            dtype=dtype,
        )

    @torch.no_grad()
    def reset_draft_parameters(self, *, initializer_range):
        if getattr(self.weights, "_is_hf_initialized", False):
            return
        # AngelSlim starts each row biased toward a corresponding target depth.
        depth, count = self.weights.shape
        rows = torch.arange(depth, device=self.weights.device)
        self.weights.zero_()
        self.weights[rows, rows * count // depth] = 2.0

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim != 3 or features.size(-1) != self.input_size:
            raise ValueError("expected [batch, context, concatenated_width]")
        states = features.unflatten(-1, (self.weights.size(1), -1))
        probs = self.weights.softmax(dim=-1)
        return self.hidden_norm(torch.einsum("bsth,dt->bsdh", states, probs))


@register_draft_model
class DFlareDraftModel(DraftPreTrainedModel):
    """Stateless block forward. The caller supplies positions and visibility."""

    _no_split_modules = ["DecoderLayer"]

    def __init__(
        self, config: SpecForgeDraftConfig, *, backend="eager", device=None, dtype=None
    ):
        super().__init__(config)
        draft = config.draft
        spec = draft.spec_config
        if (
            spec.mtp is not None
            or spec.target_features.hidden_size != draft.hidden_size
        ):
            raise ValueError("DFlare requires equal target and draft widths and no MTP")
        self.backbone = build_decoder_backbone(
            draft, backend=backend, device=device, dtype=dtype
        )
        for layer in self.backbone.layers:
            attn = layer.self_attn
            if not isinstance(attn, GQAAttention):
                raise ValueError("DFlare requires GQA attention")
            for name in ("k_proj", "v_proj"):
                proj = getattr(attn, name)
                setattr(
                    attn,
                    name + "_target",
                    nn.Linear(
                        proj.in_features,
                        proj.out_features,
                        bias=proj.bias is not None,
                        device=device,
                        dtype=dtype,
                    ),
                )
        self.fusion = AdaptiveLayerFusion(draft, device=device, dtype=dtype)
        self.embed_tokens, self.lm_head = build_token_modules(
            draft, device=device, dtype=dtype
        )
        self.post_init()

    def forward(
        self,
        input_ids: Tensor,
        target_features: Tensor,
        layer_inputs: Sequence[LayerInputs],
        *,
        output_logits: bool = True,
    ) -> DFlashOutput:
        if input_ids.ndim != 2 or len(layer_inputs) != self.backbone.num_layers:
            raise ValueError(
                "expected [batch, draft_sequence] IDs and one input per layer"
            )
        if any(entry.target_context is not None for entry in layer_inputs):
            raise ValueError("target_context must be computed by DFlare fusion")
        contexts = self.fusion(target_features).unbind(2)
        prepared = [
            replace(entry, target_context=context)
            for entry, context in zip(layer_inputs, contexts)
        ]
        hidden, routing = self.backbone(
            self.embed_tokens(input_ids), prepared, return_routing=True
        )
        return DFlashOutput(
            hidden_states=hidden,
            logits=self.compute_logits(hidden) if output_logits else None,
            expert_routing=routing,
        )
