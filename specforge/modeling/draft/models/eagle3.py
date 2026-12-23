"""EAGLE3 composition with explicit initial-feature and recurrent-state inputs."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from transformers.utils import ModelOutput

from specforge.utils import get_local_device

from ..bindings import BoundLMHead
from ..hf_config import SpecForgeDraftConfig

RETRIEVAL_FACTOR_KEYS = frozenset(
    {"efficient_lm_head.weight", "efficient_lm_head_down_proj.weight"}
)
_SVD_CHUNK_ROWS = 16384


@torch.no_grad()
def compute_retrieval_svd(weight: Tensor, rank: int) -> tuple[Tensor, Tensor]:
    """Compute FP32 truncated SVD factors (up = U_r S_r, down = Vh_r) for a dense head.

    When vocabulary size exceeds hidden width, factorizes the [H, H] Gram matrix
    accumulated in chunks so peak temporary memory scales with H^2 instead of
    materializing a full [V, H] singular-vector matrix.
    """
    if weight.ndim != 2 or not 1 <= rank <= min(weight.shape):
        raise ValueError(
            "retrieval SVD rank must satisfy 1 <= rank <= min(weight.shape)"
        )
    if not torch.isfinite(weight).all():
        raise ValueError("cannot SVD-factorize a non-finite head")
    svd_device = weight.device if weight.device.type != "cpu" else get_local_device()
    vocab_size, hidden_size = weight.shape
    if vocab_size <= hidden_size:
        u, singular, vh = torch.linalg.svd(
            weight.to(device=svd_device, dtype=torch.float32), full_matrices=False
        )
        up = (
            (u[:, :rank] * singular[:rank])
            .to(device=weight.device, dtype=weight.dtype)
            .contiguous()
        )
        down = vh[:rank].to(device=weight.device, dtype=weight.dtype).contiguous()
        return up, down

    gram_dtype = torch.float64 if svd_device.type in ("cpu", "cuda") else torch.float32
    gram = torch.zeros((hidden_size, hidden_size), device=svd_device, dtype=gram_dtype)
    for start in range(0, vocab_size, _SVD_CHUNK_ROWS):
        chunk = weight[start : start + _SVD_CHUNK_ROWS].to(
            device=svd_device, dtype=torch.float32
        )
        gram.add_((chunk.T @ chunk).to(dtype=gram_dtype))
        del chunk
    _, eigenvectors = torch.linalg.eigh(gram)
    vr = eigenvectors[:, -rank:].flip(-1).to(dtype=torch.float32)
    del gram, eigenvectors

    up = torch.empty((vocab_size, rank), device=weight.device, dtype=weight.dtype)
    for start in range(0, vocab_size, _SVD_CHUNK_ROWS):
        end = min(start + _SVD_CHUNK_ROWS, vocab_size)
        chunk = weight[start:end].to(device=svd_device, dtype=torch.float32)
        up[start:end] = (chunk @ vr).to(device=weight.device, dtype=weight.dtype)
        del chunk
    down = vr.T.to(device=weight.device, dtype=weight.dtype).contiguous()
    return up, down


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
        head = spec.retrieval_head
        if head is not None and head.learned:
            self.efficient_lm_head_down_proj = nn.Linear(
                draft.hidden_size, head.rank, bias=False, device=device, dtype=dtype
            )
            self.efficient_lm_head = nn.Linear(
                head.rank, draft.vocab_size, bias=False, device=device, dtype=dtype
            )
        else:
            self.efficient_lm_head_down_proj = None
            self.efficient_lm_head = None
        self.post_init()

    def feedback_hidden(self, hidden: Tensor) -> Tensor:
        """State passed to the next rollout depth, separate from projection."""
        post_norm = self.backbone.layers[0].post_mlp_layernorm
        return post_norm(hidden) if post_norm is not None else hidden

    def head_hidden(self, hidden: Tensor) -> Tensor:
        """Normalize once before head projection when norm_output is False."""
        return (
            hidden
            if self.config.draft.spec_config.norm_output
            else self.backbone.final_norm(hidden)
        )

    def retrieval_projection(self, head_hidden: Tensor) -> dict[str, Tensor]:
        """Low-rank candidate scores from already-normalized head hidden states."""
        return {
            "logits": self.efficient_lm_head(
                self.efficient_lm_head_down_proj(head_hidden)
            )
        }

    def _dense_head_weight(self) -> Tensor:
        if isinstance(self.lm_head, BoundLMHead):
            return self.lm_head.bound_weight()
        return self.lm_head.weight

    def compute_logits(self, hidden: Tensor) -> Tensor:
        self.vocabulary.require_ready()
        hidden = self.head_hidden(hidden)
        if self.efficient_lm_head is None:
            return self.lm_head(hidden)
        k = self.config.draft.spec_config.retrieval_head.num_candidates
        scores = self.efficient_lm_head(self.efficient_lm_head_down_proj(hidden))
        flat_hidden = hidden.reshape(-1, hidden.shape[-1])
        flat_scores = scores.reshape(-1, scores.shape[-1])
        out = torch.full_like(flat_scores, torch.finfo(flat_scores.dtype).min)
        weight = self._dense_head_weight()
        for start in range(0, flat_hidden.shape[0], 128):
            end = start + 128
            chosen = flat_scores[start:end].topk(k, dim=-1).indices
            exact = torch.einsum(
                "nh,nkh->nk", flat_hidden[start:end].to(weight.dtype), weight[chosen]
            )
            out[start:end].scatter_(-1, chosen, exact.to(out.dtype))
        return out.reshape_as(scores)

    @torch.no_grad()
    def finalize_initialization(self, *, loaded_keys: frozenset[str]) -> None:
        head = self.config.draft.spec_config.retrieval_head
        if head is None or not head.learned:
            return
        required = set(self.state_dict()) - RETRIEVAL_FACTOR_KEYS
        required -= {f"{name}.weight" for name in self.config.draft.target_bindings}
        if not required <= loaded_keys:
            raise ValueError(
                "stage 2 requires a complete trained drafter: "
                f"{sorted(required - loaded_keys)}"
            )
        present = RETRIEVAL_FACTOR_KEYS & loaded_keys
        if present and present != RETRIEVAL_FACTOR_KEYS:
            raise ValueError("load both retrieval factors together")
        if present:
            return
        up, down = compute_retrieval_svd(self._dense_head_weight(), head.rank)
        self.efficient_lm_head.weight.copy_(up)
        self.efficient_lm_head_down_proj.weight.copy_(down)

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
        # EAGLE3 has one stage. The caller owns depth iteration and K/V lifetime.
        state = self.backbone.begin(
            torch.cat(
                (self.embed_tokens(input_ids).to(features.dtype), features), dim=-1
            ),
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
