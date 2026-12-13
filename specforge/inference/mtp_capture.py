"""Frozen, text-only native Qwen MTP features for the capture plugin."""

import torch
from torch import nn
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5RMSNorm,
    Qwen3_5TextModel,
    Qwen3_5TextRotaryEmbedding,
)

from specforge.checkpoint.tensors import TensorStore


class _FrozenMTPModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id
        )
        self.mtp = Qwen3_5TextModel(config)
        self.mtp.embed_tokens = nn.Identity()
        self.mtp.pre_fc_norm_embedding = Qwen3_5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mtp.pre_fc_norm_hidden = Qwen3_5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mtp.fc = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)

    def forward(self, input_ids, target_hidden):
        position_ids = torch.arange(
            input_ids.shape[1], device=input_ids.device, dtype=torch.long
        )[None]
        hidden = self.mtp.fc(
            torch.cat(
                [
                    self.mtp.pre_fc_norm_embedding(self.embed_tokens(input_ids)),
                    self.mtp.pre_fc_norm_hidden(target_hidden),
                ],
                dim=-1,
            )
        )
        return self.mtp(
            inputs_embeds=hidden, position_ids=position_ids, use_cache=False
        ).last_hidden_state


class FrozenMTPCapture:
    """Row a consumes token a and target state a-1; row zero is padding."""

    def __init__(self, model):
        self.model = model.eval().requires_grad_(False)

    @classmethod
    def from_pretrained(cls, path, *, device, dtype):
        native = AutoConfig.from_pretrained(path, trust_remote_code=False)
        text = getattr(native, "text_config", native)
        if text.model_type != "qwen3_5_text" or getattr(text, "num_experts", 0):
            raise ValueError(
                "mtp_hidden_states capture currently supports dense Qwen3.5/3.6 text MTP"
            )
        if getattr(text, "mtp_num_hidden_layers", 1) != 1:
            raise ValueError(
                "mtp_hidden_states capture requires a single native MTP layer"
            )
        if getattr(text, "mtp_use_dedicated_embeddings", False):
            raise ValueError("dedicated MTP embeddings are not supported")
        if text.rope_parameters.get("rope_type", "default") != "default":
            raise ValueError("mtp_hidden_states capture requires default native RoPE")
        text.num_hidden_layers = 1
        text.layer_types = ["full_attention"]
        text._attn_implementation = "sdpa"
        with torch.device("meta"):
            model = _FrozenMTPModel(text)
        store = TensorStore(path)
        embedding_key = next(
            (
                key
                for key in (
                    "model.language_model.embed_tokens.weight",
                    "model.embed_tokens.weight",
                )
                if key in store.metadata
            ),
            None,
        )
        if embedding_key is None:
            raise KeyError(f"no shared target embedding found in {path}")
        wanted = set(model.state_dict()) - {"embed_tokens.weight"}
        weights = {key: store.read(key) for key in wanted | {embedding_key}}
        weights["embed_tokens.weight"] = weights.pop(embedding_key)
        model.load_state_dict(weights, strict=True, assign=True)
        model.mtp.rotary_emb = Qwen3_5TextRotaryEmbedding(text)
        model.to(device=device, dtype=dtype)
        model.mtp.rotary_emb = Qwen3_5TextRotaryEmbedding(text, device=device)
        return cls(model)

    @torch.no_grad()
    def __call__(self, input_ids, target_hidden):
        if input_ids.ndim != 1 or target_hidden.ndim != 2:
            raise ValueError("MTP capture expects one unpadded text sequence")
        if len(input_ids) != len(target_hidden):
            raise ValueError("MTP input_ids and target hidden lengths differ")
        output = target_hidden.new_zeros(target_hidden.shape)
        if len(input_ids) > 1:
            output[1:] = self.model(input_ids[None, 1:], target_hidden[None, :-1])
        return output
