"""Frozen, text-only native Qwen MTP features for the capture plugin."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5RMSNorm,
    Qwen3_5TextModel,
    Qwen3_5TextRotaryEmbedding,
)


class _TensorStore:
    def __init__(self, path):
        self.metadata = {}
        self.files = {}
        root = Path(path)
        weight_map = None
        if root.is_file():
            files = [root]
        else:
            index = root / "model.safetensors.index.json"
            if index.is_file():
                with index.open(encoding="utf-8") as handle:
                    weight_map = json.load(handle).get("weight_map")
                if (
                    not isinstance(weight_map, dict)
                    or not weight_map
                    or not all(
                        isinstance(key, str) and isinstance(filename, str)
                        for key, filename in weight_map.items()
                    )
                ):
                    raise ValueError(f"invalid checkpoint weight map: {index}")
                for filename in dict.fromkeys(weight_map.values()):
                    if Path(filename).name != filename:
                        raise ValueError(
                            f"checkpoint shard must be a file name: {filename!r}"
                        )
                for key, filename in weight_map.items():
                    self.metadata[key] = None
                    self.files[key] = root / filename
                files = []
            else:
                files = sorted(root.glob("*.safetensors"))
                if len(files) != 1:
                    raise FileNotFoundError(
                        f"expected one safetensors file or an indexed checkpoint in {root}"
                    )
        for file in files:
            with safe_open(file, framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    if key in self.metadata:
                        raise ValueError(f"duplicate checkpoint tensor: {key}")
                    self.metadata[key] = handle.get_slice(key).get_dtype()
                    self.files[key] = file
        if weight_map is not None and self.metadata.keys() != weight_map.keys():
            raise ValueError("checkpoint index and shard contents differ")

    def _dtype(self, key):
        if self.metadata[key] is None:
            with safe_open(self.files[key], framework="pt", device="cpu") as handle:
                self.metadata[key] = handle.get_slice(key).get_dtype()
        return self.metadata[key]

    def validate_unquantized(self, keys):
        for key in keys:
            if key not in self.metadata:
                raise ValueError(f"checkpoint is missing required MTP tensor: {key}")
            scales = tuple(
                key + suffix
                for suffix in ("_scale", "_scale_inv")
                if key + suffix in self.metadata
            )
            if self._dtype(key) not in {"F64", "F32", "F16", "BF16"} or scales:
                raise ValueError(
                    "frozen MTP capture does not support quantized weights or "
                    f"dequantization: {key} ({self._dtype(key)})"
                )

    def read(self, key):
        if key not in self.files:
            raise ValueError(f"checkpoint is missing required MTP tensor: {key}")
        with safe_open(self.files[key], framework="pt", device="cpu") as handle:
            return handle.get_tensor(key)


def _checkpoint_path(path, revision, download_dir):
    root = Path(path).expanduser()
    if root.exists():
        return root
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            path,
            revision=revision,
            cache_dir=download_dir,
            allow_patterns=["*.safetensors", "*.safetensors.index.json"],
        )
    )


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
    def from_pretrained(cls, path, *, device, dtype, revision=None, download_dir=None):
        native = AutoConfig.from_pretrained(
            path, revision=revision, cache_dir=download_dir, trust_remote_code=False
        )
        text = getattr(native, "text_config", native)
        if text.model_type != "qwen3_5_text" or getattr(text, "num_experts", 0):
            raise ValueError(
                "mtp_hidden_states capture currently supports dense Qwen3.5/3.6 text MTP"
            )
        if getattr(text, "mtp_num_hidden_layers", None) != 1:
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
        store = _TensorStore(_checkpoint_path(path, revision, download_dir))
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
        store.validate_unquantized(wanted | {embedding_key})
        weights = {key: store.read(key) for key in wanted | {embedding_key}}
        weights["embed_tokens.weight"] = weights.pop(embedding_key)
        model.load_state_dict(weights, strict=True, assign=True)
        model.mtp.rotary_emb = None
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
