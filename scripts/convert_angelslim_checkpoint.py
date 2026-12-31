"""Convert an AngelSlim QwenDFlareDraftModel directory to a native draft artifact.

The target embedding and LM head remain external bindings. Only the draft
decoder, layer mixture and norms are stored in the checkpoint.
"""

import argparse
from pathlib import Path

import torch

from specforge.checkpoint import TensorStore
from specforge.checkpoint.draft_dir import write_artifact
from specforge.checkpoint.resolve import read_json
from specforge.config.draft import DraftConfig
from specforge.config.draft.architecture import DFlashSpec
from specforge.config.draft.architecture.block import AnchoredBlockSpec
from specforge.config.draft.architecture.features import TargetFeatureSpec
from specforge.config.draft.attention import GQASpec
from specforge.config.draft.layer import LayerSpec
from specforge.config.draft.logits import NoLogitTransformSpec
from specforge.config.draft.mlp import DenseFFNSpec
from specforge.config.draft.norm import RMSNormSpec
from specforge.config.draft.residual import StandardResidualSpec
from specforge.config.draft.rope import DefaultRoPESpec
from specforge.modeling import build_draft_model
from specforge.modeling.draft.hf_config import SpecForgeDraftConfig


def draft_config(source):
    if (
        source.get("architectures") != ["QwenDFlareDraftModel"]
        or source.get("model_type") != "qwen3"
    ):
        raise ValueError("expected AngelSlim QwenDFlareDraftModel (qwen3)")
    depth = source["num_hidden_layers"]
    if (
        source.get("use_sliding_window")
        or source.get("layer_types", ["full_attention"] * depth)
        != ["full_attention"] * depth
    ):
        raise ValueError("only full attention is supported")
    rope = source.get("rope_parameters") or source.get("rope_scaling") or {}
    if (
        rope.get("rope_type", rope.get("type", "default")) != "default"
        or rope.get("partial_rotary_factor", 1.0) != 1.0
    ):
        raise ValueError("only default full-width RoPE is supported")
    features = source["dflash_config"]
    width = source["hidden_size"]
    return DraftConfig(
        architecture="DFlareDraftModel",
        hidden_size=width,
        vocab_size=source["vocab_size"],
        draft_vocab_size=source["vocab_size"],
        max_position_embeddings=source["max_position_embeddings"],
        initializer_range=source.get("initializer_range", 0.02),
        tie_word_embeddings=False,
        attention_configs={
            "full": GQASpec(
                qk_norm_position="before_rope",
                qk_norm_scope="head",
                qk_norm_config=None,
                rope_parameters=None,
                num_attention_heads=source["num_attention_heads"],
                num_key_value_heads=source["num_key_value_heads"],
                head_dim=source.get("head_dim", width // source["num_attention_heads"]),
                qk_norm=True,
                attention_bias=source.get("attention_bias", False),
                output_gate=False,
                is_causal=False,
                sliding_window=None,
                attention_dropout=source.get("attention_dropout", 0.0),
            )
        },
        mlp_configs={
            "dense": DenseFFNSpec(
                intermediate_size=source["intermediate_size"],
                hidden_act=source["hidden_act"],
            )
        },
        conv_configs={},
        layer_configs={"full_dense": LayerSpec(attention="full", mlp="dense")},
        layer_types=("full_dense",) * depth,
        norm_config=RMSNormSpec(
            has_weight=True, eps=source["rms_norm_eps"], weight_offset=0
        ),
        residual_config=StandardResidualSpec(),
        rope_parameters=DefaultRoPESpec(
            interleaved=False,
            rope_theta=rope.get("rope_theta", source.get("rope_theta", 10000)),
            partial_rotary_factor=1.0,
        ),
        spec_config=DFlashSpec(
            block=AnchoredBlockSpec(block_size=source["block_size"], shift_label=False),
            target_features=TargetFeatureSpec(
                hidden_size=width,
                mask_token_id=features["mask_token_id"],
                target_layer_ids=tuple(features["target_layer_ids"]),
                hidden_source=None,
            ),
            mtp=None,
        ),
        target_bindings=("embed_tokens", "lm_head"),
        target_logit_transform=NoLogitTransformSpec(),
    )


def source_key(name):
    if name.startswith("backbone.layers."):
        return name.removeprefix("backbone.")
    return {
        "backbone.final_norm.weight": "norm.weight",
        "fusion.weights": "layer_fusion_weights",
        "fusion.hidden_norm.weight": "hidden_norm.weight",
    }[name]


def convert(checkpoint, output_dir, *, dry_run=False, verify=False):
    config = draft_config(read_json(checkpoint / "config.json"))
    store = TensorStore(checkpoint)
    expected = build_draft_model(config, device="meta").state_dict()
    mapping = {key: source_key(key) for key in expected}
    missing = set(mapping.values()) - store.metadata.keys()
    unexpected = store.metadata.keys() - set(mapping.values())
    if missing or unexpected:
        raise ValueError(
            f"missing keys: {sorted(missing)}, unexpected keys: {sorted(unexpected)}"
        )
    for name, key in mapping.items():
        info = store.metadata[key]
        if info.shape != expected[name].shape or info.dtype not in (
            torch.float32,
            torch.float16,
            torch.bfloat16,
        ):
            raise ValueError(
                f"invalid tensor {key}: {info}, expected shape {expected[name].shape}"
            )
    if dry_run:
        print(f"Validated {len(mapping)} tensors without writing")
        return
    state = {name: store.read(key) for name, key in mapping.items()}
    write_artifact(
        output_dir,
        SpecForgeDraftConfig(config).to_dict(),
        state,
        max_shard_size=sum(t.nbytes for t in state.values()),
    )
    if verify:
        restored = SpecForgeDraftConfig.from_json_file(output_dir / "config.json")
        saved = TensorStore(output_dir)
        if restored.draft != config or saved.metadata.keys() != state.keys():
            raise ValueError("configuration or keys changed during conversion")
        for name, tensor in state.items():
            torch.testing.assert_close(saved.read(name), tensor, atol=0, rtol=0)
        print(f"Verified {len(state)} tensors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--verify", action="store_true")
    convert(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
