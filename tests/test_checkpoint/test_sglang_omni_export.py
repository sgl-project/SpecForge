"""The speculators layout that SGLang-Omni loads, and what it cannot carry."""

import json
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from specforge.checkpoint import save_draft
from specforge.checkpoint.formats.sglang import convert_config
from specforge.checkpoint.formats.sglang.converters import serving_weights
from specforge.checkpoint.formats.sglang_omni import convert_to_speculators
from specforge.checkpoint.tensors import TensorStore
from specforge.cli import cli, main
from specforge.config.draft.attention import MLASpec
from specforge.config.draft.conv import GroupedCausalConvSpec
from specforge.config.draft.layer import LayerSpec
from specforge.config.draft.rope import DefaultRoPESpec
from specforge.export import CONVERTERS, EXPORT_MODES, export_to_sglang_omni
from specforge.loading import read_draft
from specforge.modeling import build_draft_model
from tests.test_checkpoint.test_loading import write_target
from tests.test_config.draft_fixtures import draft_config, narrow_draft_config
from tests.test_modeling.test_canonical_dflash2 import dflash2_config
from tests.test_modeling.test_canonical_domino import model_config as domino_config


def _dflash2(**spec):
    config = dflash2_config(bound=True)
    return replace(config, spec_config=replace(config.spec_config, **spec))


def _dflash_with_conv():
    base = draft_config()
    return replace(
        base,
        conv_configs={"grouped": GroupedCausalConvSpec(kernel_size=3, group_size=4)},
        layer_configs={
            "full_dense": LayerSpec(
                attention="full", mlp="dense", sublayer_conv="grouped"
            )
        },
    )


def _dflash_with_mla():
    return draft_config(
        attention_configs={
            "full": MLASpec(
                rope_parameters=None,
                num_attention_heads=4,
                q_lora_rank=16,
                kv_lora_rank=16,
                qk_nope_head_dim=4,
                qk_rope_head_dim=4,
                v_head_dim=8,
                attention_bias=False,
                is_causal=False,
                sliding_window=None,
                attention_dropout=0.0,
            )
        },
        rope_parameters=DefaultRoPESpec(
            interleaved=True, rope_theta=10000, partial_rotary_factor=1.0
        ),
    )


def _materialize_like_sglang_omni(source_config):
    """Mirror sglang_omni.speculative.dflash_draft.materialize_draft_checkpoint."""
    model_type = source_config["speculators_model_type"]
    assert model_type in ("dflash", "dflash2")
    assert source_config["sample_from_anchor"] is False
    draft_config_dict = {
        **source_config["transformer_layer_config"],
        "model_type": "qwen3",
        "architectures": ["ReducedVocabularyDFlashDraftModel"],
        "draft_vocab_size": source_config["draft_vocab_size"],
        "tie_word_embeddings": False,
        "dtype": source_config["dtype"],
        "dflash_config": {
            "target_layer_ids": [
                int(layer_id) - 1
                for layer_id in source_config["aux_hidden_state_layer_ids"]
            ],
            "mask_token_id": source_config["mask_token_id"],
            "block_size": source_config["block_size"],
            "sample_from_anchor": False,
        },
    }
    if source_config["sliding_window_non_causal"]:
        draft_config_dict["is_causal"] = False
    if model_type == "dflash2":
        draft_config_dict["architectures"] = ["DFlash2DraftModel"]
        draft_config_dict.pop("draft_vocab_size")
        for key in (
            "conv_kernel_size",
            "conv_group_size",
            "selector_rank",
            "selector_top_k",
        ):
            draft_config_dict["dflash_config"][key] = source_config[key]
    return draft_config_dict


def _export(root, config, *, target=None, dtype=torch.float32):
    model = build_draft_model(config, dtype=dtype)
    save_draft(model, root / "draft")
    argv = ["export", "--converter", "sglang_omni"]
    argv += ["--checkpoint", str(root / "draft"), "--output-dir", str(root / "omni")]
    if target is not None:
        argv += ["--target-model", str(target)]
    assert main(argv) == 0
    fields = json.loads((root / "omni" / "config.json").read_text())
    return model, fields, load_file(root / "omni" / "model.safetensors")


class SGLangOmniExportTest(unittest.TestCase):
    def test_dflash_ships_the_target_head_and_an_identity_mapping(self):
        config = draft_config()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = write_target(root / "target")
            model, fields, weights = _export(root, config, target=root / "target")
            with self.assertRaisesRegex(ValueError, "serving-only"):
                read_draft(root / "omni")
        expected = serving_weights(config, model.state_dict())
        self.assertEqual(weights.keys(), expected.keys() | {"lm_head.weight", "d2t"})
        for name, tensor in expected.items():
            self.assertTrue(torch.equal(weights[name], tensor), name)
        torch.testing.assert_close(weights["lm_head.weight"], target["lm_head.weight"])
        self.assertEqual(weights["d2t"].dtype, torch.long)
        self.assertEqual(weights["d2t"].tolist(), [0] * config.vocab_size)

        serving = convert_config(config)
        self.assertEqual(fields["speculators_model_type"], "dflash")
        self.assertEqual(fields["dtype"], "float32")
        self.assertFalse(fields["sample_from_anchor"])
        self.assertFalse(fields["sliding_window_non_causal"])
        self.assertEqual(fields["draft_vocab_size"], config.vocab_size)
        materialized = _materialize_like_sglang_omni(fields)
        self.assertEqual(
            materialized["architectures"], ["ReducedVocabularyDFlashDraftModel"]
        )
        for key, value in serving.items():
            if key not in ("architectures", "dflash_config"):
                self.assertEqual(materialized[key], value, key)
        for name in ("block_size", "mask_token_id", "target_layer_ids"):
            self.assertEqual(
                materialized["dflash_config"][name],
                serving["dflash_config"][name],
                name,
            )

    def test_dflash_resolves_tied_and_nested_omni_targets(self):
        config = draft_config()
        embed = torch.randn(64, 32)
        thinker_head = torch.randn(64, 32)
        cases = (
            (
                "tied_language_model",
                {
                    "model_type": "moss_transcribe_diarize",
                    "tie_word_embeddings": True,
                    "text_config": {
                        "hidden_size": 32,
                        "vocab_size": 64,
                        "num_hidden_layers": 128,
                    },
                },
                {"model.language_model.embed_tokens.weight": embed},
                embed,
            ),
            (
                "qwen3_asr_thinker",
                {
                    "model_type": "qwen3_asr",
                    "thinker_config": {
                        "text_config": {
                            "hidden_size": 32,
                            "vocab_size": 64,
                            "num_hidden_layers": 128,
                            "tie_word_embeddings": True,
                        }
                    },
                },
                {
                    "thinker.model.embed_tokens.weight": embed,
                    "thinker.lm_head.weight": thinker_head,
                },
                thinker_head,
            ),
        )
        for name, target_cfg, target_tensors, expected_head in cases:
            with self.subTest(name), TemporaryDirectory() as tmp:
                root = Path(tmp)
                target_dir = root / "target"
                target_dir.mkdir()
                (target_dir / "config.json").write_text(json.dumps(target_cfg))
                save_file(target_tensors, target_dir / "model.safetensors")

                model = build_draft_model(config, dtype=torch.bfloat16)
                save_draft(model, root / "draft")
                export_to_sglang_omni(
                    root / "draft", root / "omni", target_model=target_dir
                )
                fields = json.loads((root / "omni" / "config.json").read_text())
                weights = load_file(root / "omni" / "model.safetensors")
                self.assertEqual(fields["dtype"], "bfloat16")
                self.assertEqual(weights["lm_head.weight"].dtype, torch.bfloat16)
                torch.testing.assert_close(
                    weights["lm_head.weight"], expected_head.to(torch.bfloat16)
                )

    def test_dflash_rejects_mismatched_or_non_float_target_head(self):
        config = draft_config()
        cases = (
            ("padded_head", torch.randn(68, 32), "shape mismatch"),
            ("integer_head", torch.ones((64, 32), dtype=torch.int8), "floating-point"),
        )
        for name, head_tensor, message in cases:
            with self.subTest(name), TemporaryDirectory() as tmp:
                root = Path(tmp)
                write_target(root / "target", extra={"lm_head.weight": head_tensor})
                model = build_draft_model(config)
                save_draft(model, root / "draft")
                with (
                    patch.object(
                        TensorStore,
                        "read",
                        side_effect=AssertionError("unexpected tensor read"),
                    ),
                    self.assertRaisesRegex(ValueError, message),
                ):
                    export_to_sglang_omni(
                        root / "draft", root / "omni", target_model=root / "target"
                    )

    def test_dflash2_borrows_the_served_head(self):
        config = _dflash2(output_multiplier=1.0, final_logit_softcapping=None)
        with TemporaryDirectory() as tmp:
            model, fields, weights = _export(Path(tmp), config)
        self.assertEqual(
            weights.keys(), serving_weights(config, model.state_dict()).keys()
        )
        self.assertEqual(fields["speculators_model_type"], "dflash2")
        self.assertEqual(fields["dtype"], "float32")
        serving = convert_config(config)
        materialized = _materialize_like_sglang_omni(fields)
        self.assertEqual(materialized["architectures"], ["DFlash2DraftModel"])
        self.assertNotIn("draft_vocab_size", materialized)
        for name in (
            "block_size",
            "mask_token_id",
            "target_layer_ids",
            "conv_kernel_size",
            "conv_group_size",
            "selector_rank",
            "selector_top_k",
        ):
            self.assertEqual(
                materialized["dflash_config"][name],
                serving["dflash_config"][name],
                name,
            )

    def test_sliding_window_non_causal_flag(self):
        base_attn = draft_config().attention_configs["full"]
        non_causal_window = draft_config(
            attention_configs={
                "full": replace(base_attn, is_causal=False, sliding_window=8)
            }
        )
        causal_window = draft_config(
            attention_configs={
                "full": replace(base_attn, is_causal=True, sliding_window=8)
            }
        )
        mixed = draft_config(
            attention_configs={
                "slide": replace(base_attn, is_causal=True, sliding_window=8),
                "full": replace(base_attn, is_causal=False, sliding_window=None),
            },
            layer_configs={
                "slide_dense": LayerSpec(attention="slide", mlp="dense"),
                "full_dense": LayerSpec(attention="full", mlp="dense"),
            },
            layer_types=("slide_dense", "full_dense"),
        )
        for cfg, expected_flag, expected_is_causal in (
            (draft_config(), False, False),
            (non_causal_window, True, False),
            (causal_window, False, True),
            (mixed, False, None),
        ):
            fields = convert_to_speculators(cfg)
            self.assertIs(fields["sliding_window_non_causal"], expected_flag)
            self.assertIs(
                fields["transformer_layer_config"]["is_causal"], expected_is_causal
            )

    def test_a_dflash_draft_needs_its_target_before_reading_weights(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            save_draft(build_draft_model(draft_config()), root / "draft")
            with (
                patch.object(
                    TensorStore,
                    "read",
                    side_effect=AssertionError("unexpected tensor read"),
                ),
                self.assertRaisesRegex(ValueError, "requires --target-model"),
            ):
                export_to_sglang_omni(root / "draft", root / "omni")

    def test_export_option_constants_share_cli_choices_without_heavy_imports(self):
        params = {p.name: p for p in cli.commands["export"].params}
        self.assertEqual(tuple(params["converter"].type.choices), CONVERTERS)
        self.assertEqual(tuple(params["export_mode"].type.choices), EXPORT_MODES)
        probe = (
            "import sys; "
            "from specforge.export import CONVERTERS, EXPORT_MODES; "
            "assert 'torch' not in sys.modules, 'torch imported eagerly'; "
            "assert 'transformers' not in sys.modules, 'transformers imported eagerly'; "
            "assert 'sglang_omni' in CONVERTERS"
        )
        subprocess.run([sys.executable, "-c", probe], check=True)

    def test_settings_that_omni_would_ignore_are_rejected(self):
        for config, message in (
            (_dflash_with_conv(), "conv_kernel_size"),
            (_dflash_with_mla(), "attention_mode"),
            (_dflash2(final_logit_softcapping=None), "output_multiplier"),
            (_dflash2(output_multiplier=1.0), "final_logit_softcapping"),
            (narrow_draft_config(), "target_hidden_size"),
            (domino_config(bound=True), "DominoDraftModel"),
        ):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                convert_to_speculators(config)

        base_serving = convert_config(draft_config())
        base_serving["dflash_config"]["future_computational_knob"] = True
        with (
            patch(
                "specforge.checkpoint.formats.sglang_omni.convert_config",
                return_value=base_serving,
            ),
            self.assertRaisesRegex(
                ValueError,
                "unforwarded dflash_config fields.*future_computational_knob",
            ),
        ):
            convert_to_speculators(draft_config())


if __name__ == "__main__":
    unittest.main()
