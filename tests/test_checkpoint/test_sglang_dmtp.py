"""Tests for bidirectional sglang-dmtp (Qwen4 / DFlash2) <-> SpecForge canonical converter."""

import copy
import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch
import yaml
from safetensors.torch import save_file

from scripts.convert_dmtp_checkpoint import (
    export_dmtp_checkpoint,
    import_dmtp_checkpoint,
)
from scripts.convert_dmtp_checkpoint import main as cli_main
from specforge.checkpoint import save_draft
from specforge.checkpoint.formats.sglang.converters import serving_weights
from specforge.checkpoint.formats.sglang.dmtp import (
    canonical_state_to_dmtp,
    dmtp_config_to_draft_config,
    dmtp_state_to_canonical,
    draft_config_to_dmtp_config,
    pack_gated_q_proj,
    unpack_gated_q_proj,
)
from specforge.checkpoint.resolve import target_configuration
from specforge.config.draft.architecture import MTPConditioningSpec
from specforge.config.draft.codec import parse_draft
from specforge.config.draft.codec.target import resolve_target_logits, validate_target
from specforge.config.draft.conv import GroupedCausalConvSpec
from specforge.config.draft.layer import LayerSpec
from specforge.config.draft.logits import MuPLogitTransformSpec, NoLogitTransformSpec
from specforge.config.draft.norm import RMSNormSpec
from specforge.config.draft.residual import GatedHCResidualSpec, StandardResidualSpec
from specforge.config.draft.rope import LinearRoPESpec, MultiAxisRoPESpec
from specforge.loading import load_draft, read_draft
from specforge.modeling import build_draft_model
from specforge.modeling.draft.layers import build_component
from tests.test_checkpoint.test_loading import write_target
from tests.test_modeling.test_canonical_dflash2 import dflash2_config
from tests.test_modeling.test_mtp_conditioning import _simple_entries


def _variant_config(variant: str):
    base = dflash2_config(bound=True)
    attn = base.attention_configs["full"]
    spec = replace(
        base.spec_config, output_multiplier=1.0, final_logit_softcapping=None
    )
    if variant == "qwen4":
        attns = {
            "sliding_attention": replace(attn, sliding_window=17, output_gate=True),
            "full_attention": replace(attn, sliding_window=None, output_gate=True),
        }
        return replace(
            base,
            attention_configs=attns,
            mlp_configs={"default": base.mlp_configs["dense"]},
            conv_configs={
                "default": GroupedCausalConvSpec(kernel_size=2, group_size=8)
            },
            layer_configs={
                n: LayerSpec(
                    attention=n,
                    mlp="default",
                    sublayer_conv="default",
                    mlp_output_clip=1000.0,
                )
                for n in attns
            },
            layer_types=("sliding_attention", "full_attention"),
            norm_config=RMSNormSpec(eps=1e-6, weight_offset=1, has_weight=True),
            residual_config=GatedHCResidualSpec(
                num_streams=4,
                lowrank=16,
                rms_eps=1e-6,
                per_branch_norm=True,
                weight_offset=1,
                final_mixer=True,
            ),
            rope_parameters=MultiAxisRoPESpec(
                rope_theta=1e7,
                partial_rotary_factor=1.0,
                interleaved=False,
                mrope_section=(2, 1, 1),
                mrope_interleaved=True,
            ),
            spec_config=replace(
                spec,
                target_features=replace(
                    spec.target_features, hidden_source="post_next_hc_mix"
                ),
                mtp=MTPConditioningSpec(
                    hidden_size=base.hidden_size,
                    conditioning="residual_lowrank_linear_rmsnorm",
                    residual_rank=8,
                    residual_eps=1e-6,
                    drop_anchor=False,
                ),
            ),
        )
    attns = {"swa_block": replace(attn, sliding_window=17), "full_block": attn}
    return replace(
        base,
        attention_configs=attns,
        mlp_configs={"default": base.mlp_configs["dense"]},
        conv_configs={"default": GroupedCausalConvSpec(kernel_size=2, group_size=8)},
        layer_configs={
            n: LayerSpec(
                attention=n,
                mlp="default",
                sublayer_conv="default",
                mlp_output_clip=None,
            )
            for n in attns
        },
        layer_types=("swa_block", "full_block"),
        norm_config=RMSNormSpec(eps=1e-6, weight_offset=0, has_weight=True),
        residual_config=StandardResidualSpec(),
        spec_config=replace(spec, mtp=None),
    )


def _qwen4_golden() -> dict:
    return dict(
        architectures=["DFlash2DraftModel"],
        model_type="qwen3",
        hidden_size=2048,
        intermediate_size=512,
        vocab_size=248320,
        num_hidden_layers=5,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        rms_norm_eps=1e-6,
        rope_theta=1e7,
        partial_rotary_factor=0.25,
        rope_scaling=dict(
            rope_type="default", mrope_section=[11, 11, 10], mrope_interleaved=True
        ),
        layer_types=["sliding_attention"] * 4 + ["full_attention"],
        sliding_window=2049,
        dflash_config=dict(
            block_size=8,
            mask_token_id=248280,
            swa_window_size=2048,
            target_layer_ids=[0, 10, 20, 30, 39],
            target_hidden_source="post_next_hc_mix",
            target_hidden_size=2048,
            conv_kernel_size=2,
            conv_group_size=16,
            selector_rank=256,
            selector_top_k=16,
            use_attn_output_gate=True,
            clip_mlp_output=1000.0,
            zero_centered_gamma=dict(block_norms=True, hidden_norm=True, hc_norm=True),
            use_hc=True,
            hc_count=4,
            hc_lowrank=256,
            hc_method="gated_residual_simple",
            mtp=True,
            mtp_prefix=True,
            mtp_t1_residual=True,
            mtp_t1_residual_type="frozen_t1_lowrank_rmsnorm",
            mtp_t1_residual_rank=128,
            mtp_t1_residual_eps=1e-5,
            mtp_t1_residual_norm_zero_centered_gamma=False,
        ),
    )


def _set_path(obj: dict, path: str, value) -> None:
    keys = path.split(".")
    for k in keys[:-1]:
        obj = obj[k]
    obj[keys[-1]] = value


class SGLangDMTPConverterTest(unittest.TestCase):
    def test_pack_and_unpack_gated_q_proj_matches_gqa_attention(self):
        torch.manual_seed(0)
        cfg = _variant_config("qwen4")
        attn_spec = replace(cfg.attention_configs["full_attention"], qk_norm=False)
        attn = build_component(
            "attention",
            attn_spec,
            input_size=cfg.hidden_size,
            hidden_size=cfg.hidden_size,
            norm=cfg.norm_config,
            rope=cfg.rope_parameters,
            backend="sdpa",
            dtype=torch.float64,
        )
        nh, hd = attn_spec.num_attention_heads, attn_spec.head_dim
        q_w = torch.randn(nh * hd, cfg.hidden_size, dtype=torch.float64)
        g_w = torch.randn(nh * hd, cfg.hidden_size, dtype=torch.float64)
        packed = pack_gated_q_proj(q_w, g_w, num_heads=nh, head_dim=hd)
        q_back, g_back = unpack_gated_q_proj(packed, num_heads=nh, head_dim=hd)
        torch.testing.assert_close(q_back, q_w, rtol=0, atol=0)
        torch.testing.assert_close(g_back, g_w, rtol=0, atol=0)
        with torch.no_grad():
            attn.q_proj.weight.copy_(packed)
            x = torch.randn(2, 5, cfg.hidden_size, dtype=torch.float64)
            q_out, g_out = attn.project_query(x)
            q_ref = (
                torch.nn.functional.linear(x, q_w).view(2, 5, nh, hd).transpose(1, 2)
            )
            g_ref = torch.nn.functional.linear(x, g_w)
        torch.testing.assert_close(q_out, q_ref, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(g_out, g_ref, atol=1e-12, rtol=1e-12)

    def test_save_draft_export_import_load_draft_roundtrip(self):
        for variant in ("qwen4", "plain_dflash2"):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as tmp:
                torch.manual_seed(42)
                root, cfg = Path(tmp), _variant_config(variant)
                model = build_draft_model(cfg, backend="sdpa", dtype=torch.bfloat16)
                if model.mtp_fusion is not None:
                    with torch.no_grad():
                        for p in model.mtp_fusion.parameters():
                            p.normal_(0.0, 0.1)
                src, dmtp, re_dir, tgt = (
                    root / "src",
                    root / "dmtp",
                    root / "re",
                    root / "tgt",
                )
                save_draft(model, src)
                write_target(tgt)

                dmtp_cfg = export_dmtp_checkpoint(src, dmtp, target_model=tgt)
                self.assertEqual(dmtp_cfg["torch_dtype"], "bfloat16")
                self.assertEqual(dmtp_cfg["architectures"], ["DFlash2DraftModel"])
                self.assertEqual(
                    dmtp_cfg["layer_types"], ["sliding_attention", "full_attention"]
                )
                self.assertEqual(
                    (
                        dmtp_cfg["sliding_window"],
                        dmtp_cfg["dflash_config"]["swa_window_size"],
                    ),
                    (17, 16),
                )
                with self.assertRaisesRegex(ValueError, "serving-only"):
                    read_draft(dmtp)

                re_cfg = import_dmtp_checkpoint(dmtp, re_dir)
                meta = json.loads((re_dir / "config.json").read_text())
                self.assertEqual(
                    meta["specforge_artifact"], {"format": "specforge", "version": 1}
                )
                if variant == "qwen4":
                    self.assertEqual(re_cfg, cfg)

                orig = load_draft(src, target=tgt, backend="sdpa", dtype=torch.bfloat16)
                re = load_draft(
                    re_dir, target=tgt, backend="sdpa", dtype=torch.bfloat16
                )
                self.assertEqual(orig.state_dict().keys(), re.state_dict().keys())
                for k, v in orig.state_dict().items():
                    torch.testing.assert_close(re.state_dict()[k], v, rtol=0, atol=0)

                ids = torch.arange(8)[None] % cfg.vocab_size
                feats = torch.randn(
                    1,
                    8,
                    cfg.spec_config.target_features.input_width(),
                    dtype=torch.bfloat16,
                )
                mtp_f = (
                    torch.randn(1, 1, cfg.hidden_size, dtype=torch.bfloat16)
                    if cfg.spec_config.mtp
                    else None
                )
                entries = _simple_entries(re_cfg, ctx_len=8, query_len=8)
                with torch.no_grad():
                    torch.testing.assert_close(
                        orig(ids, feats, entries, mtp_features=mtp_f).hidden_states,
                        re(ids, feats, entries, mtp_features=mtp_f).hidden_states,
                        rtol=0,
                        atol=0,
                    )

    def test_import_checks_all_shift_flags(self):
        raw = _qwen4_golden()
        raw["dflash_config"].update(sample_from_anchor=False, shift_label=False)
        raw.update(sample_from_anchor=False, shift_label=False)
        self.assertFalse(dmtp_config_to_draft_config(raw).spec_config.block.shift_label)
        for path in (
            "dflash_config.sample_from_anchor",
            "dflash_config.shift_label",
            "sample_from_anchor",
            "shift_label",
        ):
            with self.subTest(path=path):
                bad = copy.deepcopy(raw)
                _set_path(bad, path, True)
                with self.assertRaisesRegex(ValueError, "shift_label=True"):
                    dmtp_config_to_draft_config(bad)

    def test_qwen4_golden_contract_and_key_guards(self):
        q4 = _qwen4_golden()
        q4_cfg = dmtp_config_to_draft_config(q4)
        self.assertEqual(
            (q4_cfg.spec_config.mtp.residual_rank, q4_cfg.spec_config.mtp.residual_eps),
            (128, 1e-5),
        )
        self.assertEqual(
            q4_cfg.attention_configs["sliding_attention"].sliding_window, 2049
        )
        q4_out = draft_config_to_dmtp_config(q4_cfg, num_target_layers=40)
        q4_protocol = q4_cfg.spec_config.protocol
        self.assertNotIn("sample_from_anchor", q4_out["dflash_config"])
        self.assertEqual(
            (
                q4_out["architectures"],
                q4_out["model_type"],
                q4_out["rope_scaling"]["rope_type"],
                q4_out["sliding_window"],
                q4_out["dflash_config"]["swa_window_size"],
                q4_out["dflash_config"]["dflash_proposal_token_count"],
                q4_out["dflash_config"]["total_proposal_token_count"],
            ),
            (
                ["DFlash2DraftModel"],
                "qwen3",
                "default",
                2049,
                2048,
                q4_protocol.num_draft_tokens,
                q4_protocol.verify_window,
            ),
        )
        self.assertEqual(dmtp_config_to_draft_config(q4_out), q4_cfg)

        for pattern, path, val in (
            (
                "mismatched DMTP norm centering",
                "dflash_config.zero_centered_gamma.hidden_norm",
                False,
            ),
            ("inconsistent sliding_window", "sliding_window", 2048),
            ("unsupported DMTP RoPE", "rope_scaling.rope_type", "mrope"),
            (
                "only Qwen4 frozen_t1_lowrank_rmsnorm",
                "dflash_config.mtp_t1_residual_type",
                "linear",
            ),
            (
                "only Qwen4 frozen_t1_lowrank_rmsnorm",
                "dflash_config.mtp_t1_fusion",
                True,
            ),
            (
                "mtp_t1_residual_norm_zero_centered_gamma",
                "dflash_config.mtp_t1_residual_norm_zero_centered_gamma",
                True,
            ),
            ("attention_bias=True", "attention_bias", True),
            ("tie_word_embeddings=True", "tie_word_embeddings", True),
            ("hidden_act='silu'", "hidden_act", "gelu"),
            ("shift_label=True", "dflash_config.sample_from_anchor", True),
            ("shift_label=True", "dflash_config.shift_label", True),
            (
                "dflash_proposal_token_count",
                "dflash_config.dflash_proposal_token_count",
                7,
            ),
            (
                "total_proposal_token_count",
                "dflash_config.total_proposal_token_count",
                9,
            ),
            (
                "scored_query_slots",
                "dflash_config.scored_query_slots",
                [1, 2, 3, 4, 5, 6],
            ),
        ):
            with self.subTest(import_reject=pattern):
                bad = copy.deepcopy(q4)
                _set_path(bad, path, val)
                with self.assertRaisesRegex(ValueError, pattern):
                    dmtp_config_to_draft_config(bad)

        cfg = _variant_config("qwen4")
        for pattern, bad_cfg in (
            (
                "only 'residual_lowrank_linear_rmsnorm'",
                replace(
                    cfg,
                    spec_config=replace(
                        cfg.spec_config,
                        mtp=MTPConditioningSpec(
                            hidden_size=cfg.hidden_size,
                            conditioning="residual_fusion",
                            residual_rank=None,
                            residual_eps=None,
                            drop_anchor=False,
                        ),
                    ),
                ),
            ),
            (
                "GatedHC requires weight_offset=1",
                replace(
                    cfg, residual_config=replace(cfg.residual_config, weight_offset=0)
                ),
            ),
            (
                "unsupported RoPE config",
                replace(
                    cfg,
                    rope_parameters=LinearRoPESpec(
                        rope_theta=10000.0,
                        partial_rotary_factor=1.0,
                        interleaved=False,
                        factor=2.0,
                    ),
                ),
            ),
            (
                "target_logit_transform",
                replace(
                    cfg, target_logit_transform=MuPLogitTransformSpec(multiplier=2.0)
                ),
            ),
            (
                "shift_label=True",
                replace(
                    cfg,
                    spec_config=replace(
                        cfg.spec_config,
                        block=replace(cfg.spec_config.block, shift_label=True),
                    ),
                ),
            ),
            (
                "shift_label=True",
                replace(
                    _variant_config("plain"),
                    spec_config=replace(
                        _variant_config("plain").spec_config,
                        block=replace(
                            _variant_config("plain").spec_config.block, shift_label=True
                        ),
                    ),
                ),
            ),
        ):
            with (
                self.subTest(export_reject=pattern),
                self.assertRaisesRegex(ValueError, pattern),
            ):
                draft_config_to_dmtp_config(bad_cfg)

    def test_sharded_import_weight_validation_and_cli(self):
        cfg = _variant_config("qwen4")
        model = build_draft_model(cfg, backend="sdpa", dtype=torch.bfloat16)
        bound = {f"{b}.weight" for b in cfg.target_bindings}
        owned = {
            k: v.detach().cpu() for k, v in model.state_dict().items() if k not in bound
        }
        dmtp_state = canonical_state_to_dmtp(owned, cfg)
        dmtp_cfg = draft_config_to_dmtp_config(cfg, num_target_layers=40)

        keys = sorted(dmtp_state)
        mid = len(keys) // 2
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sharded, imp_dir, cli_dmtp, cli_re = (
                root / "sharded",
                root / "imp",
                root / "cli_dmtp",
                root / "cli_re",
            )
            sharded.mkdir()
            (sharded / "config.json").write_text(json.dumps(dmtp_cfg))
            save_file(
                {k: dmtp_state[k] for k in keys[:mid]},
                str(sharded / "model-00001-of-00002.safetensors"),
            )
            save_file(
                {k: dmtp_state[k] for k in keys[mid:]},
                str(sharded / "model-00002-of-00002.safetensors"),
            )
            wmap = {
                k: f"model-0000{1 if i < mid else 2}-of-00002.safetensors"
                for i, k in enumerate(keys)
            }
            (sharded / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": wmap})
            )
            self.assertEqual(import_dmtp_checkpoint(sharded, imp_dir), cfg)
            with self.assertRaisesRegex(ValueError, "outside source"):
                import_dmtp_checkpoint(sharded, sharded / "nested")

            bad_dir = root / "bad_weight"
            bad_dir.mkdir()
            (bad_dir / "config.json").write_text(json.dumps(dmtp_cfg))
            save_file(
                {**dmtp_state, "fc.weight": torch.zeros(1, 1, dtype=torch.bfloat16)},
                str(bad_dir / "model.safetensors"),
            )
            with self.assertRaises(ValueError):
                import_dmtp_checkpoint(bad_dir, root / "bad_out")

            cli_main(["export", "--input", str(imp_dir), "--output", str(cli_dmtp)])
            cli_main(["import", "--input", str(cli_dmtp), "--output", str(cli_re)])
            self.assertEqual(read_draft(cli_re).config, cfg)

    def test_published_qwen4_dflash2_config_imports_as_preset(self):
        # config.json of RadixArk/Qwen4-35B-A3B-Dflash2 at cb9d9b2: a SpecForge
        # SGLang artifact (converter_version 1), not an sglang-dmtp export
        root = Path(__file__).resolve().parents[2]
        published = json.loads(
            (
                root / "tests/fixtures/serving_configs/qwen4-35b-a3b-dflash2.json"
            ).read_text()
        )
        raw_preset = yaml.safe_load(
            (
                root / "specforge/config/draft/presets/qwen4-35b-a3b-dflash2.yaml"
            ).read_text()
        )
        preset = parse_draft(raw_preset, target_config=None)
        self.assertEqual(dmtp_config_to_draft_config(published), preset)

        with tempfile.TemporaryDirectory() as tmp:
            target_dir = Path(tmp)
            (target_dir / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["Qwen4MoeForConditionalGeneration"],
                        "model_type": "qwen4_moe",
                        "tie_word_embeddings": False,
                        "text_config": {
                            "model_type": "qwen4_moe_text",
                            "hidden_size": 2048,
                            "vocab_size": 248320,
                            "num_hidden_layers": 40,
                            "tie_word_embeddings": False,
                        },
                    }
                )
            )
            target = target_configuration(target_dir)

        self.assertEqual(resolve_target_logits(target), NoLogitTransformSpec())
        self.assertEqual(parse_draft(raw_preset, target_config=target), preset)
        validate_target(preset, target)

        model = build_draft_model(
            preset, backend="sdpa", device="meta", dtype=torch.bfloat16
        )
        bound = {f"{b}.weight" for b in preset.target_bindings}
        owned = {k: v for k, v in model.state_dict().items() if k not in bound}
        owned_shapes = {k: tuple(v.shape) for k, v in owned.items()}
        # Exact draft-owned tensor & parameter counts of RadixArk/Qwen4-35B-A3B-Dflash2 @ cb9d9b2.
        self.assertEqual(len(owned_shapes), 81)
        self.assertEqual(sum(math.prod(s) for s in owned_shapes.values()), 395_158_784)

        serving_shapes = {
            k: tuple(v.shape) for k, v in serving_weights(preset, owned).items()
        }
        dmtp_state = canonical_state_to_dmtp(owned, preset)
        self.assertEqual(
            {k: tuple(v.shape) for k, v in dmtp_state.items()}, serving_shapes
        )
        self.assertEqual(
            {
                k: tuple(v.shape)
                for k, v in dmtp_state_to_canonical(dmtp_state, preset).items()
            },
            owned_shapes,
        )


if __name__ == "__main__":
    unittest.main()
