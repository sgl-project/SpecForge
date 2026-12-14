"""Tests for GatedHCResidual (Qwen4), LayerSpec.mlp_output_clip, and the Qwen4-35B-A3B DMTP preset."""

import dataclasses
import math
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch import nn

from specforge.config.draft.architecture import DFlash2Spec, MTPConditioningSpec
from specforge.config.draft.architecture.block import AnchoredBlockSpec
from specforge.config.draft.architecture.features import TargetFeatureSpec
from specforge.config.draft.codec import (
    decode_config,
    encode_config,
    fill_absent_spec_defaults,
)
from specforge.config.draft.codec.components import (
    decode_component,
    decode_layer,
    encode_component,
    encode_layer,
)
from specforge.config.draft.layer import LayerSpec
from specforge.config.draft.norm import RMSNormSpec
from specforge.config.draft.residual import GatedHCResidualSpec, StandardResidualSpec
from specforge.modeling.draft.backbone import DraftBackbone
from specforge.modeling.draft.layers import (
    DecoderLayer,
    GatedHCResidual,
    StandardResidual,
)
from specforge.modeling.draft.layers.inputs import LayerInputs
from specforge.modeling.draft.layers.residual import GatedHCConnection, GatedHCMixer
from specforge.modeling.draft.models import DFlash2DraftModel
from specforge.modeling.draft.pretrained import SpecForgeDraftConfig
from tests.test_config.draft_fixtures import draft_config


def _reference_gated_residual(
    streams: torch.Tensor,
    *,
    hc_norm_weight: torch.Tensor,
    down_weight: torch.Tensor,
    up_weight: torch.Tensor,
    inject_weight: torch.Tensor | None,
    eps: float,
    per_branch_norm: bool,
    weight_offset: int,
    sublayer=None,
) -> torch.Tensor:
    """Reference implementation matching Qwen4 / sglang-dmtp GatedResidual."""
    num_streams, hidden_size = streams.shape[-2:]
    wide = streams.float()
    normed = wide * torch.rsqrt(wide.square().mean(dim=-1, keepdim=True) + eps)
    scale = hc_norm_weight.float()
    if weight_offset:
        scale = 1.0 + scale
    if per_branch_norm:
        scale = scale.view(num_streams, hidden_size)
    normed = (normed * scale).to(streams.dtype)
    normed_flat = normed.flatten(-2)
    gate = torch.sigmoid(
        F.linear(
            F.silu(F.linear(normed_flat, down_weight) / num_streams),
            up_weight,
        )
    ).unflatten(-1, (num_streams, hidden_size))
    mixed = (gate * normed).mean(dim=-2)
    if inject_weight is None:
        return mixed
    update = sublayer(mixed)
    inject = 2.0 * torch.sigmoid(F.linear(normed_flat, inject_weight) / num_streams)
    return streams + update.unsqueeze(-2) * inject.unsqueeze(-1)


class _DummyAttention(nn.Module):
    def forward(self, hidden, *, attention, position_embeddings, target_context):
        return hidden * 0.5


class _ConstantMLP(nn.Module):
    def __init__(self, value: float):
        super().__init__()
        self.value = value

    def forward(self, hidden):
        return torch.full_like(hidden, self.value)


class _ScaleConv(nn.Module):
    def __init__(self, factor: float):
        super().__init__()
        self.factor = factor

    def prepare(self, hidden):
        return hidden, self.factor

    def finish(self, hidden, coefficients):
        return hidden * coefficients


class _IdentityLayer(nn.Module):
    def forward(self, hidden, inputs):
        return hidden


class GatedHCConfigAndCodecTest(unittest.TestCase):
    def test_gated_hc_spec_validation_and_codec_round_trip(self):
        spec = GatedHCResidualSpec(
            num_streams=4,
            lowrank=256,
            rms_eps=1e-6,
            per_branch_norm=True,
            weight_offset=1,
            final_mixer=True,
        )
        encoded = encode_component("residual", spec)
        self.assertEqual(encoded["type"], "gated_hc")
        self.assertEqual(decode_component("residual", encoded), spec)

        with self.assertRaisesRegex(ValueError, "at least two streams"):
            dataclasses.replace(spec, num_streams=1)
        with self.assertRaisesRegex(ValueError, "lowrank"):
            dataclasses.replace(spec, lowrank=0)
        with self.assertRaisesRegex(ValueError, "rms_eps"):
            dataclasses.replace(spec, rms_eps=0.0)
        with self.assertRaisesRegex(ValueError, "weight_offset"):
            dataclasses.replace(spec, weight_offset=2)
        with self.assertRaisesRegex(ValueError, "weight_offset"):
            dataclasses.replace(spec, weight_offset=True)
        with self.assertRaisesRegex(ValueError, "per_branch_norm"):
            dataclasses.replace(spec, per_branch_norm=1)
        with self.assertRaisesRegex(ValueError, "final_mixer"):
            dataclasses.replace(spec, final_mixer=0)

    def test_layer_spec_mlp_output_clip_codec_and_validation(self):
        plain = LayerSpec(attention="a", mlp="m", sublayer_conv=None)
        plain_encoded = encode_layer(plain)
        self.assertIsNone(plain_encoded["mlp_output_clip"])
        self.assertEqual(decode_layer(plain_encoded), plain)
        # Older configs omitting mlp_output_clip still decode with None.
        omitted = dict(plain_encoded)
        omitted.pop("mlp_output_clip")
        self.assertEqual(decode_layer(omitted), plain)

        clipped = LayerSpec(
            attention="a", mlp="m", sublayer_conv=None, mlp_output_clip=1000.0
        )
        clipped_encoded = encode_layer(clipped)
        self.assertEqual(clipped_encoded["mlp_output_clip"], 1000.0)
        self.assertEqual(decode_layer(clipped_encoded), clipped)

        for bad in (0.0, -1.0, float("inf"), float("nan"), True):
            with self.assertRaisesRegex(ValueError, "mlp_output_clip"):
                LayerSpec(
                    attention="a", mlp="m", sublayer_conv=None, mlp_output_clip=bad
                )


class GatedHCModelingTest(unittest.TestCase):
    def test_connection_and_mixer_exact_reference_parity_and_gradients(self):
        torch.manual_seed(0)
        hidden_size = 16
        for per_branch_norm in (True, False):
            for weight_offset in (0, 1):
                with self.subTest(
                    per_branch_norm=per_branch_norm, weight_offset=weight_offset
                ):
                    spec = GatedHCResidualSpec(
                        num_streams=4,
                        lowrank=8,
                        rms_eps=1e-6,
                        per_branch_norm=per_branch_norm,
                        weight_offset=weight_offset,
                        final_mixer=True,
                    )
                    residual = GatedHCResidual(spec, hidden_size=hidden_size)
                    conn = residual.build_connection(
                        hidden_size=hidden_size, layer_index=0, sublayer="attention"
                    )
                    self.assertIsInstance(conn, GatedHCConnection)
                    self.assertTrue(conn.normalizes_input)
                    self.assertTrue(residual.skips_final_norm)
                    self.assertIsInstance(residual.hc_mixer, GatedHCMixer)

                    # Verify weight_offset initialization semantics
                    expected_init = 0.0 if weight_offset == 1 else 1.0
                    self.assertTrue(
                        torch.allclose(
                            conn.hc_norm.weight,
                            torch.full_like(conn.hc_norm.weight, expected_init),
                        )
                    )
                    with torch.no_grad():
                        conn.hc_norm.weight.normal_(0.0, 0.2)
                        residual.hc_mixer.hc_norm.weight.normal_(0.0, 0.2)
                    conn.hc_norm.reset_draft_parameters(initializer_range=0.02)
                    self.assertTrue(
                        torch.allclose(
                            conn.hc_norm.weight,
                            torch.full_like(conn.hc_norm.weight, expected_init),
                        )
                    )
                    with torch.no_grad():
                        conn.hc_norm.weight.normal_(0.0, 0.2)

                    x = torch.randn(2, 5, hidden_size, requires_grad=True)
                    streams = residual.expand(x)
                    self.assertEqual(streams.shape, (2, 5, 4, hidden_size))

                    sublayer = lambda t: torch.tanh(t) * 1.3
                    out_streams = conn(streams, sublayer)
                    ref_streams = _reference_gated_residual(
                        streams,
                        hc_norm_weight=conn.hc_norm.weight,
                        down_weight=conn.input_mix_weight_down.weight,
                        up_weight=conn.input_mix_weight_up.weight,
                        inject_weight=conn.block_inject_weight.weight,
                        eps=spec.rms_eps,
                        per_branch_norm=per_branch_norm,
                        weight_offset=weight_offset,
                        sublayer=sublayer,
                    )
                    torch.testing.assert_close(
                        out_streams, ref_streams, atol=1e-6, rtol=1e-6
                    )

                    reduced = residual.reduce(out_streams)
                    ref_reduced = _reference_gated_residual(
                        out_streams,
                        hc_norm_weight=residual.hc_mixer.hc_norm.weight,
                        down_weight=residual.hc_mixer.input_mix_weight_down.weight,
                        up_weight=residual.hc_mixer.input_mix_weight_up.weight,
                        inject_weight=None,
                        eps=spec.rms_eps,
                        per_branch_norm=per_branch_norm,
                        weight_offset=weight_offset,
                    )
                    torch.testing.assert_close(
                        reduced, ref_reduced, atol=1e-6, rtol=1e-6
                    )

                    reduced.sum().backward()
                    self.assertIsNotNone(x.grad)
                    for name, param in list(conn.named_parameters()) + list(
                        residual.named_parameters()
                    ):
                        self.assertIsNotNone(param.grad, f"missing grad for {name}")
                        self.assertTrue(torch.isfinite(param.grad).all())

    def test_final_mixer_false_reduces_by_mean_and_keeps_final_norm(self):
        spec = GatedHCResidualSpec(
            num_streams=4,
            lowrank=8,
            rms_eps=1e-6,
            per_branch_norm=True,
            weight_offset=1,
            final_mixer=False,
        )
        residual = GatedHCResidual(spec, hidden_size=8)
        self.assertFalse(residual.skips_final_norm)
        self.assertIsNone(residual.hc_mixer)
        streams = torch.randn(2, 3, 4, 8)
        torch.testing.assert_close(residual.reduce(streams), streams.mean(dim=-2))

        with self.assertRaisesRegex(ValueError, "final_norm"):
            DraftBackbone(
                [_IdentityLayer()], final_norm=None, rotary=[None], residual=residual
            )

    def test_backbone_accepts_none_final_norm_when_residual_skips_it(self):
        spec = GatedHCResidualSpec(
            num_streams=4,
            lowrank=8,
            rms_eps=1e-6,
            per_branch_norm=True,
            weight_offset=1,
            final_mixer=True,
        )
        residual = GatedHCResidual(spec, hidden_size=8)
        backbone = DraftBackbone(
            [_IdentityLayer()], final_norm=None, rotary=[None], residual=residual
        )
        x = torch.randn(2, 3, 8)
        out = backbone(x, [LayerInputs()])
        self.assertEqual(out.shape, x.shape)

    def test_decoder_layer_skips_norms_for_gated_hc_and_clips_mlp_after_conv(self):
        norm = RMSNormSpec(has_weight=True, eps=1e-6, weight_offset=1)
        hc_spec = GatedHCResidualSpec(
            num_streams=4,
            lowrank=8,
            rms_eps=1e-6,
            per_branch_norm=True,
            weight_offset=1,
            final_mixer=True,
        )
        hc_res = GatedHCResidual(hc_spec, hidden_size=8)
        hc_layer = DecoderLayer(
            _DummyAttention(),
            _ConstantMLP(10.0),
            hidden_size=8,
            norm=norm,
            attention_connection=hc_res.build_connection(
                hidden_size=8, layer_index=0, sublayer="attention"
            ),
            mlp_connection=hc_res.build_connection(
                hidden_size=8, layer_index=0, sublayer="mlp"
            ),
            mlp_output_clip=5.0,
        )
        self.assertIsNone(hc_layer.input_layernorm)
        self.assertIsNone(hc_layer.post_attention_layernorm)

        # Standard residual keeps layernorms and clips MLP output after mlp_conv.finish
        std_res = StandardResidual(StandardResidualSpec(), hidden_size=8)
        clipped_layer = DecoderLayer(
            _DummyAttention(),
            _ConstantMLP(10.0),
            hidden_size=8,
            norm=norm,
            attention_connection=std_res.build_connection(
                hidden_size=8, layer_index=0, sublayer="attention"
            ),
            mlp_connection=std_res.build_connection(
                hidden_size=8, layer_index=0, sublayer="mlp"
            ),
            sublayer_conv=(_ScaleConv(1.0), _ScaleConv(3.0)),
            mlp_output_clip=5.0,
        )
        self.assertIsNotNone(clipped_layer.input_layernorm)
        self.assertIsNotNone(clipped_layer.post_attention_layernorm)
        # _ConstantMLP(10.0) * _ScaleConv(3.0) = 30.0, clamped to 5.0
        update = clipped_layer._mlp_update(torch.zeros(1, 2, 8), None)
        torch.testing.assert_close(update, torch.full((1, 2, 8), 5.0))

    def test_dflash2_end_to_end_with_gated_hc_clip_and_rmsnorm_mtp(self):
        torch.manual_seed(7)
        base = draft_config()
        cfg = dataclasses.replace(
            base,
            architecture="DFlash2DraftModel",
            target_bindings=(),
            target_logit_transform=None,
            norm_config=RMSNormSpec(has_weight=True, eps=1e-6, weight_offset=1),
            residual_config=GatedHCResidualSpec(
                num_streams=4,
                lowrank=16,
                rms_eps=1e-6,
                per_branch_norm=True,
                weight_offset=1,
                final_mixer=True,
            ),
            layer_configs={
                name: dataclasses.replace(layer, mlp_output_clip=100.0)
                for name, layer in base.layer_configs.items()
            },
            spec_config=DFlash2Spec(
                block=AnchoredBlockSpec(block_size=4, shift_label=False),
                target_features=TargetFeatureSpec(
                    hidden_size=base.hidden_size,
                    mask_token_id=0,
                    target_layer_ids=(0, 1),
                    hidden_source=None,
                ),
                mtp=MTPConditioningSpec(
                    hidden_size=base.hidden_size,
                    conditioning="residual_lowrank_linear_rmsnorm",
                    residual_rank=8,
                    residual_eps=1e-6,
                    drop_anchor=False,
                ),
                selector_rank=8,
                selector_top_k=4,
                output_multiplier=1.0,
                final_logit_softcapping=None,
            ),
        )
        self.assertEqual(decode_config(encode_config(cfg)), cfg)

        model = DFlash2DraftModel(SpecForgeDraftConfig(cfg), backend="sdpa")
        self.assertIsNone(model.backbone.final_norm)
        self.assertIsNotNone(model.backbone.residual.hc_mixer)
        self.assertIsNotNone(model.mtp_fusion.norm.weight)
        for layer in model.backbone.layers:
            self.assertIsNone(layer.input_layernorm)
            self.assertIsNone(layer.post_attention_layernorm)
            self.assertEqual(layer.mlp_output_clip, 100.0)

        from tests.test_modeling.test_mtp_conditioning import _simple_entries

        input_ids = torch.arange(4)[None] % cfg.vocab_size
        target_features = torch.randn(
            1, 4, cfg.spec_config.target_features.input_width()
        )
        mtp_features = torch.randn(1, 1, cfg.hidden_size)
        entries = _simple_entries(cfg, ctx_len=4, query_len=4)

        out = model(input_ids, target_features, entries, mtp_features=mtp_features)
        loss = out.hidden_states.square().mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.backbone.residual.hc_mixer.hc_norm.weight.grad)
        self.assertIsNotNone(model.mtp_fusion.up.weight.grad)

    def test_qwen4_35b_a3b_dmtp_preset_meta_structure(self):
        preset_path = (
            Path(__file__).resolve().parents[2]
            / "specforge/config/draft/presets/qwen4-35b-a3b-dmtp.yaml"
        )
        cfg = decode_config(
            fill_absent_spec_defaults(yaml.safe_load(preset_path.read_text()))
        )
        self.assertEqual(decode_config(encode_config(cfg)), cfg)
        self.assertEqual(cfg.residual_config.type, "gated_hc")
        self.assertEqual(
            cfg.spec_config.mtp.conditioning, "residual_lowrank_linear_rmsnorm"
        )
        self.assertEqual(
            cfg.spec_config.target_features.target_layer_ids, (0, 10, 20, 30, 39)
        )
        self.assertEqual(
            cfg.spec_config.target_features.hidden_source, "post_next_hc_mix"
        )
        cfg.spec_config.validate_target(
            {"hidden_size": 2048, "num_hidden_layers": 40, "vocab_size": 248320}
        )

        with torch.device("meta"):
            model = DFlash2DraftModel(
                SpecForgeDraftConfig(cfg),
                backend="sdpa",
                device="meta",
                dtype=torch.bfloat16,
            )

        self.assertIsNone(model.backbone.final_norm)
        self.assertIsNotNone(model.backbone.residual.hc_mixer)
        self.assertIsNotNone(model.mtp_fusion.norm.weight)
        draft_params = {
            k: tuple(v.shape)
            for k, v in model.named_parameters()
            if k not in ("embed_tokens.weight", "lm_head.weight")
        }
        # Exact draft-owned tensor count & parameter count matching Piggy12/Qwen4-35B-A3B-dmtp
        # (SpecForge fuses q_proj + gate_proj into one [8192, 2048] tensor per layer: 116 vs 121 tensors).
        self.assertEqual(len(draft_params), 116)
        self.assertEqual(
            sum(math.prod(shape) for shape in draft_params.values()),
            358_857_216,
        )

    def test_save_reload_and_warm_start_preserves_gated_hc_and_rmsnorm_mtp(self):
        from specforge.loading import initialize_draft

        torch.manual_seed(11)
        base = draft_config()
        dflash2_cfg = dataclasses.replace(
            base,
            architecture="DFlash2DraftModel",
            target_bindings=(),
            target_logit_transform=None,
            norm_config=RMSNormSpec(has_weight=True, eps=1e-6, weight_offset=1),
            residual_config=GatedHCResidualSpec(
                num_streams=4,
                lowrank=16,
                rms_eps=1e-6,
                per_branch_norm=True,
                weight_offset=1,
                final_mixer=True,
            ),
            layer_configs={
                name: dataclasses.replace(layer, mlp_output_clip=100.0)
                for name, layer in base.layer_configs.items()
            },
            spec_config=DFlash2Spec(
                block=AnchoredBlockSpec(block_size=4, shift_label=False),
                target_features=TargetFeatureSpec(
                    hidden_size=base.hidden_size,
                    mask_token_id=0,
                    target_layer_ids=(0, 1),
                    hidden_source=None,
                ),
                mtp=None,
                selector_rank=8,
                selector_top_k=4,
                output_multiplier=1.0,
                final_logit_softcapping=None,
            ),
        )
        dmtp_cfg = dataclasses.replace(
            dflash2_cfg,
            spec_config=dataclasses.replace(
                dflash2_cfg.spec_config,
                mtp=MTPConditioningSpec(
                    hidden_size=base.hidden_size,
                    conditioning="residual_lowrank_linear_rmsnorm",
                    residual_rank=8,
                    residual_eps=1e-6,
                    drop_anchor=False,
                ),
            ),
        )

        # Save a pretrained DFlash2 checkpoint with non-trivial GatedHC weights
        src = DFlash2DraftModel(SpecForgeDraftConfig(dflash2_cfg), backend="sdpa")
        with torch.no_grad():
            src.backbone.layers[0].attention_connection.hc_norm.weight.fill_(0.25)
            src.backbone.residual.hc_mixer.hc_norm.weight.fill_(-0.125)

        with tempfile.TemporaryDirectory() as tmpdir:
            src.save_pretrained(tmpdir)

            # 1) Exact save/reload round-trip on DFlash2 with GatedHC
            reloaded = DFlash2DraftModel.from_pretrained(tmpdir, backend="sdpa")
            self.assertIsNone(reloaded.backbone.final_norm)
            torch.testing.assert_close(
                reloaded.backbone.layers[0].attention_connection.hc_norm.weight,
                src.backbone.layers[0].attention_connection.hc_norm.weight,
            )
            torch.testing.assert_close(
                reloaded.backbone.residual.hc_mixer.hc_norm.weight,
                src.backbone.residual.hc_mixer.hc_norm.weight,
            )

            # 2) Warm-start DMTP (residual_lowrank_linear_rmsnorm) from DFlash2 with allow_new=("mtp_fusion",)
            warm = initialize_draft(
                dmtp_cfg,
                weights_from=tmpdir,
                allow_new=("mtp_fusion",),
                backend="sdpa",
            )
            torch.testing.assert_close(
                warm.backbone.residual.hc_mixer.hc_norm.weight,
                src.backbone.residual.hc_mixer.hc_norm.weight,
            )
            # Newly added mtp_fusion starts at exact identity (up=0, norm=1)
            self.assertTrue(torch.all(warm.mtp_fusion.up.weight == 0))
            self.assertTrue(torch.all(warm.mtp_fusion.norm.weight == 1))

    def test_eagle_backbone_rejects_mlp_output_clip(self):
        from specforge.modeling.draft.models.eagle_backbone import build_eagle_backbone
        from tests.test_modeling.test_canonical_eagle3 import (
            model_config as eagle3_config,
        )

        cfg = eagle3_config()
        clipped = dataclasses.replace(
            cfg,
            layer_configs={
                name: dataclasses.replace(layer, mlp_output_clip=100.0)
                for name, layer in cfg.layer_configs.items()
            },
        )
        with self.assertRaisesRegex(ValueError, "mlp_output_clip"):
            build_eagle_backbone(clipped, backend="sdpa")

    def test_qwen38_next_120b_dmtp_preset_meta_structure(self):
        preset_path = (
            Path(__file__).resolve().parents[2]
            / "specforge/config/draft/presets/qwen3.8-next-120b-dmtp.yaml"
        )
        cfg = decode_config(
            fill_absent_spec_defaults(yaml.safe_load(preset_path.read_text()))
        )
        self.assertEqual(decode_config(encode_config(cfg)), cfg)
        self.assertEqual(cfg.residual_config.type, "standard")
        self.assertEqual(cfg.spec_config.mtp.conditioning, "residual_fusion")
        self.assertEqual(
            cfg.spec_config.target_features.target_layer_ids, (5, 15, 25, 35, 45)
        )
        self.assertEqual(
            cfg.spec_config.target_features.hidden_source, "layer_output_mean"
        )
        cfg.spec_config.validate_target(
            {"hidden_size": 2560, "num_hidden_layers": 48, "vocab_size": 248320}
        )
        with torch.device("meta"):
            model = DFlash2DraftModel(
                SpecForgeDraftConfig(cfg),
                backend="sdpa",
                device="meta",
                dtype=torch.bfloat16,
            )
        self.assertIsNotNone(model.backbone.final_norm)
        self.assertIsNotNone(model.mtp_fusion)

    def test_target_hidden_source_validation_codec_and_capture_contract(self):
        from specforge.config.draft.codec.nodes import decode_node, encode_node
        from specforge.inference.capture import (
            CaptureConfig,
            CaptureMismatchError,
            verify_capture_specs,
        )
        from specforge.launch_plan import _capture_flags
        from specforge.runtime.contracts import FeatureSpec
        from specforge.training.capture_contract import ServerCaptureContract

        # Explicit hidden_source=None round-trips and forbids final target layer
        plain = TargetFeatureSpec(
            hidden_size=16,
            mask_token_id=0,
            target_layer_ids=(0, 3),
            hidden_source=None,
        )
        encoded_plain = encode_node(plain)
        self.assertIsNone(encoded_plain["hidden_source"])
        self.assertEqual(decode_node(TargetFeatureSpec, encoded_plain, "tf"), plain)
        with self.assertRaisesRegex(ValueError, "final target layer"):
            plain.validate_target({"hidden_size": 16, "num_hidden_layers": 4})

        # Both HC hidden sources round-trip and allow final target layer
        for source in ("layer_output_mean", "post_next_hc_mix"):
            hc_tf = TargetFeatureSpec(
                hidden_size=16,
                mask_token_id=0,
                target_layer_ids=(0, 3),
                hidden_source=source,
            )
            encoded = encode_node(hc_tf)
            self.assertEqual(encoded["hidden_source"], source)
            self.assertEqual(decode_node(TargetFeatureSpec, encoded, "tf"), hc_tf)
            hc_tf.validate_target({"hidden_size": 16, "num_hidden_layers": 4})

            # Launch flags emit --return-aux-hidden-state-source
            contract = ServerCaptureContract(
                method="dflash",
                aux_layer_ids=(0, 3),
                target_hidden_size=16,
                target_vocab_size=64,
                draft_vocab_size=64,
                mtp_hidden_size=16,
                target_hidden_source=source,
            )
            flags = _capture_flags("plugin", contract)
            idx = flags.index("--return-aux-hidden-state-source")
            self.assertEqual(flags[idx + 1], source)

            # CaptureConfig verification passes on exact match and fails loud on mismatch
            cap = CaptureConfig.from_strategy(
                required_features={"hidden_state"},
                aux_hidden_state_layer_ids=(0, 3),
                target_repr=None,
                target_hidden_size=16,
                target_hidden_source=source,
            )
            specs = {
                "hidden_state": FeatureSpec(
                    name="hidden_state", shape=(1, 4, 32), dtype="bfloat16"
                )
            }
            verify_capture_specs(
                specs,
                cap,
                sample_id="s0",
                recorded_aux_layer_ids=(0, 3),
                recorded_hidden_source=source,
            )
            other = (
                "post_next_hc_mix"
                if source == "layer_output_mean"
                else "layer_output_mean"
            )
            with self.assertRaisesRegex(CaptureMismatchError, "hidden source mismatch"):
                verify_capture_specs(
                    specs,
                    cap,
                    sample_id="s0",
                    recorded_aux_layer_ids=(0, 3),
                    recorded_hidden_source=other,
                )
            with self.assertRaisesRegex(CaptureMismatchError, "hidden source mismatch"):
                verify_capture_specs(
                    specs,
                    cap,
                    sample_id="s0",
                    recorded_aux_layer_ids=(0, 3),
                    recorded_hidden_source=None,
                )

        with self.assertRaisesRegex(ValueError, "hidden_source"):
            TargetFeatureSpec(
                hidden_size=16,
                mask_token_id=0,
                target_layer_ids=(0, 2),
                hidden_source="unknown_source",
            )

    def test_offline_capture_client_validates_target_hidden_source(self):
        from types import SimpleNamespace

        from specforge.offline_capture.client import OfflineCaptureClient

        layout = SimpleNamespace(
            capture_method="dflash",
            aux_feature="aux_hidden_state",
            last_hidden_feature=None,
            mtp_hidden_feature="mtp_hidden_states",
        )

        def fake_info(source):
            return lambda _url, _timeout: {
                "model_path": "Qwen/Qwen4-35B-A3B",
                "internal_states": [
                    {
                        "spec_capture_backend": "plugin",
                        "spec_capture_method": "dflash",
                        "spec_capture_aux_layer_ids": [0, 3],
                        "spec_capture_mtp_hidden": True,
                        **(
                            {"spec_capture_aux_hidden_source": source}
                            if source is not None
                            else {}
                        ),
                    }
                ],
            }

        client = OfflineCaptureClient(
            ["http://127.0.0.1:30000"],
            target_model_path="Qwen/Qwen4-35B-A3B",
            capture_layers=(0, 3),
            layout=layout,
            target_hidden_size=16,
            mtp_hidden_size=16,
            target_hidden_source="post_next_hc_mix",
            store=SimpleNamespace(
                store_id="s",
                adopt=lambda *a, **k: None,
                track_external_attempt=lambda *a, **k: None,
                discard_external_attempts=lambda *a, **k: None,
            ),
            server_info_fn=fake_info("post_next_hc_mix"),
        )
        self.assertEqual(client.contract.target_hidden_source, "post_next_hc_mix")

        with self.assertRaisesRegex(ValueError, "aux_hidden_source"):
            OfflineCaptureClient(
                ["http://127.0.0.1:30000"],
                target_model_path="Qwen/Qwen4-35B-A3B",
                capture_layers=(0, 3),
                layout=layout,
                target_hidden_size=16,
                mtp_hidden_size=16,
                target_hidden_source="post_next_hc_mix",
                store=SimpleNamespace(
                    store_id="s",
                    adopt=lambda *a, **k: None,
                    track_external_attempt=lambda *a, **k: None,
                    discard_external_attempts=lambda *a, **k: None,
                ),
                server_info_fn=fake_info("layer_output_mean"),
            )

    def test_server_capture_adapter_prechecks_target_hidden_source(self):
        from types import SimpleNamespace

        from specforge.inference.adapters.server_capture import (
            ServerCaptureSchema,
            SGLangServerCaptureAdapter,
        )

        store = SimpleNamespace(
            store_id="s",
            adopt=lambda *a, **k: None,
            track_external_attempt=lambda *a, **k: None,
            discard_external_attempts=lambda *a, **k: None,
        )
        schema = ServerCaptureSchema(
            aux_feature="aux_hidden_state",
            last_hidden_feature=None,
            passthrough=(),
            mtp_hidden_feature=None,
        )

        def fake_info(source):
            return lambda _url, _timeout: {
                "internal_states": [
                    {
                        "spec_capture_backend": "plugin",
                        **(
                            {"spec_capture_aux_hidden_source": source}
                            if source is not None
                            else {}
                        ),
                    }
                ]
            }

        ok_adapter = SGLangServerCaptureAdapter(
            "http://127.0.0.1:30000",
            store,
            run_id="r",
            algorithm="dflash",
            schema=schema,
            server_capture="plugin",
            server_info_fn=fake_info("post_next_hc_mix"),
            target_hidden_source="post_next_hc_mix",
        )
        self.assertEqual(ok_adapter._resolve_server_capture(), "plugin")

        for bad_source in (None, "layer_output_mean"):
            bad_adapter = SGLangServerCaptureAdapter(
                "http://127.0.0.1:30000",
                store,
                run_id="r",
                algorithm="dflash",
                schema=schema,
                server_capture="plugin",
                server_info_fn=fake_info(bad_source),
                target_hidden_source="post_next_hc_mix",
            )
            with self.assertRaisesRegex(RuntimeError, "spec_capture_aux_hidden_source"):
                bad_adapter._resolve_server_capture()

    def test_gated_hc_connection_rejects_mismatched_sublayer_shape_and_aligns_rms_cast(
        self,
    ):
        spec = GatedHCResidualSpec(
            num_streams=4,
            lowrank=8,
            rms_eps=1e-6,
            per_branch_norm=False,
            weight_offset=0,
            final_mixer=False,
        )
        conn = GatedHCConnection(spec, hidden_size=16, dtype=torch.bfloat16)
        streams = torch.randn(2, 3, 4, 16, dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "mixed shape"):
            conn(streams, lambda x: x[..., :8])

        # weight_offset == 0 casts normalized activations before scaling (RMSNorm).
        with torch.no_grad():
            conn.hc_norm.weight.uniform_(0.5, 1.5)
        out = conn.hc_norm(streams)
        wide = streams.float()
        normed = (
            wide * torch.rsqrt(wide.square().mean(dim=-1, keepdim=True) + 1e-6)
        ).to(streams.dtype)
        expected = conn.hc_norm.weight * normed
        self.assertTrue(torch.equal(out, expected))


if __name__ == "__main__":
    unittest.main()
