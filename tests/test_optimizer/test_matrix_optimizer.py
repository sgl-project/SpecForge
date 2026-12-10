"""Tests for the ``muon_matrix`` parameter partition."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn

from specforge.checkpoint.target import TargetWeights
from specforge.config.draft.attention import MLASpec
from specforge.config.draft.mlp import MoEExpertSpec, MoEFFNSpec, MoERouterSpec
from specforge.config.draft.norm import RMSNormSpec
from specforge.config.draft.residual import MHCResidualSpec
from specforge.config.draft.rope import DefaultRoPESpec
from specforge.loading import initialize_draft
from specforge.modeling.draft.layers import DecoderLayer, MLAAttention, MoEFFN
from specforge.modeling.draft.layers.residual import MHCResidual
from specforge.modeling.draft.models.eagle_fusion import EagleDecoderStage
from specforge.optimizers.matrix import (
    MAX_MATRIX_ASPECT_RATIO,
    classify_muon_parameters,
    format_partition_manifest,
)
from tests.test_modeling.test_canonical_eagle3 import model_config as eagle_config
from tests.test_runtime.test_canonical_end_to_end import drafts
from tests.test_runtime.test_canonical_training import target_directory

# ---------------------------------------------------------------------------
# Golden parameter partition manifests for every canonical draft
# ---------------------------------------------------------------------------


def _decoder_layer_entries(
    layer_idx: int,
    *,
    has_qk_norm: bool = True,
    has_hidden_norm: bool = False,
    has_conv: bool = False,
) -> Dict[str, str]:
    prefix = f"backbone.layers.{layer_idx}"
    entries: Dict[str, str] = {
        f"{prefix}.self_attn.q_proj.weight": "matrix",
        f"{prefix}.self_attn.k_proj.weight": "matrix",
        f"{prefix}.self_attn.v_proj.weight": "matrix",
        f"{prefix}.self_attn.o_proj.weight": "matrix",
        f"{prefix}.mlp.gate_proj.weight": "matrix",
        f"{prefix}.mlp.up_proj.weight": "matrix",
        f"{prefix}.mlp.down_proj.weight": "matrix",
        f"{prefix}.input_layernorm.weight": "adamw_no_decay",
        f"{prefix}.post_attention_layernorm.weight": "adamw_no_decay",
    }
    if has_qk_norm:
        entries[f"{prefix}.self_attn.q_norm.weight"] = "adamw_no_decay"
        entries[f"{prefix}.self_attn.k_norm.weight"] = "adamw_no_decay"
    if has_hidden_norm:
        entries[f"{prefix}.hidden_norm.weight"] = "adamw_no_decay"
    if has_conv:
        entries[f"{prefix}.attention_conv.base_kernel"] = "adamw_decay"
        entries[f"{prefix}.attention_conv.kernel_projection.weight"] = "adamw_decay"
        entries[f"{prefix}.mlp_conv.base_kernel"] = "adamw_decay"
        entries[f"{prefix}.mlp_conv.kernel_projection.weight"] = "adamw_decay"
    return entries


def _merge(*dicts: Dict[str, str]) -> Dict[str, str]:
    merged: Dict[str, str] = {}
    for d in dicts:
        merged.update(d)
    return merged


def _golden_key(draft) -> str:
    """The architecture, suffixed when MTP conditioning adds parameters to it."""
    if draft.spec_config.mtp_conditioning is not None:
        return f"{draft.architecture}+mtp"
    return draft.architecture


# Every canonical draft must have an explicit golden partition. Adding a
# parameter, an architecture or a variant with its own parameters fails the test
# until its matrix vs auxiliary AdamW placement is reviewed and recorded here.
GOLDEN_CANONICAL_PARTITIONS: Dict[str, Dict[str, str]] = {
    "DFlashDraftModel": _merge(
        _decoder_layer_entries(0),
        _decoder_layer_entries(1),
        {
            "backbone.final_norm.weight": "adamw_no_decay",
            "fusion.fc.weight": "adamw_decay",
            "fusion.hidden_norm.weight": "adamw_no_decay",
        },
    ),
    "DFlash2DraftModel": _merge(
        _decoder_layer_entries(0, has_conv=True),
        _decoder_layer_entries(1, has_conv=True),
        {
            "backbone.final_norm.weight": "adamw_no_decay",
            "fusion.fc.weight": "adamw_decay",
            "fusion.hidden_norm.weight": "adamw_no_decay",
            "candidate_selector.predecessor_codebook": "adamw_decay",
            "candidate_selector.successor_codebook": "adamw_decay",
            "candidate_selector.hidden_projection.weight": "adamw_decay",
        },
    ),
    "DSparkDraftModel": _merge(
        _decoder_layer_entries(0),
        _decoder_layer_entries(1),
        {
            "backbone.final_norm.weight": "adamw_no_decay",
            "fusion.fc.weight": "adamw_decay",
            "fusion.hidden_norm.weight": "adamw_no_decay",
            "markov_head.markov_w1.weight": "adamw_decay",
            "markov_head.markov_w2.weight": "adamw_decay",
            "markov_head.joint_proj.weight": "adamw_decay",
            "markov_head.joint_proj.bias": "adamw_no_decay",
            "confidence_head.proj.weight": "adamw_decay",
            "confidence_head.proj.bias": "adamw_no_decay",
        },
    ),
    "DominoDraftModel": _merge(
        _decoder_layer_entries(0),
        _decoder_layer_entries(1),
        {
            "backbone.final_norm.weight": "adamw_no_decay",
            "fusion.fc.weight": "adamw_decay",
            "fusion.hidden_norm.weight": "adamw_no_decay",
            "gru_head.prefix_gru.weight_ih_l0": "adamw_decay",
            "gru_head.prefix_gru.weight_hh_l0": "adamw_decay",
            "gru_head.embed_proj.0.weight": "adamw_decay",
            "gru_head.embed_proj.2.weight": "adamw_decay",
        },
    ),
    "DSpineDraftModel": _merge(
        _decoder_layer_entries(0),
        _decoder_layer_entries(1),
        {
            "backbone.final_norm.weight": "adamw_no_decay",
            "fusion.fc.weight": "adamw_decay",
            "fusion.hidden_norm.weight": "adamw_no_decay",
            "injection.bias": "adamw_no_decay",
            "injection.readouts.0.weight": "adamw_decay",
            "injection.readouts.1.weight": "adamw_decay",
            "injection.writes.0.weight": "adamw_decay",
            "injection.writes.1.weight": "adamw_decay",
            "injection.message.weight": "adamw_decay",
            "injection.receiver_gate.weight": "adamw_decay",
            "injection.predecessor_gate.weight": "adamw_decay",
        },
    ),
    "DFlash2DraftModel+mtp": _merge(
        _decoder_layer_entries(0),
        _decoder_layer_entries(1),
        {
            "backbone.final_norm.weight": "adamw_no_decay",
            "fusion.fc.weight": "adamw_decay",
            "fusion.hidden_norm.weight": "adamw_no_decay",
            "candidate_selector.predecessor_codebook": "adamw_decay",
            "candidate_selector.successor_codebook": "adamw_decay",
            "candidate_selector.hidden_projection.weight": "adamw_decay",
            "mtp_fusion.pre_fc_norm_embedding.weight": "adamw_no_decay",
            "mtp_fusion.pre_fc_norm_hidden.weight": "adamw_no_decay",
            "mtp_fusion.fc.weight": "adamw_decay",
        },
    ),
    "MTPDraftModel": _merge(
        _decoder_layer_entries(0),
        {
            "backbone.final_norm.weight": "adamw_no_decay",
            "fusion.pre_fc_norm_embedding.weight": "adamw_no_decay",
            "fusion.pre_fc_norm_hidden.weight": "adamw_no_decay",
            "fusion.fc.weight": "adamw_decay",
        },
    ),
    "Eagle3DraftModel": _merge(
        _decoder_layer_entries(0, has_qk_norm=False, has_hidden_norm=True),
        {
            "backbone.final_norm.weight": "adamw_no_decay",
            "fusion.fc.weight": "adamw_decay",
            "lm_head.weight": "adamw_decay",
        },
    ),
    "PEagleDraftModel": _merge(
        _decoder_layer_entries(0, has_qk_norm=False, has_hidden_norm=True),
        _decoder_layer_entries(1, has_qk_norm=False),
        _decoder_layer_entries(2, has_qk_norm=False),
        {
            "mask_hidden": "adamw_decay",
            "backbone.final_norm.weight": "adamw_no_decay",
            "fusion.fc.weight": "adamw_decay",
            "embed_tokens.weight": "adamw_decay",
            "lm_head.weight": "adamw_decay",
        },
    ),
}

GOLDEN_CANONICAL_HIGH_DIM: Dict[str, Tuple[str, ...]] = {
    "DFlashDraftModel": (),
    "DFlash2DraftModel": (
        "backbone.layers.0.attention_conv.base_kernel",
        "backbone.layers.0.mlp_conv.base_kernel",
        "backbone.layers.1.attention_conv.base_kernel",
        "backbone.layers.1.mlp_conv.base_kernel",
    ),
    "DSparkDraftModel": (),
    "DominoDraftModel": (),
    "DSpineDraftModel": (),
    "DFlash2DraftModel+mtp": (),
    "MTPDraftModel": (),
    "Eagle3DraftModel": (),
    "PEagleDraftModel": ("mask_hidden",),
}


class CanonicalGoldenPartitionManifestTest(unittest.TestCase):
    maxDiff = None

    def test_every_canonical_draft_matches_its_golden_manifest(self):
        all_drafts = drafts()
        self.assertEqual(
            sorted(GOLDEN_CANONICAL_PARTITIONS),
            sorted(_golden_key(d) for d in all_drafts),
            "Every canonical draft must have its own golden muon_matrix manifest",
        )
        with tempfile.TemporaryDirectory() as tmp:
            target = target_directory(Path(tmp))
            tw = TargetWeights(str(target))
            for draft in all_drafts:
                key = _golden_key(draft)
                with self.subTest(draft=key):
                    model = initialize_draft(
                        target=tw,
                        draft=draft,
                        device=torch.device("cpu"),
                        dtype=torch.float32,
                        backend="eager",
                    )
                    manifest = classify_muon_parameters(model.named_parameters())
                    self.assertEqual(
                        manifest.as_group_map(),
                        GOLDEN_CANONICAL_PARTITIONS[key],
                    )
                    self.assertEqual(
                        tuple(name for name, _ in manifest.high_dim),
                        GOLDEN_CANONICAL_HIGH_DIM[key],
                    )
                    # No canonical hidden matrix is past the aspect-ratio bound.
                    self.assertEqual(manifest.skewed, ())

    def test_a_hidden_matrix_past_the_aspect_ratio_bound_stays_on_adamw(self):
        bound = MAX_MATRIX_ASPECT_RATIO

        class _Skewed(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.ModuleList([nn.Module()])
                self.layers[0].at_bound = nn.Linear(2 * bound, 2, bias=False)
                self.layers[0].wide = nn.Linear(2 * bound + 2, 2, bias=False)
                self.layers[0].tall = nn.Linear(2, 2 * bound + 2, bias=False)

        manifest = classify_muon_parameters(_Skewed().named_parameters())
        self.assertEqual(
            manifest.as_group_map(),
            {
                "layers.0.at_bound.weight": "matrix",
                "layers.0.wide.weight": "adamw_decay",
                "layers.0.tall.weight": "adamw_decay",
            },
        )
        self.assertEqual(
            [name for name, _ in manifest.skewed],
            ["layers.0.wide.weight", "layers.0.tall.weight"],
        )
        summary = format_partition_manifest(manifest, optimizer_kind="muon")
        self.assertIn(f"Hidden matrices over {bound}:1", summary)
        self.assertIn("layers.0.tall.weight", summary)

    def test_real_mla_moe_mhc_and_eagle4_components_partitioning(self):
        hidden_size = 32
        norm = RMSNormSpec(has_weight=True, eps=1e-6, weight_offset=0)
        rope = DefaultRoPESpec(
            interleaved=False, rope_theta=10000.0, partial_rotary_factor=1.0
        )
        mla_spec = MLASpec(
            num_attention_heads=2,
            q_lora_rank=8,
            kv_lora_rank=6,
            qk_nope_head_dim=4,
            qk_rope_head_dim=4,
            v_head_dim=6,
            attention_bias=True,
            is_causal=True,
            sliding_window=None,
            attention_dropout=0.0,
            rope_parameters=None,
        )
        moe_spec = MoEFFNSpec(
            num_experts=4,
            num_experts_per_tok=2,
            experts=MoEExpertSpec(intermediate_size=16, hidden_act="silu", gated=True),
            shared_expert=MoEExpertSpec(
                intermediate_size=16, hidden_act="silu", gated=True
            ),
            shared_expert_gate=True,
            router=MoERouterSpec(
                scoring="softmax",
                normalize_top_k=True,
                route_scale=1.0,
                expert_bias=False,
            ),
        )

        # 1. Real DecoderLayer combining MLAAttention, MoEFFN, and MHCResidual (V4 & V4.1).
        for pre_from_prev in (False, True):
            with self.subTest(mhc_pre_from_prev=pre_from_prev):
                residual = MHCResidual(
                    MHCResidualSpec(
                        num_streams=4,
                        sinkhorn_iters=4,
                        eps=1e-6,
                        rms_eps=1e-6,
                        pre_from_prev=pre_from_prev,
                    ),
                    hidden_size=hidden_size,
                )
                layer = DecoderLayer(
                    MLAAttention(
                        mla_spec,
                        input_size=hidden_size,
                        hidden_size=hidden_size,
                        norm=norm,
                        rope=rope,
                        backend="eager",
                    ),
                    MoEFFN(moe_spec, hidden_size=hidden_size),
                    hidden_size=hidden_size,
                    norm=norm,
                    attention_connection=residual.build_connection(
                        hidden_size=hidden_size,
                        layer_index=0,
                        sublayer="attention",
                    ),
                    mlp_connection=residual.build_connection(
                        hidden_size=hidden_size,
                        layer_index=0,
                        sublayer="mlp",
                    ),
                )

                class _Backbone(nn.Module):
                    def __init__(self) -> None:
                        super().__init__()
                        self.layers = nn.ModuleList([layer])
                        self.residual = residual

                manifest = classify_muon_parameters(_Backbone().named_parameters())
                expected = {
                    # MLA projections -> matrix; biases and norms -> adamw_no_decay.
                    "layers.0.self_attn.q_a_proj.weight": "matrix",
                    "layers.0.self_attn.q_a_proj.bias": "adamw_no_decay",
                    "layers.0.self_attn.q_a_layernorm.weight": "adamw_no_decay",
                    "layers.0.self_attn.q_b_proj.weight": "matrix",
                    "layers.0.self_attn.kv_a_proj_with_mqa.weight": "matrix",
                    "layers.0.self_attn.kv_a_proj_with_mqa.bias": "adamw_no_decay",
                    "layers.0.self_attn.kv_a_layernorm.weight": "adamw_no_decay",
                    "layers.0.self_attn.kv_b_proj.weight": "matrix",
                    "layers.0.self_attn.o_proj.weight": "matrix",
                    "layers.0.self_attn.o_proj.bias": "adamw_no_decay",
                    # MoEFFN: router + 3-D routed experts + [1, H] shared gate -> adamw_decay;
                    # 2-D shared expert projections -> matrix.
                    "layers.0.mlp.gate.weight": "adamw_decay",
                    "layers.0.mlp.experts.gate_up_proj": "adamw_decay",
                    "layers.0.mlp.experts.down_proj": "adamw_decay",
                    "layers.0.mlp.shared_expert.gate_proj.weight": "matrix",
                    "layers.0.mlp.shared_expert.up_proj.weight": "matrix",
                    "layers.0.mlp.shared_expert.down_proj.weight": "matrix",
                    "layers.0.mlp.shared_expert_gate.weight": "adamw_decay",
                    # mHC connections: leaf `fn` stays on adamw_decay; 1-D scale/base -> no_decay.
                    "layers.0.attention_connection.fn": "adamw_decay",
                    "layers.0.attention_connection.scale": "adamw_no_decay",
                    "layers.0.attention_connection.base": "adamw_no_decay",
                    "layers.0.mlp_connection.fn": "adamw_decay",
                    "layers.0.mlp_connection.scale": "adamw_no_decay",
                    "layers.0.mlp_connection.base": "adamw_no_decay",
                    # Layer norms -> adamw_no_decay.
                    "layers.0.input_layernorm.weight": "adamw_no_decay",
                    "layers.0.post_attention_layernorm.weight": "adamw_no_decay",
                }
                if not pre_from_prev:
                    expected.update(
                        {
                            "residual.head.fn": "adamw_decay",
                            "residual.head.scale": "adamw_no_decay",
                            "residual.head.base": "adamw_no_decay",
                        }
                    )
                self.assertEqual(manifest.as_group_map(), expected)
                self.assertEqual(
                    [name for name, _ in manifest.high_dim],
                    [
                        "layers.0.mlp.experts.gate_up_proj",
                        "layers.0.mlp.experts.down_proj",
                    ],
                )
                summary = format_partition_manifest(manifest, optimizer_kind="muon")
                self.assertIn("Stacked/high-dimensional parameters", summary)
                self.assertIn("layers.0.mlp.experts.gate_up_proj", summary)

        # 2. Real EAGLE4 EagleDecoderStage(attention_fusion=True): eh_proj enters matrix.
        eagle4_draft = eagle_config(bound=True, target_width=32)
        eagle4_draft = replace(
            eagle4_draft,
            spec_config=replace(
                eagle4_draft.spec_config,
                attention_fusion=True,
                post_mlp_norm=True,
                norm_output=False,
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            target = target_directory(Path(tmp))
            eagle4_model = initialize_draft(
                target=TargetWeights(str(target)),
                draft=eagle4_draft,
                device=torch.device("cpu"),
                dtype=torch.float32,
                backend="eager",
            )
            self.assertIsInstance(eagle4_model.backbone.layers[0], EagleDecoderStage)
            eagle4_map = classify_muon_parameters(
                eagle4_model.named_parameters()
            ).as_group_map()
            self.assertEqual(eagle4_map["backbone.layers.0.eh_proj.weight"], "matrix")
            self.assertEqual(
                eagle4_map["backbone.layers.0.pre_attention_layernorm.weight"],
                "adamw_no_decay",
            )
            self.assertEqual(
                eagle4_map["backbone.layers.0.post_mlp_layernorm.weight"],
                "adamw_no_decay",
            )
            self.assertEqual(eagle4_map["fusion.fc.weight"], "adamw_decay")

    def test_token_boundaries_degenerate_shapes_and_frozen_weights(self):
        class _EdgeCases(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.ModuleList([nn.Module()])
                # Substrings inside larger words ("conv", "embed") stay in matrix.
                self.layers[0].convert_proj = nn.Linear(16, 16, bias=False)
                # In-layer embedding table stays on aux AdamW.
                self.layers[0].engram = nn.Module()
                self.layers[0].engram.embed = nn.Linear(16, 16, bias=False)
                # Degenerate [1, N] and [N, 1] weights stay on aux AdamW.
                self.layers[0].row_vec = nn.Linear(16, 1, bias=False)
                self.layers[0].col_vec = nn.Linear(1, 16, bias=False)
                # Frozen hidden matrix is skipped altogether.
                self.layers[0].frozen_proj = nn.Linear(16, 16, bias=False)
                self.layers[0].frozen_proj.weight.requires_grad_(False)

        manifest = classify_muon_parameters(_EdgeCases().named_parameters())
        self.assertEqual(
            manifest.as_group_map(),
            {
                "layers.0.convert_proj.weight": "matrix",
                "layers.0.engram.embed.weight": "adamw_decay",
                "layers.0.row_vec.weight": "adamw_decay",
                "layers.0.col_vec.weight": "adamw_decay",
            },
        )

    def test_gated_hc_connections_stay_on_auxiliary_adamw(self):
        from specforge.config.draft.residual import GatedHCResidualSpec
        from specforge.modeling.draft.layers.residual.gated_hc import GatedHCResidual

        spec = GatedHCResidualSpec(
            num_streams=4,
            lowrank=16,
            rms_eps=1e-6,
            weight_offset=1,
            per_branch_norm=True,
            final_mixer=True,
        )
        residual = GatedHCResidual(spec, hidden_size=64, dtype=torch.float32)

        class _GatedHCBackbone(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                layer = nn.Module()
                layer.attention_connection = residual.build_connection(
                    hidden_size=64,
                    layer_index=0,
                    sublayer="attention",
                    dtype=torch.float32,
                )
                layer.mlp_connection = residual.build_connection(
                    hidden_size=64,
                    layer_index=0,
                    sublayer="mlp",
                    dtype=torch.float32,
                )
                self.layers = nn.ModuleList([layer])
                self.residual = residual

        manifest = classify_muon_parameters(_GatedHCBackbone().named_parameters())
        group_map = manifest.as_group_map()
        self.assertEqual(manifest.matrix, ())
        for conn in ("attention_connection", "mlp_connection"):
            self.assertEqual(
                group_map[f"layers.0.{conn}.input_mix_weight_down.weight"],
                "adamw_decay",
            )
            # 16x16 (1:1 aspect ratio) must still stay on aux AdamW, not Muon.
            self.assertEqual(
                group_map[f"layers.0.{conn}.input_mix_weight_up.weight"],
                "adamw_decay",
            )
            self.assertEqual(
                group_map[f"layers.0.{conn}.block_inject_weight.weight"],
                "adamw_decay",
            )


if __name__ == "__main__":
    unittest.main()
