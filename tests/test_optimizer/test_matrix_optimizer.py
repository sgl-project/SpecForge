"""Tests for the ``muon_matrix`` parameter partition."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn

from specforge.checkpoint.target import TargetWeights
from specforge.loading import initialize_draft
from specforge.optimizers.matrix import (
    MAX_MATRIX_ASPECT_RATIO,
    classify_muon_parameters,
    format_partition_manifest,
)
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

    def test_mla_midlayer_degenerate_and_3d_moe_expert_partitioning(self):
        class _MixedCustomModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.midlayer = nn.Module()
                self.midlayer.self_attn = nn.Module()
                self.midlayer.self_attn.q_a_proj = nn.Linear(16, 8, bias=False)
                self.midlayer.self_attn.q_a_layernorm = nn.LayerNorm(8)
                self.midlayer.self_attn.q_b_proj = nn.Linear(8, 16, bias=False)
                self.midlayer.self_attn.kv_a_proj_with_mqa = nn.Linear(
                    16, 12, bias=False
                )
                self.midlayer.self_attn.kv_b_proj = nn.Linear(8, 16, bias=False)
                self.midlayer.self_attn.o_proj = nn.Linear(16, 16, bias=False)
                # Words containing excluded substrings ("bias", "conv") stay in matrix.
                self.midlayer.self_attn.unbiased_proj = nn.Linear(16, 16, bias=False)
                self.midlayer.self_attn.convert_proj = nn.Linear(16, 16, bias=False)
                self.midlayer.mlp = nn.Module()
                # MoE router (TopKRouter at mlp.gate) stays on aux AdamW; gate_proj stays in matrix.
                self.midlayer.mlp.gate = nn.Linear(16, 8, bias=False)
                self.midlayer.mlp.gate_proj = nn.Linear(16, 32, bias=False)
                # Stacked 3-D MoE experts: must go to aux AdamW and appear in high_dim.
                self.midlayer.mlp.experts_w1 = nn.Parameter(torch.randn(4, 32, 16))
                # Degenerate [1, N] and [N, 1] 2-D weights inside decoder block -> aux AdamW.
                self.midlayer.mlp.router_1xn = nn.Linear(16, 1, bias=False)
                self.midlayer.mlp.router_nx1 = nn.Linear(1, 16, bias=False)
                # Zero-init conv kernel_projection inside decoder block -> aux AdamW.
                self.midlayer.attention_conv = nn.Module()
                self.midlayer.attention_conv.kernel_projection = nn.Linear(
                    16, 8, bias=False
                )

        model = _MixedCustomModel()
        manifest = classify_muon_parameters(model.named_parameters())
        expected = {
            "midlayer.self_attn.q_a_proj.weight": "matrix",
            "midlayer.self_attn.q_b_proj.weight": "matrix",
            "midlayer.self_attn.kv_a_proj_with_mqa.weight": "matrix",
            "midlayer.self_attn.kv_b_proj.weight": "matrix",
            "midlayer.self_attn.o_proj.weight": "matrix",
            "midlayer.self_attn.unbiased_proj.weight": "matrix",
            "midlayer.self_attn.convert_proj.weight": "matrix",
            "midlayer.self_attn.q_a_layernorm.weight": "adamw_no_decay",
            "midlayer.self_attn.q_a_layernorm.bias": "adamw_no_decay",
            "midlayer.mlp.gate.weight": "adamw_decay",
            "midlayer.mlp.gate_proj.weight": "matrix",
            "midlayer.mlp.experts_w1": "adamw_decay",
            "midlayer.mlp.router_1xn.weight": "adamw_decay",
            "midlayer.mlp.router_nx1.weight": "adamw_decay",
            "midlayer.attention_conv.kernel_projection.weight": "adamw_decay",
        }
        self.assertEqual(manifest.as_group_map(), expected)
        self.assertEqual(
            [name for name, _ in manifest.high_dim],
            ["midlayer.mlp.experts_w1"],
        )
        summary = format_partition_manifest(manifest, optimizer_kind="muon")
        self.assertIn("Stacked/high-dimensional parameters", summary)
        self.assertIn("midlayer.mlp.experts_w1", summary)


if __name__ == "__main__":
    unittest.main()
