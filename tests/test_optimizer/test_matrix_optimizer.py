"""Tests for the FSDP2 matrix optimizers (Muon, Moonlight, MuonH)."""

from __future__ import annotations

import copy
import math
import tempfile
import unittest
from pathlib import Path
from typing import Dict, Mapping, Tuple
from unittest import mock

import torch
import torch.distributed as dist
import torch.nn as nn

from specforge.checkpoint.target import TargetWeights
from specforge.config.schema import TrainingConfig
from specforge.loading import initialize_draft
from specforge.lr_scheduler import build_lr_scheduler
from specforge.optimizer import (
    BF16Optimizer,
    build_optimizer,
    build_param_groups,
    registered_optimizers,
    registered_param_group_policies,
    restore_optimizer_kernel_state,
    validate_optimizer_resume_metadata,
    validate_optimizer_spec,
)
from specforge.optimizers.matrix import (
    MAX_MATRIX_ASPECT_RATIO,
    _MatrixPlacement,
    classify_muon_parameters,
    format_partition_manifest,
    lpt_assign_owners,
    newton_schulz_orthogonalize,
    resolve_matrix_optimizer_config,
)
from specforge.training.backend import FSDPTrainingBackend, ParallelConfig
from specforge.training.backends.fsdp2 import FSDP2TrainingBackend
from specforge.training.contracts import OptimizerSpec, PrecisionSpec, SchedulerSpec
from tests.test_runtime.test_canonical_end_to_end import (
    checkpoint_dir,
    drafts,
    process_group,
    train,
    training_state,
    write_run,
)
from tests.test_runtime.test_canonical_training import target_directory
from tests.test_runtime.test_fsdp2_cuda import CUDA, NGPU, _spawn_nccl
from tests.test_runtime.test_fsdp2_runtime import _GLOO, spawn_gloo

_FSDP2_BF16 = PrecisionSpec.resolve(runtime="fsdp2", model_dtype=torch.bfloat16)
_FSDP2_BF16_GRAD = PrecisionSpec.resolve(
    runtime="fsdp2", model_dtype=torch.bfloat16, gradient_dtype=torch.bfloat16
)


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


# ---------------------------------------------------------------------------
# Synthetic decoder-style models for oracle & distributed parity tests
# ---------------------------------------------------------------------------


class _SyntheticDecoderBlock(nn.Module):
    def __init__(self, *, include_empty_on_4: bool = True) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        # Tall (7, 4), square (4, 4), uneven (5, 4), wide (3, 8), and optionally
        # tiny (2, 4) which yields empty Shard(0) shards on 4 ranks!
        self.self_attn.q_proj = nn.Linear(4, 7, bias=False)
        self.self_attn.k_proj = nn.Linear(4, 4, bias=False)
        self.self_attn.v_proj = nn.Linear(4, 5, bias=False)
        self.self_attn.o_proj = nn.Linear(8, 3, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(4, 6, bias=False)
        if include_empty_on_4:
            self.mlp.tiny_proj = nn.Linear(4, 2, bias=False)
        self.input_layernorm = nn.LayerNorm(4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_layernorm(x)
        out = (
            self.self_attn.q_proj(h).sum()
            + self.self_attn.k_proj(h).sum()
            + self.self_attn.v_proj(h).sum()
            + self.self_attn.o_proj(torch.cat([h, h], dim=-1)).sum()
            + self.mlp.gate_proj(h).sum()
        )
        if hasattr(self.mlp, "tiny_proj"):
            out = out + self.mlp.tiny_proj(h).sum()
        return out


class _SyntheticDraftModel(nn.Module):
    def __init__(self, *, include_empty_on_4: bool = True) -> None:
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.layers = nn.ModuleList(
            [_SyntheticDecoderBlock(include_empty_on_4=include_empty_on_4)]
        )
        self.fusion = nn.Module()
        self.fusion.fc = nn.Linear(4, 4, bias=True)
        # Degenerate 2-D matrix (1, 4) + 1-element bias -> empty shard on ranks > 0
        self.confidence_head = nn.Module()
        self.confidence_head.proj = nn.Linear(4, 1, bias=True)
        self.frozen_table = nn.Parameter(torch.ones(4, 4), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (
            self.backbone.layers[0](x)
            + self.fusion.fc(x).sum()
            + self.confidence_head.proj(x).sum()
        )


class _TwoMatrixModel(nn.Module):
    """Only 2 matrix params so on 4 ranks two ranks own 0 matrices."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.layers = nn.ModuleList([nn.Module()])
        self.backbone.layers[0].q_proj = nn.Linear(4, 5, bias=False)
        self.backbone.layers[0].o_proj = nn.Linear(6, 3, bias=False)
        self.fusion = nn.Module()
        self.fusion.fc = nn.Linear(4, 3, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (
            self.backbone.layers[0].q_proj(x).sum()
            + self.backbone.layers[0].o_proj(torch.cat([x, x[:, :2]], dim=-1)).sum()
            + self.fusion.fc(x).sum()
        )


def _preset_spec(
    kind: str,
    *,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    ns_dtype: str = "bfloat16",
    extra: Mapping[str, object] | None = None,
) -> OptimizerSpec:
    opts: Dict[str, object] = {"ns_dtype": ns_dtype}
    if kind in ("muon", "muonH"):
        opts["matrix_lr"] = 2e-2
    if extra:
        opts.update(extra)
    return OptimizerSpec(
        kind=kind,
        lr=lr,
        weight_decay=weight_decay,
        param_group_policy="muon_matrix",
        extra=opts,
    )


def _assign_deterministic_grads(model: nn.Module, step: int) -> None:
    """Assign identical global FP32 gradients on every rank (sliced for DTensor)."""
    from torch.distributed.tensor import DTensor, Shard

    for idx, (name, p) in enumerate(model.named_parameters()):
        if not p.requires_grad:
            continue
        gen = torch.Generator(device="cpu").manual_seed(10_000 + step * 100 + idx)
        full_grad = (
            torch.randn(tuple(p.shape), generator=gen, dtype=torch.float32) * 0.25
        )
        if isinstance(p, DTensor):
            local_grad = full_grad
            coord = p.device_mesh.get_coordinate()
            for mesh_dim, placement in enumerate(p.placements):
                if isinstance(placement, Shard) and p.device_mesh.size(mesh_dim) > 1:
                    chunks = torch.chunk(
                        local_grad, p.device_mesh.size(mesh_dim), dim=placement.dim
                    )
                    r = coord[mesh_dim]
                    local_grad = (
                        chunks[r]
                        if r < len(chunks)
                        else local_grad.narrow(placement.dim, 0, 0)
                    )
            local_grad = local_grad.contiguous().to(p.to_local().device)
            p.grad = DTensor.from_local(
                local_grad,
                p.device_mesh,
                p.placements,
                run_check=False,
                shape=p.shape,
                stride=p.stride(),
            )
        else:
            p.grad = full_grad.to(p.device)


def _gather_full_params(model: nn.Module) -> Dict[str, torch.Tensor]:
    from torch.distributed.tensor import DTensor

    out: Dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        full = p.full_tensor() if isinstance(p, DTensor) else p
        out[name] = full.detach().cpu().clone()
    return out


# ---------------------------------------------------------------------------
# 1. Validation & Resume Metadata Tests
# ---------------------------------------------------------------------------


class MatrixOptimizerValidationTest(unittest.TestCase):
    def test_registrations_present(self):
        opts = registered_optimizers()
        for kind in ("adamw", "muon", "moonlight", "muonH"):
            self.assertIn(kind, opts)
        self.assertIn("muon_matrix", registered_param_group_policies())

    def test_required_and_forbidden_options(self):
        # muon and muonH require explicit matrix_lr.
        for kind in ("muon", "muonH"):
            with self.assertRaisesRegex(ValueError, "matrix_lr"):
                validate_optimizer_spec(OptimizerSpec(kind=kind, lr=1e-4))
        # moonlight defaults matrix_lr to spec.lr.
        validate_optimizer_spec(
            OptimizerSpec(kind="moonlight", lr=1e-4, weight_decay=0.05)
        )

        # muonH forbids non-zero matrix_weight_decay.
        with self.assertRaisesRegex(ValueError, "matrix_weight_decay=0.0"):
            validate_optimizer_spec(
                OptimizerSpec(
                    kind="muonH",
                    lr=1e-4,
                    extra={"matrix_lr": 0.02, "matrix_weight_decay": 0.01},
                )
            )
        validate_optimizer_spec(
            OptimizerSpec(
                kind="muonH",
                lr=1e-4,
                extra={"matrix_lr": 0.02, "matrix_weight_decay": 0.0},
            )
        )

        # sphere_radius_mode is muonH-only.
        for kind in ("muon", "moonlight"):
            with self.assertRaisesRegex(ValueError, "sphere_radius_mode"):
                validate_optimizer_spec(
                    OptimizerSpec(
                        kind=kind,
                        lr=1e-4,
                        extra={"matrix_lr": 0.02, "sphere_radius_mode": "init_norm"},
                    )
                )

        # The preset fixes adjust_lr_fn; the option may only restate it.
        validate_optimizer_spec(
            OptimizerSpec(kind="moonlight", extra={"adjust_lr_fn": "match_rms_adamw"})
        )
        for kind, other_rule in (
            ("muon", "match_rms_adamw"),
            ("moonlight", "original"),
            ("muonH", "original"),
        ):
            with self.assertRaisesRegex(ValueError, "fixes adjust_lr_fn"):
                validate_optimizer_spec(
                    OptimizerSpec(
                        kind=kind,
                        lr=1e-4,
                        extra={"matrix_lr": 0.02, "adjust_lr_fn": other_rule},
                    )
                )

        # Unknown option, bad ns_dtype, bad ns_steps, bad momentum.
        with self.assertRaisesRegex(ValueError, "unknown optimizer_options"):
            validate_optimizer_spec(OptimizerSpec(kind="moonlight", extra={"bogus": 1}))
        with self.assertRaisesRegex(ValueError, "ns_dtype"):
            validate_optimizer_spec(
                OptimizerSpec(kind="moonlight", extra={"ns_dtype": "float16"})
            )
        with self.assertRaisesRegex(ValueError, "ns_steps"):
            validate_optimizer_spec(
                OptimizerSpec(kind="moonlight", extra={"ns_steps": 0})
            )
        with self.assertRaisesRegex(ValueError, "momentum"):
            validate_optimizer_spec(
                OptimizerSpec(kind="moonlight", extra={"momentum": 1.0})
            )
        with self.assertRaisesRegex(ValueError, "nesterov"):
            validate_optimizer_spec(
                OptimizerSpec(kind="moonlight", extra={"nesterov": "yes"})
            )

    def test_rejects_fsdp1_and_cpu_offload_and_bad_policies(self):
        # Schema rejects runtime=fsdp and optimizer_cpu_offload=True for the matrix presets.
        for kind in ("muon", "moonlight", "muonH"):
            with self.assertRaisesRegex(ValueError, "fsdp2-only"):
                TrainingConfig(runtime="fsdp", optimizer=kind)
            with self.assertRaisesRegex(ValueError, "optimizer_cpu_offload"):
                TrainingConfig(
                    runtime="fsdp2", optimizer=kind, optimizer_cpu_offload=True
                )
            # fsdp2 is accepted when named and when it is the unnamed default.
            for runtime in ("fsdp2", None):
                cfg = TrainingConfig(runtime=runtime, optimizer=kind)
                self.assertEqual(cfg.optimizer, kind)

            # validate_optimizer_spec rejects offload_master and no_decay_1d.
            with self.assertRaisesRegex(ValueError, "optimizer_cpu_offload"):
                validate_optimizer_spec(
                    OptimizerSpec(
                        kind=kind,
                        lr=1e-4,
                        offload_master=True,
                        extra={"matrix_lr": 0.02},
                    )
                )
            with self.assertRaisesRegex(ValueError, "no_decay_1d"):
                validate_optimizer_spec(
                    OptimizerSpec(
                        kind=kind,
                        lr=1e-4,
                        param_group_policy="no_decay_1d",
                        extra={"matrix_lr": 0.02},
                    )
                )

            # BF16Optimizer (FSDP1/DDP runtime adapter) explicitly refuses matrix optimizers.
            model = _SyntheticDraftModel()
            with self.assertRaisesRegex(ValueError, "fsdp2-only"):
                BF16Optimizer(
                    model,
                    optimizer_spec=_preset_spec(kind),
                    scheduler_spec=SchedulerSpec(kind="constant", total_steps=4),
                )

        # adamw and custom non-matrix optimizers refuse muon_matrix policy.
        with self.assertRaisesRegex(ValueError, "muon_matrix"):
            validate_optimizer_spec(
                OptimizerSpec(kind="adamw", param_group_policy="muon_matrix")
            )
        from specforge import optimizer as opt_mod

        opt_mod.register_optimizer(
            "_test_custom_sgd",
            lambda groups, spec: torch.optim.SGD(groups, lr=spec.lr),
        )
        try:
            with self.assertRaisesRegex(ValueError, "muon_matrix"):
                validate_optimizer_spec(
                    OptimizerSpec(
                        kind="_test_custom_sgd", param_group_policy="muon_matrix"
                    )
                )
        finally:
            opt_mod._OPTIMIZERS.pop("_test_custom_sgd", None)

    def test_only_moonlight_inherits_the_adamw_weight_decay(self):
        def matrix_weight_decay(kind, **extra):
            spec = _preset_spec(kind, weight_decay=0.1, extra=extra)
            return resolve_matrix_optimizer_config(spec).matrix_weight_decay

        self.assertEqual(matrix_weight_decay("moonlight"), 0.1)
        self.assertEqual(matrix_weight_decay("muon"), 0.0)
        self.assertEqual(matrix_weight_decay("muon", matrix_weight_decay=0.05), 0.05)

    def test_a_model_without_matrix_parameters_is_refused(self):
        class _Blocks(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.blocks = nn.ModuleList([nn.Linear(4, 4, bias=False)])

        for kind in ("muon", "moonlight", "muonH"):
            with self.subTest(kind=kind):
                with self.assertRaisesRegex(ValueError, "no matrix parameter"):
                    build_optimizer(_Blocks(), _preset_spec(kind))

    def test_non_fp32_master_parameters_are_refused_at_construction(self):
        matrix_bf16 = _TwoMatrixModel()
        matrix_bf16.backbone.layers[0].q_proj.to(torch.bfloat16)
        with self.assertRaisesRegex(
            ValueError,
            r"FP32 master parameter.*backbone\.layers\.0\.q_proj\.weight",
        ):
            build_optimizer(matrix_bf16, _preset_spec("muon"))

        aux_bf16 = _TwoMatrixModel()
        aux_bf16.fusion.fc.to(torch.bfloat16)
        with self.assertRaisesRegex(
            ValueError, r"FP32 master parameter.*fusion\.fc\.weight"
        ):
            build_optimizer(aux_bf16, _preset_spec("muon"))

    def test_mismatched_local_shard_shape_is_refused_at_construction(self):
        model = _TwoMatrixModel()
        sharded = _MatrixPlacement(shard_group=None, shard_world_size=2, shard_rank=0)
        with mock.patch(
            "specforge.optimizers.matrix._inspect_matrix_placement",
            return_value=sharded,
        ):
            with self.assertRaisesRegex(
                ValueError,
                r"backbone\.layers\.0\.q_proj\.weight.*local shard shape \(5, 4\).*\(3, 4\)",
            ):
                build_optimizer(model, _preset_spec("muon"))

    def test_validate_optimizer_resume_metadata_blocks_option_drift(self):
        base_spec = _preset_spec("muonH", extra={"sphere_radius_mode": "init_norm"})
        saved = {
            "optimizer_type": base_spec.kind,
            "param_group_policy": base_spec.param_group_policy,
            "optimizer_options": dict(base_spec.extra),
        }
        validate_optimizer_resume_metadata(saved, optimizer_spec=base_spec)

        # Switching optimizer preset, ns_dtype, matrix_lr, or sphere_radius_mode fails.
        for bad_spec in (
            _preset_spec("muon"),
            _preset_spec("moonlight"),
            OptimizerSpec(kind="adamw"),
            _preset_spec(
                "muonH",
                ns_dtype="float32",
                extra={"sphere_radius_mode": "init_norm"},
            ),
            _preset_spec(
                "muonH",
                extra={"matrix_lr": 0.05, "sphere_radius_mode": "init_norm"},
            ),
            _preset_spec(
                "muonH",
                extra={"sphere_radius_mode": "sqrt_fan_out"},
            ),
        ):
            with self.assertRaises(ValueError):
                validate_optimizer_resume_metadata(saved, optimizer_spec=bad_spec)


# ---------------------------------------------------------------------------
# 2. Golden Partition Manifests for Every Canonical Draft
# ---------------------------------------------------------------------------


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
                    # Build groups through both explicit 'muon_matrix' and default policy.
                    for policy in ("muon_matrix", "default"):
                        groups = build_param_groups(
                            model.named_parameters(),
                            OptimizerSpec(
                                kind="muon",
                                lr=1e-4,
                                weight_decay=0.01,
                                param_group_policy=policy,
                                extra={"matrix_lr": 0.02},
                            ),
                        )
                        matrix_groups = [g for g in groups if g["is_matrix"]]
                        self.assertEqual(len(matrix_groups), 1)
                        self.assertEqual(
                            len(matrix_groups[0]["params"]),
                            len(manifest.matrix),
                        )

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


# ---------------------------------------------------------------------------
# 3. Single-Rank Numerics, torch.optim.Muon Oracle, Scheduler & Resume Tests
# ---------------------------------------------------------------------------


class MatrixOptimizerNumericsAndOracleTest(unittest.TestCase):
    def test_bitwise_parity_with_torch_optim_muon_and_adamw(self):
        """muon (original) and moonlight (match_rms_adamw) match torch.optim.Muon bit-for-bit."""
        self.assertTrue(
            hasattr(torch.optim, "Muon"),
            "PyTorch 2.14 torch.optim.Muon oracle is required",
        )
        for kind, adjust_lr_fn in (
            ("muon", "original"),
            ("moonlight", "match_rms_adamw"),
        ):
            for nesterov in (True, False):
                for wd in (0.0, 0.05):
                    with self.subTest(kind=kind, nesterov=nesterov, wd=wd):
                        torch.manual_seed(123)
                        model_ours = _SyntheticDraftModel()
                        model_ref = copy.deepcopy(model_ours)

                        matrix_lr = 0.02 if kind == "muon" else 3e-3
                        adamw_lr = 3e-3
                        spec = OptimizerSpec(
                            kind=kind,
                            lr=adamw_lr,
                            weight_decay=wd,
                            param_group_policy="muon_matrix",
                            extra={
                                "matrix_lr": matrix_lr,
                                "matrix_weight_decay": wd,
                                "momentum": 0.95,
                                "nesterov": nesterov,
                                "ns_steps": 5,
                                "ns_dtype": "bfloat16",
                            },
                        )
                        opt_ours = build_optimizer(model_ours, spec)

                        # Build exact oracle with torch.optim.Muon + torch.optim.AdamW.
                        manifest = classify_muon_parameters(
                            model_ref.named_parameters()
                        )
                        group_map = manifest.as_group_map()
                        ref_matrix = [
                            p
                            for n, p in model_ref.named_parameters()
                            if p.requires_grad and group_map[n] == "matrix"
                        ]
                        ref_decay = [
                            p
                            for n, p in model_ref.named_parameters()
                            if p.requires_grad and group_map[n] == "adamw_decay"
                        ]
                        ref_no_decay = [
                            p
                            for n, p in model_ref.named_parameters()
                            if p.requires_grad and group_map[n] == "adamw_no_decay"
                        ]
                        opt_ref_muon = torch.optim.Muon(
                            ref_matrix,
                            lr=matrix_lr,
                            weight_decay=wd,
                            momentum=0.95,
                            nesterov=nesterov,
                            ns_steps=5,
                            adjust_lr_fn=adjust_lr_fn,
                        )
                        opt_ref_adamw = torch.optim.AdamW(
                            [
                                {"params": ref_decay, "weight_decay": wd},
                                {"params": ref_no_decay, "weight_decay": 0.0},
                            ],
                            lr=adamw_lr,
                            betas=(0.9, 0.999),
                            eps=1e-8,
                        )

                        for step in range(5):
                            _assign_deterministic_grads(model_ours, step)
                            _assign_deterministic_grads(model_ref, step)
                            opt_ours.step()
                            opt_ref_muon.step()
                            opt_ref_adamw.step()
                            opt_ours.zero_grad(set_to_none=True)
                            opt_ref_muon.zero_grad(set_to_none=True)
                            opt_ref_adamw.zero_grad(set_to_none=True)

                            for (name, p_ours), (_, p_ref) in zip(
                                model_ours.named_parameters(),
                                model_ref.named_parameters(),
                            ):
                                self.assertTrue(
                                    torch.equal(p_ours, p_ref),
                                    f"step {step} param {name} differed from oracle: "
                                    f"max_diff={(p_ours - p_ref).abs().max().item()}",
                                )

    def test_muonh_hyperball_invariants_modes_and_zero_init_guard(self):
        # 1. Zero-initialized matrix fails loudly with parameter name under both
        # init_norm and shape-based radius modes.
        for mode in ("init_norm", "unit"):
            with self.subTest(zero_init_mode=mode):
                torch.manual_seed(0)
                bad_model = _SyntheticDraftModel()
                with torch.no_grad():
                    bad_model.backbone.layers[0].self_attn.v_proj.weight.zero_()
                opt_bad = build_optimizer(
                    bad_model,
                    _preset_spec("muonH", extra={"sphere_radius_mode": mode}),
                )
                _assign_deterministic_grads(bad_model, 0)
                with self.assertRaisesRegex(
                    ValueError, r"backbone\.layers\.0\.self_attn\.v_proj\.weight"
                ):
                    opt_bad.step()

        # 2. All sphere_radius_mode variants maintain exact FP32 target radius R.
        for mode in (
            "init_norm",
            "sqrt_fan_out",
            "sqrt_min_dim",
            "sqrt_max_dim",
            "unit",
        ):
            with self.subTest(sphere_radius_mode=mode):
                torch.manual_seed(42)
                model = _SyntheticDraftModel()
                initial_norms = {
                    name: p.detach().float().norm().item()
                    for name, p in model.named_parameters()
                    if p.requires_grad
                }
                opt = build_optimizer(
                    model,
                    _preset_spec("muonH", extra={"sphere_radius_mode": mode}),
                )
                matrix_params = [
                    (name, p)
                    for name, p in model.named_parameters()
                    if p.requires_grad
                    and any(
                        p is mp
                        for g in opt.param_groups
                        if g["is_matrix"]
                        for mp in g["params"]
                    )
                ]
                for step in range(12):
                    _assign_deterministic_grads(model, step)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    for name, p in matrix_params:
                        m, n = p.shape
                        expected_r = {
                            "init_norm": initial_norms[name],
                            "sqrt_fan_out": math.sqrt(m),
                            "sqrt_min_dim": math.sqrt(min(m, n)),
                            "sqrt_max_dim": math.sqrt(max(m, n)),
                            "unit": 1.0,
                        }[mode]
                        stored_r = float(opt.state[p]["sphere_radius"].item())
                        self.assertAlmostEqual(stored_r, expected_r, places=5)
                        actual_norm = float(p.detach().float().norm().item())
                        self.assertTrue(
                            math.isclose(
                                actual_norm, expected_r, rel_tol=1e-6, abs_tol=1e-6
                            ),
                            f"step {step} {name}: norm={actual_norm} != R={expected_r}",
                        )

    def test_muonh_matches_independent_hyperball_formula(self):
        """Compare muonH against a standalone implementation of the Hyperball update."""
        ns_eps = 1e-7
        momentum = 0.95
        matrix_lr = 0.02
        adamw_lr = 3e-3
        a, b, c = (3.4445, -4.7750, 2.0315)

        def _ref_ns_fp32(mat: torch.Tensor) -> torch.Tensor:
            x = mat.float()
            transposed = x.size(0) > x.size(1)
            if transposed:
                x = x.T
            x = x / x.norm().clamp(min=ns_eps)
            for _ in range(5):
                gram = x @ x.T
                x = a * x + (b * gram + c * (gram @ gram)) @ x
            return x.T if transposed else x

        for mode in ("init_norm", "unit", "sqrt_fan_out"):
            for nesterov in (True, False):
                with self.subTest(sphere_radius_mode=mode, nesterov=nesterov):
                    torch.manual_seed(17)
                    model_ours = _SyntheticDraftModel()
                    model_ref = copy.deepcopy(model_ours)
                    spec = OptimizerSpec(
                        kind="muonH",
                        lr=adamw_lr,
                        weight_decay=0.02,
                        param_group_policy="muon_matrix",
                        extra={
                            "matrix_lr": matrix_lr,
                            "momentum": momentum,
                            "nesterov": nesterov,
                            "ns_steps": 5,
                            "ns_dtype": "float32",
                            "ns_eps": ns_eps,
                            "sphere_radius_mode": mode,
                        },
                    )
                    opt_ours = build_optimizer(model_ours, spec)

                    group_map = classify_muon_parameters(
                        model_ref.named_parameters()
                    ).as_group_map()
                    ref_matrix = [
                        p
                        for n, p in model_ref.named_parameters()
                        if p.requires_grad and group_map[n] == "matrix"
                    ]
                    ref_decay = [
                        p
                        for n, p in model_ref.named_parameters()
                        if p.requires_grad and group_map[n] == "adamw_decay"
                    ]
                    ref_no_decay = [
                        p
                        for n, p in model_ref.named_parameters()
                        if p.requires_grad and group_map[n] == "adamw_no_decay"
                    ]
                    opt_ref_adamw = torch.optim.AdamW(
                        [
                            {"params": ref_decay, "weight_decay": 0.02},
                            {"params": ref_no_decay, "weight_decay": 0.0},
                        ],
                        lr=adamw_lr,
                    )
                    ref_buffers: Dict[int, torch.Tensor] = {}
                    ref_radii: Dict[int, torch.Tensor] = {}

                    for step in range(4):
                        _assign_deterministic_grads(model_ours, step)
                        _assign_deterministic_grads(model_ref, step)
                        opt_ours.step()
                        with torch.no_grad():
                            for p in ref_matrix:
                                if id(p) not in ref_radii:
                                    w0_norm = p.float().square().sum().sqrt()
                                    if mode == "init_norm":
                                        r = w0_norm
                                    elif mode == "unit":
                                        r = torch.tensor(1.0, dtype=torch.float32)
                                        p.mul_(r / w0_norm)
                                    else:
                                        r = torch.tensor(
                                            math.sqrt(p.shape[0]), dtype=torch.float32
                                        )
                                        p.mul_(r / w0_norm)
                                    ref_radii[id(p)] = r
                                r = ref_radii[id(p)]
                                buf = ref_buffers.setdefault(id(p), torch.zeros_like(p))
                                buf.lerp_(p.grad, 1.0 - momentum)
                                upd = p.grad.lerp(buf, momentum) if nesterov else buf
                                ortho = _ref_ns_fp32(upd)
                                unit_dir = ortho / (ortho.norm() + ns_eps)
                                cand = p - matrix_lr * r * unit_dir
                                p.copy_(cand * (r / (cand.norm() + ns_eps)))
                        opt_ref_adamw.step()
                        opt_ours.zero_grad(set_to_none=True)
                        opt_ref_adamw.zero_grad(set_to_none=True)

                        for (name, p_ours), (_, p_ref) in zip(
                            model_ours.named_parameters(),
                            model_ref.named_parameters(),
                        ):
                            self.assertTrue(
                                torch.allclose(p_ours, p_ref, atol=1e-6, rtol=1e-6),
                                f"step {step} {name}: max_diff="
                                f"{(p_ours - p_ref).abs().max().item()}",
                            )

    def test_ns_dtype_bf16_vs_fp32_error_band_and_tiny_lr_fp32_writeback(self):
        torch.manual_seed(9)
        g = torch.randn(16, 12, dtype=torch.float32)
        o_bf16 = newton_schulz_orthogonalize(g, ns_dtype=torch.bfloat16).float()
        o_fp32 = newton_schulz_orthogonalize(g, ns_dtype=torch.float32)
        rel_err = (o_bf16 - o_fp32).norm() / o_fp32.norm()
        self.assertGreater(rel_err.item(), 0.0)
        self.assertLess(rel_err.item(), 5e-2)

        # Tiny LR must still update FP32 master weights (not swallowed by bf16 rounding).
        torch.manual_seed(7)
        model = _SyntheticDraftModel()
        before = model.backbone.layers[0].self_attn.q_proj.weight.detach().clone()
        opt = build_optimizer(
            model,
            _preset_spec("muon", extra={"matrix_lr": 1e-5, "ns_dtype": "bfloat16"}),
        )
        _assign_deterministic_grads(model, 0)
        opt.step()
        after = model.backbone.layers[0].self_attn.q_proj.weight.detach()
        self.assertFalse(torch.equal(before, after))
        self.assertLess((after - before).abs().max().item(), 1e-3)

    def test_lr_schedulers_and_learning_rate_metrics(self):
        for sched_kind, sched_extra in (
            ("cosine", {}),
            ("linear", {}),
            ("constant", {}),
            ("wsd", {"decay_ratio": 0.4, "decay_style": "cosine"}),
        ):
            with self.subTest(scheduler=sched_kind):
                torch.manual_seed(1)
                model = _SyntheticDraftModel()
                opt_spec = _preset_spec("muon", lr=1e-3, extra={"matrix_lr": 2e-2})
                sched_spec = SchedulerSpec(
                    kind=sched_kind,
                    total_steps=10,
                    warmup_ratio=0.2,
                    min_lr_ratio=0.0 if sched_kind == "constant" else 0.1,
                    extra=sched_extra,
                )
                backend = FSDPTrainingBackend(
                    ParallelConfig(),
                    optimizer_spec=opt_spec,
                    scheduler_spec=sched_spec,
                    max_grad_norm=1.0,
                )
                backend.module = model
                opt = build_optimizer(model, opt_spec)
                sched = build_lr_scheduler(opt, sched_spec)
                backend.set_optimizer(opt, scheduler=sched)

                # Distinct matrix/adamw LRs emit lr_matrix and lr_adamw while keeping
                # backend.learning_rate() backward-compatible (scalar float).
                for step in range(4):
                    lr_metrics = backend.learning_rate_metrics()
                    self.assertIn("lr_matrix", lr_metrics)
                    self.assertIn("lr_adamw", lr_metrics)
                    self.assertAlmostEqual(
                        lr_metrics["lr_matrix"] / lr_metrics["lr_adamw"],
                        20.0,
                        places=6,
                    )
                    self.assertEqual(backend.learning_rate(), lr_metrics["lr_matrix"])
                    _assign_deterministic_grads(model, step)
                    backend.step()

        # Distinct matrix/adamw LRs stay emitted even when a schedule decays both to 0.
        model_zero = _SyntheticDraftModel()
        opt_zero_spec = _preset_spec("muon", lr=1e-3, extra={"matrix_lr": 2e-2})
        sched_zero_spec = SchedulerSpec(
            kind="linear", total_steps=2, warmup_ratio=0.0, min_lr_ratio=0.0
        )
        backend_zero = FSDPTrainingBackend(
            ParallelConfig(),
            optimizer_spec=opt_zero_spec,
            scheduler_spec=sched_zero_spec,
            max_grad_norm=1.0,
        )
        backend_zero.module = model_zero
        opt_zero = build_optimizer(model_zero, opt_zero_spec)
        backend_zero.set_optimizer(
            opt_zero, scheduler=build_lr_scheduler(opt_zero, sched_zero_spec)
        )
        for step in range(2):
            _assign_deterministic_grads(model_zero, step)
            backend_zero.step()
        self.assertEqual(
            backend_zero.learning_rate_metrics(), {"lr_matrix": 0.0, "lr_adamw": 0.0}
        )

        # When matrix_lr == adamw_lr (default moonlight), learning_rate_metrics is empty.
        model_ml = _SyntheticDraftModel()
        opt_ml_spec = _preset_spec("moonlight", lr=1e-3)
        backend_ml = FSDPTrainingBackend(ParallelConfig(), max_grad_norm=1.0)
        backend_ml.module = model_ml
        opt_ml = build_optimizer(model_ml, opt_ml_spec)
        backend_ml.set_optimizer(
            opt_ml,
            scheduler=build_lr_scheduler(
                opt_ml,
                SchedulerSpec(kind="constant", total_steps=4, warmup_ratio=0.0),
            ),
        )
        self.assertEqual(backend_ml.learning_rate_metrics(), {})

    def test_single_rank_resume_exact_equivalence_all_presets(self):
        sched_spec = SchedulerSpec(
            kind="wsd",
            total_steps=8,
            warmup_ratio=0.25,
            min_lr_ratio=0.1,
            extra={"decay_ratio": 0.5, "decay_style": "linear"},
        )
        for kind in ("muon", "moonlight", "muonH"):
            with self.subTest(kind=kind):
                opt_spec = _preset_spec(kind, lr=2e-3, weight_decay=0.02)

                def _make():
                    torch.manual_seed(55)
                    m = _SyntheticDraftModel()
                    b = FSDPTrainingBackend(
                        ParallelConfig(),
                        optimizer_spec=opt_spec,
                        scheduler_spec=sched_spec,
                        max_grad_norm=0.5,
                    )
                    b.module = m
                    o = build_optimizer(m, opt_spec)
                    s = build_lr_scheduler(o, sched_spec)
                    b.set_optimizer(o, scheduler=s)
                    return m, b

                m_full, b_full = _make()
                for step in range(2):
                    _assign_deterministic_grads(m_full, step)
                    b_full.step()
                saved = b_full._torch_optimizer_state_dict(
                    include_params=True, format_key="parameters_are_masters"
                )

                # Continue uninterrupted for 3 more steps.
                lrs_full = []
                for step in range(2, 5):
                    _assign_deterministic_grads(m_full, step)
                    b_full.step()
                    lrs_full.append(b_full.optimizer.group_learning_rates())

                # Resume from checkpoint and run the same 3 steps.
                m_res, b_res = _make()
                b_res._load_torch_optimizer_state_dict(
                    saved, restore_params=True, format_key="parameters_are_masters"
                )
                restore_optimizer_kernel_state(b_res.optimizer)
                lrs_res = []
                for step in range(2, 5):
                    _assign_deterministic_grads(m_res, step)
                    b_res.step()
                    lrs_res.append(b_res.optimizer.group_learning_rates())

                self.assertEqual(lrs_full, lrs_res)
                for (name, p_a), (_, p_b) in zip(
                    m_full.named_parameters(), m_res.named_parameters()
                ):
                    self.assertTrue(
                        torch.equal(p_a, p_b),
                        f"{kind} resume mismatch on {name}",
                    )
                    st_a = b_full.optimizer.state.get(p_a, {})
                    st_b = b_res.optimizer.state.get(p_b, {})
                    self.assertEqual(set(st_a), set(st_b))
                    for k in st_a:
                        if torch.is_tensor(st_a[k]):
                            self.assertTrue(
                                torch.equal(st_a[k], st_b[k]), f"{name}.{k}"
                            )

    def test_lpt_owner_assignment_is_deterministic_and_balanced(self):
        shapes = [(64, 64), (64, 64), (32, 64), (32, 64), (16, 32), (16, 32)]
        owners_a = lpt_assign_owners(shapes, 2)
        owners_b = lpt_assign_owners(shapes, 2)
        self.assertEqual(owners_a, owners_b)
        loads = [0, 0]
        for (m, n), owner in zip(shapes, owners_a):
            loads[owner] += m * n * min(m, n)
        self.assertEqual(loads[0], loads[1])


# ---------------------------------------------------------------------------
# 4. Multi-Rank FSDP2 Distributed Parity & Resume Tests (Gloo)
# ---------------------------------------------------------------------------


def _reference_single_rank_steps(
    kind: str,
    *,
    num_steps: int,
    ns_dtype: str = "bfloat16",
    max_grad_norm: float = 1e6,
    model_factory=_SyntheticDraftModel,
    extra: Mapping[str, object] | None = None,
    device: str = "cpu",
) -> Dict[str, torch.Tensor]:
    torch.manual_seed(77)
    model = model_factory().to(device)
    # Match FSDP2's bf16-init -> fp32-master conversion so starting masters match bit-for-bit.
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.copy_(p.to(torch.bfloat16).to(torch.float32))
    opt_spec = _preset_spec(
        kind, lr=2e-3, weight_decay=0.02, ns_dtype=ns_dtype, extra=extra
    )
    sched_spec = SchedulerSpec(kind="cosine", total_steps=10, warmup_ratio=0.2)
    backend = FSDPTrainingBackend(
        ParallelConfig(),
        optimizer_spec=opt_spec,
        scheduler_spec=sched_spec,
        max_grad_norm=max_grad_norm,
    )
    backend.module = model
    opt = build_optimizer(model, opt_spec)
    sched = build_lr_scheduler(opt, sched_spec)
    backend.set_optimizer(opt, scheduler=sched)
    for step in range(num_steps):
        _assign_deterministic_grads(model, step)
        backend.step()
    return _gather_full_params(model)


def _distributed_parity_worker(
    rank: int,
    world_size: int,
    _out_dir: str,
    kind: str,
    sharding: str,
    ns_dtype: str,
    num_steps: int,
    two_matrix_only: bool,
    grad_bf16: bool,
    max_grad_norm: float,
):
    backend = None
    try:
        torch.manual_seed(77)
        model = (_TwoMatrixModel() if two_matrix_only else _SyntheticDraftModel()).to(
            torch.bfloat16
        )
        opt_spec = _preset_spec(
            kind,
            lr=2e-3,
            weight_decay=0.02,
            ns_dtype=ns_dtype,
        )
        sched_spec = SchedulerSpec(kind="cosine", total_steps=10, warmup_ratio=0.2)
        precision = _FSDP2_BF16_GRAD if grad_bf16 else _FSDP2_BF16
        backend = FSDP2TrainingBackend(
            ParallelConfig(
                world_size=world_size,
                sharding_strategy=sharding,
                fsdp_process_group=dist.group.WORLD,
            ),
            optimizer_spec=opt_spec,
            scheduler_spec=sched_spec,
            max_grad_norm=max_grad_norm,
            precision=precision,
        )
        backend.prepare_model(model)
        for step in range(num_steps):
            _assign_deterministic_grads(model, step)
            backend.step()
        full_params = _gather_full_params(model)
        radii: Dict[str, float] = {}
        if kind == "muonH":
            for name, p in model.named_parameters():
                if p.requires_grad and "sphere_radius" in backend.optimizer.state.get(
                    p, {}
                ):
                    radii[name] = float(
                        backend.optimizer.state[p]["sphere_radius"].item()
                    )
        return {"rank": rank, "params": full_params, "radii": radii}
    finally:
        if backend is not None:
            backend.close()


def _sharded_resume_worker(
    rank: int, world_size: int, _out_dir: str, kind: str, sharding: str
):
    b_full = None
    b_res = None
    try:
        opt_spec = _preset_spec(kind, lr=2e-3, weight_decay=0.02)
        sched_spec = SchedulerSpec(
            kind="wsd",
            total_steps=8,
            warmup_ratio=0.25,
            min_lr_ratio=0.1,
            extra={"decay_ratio": 0.5, "decay_style": "cosine"},
        )

        def _build():
            torch.manual_seed(31)
            m = _SyntheticDraftModel().to(torch.bfloat16)
            b = FSDP2TrainingBackend(
                ParallelConfig(
                    world_size=world_size,
                    sharding_strategy=sharding,
                    fsdp_process_group=dist.group.WORLD,
                ),
                optimizer_spec=opt_spec,
                scheduler_spec=sched_spec,
                max_grad_norm=0.5,
                precision=_FSDP2_BF16,
            )
            b.prepare_model(m)
            return m, b

        m_full, b_full = _build()
        for step in range(2):
            _assign_deterministic_grads(m_full, step)
            b_full.step()
        saved = copy.deepcopy(b_full.state_dict())

        lrs_full = []
        for step in range(2, 5):
            _assign_deterministic_grads(m_full, step)
            b_full.step()
            lrs_full.append(b_full.optimizer.group_learning_rates())

        m_res, b_res = _build()
        b_res.load_state_dict({"optimizer": saved["optimizer"], "rng": saved["rng"]})
        lrs_res = []
        for step in range(2, 5):
            _assign_deterministic_grads(m_res, step)
            b_res.step()
            lrs_res.append(b_res.optimizer.group_learning_rates())

        full_a = _gather_full_params(m_full)
        full_b = _gather_full_params(m_res)
        return {
            "rank": rank,
            "lrs_match": lrs_full == lrs_res,
            "weights_match": all(torch.equal(full_a[k], full_b[k]) for k in full_a),
        }
    finally:
        for b in (b_res, b_full):
            if b is not None:
                b.close()


@unittest.skipUnless(_GLOO, "needs gloo")
class FSDP2MatrixOptimizerDistributedTest(unittest.TestCase):
    def _assert_parity(
        self,
        *,
        kind: str,
        sharding: str,
        world_size: int,
        ns_dtype: str = "bfloat16",
        num_steps: int = 3,
        two_matrix_only: bool = False,
        grad_bf16: bool = False,
        max_grad_norm: float = 1e6,
        allow_clip_rounding: bool = False,
    ) -> None:
        model_factory = _TwoMatrixModel if two_matrix_only else _SyntheticDraftModel
        ref = _reference_single_rank_steps(
            kind,
            num_steps=num_steps,
            ns_dtype=ns_dtype,
            max_grad_norm=max_grad_norm,
            model_factory=model_factory,
        )
        reports = spawn_gloo(
            _distributed_parity_worker,
            kind,
            sharding,
            ns_dtype,
            num_steps,
            two_matrix_only,
            grad_bf16,
            max_grad_norm,
            world=world_size,
        )
        self.assertEqual(len(reports), world_size)
        for report in reports:
            got = report["params"]
            self.assertEqual(set(got), set(ref))
            for name, ref_tensor in ref.items():
                got_tensor = got[name]
                if (kind == "muonH" and sharding != "NO_SHARD") or allow_clip_rounding:
                    # Sharded muonH Frobenius norm reduction (and active global
                    # grad-norm clipping) sum squares across ranks in a different
                    # order than 1-rank; bound to FP32 summation noise.
                    self.assertTrue(
                        torch.allclose(got_tensor, ref_tensor, atol=1e-6, rtol=1e-6),
                        f"{kind}/{sharding}/w{world_size} param {name} exceeded tol: "
                        f"max_diff={(got_tensor - ref_tensor).abs().max().item()}",
                    )
                else:
                    self.assertTrue(
                        torch.equal(got_tensor, ref_tensor),
                        f"{kind}/{sharding}/w{world_size}/{ns_dtype} param {name} not "
                        f"bitwise equal: max_diff={(got_tensor - ref_tensor).abs().max().item()}",
                    )
            if kind == "muonH":
                for name, target_r in report["radii"].items():
                    actual_r = float(got[name].float().norm().item())
                    self.assertTrue(
                        math.isclose(actual_r, target_r, rel_tol=1e-6, abs_tol=1e-6),
                        f"{sharding} {name}: norm={actual_r} != R={target_r}",
                    )

    def test_no_shard_2rank_bitwise_parity_all_presets(self):
        for kind in ("muon", "moonlight", "muonH"):
            with self.subTest(kind=kind):
                self._assert_parity(kind=kind, sharding="NO_SHARD", world_size=2)

    def test_sharded_2rank_parity_shard_grad_op_and_full_shard_all_presets(self):
        for sharding in ("SHARD_GRAD_OP", "FULL_SHARD"):
            for kind in ("muon", "moonlight", "muonH"):
                with self.subTest(sharding=sharding, kind=kind):
                    self._assert_parity(kind=kind, sharding=sharding, world_size=2)

    def test_sharded_4rank_uneven_empty_shards_and_idle_owner_ranks(self):
        # 4 ranks on _SyntheticDraftModel exercises uneven (5,4)/(7,4)/(3,8) AND
        # empty shards (2,4) on ranks 2,3 + aux (1,4)/(1,) empty on ranks 1,2,3!
        for kind in ("muon", "moonlight", "muonH"):
            with self.subTest(case="uneven_and_empty_shards", kind=kind):
                self._assert_parity(
                    kind=kind,
                    sharding="SHARD_GRAD_OP",
                    world_size=4,
                    ns_dtype="bfloat16",
                )
        # 4 ranks with only 2 matrices -> ranks 2 & 3 own 0 matrices (0-size all_to_all).
        for kind in ("muon", "muonH"):
            with self.subTest(case="p_greater_than_k", kind=kind):
                self._assert_parity(
                    kind=kind,
                    sharding="FULL_SHARD",
                    world_size=4,
                    two_matrix_only=True,
                )
        # ns_dtype="float32" + bf16 gradient_dtype sharded bitwise parity.
        self._assert_parity(
            kind="muon",
            sharding="SHARD_GRAD_OP",
            world_size=2,
            ns_dtype="float32",
            grad_bf16=True,
        )
        # Active global gradient clipping on sharded FSDP2 matches 1-rank within FP32
        # summation tolerance.
        self._assert_parity(
            kind="muon",
            sharding="SHARD_GRAD_OP",
            world_size=2,
            max_grad_norm=0.5,
            allow_clip_rounding=True,
        )

    def test_sharded_resume_exact_equivalence_all_presets(self):
        for sharding in ("SHARD_GRAD_OP", "FULL_SHARD"):
            for kind in ("muon", "moonlight", "muonH"):
                with self.subTest(sharding=sharding, kind=kind):
                    reports = spawn_gloo(
                        _sharded_resume_worker,
                        kind,
                        sharding,
                        world=2,
                    )
                    for report in reports:
                        self.assertTrue(report["lrs_match"])
                        self.assertTrue(report["weights_match"])


# ---------------------------------------------------------------------------
# CUDA + NCCL: parity with one GPU, and the host syncs of a step
# ---------------------------------------------------------------------------

_CUDA_SHARDINGS = ("NO_SHARD", "SHARD_GRAD_OP", "FULL_SHARD")
_CUDA_KINDS = ("muon", "moonlight", "muonH")


def _cuda_parity_worker(rank: int, world_size: int, _out_dir: str):
    from tests.test_runtime.test_dflash_host_syncs import _CountSyncs

    reports = {}
    for sharding in _CUDA_SHARDINGS:
        for kind in _CUDA_KINDS:
            torch.manual_seed(77)
            model = _SyntheticDraftModel().to("cuda", torch.bfloat16)
            backend = FSDP2TrainingBackend(
                ParallelConfig(
                    world_size=world_size,
                    sharding_strategy=sharding,
                    fsdp_process_group=dist.group.WORLD,
                ),
                optimizer_spec=_preset_spec(kind, lr=2e-3, weight_decay=0.02),
                scheduler_spec=SchedulerSpec(
                    kind="cosine", total_steps=10, warmup_ratio=0.2
                ),
                max_grad_norm=1e6,
                precision=_FSDP2_BF16,
            )
            try:
                backend.prepare_model(model)
                for step in range(3):
                    _assign_deterministic_grads(model, step)
                    backend.step()
                params = _gather_full_params(model)
                # A warmed-up optimizer step: momentum, the exchanges, AdamW.
                _assign_deterministic_grads(model, 3)
                with _CountSyncs() as syncs:
                    backend.optimizer.step()
                reports[f"{sharding} {kind}"] = {
                    "params": params,
                    "step_syncs": syncs.count,
                    "aux_fused": [
                        group["fused"]
                        for group in backend.optimizer.param_groups
                        if not group["is_matrix"]
                    ],
                }
            finally:
                backend.close()
    return reports


@unittest.skipUnless(CUDA and NGPU >= 2, "requires >=2 CUDA GPUs")
class FSDP2MatrixOptimizerCudaTest(unittest.TestCase):
    def test_two_nccl_ranks_match_one_gpu_without_a_host_sync(self):
        references = {
            kind: _reference_single_rank_steps(kind, num_steps=3, device="cuda")
            for kind in _CUDA_KINDS
        }
        for reports in _spawn_nccl(_cuda_parity_worker, world=2):
            for sharding in _CUDA_SHARDINGS:
                for kind in _CUDA_KINDS:
                    with self.subTest(sharding=sharding, kind=kind):
                        report = reports[f"{sharding} {kind}"]
                        self.assertEqual(report["step_syncs"], 0)
                        self.assertTrue(report["aux_fused"])
                        self.assertTrue(all(report["aux_fused"]))
                        for name, ref_tensor in references[kind].items():
                            got_tensor = report["params"][name]
                            if kind == "muonH" and sharding != "NO_SHARD":
                                # The pullback norm is summed in rank order.
                                self.assertTrue(
                                    torch.allclose(
                                        got_tensor, ref_tensor, atol=1e-6, rtol=1e-6
                                    ),
                                    f"{name}: max_diff="
                                    f"{(got_tensor - ref_tensor).abs().max().item()}",
                                )
                            else:
                                self.assertTrue(
                                    torch.equal(got_tensor, ref_tensor),
                                    f"{name}: max_diff="
                                    f"{(got_tensor - ref_tensor).abs().max().item()}",
                                )


# ---------------------------------------------------------------------------
# 5. End-to-End Canonical Draft Training + Resume Smoke Test on FSDP2
# ---------------------------------------------------------------------------


@unittest.skipUnless(_GLOO, "needs gloo")
class CanonicalEndToEndMatrixOptimizerTest(unittest.TestCase):
    def test_canonical_dflash2_and_eagle3_train_and_resume_on_fsdp2(self):
        selected = {
            d.architecture: d
            for d in drafts()
            if d.architecture in ("DFlash2DraftModel", "Eagle3DraftModel")
            # The MTP-conditioned draft shares DFlash2's architecture name.
            and d.spec_config.mtp_conditioning is None
        }
        cases = (
            (
                "DFlash2DraftModel",
                "muon",
                ["training.optimizer_options.matrix_lr=0.02"],
            ),
            (
                "DFlash2DraftModel",
                "muonH",
                ["training.optimizer_options.matrix_lr=0.02"],
            ),
            ("Eagle3DraftModel", "moonlight", []),
        )
        for arch, opt_kind, opt_overrides in cases:
            with self.subTest(architecture=arch, optimizer=opt_kind):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    cfg_path = write_run(root, selected[arch], records=3)
                    common = [
                        "training.runtime=fsdp2",
                        "training.fsdp_sharding=SHARD_GRAD_OP",
                        f"training.optimizer={opt_kind}",
                        "training.param_group_policy=muon_matrix",
                        "training.log_interval=1",
                        "training.save_interval=2",
                        "training.max_steps=4",
                        *opt_overrides,
                    ]
                    with process_group(root):
                        # Uninterrupted 4-step run.
                        train(cfg_path, *common)
                        full_state = training_state(
                            checkpoint_dir(root / "reference", 4)
                        )

                        # Stop at step 2, resume to step 4, verify exact match.
                        resumed_out = root / "resumed"
                        train(
                            cfg_path,
                            *common,
                            "training.max_steps=2",
                            f"output_dir={resumed_out}",
                        )
                        train(
                            cfg_path,
                            *common,
                            f"resume={checkpoint_dir(resumed_out, 2)}",
                            f"output_dir={resumed_out}",
                        )
                        resumed_state = training_state(checkpoint_dir(resumed_out, 4))

                    for key, expected_tensor in full_state["draft_state_dict"].items():
                        actual_tensor = resumed_state["draft_state_dict"][key]
                        self.assertTrue(
                            torch.equal(actual_tensor, expected_tensor),
                            f"{arch}/{opt_kind} resumed weight {key} drifted",
                        )


if __name__ == "__main__":
    unittest.main()
