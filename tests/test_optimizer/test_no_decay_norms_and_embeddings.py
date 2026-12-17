"""Tests for the ``no_decay_norms_and_embeddings`` parameter-group policy."""

from __future__ import annotations

import unittest
from dataclasses import replace

import torch
from torch import nn

from specforge.config import Config
from specforge.config.draft.architecture.dspark import MarkovHeadSpec
from specforge.config.draft.attention import MLASpec
from specforge.config.draft.codec import encode_config
from specforge.config.draft.norm import RMSNormSpec
from specforge.config.draft.residual import GatedHCResidualSpec, MHCResidualSpec
from specforge.config.draft.rope import DefaultRoPESpec
from specforge.modeling import build_draft_model
from specforge.modeling.draft.heads.confidence import AcceptRatePredictor
from specforge.modeling.draft.heads.markov import build_markov_head
from specforge.modeling.draft.layers import DecoderLayer, MLAAttention, MoEFFN
from specforge.modeling.draft.layers.residual import GatedHCResidual, MHCResidual
from specforge.optimizer import (
    BF16Optimizer,
    build_optimizer,
    build_param_groups,
    optimizer_resume_metadata,
    registered_param_group_policies,
    validate_optimizer_resume_metadata,
    validate_optimizer_spec,
)
from specforge.training.canonical import resolve_run
from specforge.training.contracts import OptimizerSpec
from tests.test_config.draft_fixtures import draft_config
from tests.test_config.test_draft_mtp_spec import mtp_config
from tests.test_modeling.test_canonical_dflash2 import dflash2_config
from tests.test_modeling.test_canonical_dmtp import model_config as dmtp_config
from tests.test_modeling.test_canonical_domino import model_config as domino_config
from tests.test_modeling.test_canonical_dspark import model_config as dspark_config
from tests.test_modeling.test_canonical_dspine import model_config as dspine_config
from tests.test_modeling.test_canonical_eagle3 import model_config as eagle_config
from tests.test_modeling.test_canonical_peagle import model_config as peagle_config
from tests.test_modeling.test_draft_moe_ffn import qwen_spec

_POLICY = "no_decay_norms_and_embeddings"


def _wd_map(groups, id_to_name: dict[int, str]) -> dict[str, float]:
    return {
        id_to_name[id(p)]: float(g["weight_decay"]) for g in groups for p in g["params"]
    }


def _wds(
    target, *, policy: str = _POLICY, weight_decay: float = 0.05, param_ndims=None
) -> dict[str, float]:
    spec = OptimizerSpec(weight_decay=weight_decay, param_group_policy=policy)
    named = (
        list(target.named_parameters())
        if isinstance(target, nn.Module)
        else list(target)
    )
    groups = build_param_groups(
        target if isinstance(target, nn.Module) else named,
        spec,
        param_ndims=param_ndims,
    )
    return _wd_map(groups, {id(p): name for name, p in named})


def _opt_wds(
    model: nn.Module, *, bf16: bool = False, weight_decay: float = 0.05
) -> dict[str, float]:
    spec = OptimizerSpec(
        kind="adamw", lr=1e-3, weight_decay=weight_decay, param_group_policy=_POLICY
    )
    if bf16:
        opt = BF16Optimizer(model, optimizer_spec=spec)
        names = [n for n, p in model.named_parameters() if p.requires_grad]
        return _wd_map(
            opt.optimizer.param_groups,
            {id(mp): n for n, mp in zip(names, opt.fp32_params)},
        )
    opt = build_optimizer(model, spec)
    return _wd_map(opt.param_groups, {id(p): n for n, p in model.named_parameters()})


def _semantic_is_no_decay(
    name: str, param: nn.Parameter, owner_name: str, owner: nn.Module
) -> bool:
    leaf = name.rsplit(".", 1)[-1]
    owner_leaf = owner_name.rsplit(".", 1)[-1] if owner_name else ""
    return (
        param.ndim < 2
        or leaf in {"bias", "base_kernel", "mask_hidden"}
        or leaf.endswith("_codebook")
        or isinstance(
            owner, (nn.Embedding, nn.EmbeddingBag, nn.LayerNorm, nn.GroupNorm)
        )
        or type(owner).__name__.endswith("Norm")
        or owner_leaf == "lm_head"
        or owner_leaf.endswith("_lm_head")
    )


class _AdaNorm(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.linear = nn.Linear(width, width * 2, bias=False)


class _SyntheticDraftModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(32, 8)
        self.lm_head = nn.Linear(8, 32, bias=False)
        self.efficient_lm_head = nn.Linear(4, 32, bias=False)
        self.efficient_lm_head_down_proj = nn.Linear(8, 4, bias=False)
        self.markov_w1 = nn.Embedding(32, 4)
        self.markov_w2 = nn.Linear(4, 32, bias=False)
        self.mask_hidden = nn.Parameter(torch.ones(1, 1, 8))
        self.predecessor_codebook = nn.Parameter(torch.ones(32, 4))
        self.successor_codebook = nn.Parameter(torch.ones(32, 4))
        self.base_kernel = nn.Parameter(torch.ones(2, 3, 8))
        self.q_proj = nn.Linear(8, 8, bias=True)
        self.row_proj = nn.Linear(8, 1, bias=False)
        self.col_proj = nn.Linear(1, 8, bias=False)
        self.conv_proj = nn.Conv1d(8, 1, kernel_size=1, bias=False)
        self.kernel_projection = nn.Linear(8, 12, bias=False)
        self.hidden_projection = nn.Linear(8, 4, bias=False)
        self.ada_norm = _AdaNorm(8)
        for name in (
            "embed_proj",
            "embedding_proj",
            "codebook_proj",
            "normal_proj",
            "norm_proj",
            "unbiased_proj",
        ):
            setattr(self, name, nn.Linear(8, 8, bias=False))
        self.input_layernorm = nn.LayerNorm(8)
        self.q_norm = nn.Parameter(torch.ones(8))
        self.frozen_table = nn.Parameter(torch.ones(16, 4), requires_grad=False)


class NoDecayNormsAndEmbeddingsTest(unittest.TestCase):
    def test_policy_registered_and_no_decay_1d_unchanged(self):
        self.assertIn(_POLICY, registered_param_group_policies())
        model = _SyntheticDraftModule()
        legacy = _wds(model.named_parameters(), policy="no_decay_1d", weight_decay=0.1)
        for key in (
            "embed_tokens.weight",
            "lm_head.weight",
            "markov_w1.weight",
            "mask_hidden",
            "predecessor_codebook",
            "successor_codebook",
            "base_kernel",
        ):
            self.assertEqual(legacy[key], 0.1, key)
        self.assertEqual(legacy["q_proj.bias"], 0.0)
        self.assertEqual(legacy["input_layernorm.weight"], 0.0)
        self.assertNotIn("frozen_table", legacy)

    def test_synthetic_model_partition_and_zero_grad_adamw_step(self):
        model = _SyntheticDraftModule()
        expected_no_decay = {
            "embed_tokens.weight",
            "lm_head.weight",
            "efficient_lm_head.weight",
            "markov_w1.weight",
            "mask_hidden",
            "predecessor_codebook",
            "successor_codebook",
            "base_kernel",
            "q_proj.bias",
            "ada_norm.norm.weight",
            "ada_norm.norm.bias",
            "input_layernorm.weight",
            "input_layernorm.bias",
            "q_norm",
        }
        expected_decay = {
            "efficient_lm_head_down_proj.weight",
            "markov_w2.weight",
            "q_proj.weight",
            "row_proj.weight",
            "col_proj.weight",
            "conv_proj.weight",
            "kernel_projection.weight",
            "hidden_projection.weight",
            "ada_norm.linear.weight",
            "embed_proj.weight",
            "embedding_proj.weight",
            "codebook_proj.weight",
            "normal_proj.weight",
            "norm_proj.weight",
            "unbiased_proj.weight",
        }

        for label, wds in (
            ("named", _wds(model.named_parameters(), weight_decay=0.1)),
            ("module", _wds(model, weight_decay=0.1)),
            ("bf16", _opt_wds(model, bf16=True, weight_decay=0.1)),
        ):
            with self.subTest(entry=label):
                self.assertNotIn("frozen_table", wds)
                self.assertEqual(
                    {n for n, v in wds.items() if v == 0.0}, expected_no_decay
                )
                self.assertEqual(
                    {n for n, v in wds.items() if v == 0.1}, expected_decay
                )

        # With zero gradients, decoupled AdamW weight decay shrinks only the decay group.
        with torch.no_grad():
            for p in model.parameters():
                p.fill_(1.0)
        opt = build_optimizer(
            model,
            OptimizerSpec(
                kind="adamw", lr=0.1, weight_decay=0.1, param_group_policy=_POLICY
            ),
        )
        for p in model.parameters():
            if p.requires_grad:
                p.grad = torch.zeros_like(p)
        opt.step()

        for name, param in model.named_parameters():
            expected = (
                1.0 if (not param.requires_grad or name in expected_no_decay) else 0.99
            )
            self.assertTrue(
                torch.allclose(param, torch.full_like(param, expected)), name
            )

    def test_module_type_detection_and_tied_weights(self):
        class _TypedAndTied(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.token_table = nn.Embedding(16, 4)
                # Sequential named like a norm holding a 2-D Linear and a 2-D LayerNorm.
                self.ada_norm = nn.Sequential(
                    nn.Linear(4, 4, bias=False), nn.LayerNorm((2, 4))
                )
                # Tied weight: linear registered before embedding shares the Parameter.
                self.output_proj = nn.Linear(4, 16, bias=False)
                self.shared_lookup = nn.Embedding(16, 4)
                self.shared_lookup.weight = self.output_proj.weight
                self.dense = nn.Linear(4, 4, bias=False)

        model = _TypedAndTied()
        expected = {
            "token_table.weight": 0.0,
            "ada_norm.0.weight": 0.05,
            "ada_norm.1.weight": 0.0,
            "ada_norm.1.bias": 0.0,
            "output_proj.weight": 0.0,
            "dense.weight": 0.05,
        }
        self.assertEqual(_wds(model), expected)
        self.assertEqual(_opt_wds(model), expected)
        self.assertEqual(_opt_wds(model, bf16=True), expected)

    def test_wrapped_module_prefixes_and_fsdp1_param_ndims(self):
        entries = [
            ("draft_model.embed_tokens.weight", 2, 0.0),
            ("_orig_mod.draft_model.lm_head.weight", 2, 0.0),
            ("_orig_mod.draft_model.efficient_lm_head.weight", 2, 0.0),
            ("_orig_mod.draft_model.efficient_lm_head_down_proj.weight", 2, 0.05),
            ("_fsdp_wrapped_module.draft_model.markov_head.markov_w1.weight", 2, 0.0),
            ("_fsdp_wrapped_module.draft_model.mask_hidden", 3, 0.0),
            (
                "_fsdp_wrapped_module.draft_model.candidate_selector.predecessor_codebook",
                2,
                0.0,
            ),
            ("module.draft_model.candidate_selector.successor_codebook", 2, 0.0),
            (
                "_fsdp_wrapped_module.backbone.layers.0.attention_conv.base_kernel",
                3,
                0.0,
            ),
            ("_orig_mod.draft_model.backbone.layers.0.input_layernorm.weight", 2, 0.0),
            ("_orig_mod.draft_model.backbone.layers.0.ada_norm.linear.weight", 2, 0.05),
            (
                "_fsdp_wrapped_module.draft_model.backbone.layers.0.self_attn.q_proj.weight",
                2,
                0.05,
            ),
            (
                "_orig_mod.draft_model.backbone.layers.0.attention_conv.kernel_projection.weight",
                2,
                0.05,
            ),
        ]
        named = [(name, nn.Parameter(torch.ones(16))) for name, _, _ in entries]
        ndims = {id(p): ndim for (_, p), (_, ndim, _) in zip(named, entries)}
        wds = _wds(named, param_ndims=ndims)
        for name, _, expected_wd in entries:
            self.assertEqual(wds[name], expected_wd, name)

    def test_all_canonical_draft_architectures_partition(self):
        decay = 0.05
        canonical_drafts = (
            draft_config(),
            dflash2_config(bound=True),
            dspark_config(bound=True),
            domino_config(bound=True),
            dspine_config(),
            dmtp_config(bound=True, mtp_hidden_size=32),
            mtp_config(),
            eagle_config(bound=True, target_width=32),
            peagle_config(target_width=32),
        )
        seen_archs: set[str] = set()
        for draft in canonical_drafts:
            arch = draft.architecture
            seen_archs.add(arch)
            with self.subTest(
                arch=arch, mtp=draft.spec_config.mtp_conditioning is not None
            ):
                model = build_draft_model(draft)
                wds_named = _wds(model.named_parameters(), weight_decay=decay)
                wds_opt = _opt_wds(model, weight_decay=decay)
                self.assertEqual(wds_named, wds_opt)
                self.assertEqual(
                    _opt_wds(model, bf16=True, weight_decay=decay), wds_opt
                )

                owners = {
                    id(p): (mod_name, mod)
                    for mod_name, mod in model.named_modules()
                    for p in mod.parameters(recurse=False)
                }
                for name, param in model.named_parameters():
                    if not param.requires_grad:
                        self.assertNotIn(name, wds_opt)
                        continue
                    owner_name, owner = owners[id(param)]
                    no_decay = _semantic_is_no_decay(name, param, owner_name, owner)
                    self.assertEqual(
                        wds_opt[name], 0.0 if no_decay else decay, f"{arch}: {name}"
                    )

                if arch == "DSparkDraftModel":
                    self.assertEqual(wds_opt["markov_head.markov_w1.weight"], 0.0)
                    self.assertEqual(wds_opt["markov_head.markov_w2.weight"], decay)
                    self.assertEqual(wds_opt["confidence_head.proj.weight"], decay)
                elif arch == "PEagleDraftModel":
                    self.assertEqual(wds_opt["mask_hidden"], 0.0)
                    self.assertEqual(wds_opt["embed_tokens.weight"], 0.0)
                    self.assertEqual(wds_opt["lm_head.weight"], 0.0)
                elif arch == "DFlash2DraftModel":
                    self.assertEqual(
                        wds_opt["candidate_selector.predecessor_codebook"], 0.0
                    )
                    self.assertEqual(
                        wds_opt["candidate_selector.successor_codebook"], 0.0
                    )
                    self.assertEqual(
                        wds_opt["candidate_selector.hidden_projection.weight"], decay
                    )

        self.assertTrue(
            {
                "DFlashDraftModel",
                "DFlash2DraftModel",
                "DSparkDraftModel",
                "DominoDraftModel",
                "DSpineDraftModel",
                "MTPDraftModel",
                "Eagle3DraftModel",
                "PEagleDraftModel",
            }.issubset(seen_archs)
        )

    def test_markov_variants_and_mla_moe_mhc_gated_hc_eagle4_components(self):
        decay = 0.05
        for head_type, extra in (
            ("vanilla", {}),
            ("gated", {"gate_proj.weight": decay, "gate_proj.bias": 0.0}),
            ("rnn", {"joint_proj.weight": decay, "joint_proj.bias": 0.0}),
        ):
            with self.subTest(markov=head_type):
                head = build_markov_head(
                    MarkovHeadSpec(type=head_type, rank=8),
                    vocab_size=32,
                    hidden_size=16,
                )
                expected = {"markov_w1.weight": 0.0, "markov_w2.weight": decay, **extra}
                self.assertEqual(_wds(head.named_parameters()), expected)
                self.assertEqual(_opt_wds(head), expected)

        # AcceptRatePredictor has a [1, D] nn.Linear weight that must stay decayed.
        self.assertEqual(
            _opt_wds(AcceptRatePredictor(16)), {"proj.weight": decay, "proj.bias": 0.0}
        )

        # Real MLA + MoE (with [1, H] shared_expert_gate) + mHC residual.
        h = 32
        norm = RMSNormSpec(has_weight=True, eps=1e-6, weight_offset=0)
        rope = DefaultRoPESpec(
            interleaved=False, rope_theta=10000.0, partial_rotary_factor=1.0
        )
        mla = MLAAttention(
            MLASpec(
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
            ),
            input_size=h,
            hidden_size=h,
            norm=norm,
            rope=rope,
            backend="eager",
        )
        moe = MoEFFN(qwen_spec(), hidden_size=h)
        mhc = MHCResidual(
            MHCResidualSpec(
                num_streams=4,
                sinkhorn_iters=4,
                eps=1e-6,
                rms_eps=1e-6,
                pre_from_prev=False,
            ),
            hidden_size=h,
        )
        layer = DecoderLayer(
            mla,
            moe,
            hidden_size=h,
            norm=norm,
            attention_connection=mhc.build_connection(
                hidden_size=h, layer_index=0, sublayer="attention"
            ),
            mlp_connection=mhc.build_connection(
                hidden_size=h, layer_index=0, sublayer="mlp"
            ),
        )
        mhc_wds = _opt_wds(nn.ModuleDict({"layer": layer, "residual": mhc}))
        for key in (
            "layer.self_attn.q_a_proj.weight",
            "layer.mlp.gate.weight",
            "layer.mlp.experts.gate_up_proj",
            "layer.mlp.experts.down_proj",
            "layer.mlp.shared_expert_gate.weight",
            "layer.attention_connection.fn",
            "residual.head.fn",
        ):
            self.assertEqual(mhc_wds[key], decay, key)
        for key in (
            "layer.self_attn.q_a_proj.bias",
            "layer.self_attn.q_a_layernorm.weight",
            "layer.self_attn.kv_a_layernorm.weight",
            "layer.attention_connection.scale",
            "layer.attention_connection.base",
            "residual.head.scale",
            "residual.head.base",
        ):
            self.assertEqual(mhc_wds[key], 0.0, key)

        # Real GatedHCResidual connections and final mixer.
        ghc = GatedHCResidual(
            GatedHCResidualSpec(
                num_streams=4,
                lowrank=8,
                rms_eps=1e-6,
                weight_offset=1,
                per_branch_norm=True,
                final_mixer=True,
            ),
            hidden_size=h,
        )
        ghc_wds = _opt_wds(
            nn.ModuleDict(
                {
                    "conn": ghc.build_connection(
                        hidden_size=h, layer_index=0, sublayer="attention"
                    ),
                    "residual": ghc,
                }
            )
        )
        self.assertEqual(ghc_wds["conn.hc_norm.weight"], 0.0)
        self.assertEqual(ghc_wds["residual.hc_mixer.hc_norm.weight"], 0.0)
        self.assertEqual(ghc_wds["conn.input_mix_weight_down.weight"], decay)
        self.assertEqual(ghc_wds["conn.block_inject_weight.weight"], decay)

        # Real EAGLE4 EagleDecoderStage(attention_fusion=True, post_mlp_norm=True).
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
        eagle4_wds = _opt_wds(build_draft_model(eagle4_draft))
        self.assertEqual(eagle4_wds["backbone.layers.0.eh_proj.weight"], decay)
        self.assertEqual(
            eagle4_wds["backbone.layers.0.pre_attention_layernorm.weight"], 0.0
        )
        self.assertEqual(eagle4_wds["backbone.layers.0.post_mlp_layernorm.weight"], 0.0)
        self.assertEqual(eagle4_wds["lm_head.weight"], 0.0)

    def test_real_dflash2_draft_model_bound_and_unbound(self):
        for bound in (True, False):
            with self.subTest(bound=bound):
                wds = _wds(
                    build_draft_model(dflash2_config(bound=bound)).named_parameters()
                )
                self.assertEqual(wds["candidate_selector.predecessor_codebook"], 0.0)
                self.assertEqual(wds["candidate_selector.successor_codebook"], 0.0)
                self.assertEqual(
                    wds["candidate_selector.hidden_projection.weight"], 0.05
                )
                self.assertEqual(
                    wds["backbone.layers.0.attention_conv.base_kernel"], 0.0
                )
                self.assertEqual(
                    wds["backbone.layers.0.attention_conv.kernel_projection.weight"],
                    0.05,
                )
                if bound:
                    self.assertNotIn("embed_tokens.weight", wds)
                    self.assertNotIn("lm_head.weight", wds)
                else:
                    self.assertEqual(wds["embed_tokens.weight"], 0.0)
                    self.assertEqual(wds["lm_head.weight"], 0.0)

    def test_matrix_optimizers_reject_no_decay_norms_and_embeddings(self):
        for kind in ("muon", "moonlight", "muonh"):
            with self.subTest(kind=kind):
                extra = {"matrix_lr": 0.02} if kind in ("muon", "muonh") else {}
                with self.assertRaisesRegex(ValueError, _POLICY):
                    validate_optimizer_spec(
                        OptimizerSpec(
                            kind=kind,
                            lr=1e-4,
                            weight_decay=0.01,
                            param_group_policy=_POLICY,
                            extra=extra,
                        )
                    )

    def test_zero_empty_groups_single_bucket_and_determinism(self):
        only_no_decay = nn.ModuleDict(
            {"embed_tokens": nn.Embedding(16, 4), "norm": nn.LayerNorm(4)}
        )
        g_no_decay = build_param_groups(
            only_no_decay.named_parameters(),
            OptimizerSpec(weight_decay=0.05, param_group_policy=_POLICY),
        )
        self.assertEqual(len(g_no_decay), 1)
        self.assertEqual(g_no_decay[0]["weight_decay"], 0.0)

        g_decay = build_param_groups(
            nn.Linear(4, 4, bias=False).named_parameters(),
            OptimizerSpec(weight_decay=0.05, param_group_policy=_POLICY),
        )
        self.assertEqual(len(g_decay), 1)
        self.assertEqual(g_decay[0]["weight_decay"], 0.05)

        model = _SyntheticDraftModule()
        spec_zero = OptimizerSpec(weight_decay=0.0, param_group_policy=_POLICY)
        first = build_param_groups(model.named_parameters(), spec_zero)
        second = build_param_groups(model.named_parameters(), spec_zero)
        self.assertTrue(
            all(len(g["params"]) > 0 and g["weight_decay"] == 0.0 for g in first)
        )
        self.assertEqual(
            [[id(p) for p in g["params"]] for g in first],
            [[id(p) for p in g["params"]] for g in second],
        )

        frozen_only = nn.Linear(4, 4, bias=False)
        frozen_only.weight.requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "no trainable parameter"):
            build_param_groups(frozen_only.named_parameters(), spec_zero)

    def test_canonical_config_resolution_and_resume_metadata_guard(self):
        cfg = Config.model_validate(
            {
                "model": {"target_model_path": "t"},
                "draft": encode_config(draft_config()),
                "data": {"hidden_states_path": "/tmp/features"},
                "training": {"weight_decay": 0.01, "param_group_policy": _POLICY},
            }
        )
        resolved_cfg, _ = resolve_run(
            cfg,
            target_config={
                "hidden_size": 32,
                "num_hidden_layers": 16,
                "vocab_size": 64,
            },
        )
        self.assertEqual(resolved_cfg.training.param_group_policy, _POLICY)

        spec_new = OptimizerSpec(weight_decay=0.01, param_group_policy=_POLICY)
        spec_old = OptimizerSpec(weight_decay=0.01, param_group_policy="no_decay_1d")
        meta = optimizer_resume_metadata(optimizer_spec=spec_new)
        validate_optimizer_resume_metadata(meta, optimizer_spec=spec_new)
        with self.assertRaisesRegex(ValueError, "param_group_policy"):
            validate_optimizer_resume_metadata(meta, optimizer_spec=spec_old)


if __name__ == "__main__":
    unittest.main()
