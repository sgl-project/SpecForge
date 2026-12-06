"""Tests for the ``no_decay_norms_and_embeddings`` parameter-group policy."""

from __future__ import annotations

import unittest

import torch
from torch import nn

from specforge.config import Config
from specforge.config.draft.codec import encode_config
from specforge.modeling import build_draft_model
from specforge.optimizer import (
    build_optimizer,
    build_param_groups,
    optimizer_resume_metadata,
    registered_param_group_policies,
    validate_optimizer_resume_metadata,
)
from specforge.training.canonical import resolve_run
from specforge.training.contracts import OptimizerSpec
from tests.test_config.draft_fixtures import draft_config
from tests.test_modeling.test_canonical_dflash2 import dflash2_config


def _wd_by_name(
    named_params,
    *,
    policy: str,
    weight_decay: float = 0.05,
    param_ndims=None,
) -> dict[str, float]:
    named_list = list(named_params)
    id_to_name = {id(p): name for name, p in named_list}
    groups = build_param_groups(
        named_list,
        OptimizerSpec(weight_decay=weight_decay, param_group_policy=policy),
        param_ndims=param_ndims,
    )
    result: dict[str, float] = {}
    for group in groups:
        for param in group["params"]:
            result[id_to_name[id(param)]] = float(group["weight_decay"])
    return result


class _SyntheticDraftModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(32, 8)
        self.lm_head = nn.Linear(8, 32, bias=False)
        self.predecessor_codebook = nn.Parameter(torch.ones(32, 4))
        self.successor_codebook = nn.Parameter(torch.ones(32, 4))
        self.base_kernel = nn.Parameter(torch.ones(2, 3, 8))
        self.q_proj = nn.Linear(8, 8, bias=True)
        self.kernel_projection = nn.Linear(8, 12, bias=False)
        self.hidden_projection = nn.Linear(8, 4, bias=False)
        # Names that contain misleading substrings must stay decayed.
        self.embed_proj = nn.Linear(8, 8, bias=False)
        self.embedding_proj = nn.Linear(8, 8, bias=False)
        self.codebook_proj = nn.Linear(8, 8, bias=False)
        self.normal_proj = nn.Linear(8, 8, bias=False)
        self.norm_proj = nn.Linear(8, 8, bias=False)
        self.unbiased_proj = nn.Linear(8, 8, bias=False)
        self.input_layernorm = nn.LayerNorm(8)
        self.q_norm = nn.Parameter(torch.ones(8))
        self.frozen_table = nn.Parameter(torch.ones(16, 4), requires_grad=False)


class NoDecayNormsAndEmbeddingsTest(unittest.TestCase):
    def test_policy_registered_and_no_decay_1d_unchanged(self):
        self.assertIn(
            "no_decay_norms_and_embeddings", registered_param_group_policies()
        )
        model = _SyntheticDraftModule()
        legacy_wds = _wd_by_name(
            model.named_parameters(), policy="no_decay_1d", weight_decay=0.1
        )
        # Existing no_decay_1d contract stays strictly >=2-D non-bias.
        self.assertEqual(legacy_wds["embed_tokens.weight"], 0.1)
        self.assertEqual(legacy_wds["lm_head.weight"], 0.1)
        self.assertEqual(legacy_wds["predecessor_codebook"], 0.1)
        self.assertEqual(legacy_wds["successor_codebook"], 0.1)
        self.assertEqual(legacy_wds["base_kernel"], 0.1)
        self.assertEqual(legacy_wds["q_proj.bias"], 0.0)
        self.assertEqual(legacy_wds["input_layernorm.weight"], 0.0)
        self.assertNotIn("frozen_table", legacy_wds)

    def test_synthetic_model_partition_and_zero_grad_adamw_step(self):
        model = _SyntheticDraftModule()
        wds = _wd_by_name(
            model.named_parameters(),
            policy="no_decay_norms_and_embeddings",
            weight_decay=0.1,
        )
        self.assertNotIn("frozen_table", wds)

        expected_no_decay = {
            "embed_tokens.weight",
            "lm_head.weight",
            "predecessor_codebook",
            "successor_codebook",
            "base_kernel",
            "q_proj.bias",
            "input_layernorm.weight",
            "input_layernorm.bias",
            "q_norm",
        }
        expected_decay = {
            "q_proj.weight",
            "kernel_projection.weight",
            "hidden_projection.weight",
            "embed_proj.weight",
            "embedding_proj.weight",
            "codebook_proj.weight",
            "normal_proj.weight",
            "norm_proj.weight",
            "unbiased_proj.weight",
        }
        self.assertEqual(
            {name for name, wd in wds.items() if wd == 0.0}, expected_no_decay
        )
        self.assertEqual(
            {name for name, wd in wds.items() if wd == 0.1}, expected_decay
        )

        # With zero gradients, decoupled AdamW weight decay shrinks only the decay group.
        with torch.no_grad():
            for p in model.parameters():
                p.fill_(1.0)
        opt = build_optimizer(
            model,
            OptimizerSpec(
                kind="adamw",
                lr=0.1,
                weight_decay=0.1,
                param_group_policy="no_decay_norms_and_embeddings",
            ),
        )
        for p in model.parameters():
            if p.requires_grad:
                p.grad = torch.zeros_like(p)
        opt.step()

        for name, param in model.named_parameters():
            if not param.requires_grad:
                self.assertTrue(torch.equal(param, torch.ones_like(param)), name)
            elif name in expected_no_decay:
                self.assertTrue(torch.equal(param, torch.ones_like(param)), name)
            else:
                self.assertTrue(
                    torch.allclose(param, torch.full_like(param, 0.99)), name
                )

    def test_wrapped_module_prefixes_and_fsdp1_param_ndims(self):
        # Simulate FSDP1/DDP/torch.compile wrapped names and flattened 1-D shards
        # whose logical ranks come from param_ndims.
        entries = [
            ("draft_model.embed_tokens.weight", torch.ones(16), 2, 0.0),
            ("_orig_mod.draft_model.lm_head.weight", torch.ones(16), 2, 0.0),
            (
                "_fsdp_wrapped_module.draft_model.candidate_selector.predecessor_codebook",
                torch.ones(16),
                2,
                0.0,
            ),
            (
                "module.draft_model.candidate_selector.successor_codebook",
                torch.ones(16),
                2,
                0.0,
            ),
            (
                "_fsdp_wrapped_module.backbone.layers.0.attention_conv.base_kernel",
                torch.ones(16),
                3,
                0.0,
            ),
            (
                "_orig_mod.draft_model.backbone.layers.0.input_layernorm.weight",
                torch.ones(8),
                2,  # even a 2-D norm weight stays excluded
                0.0,
            ),
            (
                "_fsdp_wrapped_module.draft_model.backbone.layers.0.self_attn.q_proj.weight",
                torch.ones(16),
                2,
                0.05,
            ),
            (
                "_orig_mod.draft_model.backbone.layers.0.attention_conv.kernel_projection.weight",
                torch.ones(16),
                2,
                0.05,
            ),
        ]
        named_params = [(name, nn.Parameter(tensor)) for name, tensor, _, _ in entries]
        param_ndims = {
            id(param): logical_ndim
            for (_, param), (_, _, logical_ndim, _) in zip(named_params, entries)
        }
        wds = _wd_by_name(
            named_params,
            policy="no_decay_norms_and_embeddings",
            weight_decay=0.05,
            param_ndims=param_ndims,
        )
        for name, _, _, expected_wd in entries:
            self.assertEqual(wds[name], expected_wd, name)

    def test_real_dflash2_draft_model_bound_and_unbound(self):
        for bound in (True, False):
            with self.subTest(bound=bound):
                model = build_draft_model(dflash2_config(bound=bound))
                wds = _wd_by_name(
                    model.named_parameters(),
                    policy="no_decay_norms_and_embeddings",
                    weight_decay=0.05,
                )
                self.assertEqual(wds["candidate_selector.predecessor_codebook"], 0.0)
                self.assertEqual(wds["candidate_selector.successor_codebook"], 0.0)
                self.assertEqual(
                    wds["candidate_selector.hidden_projection.weight"], 0.05
                )
                for layer_idx in range(len(model.backbone.layers)):
                    prefix = f"backbone.layers.{layer_idx}"
                    self.assertEqual(wds[f"{prefix}.attention_conv.base_kernel"], 0.0)
                    self.assertEqual(wds[f"{prefix}.mlp_conv.base_kernel"], 0.0)
                    self.assertEqual(
                        wds[f"{prefix}.attention_conv.kernel_projection.weight"],
                        0.05,
                    )
                    self.assertEqual(
                        wds[f"{prefix}.mlp_conv.kernel_projection.weight"], 0.05
                    )
                    self.assertEqual(wds[f"{prefix}.self_attn.q_proj.weight"], 0.05)
                    self.assertEqual(wds[f"{prefix}.mlp.gate_proj.weight"], 0.05)
                    self.assertEqual(wds[f"{prefix}.self_attn.q_norm.weight"], 0.0)
                    self.assertEqual(wds[f"{prefix}.input_layernorm.weight"], 0.0)
                self.assertEqual(wds["backbone.final_norm.weight"], 0.0)
                self.assertEqual(wds["fusion.hidden_norm.weight"], 0.0)
                self.assertEqual(wds["fusion.fc.weight"], 0.05)

                if bound:
                    self.assertNotIn("embed_tokens.weight", wds)
                    self.assertNotIn("lm_head.weight", wds)
                else:
                    self.assertEqual(wds["embed_tokens.weight"], 0.0)
                    self.assertEqual(wds["lm_head.weight"], 0.0)

    def test_zero_empty_groups_single_bucket_and_determinism(self):
        # All parameters fall into no_decay -> single group, no empty decay group.
        class _OnlyNoDecay(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed_tokens = nn.Embedding(16, 4)
                self.norm = nn.LayerNorm(4)

        only_no_decay = _OnlyNoDecay()
        groups = build_param_groups(
            only_no_decay.named_parameters(),
            OptimizerSpec(
                weight_decay=0.05,
                param_group_policy="no_decay_norms_and_embeddings",
            ),
        )
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["weight_decay"], 0.0)
        self.assertTrue(all(len(g["params"]) > 0 for g in groups))

        # All parameters fall into decay -> single group, no empty no_decay group.
        only_decay = nn.Linear(4, 4, bias=False)
        groups = build_param_groups(
            only_decay.named_parameters(),
            OptimizerSpec(
                weight_decay=0.05,
                param_group_policy="no_decay_norms_and_embeddings",
            ),
        )
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["weight_decay"], 0.05)
        self.assertTrue(all(len(g["params"]) > 0 for g in groups))

        # weight_decay == 0.0 produces non-empty groups deterministically.
        model = _SyntheticDraftModule()
        spec_zero = OptimizerSpec(
            weight_decay=0.0, param_group_policy="no_decay_norms_and_embeddings"
        )
        first = build_param_groups(model.named_parameters(), spec_zero)
        second = build_param_groups(model.named_parameters(), spec_zero)
        self.assertTrue(all(len(g["params"]) > 0 for g in first))
        self.assertTrue(all(g["weight_decay"] == 0.0 for g in first))
        self.assertEqual(
            [[id(p) for p in g["params"]] for g in first],
            [[id(p) for p in g["params"]] for g in second],
        )

        # Zero trainable parameters raises clearly.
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
                "training": {
                    "weight_decay": 0.01,
                    "param_group_policy": "no_decay_norms_and_embeddings",
                },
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
        self.assertEqual(
            resolved_cfg.training.param_group_policy,
            "no_decay_norms_and_embeddings",
        )

        spec_new = OptimizerSpec(
            weight_decay=0.01, param_group_policy="no_decay_norms_and_embeddings"
        )
        spec_old = OptimizerSpec(weight_decay=0.01, param_group_policy="no_decay_1d")
        meta = optimizer_resume_metadata(optimizer_spec=spec_new)
        validate_optimizer_resume_metadata(meta, optimizer_spec=spec_new)
        with self.assertRaisesRegex(ValueError, "param_group_policy"):
            validate_optimizer_resume_metadata(meta, optimizer_spec=spec_old)


if __name__ == "__main__":
    unittest.main()
