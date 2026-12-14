"""MTP-conditioned objective, diagnostics, anchor, chunked, and Liger tests."""

from __future__ import annotations

import copy
import importlib.util
import unittest
from dataclasses import replace

import torch

from specforge.algorithms.metrics.blocks import compute_walk_accepted_length_terms
from specforge.algorithms.objectives import build_objective_model
from specforge.algorithms.objectives.inputs import (
    host_anchor_inputs,
    prepare_anchor_capacity,
    prepare_blocks,
)
from specforge.config.draft.architecture.block import AnchoredBlockSpec
from specforge.config.draft.architecture.mtp_conditioning import MTPConditioningSpec
from specforge.config.draft.conv import GroupedCausalConvSpec
from specforge.config.draft.layer import LayerSpec
from specforge.config.draft.norm import RMSNormSpec
from specforge.modeling.draft.models import build_draft_model
from tests.test_modeling.test_canonical_dmtp import model_config as dmtp_model_config


def _dmtp_server_capture_draft():
    """DMTP draft whose mtp_features width matches target_directory hidden_size=32."""
    draft = dmtp_model_config()
    return replace(
        draft,
        spec_config=replace(
            draft.spec_config,
            mtp=replace(
                draft.spec_config.mtp,
                hidden_size=draft.spec_config.target_features.hidden_size,
            ),
        ),
    )


def _dual_anchor_dflash2_dmtp_draft(*, block_size: int = 5):
    """Dual-anchor DFlash2 + residual_lowrank DMTP draft matching qwen3.6 preset."""
    base = _dmtp_server_capture_draft()
    return replace(
        base,
        conv_configs={"conv": GroupedCausalConvSpec(kernel_size=2, group_size=8)},
        layer_configs={
            "full_dense": LayerSpec(attention="full", mlp="dense", sublayer_conv="conv")
        },
        spec_config=replace(
            base.spec_config,
            block=AnchoredBlockSpec(block_size=block_size, shift_label=False),
            mtp=MTPConditioningSpec(
                hidden_size=base.spec_config.target_features.hidden_size,
                conditioning="residual_lowrank",
                residual_rank=8,
                residual_eps=1e-6,
                drop_anchor=False,
            ),
            selector_rank=8,
            selector_top_k=16,
        ),
    )


class DMTPObjectiveDiagnosticsAndAnchorTest(unittest.TestCase):
    def test_dmtp_diagnostics_use_native_prefix_and_t1_conditioned_walk_step(self):
        # Walk with anchors [1, 3, 4, 6] and suffix counts [1, 2, 0, 2]:
        # - Visit anchor 1: count=1 -> step = 1 + 2 = 3, resume_at = 1 + 3 = 4.
        # - Skip anchor 3 (< 4).
        # - Visit anchor 4: count=0 -> step = 0 + 2 = 2, resume_at = 4 + 2 = 6.
        # - Visit anchor 6: count=2 -> step = 2 + 2 = 4, resume_at = 6 + 4 = 10.
        # Total = 3 + 2 + 4 = 9 over 3 visited anchors.
        anchors = torch.tensor([[1, 3, 4, 6]], dtype=torch.long)
        accepted = torch.tensor([[1.0, 2.0, 0.0, 2.0]], dtype=torch.float32)
        valid = torch.tensor([[True, True, True, True]])
        num, den = compute_walk_accepted_length_terms(
            accepted, anchors, valid, step_offset=2
        )
        self.assertAlmostEqual(num.item(), 9.0)
        self.assertAlmostEqual(den.item(), 3.0)

        # End-to-end MTP-conditioned diagnostics keep native dflash/* prefixes.
        torch.manual_seed(0)
        draft = _dmtp_server_capture_draft()
        model = build_draft_model(draft, backend="sdpa", dtype=torch.float32)
        runtime = build_objective_model(model, options={"num_anchors": 4})
        seq_len = 10
        batch = {
            "input_ids": torch.arange(seq_len, dtype=torch.long).unsqueeze(0),
            "loss_mask": torch.tensor(
                [[0, 1, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long
            ),
            "hidden_states": torch.randn(1, seq_len, 64),
            "mtp_hidden_states": torch.randn(1, seq_len, 32),
        }
        result = runtime(batch, step=0, total_steps=1, collect_detailed_metrics=True)
        ratio_keys = set(result.ratios.keys())
        sum_keys = set(result.sums.keys())
        self.assertTrue(any(k.startswith("dflash/") for k in ratio_keys | sum_keys))
        self.assertIn(
            "dflash/hard_label/t1_conditioned_walk_accepted_length", ratio_keys
        )
        self.assertIn(
            "dflash/hard_label/t1_conditioned_unary_greedy_accepted_length", ratio_keys
        )
        self.assertIn("dflash/hard_label/block_count", sum_keys)
        walk_num, walk_den = result.ratios[
            "dflash/hard_label/t1_conditioned_walk_accepted_length"
        ]
        # Every visited DMTP round advances at least 2 tokens conditioned on T1.
        self.assertGreaterEqual(walk_num.item() / walk_den.item(), 2.0)

    def test_dual_anchor_dflash2_dmtp_objective_alignment_selector_and_diagnostics(
        self,
    ):
        from specforge.modeling.draft.layers.attention.masks import dense_attention_mask

        torch.manual_seed(3)
        draft = _dual_anchor_dflash2_dmtp_draft(block_size=5)
        seq_len = 12
        batch = {
            "input_ids": torch.arange(seq_len, dtype=torch.long).unsqueeze(0),
            "loss_mask": torch.tensor(
                [[0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long
            ),
            "hidden_states": torch.randn(1, seq_len, 64),
            "mtp_hidden_states": torch.randn(1, seq_len, 32),
        }
        blocks = prepare_blocks(draft, batch, num_anchors=3)
        # Dual-anchor layout: slot 0 = A, slot 1 = T1, slots 2..4 = MASK.
        block_ids = blocks.input_ids.reshape_as(blocks.labels)
        self.assertTrue(torch.equal(block_ids[..., 0], blocks.anchors))
        self.assertTrue(torch.equal(block_ids[..., 1], blocks.anchors + 1))
        self.assertTrue(
            torch.all(
                block_ids[..., 2:] == draft.spec_config.target_features.mask_token_id
            )
        )
        # Only suffix slots 2..4 are supervised; predecessor of slot 2 is T1 (anchor + 1).
        self.assertFalse(blocks.weights[..., :2].any())
        self.assertTrue(blocks.weights[..., 2:].any())
        self.assertTrue(torch.equal(blocks.predecessors[..., 2], blocks.anchors + 1))
        # Target context stops strictly before A (keys 0 .. anchor - 1).
        visible = dense_attention_mask(
            blocks.layer_inputs[0].attention_layout,
            is_causal=False,
            sliding_window=None,
        )[0, 0]
        for idx, anchor in enumerate(blocks.anchors[0].tolist()):
            self.assertTrue(visible[idx * 5, :anchor].all())
            self.assertFalse(visible[idx * 5, anchor:seq_len].any())

        # Full objective forward/backward trains backbone, fusion, mtp_fusion, and selector.
        model = build_draft_model(draft, backend="sdpa", dtype=torch.float32)
        runtime = build_objective_model(
            model,
            options={
                "num_anchors": 3,
                "selector_warmup_ratio": 0.0,
                "selector_ramp_ratio": 0.0,
            },
        )
        result = runtime(batch, step=0, total_steps=2, collect_detailed_metrics=True)
        self.assertTrue(torch.isfinite(result.loss))
        result.loss.backward()
        for name in (
            "mtp_fusion.up.weight",
            "candidate_selector.successor_codebook",
            "backbone.layers.0.attention_conv.kernel_projection.weight",
        ):
            param = model.get_parameter(name)
            self.assertIsNotNone(param.grad, name)
            self.assertGreater(param.grad.abs().sum().item(), 0.0, name)
        # After one step moves zero-initialized factors off zero, upstream factors train too.
        with torch.no_grad():
            for param in model.parameters():
                if param.grad is not None:
                    param -= 1e-2 * param.grad
                    param.grad = None
        step1 = runtime(batch, step=1, total_steps=2, collect_detailed_metrics=False)
        step1.loss.backward()
        for name in (
            "mtp_fusion.down.weight",
            "candidate_selector.hidden_projection.weight",
            "candidate_selector.predecessor_codebook",
        ):
            param = model.get_parameter(name)
            self.assertIsNotNone(param.grad, name)
            self.assertGreater(param.grad.abs().sum().item(), 0.0, name)

        # Diagnostics keep native dflash/* and dflash2/* prefixes with prediction_start=2 (position_1..position_3 only).
        all_keys = set(result.ratios.keys()) | set(result.sums.keys())
        self.assertTrue(any(k.startswith("dflash2/selector/") for k in all_keys))
        self.assertIn(
            "dflash/hard_label/t1_conditioned_walk_accepted_length", result.ratios
        )
        self.assertIn(
            "dflash2/selector/t1_conditioned_walk_accepted_length", result.ratios
        )
        self.assertIn(
            "dflash2/selector/t1_conditioned_greedy_accepted_length", result.ratios
        )
        self.assertIn("dflash2/selector/loss", result.ratios)
        self.assertIn("position_1/hard_label/unary_top1_accuracy", result.ratios)
        self.assertIn("position_3/hard_label/unary_top1_accuracy", result.ratios)
        self.assertNotIn("position_4/hard_label/unary_top1_accuracy", result.ratios)
        for key in (
            "dflash/hard_label/t1_conditioned_walk_accepted_length",
            "dflash2/selector/t1_conditioned_walk_accepted_length",
        ):
            num, den = result.ratios[key]
            self.assertGreater(den.item(), 0.0, key)
            self.assertGreaterEqual(num.item() / den.item(), 2.0, key)

    def test_dmtp_never_selects_anchor_zero_or_unsupervised_t2(self):
        from specforge.data.loss_mask import has_valid_anchor

        # Dataset filter requires a >= 1 with (a, a+1, a+2) supervised.
        for bad in ([1, 1], [1, 1, 0, 0], [0, 1, 1], [1, 1, 1], [0, 1, 1, 0, 1, 1]):
            self.assertFalse(has_valid_anchor(bad, min_anchor=1, anchor_span=3), bad)
        for good in ([0, 1, 1, 1], [1, 1, 1, 1], [0, 0, 1, 1, 1, 0]):
            self.assertTrue(has_valid_anchor(good, min_anchor=1, anchor_span=3), good)

        draft = _dmtp_server_capture_draft()
        batch = {
            "input_ids": torch.arange(8, dtype=torch.long).unsqueeze(0),
            "loss_mask": torch.ones((1, 8), dtype=torch.long),
            "hidden_states": torch.randn(1, 8, 64),
            "mtp_hidden_states": torch.randn(1, 8, 32),
        }
        # min_anchor=1, anchor_span=3 excludes row 0 and a=L-2 (T2 out of bounds): [1..5].
        cap = prepare_anchor_capacity(batch, draft)
        self.assertEqual(cap["anchor_capacity"].numel(), 5)

        blocks = prepare_blocks(
            draft,
            batch,
            num_anchors=16,
        )
        kept = blocks.anchors[blocks.keep]
        self.assertEqual(kept.tolist(), [1, 2, 3, 4, 5])
        # Every kept block supervises at least its first predicted slot T2.
        self.assertTrue((blocks.weights[blocks.keep][:, 1] > 0).all())

        drawn = host_anchor_inputs(
            batch,
            num_anchors=16,
            seed=42,
            sample_ids=["s0"],
            epoch=0,
            min_anchor=1,
            anchor_span=3,
        )
        self.assertEqual(
            drawn["anchors"][drawn["anchor_keep"]].tolist(), [1, 2, 3, 4, 5]
        )

        # Turn boundary [1, 1, 1, 1, 0, 1, 1, 1]: a=2 (T2=4 masked) is excluded;
        # valid anchors are a=1 (1,2,3) and a=5 (5,6,7).
        turn_batch = dict(
            batch,
            loss_mask=torch.tensor([[1, 1, 1, 1, 0, 1, 1, 1]], dtype=torch.long),
        )
        turn_blocks = prepare_blocks(
            draft,
            turn_batch,
            num_anchors=16,
        )
        self.assertEqual(turn_blocks.anchors[turn_blocks.keep].tolist(), [1, 5])

        # ObjectiveModel.host_inputs propagates DMTP's min_anchor=1, anchor_span=3.
        model = build_draft_model(draft, backend="sdpa", dtype=torch.float32)
        dev_runtime = build_objective_model(model, options={"num_anchors": 16})
        self.assertEqual(
            dev_runtime.host_inputs(batch, sample_ids=["s0"], epoch=0)[
                "anchor_capacity"
            ].numel(),
            5,
        )
        host_runtime = build_objective_model(
            model,
            options={"num_anchors": 16},
            anchor_sampling="host",
            anchor_seed=42,
        )
        host_out = host_runtime.host_inputs(batch, sample_ids=["s0"], epoch=0)
        self.assertEqual(
            host_out["anchors"][host_out["anchor_keep"]].tolist(), [1, 2, 3, 4, 5]
        )

    def test_dmtp_chunked_loss_matches_unchunked_loss_grads_and_diagnostics(self):
        from specforge.algorithms.objectives.predictions import block_chunk_size

        for variant, draft in (
            ("dropped_replace", _dmtp_server_capture_draft()),
            ("dual_anchor_dflash2", _dual_anchor_dflash2_dmtp_draft(block_size=5)),
        ):
            with self.subTest(variant=variant):
                torch.manual_seed(11)
                unchunked_model = build_draft_model(
                    draft, backend="sdpa", dtype=torch.float32
                )
                # Move zero-init residual adapter off zero so down/up both get grads.
                if hasattr(unchunked_model.mtp_fusion, "up"):
                    with torch.no_grad():
                        unchunked_model.mtp_fusion.up.weight.normal_(std=0.02)
                chunked_model = copy.deepcopy(unchunked_model)
                seq_len = 16
                batch = {
                    "input_ids": torch.randint(0, draft.vocab_size, (2, seq_len)),
                    "loss_mask": torch.ones((2, seq_len), dtype=torch.long),
                    "hidden_states": torch.randn((2, seq_len, draft.hidden_size * 2)),
                    "mtp_hidden_states": torch.randn(
                        (2, seq_len, draft.spec_config.mtp.hidden_size)
                    ),
                }
                batch["loss_mask"][:, 0] = 0
                drawn = host_anchor_inputs(
                    batch,
                    num_anchors=6,
                    seed=99,
                    sample_ids=["a", "b"],
                    epoch=0,
                    min_anchor=1,
                    anchor_span=3,
                )
                batch["anchors"] = drawn["anchors"]
                batch["anchor_keep"] = drawn["anchor_keep"]

                default_rt = build_objective_model(
                    unchunked_model, options={"num_anchors": 6}
                )
                prediction_batch = default_rt.objective(
                    default_rt, batch, step=0, total_steps=1
                )
                self.assertEqual(prediction_batch.chunk_size, block_chunk_size(batch))

                rt_unchunked = build_objective_model(
                    unchunked_model,
                    options={"num_anchors": 6},
                    loss={"execution": {"chunk_size": 0}},
                )
                rt_chunked = build_objective_model(
                    chunked_model,
                    options={"num_anchors": 6},
                    loss={"execution": {"chunk_size": 2}},
                )
                out_u = rt_unchunked(
                    batch, step=0, total_steps=1, collect_detailed_metrics=True
                )
                out_c = rt_chunked(
                    batch, step=0, total_steps=1, collect_detailed_metrics=True
                )
                torch.testing.assert_close(out_c.loss, out_u.loss, atol=1e-6, rtol=1e-6)
                out_u.loss.backward()
                out_c.loss.backward()
                for (name, p_u), (_, p_c) in zip(
                    unchunked_model.named_parameters(),
                    chunked_model.named_parameters(),
                    strict=True,
                ):
                    if p_u.grad is None:
                        self.assertIsNone(p_c.grad, name)
                        continue
                    torch.testing.assert_close(
                        p_c.grad, p_u.grad, atol=1e-5, rtol=1e-5, msg=name
                    )
                self.assertEqual(set(out_c.ratios), set(out_u.ratios))
                for key in out_u.ratios:
                    for actual, expected in zip(
                        out_c.ratios[key], out_u.ratios[key], strict=True
                    ):
                        torch.testing.assert_close(
                            actual, expected, atol=1e-5, rtol=1e-5, msg=key
                        )
                self.assertEqual(set(out_c.sums), set(out_u.sums))
                for key in out_u.sums:
                    torch.testing.assert_close(
                        out_c.sums[key], out_u.sums[key], atol=1e-5, rtol=1e-5, msg=key
                    )

    @unittest.skipUnless(
        torch.cuda.is_available()
        and importlib.util.find_spec("liger_kernel") is not None,
        "requires CUDA and liger_kernel",
    )
    def test_dmtp_liger_kernels_match_eager_forward_and_backward(self):
        from specforge.modeling.draft.layers.kernels import (
            configure_kernels,
            liger_hidden_act,
        )

        device = torch.device("cuda:0")
        variants = (
            ("dropped_replace", _dmtp_server_capture_draft()),
            ("dual_anchor_dflash2", _dual_anchor_dflash2_dmtp_draft(block_size=5)),
        )
        for variant, base_draft in variants:
            for weight_offset in (0, 1):
                for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 1e-2)):
                    with self.subTest(
                        variant=variant, weight_offset=weight_offset, dtype=dtype
                    ):
                        torch.manual_seed(7)
                        draft = replace(
                            base_draft,
                            norm_config=RMSNormSpec(
                                eps=1e-6, weight_offset=weight_offset, has_weight=True
                            ),
                        )
                        eager_model = build_draft_model(
                            draft, backend="sdpa", device=device, dtype=dtype
                        )
                        if hasattr(eager_model.mtp_fusion, "up"):
                            with torch.no_grad():
                                eager_model.mtp_fusion.up.weight.normal_(std=0.02)
                        liger_model = copy.deepcopy(eager_model)
                        self.assertEqual(liger_hidden_act(liger_model), "silu")
                        configure_kernels(liger_model, use_liger=True)
                        if hasattr(liger_model.mtp_fusion, "pre_fc_norm_embedding"):
                            self.assertIsNotNone(
                                liger_model.mtp_fusion.pre_fc_norm_embedding.liger_norm
                            )
                            self.assertIsNotNone(
                                liger_model.mtp_fusion.pre_fc_norm_hidden.liger_norm
                            )
                        self.assertIsNotNone(liger_model.backbone.final_norm.liger_norm)

                        seq_len = 16
                        batch = {
                            "input_ids": torch.randint(
                                0, draft.vocab_size, (2, seq_len), device=device
                            ),
                            "loss_mask": torch.ones(
                                (2, seq_len), device=device, dtype=torch.long
                            ),
                            "hidden_states": torch.randn(
                                (2, seq_len, draft.hidden_size * 2),
                                device=device,
                                dtype=dtype,
                            ),
                            "mtp_hidden_states": torch.randn(
                                (
                                    2,
                                    seq_len,
                                    draft.spec_config.mtp.hidden_size,
                                ),
                                device=device,
                                dtype=dtype,
                            ),
                        }
                        batch["loss_mask"][:, 0] = 0
                        drawn = host_anchor_inputs(
                            batch,
                            num_anchors=6,
                            seed=42,
                            sample_ids=["a", "b"],
                            epoch=0,
                            min_anchor=1,
                            anchor_span=3,
                        )
                        batch["anchors"] = drawn["anchors"].to(device)
                        batch["anchor_keep"] = drawn["anchor_keep"].to(device)

                        eager_rt = build_objective_model(
                            eager_model, options={"num_anchors": 6}
                        )
                        liger_rt = build_objective_model(
                            liger_model, options={"num_anchors": 6}
                        )
                        eager_out = eager_rt(batch, step=0, total_steps=1)
                        liger_out = liger_rt(batch, step=0, total_steps=1)
                        torch.testing.assert_close(
                            liger_out.loss.float(),
                            eager_out.loss.float(),
                            atol=tol,
                            rtol=tol,
                        )
                        eager_out.loss.backward()
                        liger_out.loss.backward()
                        for (name, p_e), (_, p_l) in zip(
                            eager_model.named_parameters(),
                            liger_model.named_parameters(),
                            strict=True,
                        ):
                            if p_e.grad is None:
                                self.assertIsNone(p_l.grad, name)
                                continue
                            torch.testing.assert_close(
                                p_l.grad.float(),
                                p_e.grad.float(),
                                atol=tol,
                                rtol=tol,
                                msg=name,
                            )

    def test_dflash2_dmtp_shift_label_aligns_labels_and_trains(self):
        from specforge.algorithms.objectives.inputs import prepare_blocks

        torch.manual_seed(0)
        base = _dual_anchor_dflash2_dmtp_draft(block_size=4)
        cfg = replace(
            base,
            spec_config=replace(
                base.spec_config,
                block=AnchoredBlockSpec(block_size=4, shift_label=True),
            ),
        )
        ids = torch.arange(10, 22, dtype=torch.long)[None]  # [1, 12]
        batch = {
            "input_ids": ids,
            "loss_mask": torch.ones_like(ids, dtype=torch.float32),
            "attention_mask": torch.ones_like(ids),
            "hidden_states": torch.randn(
                1, 12, cfg.spec_config.target_features.input_width()
            ),
            "mtp_hidden_states": torch.randn(1, 12, cfg.hidden_size),
        }
        blocks = prepare_blocks(cfg, batch, num_anchors=4, sequence_parallel=None)
        # For each kept anchor a: slot 0 is A (unsupervised), slots 1..3 predict tokens a+2, a+3, a+4
        kept = blocks.keep[0]
        self.assertTrue(kept.any())
        a = blocks.anchors[0, kept][0].item()
        expected_labels = ids[0, a + 1 : a + 5]
        torch.testing.assert_close(blocks.labels[0, kept][0], expected_labels)
        torch.testing.assert_close(blocks.predecessors[0, kept][0], ids[0, a : a + 4])
        # Slot 0 is not predicted; slots 1..3 are supervised
        self.assertEqual(blocks.weights[0, kept][0, 0].item(), 0.0)
        self.assertTrue(torch.all(blocks.weights[0, kept][0, 1:] == 1.0))

        # Full objective forward/backward + diagnostics for both dual-anchor DMTP
        # (prediction_start=1) and plain DFlash2 without MTP (prediction_start=0).
        plain_cfg = replace(cfg, spec_config=replace(cfg.spec_config, mtp=None))
        for label, draft_cfg in (
            ("dmtp_shifted", cfg),
            ("plain_dflash2_shifted", plain_cfg),
        ):
            with self.subTest(label=label):
                model = build_draft_model(
                    draft_cfg, backend="sdpa", dtype=torch.float32
                )
                runtime = build_objective_model(
                    model,
                    options={
                        "num_anchors": 4,
                        "selector_warmup_ratio": 0.0,
                        "selector_ramp_ratio": 0.0,
                    },
                )
                result = runtime(
                    batch, step=0, total_steps=2, collect_detailed_metrics=True
                )
                self.assertTrue(torch.isfinite(result.loss))
                result.loss.backward()
                self.assertIsNotNone(
                    model.candidate_selector.hidden_projection.weight.grad
                )
                self.assertIn("dflash/hard_label/block_count", result.sums)

    def test_dflash_greedy_diagnostics_uses_predecessor_when_prediction_start_is_zero(
        self,
    ):
        from specforge.algorithms.metrics.dflash import (
            dflash_greedy_diagnostics,
            dflash_unary_diagnostics,
        )

        recorded = {}

        class _SpySelector:
            top_k = 2

            def greedy_path(
                self, *, candidate_ids, unary_logits, hidden_states, anchor_token_ids
            ):
                recorded["anchor_token_ids"] = anchor_token_ids.clone()
                return candidate_ids[:, :, 0]

        # Block of 4 shifted slots: anchor=100, labels=[101, 102, 103, 104],
        # predecessors=[100, 101, 102, 103]. prediction_start=0 must pass 100
        # (not target_ids[:, :, -1] == 104).
        logits = torch.zeros(1, 1, 4, 110)
        target_ids = torch.tensor([[[101, 102, 103, 104]]])
        predecessor_ids = torch.tensor([[[100, 101, 102, 103]]])
        for slot, token in enumerate((101, 102, 103, 104)):
            logits[0, 0, slot, token] = 5.0
        unary = dflash_unary_diagnostics(logits, target_ids, top_k=2)
        weight_mask = torch.ones(1, 1, 4)
        greedy = dflash_greedy_diagnostics(
            candidate_selector=_SpySelector(),
            unary=unary,
            hidden=torch.zeros(1, 1, 4, 8),
            target_ids=target_ids,
            predecessor_ids=predecessor_ids,
            weight_mask=weight_mask,
            position_den=weight_mask.sum((0, 1)),
            prediction_start=0,
        )
        torch.testing.assert_close(recorded["anchor_token_ids"], torch.tensor([100]))
        torch.testing.assert_close(greedy.selected_ids, target_ids)
        torch.testing.assert_close(greedy.correct_num, torch.ones(4))


if __name__ == "__main__":
    unittest.main()
