"""Dual-anchor input alignment, low-rank residuals and DFlash2 warm starts."""

import copy
import unittest
from dataclasses import replace
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from specforge.algorithms.objectives import build_objective_model
from specforge.checkpoint.initialization import make_initialization_plan
from specforge.checkpoint.resolve import read_checkpoint
from specforge.checkpoint.weight_plan import apply_weight_plan
from specforge.config.draft.architecture.block import DualAnchorBlockSpec
from specforge.config.draft.codec import decode_config, encode_config
from specforge.modeling import build_draft_model
from specforge.modeling.draft.layers.attention.masks import dense_attention_mask
from specforge.modeling.draft.models import DMTPResidualDraftModel
from tests.test_algorithms.test_objectives import training_batch
from tests.test_config.test_draft_dmtp_residual_spec import residual_config
from tests.test_modeling.test_canonical_dflash2 import dflash2_config


def batch_for(config):
    batch = training_batch(config)
    batch["anchors"] = torch.tensor([[2, 4, 0]])
    batch["anchor_keep"] = torch.tensor([[True, True, False]])
    return batch


class DMTPResidualTest(unittest.TestCase):
    def test_config_roundtrip_counts_and_validation(self):
        config = residual_config()
        self.assertEqual(decode_config(encode_config(config)), config)
        protocol = config.spec_config.protocol
        self.assertEqual(protocol.num_model_slots, 8)
        self.assertEqual(protocol.prediction_positions, (2, 3, 4, 5, 6, 7))
        self.assertEqual(protocol.num_draft_tokens, 6)
        self.assertEqual(protocol.num_external_candidates, 1)
        self.assertEqual(protocol.verify_window, 8)
        for size in (0, 1, 2, True):
            with self.assertRaises(ValueError):
                DualAnchorBlockSpec(block_size=size)
        for name, value in (
            ("residual_rank", 0),
            ("residual_rank", True),
            ("residual_eps", 0),
            ("selector_top_k", 0),
        ):
            with self.assertRaises(ValueError):
                replace(config.spec_config, **{name: value})

    def test_zero_init_and_megatron_linear_formula(self):
        for dtype in (torch.float32, torch.bfloat16):
            model = build_draft_model(residual_config(), dtype=dtype)
            adapter = model.mtp_residual
            hidden = torch.randn(2, 3, 48, dtype=dtype, requires_grad=True)
            self.assertEqual(set(adapter.state_dict()), {"down.weight", "up.weight"})
            self.assertEqual(torch.count_nonzero(adapter(hidden)).item(), 0)
            adapter(hidden).float().sum().backward()
            self.assertIsNone(hidden.grad)
            self.assertGreater(adapter.up.weight.grad.float().norm().item(), 0)
            self.assertEqual(torch.count_nonzero(adapter.down.weight.grad).item(), 0)
            with torch.no_grad():
                adapter.up.weight.normal_(std=0.1)
            adapter.zero_grad()
            normalized = (
                hidden.detach().float()
                * (
                    hidden.detach().float().square().mean(-1, keepdim=True) + 1e-6
                ).rsqrt()
            ).to(dtype)
            expected = torch.nn.functional.linear(
                torch.nn.functional.linear(normalized, adapter.down.weight),
                adapter.up.weight,
            )
            torch.testing.assert_close(adapter(hidden), expected, rtol=0, atol=0)
            adapter(hidden).float().square().sum().backward()
            self.assertGreater(adapter.down.weight.grad.float().norm().item(), 0)
            self.assertIsNone(hidden.grad)

    def test_alignment_context_visibility_and_only_t1_changes(self):
        config = residual_config()
        model = build_draft_model(config)
        runtime = build_objective_model(model)
        batch = batch_for(config)
        captured = []
        hook = model.backbone.register_forward_pre_hook(
            lambda _, args: captured.append(args[0].detach().clone())
        )
        blocks, _ = runtime.objective.forward_blocks(runtime, batch)
        original = model.embed_tokens(blocks.input_ids).reshape(1, 3, 8, 32)
        torch.testing.assert_close(
            captured[-1].reshape_as(original), original, rtol=0, atol=0
        )
        with torch.no_grad():
            model.mtp_residual.up.weight.normal_(std=0.1)
        with patch.object(
            model.mtp_residual, "forward", wraps=model.mtp_residual.forward
        ) as adapter:
            blocks, _ = runtime.objective.forward_blocks(runtime, batch)
            torch.testing.assert_close(
                adapter.call_args.args[0][:, :2], batch["mtp_hidden_states"][:, [2, 4]]
            )
        hook.remove()
        assembled = captured[-1].reshape_as(original)
        delta = model.mtp_residual(batch["mtp_hidden_states"][:, [2, 4]])
        torch.testing.assert_close(
            assembled[:, :2, 1], original[:, :2, 1] + delta, rtol=0, atol=0
        )
        torch.testing.assert_close(
            assembled[..., 0, :], original[..., 0, :], rtol=0, atol=0
        )
        torch.testing.assert_close(
            assembled[..., 2:, :], original[..., 2:, :], rtol=0, atol=0
        )
        torch.testing.assert_close(assembled[:, 2], original[:, 2], rtol=0, atol=0)
        ids = blocks.input_ids.reshape(1, 3, 8)
        self.assertEqual(ids[0, :2, :2].tolist(), [[2, 3], [4, 5]])
        self.assertTrue(
            (ids[..., 2:] == config.spec_config.target_features.mask_token_id).all()
        )
        self.assertFalse(blocks.weights[..., :2].any())
        self.assertEqual(blocks.labels[0, 0, 2:6].tolist(), [4, 5, 6, 7])
        self.assertFalse(blocks.weights[0, 0, 6:].any())
        self.assertFalse(blocks.weights[0, 2].any())
        visible = dense_attention_mask(
            blocks.layer_inputs[0].attention_layout,
            is_causal=False,
            sliding_window=None,
        )[0, 0]
        self.assertTrue(visible[:8, :2].all())
        self.assertFalse(visible[:8, 2:9].any())
        self.assertTrue(visible[:8, 9:17].all())
        self.assertFalse(visible[:8, 17:].any())

    def test_invalid_anchor_zero_and_inactive_nan_features(self):
        config = residual_config()
        model = build_draft_model(config)
        runtime = build_objective_model(model)
        batch = batch_for(config)
        batch["anchor_keep"].fill_(True)
        batch["mtp_hidden_states"] = batch["mtp_hidden_states"].detach()
        batch["mtp_hidden_states"][:, 0] = float("nan")
        blocks, output = runtime.objective.forward_blocks(runtime, batch)
        self.assertFalse(blocks.keep[0, 2])
        self.assertTrue(torch.isfinite(output.hidden_states).all())
        result = runtime(batch, step=5, total_steps=10)
        self.assertTrue(torch.isfinite(result.loss))
        result.loss.backward()
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)

    def test_suffix_ce_selector_gradients_and_empty_loss(self):
        config = residual_config()
        model = build_draft_model(config)
        runtime = build_objective_model(model)
        batch = batch_for(config)
        blocks, output = runtime.objective.forward_blocks(runtime, batch)
        logits = model.compute_logits(output.hidden_states).reshape(1, 3, 8, 64)
        token_only = build_objective_model(
            model, loss={"terms": {"selector": {"coefficient": 0}}}
        )
        result = token_only(batch, step=5, total_steps=10)
        ce = torch.nn.functional.cross_entropy(
            logits.flatten(0, 2), blocks.labels.flatten(), reduction="none"
        ).reshape_as(blocks.weights)
        expected = (ce * blocks.weights).sum() / blocks.weights.sum()
        torch.testing.assert_close(result.loss, expected)
        # Restore selector training after the explicit zero-coefficient test.
        model.candidate_selector.requires_grad_(True)
        runtime = build_objective_model(model)
        result = runtime(batch, step=5, total_steps=10)
        result.loss.backward()
        for key in ("hidden_states", "mtp_hidden_states"):
            self.assertIsNone(batch[key].grad)
        self.assertGreater(model.mtp_residual.up.weight.grad.norm().item(), 0)
        for parameter in model.candidate_selector.parameters():
            self.assertIsNotNone(parameter.grad)
        batch["anchor_keep"].zero_()
        empty = runtime(batch, step=5, total_steps=10)
        self.assertEqual(empty.loss.item(), 0)
        empty.loss.backward()

    def test_warm_start_preserves_dflash2_weights_and_hf_roundtrip(self):
        base = build_draft_model(dflash2_config())
        with torch.no_grad():
            for parameter in base.parameters():
                parameter.normal_(std=0.05)
        config = residual_config()
        model = build_draft_model(config)
        with TemporaryDirectory() as path:
            base.save_pretrained(path)
            checkpoint = read_checkpoint(path)
            plan = make_initialization_plan(
                model, weights_from=checkpoint, allow_new=("mtp_residual",)
            )
            apply_weight_plan(model, plan)
        for name, value in base.state_dict().items():
            torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)
        self.assertEqual(torch.count_nonzero(model.mtp_residual.up.weight).item(), 0)
        with torch.no_grad():
            model.mtp_residual.up.weight.normal_(std=0.1)
        with TemporaryDirectory() as path:
            model.save_pretrained(path)
            restored = DMTPResidualDraftModel.from_pretrained(path)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(
                restored.state_dict()[name], value, rtol=0, atol=0
            )
        batch = batch_for(config)
        runtime = build_objective_model(model)
        other = build_objective_model(restored)
        torch.testing.assert_close(
            runtime(batch, step=5, total_steps=10).loss,
            other(batch, step=5, total_steps=10).loss,
            rtol=0,
            atol=0,
        )

    def test_meta_initialization_and_checkpointed_backward(self):
        config = residual_config()
        model = build_draft_model(config, device="meta")
        self.assertTrue(all(p.is_meta for p in model.parameters()))
        model.to_empty(device="cpu")
        model.init_weights()
        self.assertTrue(all(p.isfinite().all() for p in model.parameters()))
        self.assertEqual(torch.count_nonzero(model.mtp_residual.up.weight).item(), 0)
        other = copy.deepcopy(model)
        other.gradient_checkpointing_enable()
        batch = batch_for(config)
        left, right = build_objective_model(model), build_objective_model(other)
        a, b = left(batch, step=5, total_steps=10), right(batch, step=5, total_steps=10)
        torch.testing.assert_close(a.loss, b.loss, rtol=0, atol=0)
        a.loss.backward()
        b.loss.backward()
        for name, param in model.named_parameters():
            torch.testing.assert_close(
                param.grad, dict(other.named_parameters())[name].grad, rtol=0, atol=0
            )


if __name__ == "__main__":
    unittest.main()
