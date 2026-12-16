"""Cached recurrent execution matches the general model forward and gradients."""

import copy
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint

from specforge.modeling import build_draft_model
from specforge.modeling.draft.layers.attention.masks import AttentionLayout
from specforge.modeling.draft.layers.inputs import LayerInputs
from tests.test_modeling.test_canonical_eagle3 import model_config


class _FullForwardRollout:
    """Uncached model.forward() reference used to verify EagleRollout parity."""

    def __init__(self, model):
        self.model = model
        self.tokens, self.features, self.positions = [], [], []

    def step(self, input_ids, features, padding, positions):
        depth, length = len(self.tokens), input_ids.shape[1]
        self.tokens.append(input_ids)
        self.features.append(features)
        self.positions.append(positions + depth)
        all_positions = torch.cat(self.positions, dim=-1)
        logical = all_positions[0] if all_positions.ndim == 3 else all_positions
        valid_length = padding.sum(-1)

        def visible(b, h, q, k):
            qa, ka = q % length, k % length
            qd, kd = q // length, k // length
            return (
                (((kd == 0) & (ka <= qa)) | ((ka == qa) & (kd <= qd)))
                & (qa + qd < valid_length[b])
                & (ka + kd < valid_length[b])
            )

        indices = torch.arange(all_positions.shape[-1], device=padding.device)[None]
        layout = AttentionLayout(
            query_positions=logical,
            key_positions=logical,
            visibility=visible,
            active_queries=(
                indices % length + indices // length < valid_length[:, None]
            ),
        )
        output = self.model(
            torch.cat(self.tokens, dim=1),
            None,
            (LayerInputs(position_ids=all_positions, attention_layout=layout),),
            recurrent_hidden=torch.cat(self.features, dim=1),
            output_logits=False,
        )
        return output.hidden_states[:, -length:]


class EagleRolloutTest(unittest.TestCase):
    def test_cache_matches_full_forward_with_checkpoint_recomputation(self):
        self.check_backends(
            torch.float32,
            (
                [None, "eager", "sdpa", "flex_attention"]
                if torch.cuda.is_available()
                else [None, "eager", "sdpa"]
            ),
            3e-5,
        )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA FlashAttention")
    def test_flash_cached_rollout_matches_sdpa(self):
        self.check_backends(torch.bfloat16, ["sdpa", "fa"], 0.025)

    def check_backends(self, dtype, backends, tolerance):
        for norm_output in (False, True):
            with self.subTest(norm_output=norm_output):
                self._check_backends(dtype, backends, tolerance, norm_output)

    def _check_backends(self, dtype, backends, tolerance, norm_output):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        config = model_config(norm_output=norm_output)
        config = replace(
            config,
            attention_configs={
                name: replace(node, head_dim=16)
                for name, node in config.attention_configs.items()
            },
        )
        original = build_draft_model(config, device=device, dtype=dtype)
        ids = torch.arange(8, device=device)[None]
        features = torch.randn(
            1,
            8,
            original.config.draft.spec_config.target_features.input_width,
            device=device,
            dtype=dtype,
        )
        padding = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]], device=device)
        results = []
        for backend in backends:
            model = copy.deepcopy(original)
            model.gradient_checkpointing_enable()
            rollout = (
                _FullForwardRollout(model)
                if backend is None
                else model.new_rollout(backend)
            )
            hidden = model.fusion(features)
            outputs = []
            for depth in range(3):
                hidden = rollout.step(ids + depth, hidden, padding, ids)
                outputs.append(hidden[:, :4])
            output = torch.stack(outputs)
            output.square().mean().backward()
            results.append(
                (
                    output,
                    {
                        name: p.grad
                        for name, p in model.named_parameters()
                        if p.grad is not None
                    },
                )
            )
        reference, gradients = results[0]
        for output, grads in results[1:]:
            torch.testing.assert_close(
                output, reference, atol=tolerance, rtol=tolerance
            )
            self.assertEqual(grads.keys(), gradients.keys())
            for name in grads:
                torch.testing.assert_close(
                    grads[name], gradients[name], atol=tolerance, rtol=tolerance
                )

    def test_cached_step_normalizes_features_once_when_norm_before_residual(self):
        model = build_draft_model(model_config())
        stage = model.backbone.layers[0]
        stage.norm_before_residual = True
        ids = torch.arange(6)[None]
        features = torch.randn(
            1, 6, model.config.draft.spec_config.target_features.input_width
        )
        padding = torch.tensor([[1, 1, 1, 1, 0, 0]])
        hidden = model.fusion(features)
        rollout = model.new_rollout("eager")
        reference = _FullForwardRollout(model)
        with patch.object(
            stage.hidden_norm, "forward", wraps=stage.hidden_norm.forward
        ) as hidden_norm:
            actual = rollout.step(ids, hidden, padding, ids)
        self.assertEqual(hidden_norm.call_count, 1)
        expected = reference.step(ids, hidden, padding, ids)
        torch.testing.assert_close(actual[:, :4], expected[:, :4], atol=3e-5, rtol=3e-5)

    def test_eval_and_no_grad_bypass_checkpointing(self):
        model = build_draft_model(model_config())
        model.gradient_checkpointing_enable()
        ids = torch.arange(6)[None]
        features = torch.randn(
            1, 6, model.config.draft.spec_config.target_features.input_width
        )
        padding = torch.ones(1, 6, dtype=torch.long)
        hidden = model.fusion(features)
        with patch(
            "specforge.modeling.draft.models.eagle_rollout.checkpoint",
            wraps=checkpoint,
        ) as call:
            model.eval()
            model.new_rollout("eager").step(ids, hidden, padding, ids)
            model.train()
            with torch.no_grad():
                model.new_rollout("eager").step(ids, hidden, padding, ids)
            call.assert_not_called()
            model.new_rollout("eager").step(ids, hidden, padding, ids)
            self.assertEqual(call.call_count, 1)

    def test_new_rollout_rejects_non_gqa_attention(self):
        model = build_draft_model(model_config())
        model.backbone.layers[0].self_attn = torch.nn.Identity()
        for backend in ("eager", "sdpa", "fa"):
            with self.subTest(backend=backend):
                with self.assertRaisesRegex(ValueError, "GQA/MHA"):
                    model.new_rollout(backend)

    def test_packed_documents_match_independent_rollouts_and_gradients(self):
        from specforge.modeling.draft.models.eagle_rollout import RolloutDocuments

        device = "cuda" if torch.cuda.is_available() else "cpu"
        config = model_config()
        config = replace(
            config,
            attention_configs={
                name: replace(node, head_dim=16)
                for name, node in config.attention_configs.items()
            },
        )
        width = config.spec_config.target_features.input_width
        specs = [
            ("eager", torch.float32, True, 1e-4),
            ("sdpa", torch.float32, True, 1e-4),
        ]
        if torch.cuda.is_available():
            specs.extend(
                [
                    ("flex_attention", torch.float32, True, 1e-4),
                    ("fa", torch.bfloat16, True, 0.025),
                    ("fa", torch.bfloat16, False, 0.025),
                ]
            )

        # (5, 2, 6): middle document becomes inactive at depth>=2
        # (2, 3): GQA max_seqlen==1 with empty segment at depth==2, all inactive at depth==3
        for doc_lengths in ((5, 2, 6), (2, 3)):
            with self.subTest(doc_lengths=doc_lengths):
                torch.manual_seed(7)
                base_model = build_draft_model(
                    config, device=device, dtype=torch.bfloat16
                ).float()
                ids_per_doc = [
                    torch.randint(0, 32, (1, length), device=device)
                    for length in doc_lengths
                ]
                feats_per_doc = [
                    torch.randn(
                        1, length, width, device=device, dtype=torch.bfloat16
                    ).float()
                    for length in doc_lengths
                ]

                ref_model = copy.deepcopy(base_model)
                ref_feats = [
                    f.detach().clone().requires_grad_(True) for f in feats_per_doc
                ]
                ref_outputs = [[] for _ in range(4)]
                for doc_idx, length in enumerate(doc_lengths):
                    rollout = ref_model.new_rollout("eager")
                    hidden = ref_model.fusion(ref_feats[doc_idx])
                    pos = torch.arange(length, device=device)[None]
                    pad = torch.ones(1, length, device=device, dtype=torch.bool)
                    for depth in range(4):
                        tokens = (ids_per_doc[doc_idx] + depth) % 32
                        hidden = rollout.step(tokens, hidden, pad, pos)
                        active_count = max(0, length - depth)
                        ref_outputs[depth].append(hidden[:, :active_count])
                ref_active = torch.cat(
                    [
                        out
                        for depth_outs in ref_outputs
                        for out in depth_outs
                        if out.numel()
                    ],
                    dim=1,
                )
                ref_loss = ref_active.square().mean()
                ref_loss.backward()
                ref_feat_grad = torch.cat([f.grad for f in ref_feats], dim=1)
                ref_param_grads = {
                    name: p.grad
                    for name, p in ref_model.named_parameters()
                    if p.grad is not None
                }

                total = sum(doc_lengths)
                packed_ids = torch.cat(ids_per_doc, dim=1)
                packed_pos = torch.cat(
                    [torch.arange(length, device=device) for length in doc_lengths]
                )[None]
                packed_pad = torch.ones(1, total, device=device, dtype=torch.bool)
                lengths_t = torch.tensor(doc_lengths, device=device, dtype=torch.long)
                doc_ids = torch.repeat_interleave(
                    torch.arange(len(doc_lengths), device=device), lengths_t
                )[None]
                doc_ends = lengths_t.cumsum(0)[doc_ids]

                for backend, dtype, pass_host, tol in specs:
                    with self.subTest(backend=backend, pass_host=pass_host):
                        docs = RolloutDocuments(
                            ids=doc_ids,
                            ends=doc_ends,
                            lengths=lengths_t,
                            host_lengths=doc_lengths if pass_host else None,
                        )
                        model = copy.deepcopy(base_model).to(dtype=dtype)
                        packed_feats = (
                            torch.cat(feats_per_doc, dim=1)
                            .to(dtype=dtype)
                            .detach()
                            .requires_grad_(True)
                        )
                        rollout = model.new_rollout(backend)
                        hidden = model.fusion(packed_feats)
                        loss_terms = []
                        for depth in range(4):
                            tokens = (packed_ids + depth) % 32
                            hidden = rollout.step(
                                tokens, hidden, packed_pad, packed_pos, documents=docs
                            )
                            self.assertFalse(torch.isnan(hidden).any())
                            cursor = 0
                            for doc_idx, length in enumerate(doc_lengths):
                                active_count = max(0, length - depth)
                                if active_count > 0:
                                    actual = hidden[:, cursor : cursor + active_count]
                                    torch.testing.assert_close(
                                        actual.float(),
                                        ref_outputs[depth][doc_idx],
                                        atol=tol,
                                        rtol=tol,
                                    )
                                    loss_terms.append(actual.float())
                                cursor += length
                        torch.cat(loss_terms, dim=1).square().mean().backward()
                        self.assertFalse(torch.isnan(packed_feats.grad).any())
                        torch.testing.assert_close(
                            packed_feats.grad.float(),
                            ref_feat_grad,
                            atol=tol,
                            rtol=tol,
                        )
                        for name, ref_grad in ref_param_grads.items():
                            grad = dict(model.named_parameters())[name].grad
                            self.assertIsNotNone(grad)
                            self.assertFalse(torch.isnan(grad).any())
                            torch.testing.assert_close(
                                grad.float(), ref_grad, atol=tol, rtol=tol
                            )

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA FlashAttention")
    def test_flash_padded_short_rows_with_empty_segments_and_max_seqlen_one(self):
        config = model_config()
        config = replace(
            config,
            attention_configs={
                name: replace(node, head_dim=16)
                for name, node in config.attention_configs.items()
            },
        )
        width = config.spec_config.target_features.input_width
        torch.manual_seed(11)
        base_model = build_draft_model(config, device="cuda", dtype=torch.bfloat16)
        ids = torch.randint(0, 32, (2, 4), device="cuda")
        feats = torch.randn(2, 4, width, device="cuda", dtype=torch.bfloat16)
        padding = torch.tensor(
            [[1, 1, 1, 0], [1, 1, 0, 0]], device="cuda", dtype=torch.bool
        )
        positions = torch.arange(4, device="cuda").expand(2, 4)

        outputs = {}
        grads = {}
        for backend in ("sdpa", "fa"):
            model = copy.deepcopy(base_model)
            feat_in = feats.detach().clone().requires_grad_(True)
            rollout = model.new_rollout(backend)
            hidden = model.fusion(feat_in)
            active_slices = []
            for depth in range(4):
                hidden = rollout.step((ids + depth) % 32, hidden, padding, positions)
                for row, row_len in enumerate((3, 2)):
                    valid = max(0, row_len - depth)
                    if valid > 0:
                        active_slices.append(hidden[row, :valid].float())
            stacked = torch.cat(active_slices, dim=0)
            stacked.square().sum().backward()
            outputs[backend] = stacked.detach()
            grads[backend] = feat_in.grad.float().detach()

        torch.testing.assert_close(outputs["fa"], outputs["sdpa"], atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(grads["fa"], grads["sdpa"], atol=3e-2, rtol=3e-2)

    def test_rollout_documents_and_varlen_segments_validation(self):
        from specforge.modeling.draft.layers.attention.backends.cached_flash import (
            VarlenSegments,
        )
        from specforge.modeling.draft.models.eagle_rollout import RolloutDocuments

        ids = torch.tensor([[0, 0, 1, 1, 1]])
        ends = torch.tensor([[2, 2, 5, 5, 5]])
        lengths = torch.tensor([2, 3])
        valid_docs = RolloutDocuments(
            ids=ids, ends=ends, lengths=lengths, host_lengths=(2, 3)
        )
        self.assertEqual(valid_docs.sizes(2), (1, 1))
        self.assertEqual(valid_docs.sizes(3), (0, 0))

        for bad_kwargs, pattern in (
            ({"ids": ids[0]}, r"\[1, length\]"),
            ({"ends": ends[:, :4]}, r"\[1, length\]"),
            ({"lengths": lengths[None]}, "1D"),
            ({"host_lengths": (5,)}, "same documents"),
            ({"host_lengths": (2, 0)}, "positive and sum"),
            ({"host_lengths": (2, 4)}, "positive and sum"),
        ):
            with self.subTest(bad_kwargs=bad_kwargs):
                kwargs = {
                    "ids": ids,
                    "ends": ends,
                    "lengths": lengths,
                    "host_lengths": (2, 3),
                    **bad_kwargs,
                }
                with self.assertRaisesRegex(ValueError, pattern):
                    RolloutDocuments(**kwargs)

        model = build_draft_model(model_config())
        width = model.config.draft.spec_config.target_features.input_width
        tokens = torch.zeros(1, 5, dtype=torch.long)
        hidden = model.fusion(torch.randn(1, 5, width))
        pad = torch.ones(1, 5, dtype=torch.bool)
        pos = torch.arange(5)[None]
        with self.assertRaisesRegex(ValueError, "USP attention does not support"):
            model.new_rollout("usp").step(
                tokens, hidden, pad, pos, documents=valid_docs
            )
        with self.assertRaisesRegex(ValueError, r"match the \[1, length\] rollout row"):
            model.new_rollout("eager").step(
                tokens[:, :4],
                hidden[:, :4],
                pad[:, :4],
                pos[:, :4],
                documents=valid_docs,
            )

        active = torch.tensor([[True, False]])
        counts = torch.tensor([1])
        for bad_sizes in ((0, 1), (1, 0), (-1, 0)):
            with self.subTest(bad_sizes=bad_sizes):
                with self.assertRaisesRegex(ValueError, "invalid varlen segment sizes"):
                    VarlenSegments.build(active, counts, sizes=bad_sizes)


if __name__ == "__main__":
    unittest.main()
