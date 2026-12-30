"""Proposal-tree ancestry and full-attention row parity."""

import unittest

import torch

from specforge.algorithms.specopd.reference import score_branches
from specforge.algorithms.specopd.tree import build_proposal_tree


class ProposalTreeTest(unittest.TestCase):
    def test_compact_layout_matches_dense_and_rejects_invalid_histories(self):
        trunk = torch.tensor([1, 2, 3, 4])
        anchors = torch.tensor([1, 3])
        branches = torch.tensor([[5, 6, 7], [8, 9, 10]])
        valid = torch.tensor([[True, True, True], [True, False, False]])
        dense = build_proposal_tree(trunk, anchors, branches, valid)
        compact = build_proposal_tree(
            trunk, anchors, branches, valid, include_visibility=False
        )
        self.assertIsNone(compact.visibility)
        for name in ("input_ids", "position_ids", "readout_indices"):
            self.assertTrue(torch.equal(getattr(dense, name), getattr(compact, name)))
        with self.assertRaisesRegex(ValueError, "contiguous"):
            build_proposal_tree(
                trunk,
                anchors,
                branches,
                torch.tensor([[True, False, True], [True, False, False]]),
                include_visibility=False,
            )
        with self.assertRaisesRegex(ValueError, "anchor"):
            build_proposal_tree(
                trunk, torch.tensor([1, 4]), branches, valid, include_visibility=False
            )

    def test_qwen_full_attention_matches_independent_prefixes(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        torch.manual_seed(19)
        config = Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=32,
            attention_dropout=0.0,
        )
        config._attn_implementation = "eager"
        target = Qwen3ForCausalLM(config).eval().requires_grad_(False)
        trunk = torch.tensor([1, 2, 3, 4, 5])
        anchors = torch.tensor([1, 3, 1])
        branches = torch.tensor([[6, 7, 8], [9, 10, 11], [12, 13, 14]])
        valid = torch.tensor([[True, True, True], [True, True, False], [False] * 3])
        tree = build_proposal_tree(trunk, anchors, branches, valid)
        prefixes = [trunk[: anchor + 1] for anchor in anchors.tolist()]
        expected = score_branches(target, prefixes, branches, valid)
        mask = torch.zeros_like(tree.visibility, dtype=torch.float32).masked_fill(
            ~tree.visibility, torch.finfo(torch.float32).min
        )
        with torch.no_grad():
            logits = target(
                input_ids=tree.input_ids[None],
                position_ids=tree.position_ids[None],
                attention_mask=mask[None, None],
                use_cache=False,
            ).logits[0]
        actual = torch.zeros_like(expected)
        actual[valid] = logits[tree.readout_indices[valid]]
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        self.assertTrue((tree.readout_indices[~valid] == -1).all())


if __name__ == "__main__":
    unittest.main()
