import unittest
from types import SimpleNamespace

import torch
from torch import nn

from specforge.algorithms.specopd.reference import e2e_tv_terms, score_branches


class ToyTarget(nn.Module):
    def forward(self, input_ids):
        history = input_ids.cumsum(-1)
        logits = torch.stack(
            (history.float(), -history.float(), history.float() / 2), -1
        )
        return SimpleNamespace(logits=logits)


class SpecOPDReferenceTest(unittest.TestCase):
    def test_nonfinite_draft_logits_only_rejected_in_live_slots(self):
        from specforge.algorithms.specopd.reference import sample_branches

        logits = torch.tensor([[[0.0, 1.0], [float("nan"), 0.0]]])
        valid = torch.tensor([[True, False]])
        for greedy in (True, False):
            options = {
                "temperature": 1.0,
                "eos_token_id": 0,
                "greedy_proposals": greedy,
            }
            sample_branches(logits, valid, **options)
            with self.assertRaisesRegex(ValueError, "nonfinite draft"):
                sample_branches(logits, torch.ones_like(valid), **options)

    def test_low_overlap_attenuates_late_slot_gradients(self):
        draft = torch.zeros(1, 15, 8)
        draft[..., 1] = 15
        draft.requires_grad_()
        teacher = torch.zeros_like(draft)
        teacher[..., 0] = 15
        teacher.requires_grad_()
        valid = torch.ones((1, 15), dtype=torch.bool)
        valid[:, -1] = False
        numerator, count = e2e_tv_terms(draft, teacher, valid)
        self.assertEqual(count.item(), 14)
        numerator.backward()
        self.assertIsNone(teacher.grad)
        self.assertEqual(draft.grad[0, -1].abs().sum().item(), 0)
        self.assertGreater(draft.grad[0, 0].norm().item(), 0)
        self.assertLess(draft.grad[0, -2].norm().item(), 1e-12)

    def test_overlap_prefix_and_gradient(self):
        draft = torch.tensor([[[0.0, 0.0], [0.0, 0.0], [2.0, 0.0]]], requires_grad=True)
        teacher = torch.tensor(
            [[[0.0, 0.0], [2.0, 0.0], [0.0, 0.0]]], requires_grad=True
        )
        valid = torch.tensor([[True, True, False]])
        numerator, count = e2e_tv_terms(draft, teacher, valid)
        alpha = torch.minimum(draft[0, 1].softmax(-1), teacher[0, 1].softmax(-1)).sum()
        torch.testing.assert_close(numerator, 1 - alpha)
        self.assertEqual(count.item(), 2)
        numerator.backward()
        self.assertIsNone(teacher.grad)
        self.assertEqual(draft.grad[0, 2].abs().sum().item(), 0)
        self.assertGreater(draft.grad[0, 1].abs().sum().item(), 0)

    def test_chunk_and_empty(self):
        q = torch.randn(2, 3, 4, requires_grad=True)
        p = torch.randn_like(q)
        valid = torch.tensor([[True, True, True], [True, False, False]])
        num, den = e2e_tv_terms(q, p, valid)
        parts = [
            e2e_tv_terms(q[i : i + 1], p[i : i + 1], valid[i : i + 1]) for i in range(2)
        ]
        torch.testing.assert_close(num, sum(x[0] for x in parts))
        torch.testing.assert_close(den, sum(x[1] for x in parts))
        zero, count = e2e_tv_terms(q, p, torch.zeros_like(valid))
        self.assertEqual((zero.item(), count.item()), (0, 0))
        with self.assertRaises(ValueError):
            e2e_tv_terms(
                q, p, torch.tensor([[True, False, True], [False, False, False]])
            )

    def test_branch_prediction_alignment_and_isolation(self):
        target = ToyTarget().eval()
        prefixes = [torch.tensor([1, 2]), torch.tensor([1, 2])]
        branches = torch.tensor([[2, 1, 0], [1, 2, 0]])
        valid = torch.tensor([[True, True, True], [True, True, False]])
        result = score_branches(target, prefixes, branches, valid)
        for b in range(2):
            for i in range(int(valid[b].sum())):
                seq = torch.cat((prefixes[b], branches[b, :i]))
                expected = target(input_ids=seq[None]).logits[0, -1]
                torch.testing.assert_close(result[b, i], expected)
        torch.testing.assert_close(result[0, 0], result[1, 0])
        self.assertFalse(torch.equal(result[0, 1], result[1, 1]))
        changed = branches.clone()
        changed[1] = 0
        torch.testing.assert_close(
            score_branches(target, prefixes, changed, valid)[0], result[0]
        )


class SpecOPDSamplingTest(unittest.TestCase):
    def test_greedy_proposals_follow_argmax_and_stop_after_eos(self):
        from specforge.algorithms.specopd.reference import sample_branches

        logits = torch.tensor(
            [[[2.0, 2.0, 0.0], [0.0, 1.0, 4.0], [4.0, 0.0, 0.0]]],
            requires_grad=True,
        )
        valid = torch.ones((1, 3), dtype=torch.bool)
        generator = torch.Generator().manual_seed(19)
        before = generator.get_state()
        ids, mask, proposal = sample_branches(
            logits,
            valid,
            temperature=2.0,
            eos_token_id=2,
            generator=generator,
            greedy_proposals=True,
        )
        self.assertEqual(ids.tolist(), [[0, 2, 2]])
        self.assertEqual(mask.tolist(), [[True, True, False]])
        self.assertTrue(torch.equal(before, generator.get_state()))
        proposal.sum().backward()
        torch.testing.assert_close(logits.grad, torch.full_like(logits, 0.5))

    def test_eos_and_gradients(self):
        from specforge.algorithms.specopd.reference import sample_branches

        logits = torch.tensor(
            [[[0.0, 100.0], [100.0, 0.0], [100.0, 0.0]]], requires_grad=True
        )
        valid = torch.ones((1, 3), dtype=torch.bool)
        ids, mask, proposal = sample_branches(
            logits, valid, temperature=2.0, eos_token_id=1
        )
        self.assertEqual(ids.tolist(), [[1, 1, 1]])
        self.assertEqual(mask.tolist(), [[True, False, False]])
        self.assertFalse(ids.requires_grad)
        proposal.sum().backward()
        torch.testing.assert_close(logits.grad, torch.full_like(logits, 0.5))
        with self.assertRaises(ValueError):
            sample_branches(logits, valid, temperature=0.0, eos_token_id=1)

    def test_multiple_eos_tokens_truncate_each_branch(self):
        from specforge.algorithms.specopd.reference import sample_branches

        tokens = torch.tensor([[0, 2, 3], [1, 0, 3], [0, 3, 0]])
        logits = torch.nn.functional.one_hot(tokens, num_classes=4).float() * 100
        valid = torch.ones_like(tokens, dtype=torch.bool)
        sampled, mask, _ = sample_branches(
            logits, valid, temperature=1.0, eos_token_id=[1, 2], greedy_proposals=True
        )
        self.assertEqual(
            mask.tolist(),
            [[True, True, False], [True, False, False], [True, True, True]],
        )
        self.assertEqual(sampled.tolist(), [[0, 2, 1], [1, 1, 1], [0, 3, 0]])


def _loop_tv_oracle(draft, target, valid):
    """Independent per-branch expression; target is frozen by contract."""
    total = draft.sum() * 0
    count = 0
    for branch in range(draft.shape[0]):
        product = draft.new_tensor(1.0)
        for position in range(draft.shape[1]):
            if not bool(valid[branch, position]):
                break
            q = draft[branch, position].float().softmax(-1)
            p = target[branch, position].detach().float().softmax(-1)
            overlap = sum(torch.minimum(q[i], p[i]) for i in range(q.numel()))
            product = product * overlap
            total = total + (1 - product)
            count += 1
    return total, count


class SpecOPDIndependentOracleTest(unittest.TestCase):
    def test_loss_gradient_and_unequal_partitions(self):
        torch.manual_seed(41)
        for lengths in ((1,), (4, 2, 1), (0, 0)):
            draft = torch.randn(len(lengths), 4, 7, requires_grad=True)
            teacher = torch.randn_like(draft, requires_grad=True)
            valid = torch.arange(4)[None, :] < torch.tensor(lengths)[:, None]
            actual, count = e2e_tv_terms(draft, teacher, valid)
            expected, expected_count = _loop_tv_oracle(draft, teacher, valid)
            self.assertEqual(int(count), expected_count)
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
            actual_loss = actual / count.clamp_min(1)
            expected_loss = expected / max(expected_count, 1)
            actual_gradient = torch.autograd.grad(
                actual_loss, draft, retain_graph=True
            )[0]
            expected_gradient = torch.autograd.grad(
                expected_loss, draft, retain_graph=True
            )[0]
            torch.testing.assert_close(
                actual_gradient, expected_gradient, rtol=2e-6, atol=2e-7
            )
            self.assertIsNone(
                torch.autograd.grad(actual_loss, teacher, allow_unused=True)[0]
            )
            parts = [
                e2e_tv_terms(draft[i : i + 1], teacher[i : i + 1], valid[i : i + 1])
                for i in range(len(lengths))
            ]
            split_loss = sum(x[0] for x in parts) / sum(x[1] for x in parts).clamp_min(
                1
            )
            split_gradient = torch.autograd.grad(split_loss, draft)[0]
            torch.testing.assert_close(split_loss, actual_loss, rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(
                split_gradient, actual_gradient, rtol=2e-6, atol=2e-7
            )
        with self.assertRaisesRegex(ValueError, "contiguous"):
            e2e_tv_terms(
                torch.randn(1, 3, 4),
                torch.randn(1, 3, 4),
                torch.tensor([[True, False, True]]),
            )

    def test_sampling_seed_weights_temperature_and_eos_loss(self):
        from specforge.algorithms.specopd.reference import sample_branches

        logits = torch.tensor([0.2, -0.4, 0.7, -0.1]).repeat(64, 4, 1).requires_grad_()
        mask = torch.ones(64, 4, dtype=torch.bool)

        def draw(values, seed):
            return sample_branches(
                values,
                mask,
                temperature=1.7,
                eos_token_id=3,
                generator=torch.Generator().manual_seed(seed),
            )

        ids, valid, proposal = draw(logits, 123)
        same, _, _ = draw(logits, 123)
        changed_seed, _, _ = draw(logits, 124)
        shifted = logits.detach().clone()
        shifted[..., 0] += 4
        changed_weight, _, _ = draw(shifted, 123)
        self.assertTrue(torch.equal(ids, same))
        self.assertFalse(torch.equal(ids, changed_seed))
        self.assertFalse(torch.equal(ids, changed_weight))
        self.assertFalse(ids.requires_grad)
        torch.testing.assert_close(proposal, logits / 1.7)
        direct = torch.multinomial(
            (logits.detach() / 1.7).softmax(-1).reshape(-1, 4),
            1,
            generator=torch.Generator().manual_seed(123),
        ).reshape(mask.shape)
        eos_seen_before = direct.eq(3).cumsum(-1) - direct.eq(3).long()
        expected_valid = eos_seen_before.eq(0)
        self.assertTrue(torch.equal(valid, expected_valid))
        self.assertTrue(torch.equal(ids, direct.masked_fill(~expected_valid, 3)))
        target = (
            torch.tensor([1.0, -0.5, 0.5, -1.0])
            .expand_as(logits)
            .clone()
            .requires_grad_()
        )
        numerator, count = e2e_tv_terms(proposal, target, valid)
        (numerator / count).backward()
        self.assertIsNone(target.grad)
        self.assertTrue((logits.grad[~valid] == 0).all())
        self.assertTrue((~valid).any())
        self.assertGreater(logits.grad[valid].abs().sum().item(), 0)

    def test_tiny_qwen3_causal_prefix_alignment_and_isolation(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM

        torch.manual_seed(7)
        cfg = Qwen3Config(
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
        target = Qwen3ForCausalLM(cfg).eval().requires_grad_(False)
        prefixes = [torch.tensor([1, 4, 5]), torch.tensor([1, 4, 5])]
        branches = torch.tensor([[6, 7, 8, 9], [10, 11, 12, 13]])
        valid = torch.tensor([[True, True, True, True], [True, True, True, False]])
        actual = score_branches(target, prefixes, branches, valid)
        max_error = 0.0
        with torch.no_grad():
            for b in range(2):
                for i in range(int(valid[b].sum())):
                    seq = torch.cat((prefixes[b], branches[b, :i]))
                    expected = target(input_ids=seq[None]).logits[0, -1]
                    max_error = max(
                        max_error, (actual[b, i] - expected).abs().max().item()
                    )
                    torch.testing.assert_close(
                        actual[b, i], expected, rtol=1e-5, atol=1e-6
                    )
        changed = branches.clone()
        changed[0, 2:] = torch.tensor([14, 15])
        changed[1] = torch.tensor([16, 17, 18, 19])
        altered = score_branches(target, prefixes, changed, valid)
        torch.testing.assert_close(actual[0, :3], altered[0, :3], rtol=1e-5, atol=1e-6)
        predecessor = branches.clone()
        predecessor[0, 0] = 20
        sensitive = score_branches(target, prefixes, predecessor, valid)
        self.assertGreater((actual[0, 1] - sensitive[0, 1]).abs().max().item(), 1e-6)
        self.assertFalse(actual.requires_grad)
        self.assertTrue(all(p.grad is None for p in target.parameters()))
        self.assertLessEqual(max_error, 1e-6)


if __name__ == "__main__":
    unittest.main()
