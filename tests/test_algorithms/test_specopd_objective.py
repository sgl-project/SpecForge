"""Check the complete draft update against independently replayed causal histories."""

import copy
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from specforge.algorithms.specopd.objective import DFlashSpecOPD
from specforge.algorithms.specopd.target import Qwen3TreeTarget
from specforge.modeling import build_draft_model
from tests.test_config.draft_fixtures import draft_config


class IndependentTarget(Qwen3TreeTarget):
    @torch.no_grad()
    def score_tree_hidden(self, request):
        rows = []
        for branch in request.branches:
            prefix = request.trunk[: branch.anchor + 1]
            tokens = prefix + branch.tokens[: branch.valid_length - 1]
            output = self.decoder(input_ids=torch.tensor([tokens]), use_cache=False)
            states = output.last_hidden_state[0, len(prefix) - 1 :]
            rows.append(
                torch.nn.functional.pad(
                    states, (0, 0, 0, len(branch.tokens) - len(states))
                )
            )
        return torch.stack(rows)


def setup_model(backend="eager"):
    torch.manual_seed(21)
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    config._attn_implementation = backend
    target = Qwen3ForCausalLM(config)
    draft = build_draft_model(
        draft_config(target_bindings=(), target_logit_transform=None)
    )
    ids = torch.arange(48)[None, :].repeat(2, 1)
    padding = ids < torch.tensor([[48], [13]])
    batch = {
        "input_ids": ids,
        "attention_mask": padding,
        "loss_mask": padding & (ids >= 3),
        "hidden_states": torch.randn(2, 48, 64, requires_grad=True),
    }
    return draft, target, batch


class SpecOPDObjectiveTest(unittest.TestCase):
    def test_packed_step_matches_causal_replay_eager(self):
        self._check_packed_step("eager")

    def test_packed_step_matches_causal_replay_sdpa(self):
        self._check_packed_step("sdpa")

    def _check_packed_step(self, backend):
        draft, target, batch = setup_model(backend)
        options = {"num_anchors": 64, "temperature": 1.3, "eos_token_id": [62, 63]}
        baseline = DFlashSpecOPD(
            copy.deepcopy(draft), IndependentTarget(copy.deepcopy(target)), **options
        )
        candidate = DFlashSpecOPD(
            draft, Qwen3TreeTarget(target, max_packed_tokens=58), **options
        )

        def step(model):
            torch.manual_seed(12)
            result = model.train()(batch, sample_ids=["a", "b"], step=2)
            result.loss.backward()
            return result

        expected, actual = step(baseline), step(candidate)
        torch.testing.assert_close(actual.denominator, expected.denominator)
        torch.testing.assert_close(actual.loss, expected.loss)
        for a, b in zip(
            baseline.draft_model.parameters(), draft.parameters(), strict=True
        ):
            torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-4)
        self.assertIsNone(batch["hidden_states"].grad)
        self.assertTrue(all(p.grad is None for p in target.parameters()))
        before = draft.lm_head.weight.detach().clone()
        torch.optim.SGD(draft.parameters(), lr=0.1).step()
        self.assertFalse(torch.equal(before, draft.lm_head.weight))

    def test_empty_batch_and_invalid_padding(self):
        draft, target, batch = setup_model()
        model = DFlashSpecOPD(
            draft,
            Qwen3TreeTarget(target),
            num_anchors=1,
            temperature=1,
            eos_token_id=63,
        )
        batch["loss_mask"].zero_()
        result = model(batch, sample_ids=["a", "b"], step=0)
        result.loss.backward()
        self.assertEqual(result.loss.item(), 0)
        self.assertEqual(result.denominator.item(), 0)
        self.assertIsNotNone(draft.lm_head.weight.grad)
        batch["attention_mask"][0, 2] = False
        with self.assertRaisesRegex(ValueError, "right-padded"):
            model(batch, sample_ids=["a", "b"], step=0)

    def test_reject_oversize_before_decoder(self):
        draft, target, batch = setup_model()
        model = DFlashSpecOPD(
            draft,
            Qwen3TreeTarget(target, max_packed_tokens=47),
            num_anchors=4,
            temperature=1,
            eos_token_id=63,
        )
        with self.assertRaisesRegex(ValueError, "packed-token limit"):
            model(batch, sample_ids=["a", "b"], step=0)

    def test_teacher_mask_and_duplicate_sample_guards(self):
        draft, target, batch = setup_model()
        target.config._attn_implementation = "flash_attention_2"
        with self.assertRaisesRegex(ValueError, "tree masks"):
            Qwen3TreeTarget(target)
        target.config._attn_implementation = "eager"
        model = DFlashSpecOPD(
            draft,
            Qwen3TreeTarget(target),
            num_anchors=2,
            temperature=1,
            eos_token_id=63,
        )
        with self.assertRaisesRegex(ValueError, "distinct"):
            model(batch, sample_ids=["a", "a"], step=0)
