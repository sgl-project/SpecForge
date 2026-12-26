"""Offline DSpark pack isolation, fixed-anchor equivalence and shared sampling."""

import unittest

import numpy as np
import torch
from torch import nn

from specforge.algorithms.objectives import build_objective_model
from specforge.algorithms.objectives.inputs import (
    host_anchor_inputs,
    prepare_anchor_capacity,
    prepare_blocks,
    sample_seed,
)
from specforge.modeling import build_draft_model
from specforge.training.canonical_data import pack
from tests.test_algorithms.test_varlen import KEYS, gradients
from tests.test_modeling.test_canonical_dspark import model_config
from tests.test_modeling.test_mtp_conditioning import _with_mtp


def document(length, seed):
    generator = torch.Generator().manual_seed(seed)
    return {
        "input_ids": torch.randint(64, (1, length), generator=generator),
        "loss_mask": torch.ones(1, length),
        "hidden_states": torch.randn(1, length, 64, generator=generator),
        "target_last_hidden_states": torch.randn(1, length, 32, generator=generator),
    }


def fixed(batch, *anchors):
    return dict(
        batch,
        anchors=torch.tensor([anchors]),
        anchor_keep=torch.ones(1, len(anchors), dtype=torch.bool),
    )


def make_runtime(backend="eager", *, weighting=None):
    torch.manual_seed(17)
    model = build_draft_model(model_config(), backend=backend)
    return build_objective_model(
        model,
        options={"num_anchors": 4},
        weighting=weighting,
        target_head=nn.Linear(32, 64, bias=False),
        loss={"execution": {"chunk_size": 2}},
    )


@torch.no_grad()
def outputs(runtime, batch):
    (p,) = runtime.objective(runtime, batch).predictions
    return {
        "hidden": p.hidden,
        "labels": p.labels,
        "mask": p.mask,
        "predecessors": p.projection_inputs["predecessor_ids"],
        "teacher": p.teacher.values,
        **p.project(),
    }


class DSparkPackingTest(unittest.TestCase):
    def setUp(self):
        self.a, self.b = document(7, 1), document(8, 2)
        # An interior gap, and supervision on both sides of the boundary.
        self.a["loss_mask"][0, 3] = 0
        self.row = fixed(pack([self.a, self.b], keys=KEYS), 1, 5, 7, 11)

    def test_fixed_anchors_match_separate_outputs_loss_and_gradients(self):
        separate = (fixed(self.a, 1, 5), fixed(self.b, 0, 4))
        for backend in ("eager", "sdpa"):
            with self.subTest(backend=backend):
                runtime = make_runtime(backend)
                expected = [outputs(runtime, doc) for doc in separate]
                actual = outputs(runtime, self.row)
                for key, value in actual.items():
                    torch.testing.assert_close(
                        value, torch.cat([out[key] for out in expected]), msg=key
                    )

                # The two documents contribute 2 and 7 supervised slots.
                # Pool their numerators and denominators before normalization.
                parts = [runtime(doc, step=0, total_steps=1) for doc in separate]
                self.assertEqual([p.denominator.item() for p in parts], [2, 7])
                loss = sum(p.numerator for p in parts) / 9
                loss.backward()
                reference = gradients(runtime)
                runtime.zero_grad(set_to_none=True)
                result = runtime(self.row, step=0, total_steps=1)
                self.assertEqual(result.denominator.item(), 9)
                self.assertEqual(result.sums["dspark/supervised_slots"].item(), 9)
                torch.testing.assert_close(result.loss, loss)
                result.loss.backward()
                self.assertTrue(reference)
                torch.testing.assert_close(gradients(runtime), reference)

    def test_chain_weighting_counts_documents_with_a_kept_anchor(self):
        # Three documents with 1, 0 and 2 selected anchors respectively.
        runtime = make_runtime(weighting={"kind": "dpace"})
        docs = (fixed(self.a, 1), fixed(self.b, 0, 4))
        separate = [runtime(doc, step=0, total_steps=1) for doc in docs]
        row = pack([self.a, document(3, 10), self.b], keys=KEYS)
        result = runtime(fixed(row, 1, 10, 14), step=0, total_steps=1)
        self.assertEqual(result.denominator.item(), 2)
        torch.testing.assert_close(result.loss, sum(p.loss for p in separate) / 2)

    def test_changing_either_document_cannot_affect_its_neighbor(self):
        runtime = make_runtime()
        original = outputs(runtime, self.row)
        for changed in (0, 1):
            with self.subTest(changed=changed):
                docs = [self.a, self.b]
                other = document((7, 8)[changed], 53)
                other["loss_mask"] = docs[changed]["loss_mask"]
                docs[changed] = other
                variant = outputs(runtime, fixed(pack(docs, keys=KEYS), 1, 5, 7, 11))
                own = slice(2 * changed, 2 * changed + 2)
                neighbor = slice(2, 4) if changed == 0 else slice(0, 2)
                self.assertFalse(
                    torch.equal(variant["logits"][own], original["logits"][own])
                )
                for key, value in original.items():
                    torch.testing.assert_close(
                        variant[key][neighbor], value[neighbor], rtol=0, atol=0, msg=key
                    )

    def test_rope_and_dense_and_flex_masks_restart_in_each_document(self):
        blocks = prepare_blocks(model_config(), self.row, prefix=True, context_window=2)
        entry = blocks.layer_inputs[0]
        positions = [*range(7), *range(8)]
        for anchor in (1, 5, 0, 4):
            positions.extend(range(anchor, anchor + 4))
        torch.testing.assert_close(entry.position_ids, torch.tensor([positions]))
        layout = entry.attention_layout
        context = layout.context_blocks
        expected = torch.zeros(16, 31, dtype=torch.bool)
        for block, keys in enumerate(([0], [3, 4], [], [9, 10])):
            start = 4 * block
            expected[start : start + 4, keys] = True
            expected[start : start + 4, 15 + start : 19 + start] = True
        torch.testing.assert_close(context.compute_visibility()[0, 0], expected)
        zero = torch.tensor(0)
        q = torch.arange(16)[:, None]
        k = torch.arange(31)
        torch.testing.assert_close(context(zero, zero, q, k), expected)
        mask = context.context_only_mask_mod(
            query_positions=layout.query_positions,
            key_positions=layout.key_positions,
            sliding_window=None,
        )
        torch.testing.assert_close(mask(zero, zero, q, k[:15]), expected[:, :15])

    def test_invalid_layouts_and_anchor_at_document_end(self):
        config = model_config()
        with self.assertRaisesRegex(ValueError, "empty feature batch"):
            pack([], keys=KEYS)
        with self.assertRaisesRegex(ValueError, "document"):
            prepare_blocks(config, self.row | {"lengths": torch.tensor([3, 4, 8])})
        with self.assertRaisesRegex(ValueError, "sample"):
            host_anchor_inputs(
                self.row, num_anchors=2, seed=42, sample_ids=("a",), epoch=0
            )
        # A stale draw at 6 cannot use the first token of B to form a pair.
        blocks = prepare_blocks(config, fixed(self.row, 5, 6, 7), prefix=True)
        self.assertEqual(blocks.keep.tolist(), [[True, False, True]])
        self.assertEqual(blocks.weights.sum(-1).tolist(), [[1, 0, 4]])

    def test_shared_budget_draws_from_eligible_positions_without_replacement(self):
        # Three eligible positions in A, seven in B. A document can get none.
        row = pack([document(4, 3), document(1, 4), self.b], keys=KEYS)
        config = model_config()
        capacity = prepare_anchor_capacity(row, config)
        self.assertEqual(capacity["anchor_capacity"].numel(), 10)
        slots = {0: 3, 1: 2, 2: 1, 5: 4, 6: 4, 7: 4, 8: 4, 9: 3, 10: 2, 11: 1}
        counts = dict.fromkeys(slots, 0)
        for epoch in range(256):
            draw = host_anchor_inputs(
                row | capacity,
                num_anchors=2,
                seed=42,
                sample_ids=("a", "short", "b"),
                epoch=epoch,
            )
            blocks = prepare_blocks(config, row | draw, num_anchors=2, prefix=True)
            self.assertTrue(blocks.keep.all())
            anchors = blocks.anchors[0].tolist()
            self.assertEqual(len(set(anchors)), 2)
            # Independently rank the per-document random scores, excluding
            # each document's final position and the singleton entirely.
            scores = [
                np.random.Generator(
                    np.random.PCG64(sample_seed(42, name, epoch))
                ).random(n)
                for name, n in (("a", 3), ("b", 7))
            ]
            best = np.concatenate(scores).argsort()[:2]
            self.assertEqual(anchors, sorted(list(slots)[i] for i in best))
            self.assertEqual(
                blocks.weights.sum(-1).tolist(), [[slots[a] for a in anchors]]
            )
            for anchor in anchors:
                counts[anchor] += 1
        # Sampling per eligible position gives 512 / 10 draws per position.
        # A per-document quota would give each position in A about 85.
        for count in counts.values():
            self.assertLess(abs(count - 51.2), 21)
        # Device sampling uses the same candidate set and shared cap.
        torch.manual_seed(5)
        device = prepare_blocks(config, row | capacity, prefix=True, num_anchors=2)
        self.assertEqual(device.keep.tolist(), [[True, True]])
        self.assertEqual(len(set(device.anchors[0].tolist()) & slots.keys()), 2)
        all_anchors = prepare_blocks(config, row | capacity, prefix=True)
        self.assertEqual(all_anchors.anchors.tolist(), [list(slots)])
        self.assertEqual(all_anchors.weights.sum().item(), sum(slots.values()))

    def test_zero_anchors_and_singletons_have_no_loss_or_gradient(self):
        runtime = make_runtime()
        short = document(1, 7)
        empty = document(6, 8)
        empty["loss_mask"].zero_()
        for docs in ([short], [short, short], [empty, short]):
            with self.subTest(lengths=[d["input_ids"].numel() for d in docs]):
                row = pack(docs, keys=KEYS)
                blocks = prepare_blocks(model_config(), row, prefix=True)
                self.assertEqual(blocks.keep.tolist(), [[False]])
                self.assertEqual(blocks.weights.count_nonzero().item(), 0)
                runtime.zero_grad(set_to_none=True)
                result = runtime(row, step=0, total_steps=1)
                self.assertEqual(result.denominator.item(), 0)
                self.assertEqual(result.loss.item(), 0)
                result.loss.backward()
                for name, param in runtime.draft_model.named_parameters():
                    if param.requires_grad:
                        self.assertIsNotNone(param.grad, name)
                        self.assertEqual(param.grad.count_nonzero().item(), 0, name)

    def test_mtp_requires_a_local_predecessor_and_three_tokens(self):
        row = pack([document(5, 4), document(1, 5), document(4, 6)], keys=KEYS)
        row["mtp_hidden_states"] = torch.randn(1, 10, 48)
        for drop_anchor in (False, True):
            with self.subTest(drop_anchor=drop_anchor):
                config = _with_mtp(model_config(), drop_anchor=drop_anchor)
                blocks = prepare_blocks(config, row, prefix=True)
                self.assertEqual(blocks.anchors.tolist(), [[1, 2, 7]])
                torch.testing.assert_close(
                    blocks.mtp_features, row["mtp_hidden_states"][:, [1, 2, 7]]
                )
                self.assertEqual(blocks.weights.sum(-1).tolist(), [[2, 1, 1]])


if __name__ == "__main__":
    unittest.main()
