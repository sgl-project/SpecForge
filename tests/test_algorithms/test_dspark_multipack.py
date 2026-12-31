"""Shared DSpark anchors and document-local execution against independent forwards."""

import copy
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
from torch import nn

from specforge.algorithms.objectives import build_objective_model
from specforge.algorithms.objectives.inputs import (
    host_anchor_inputs,
    prepare_anchor_capacity,
    prepare_blocks,
)
from specforge.modeling import build_draft_model
from specforge.modeling.draft.layers.attention.masks import ContextBlocks
from specforge.training.canonical_data import pack
from tests.test_algorithms.test_objectives import dspark_config, training_batch

KEYS = ("input_ids", "hidden_states", "target_last_hidden_states", "loss_mask")


def runtime(cap=7, window=None, slots=4):
    torch.manual_seed(3)
    config = dspark_config(kind="vanilla")
    config = replace(
        config,
        spec_config=replace(
            config.spec_config,
            context_window=window,
            block=replace(config.spec_config.block, block_size=slots),
        ),
    )
    return build_objective_model(
        build_draft_model(config, backend="sdpa"),
        attention_backend="sdpa",
        options={"num_anchors": cap, "loss_decay_gamma": 6.0},
        target_head=nn.Linear(config.hidden_size, config.vocab_size, bias=False),
        anchor_sampling="host",
        anchor_seed=17,
    )


def documents(config):
    samples = []
    for i, mask in enumerate(
        ([1, 1, 1, 0, 1, 1, 1], [1, 0, 1], [1, 1, 1, 1, 1, 1, 1, 1])
    ):
        sample = training_batch(config)
        sample = {k: sample[k][:, : len(mask)].detach().clone() for k in KEYS}
        sample["input_ids"] += 10 * i
        sample["loss_mask"] = torch.tensor([mask])
        samples.append(sample)
    return samples


def packed(model, samples):
    batch = pack(samples, keys=KEYS)
    batch.update(
        model.host_inputs(
            batch, sample_ids=[str(i) for i in range(len(samples))], epoch=2
        )
    )
    return batch


def separate(samples, batch):
    start = 0
    for sample in samples:
        end = start + sample["input_ids"].shape[1]
        anchors = batch["anchors"][0]
        local = anchors[(anchors >= start) & (anchors < end)][None] - start
        if local.numel():
            yield dict(
                sample,
                anchors=local,
                anchor_keep=torch.ones_like(local, dtype=torch.bool),
            )
        start = end


class SharedAnchorTest(unittest.TestCase):
    def test_boundaries_and_holes(self):
        model = runtime(cap=832)
        config = model.draft_model.config.draft
        samples = documents(config)
        batch = packed(model, samples)
        self.assertEqual(
            prepare_anchor_capacity(batch, config)["anchor_capacity"].numel(), 11
        )
        self.assertEqual(
            batch["anchors"].tolist(), [[0, 1, 4, 5, 10, 11, 12, 13, 14, 15, 16]]
        )
        self.assertEqual(batch["document_blocks"].tolist(), [[7, 4], [3, 0], [8, 7]])
        blocks = prepare_blocks(config, batch, prefix=True, shared_anchors=True)
        self.assertEqual(blocks.weights[0, 0].tolist(), [1, 1, 0, 0])
        self.assertEqual(blocks.weights[0, 3].tolist(), [1, 0, 0, 0])
        self.assertEqual(blocks.labels[0, 3].tolist(), [6] * 4)
        self.assertEqual(blocks.predecessors[0, 3].tolist(), [5] * 4)
        self.assertEqual(blocks.label_positions[0, 3].tolist(), [6] * 4)
        self.assertEqual(
            blocks.layer_inputs[0].position_ids[0, 18 + 16 : 18 + 20].tolist(),
            [0, 1, 2, 3],
        )
        with self.assertRaisesRegex(ValueError, "host-drawn"):
            prepare_blocks(config, pack(samples, keys=KEYS), shared_anchors=True)
        with self.assertRaisesRegex(ValueError, "no eligible"):
            packed(model, [samples[1]])

    def test_uniform_over_candidates_and_replay(self):
        model = runtime(cap=2)
        samples = documents(model.draft_model.config.draft)
        batch = pack(samples, keys=KEYS)

        def draw(epoch, ids=("a", "b", "c")):
            return host_anchor_inputs(
                batch, num_anchors=2, seed=9, sample_ids=ids, epoch=epoch
            )["anchors"][0]

        counts = torch.zeros(18)
        for epoch in range(1200):
            a = draw(epoch)
            self.assertLess(a[0], a[1])
            counts[a] += 1
        eligible = [0, 1, 4, 5, 10, 11, 12, 13, 14, 15, 16]
        self.assertEqual(counts.nonzero().flatten().tolist(), eligible)
        torch.testing.assert_close(
            counts[eligible] / 1200, torch.full((11,), 2 / 11), rtol=0, atol=0.065
        )
        torch.testing.assert_close(draw(1), draw(1))
        self.assertFalse(torch.equal(draw(1), draw(1, ("a", "b", "z"))))
        with self.assertRaisesRegex(ValueError, "one sample id"):
            draw(0, ("one",))

    def test_zero_draw_with_valid_candidates(self):
        model = runtime(cap=1)
        samples = documents(model.draft_model.config.draft)[::2]
        batch = packed(model, samples)
        self.assertEqual(sorted(batch["document_blocks"][:, 1].tolist()), [0, 1])
        self.assertEqual(batch["pack_coverage"].tolist(), [1, 2, 1, 2])
        result = model(batch, step=0, total_steps=1)
        expected = model(next(separate(samples, batch)), step=0, total_steps=1)
        torch.testing.assert_close(result.loss, expected.loss)
        model.anchor_sampling = "device"
        with self.assertRaisesRegex(ValueError, "host"):
            model(batch, step=0, total_steps=1)

    def test_independent_forwards(self):
        for window, slots in ((None, 4), (2, 16)):
            with self.subTest(window=window, slots=slots):
                model = runtime(window=window, slots=slots)
                ref = copy.deepcopy(model)
                samples = documents(model.draft_model.config.draft)
                batch = packed(model, samples)
                seen = []
                visible = ContextBlocks.compute_visibility

                def record(blocks):
                    seen.append(blocks.num_context_rows)
                    return visible(blocks)

                with patch.object(ContextBlocks, "compute_visibility", record):
                    actual = model(batch, step=0, total_steps=1)
                self.assertEqual(seen, [7, 8])
                expected = [
                    ref(b, step=0, total_steps=1) for b in separate(samples, batch)
                ]

                def close(x, y):
                    return torch.testing.assert_close(x, y, rtol=2e-4, atol=2e-5)

                numerator = sum(r.numerator for r in expected)
                denominator = sum(r.denominator for r in expected)
                close(actual.numerator, numerator)
                close(actual.denominator, denominator)
                self.assertEqual(actual.ratios.pop("pack/document_coverage"), (2, 3))
                self.assertEqual(actual.ratios.pop("pack/short_coverage"), (2, 3))
                self.assertEqual(actual.ratios.keys(), expected[0].ratios.keys())
                for name, pair in actual.ratios.items():
                    for i, value in enumerate(pair):
                        close(value, sum(r.ratios[name][i] for r in expected))
                pred = model.objective(
                    model, batch, collect_detailed_metrics=False
                ).predictions[0]
                refs = [
                    ref.objective(ref, b, collect_detailed_metrics=False).predictions[0]
                    for b in separate(samples, batch)
                ]
                valid = pred.mask.bool()
                outputs = pred.project()
                separate_outputs = [p.project() for p in refs]
                for key in ("logits", "confidence_scores"):
                    close(
                        outputs[key][valid],
                        torch.cat([p[key] for p in separate_outputs])[valid],
                    )
                close(
                    pred.teacher.logits()[valid],
                    torch.cat([p.teacher.logits() for p in refs])[valid],
                )
                actual.loss.backward()
                (numerator / denominator).backward()
                for a, b in zip(model.parameters(), ref.parameters(), strict=True):
                    close(a.grad, b.grad)
                for m in (model, ref):
                    torch.optim.AdamW(m.parameters(), lr=1e-5).step()
                for a, b in zip(model.parameters(), ref.parameters(), strict=True):
                    close(a, b)

    def test_neighbor_perturbation(self):
        model = runtime(cap=832)
        samples = documents(model.draft_model.config.draft)

        def inspect(batch, span):
            pred = model.objective(
                model, batch, collect_detailed_metrics=False
            ).predictions[0]
            local = pred.select(span)
            output = local.project()
            scores = output["logits"]
            confidence = output["confidence_scores"]
            teacher = local.teacher.logits()
            loss = (
                (scores - teacher).square().sum(-1) + confidence.square()
            ) * local.mask
            grads = torch.autograd.grad(
                loss.sum(), tuple(model.draft_model.fusion.parameters())
            )
            return scores, confidence, teacher, grads

        for span, neighbor in (
            (slice(0, 4), slice(7, None)),
            (slice(4, None), slice(None, 10)),
        ):
            batch = packed(model, samples)
            before = inspect(batch, span)
            for k in KEYS:
                if k != "loss_mask":
                    batch[k][:, neighbor] = 0
            torch.testing.assert_close(before, inspect(batch, span), rtol=0, atol=0)
