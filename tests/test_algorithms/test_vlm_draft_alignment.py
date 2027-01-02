"""Vision placeholders supply context but never supervise draft predictions."""

import unittest
from dataclasses import asdict, replace
from unittest.mock import patch

import torch
from torch import nn

from specforge.algorithms.objectives import build_objective_model, objective_record
from specforge.config.draft.rope import MultiAxisRoPESpec
from specforge.modeling import build_draft_model
from tests.test_algorithms.test_objective_contracts import build_runtime
from tests.test_algorithms.test_objectives import capture_projections, training_batch

ARCHITECTURES = ("DFlashDraftModel", "DSparkDraftModel")


def run_blocks(runtime, batch):
    """Observe the actual block inputs and projection, including shifted labels."""
    with patch.object(
        runtime, "block_predictions", wraps=runtime.block_predictions
    ) as predictions:
        result = runtime(batch, step=0, total_steps=1, collect_detailed_metrics=False)
    return result, predictions.call_args.args[1]


class VisionSupervisionTest(unittest.TestCase):
    def test_vision_spans_keep_context_and_have_zero_logit_gradient(self):
        for architecture in ARCHITECTURES:
            with self.subTest(architecture=architecture):
                config, runtime = build_runtime(
                    architecture, loss={"execution": {"chunk_size": 0}}
                )
                batch = training_batch(config)
                original = batch["loss_mask"].clone()
                vision = torch.tensor([[1, 1, 0, 0, 1, 1, 0, 0, 0]], dtype=torch.bool)
                batch["vision_token_mask"] = vision
                outputs = capture_projections(runtime.draft_model)
                with patch.object(
                    runtime.draft_model, "forward", wraps=runtime.draft_model.forward
                ) as forward:
                    result, blocks = run_blocks(runtime, batch)
                self.assertEqual(blocks.anchors.tolist(), [[2, 6]])
                layout = blocks.layer_inputs[0].attention_layout.context_blocks
                self.assertTrue(layout.context_valid[vision].all())
                self.assertEqual(layout.context_lengths.tolist(), [[2, 6]])
                self.assertTrue(
                    torch.equal(forward.call_args.args[1], batch["hidden_states"])
                )
                self.assertTrue(torch.equal(original, batch["loss_mask"]))
                self.assertTrue(torch.equal(batch["input_ids"], torch.arange(9)[None]))

                start = config.spec_config.protocol.prediction_start
                weights = blocks.weights[0, :, start:]
                if architecture == "DSparkDraftModel":
                    # Labels start at anchor + 1. Supervision stops at the first gap.
                    self.assertEqual(weights[0].tolist(), [1, 0, 0, 0])
                else:
                    self.assertEqual(weights[0].tolist(), [1, 0, 0, 1, 1, 0, 0])
                self.assertEqual(result.denominator.item(), weights.sum().item())
                logits = outputs[0]["logits"]
                logits.retain_grad()
                result.loss.backward()
                self.assertTrue(
                    torch.equal(logits.grad.abs().sum(-1) > 0, weights.bool())
                )
                self.assertIsNone(batch["hidden_states"].grad)

    def test_expanded_ids_and_explicit_mask_agree_on_host_and_device(self):
        for architecture in ARCHITECTURES:
            for sampling in ("host", "device"):
                with self.subTest(architecture=architecture, sampling=sampling):
                    config, runtime = build_runtime(
                        architecture,
                        options={"vision_token_ids": [1001, 1002]},
                        anchor_sampling=sampling,
                        anchor_seed=7,
                    )
                    batch = training_batch(config)
                    # A server-side placeholder may be outside the draft vocabulary.
                    batch["input_ids"][0, 4:6] = torch.tensor([1001, 1002])
                    batch["vision_token_mask"] = batch["input_ids"] == 7
                    batch.update(runtime.host_inputs(batch, sample_ids=["a"], epoch=3))
                    if sampling == "device":
                        self.assertEqual(batch["anchor_capacity"].numel(), 1)
                    else:
                        self.assertEqual(batch["anchors"].tolist(), [[2]])
                    result, blocks = run_blocks(runtime, batch)
                    self.assertEqual(blocks.anchors.tolist(), [[2]])
                    self.assertTrue(torch.isfinite(result.loss))
                    result.loss.backward()
                    self.assertEqual(batch["input_ids"][0, 4:6].tolist(), [1001, 1002])

    def test_text_only_and_no_matching_ids_are_identical(self):
        for architecture in ARCHITECTURES:
            with self.subTest(architecture=architecture):
                config, runtime = build_runtime(architecture)
                batch = training_batch(config)
                original = capture_projections(runtime.draft_model)
                expected, reference = run_blocks(runtime, batch)
                _, opted_in = build_runtime(
                    architecture, options={"vision_token_ids": [42]}
                )
                projections = capture_projections(opted_in.draft_model)
                actual, blocks = run_blocks(opted_in, batch)
                self.assertTrue(
                    torch.equal(original[0]["logits"], projections[0]["logits"])
                )
                for field in ("weights", "anchors", "input_ids", "labels"):
                    self.assertTrue(
                        torch.equal(getattr(reference, field), getattr(blocks, field))
                    )
                self.assertTrue(
                    torch.equal(
                        reference.layer_inputs[0].position_ids,
                        blocks.layer_inputs[0].position_ids,
                    )
                )
                self.assertTrue(torch.equal(expected.loss, actual.loss))
                name = runtime.objective_name
                self.assertNotIn(
                    "vision_token_ids",
                    objective_record(name, asdict(runtime.objective)),
                )
                self.assertTrue(
                    objective_record(name, asdict(opted_in.objective))[
                        "vision_token_ids"
                    ]
                )

    def test_vision_only_row_is_inactive_in_a_mixed_batch(self):
        for architecture in ARCHITECTURES:
            with self.subTest(architecture=architecture):
                config, runtime = build_runtime(
                    architecture, options={"vision_token_ids": [1001]}
                )
                batch = {
                    name: torch.cat((value, value))
                    for name, value in training_batch(config).items()
                }
                batch["input_ids"][0].fill_(1001)
                result, blocks = run_blocks(runtime, batch)
                self.assertFalse(blocks.keep[0].any())
                self.assertFalse(blocks.weights[0].any())
                self.assertTrue(blocks.weights[1].any())
                self.assertTrue(torch.isfinite(result.loss))
                batch["input_ids"][1].fill_(1001)
                result, blocks = run_blocks(runtime, batch)
                self.assertEqual(result.denominator.item(), 0)
                self.assertEqual(result.loss.item(), 0)
                result.loss.backward()
                for p in runtime.parameters():
                    if p.grad is not None:
                        self.assertFalse(p.grad.count_nonzero())

    def test_invalid_vision_metadata_is_rejected(self):
        for invalid in (4, "45", [True], [1.5]):
            with (
                self.subTest(ids=invalid),
                self.assertRaisesRegex(ValueError, "vision_token_ids"),
            ):
                build_runtime("DFlashDraftModel", options={"vision_token_ids": invalid})
        config, runtime = build_runtime("DSparkDraftModel")
        batch = training_batch(config)
        with self.assertRaisesRegex(ValueError, "vision_token_mask"):
            run_blocks(runtime, {**batch, "vision_token_mask": batch["loss_mask"]})

    def test_invalid_shapes_fail_before_forward(self):
        config, runtime = build_runtime("DFlashDraftModel")
        batch = training_batch(config)
        batch["vision_token_mask"] = torch.zeros_like(
            batch["input_ids"], dtype=torch.bool
        )
        for field, shape in (
            ("loss_mask", (1, 8)),
            ("hidden_states", (1, 8, 64)),
            ("target_last_hidden_states", (2, 9, 32)),
            ("vision_token_mask", (1, 8)),
            ("inputs_embeds", (1, 8, 32)),
            ("position_ids", (8,)),
            ("position_ids", (1, 8)),
            ("position_ids", (2, 1, 9)),
            ("position_ids", (3, 1, 8)),
        ):
            with (
                self.subTest(field=field, shape=shape),
                patch.object(runtime.draft_model, "forward") as forward,
            ):
                with self.assertRaisesRegex(ValueError, field):
                    value = torch.zeros(
                        shape,
                        dtype=(
                            torch.bool if field == "vision_token_mask" else torch.long
                        ),
                    )
                    run_blocks(runtime, {**batch, field: value})
                forward.assert_not_called()


class VisionPositionTest(unittest.TestCase):
    def test_sharded_positions_keep_local_context_and_read_remote_slots(self):
        from specforge.algorithms.common.vlm_draft_alignment import block_position_ids

        full = torch.arange(3 * 2 * 8).reshape(3, 2, 8)
        local = full[..., 4:]
        slots = torch.tensor([[[1, 2, 3, 4]], [[5, 6, 7, 8]]])

        class Shards:
            size = 2

            def all_gather_sequence(self, tensor, *, dim):
                assert tensor is local and dim == -1
                return full

        got = block_position_ids(local, slots, sequence_parallel=Shards())
        self.assertTrue(torch.equal(got[..., :4], local))
        self.assertTrue(torch.equal(got[:, 0, 4:], full[:, 0, 1:5]))
        self.assertTrue(torch.equal(got[:, 1, 4:7], full[:, 1, 5:]))
        self.assertTrue(torch.equal(got[:, 1, -1], full[:, 1, -1] + 1))

    def test_rotary_coordinates_follow_input_slots_without_changing_attention(self):
        for architecture in ARCHITECTURES:
            config, _ = build_runtime(architecture)
            config = replace(
                config,
                rope_parameters=MultiAxisRoPESpec(
                    interleaved=False,
                    rope_theta=10000,
                    partial_rotary_factor=1.0,
                    mrope_section=(2, 1, 1),
                    mrope_interleaved=False,
                ),
            )
            runtime = build_objective_model(
                build_draft_model(config), target_head=nn.Linear(32, config.vocab_size)
            )
            batch = training_batch(config)
            batch["vision_token_mask"] = batch["input_ids"] < 2
            batch.update(
                anchors=torch.tensor([[2, 6]]),
                anchor_keep=torch.ones(1, 2, dtype=torch.bool),
            )
            text = torch.arange(9) + 20
            multi = torch.stack((text, text // 2, text + 3))[:, None]
            for pos in (text, text[None], multi):
                with self.subTest(architecture=architecture, rank=pos.ndim):
                    result, blocks = run_blocks(runtime, {**batch, "position_ids": pos})
                    self.assertTrue(torch.isfinite(result.loss))
                    entry = blocks.layer_inputs[0]
                    layout = entry.attention_layout
                    width = config.spec_config.protocol.num_model_slots
                    query = torch.cat(
                        (torch.arange(2, 2 + width), torch.arange(6, 6 + width))
                    )
                    self.assertTrue(torch.equal(layout.query_positions, query[None]))
                    self.assertTrue(
                        torch.equal(
                            layout.key_positions,
                            torch.cat((torch.arange(9), query))[None],
                        )
                    )
                    ctx = pos if pos.ndim > 1 else pos[None]
                    expected = torch.stack(
                        [
                            ctx[..., i] if i < 9 else ctx[..., -1] + i - 8
                            for i in query.tolist()
                        ],
                        -1,
                    )
                    self.assertTrue(
                        torch.equal(entry.position_ids, torch.cat((ctx, expected), -1))
                    )
