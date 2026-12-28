"""Cross-check the plugin's validated layout against the trainer contract."""

import dataclasses
import json
import os
import sys
import unittest
from contextlib import contextmanager
from types import SimpleNamespace

import torch

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(__file__), "..", "..", "plugins", "sglang-spec-capture"
    ),
)

from specforge_sglang_capture import _tree_forward_batch
from specforge_sglang_capture.capture import collect_capture_items
from specforge_sglang_capture.tree_attention import (
    attach_tree_layout,
    build_tree_layout,
    carry_tree_state,
    plan_tree_attention,
    tree_head_manifest,
    validate_tree_runtime,
)

from specforge.algorithms.specopd.protocol import (
    ProposalBranch,
    ProposalRequest,
    proposal_digest,
)
from specforge.algorithms.specopd.remote import RemoteSGLangTreeTarget

sys.path.pop(0)


class TreeLayoutTest(unittest.TestCase):
    def test_tp_head_manifest_excludes_padding_and_checks_coverage(self):
        from specforge.algorithms.specopd.remote import head_fingerprint

        weight = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        records = [
            {"start": 0, "end": 3, "sha256": head_fingerprint(weight[:3])},
            {"start": 3, "end": 5, "sha256": head_fingerprint(weight[3:])},
        ]
        group = SimpleNamespace(all_gather_object=lambda item: [records[0], item])
        parallel = SimpleNamespace(pp_size=1, tp_size=2, attn_tp_size=2, tp_group=group)
        head = SimpleNamespace(
            shard_indices=SimpleNamespace(
                org_vocab_start_index=3, org_vocab_end_index=5
            ),
            num_embeddings=5,
            org_vocab_size=5,
            weight=torch.cat((weight[3:], torch.zeros(1, 4))),
        )
        self.assertEqual(tree_head_manifest(head, parallel), records)
        records[0]["end"] = 2
        with self.assertRaisesRegex(RuntimeError, "cover vocabulary"):
            tree_head_manifest(head, parallel)

    def test_invalid_tree_is_reported_as_capture_error_without_changing_positions(self):
        req = SimpleNamespace(
            rid="bad",
            origin_input_ids=[10, 11],
            sampling_params=SimpleNamespace(
                custom_params={"spec_capture": json.dumps({"specopd_tree": {}})}
            ),
        )
        positions = torch.tensor([0, 1])
        result = SimpleNamespace(
            positions=positions,
            input_ids=torch.tensor([10, 11]),
            forward_mode=SimpleNamespace(is_extend=lambda: True),
            extend_prefix_lens_cpu=[0],
            extend_seq_lens_cpu=[2],
        )
        batch = SimpleNamespace(reqs=[req])
        self.assertIs(_tree_forward_batch(result, None, batch, None), result)
        self.assertIs(result.positions, positions)
        items, _ = collect_capture_items([req], [2], [0])
        self.assertIn("invalid SpecOPD tree", items[0].error)

    def test_runtime_requires_deterministic_nonoverlap_execution(self):
        scheduler = SimpleNamespace(enable_overlap=False)
        execution = SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=True)
        )
        validate_tree_runtime(scheduler, execution)
        scheduler.enable_overlap = True
        with self.assertRaisesRegex(RuntimeError, "overlap"):
            validate_tree_runtime(scheduler, execution)
        scheduler.enable_overlap = False
        execution.deterministic.enable_deterministic_inference = False
        with self.assertRaisesRegex(RuntimeError, "deterministic"):
            validate_tree_runtime(scheduler, execution)

    def test_capture_rows_are_projected_from_proposal_readouts(self):
        class Head(torch.nn.Linear):
            def bound_weight(self):
                return self.weight

        class Client:
            @contextmanager
            def capture_rows(self, rows, *, sample_ids, tree_proposals):
                self.rows, self.sample_ids, self.proposals = (
                    rows,
                    sample_ids,
                    tree_proposals,
                )
                yield [
                    {
                        "last_hidden_states": torch.arange(
                            8, dtype=torch.float32
                        ).reshape(1, 4, 2)
                    }
                ]

            def close(self):
                pass

        head = Head(2, 3, bias=False)
        client = Client()
        client.tree_target_id = "target"
        client.tree_head_weight = head.weight
        scorer = RemoteSGLangTreeTarget(client, head, target_id="target")
        request = ProposalRequest(
            1,
            "request",
            "attempt",
            "target",
            scorer.head_id,
            "step-1",
            "sample",
            (10, 11, 12),
            1,
            (ProposalBranch("sample", "a", 1, (15, 16), 2, (2, 3), (1, 3)),),
        )
        result = scorer.score_tree_hidden(request)
        expected = head(torch.tensor([[2.0, 3.0], [6.0, 7.0]]))
        torch.testing.assert_close(head(result[0]), expected)
        self.assertEqual(client.rows, [[10, 11, 12, 15]])
        self.assertEqual(client.sample_ids, ["request"])
        self.assertEqual(client.proposals, [request])

    def test_layout_and_digest_match_trainer(self):
        request = ProposalRequest(
            1,
            "request",
            "attempt",
            "target",
            "head",
            "step-1",
            "sample",
            (10, 11, 12, 13, 14),
            1,
            (
                ProposalBranch("sample", "a", 1, (15, 16, 17), 3, (2, 3, 4), (1, 5, 6)),
                ProposalBranch("sample", "b", 3, (18, 19), 2, (4, 5), (3, 7)),
                ProposalBranch("sample", "empty", 2, (20,), 0, (), ()),
            ),
        )
        expected = request.build_tree(include_visibility=True)
        encoded = json.loads(json.dumps(dataclasses.asdict(request)))
        positions, mask, digest = build_tree_layout(
            encoded, expected.input_ids.tolist()
        )
        torch.testing.assert_close(positions, expected.position_ids)
        torch.testing.assert_close(mask, expected.visibility)
        self.assertEqual(digest, proposal_digest(request))
        tensor_positions, tensor_mask, _ = build_tree_layout(
            encoded, expected.input_ids
        )
        torch.testing.assert_close(tensor_positions, positions)
        torch.testing.assert_close(tensor_mask, mask)

    def test_misaligned_input_and_branch_metadata_rejected(self):
        request = ProposalRequest(
            1,
            "request",
            "attempt",
            "target",
            "head",
            "step-1",
            "sample",
            (10, 11, 12),
            1,
            (ProposalBranch("sample", "a", 1, (15, 16), 2, (2, 3), (1, 3)),),
        )
        encoded = dataclasses.asdict(request)
        # JSON is the transport format; dataclasses.asdict preserves tuples.
        encoded = json.loads(json.dumps(encoded))
        with self.assertRaises(ValueError):
            build_tree_layout(encoded, [10, 11, 12, 99])
        encoded["branches"][0]["readout"] = [1, 2]
        with self.assertRaises(ValueError):
            build_tree_layout(encoded, [10, 11, 12, 15])

    def test_paged_planning_forwards_mask_and_restores_backend(self):
        seen = []
        updater = SimpleNamespace(
            call_begin_forward=lambda **kwargs: seen.append(kwargs)
        )
        backend = type("FlashInferAttnBackend", (), {})()
        backend.indices_updater_prefill = updater
        backend.num_wrappers = 1
        backend.prefill_uses_dequant_workspace = False
        backend.use_paged = False
        mask = torch.tensor([[True, False], [True, True]])
        batch = SimpleNamespace(_specopd_tree_mask=mask)
        original_begin = updater.call_begin_forward

        def plan(current, _batch):
            self.assertTrue(current.use_paged)
            current.indices_updater_prefill.call_begin_forward()
            raise RuntimeError("planning failed")

        with self.assertRaisesRegex(RuntimeError, "planning failed"):
            plan_tree_attention(plan, backend, batch)
        torch.testing.assert_close(
            seen[0]["cross_attention_custom_mask"], mask.flatten()
        )
        self.assertFalse(backend.use_paged)
        self.assertIs(updater.call_begin_forward, original_begin)

    def test_mixed_batch_has_isolated_masks_and_positions(self):
        request = ProposalRequest(
            1,
            "request",
            "attempt",
            "target",
            "head",
            "step-1",
            "sample",
            (10, 11, 12),
            1,
            (ProposalBranch("sample", "a", 1, (15, 16), 2, (2, 3), (1, 3)),),
        )
        proposal = json.loads(json.dumps(dataclasses.asdict(request)))
        req = SimpleNamespace(
            rid="tree",
            origin_input_ids=[10, 11, 12, 15],
            sampling_params=SimpleNamespace(
                custom_params={"spec_capture": json.dumps({"specopd_tree": proposal})}
            ),
        )
        ordinary = SimpleNamespace(
            rid="ordinary",
            origin_input_ids=[21, 22],
            sampling_params=SimpleNamespace(custom_params=None),
        )
        batch = SimpleNamespace(
            input_ids=torch.tensor([10, 11, 12, 15, 21, 22]),
            forward_mode=SimpleNamespace(is_extend=lambda: True),
            extend_prefix_lens_cpu=[0, 0],
            extend_seq_lens_cpu=[4, 2],
        )
        attach_tree_layout(batch, SimpleNamespace(reqs=[req, ordinary]))
        torch.testing.assert_close(batch.positions, torch.tensor([0, 1, 2, 2, 0, 1]))
        expected_tree = request.build_tree(include_visibility=True).visibility.flatten()
        expected_regular = torch.ones((2, 2), dtype=torch.bool).tril().flatten()
        torch.testing.assert_close(
            batch._specopd_tree_mask, torch.cat((expected_tree, expected_regular))
        )
        self.assertEqual(
            batch._specopd_tree_digests, {"tree": proposal_digest(request)}
        )
        copied = carry_tree_state(SimpleNamespace(), batch)
        updater = SimpleNamespace(call_begin_forward=lambda **kwargs: None)
        backend = type("FlashInferAttnBackend", (), {})()
        backend.indices_updater_prefill = updater
        backend.num_wrappers = 1
        backend.prefill_uses_dequant_workspace = False
        backend.use_paged = False
        plan_tree_attention(
            lambda current, _: current.indices_updater_prefill.call_begin_forward(),
            backend,
            copied,
        )
        self.assertEqual(
            batch._specopd_tree_state["applied"], batch._specopd_tree_digests
        )


if __name__ == "__main__":
    unittest.main()
