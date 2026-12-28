"""Proposal identity validation is independent of transport availability."""

import unittest
from dataclasses import replace

from specforge.algorithms.specopd.protocol import (
    ProposalBranch,
    ProposalRequest,
    proposal_digest,
)


class ProposalProtocolTest(unittest.TestCase):
    def setUp(self):
        self.branch = ProposalBranch(
            "seq", "branch", 2, (7, 8, 9), 3, (3, 4, 5), (2, 4, 5)
        )
        self.request = ProposalRequest(
            1,
            "req",
            "attempt",
            "target",
            "head",
            "policy",
            "seq",
            (1, 2, 3, 4),
            2,
            (self.branch,),
        )

    def test_valid_identity(self):
        self.request.validate()
        tree = self.request.build_tree()
        self.assertEqual(tree.input_ids.tolist(), [1, 2, 3, 4, 7, 8])
        self.assertEqual(tree.readout_indices.tolist(), [[2, 4, 5]])

    def test_invalid_branch_layout_is_rejected(self):
        bad = [
            replace(self.branch, anchor=1),
            replace(self.branch, sequence_id="other"),
            replace(self.branch, positions=(3, 5, 6)),
            replace(self.branch, readout=(2, 5, 4)),
            replace(self.branch, valid_length=4),
            replace(self.branch, tokens=(7, -1, 9)),
        ]
        for branch in bad:
            with self.subTest(branch=branch), self.assertRaises(ValueError):
                replace(self.request, branches=(branch,)).validate()
        with self.assertRaises(ValueError):
            replace(self.request, branches=(self.branch, self.branch)).validate()

    def test_digest_binds_attempt_and_policy(self):
        digest = proposal_digest(self.request)
        for field in (
            "request_id",
            "attempt_id",
            "policy_revision",
            "target_id",
            "head_id",
        ):
            self.assertNotEqual(
                proposal_digest(replace(self.request, **{field: "changed"})), digest
            )
