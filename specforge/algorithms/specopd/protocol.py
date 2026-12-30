"""Versioned tree requests shared by local and remote full-attention scorers."""

import hashlib
import json
from dataclasses import asdict, dataclass

TREE_PROTOCOL_VERSION = 1


@dataclass(frozen=True)
class ProposalBranch:
    sequence_id: str
    branch_id: str
    anchor: int
    tokens: tuple[int, ...]
    valid_length: int
    positions: tuple[int, ...]
    readout: tuple[int, ...]


@dataclass(frozen=True)
class ProposalRequest:
    version: int
    request_id: str
    attempt_id: str
    target_id: str
    head_id: str
    policy_revision: str
    sequence_id: str
    trunk: tuple[int, ...]
    response_start: int
    branches: tuple[ProposalBranch, ...]

    def validate(self):
        if type(self.version) is not int or self.version != TREE_PROTOCOL_VERSION:
            raise ValueError("unsupported proposal protocol version")
        for value in (
            self.request_id,
            self.attempt_id,
            self.target_id,
            self.head_id,
            self.policy_revision,
            self.sequence_id,
        ):
            if not isinstance(value, str) or not value:
                raise ValueError("proposal identities must be nonempty strings")
        if (
            not isinstance(self.trunk, tuple)
            or not self.trunk
            or any(type(x) is not int or x < 0 for x in self.trunk)
        ):
            raise ValueError("trunk must contain nonnegative integer token IDs")
        if type(self.response_start) is not int or not 0 <= self.response_start < len(
            self.trunk
        ):
            raise ValueError("invalid response start")
        if not isinstance(self.branches, tuple):
            raise TypeError("branches must be immutable")
        seen = set()
        next_row = len(self.trunk)
        for branch in self.branches:
            if not isinstance(branch, ProposalBranch):
                raise TypeError("invalid branch")
            if (
                branch.sequence_id != self.sequence_id
                or not isinstance(branch.branch_id, str)
                or not branch.branch_id
                or branch.branch_id in seen
            ):
                raise ValueError("branch sequence or identity mismatch")
            seen.add(branch.branch_id)
            if type(
                branch.anchor
            ) is not int or not self.response_start <= branch.anchor < len(self.trunk):
                raise ValueError("anchor outside response")
            if not isinstance(branch.tokens, tuple) or any(
                type(x) is not int or x < 0 for x in branch.tokens
            ):
                raise ValueError("invalid sampled tokens")
            if type(
                branch.valid_length
            ) is not int or not 0 <= branch.valid_length <= len(branch.tokens):
                raise ValueError("invalid branch length")
            n = branch.valid_length
            if (
                not isinstance(branch.positions, tuple)
                or any(type(x) is not int for x in branch.positions)
                or branch.positions
                != tuple(range(branch.anchor + 1, branch.anchor + n + 1))
            ):
                raise ValueError("invalid semantic positions")
            expected = (
                (branch.anchor,) + tuple(range(next_row, next_row + n - 1)) if n else ()
            )
            if (
                not isinstance(branch.readout, tuple)
                or any(type(x) is not int for x in branch.readout)
                or branch.readout != expected
            ):
                raise ValueError("invalid branch readout")
            next_row += max(0, n - 1)
        return self

    def build_tree(self, *, device=None, include_visibility=False):
        """Build a compact layout from this validated record, without scoring."""
        import torch

        from specforge.algorithms.specopd.tree import build_proposal_tree

        self.validate()
        width = max((len(branch.tokens) for branch in self.branches), default=0)
        tokens = torch.zeros(
            (len(self.branches), width), dtype=torch.long, device=device
        )
        valid = torch.zeros_like(tokens, dtype=torch.bool)
        for index, branch in enumerate(self.branches):
            if branch.tokens:
                tokens[index, : len(branch.tokens)] = torch.tensor(
                    branch.tokens, device=device
                )
            valid[index, : branch.valid_length] = True
        tree = build_proposal_tree(
            torch.tensor(self.trunk, dtype=torch.long, device=device),
            torch.tensor(
                [b.anchor for b in self.branches], dtype=torch.long, device=device
            ),
            tokens,
            valid,
            include_visibility=include_visibility,
        )
        for index, branch in enumerate(self.branches):
            if (
                tuple(tree.readout_indices[index, : branch.valid_length].tolist())
                != branch.readout
            ):
                raise ValueError("tree layout does not match branch readout")
        return tree


def proposal_digest(request: ProposalRequest) -> str:
    request.validate()
    payload = json.dumps(asdict(request), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
