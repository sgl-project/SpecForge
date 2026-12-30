"""Score trees through a verified SGLang capture client."""

import hashlib

import torch
from torch import nn


def head_fingerprint(weight):
    """Compare loaded scoring heads independently of their storage dtype."""
    raw = weight.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return hashlib.sha256(raw.numpy().tobytes()).hexdigest()


class RemoteSGLangTreeTarget(nn.Module):
    """Project remotely captured, post-norm target rows with a frozen head.

    The caller waits for this scorer before backward or optimizer updates: no
    draft weights are published to the producer and sampled paths never become
    stale. The capture client owns temporary Mooncake objects and their cleanup.
    """

    max_packed_tokens = 18432

    def __init__(self, client, head, *, target_id):
        super().__init__()
        if (
            client.tree_target_id != target_id
            or client.tree_head_weight is not head.weight
        ):
            raise ValueError("tree capture must use the same verified target and head")
        self.target_id = target_id
        self.head_id = head_fingerprint(head.weight)
        self.client = client
        self.head = head.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(False)
        return self

    @torch.no_grad()
    def score_tree_hidden(self, request):
        """Copy the requested post-norm rows before releasing the capture."""
        request.validate()
        if request.target_id != self.target_id or request.head_id != self.head_id:
            raise ValueError("tree proposal target or head mismatch")
        tree = request.build_tree()
        if tree.input_ids.numel() > self.max_packed_tokens:
            raise ValueError("proposal tree exceeds the packed-token limit")
        with self.client.capture_rows(
            [tree.input_ids.tolist()],
            sample_ids=[request.request_id],
            tree_proposals=[request],
        ) as captures:
            if len(captures) != 1:
                raise ValueError("tree capture returned an unexpected row count")
            hidden = captures[0]["last_hidden_states"]
            expected = (1, tree.input_ids.numel(), self.head.weight.shape[1])
            if hidden.shape != expected:
                raise ValueError("tree capture did not return all packed rows")
            readout = tree.readout_indices.to(hidden.device)
            rows = hidden[0, readout.clamp_min(0)].masked_fill_(
                (readout < 0).unsqueeze(-1), 0
            )
            return rows.to(device=self.head.weight.device, dtype=self.head.weight.dtype)
