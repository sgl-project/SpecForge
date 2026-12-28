"""Memory-bounded DFlash proposal sampling and native tree scoring."""

import uuid

import torch
from torch.utils.checkpoint import checkpoint

from specforge.algorithms.objectives.base import ObjectiveResult
from specforge.algorithms.specopd.protocol import (
    TREE_PROTOCOL_VERSION,
    ProposalBranch,
    ProposalRequest,
)
from specforge.algorithms.specopd.reference import e2e_tv_terms, sample_branches

# With a 16-token draft block and Qwen's vocabulary, a chunk projects fewer
# than 500 positions. Backward checkpoints hidden states instead of logits.
BRANCH_CHUNK_SIZE = 32


def _requests(target, trunk, branches, *, response_start, sample_id, attempt, step):
    """Pack whole branches, with request-local predecessor readout indices."""
    packed_limit = target.max_packed_tokens
    next_row = len(trunk)
    group = []

    def request():
        return ProposalRequest(
            TREE_PROTOCOL_VERSION,
            uuid.uuid4().hex,
            attempt,
            target.target_id,
            target.head_id,
            f"step-{step}",
            sample_id,
            trunk,
            response_start,
            tuple(group),
        )

    for index, (anchor, tokens, valid_length) in enumerate(branches):
        predecessor_count = max(0, valid_length - 1)
        if len(trunk) + predecessor_count > packed_limit:
            raise ValueError(
                "reference trunk and one branch exceed the packed-token limit"
            )
        if next_row + predecessor_count > packed_limit:
            yield request()
            group = []
            next_row = len(trunk)
        readout = (
            (anchor, *range(next_row, next_row + predecessor_count))
            if valid_length
            else ()
        )
        group.append(
            ProposalBranch(
                sample_id,
                f"branch-{index}",
                anchor,
                tuple(tokens),
                valid_length,
                tuple(range(anchor + 1, anchor + valid_length + 1)),
                readout,
            )
        )
        next_row += predecessor_count
    if group:
        yield request()


@torch.no_grad()
def _capture(
    target,
    project,
    hidden,
    mask,
    blocks,
    batch,
    sample_ids,
    step,
    *,
    temperature,
    eos_token_id,
    generator,
    greedy_proposals,
):
    ids = batch["input_ids"]
    sample_options = {
        "temperature": temperature,
        "eos_token_id": eos_token_id,
        "generator": generator,
        "greedy_proposals": greedy_proposals,
    }
    sampled_chunks, mask_chunks = [], []
    for states, valid in zip(
        hidden.split(BRANCH_CHUNK_SIZE), mask.split(BRANCH_CHUNK_SIZE)
    ):
        tokens, valid, _ = sample_branches(project(states), valid, **sample_options)
        sampled_chunks.append(tokens)
        mask_chunks.append(valid)
    samples = torch.cat(sampled_chunks).tolist()
    valid = torch.cat(mask_chunks)
    if type(step) is not int or step < 0:
        raise ValueError("tree scoring requires a non-negative trainer policy step")
    if (
        sample_ids is None
        or len(sample_ids) != len(ids)
        or any(not isinstance(value, str) or not value for value in sample_ids)
        or len(set(sample_ids)) != len(sample_ids)
    ):
        raise ValueError("tree scoring requires one distinct sample ID per sequence")

    keep_counts = blocks.keep.sum(dim=1).tolist()
    anchors = blocks.anchors[blocks.keep].tolist()
    valid_lengths = valid.sum(dim=1).tolist()
    padding = batch.get("attention_mask")
    lengths = (
        padding.bool().sum(dim=1).tolist()
        if padding is not None
        else [ids.shape[1]] * len(ids)
    )
    attempt = uuid.uuid4().hex
    rows, start = [], 0
    for row, (sample_id, length, count) in enumerate(
        zip(sample_ids, lengths, keep_counts)
    ):
        if count:
            end = start + count
            branches = zip(
                anchors[start:end], samples[start:end], valid_lengths[start:end]
            )
            trunk = tuple(ids[row, :length].tolist())
            response_start = int((batch["loss_mask"][row] > 0.5).nonzero()[0])
            for request in _requests(
                target,
                trunk,
                branches,
                response_start=response_start,
                sample_id=sample_id,
                attempt=attempt,
                step=step,
            ):
                rows.append(target.score_tree_hidden(request))
            start = end
    return torch.cat(rows), valid


def bounded_tree_objective(
    draft,
    target,
    hidden,
    blocks,
    batch,
    *,
    sample_ids,
    policy_step,
    temperature,
    eos_token_id,
    generator,
    greedy_proposals=False,
):
    """Use the current draft twice, retaining only compact states for backward."""
    slots = draft.config.draft.spec_config.protocol.num_model_slots
    positions = list(draft.config.draft.spec_config.protocol.prediction_positions)
    states = hidden.reshape(*blocks.keep.shape, slots, hidden.shape[-1])
    selected = states[blocks.keep][:, positions]
    if selected.shape[0] == 0:
        # Keep the draft backbone and trainable head in the empty rank graph.
        zero = draft.compute_logits(hidden[:1, :1]).sum(dtype=torch.float32) * 0
        output = ObjectiveResult(zero, zero.detach())
    else:
        mask = blocks.weights[blocks.keep][:, positions].bool()
        teacher, valid = _capture(
            target,
            draft.compute_logits,
            selected,
            mask,
            blocks,
            batch,
            sample_ids,
            policy_step,
            temperature=temperature,
            eos_token_id=eos_token_id,
            generator=generator,
            greedy_proposals=greedy_proposals,
        )

        def loss(states, teacher_states, keep):
            with torch.no_grad():
                logits = target.head(teacher_states)
                if not torch.isfinite(logits).all():
                    raise ValueError("tree scoring response contains nonfinite logits")
            return e2e_tv_terms(
                draft.compute_logits(states).float() / temperature,
                logits.float() / temperature,
                keep,
            )

        chunks = zip(
            *(t.split(BRANCH_CHUNK_SIZE) for t in (selected, teacher, valid)),
            strict=True,
        )
        terms = [checkpoint(loss, *chunk, use_reentrant=False) for chunk in chunks]
        output = ObjectiveResult(
            *(torch.stack(values).sum() for values in zip(*terms, strict=True))
        )
    return output
