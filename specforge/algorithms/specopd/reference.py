"""SpecOPD sampling, loss and an independent causal scoring oracle."""

import torch


def eos_ids(value, vocab_size=None):
    """Normalize one or more configured terminal IDs without changing old configs."""
    ids = (
        (value,)
        if type(value) is int
        else tuple(value)
        if isinstance(value, (list, tuple))
        else ()
    )
    if (
        not ids
        or any(type(token) is not int or token < 0 for token in ids)
        or len(set(ids)) != len(ids)
        or (vocab_size is not None and max(ids) >= vocab_size)
    ):
        raise ValueError(
            "eos_token_id must contain distinct non-negative IDs in the vocabulary"
        )
    return ids


def _is_eos(tokens, ids):
    if len(ids) == 1:
        return tokens.eq(ids[0])
    return torch.isin(tokens, tokens.new_tensor(ids))


def e2e_tv_terms(draft_logits, target_logits, valid):
    """Return additive E2E-TV loss numerator and valid-position denominator.

    Tensors have shapes [branches, positions, vocabulary] and [branches,
    positions]. Each row's valid positions must form a prefix. Sum both terms across
    chunks within each microbatch before normalizing.
    """
    if draft_logits.ndim != 3 or target_logits.shape != draft_logits.shape:
        raise ValueError("draft and target logits must have matching [B, W, V] shape")
    if valid.shape != draft_logits.shape[:2] or valid.dtype != torch.bool:
        raise ValueError("valid must be a boolean [B, W] tensor")
    if draft_logits.shape[-1] == 0:
        raise ValueError("vocabulary must not be empty")
    if valid.shape[1] > 1 and (valid[:, 1:] & ~valid[:, :-1]).any():
        raise ValueError("valid positions must be contiguous prefixes")
    # Mask logits before softmax so invalid padded rows cannot inject NaNs.
    q_logits = torch.where(valid[..., None], draft_logits.float(), 0.0)
    p_logits = torch.where(valid[..., None], target_logits.detach().float(), 0.0)
    q = q_logits.softmax(dim=-1)
    p = p_logits.softmax(dim=-1)
    overlap = torch.minimum(p, q).sum(dim=-1)
    survival = overlap.cumprod(dim=-1)
    loss = 1.0 - survival
    numerator = torch.where(valid, loss, 0.0).sum()
    return numerator, valid.sum().to(numerator.dtype)


@torch.no_grad()
def score_branches(target, prefixes, branches, valid):
    """Score each sampled history with a frozen causal LM, without prefix reuse.

    prefixes is a nonempty list of 1-D token tensors, one per branch; branches
    and valid are [B, W]. Returned logits predict each branch token, beginning
    at the last prefix position. Invalid slots are zero and are never scored.
    The target is required to be in evaluation mode.
    """
    if target.training:
        raise ValueError("target must be in evaluation mode")
    if branches.ndim != 2 or valid.shape != branches.shape or valid.dtype != torch.bool:
        raise ValueError("branches and boolean valid must have matching [B, W] shape")
    if len(prefixes) != branches.shape[0]:
        raise ValueError("one prefix is required per branch")
    if valid.shape[1] > 1 and (valid[:, 1:] & ~valid[:, :-1]).any():
        raise ValueError("valid positions must be contiguous prefixes")
    for prefix in prefixes:
        if prefix.ndim != 1 or prefix.numel() == 0 or prefix.device != branches.device:
            raise ValueError(
                "prefixes must be nonempty 1-D tensors on the branch device"
            )
    if not prefixes:
        raise ValueError("at least one branch is required")
    rows = []
    for prefix, tokens, mask in zip(prefixes, branches, valid):
        count = int(mask.sum().item())
        # Even an empty branch needs vocabulary width; one prefix forward obtains it.
        sequence = torch.cat((prefix, tokens[: max(count - 1, 0)]))
        logits = target(input_ids=sequence[None, :]).logits[0]
        selected = logits[prefix.numel() - 1 : prefix.numel() - 1 + count]
        padded = logits.new_zeros((branches.shape[1], logits.shape[-1]))
        padded[:count] = selected
        rows.append(padded)
    return torch.stack(rows)


def sample_branches(
    logits, valid, *, temperature, eos_token_id, generator=None, greedy_proposals=False
):
    """Sample independent DFlash slots and end each branch at its first EOS.

    The loss uses the temperature-scaled logits. With greedy proposals, those
    logits define a smooth training surrogate for the deterministic policy.
    Proposal selection is detached from the draft graph in both modes.
    ``valid`` describes available, contiguous prediction slots before EOS.
    """
    import math

    if (
        not isinstance(temperature, (float, int))
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError("temperature must be finite and positive")
    if logits.ndim != 3 or valid.shape != logits.shape[:2] or valid.dtype != torch.bool:
        raise ValueError("logits and valid must have shapes [B, W, V] and [B, W]")
    ids = eos_ids(eos_token_id, logits.shape[-1])
    if valid.shape[1] > 1 and (valid[:, 1:] & ~valid[:, :-1]).any():
        raise ValueError("valid positions must be contiguous prefixes")
    proposal_logits = logits.float() / temperature
    safe_logits = torch.where(valid[..., None], proposal_logits.detach(), 0.0)
    if not torch.isfinite(safe_logits).all():
        raise ValueError("nonfinite draft logits in a valid proposal slot")
    if greedy_proposals:
        sampled = safe_logits.argmax(-1)
    else:
        probabilities = safe_logits.softmax(-1)
        sampled = torch.multinomial(
            probabilities.reshape(-1, logits.shape[-1]), 1, generator=generator
        ).reshape(valid.shape)
    # EOS itself is supervised; later tokens are not.
    eos = (_is_eos(sampled, ids) & valid).long()
    seen_before = eos.cumsum(-1) - eos
    live = valid & seen_before.eq(0)
    return sampled.masked_fill(~live, ids[0]), live, proposal_logits
