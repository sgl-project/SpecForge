"""Vocabulary-chunked teacher projection without full vocabulary logits."""

from bisect import bisect_left
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.weak import WeakTensorKeyDictionary

# One host split per tile, owned only as long as the selected columns live.
_tile_ends = WeakTensorKeyDictionary()


def _selected_ends(ids, vocab_size, chunk_size):
    # Inference tensors have no version counter to detect in-place edits.
    key = None if ids.is_inference() else (ids._version, vocab_size, chunk_size)
    cached = _tile_ends.get(ids)
    if cached is not None and cached[0] == key:
        return cached[1]

    host = ids.tolist()
    ends = tuple(
        bisect_left(host, min(start + chunk_size, vocab_size))
        for start in range(0, vocab_size, chunk_size)
    )
    if key is not None:
        _tile_ends[ids] = key, ends
    return ends


@torch.no_grad()
def tiled_logsumexp_argmax(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    *,
    chunk_size: int = 32768,
    selected_token_ids: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Return full-vocabulary log-normalizer, argmax and selected logits.

    hidden has shape [..., hidden_size]; weight is [vocabulary, hidden_size].
    Optional sorted token IDs select retained logits. All results are detached,
    with normalization computed in FP32 and the first token winning ties.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")

    vocab_size = weight.shape[0]
    lead_shape = hidden.shape[:-1]
    device = hidden.device

    neg_inf = float("-inf")
    running_max = torch.full(
        (*lead_shape, 1), neg_inf, dtype=torch.float32, device=device
    )
    running_sumexp = torch.zeros((*lead_shape, 1), dtype=torch.float32, device=device)
    running_argval = torch.full(lead_shape, neg_inf, dtype=torch.float32, device=device)
    running_argmax = torch.zeros(lead_shape, dtype=torch.long, device=device)

    selected_logits = None
    selected_start = 0
    if selected_token_ids is not None:
        ends = _selected_ends(selected_token_ids, vocab_size, chunk_size)
        selected_logits = torch.empty(
            (*lead_shape, len(selected_token_ids)), dtype=torch.float32, device=device
        )

    for start in range(0, vocab_size, chunk_size):
        end = min(start + chunk_size, vocab_size)
        chunk_logits = F.linear(hidden, weight[start:end]).float()

        if selected_token_ids is not None:
            selected_end = ends[start // chunk_size]
            if selected_end > selected_start:
                chunk_indices = selected_token_ids[selected_start:selected_end] - start
                torch.index_select(
                    chunk_logits,
                    -1,
                    chunk_indices,
                    out=selected_logits[..., selected_start:selected_end],
                )
            selected_start = selected_end

        chunk_max, chunk_idx = chunk_logits.max(dim=-1, keepdim=True)
        new_max = torch.maximum(running_max, chunk_max)
        # Selected logits and row maxima are independent of the projection now.
        chunk_sumexp = chunk_logits.sub_(new_max).exp_().sum(dim=-1, keepdim=True)
        del chunk_logits
        running_sumexp = (
            running_sumexp * torch.exp(running_max - new_max) + chunk_sumexp
        )
        running_max = new_max

        # Ascending scan + strict-greater update keeps the lowest global index on ties.
        chunk_val = chunk_max.squeeze(-1)
        chunk_idx = chunk_idx.squeeze(-1) + start
        take = chunk_val > running_argval
        running_argmax = torch.where(take, chunk_idx, running_argmax)
        running_argval = torch.where(take, chunk_val, running_argval)

    log_z = running_max + torch.log(running_sumexp)
    return log_z, running_argmax, selected_logits
