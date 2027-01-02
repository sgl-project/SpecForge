"""Detached position weights, independent of draft architecture and loss backend.

Functions operate along the last (token-position) axis. Callers provide aligned
probabilities and masks, then apply the final mask, loss coefficients, and
method-specific normalization. These functions do not project hidden states or
choose the per-token loss, chunking, or checkpoint policy.
"""

import torch

DPACE_LOSS_TYPES = frozenset(
    {"dpace", "dpace-cumulative-confidence-only", "dpace-continuation-value-only"}
)


def _smooth_probabilities(
    probability: torch.Tensor,
    mask: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """Apply smoothing floor ``alpha`` and turn masked slots into pass-through ones."""
    smooth = (1.0 - alpha) * probability + alpha
    return torch.where(mask > 0, smooth, torch.ones_like(smooth))


def _continuation_values(smooth: torch.Tensor, reward: torch.Tensor) -> torch.Tensor:
    """Evaluate V[j] = reward[j] + smooth[j+1] * V[j+1] for all slots."""
    # Double the window each round. The transition across the next window
    # excludes the current slot, so this works even for zero acceptance.
    values = reward
    transition = smooth[..., 1:]
    width = 1
    while width < smooth.shape[-1]:
        joined = torch.addcmul(values[..., :-width], transition, values[..., width:])
        values = torch.cat((joined, values[..., -width:]), dim=-1)
        if 2 * width < smooth.shape[-1]:
            transition = transition[..., :-width] * transition[..., width:]
        width *= 2
    return values


@torch.no_grad()
def dpace_weights(
    target_probability: torch.Tensor,
    mask: torch.Tensor,
    *,
    alpha: float,
    mode: str = "dpace",
) -> torch.Tensor:
    """Return D-PACE / D-PAL credit weights for matching ``[..., positions]`` inputs.

    ``target_probability`` is the per-slot acceptance probability (hard target
    token probability for D-PACE, teacher–draft overlap for D-PAL); ``mask`` is
    a binary supervision mask. ``alpha`` in [0, 1] smooths probabilities toward
    one. Masked slots leave prefix products unchanged and contribute nothing to
    suffix sums.

    The returned ``suffix`` weight retains a factor of the current slot's
    probability ``a_j``, which cancels the ``1 / a_j`` derivative of
    log-acceptance losses (CE or ``neg_log_overlap``). Returned weights are
    detached and are not finally masked or normalized across anchors, sequences,
    or workers.
    """
    smooth = _smooth_probabilities(target_probability, mask, alpha)
    if mode == "dpace-continuation-value-only":
        # Cancel the prefix analytically before computing the suffix value.
        # This avoids dividing by an accumulated probability that underflowed.
        reward = mask.to(torch.promote_types(smooth.dtype, mask.dtype))
        values = _continuation_values(smooth, reward)
        return values.masked_fill((smooth == 0).cumsum(-1) > 0, 0)
    prefix = torch.cumprod(smooth, dim=-1)

    if mode == "dpace-cumulative-confidence-only":
        return prefix

    suffix = torch.flip(
        torch.cumsum(torch.flip(prefix * mask, dims=[-1]), dim=-1), dims=[-1]
    )
    if mode == "dpace":
        return suffix
    raise ValueError(f"unknown D-PACE mode {mode!r}")


@torch.no_grad()
def e2e_tv_weights(
    acceptance_probability: torch.Tensor,
    mask: torch.Tensor,
    *,
    alpha: float = 0.0,
) -> torch.Tensor:
    """Return exact marginal accepted-length credit for linear per-slot TV losses.

    For a draft chain with binary supervision mask ``m_k`` and per-slot
    acceptance probability ``a_k = 1 - TV_k``, the expected accepted length is:

        E[L] = sum_{k=0}^{K-1} m_k * prod_{i=0}^{k} a_i

    Differentiating the end-to-end TV objective ``-E[L]`` with respect to
    ``TV_j = 1 - a_j`` yields the pre-mask marginal credit:

        d(-E[L]) / d(TV_j) = (prod_{i < j} a_i) * (m_j + sum_{k > j} m_k * prod_{j < i <= k} a_i)

    Unlike ``dpace_weights`` (whose suffix includes ``a_j`` and pairs with
    log-acceptance losses), this weight omits ``a_j`` so that pairing it with a
    linear teacher-overlap TV loss (``tv`` or ``lk_tv`` with ``target="teacher"``)
    reproduces the exact first-order gradient of ``-E[L]`` when ``alpha == 0.0``.

    Computed via an exclusive prefix product and a backward continuation
    recurrence without dividing by ``a_j``, so zero-acceptance slots produce
    exact finite gradients without NaNs or epsilon clamps. Optional ``alpha`` in
    (0, 1] floors transition probabilities for cold-start protection. Returned
    weights are detached and are not finally masked or normalized across
    anchors, sequences, or workers (matching ``dpace_weights``).
    """
    smooth = _smooth_probabilities(acceptance_probability, mask, alpha)
    active = (mask > 0).to(smooth.dtype)

    # Exclusive prefix product: P_excl[j] = prod_{i < j} smooth[i], with P_excl[0] = 1.
    exclusive_prefix = torch.cat(
        [torch.ones_like(smooth[..., :1]), torch.cumprod(smooth[..., :-1], dim=-1)],
        dim=-1,
    )

    return exclusive_prefix * _continuation_values(smooth, active)
