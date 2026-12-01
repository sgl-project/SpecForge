"""Shared candidate-selector schedule and loss helpers for DFlash2 and DMTP."""

import torch

from ..base import check_options
from ..diagnostics import report_token_loss
from ..execution import accepted_draft_tokens
from ..losses import TokenLoss


def validate_selector_options(objective) -> None:
    """Validate selector warmup/ramp schedule and stop-gradient options."""
    check_options(
        probabilities={
            "selector_warmup_ratio": objective.selector_warmup_ratio,
            "selector_ramp_ratio": objective.selector_ramp_ratio,
        },
        zero_counts={
            "selector_warmup_steps": objective.selector_warmup_steps,
            "selector_ramp_steps": objective.selector_ramp_steps,
        },
    )
    for name in ("warmup", "ramp"):
        if getattr(objective, f"selector_{name}_steps") is not None and getattr(
            objective, f"selector_{name}_ratio"
        ):
            raise ValueError(f"selector {name} must use steps or ratio, not both")
    if type(objective.selector_stop_gradient) is not bool:
        raise ValueError("selector_stop_gradient must be boolean")


def has_selector_options(objective) -> bool:
    """Whether any non-default selector objective option was configured."""
    return (
        objective.selector_warmup_steps is not None
        or objective.selector_ramp_steps is not None
        or bool(objective.selector_warmup_ratio)
        or bool(objective.selector_ramp_ratio)
        or objective.selector_stop_gradient
    )


def selector_scale(objective, step, total_steps) -> float:
    """Linear warmup/ramp multiplier for the candidate-selector loss term."""
    if (
        objective.selector_warmup_ratio or objective.selector_ramp_ratio
    ) and not total_steps:
        raise ValueError("selector ratio schedule requires total_steps")
    warmup = objective.selector_warmup_steps
    ramp = objective.selector_ramp_steps
    if warmup is None:
        warmup = int((total_steps or 0) * objective.selector_warmup_ratio)
    if ramp is None:
        ramp = int((total_steps or 0) * objective.selector_ramp_ratio)
    if step < warmup:
        return 0.0
    return min((step - warmup + 1) / ramp, 1.0) if ramp else 1.0


def selector_compute(selector, *, top_k: int, stop_gradient: bool):
    """Build the LossPlan callback computing unary CE plus covered-candidate selector CE."""

    def compute(calc):
        predictions, labels = calc.predictions, calc.labels
        if calc.request.terms[0].loss.kind in ("ce", "ce_l1"):
            calc.run((0,), top_k=top_k)
            stats = calc.statistics[0]
            ids, unary = stats["topk_ids"], stats["topk_values"]
        else:
            calc.run((0,))
            terms = calc.evaluate(
                "candidates",
                TokenLoss(kind="ce"),
                calc.outputs()["logits"],
                labels,
                top_k=top_k,
                term_index=0,
            )
            ids = terms.statistics["topk_ids"]
            unary = terms.statistics["topk_values"]
        report_token_loss(calc)
        hidden = predictions.hidden
        if stop_gradient:
            unary, hidden = unary.detach(), hidden.detach()
        scores = selector.score_candidates(
            candidate_ids=ids,
            unary_logits=unary,
            hidden_states=hidden,
            predecessor_ids=predictions.context_inputs["predecessors"],
        )
        covered = ids == labels[..., None]
        selector_loss = calc.evaluate_term(
            1,
            scores,
            covered.long().argmax(-1),
            teacher=(
                calc.teacher.gather(-1, ids) if calc.teacher is not None else None
            ),
        ).values * covered.any(-1)
        calc.add(1, selector_loss)
        if predictions.acceptance_slots is not None:
            # Up to the first miss, autoregressive greedy predecessors equal
            # the ground-truth predecessors ``scores`` already used.
            with torch.no_grad():
                selected = ids.gather(-1, scores.argmax(-1, keepdim=True)).squeeze(-1)
                calc.ratios["accepted_draft_tokens"] = accepted_draft_tokens(
                    selected == labels,
                    calc.request.terms[0].mask > 0,
                    predictions.acceptance_slots,
                )

    return compute
