"""Train retrieval membership against the frozen drafter's dense head."""

from dataclasses import dataclass, replace
from functools import partial

import torch
import torch.nn.functional as F

from ..losses import TokenLoss, register_loss
from ..predictions import PredictionBatch, Teacher
from ..projection import Projection
from ..registry import TrainingRequirements, register_protocol
from .eagle3 import Eagle3Objective, depth_losses


@register_loss("eagle4_retrieval", requires=("logits", "teacher_logits"))
def retrieval_loss(logits, labels, teacher, *, num_candidates=128):
    if not 4 <= num_candidates < logits.shape[-1]:
        raise ValueError(
            "num_candidates must be at least four and below vocabulary size"
        )
    scores = logits.float()
    teacher = teacher.detach().float()
    positives = teacher.topk(min(32, num_candidates // 4), dim=-1).indices
    positive_scores = scores.gather(-1, positives)
    mass = teacher.softmax(-1).gather(-1, positives)
    negatives = scores.detach().scatter(-1, positives, float("-inf"))
    cutoff_ids = negatives.topk(
        num_candidates - positives.shape[-1] + 1, dim=-1
    ).indices[..., -1:]
    cutoff = scores.gather(-1, cutoff_ids)
    return (
        mass * F.softplus(cutoff - positive_scores) * (positive_scores <= cutoff)
    ).sum(-1)


@register_protocol(
    "eagle4_candidates",
    default=False,
    training=TrainingRequirements(
        capture_method="eagle3",
        explicit_initialization=True,
        internal_teacher=True,
        evaluation_diagnostics=True,
    ),
    architectures=("Eagle3DraftModel",),
    inputs=("input_ids", "hidden_states", "loss_mask"),
    provides=(
        "logits",
        "labels",
        "teacher_logits",
        "chain_positions",
        "acceptance_chain",
    ),
    trains=("efficient_lm_head", "efficient_lm_head_down_proj"),
    frozen=("backbone", "fusion", "embed_tokens", "lm_head"),
)
@dataclass
class Eagle4CandidateObjective(Eagle3Objective):
    depth_decay: float = 1.0

    default_loss = TokenLoss(kind="eagle4_retrieval")

    @staticmethod
    def prepare_draft(draft):
        head = draft.spec_config.retrieval_head
        if head is None:
            raise ValueError("eagle4_candidates requires spec_config.retrieval_head")
        if head.learned:
            return draft
        return replace(
            draft,
            spec_config=replace(
                draft.spec_config,
                retrieval_head=replace(head, learned=True),
            ),
        )

    def validate_draft(self, draft):
        head = draft.spec_config.retrieval_head
        if head is None or not head.learned:
            raise ValueError(
                "eagle4_candidates requires spec_config.retrieval_head with learned=True"
            )

    def __call__(self, runtime, batch, **context):
        num_candidates = (
            runtime.draft_model.config.draft.spec_config.retrieval_head.num_candidates
        )
        deferred = [] if context.get("collect_detailed_metrics", True) else None
        return PredictionBatch(
            self.rollout(runtime, batch, deferred),
            reduction="sum_means",
            chunk_size=128,
            set_metrics=partial(depth_losses, runtime),
            diagnostics=(
                None
                if deferred is None
                else partial(retrieval_metrics, runtime, deferred, num_candidates)
            ),
        )

    def rollout(self, runtime, batch, deferred=None):
        model = runtime.draft_model
        num_candidates = model.config.draft.spec_config.retrieval_head.num_candidates
        iterator = super().rollout(runtime, batch)
        while True:
            with torch.no_grad():
                try:
                    predictions = next(iterator)
                except StopIteration:
                    break
                head_hidden = model.head_hidden(predictions.hidden)
            plan = predictions.plan
            term = plan.terms[0]
            if (
                term.loss is not None
                and term.loss.kind == "eagle4_retrieval"
                and "num_candidates" not in term.loss.options
            ):
                plan = replace(
                    plan,
                    terms=(
                        replace(
                            term,
                            loss=TokenLoss(
                                "eagle4_retrieval",
                                {"num_candidates": num_candidates},
                            ),
                        ),
                        *plan.terms[1:],
                    ),
                )
            predictions = replace(
                predictions,
                hidden=head_hidden,
                projection=Projection(model.retrieval_projection),
                teacher=Teacher(head_hidden, model.lm_head),
                plan=plan,
            )
            if deferred is not None:
                deferred.append(predictions)
            yield predictions


@torch.no_grad()
def retrieval_metrics(runtime, deferred, num_candidates):
    from ..diagnostics import diagnostic_slices

    ratios = {}
    totals = {}
    for depth, prediction in enumerate(deferred):
        for part in diagnostic_slices(runtime, prediction, 128):
            p = prediction.select(part)
            teacher = p.teacher.logits().float()
            candidates = p.project()["logits"].topk(num_candidates, -1).indices
            positives = teacher.topk(min(32, num_candidates // 4), dim=-1).indices
            present = (
                (positives.unsqueeze(-1) == candidates.unsqueeze(-2)).any(-1).float()
            )
            values = {
                "retrieval_recall": present.mean(-1),
                "retrieval_top1_hit": present[..., 0],
                "retrieval_mass": teacher.softmax(-1).gather(-1, candidates).sum(-1),
            }
            count = p.mask.float().sum()
            for name, value in values.items():
                pair = ((value * p.mask).sum(), count)
                for destination, key in ((ratios, f"{name}_{depth}"), (totals, name)):
                    previous = destination.get(key, (0, 0))
                    destination[key] = (previous[0] + pair[0], previous[1] + pair[1])
    return ratios | totals, {}
