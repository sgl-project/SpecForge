"""Train retrieval membership against the frozen drafter's dense head."""

from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial

import torch
import torch.nn.functional as F

from ..configuration import LossDefinition
from ..losses import LossOutput, TokenLoss, register_loss
from ..plan import LossPlan, LossTerm
from ..predictions import PredictionBatch, Teacher
from ..projection import Projection
from ..registry import TrainingRequirements, register_protocol
from ..varlen import packed_row
from .eagle3 import Eagle3Objective, depth_losses

_RETRIEVAL_METRICS = ("retrieval_recall", "retrieval_top1_hit", "retrieval_mass")
_FROZEN_SUBMODULES = ("backbone", "fusion", "embed_tokens", "lm_head")


def _evaluate_retrieval(
    logits,
    teacher,
    *,
    num_candidates=128,
    return_metrics=False,
):
    if teacher is None or teacher.shape != logits.shape:
        raise ValueError("eagle4_retrieval requires aligned teacher and draft logits")
    if not 4 <= num_candidates < logits.shape[-1]:
        raise ValueError(
            "num_candidates must be at least four and below vocabulary size"
        )
    scores = logits.float()
    teacher = teacher.detach().float()
    positives = teacher.topk(min(32, num_candidates // 4), dim=-1).indices
    positive_scores = scores.gather(-1, positives)
    probs = teacher.softmax(-1)
    mass = probs.gather(-1, positives)
    negatives = scores.detach().scatter(-1, positives, float("-inf"))
    cutoff_ids = negatives.topk(
        num_candidates - positives.shape[-1] + 1, dim=-1
    ).indices[..., -1:]
    cutoff = scores.gather(-1, cutoff_ids)
    values = (
        mass * F.softplus(cutoff - positive_scores) * (positive_scores <= cutoff)
    ).sum(-1)
    if not return_metrics:
        return values, {}
    with torch.no_grad():
        candidates = scores.detach().topk(num_candidates, dim=-1).indices
        present = (positives.unsqueeze(-1) == candidates.unsqueeze(-2)).any(-1).float()
        statistics = {
            "retrieval_recall": present.mean(-1),
            "retrieval_top1_hit": present[..., 0],
            "retrieval_mass": probs.gather(-1, candidates).sum(-1),
        }
    return values, statistics


def retrieval_outputs(logits, labels, teacher, options, requested_outputs, context):
    unknown = set(requested_outputs) - {"return_metrics"}
    if unknown:
        raise ValueError(
            f"eagle4_retrieval does not support outputs: {sorted(unknown)}"
        )
    values, statistics = _evaluate_retrieval(
        logits,
        teacher,
        **options,
        return_metrics=bool(requested_outputs.get("return_metrics")),
    )
    return LossOutput(values, statistics)


@register_loss(
    "eagle4_retrieval",
    requires=("logits",),
    capabilities=("candidate_retrieval",),
    outputs=retrieval_outputs,
)
def retrieval_loss(logits, labels, teacher, *, num_candidates=128):
    values, _ = _evaluate_retrieval(
        logits, teacher, num_candidates=num_candidates, return_metrics=False
    )
    return values


def validate_candidate_draft(draft) -> None:
    head = draft.spec_config.retrieval_head
    if head is None or not head.learned:
        raise ValueError(
            "eagle4_candidates requires spec_config.retrieval_head with learned=True"
        )


@contextmanager
def _eval_frozen_drafter(model):
    modules = [model.get_submodule(name) for name in _FROZEN_SUBMODULES]
    states = [module.training for module in modules]
    try:
        for module in modules:
            module.eval()
        yield
    finally:
        for module, was_training in zip(modules, states):
            module.train(was_training)


def _record_chunk_metrics(calc):
    calc.run((0,), return_metrics=True)
    with torch.no_grad():
        stats = calc.statistics[0]
        mask = calc.request.terms[0].mask.float()
        count = mask.sum()
        depth = calc.prediction_index
        for name in _RETRIEVAL_METRICS:
            pair = ((stats[name] * mask).sum(), count)
            calc.ratios[name] = pair
            calc.ratios[f"{name}_{depth}"] = pair


@register_protocol(
    "eagle4_candidates",
    default=False,
    validate_draft=validate_candidate_draft,
    training=TrainingRequirements(
        capture_method="eagle3",
        explicit_initialization=True,
        attention_backends=frozenset(
            {"eager", "sdpa", "flex_attention", "flex_flash", "fa", "usp"}
        ),
        varlen_attention_backends=frozenset(
            {"eager", "sdpa", "flex_attention", "flex_flash", "fa"}
        ),
        supports_sequence_parallel=True,
        supports_ring_sequence_parallel=True,
        evaluation_diagnostics=True,
    ),
    architectures=("Eagle3DraftModel",),
    inputs=("input_ids", "hidden_states", "loss_mask"),
    provides=("logits", "chain_positions"),
    trains=("efficient_lm_head", "efficient_lm_head_down_proj"),
    frozen=_FROZEN_SUBMODULES,
)
@dataclass
class Eagle4CandidateObjective(Eagle3Objective):
    depth_decay: float = 1.0

    default_loss = TokenLoss(kind="eagle4_retrieval")

    @property
    def loss_terms(self):
        return {
            "token": LossDefinition(
                self.default_loss,
                capabilities=frozenset({"candidate_retrieval"}),
            ),
        }

    def __call__(self, runtime, batch, **context):
        collect = context.get("collect_detailed_metrics", True)
        packed = packed_row(batch)
        samples = 1 if packed is None else packed.num_samples
        return PredictionBatch(
            self.rollout(runtime, batch, packed=packed, collect=collect),
            reduction="sum_means",
            samples=samples,
            chunk_size=128,
            set_metrics=partial(
                candidate_set_metrics,
                runtime,
                sets_per_depth=samples,
                collect=collect,
            ),
        )

    def rollout(self, runtime, batch, deferred=None, packed=None, *, collect=True):
        model = runtime.draft_model
        validate_candidate_draft(model.config.draft)
        head_candidates = model.config.draft.spec_config.retrieval_head.num_candidates
        configured = runtime.loss_configuration.terms["token"]
        num_candidates = configured.loss.options.get("num_candidates", head_candidates)
        bound_plan = replace(
            runtime.loss_configuration.bind(LossPlan()),
            terms=(
                LossTerm(
                    name="token",
                    loss=TokenLoss(
                        configured.loss.kind,
                        {
                            **configured.loss.options,
                            "num_candidates": num_candidates,
                        },
                    ),
                    coefficient=configured.coefficient,
                ),
            ),
        )
        compute = _record_chunk_metrics if collect else None
        with _eval_frozen_drafter(model):
            iterator = super().rollout(runtime, batch, packed=packed)
            while True:
                with torch.no_grad():
                    try:
                        predictions = next(iterator)
                    except StopIteration:
                        break
                    head_hidden = model.head_hidden(predictions.hidden)
                predictions = replace(
                    predictions,
                    hidden=head_hidden,
                    projection=Projection(model.retrieval_projection),
                    teacher=Teacher(head_hidden, model.lm_head),
                    vocab_mask=None,
                    vocab_columns=None,
                    plan=bound_plan,
                    compute=compute,
                )
                if deferred is not None:
                    deferred.append(predictions)
                yield predictions


def candidate_set_metrics(runtime, results, sets_per_depth=1, collect=True):
    ratios = depth_losses(runtime, results, sets_per_depth=sets_per_depth)
    if (
        collect
        and runtime.attention_backend == "usp"
        and runtime.sequence_parallel is not None
    ):
        pooled = {name: (0, 0) for name in _RETRIEVAL_METRICS}
        for depth, result in enumerate(results):
            for name in _RETRIEVAL_METRICS:
                num, den = result.ratios[f"{name}_{depth}"]
                num, den, _ = runtime.sequence_parallel.reduce_statistics(
                    num, den, None
                )
                ratios[f"{name}_{depth}"] = (num, den)
                prev_num, prev_den = pooled[name]
                pooled[name] = (prev_num + num, prev_den + den)
        ratios.update(pooled)
    return ratios
