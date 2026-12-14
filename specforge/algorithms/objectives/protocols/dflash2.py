"""DFlash2 unary CE plus covered-candidate selector CE."""

from dataclasses import dataclass

import torch

from ..base import check_options
from ..configuration import LossDefinition
from ..diagnostics import (
    accepted_length_tag,
    block_diagnostics,
    diagnostic_requirements,
    report_token_loss,
)
from ..execution import accepted_draft_tokens
from ..inputs import prepare_anchor_capacity, prepare_blocks
from ..losses import TokenLoss, decay_weighting
from ..plan import LossPlan, LossTerm
from ..predictions import (
    PredictionBatch,
    block_chunk_size,
    trim_leading_unsupervised_slots,
)
from ..projection import LinearProjection
from ..registry import TrainingRequirements, register_protocol
from .dflash import COMMON_MODULES


@register_protocol(
    "dflash2",
    resolve_requires=diagnostic_requirements,
    runtime_name="dflash",
    training=TrainingRequirements(
        host_inputs=prepare_anchor_capacity,
        samples_anchors=True,
        supports_sequence_parallel=True,
        attention_backends=frozenset(
            {"eager", "sdpa", "flex_attention", "flex_flash", "usp"}
        ),
        capture_method="dflash",
        dataloader_workers=8,
        liger_by_default=True,
    ),
    architectures=("DFlash2DraftModel",),
    inputs=("input_ids", "hidden_states", "loss_mask"),
    provides=(
        "logits",
        "labels",
        "teacher_logits",
        "chain_positions",
        "acceptance_chain",
    ),
    trains=COMMON_MODULES + ("mtp_fusion", "candidate_selector"),
)
@dataclass
class DFlash2Objective:
    num_anchors: int = 512
    teacher_metrics: bool = False
    loss_decay_gamma: float | None = None
    selector_warmup_steps: int | None = None
    selector_ramp_steps: int | None = None
    selector_warmup_ratio: float = 0.0
    selector_ramp_ratio: float = 0.0
    selector_stop_gradient: bool = False

    @property
    def loss_terms(self):
        return {
            "token": LossDefinition(self.default_loss),
            "selector": LossDefinition(
                TokenLoss("ce"), modules=("candidate_selector",)
            ),
        }

    logging_options = ("teacher_metrics",)
    default_loss = TokenLoss(kind="ce")
    default_weighting_options = ("loss_decay_gamma",)

    @property
    def default_weighting(self):
        return decay_weighting(self.loss_decay_gamma)

    def __post_init__(self):
        check_options(
            counts={"num_anchors": self.num_anchors},
            positive={"loss_decay_gamma": self.loss_decay_gamma},
            probabilities={
                "selector_warmup_ratio": self.selector_warmup_ratio,
                "selector_ramp_ratio": self.selector_ramp_ratio,
            },
            zero_counts={
                "selector_warmup_steps": self.selector_warmup_steps,
                "selector_ramp_steps": self.selector_ramp_steps,
            },
        )
        for name in ("warmup", "ramp"):
            if getattr(self, f"selector_{name}_steps") is not None and getattr(
                self, f"selector_{name}_ratio"
            ):
                raise ValueError(f"selector {name} must use steps or ratio, not both")
        if type(self.selector_stop_gradient) is not bool:
            raise ValueError("selector_stop_gradient must be boolean")

    def selector_scale(self, step, total_steps):
        if (self.selector_warmup_ratio or self.selector_ramp_ratio) and not total_steps:
            raise ValueError("selector ratio schedule requires total_steps")
        warmup = self.selector_warmup_steps
        ramp = self.selector_ramp_steps
        if warmup is None:
            warmup = int((total_steps or 0) * self.selector_warmup_ratio)
        if ramp is None:
            ramp = int((total_steps or 0) * self.selector_ramp_ratio)
        if step < warmup:
            return 0.0
        return min((step - warmup + 1) / ramp, 1.0) if ramp else 1.0

    def __call__(self, runtime, batch, *, step, total_steps, **context):
        model = runtime.draft_model
        protocol = model.config.draft.spec_config.protocol
        blocks = prepare_blocks(
            model.config.draft,
            batch,
            num_anchors=self.num_anchors,
            sequence_parallel=runtime.sequence_parallel,
        )
        output = model(
            blocks.input_ids,
            batch["hidden_states"],
            blocks.layer_inputs,
            mtp_features=blocks.mtp_features,
            output_logits=False,
        )
        scale = self.selector_scale(step, total_steps)

        def compute(calc):
            top_k = model.config.draft.spec_config.selector_top_k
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
            if self.selector_stop_gradient:
                unary, hidden = unary.detach(), hidden.detach()
            scores = model.candidate_selector.score_candidates(
                candidate_ids=ids,
                unary_logits=unary,
                hidden_states=hidden,
                predecessor_ids=predictions.context_inputs["predecessors"],
            )
            covered = ids == labels[..., None]
            selector = calc.evaluate_term(
                1,
                scores,
                covered.long().argmax(-1),
                teacher=(
                    calc.teacher.gather(-1, ids) if calc.teacher is not None else None
                ),
            ).values * covered.any(-1)
            calc.add(1, selector)
            if predictions.acceptance_slots is not None:
                # Up to the first miss, autoregressive greedy predecessors equal
                # the ground-truth predecessors ``scores`` already used.
                with torch.no_grad():
                    selected = ids.gather(-1, scores.argmax(-1, keepdim=True)).squeeze(
                        -1
                    )
                    calc.ratios["accepted_draft_tokens"] = accepted_draft_tokens(
                        selected == labels,
                        calc.request.terms[0].mask > 0,
                        predictions.acceptance_slots,
                    )

        projection = (
            LinearProjection(
                lambda hidden: {"logits": model.lm_head(hidden)},
                model.lm_head,
            )
            if model.unary_logits_transform_is_identity()
            else None
        )
        predictions = runtime.block_predictions(
            output,
            blocks,
            batch,
            compute=compute,
            plan=LossPlan((LossTerm(), LossTerm("selector", scale))),
            context_inputs={"predecessors": blocks.predecessors},
            projection=projection,
        )
        can_trim_leading = (
            (
                predictions.projection is projection
                if projection is not None
                else predictions.projection.project == model.project
            )
            and not model.lm_head._forward_hooks
            and not model.lm_head._forward_pre_hooks
        )
        loss_predictions = (
            trim_leading_unsupervised_slots(predictions, protocol)
            if can_trim_leading
            else predictions
        )
        chunk_size = block_chunk_size(batch)
        coefficient = runtime.loss_configuration.terms["selector"].coefficient
        return PredictionBatch(
            (loss_predictions,),
            diagnostics=block_diagnostics(
                runtime,
                predictions,
                blocks,
                enabled=context.get("collect_detailed_metrics", True),
                chunk_size=chunk_size,
                teacher_metrics=self.teacher_metrics,
                selector=model.candidate_selector,
                # a zero coefficient freezes the selector: no objective to report
                selector_alpha=coefficient * scale if coefficient > 0 else None,
                walk_step=protocol.step_offset,
                prediction_start=protocol.prediction_start,
                length_tag=accepted_length_tag(protocol),
            ),
            chunk_size=chunk_size,
        )
