"""DMTP objective: external T1 + MTP feature + DFlash/DFlash2 parallel block."""

from dataclasses import dataclass

from specforge.data.loss_mask import has_dmtp_supervised_tokens

from ..base import check_options
from ..configuration import LossDefinition
from ..diagnostics import block_diagnostics, diagnostic_requirements, report_token_loss
from ..inputs import gather, prepare_anchor_capacity, prepare_blocks
from ..losses import TokenLoss, decay_weighting
from ..plan import LossPlan, LossTerm
from ..predictions import PredictionBatch, block_chunk_size
from ..projection import LinearProjection
from ..registry import TrainingRequirements, register_protocol
from ._selector import (
    has_selector_options,
    selector_compute,
    selector_scale,
    validate_selector_options,
)
from .dflash import COMMON_MODULES


@register_protocol(
    "dmtp",
    resolve_requires=diagnostic_requirements,
    runtime_name="dflash",
    training=TrainingRequirements(
        host_inputs=prepare_anchor_capacity,
        samples_anchors=True,
        min_anchor=1,
        anchor_span=3,
        capture_method="dflash",
        minimum_loss_tokens=3,
        loss_mask_filter=has_dmtp_supervised_tokens,
        dataloader_workers=8,
        liger_by_default=True,
    ),
    architectures=("DMTPDraftModel",),
    inputs=("input_ids", "hidden_states", "mtp_hidden_states", "loss_mask"),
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
class DMTPObjective:
    num_anchors: int = 512
    teacher_metrics: bool = False
    metric_top_k: int = 16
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

    #: Options that only select what is logged; not part of the resume record.
    logging_options = ("teacher_metrics", "metric_top_k")
    default_loss = TokenLoss(kind="ce")
    default_weighting_options = ("loss_decay_gamma",)

    @property
    def default_weighting(self):
        return decay_weighting(self.loss_decay_gamma)

    def __post_init__(self):
        check_options(
            counts={"num_anchors": self.num_anchors, "metric_top_k": self.metric_top_k},
            positive={"loss_decay_gamma": self.loss_decay_gamma},
        )
        validate_selector_options(self)

    def selector_scale(self, step, total_steps):
        return selector_scale(self, step, total_steps)

    def validate_model(self, draft_model, *, loss=None) -> None:
        """Refuse selector loss/options when the draft has no candidate_selector."""
        if draft_model.candidate_selector is not None:
            return
        if has_selector_options(self):
            raise ValueError(
                "selector objective options require a DMTPDraftModel with "
                "candidate_selector (set spec_config.selector_rank and selector_top_k)"
            )
        from specforge.config.schema import LossConfig

        parsed = LossConfig.model_validate(loss or {})
        selector_term = parsed.terms.get("selector")
        if selector_term is not None:
            dumped = selector_term.model_dump(exclude_unset=True)
            if dumped.get("coefficient", 1.0) != 0 or set(dumped) - {"coefficient"}:
                raise ValueError(
                    "training.loss.terms.selector requires a DMTPDraftModel with "
                    "candidate_selector"
                )

    def __call__(self, runtime, batch, *, step=0, total_steps=None, **context):
        model = runtime.draft_model
        spec = model.config.draft.spec_config
        block = spec.block
        blocks = prepare_blocks(
            model.config.draft,
            batch,
            num_anchors=self.num_anchors,
            input_offset=block.input_offset,
            label_offset=block.input_offset,
            context_offset=spec.context_end_offset,
            known_prefix_tokens=block.known_prefix_tokens,
            min_anchor=1,
            anchor_span=3,
        )
        mtp = gather(
            batch["mtp_hidden_states"],
            blocks.anchors + 1 + spec.mtp_features.token_offset,
        )
        output = model(
            blocks.input_ids,
            batch["hidden_states"],
            blocks.layer_inputs,
            mtp_features=mtp,
            block_keep_mask=blocks.keep,
            output_logits=False,
        )
        selector = model.candidate_selector
        projection = (
            LinearProjection(model.project, model.lm_head)
            if model.unary_logits_transform_is_identity()
            else None
        )

        if selector is None:

            def compute(calc):
                calc.run((0,))
                report_token_loss(calc)
                calc.numerators[1] = calc.numerators[0].new_zeros(())

            predictions = runtime.block_predictions(
                output,
                blocks,
                batch,
                compute=compute,
                plan=LossPlan((LossTerm(), LossTerm("selector", 0.0))),
                projection=projection,
            )
            selector_alpha = None
        else:
            scale = self.selector_scale(step, total_steps)
            compute = selector_compute(
                selector,
                top_k=spec.selector_top_k,
                stop_gradient=self.selector_stop_gradient,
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
            coefficient = runtime.loss_configuration.terms["selector"].coefficient
            selector_alpha = coefficient * scale if coefficient > 0 else None

        chunk_size = block_chunk_size(batch)
        return PredictionBatch(
            (predictions,),
            diagnostics=block_diagnostics(
                runtime,
                predictions,
                blocks,
                enabled=context.get("collect_detailed_metrics", True),
                chunk_size=chunk_size,
                teacher_metrics=self.teacher_metrics,
                top_k=self.metric_top_k,
                selector=selector,
                selector_alpha=selector_alpha,
                metric_prefix="dmtp",
                selector_prefix="dmtp",
                length_tag="t1_conditioned_",
                walk_step=2,
                prediction_start=block.known_prefix_tokens,
            ),
            chunk_size=chunk_size,
        )
