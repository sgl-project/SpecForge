"""DFlash explicit-token cross entropy over anchored proposals."""

from dataclasses import dataclass

from ..base import check_options
from ..configuration import LossDefinition
from ..diagnostics import (
    accepted_length_tag,
    block_diagnostics,
    diagnostic_requirements,
    report_token_loss,
)
from ..inputs import prepare_anchor_capacity, prepare_blocks
from ..losses import TokenLoss, decay_weighting
from ..moe_balance import BalancedObjective
from ..plan import LossTerm
from ..predictions import PredictionBatch, block_chunk_size
from ..projection import LinearProjection
from ..registry import TrainingRequirements, register_protocol

COMMON_MODULES = ("backbone", "fusion", "embed_tokens", "lm_head")


@register_protocol(
    "dflash",
    resolve_requires=diagnostic_requirements,
    training=TrainingRequirements(
        host_inputs=prepare_anchor_capacity,
        samples_anchors=True,
        capture_method="dflash",
        dataloader_workers=8,
        liger_by_default=True,
    ),
    architectures=("DFlashDraftModel",),
    inputs=("input_ids", "hidden_states", "loss_mask"),
    provides=(
        "logits",
        "labels",
        "teacher_logits",
        "chain_positions",
        "acceptance_chain",
        "expert_routing",
    ),
    trains=COMMON_MODULES + ("mtp_fusion",),
)
@dataclass
class DFlashObjective(BalancedObjective):
    num_anchors: int = 512
    teacher_metrics: bool = False
    metric_top_k: int = 16
    loss_decay_gamma: float | None = None

    #: Options that only select what is logged; not part of the resume record.
    logging_options = ("teacher_metrics", "metric_top_k")
    default_loss = TokenLoss(kind="ce")
    default_weighting_options = ("loss_decay_gamma",)

    @property
    def loss_terms(self):
        return {
            "token": LossDefinition(self.default_loss),
            # The MoE balance term, off by default (ObjectiveModel.balanced_plan).
            "moe_balance": LossDefinition(TokenLoss("value"), coefficient=0.0),
        }

    @property
    def default_weighting(self):
        return decay_weighting(self.loss_decay_gamma)

    def __post_init__(self):
        check_options(
            counts={"num_anchors": self.num_anchors, "metric_top_k": self.metric_top_k},
            positive={"loss_decay_gamma": self.loss_decay_gamma},
        )

    def __call__(self, runtime, batch, **context):
        model = runtime.draft_model
        protocol = model.config.draft.spec_config.protocol
        blocks = prepare_blocks(
            model.config.draft,
            batch,
            num_anchors=self.num_anchors,
        )
        output = model(
            blocks.input_ids,
            batch["hidden_states"],
            blocks.layer_inputs,
            mtp_features=blocks.mtp_features,
            output_logits=False,
        )

        def compute(calc):
            calc.run()
            report_token_loss(calc)

        plan, term_values, statistics = runtime.balanced_plan(
            (LossTerm(),), output, blocks.kept_tokens, context
        )
        predictions = runtime.block_predictions(
            output,
            blocks,
            batch,
            compute=compute,
            projection=LinearProjection(model.project, model.lm_head),
            plan=plan,
            term_values=term_values,
        )
        chunk_size = block_chunk_size(batch)
        return PredictionBatch(
            (predictions,),
            statistics=statistics,
            diagnostics=block_diagnostics(
                runtime,
                predictions,
                blocks,
                enabled=context.get("collect_detailed_metrics", True),
                chunk_size=chunk_size,
                teacher_metrics=self.teacher_metrics,
                top_k=self.metric_top_k,
                walk_step=protocol.step_offset,
                prediction_start=protocol.prediction_start,
                length_tag=accepted_length_tag(protocol),
            ),
            chunk_size=chunk_size,
        )
