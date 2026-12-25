"""DSpark CE/L1 distillation and acceptance-confidence supervision."""

from dataclasses import dataclass
from functools import partial

import torch

from specforge.algorithms.metrics.dspark import measure

from ..base import check_options
from ..configuration import LossDefinition
from ..diagnostics import accepted_length_tag, prediction_diagnostics
from ..inputs import prepare_anchor_capacity, prepare_blocks
from ..losses import TokenLoss, decay_weighting
from ..plan import LossPlan, LossTerm
from ..predictions import PredictionBatch, block_chunk_size
from ..registry import TrainingRequirements, register_protocol
from .dflash import COMMON_MODULES


def validate_packed_draft(config):
    from specforge.config.draft.attention import GQASpec
    from specforge.config.draft.mlp import DenseFFNSpec

    if (
        config.architecture != "DSparkDraftModel"
        or config.spec_config.mtp_conditioning is not None
        or config.vocab_size != config.draft_vocab_size
        or config.conv_configs
        or any(type(node) is not GQASpec for node in config.attention_configs.values())
        or any(
            not isinstance(node, DenseFFNSpec) for node in config.mlp_configs.values()
        )
    ):
        raise ValueError(
            "multipack requires full-vocabulary dense GQA DSpark without MTP or convolution"
        )


@register_protocol(
    "dspark",
    training=TrainingRequirements(
        host_inputs=prepare_anchor_capacity,
        samples_anchors=True,
        supports_sequence_parallel=True,
        attention_backends=frozenset({"eager", "sdpa", "flex_attention", "usp"}),
        capture_method="dspark",
        dataloader_workers=8,
    ),
    requires=("teacher_logits",),
    architectures=("DSparkDraftModel",),
    inputs=("input_ids", "hidden_states", "target_last_hidden_states", "loss_mask"),
    provides=(
        "logits",
        "labels",
        "teacher_logits",
        "chain_positions",
        "acceptance_chain",
        "expert_routing",
    ),
    trains=COMMON_MODULES + ("mtp_fusion", "markov_head", "confidence_head"),
)
@dataclass
class DSparkObjective:
    num_anchors: int = 512
    loss_decay_gamma: float | None = None

    @property
    def loss_terms(self):
        return {
            "token": LossDefinition(self.default_loss),
            "confidence": LossDefinition(
                TokenLoss("bce"), modules=("confidence_head",)
            ),
            "moe_balance": LossDefinition(
                TokenLoss("value"), coefficient=0.0, in_plan=False
            ),
        }

    default_weighting_options = ("loss_decay_gamma",)

    @property
    def default_weighting(self):
        return decay_weighting(self.loss_decay_gamma)

    default_loss = TokenLoss("ce_l1", {"ce_weight": 0.1, "l1_weight": 0.9})

    def __post_init__(self):
        check_options(
            counts={"num_anchors": self.num_anchors},
            positive={"loss_decay_gamma": self.loss_decay_gamma},
        )

    def __call__(self, runtime, batch, **context):
        model = runtime.draft_model
        spec = model.config.draft.spec_config
        protocol = spec.protocol
        shared = "sample_lengths" in batch
        if shared:
            validate_packed_draft(model.config.draft)
        if shared and (
            runtime.anchor_sampling != "host" or runtime.attention_backend != "sdpa"
        ):
            raise ValueError("packed DSpark requires host anchor sampling and sdpa")
        blocks = prepare_blocks(
            model.config.draft,
            batch,
            num_anchors=self.num_anchors,
            prefix=True,
            shared_anchors=shared,
            context_window=spec.context_window,
            sequence_parallel=runtime.sequence_parallel,
        )
        output = model(
            blocks.input_ids,
            batch["hidden_states"],
            blocks.layer_inputs,
            predecessor_ids=blocks.predecessors.flatten(1),
            mtp_features=blocks.mtp_features,
            output_logits=False,
        )

        def compute(calc):
            calc.run((0,))
            confidence = calc.outputs()["confidence_scores"]
            if confidence is None:
                calc.add(1, calc.weights.new_zeros(calc.weights.shape))
                return
            with torch.no_grad():
                distance = calc.statistics.get(0, {}).get("teacher_l1")
                if distance is None:
                    distance = calc.evaluate(
                        "distance",
                        TokenLoss(kind="ce"),
                        calc.outputs()["logits"],
                        calc.labels,
                        teacher=calc.teacher,
                        return_teacher_l1=True,
                        term_index=0,
                    ).statistics["teacher_l1"]
                acceptance = (1 - distance / 2).clamp(0, 1)
            values = calc.evaluate_term(1, confidence, acceptance).values
            calc.add(1, values)

        projection_inputs = {"predecessor_ids": blocks.predecessors}
        if output.pre_norm_hidden_states is not None:
            # [batch, blocks, slots, hidden]: chunks keep whole blocks, as the hidden states do.
            projection_inputs["pre_norm_hidden"] = (
                output.pre_norm_hidden_states.unflatten(
                    1, blocks.predecessors.shape[1:]
                )
            )
        predictions = runtime.block_predictions(
            output,
            blocks,
            batch,
            projection_inputs=projection_inputs,
            compute=compute,
            plan=LossPlan(
                (
                    LossTerm(),
                    LossTerm(
                        "confidence",
                    ),
                )
            ),
            requires=frozenset({"teacher_logits"}),
            default_loss=self.default_loss,
            ordered_unit_chains=True,
        )
        chunk_size = block_chunk_size(batch)
        aux_losses, statistics = runtime.collect_balancing(output, blocks.kept_tokens)
        diagnostics = prediction_diagnostics(
            runtime,
            predictions,
            blocks,
            partial(
                measure,
                pred_slice=protocol.prediction_slice,
                base_step=protocol.step_offset,
                length_tag=accepted_length_tag(protocol),
            ),
            enabled=context.get("collect_detailed_metrics", True),
            chunk_size=chunk_size,
            slots=protocol.candidate_slice,
            step_offset=protocol.step_offset,
            length_tag=accepted_length_tag(protocol),
        )
        if shared and diagnostics is not None:
            diagnostics = partial(
                _packed_metrics, diagnostics, batch["pack_coverage"], blocks.weights
            )
        return PredictionBatch(
            (predictions,),
            aux_losses=aux_losses,
            statistics=statistics,
            diagnostics=diagnostics,
            chunk_size=chunk_size,
        )


def _packed_metrics(diagnostics, coverage, weights):
    ratios, sums = diagnostics()
    covered, total, short_covered, short = coverage.float().unbind()
    ratios["pack/document_coverage"] = (covered, total)
    ratios["pack/short_coverage"] = (short_covered, short)
    sums["pack/anchors"] = weights.new_tensor(weights.shape[1])
    sums["pack/supervised_slots"] = weights.sum()
    return ratios, sums
