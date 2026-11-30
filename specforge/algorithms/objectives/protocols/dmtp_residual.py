"""Dual-anchor DMTP reuses DFlash2's suffix CE and selector objective."""

from specforge.data.loss_mask import has_consecutive_supervised_tokens

from ..diagnostics import diagnostic_requirements
from ..inputs import gather, prepare_anchor_capacity, prepare_blocks
from ..registry import TrainingRequirements, register_protocol
from .dflash import COMMON_MODULES
from .dflash2 import DFlash2Objective


@register_protocol(
    "dmtp_residual",
    resolve_requires=diagnostic_requirements,
    runtime_name="dflash",
    training=TrainingRequirements(
        host_inputs=prepare_anchor_capacity,
        samples_anchors=True,
        capture_method="dflash",
        minimum_loss_tokens=2,
        loss_mask_filter=has_consecutive_supervised_tokens,
        dataloader_workers=8,
        liger_by_default=True,
    ),
    architectures=("DMTPResidualDraftModel",),
    inputs=("input_ids", "hidden_states", "mtp_hidden_states", "loss_mask"),
    provides=(
        "logits",
        "labels",
        "teacher_logits",
        "chain_positions",
        "acceptance_chain",
    ),
    trains=COMMON_MODULES + ("candidate_selector", "mtp_residual"),
)
class DMTPResidualObjective(DFlash2Objective):
    def forward_blocks(self, runtime, batch):
        model = runtime.draft_model
        blocks = prepare_blocks(
            model.config.draft,
            batch,
            num_anchors=self.num_anchors,
            known_prefix_tokens=2,
            min_anchor=1,
        )
        # Capture row a consumes A=x[a] and predicts T1=x[a+1]. Megatron's
        # native array stores this same feature at a-1; capture has shifted it.
        mtp = gather(batch["mtp_hidden_states"], blocks.anchors)
        output = model(
            blocks.input_ids,
            batch["hidden_states"],
            blocks.layer_inputs,
            mtp_features=mtp,
            block_keep_mask=blocks.keep,
            output_logits=False,
        )
        return blocks, output
