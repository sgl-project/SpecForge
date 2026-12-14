"""Teacher h[t-1] and token[t] predict token[t+1]."""

from dataclasses import dataclass

import torch

from specforge.config.draft._validation import finite_number, positive_int

from ..base import check_options
from ..inputs import gather, sequence_inputs, valid_tokens
from ..losses import TokenLoss
from ..plan import LossPlan, LossTerm
from ..predictions import PredictionBatch
from ..projection import LinearProjection
from ..registry import TrainingRequirements, register_protocol
from .dflash import COMMON_MODULES


def rollout_layout(batch, spec, num_steps):
    """Align input and label positions to the original sequence at every depth."""
    ids = batch["input_ids"]
    steps = torch.arange(num_steps, device=ids.device)[:, None]
    positions = steps + torch.arange(1, ids.shape[1], device=ids.device)
    positions = positions.expand(ids.shape[0], -1, -1)
    padding = batch.get("attention_mask", torch.ones_like(ids, dtype=torch.bool))
    active = (positions < ids.shape[1]) & gather(padding, positions).bool()
    labels = positions + spec.prediction_token_offset
    supervised = active & (labels < ids.shape[1]) & gather(valid_tokens(batch), labels)
    return positions, active, labels, supervised


def prepare_supervised_rows(batch, config, *, num_steps=1):
    """Select each depth's projection rows before moving the batch to CUDA."""
    *_, supervised = rollout_layout(batch, config.spec_config, num_steps)
    return {
        supervised_rows_key(depth): mask.flatten().nonzero().flatten()
        for depth, mask in enumerate(supervised.unbind(1))
    }


def supervised_rows_key(depth):
    return "mtp_supervised_rows" if depth == 0 else f"mtp_supervised_rows_{depth}"


@register_protocol(
    "mtp",
    training=TrainingRequirements(
        capture_method="dflash",
        explicit_initialization=True,
        attention_backends=frozenset({"eager", "sdpa"}),
    ),
    architectures=("MTPDraftModel",),
    inputs=("input_ids", "target_last_hidden_states", "loss_mask"),
    provides=("logits", "labels", "teacher_logits"),
    trains=COMMON_MODULES,
)
@dataclass
class MTPObjective:
    default_loss = TokenLoss(kind="ce")
    objective_chunk_size: int = 4096
    num_steps: int = 1
    depth_decay: float = 0.8

    def __post_init__(self):
        check_options(zero_counts={"objective_chunk_size": self.objective_chunk_size})
        positive_int("num_steps", self.num_steps)
        finite_number("depth_decay", self.depth_decay)
        if not 0 <= self.depth_decay <= 1:
            raise ValueError("depth_decay must be in [0, 1]")

    def prepare_host_inputs(self, batch, config):
        return prepare_supervised_rows(batch, config, num_steps=self.num_steps)

    def __call__(self, runtime, batch, **context):
        return PredictionBatch(
            self.rollout(runtime, batch),
            reduction="sum_means" if self.num_steps > 1 else "tokens",
            chunk_size=self.objective_chunk_size,
        )

    def rollout(self, runtime, batch):
        model = runtime.draft_model
        config = model.config.draft
        spec = config.spec_config
        ids = batch["input_ids"]
        if "lengths" in batch and batch["lengths"].numel() > ids.shape[0]:
            raise ValueError("MTP requires unpacked sequences")

        position_ids = batch.get("position_ids")
        if position_ids is not None and position_ids.shape != ids.shape:
            raise ValueError("position_ids must align with input_ids")

        positions, active, labels, supervised = rollout_layout(
            batch, spec, self.num_steps
        )
        seed = positions[:, 0]
        causal = seed[:, :, None] >= seed[:, None, :]
        history = causal & active[:, 0, None, :]
        same_chain = (
            torch.eye(seed.shape[-1], device=ids.device, dtype=torch.bool)
            if self.num_steps > 1
            else None
        )
        hidden = gather(
            batch["target_last_hidden_states"], seed + spec.feature_token_offset
        ).to(dtype=model.embed_tokens.weight.dtype)
        prefix = None
        projection = LinearProjection(model.project, model.lm_head)
        for depth, query in enumerate(positions.unbind(1)):
            if depth:
                # Apart from the causal seed, each depth contributes one key
                # per chain. The diagonal links only matching chain anchors.
                history = torch.cat(
                    (history, same_chain & active[:, depth, None, :]), dim=-1
                )
            entries = sequence_inputs(
                config,
                query,
                history & active[:, depth, :, None],
                key_positions=positions[:, : depth + 1].flatten(1),
                rotary_positions=(
                    gather(position_ids, query) if position_ids is not None else None
                ),
            )
            output = model(
                gather(ids, query),
                hidden,
                entries,
                output_logits=False,
                kv_prefix=prefix,
                output_kv=depth + 1 < self.num_steps,
            )
            hidden = output.hidden_states
            if depth + 1 < self.num_steps:
                prefix = output.kv.prepend(prefix)

            label_positions = labels[:, depth]
            weights = supervised[:, depth]
            predictions = runtime.predictions(
                hidden,
                batch,
                label_positions - 1,
                labels=gather(ids, label_positions),
                projection=projection,
                mask=weights.float(),
                positions=torch.full_like(query, depth),
                accuracy_name=f"acc_{depth}" if self.num_steps > 1 else "acc",
                acceptance_slots=(
                    torch.ones(1, dtype=torch.bool, device=ids.device)
                    if self.num_steps == 1
                    else None
                ),
                plan=LossPlan((LossTerm(coefficient=self.depth_decay**depth),)),
            )
            rows = batch.get(supervised_rows_key(depth))
            if rows is None:
                rows = weights.flatten().nonzero().flatten()
            # Empty projections keep every trained parameter in the graph.
            yield predictions.select(rows)
