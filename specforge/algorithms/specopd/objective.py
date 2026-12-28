"""Explicit SpecOPD training step using canonical DFlash inputs."""

import hashlib
import math

import torch
from torch import nn

from specforge.algorithms.objectives.inputs import prepare_blocks
from specforge.training.contracts import PartitionHints, ProgramSpec

from .bounded import bounded_tree_objective
from .reference import eos_ids


class DFlashSpecOPD(nn.Module):
    """Return additive E2E-TV terms for a batch of unpacked reference features."""

    def __init__(
        self,
        draft_model,
        target_model,
        *,
        num_anchors,
        temperature,
        eos_token_id,
        greedy_proposals=False,
    ):
        super().__init__()
        config = draft_model.config.draft
        if (
            config.architecture != "DFlashDraftModel"
            or config.spec_config.mtp is not None
        ):
            raise ValueError("SpecOPD requires DFlash without MTP conditioning")
        if (
            config.spec_config.protocol.label_offset
            or config.draft_vocab_size != config.vocab_size
        ):
            raise ValueError("SpecOPD requires unshifted, full-vocabulary DFlash")
        if type(num_anchors) is not int or num_anchors < 1:
            raise ValueError("num_anchors must be a positive integer")
        if (
            type(temperature) not in (float, int)
            or not math.isfinite(temperature)
            or temperature <= 0
        ):
            raise ValueError("temperature must be finite and positive")
        if type(greedy_proposals) is not bool:
            raise ValueError("greedy_proposals must be boolean")
        if target_model.head.weight.shape[0] != config.vocab_size:
            raise ValueError("teacher and draft vocabularies must match")
        self.eos_token_id = eos_ids(eos_token_id, config.vocab_size)
        self.num_anchors = num_anchors
        self.temperature = temperature
        self.greedy_proposals = greedy_proposals
        self.draft_model = draft_model
        self.target_model = target_model.requires_grad_(False).eval()

        self.delayed_scales = None
        for name in config.target_bindings:
            if any(p.requires_grad for p in getattr(draft_model, name).parameters()):
                raise ValueError(f"bind and freeze {name} before training")
        self.frozen_modules = (self.target_model,) + tuple(
            getattr(draft_model, name) for name in config.target_bindings
        )
        self.spec = ProgramSpec(
            name="specopd",
            inputs=("input_ids", "hidden_states", "loss_mask"),
            reduction="microbatch",
            partition=PartitionHints(
                blocks=tuple(sorted(draft_model._no_split_modules))
            ),
        )

    def train(self, mode=True):
        super().train(mode)
        self.target_model.eval()
        return self

    def host_inputs(self, tensors, *, sample_ids, epoch):
        # The runner only places tensors. Carry a stable opaque sequence identity
        # without storing mutable per-batch state on the module.
        if not sample_ids or any(
            not isinstance(key, str) or not key for key in sample_ids
        ):
            raise ValueError("expected nonempty string sample IDs")
        return {
            "specopd_ids": torch.tensor(
                [list(hashlib.sha256(key.encode()).digest()) for key in sample_ids],
                dtype=torch.uint8,
            )
        }

    def draft_state(self, state):
        keys = set(dict(self.draft_model.named_parameters())) | set(
            dict(self.draft_model.named_buffers())
        )
        return {
            key.removeprefix("draft_model."): value
            for key, value in state.items()
            if key.startswith("draft_model.")
            and key.removeprefix("draft_model.") in keys
        }

    def kernel_record(self):
        return {}

    def replay_arguments(self, replay_values, *, prepass=False):
        return {}

    def apply_statistics(self, values):
        return {}

    def forward(
        self,
        batch,
        *,
        step,
        total_steps=None,
        collect_detailed_metrics=False,
        generator=None,
        sample_ids=None,
    ):
        if sample_ids is None:
            sample_ids = [bytes(row).hex() for row in batch["specopd_ids"].tolist()]
        ids = batch["input_ids"]
        if "position_ids" in batch or "anchors" in batch:
            raise ValueError("SpecOPD samples its own anchors on unpacked sequences")
        padding = batch.get("attention_mask")
        if padding is not None and (
            padding.shape != ids.shape
            or (padding[:, 1:].bool() & ~padding[:, :-1].bool()).any()
        ):
            raise ValueError("SpecOPD requires right-padded input")
        blocks = prepare_blocks(
            self.draft_model.config.draft,
            batch,
            num_anchors=self.num_anchors,
            prefix=True,
        )
        hidden = self.draft_model(
            blocks.input_ids,
            batch["hidden_states"]
            .detach()
            .to(self.draft_model.embed_tokens.weight.dtype),
            blocks.layer_inputs,
            output_logits=False,
        ).hidden_states
        result = bounded_tree_objective(
            self.draft_model,
            self.target_model,
            hidden,
            blocks,
            batch,
            sample_ids=sample_ids,
            policy_step=step,
            temperature=self.temperature,
            eos_token_id=self.eos_token_id,
            generator=generator,
            greedy_proposals=self.greedy_proposals,
        )
        if self.training:
            result.terms = ((1.0, result.numerator, result.denominator),)
        return result
