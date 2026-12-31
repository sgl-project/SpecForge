"""Objective contracts and the composite module executed by distributed training."""

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

import torch
from torch import Tensor, nn


@dataclass
class ObjectiveResult:
    numerator: Tensor
    denominator: Tensor
    ratios: dict[str, tuple[Tensor, Tensor]] = field(default_factory=dict)
    sums: dict[str, Tensor] = field(default_factory=dict)
    #: This rank's sums of each statistic the objective needs pooled over a
    #: window, by name: replay statistics in a prepass, or declared
    #: ``after_step_statistics`` in a training forward.
    statistics: dict[str, Tensor] = field(default_factory=dict)
    #: Under the ``microbatch`` reduction, in training: every loss term as
    #: ``(coefficient, numerator, denominator)``, the last two this rank's.
    #: The numerator and denominator above then hold the loss with every term
    #: normalized on this rank alone. A term's denominator has the same dtype
    #: on every rank, a rank without supervised tokens included: the ranks
    #: reduce it together.
    terms: tuple[tuple[float, Tensor, Tensor], ...] = ()

    @property
    def loss(self):
        """Return this rank's local loss.

        Under ``microbatch`` reduction, the step runner computes the backward
        loss from :attr:`terms` using globally pooled denominators, so reading
        this property on one rank reports only that rank's local value.
        """
        return self.numerator / self.denominator.where(self.denominator > 0, 1)


class SequenceParallelGroups(Protocol):
    """The sequence-parallel axis an objective model is built with.

    Ranks of one group share a sequence, not samples. The training side builds
    the value; a protocol reads these members and nothing else of it.
    """

    #: Group of the ring-attention exchange.
    ring_group: Any
    #: Group of the Ulysses all-to-all.
    ulysses_group: Any
    #: The ranks that share one sequence: the product of the two.
    sequence_group: Any

    @property
    def size(self) -> int:
        """Number of ranks one sequence is split over."""

    @property
    def rank(self) -> int:
        """This rank's position in ``sequence_group``."""

    def all_reduce_sum(self, tensor: Tensor) -> Tensor:
        """Sum a detached tensor over the ranks of one sequence."""

    def reduce_statistics(self, accepted, count, denominator):
        """Sum detached loss statistics over the ranks of one sequence."""

    def all_gather_sequence(self, tensor: Tensor, *, dim: int = 1) -> Tensor:
        """Gather equal-length sequence shards along ``dim`` over one sequence."""

    def broadcast_anchors(self, anchors: Tensor, keep: Tensor) -> tuple[Tensor, Tensor]:
        """Broadcast device-sampled global anchors from SP rank 0."""

    def gather_sharded_rows(
        self, local_sequence: Tensor, local_positions: Tensor
    ) -> Tensor:
        """Gather rows at global ``local_positions`` from a sequence-sharded tensor."""


def validate_anchor_sampling(name, training, anchor_sampling, anchor_seed):
    """Refuse an anchor sampling an objective cannot honour, before any work.

    Args:
        name: The objective's name, for messages.
        training: Its ``TrainingRequirements``.
        anchor_sampling: "device" or "host".
        anchor_seed: The run's seed for host draws.
    """
    if anchor_sampling not in ("device", "host"):
        raise ValueError(f"unknown anchor_sampling: {anchor_sampling!r}")
    if anchor_sampling == "device":
        return
    if not training.samples_anchors:
        raise ValueError(
            f"objective {name!r} samples no block anchors; "
            "anchor_sampling='host' applies to block objectives only"
        )
    from .inputs import prepare_anchor_capacity

    if training.host_inputs not in (None, prepare_anchor_capacity):
        raise ValueError(
            f"objective {name!r} derives host inputs besides the anchor capacity; "
            "host-drawn anchors would replace them"
        )
    if anchor_seed is None:
        raise ValueError("anchor_sampling='host' needs the run's anchor_seed")


class ObjectiveModel(nn.Module):
    """One wrapped forward includes the draft and every differentiable loss path.

    Teacher features are immutable batch data. The frozen head only projects
    them; this module never runs a target model or owns optimizer/checkpoint I/O.
    """

    def __init__(
        self,
        draft_model,
        objective,
        target_head=None,
        *,
        registration=None,
        name=None,
        loss_configuration,
        weighting=None,
        frozen_parameters=(),
        execution=None,
        frozen_modules=(),
        attention_backend=None,
        sequence_parallel: Optional[SequenceParallelGroups] = None,
        anchor_sampling="device",
        anchor_seed=None,
        has_media: bool = False,
        after_step_statistics=(),
        statistics=None,
    ):
        super().__init__()
        from .execution_options import LossExecution
        from .implementations.registry import ExecutionSelection

        self.execution = execution or LossExecution()
        self.loss_implementations = ExecutionSelection()
        self.draft_model = draft_model
        self.statistics = statistics
        self.objective = objective
        self.registration = registration
        self.objective_name = name
        self.target_head = target_head
        self.loss_configuration = loss_configuration
        self.weighting = weighting
        self.frozen_parameters = tuple(frozen_parameters)
        # Frozen modules a runner neither shards nor optimizes: target tables
        # used only inside the loss, as whoever built this model declared them.
        # Each once: the teacher may be the draft's own bound head.
        self.frozen_modules = tuple(dict.fromkeys(frozen_modules))
        own = {id(module) for module in self.modules()}
        strangers = [
            type(module).__name__
            for module in self.frozen_modules
            if id(module) not in own
        ]
        if strangers:
            raise ValueError(
                f"frozen_modules holds modules this model does not: {strangers}"
            )
        # Additive statistics emitted on training forwards and delivered after
        # the optimizer update succeeds (e.g. MoE expert counts for bias updates).
        declared_after_step = (
            registration.training.after_step_statistics
            if registration is not None
            else ()
        )
        objective_statistics = (*declared_after_step, *after_step_statistics)
        names = (
            *objective_statistics,
            *(() if statistics is None else (statistics.statistic,)),
        )
        if len(set(names)) != len(names):
            raise ValueError(f"after_step_statistics declared more than once: {names}")
        if objective_statistics and not hasattr(objective, "apply_statistics"):
            raise TypeError(
                f"objective {name!r} declares after_step_statistics "
                f"{objective_statistics} and defines no apply_statistics to receive them"
            )
        self.after_step_statistics = names
        # The attention backend the run trains with, and the process groups of
        # its sequence-parallel axis when it has one. A protocol that takes
        # either reads it here; both are fixed for the model's lifetime.
        self.attention_backend = attention_backend
        self.sequence_parallel = sequence_parallel
        # Where block anchors are drawn: "device" from the global generator in
        # the forward, "host" before placement from (anchor_seed, sample id,
        # epoch). Also fixed for the model's lifetime.
        self.anchor_sampling = anchor_sampling
        self.anchor_seed = anchor_seed
        if type(has_media) is not bool:
            raise TypeError("has_media must be a bool")
        self.has_media = has_media
        if target_head is not None:
            target_head.requires_grad_(False)
            target_head.eval()

    def adopt_recorded_execution(self, recorded):
        """Continue a resumed run with the fused setting its checkpoint recorded.

        An unset ``fused`` has no request of its own, so on resume it takes the
        recorded one: a run written with the reference formulas is not moved to
        optimized kernels by resuming it, and the other way round. An explicit
        setting is left alone and compared as it is.

        Args:
            recorded: The checkpoint's execution record, or None when it has none.

        Returns:
            The execution record this run now has.
        """
        from dataclasses import asdict, replace

        if (
            self.execution.fused is None
            and isinstance(recorded, dict)
            and recorded.get("fused") is not None
        ):
            self.execution = replace(self.execution, fused=recorded["fused"])
        return asdict(self.execution)

    def train(self, mode=True):
        super().train(mode)
        if self.target_head is not None:
            self.target_head.eval()
        return self

    def predictions(
        self,
        hidden,
        batch,
        teacher_positions,
        *,
        mask,
        labels=None,
        positions=None,
        unit_size=1,
        chain_ids=None,
        sequence_ids=None,
        projection_inputs=None,
        context_inputs=None,
        projection=None,
        **options,
    ):
        """Align algorithm output and supervision into deferred prediction units.

        Args:
            hidden: Backbone hidden states, with hidden size in the last dimension.
            batch: Captured batch tensors; teacher logits or hidden states are optional.
            teacher_positions: Indices used to gather teacher supervision.
            mask: Supervision weights/eligibility aligned with the prediction positions.
            labels: Optional hard token targets aligned with mask.
            positions: Optional position/depth values used by weighting.
            unit_size: Number of positions in each indivisible projection unit.
            chain_ids: Optional acceptance-chain IDs broadcastable to the unit layout.
            sequence_ids: Optional source-sequence IDs broadcastable to mask.
            projection_inputs: Extra aligned tensors passed to the projection.
            context_inputs: Extra aligned tensors consumed by the chunk computation.
            projection: Optional adapter; defaults to the draft's ordinary project.
            **options: Remaining Predictions fields, such as plan and denominator.

        Returns:
            Predictions with tensors aligned to [units, positions, ...]. Draft
            projection is deferred; teacher data is gathered but not projected.
        """
        from .inputs import gather
        from .predictions import Predictions, Teacher
        from .projection import Projection

        def align(value):
            return value.reshape(-1, unit_size, *value.shape[mask.ndim :])

        sharded_teacher = options.pop("sharded_teacher", False)
        if (
            sharded_teacher
            and self.sequence_parallel is not None
            and self.sequence_parallel.size > 1
        ):
            _gather_teacher = self.sequence_parallel.gather_sharded_rows
        else:
            _gather_teacher = gather

        teacher = None
        if "target_logits" in batch:
            teacher = Teacher(
                align(
                    _gather_teacher(batch["target_logits"], teacher_positions)
                ).detach()
            )
        elif self.target_head is not None and "target_last_hidden_states" in batch:
            teacher = Teacher(
                align(
                    _gather_teacher(
                        batch["target_last_hidden_states"], teacher_positions
                    )
                ).detach(),
                self.target_head,
            )
        if positions is None:
            positions = torch.arange(unit_size, device=hidden.device)
        hidden = hidden.reshape(-1, unit_size, hidden.shape[-1])
        if chain_ids is None:
            chain_ids = torch.arange(hidden.shape[0], device=hidden.device)[:, None]
        if sequence_ids is None:
            sequence_ids = torch.arange(mask.shape[0], device=hidden.device).reshape(
                -1, *([1] * (mask.ndim - 1))
            )
        from .plan import LossPlan

        options["plan"] = self.loss_configuration.bind(options.get("plan", LossPlan()))
        return Predictions(
            hidden=hidden,
            projection=projection or Projection(self.draft_model.project),
            mask=mask.reshape(-1, unit_size),
            chain_ids=torch.broadcast_to(chain_ids, hidden.shape[:2]),
            sequence_ids=torch.broadcast_to(sequence_ids, mask.shape).reshape(
                -1, unit_size
            ),
            labels=None if labels is None else labels.reshape(-1, unit_size),
            positions=torch.broadcast_to(positions, mask.shape).reshape(-1, unit_size),
            teacher=teacher,
            projection_inputs={
                key: align(value) for key, value in (projection_inputs or {}).items()
            },
            context_inputs={
                key: align(value) for key, value in (context_inputs or {}).items()
            },
            **options,
        )

    def collect_balancing(
        self, output, keep
    ) -> tuple[dict[str, Any], dict[str, Tensor]]:
        """Compute active MoE aux losses and training after-step statistics."""
        if self.statistics is None:
            return {}, {}
        keep = keep.reshape(-1)
        coefficient = self.loss_configuration.aux_coefficients.get("moe_balance", 0.0)
        if coefficient:
            from .predictions import AuxLoss

            value, counts = self.statistics.balance(
                output, keep=keep, sequence_parallel=self.sequence_parallel
            )
            statistics = {self.statistics.statistic: counts} if self.training else {}
            return {"moe_balance": AuxLoss(value, coefficient)}, statistics
        if not self.training:
            return {}, {}
        return {}, {
            self.statistics.statistic: self.statistics.observe(output, keep=keep)
        }

    def block_predictions(
        self, output, blocks, batch, *, ordered_unit_chains=False, **options
    ):
        """Build deferred predictions for complete algorithm proposal blocks.

        Args:
            output: Draft forward output containing hidden_states.
            blocks: Prepared tokens, labels, masks and teacher positions.
            batch: Captured batch inputs used to gather teacher data.
            ordered_unit_chains: Certify that each flattened block is one complete
                chain in slot order, with sequence IDs indexing the source samples.
            **options: Projection, loss plan and other prediction overrides.

        Returns:
            Predictions preserving the configured number of model slots per block.
        """
        protocol = self.draft_model.config.draft.spec_config.protocol
        if type(ordered_unit_chains) is not bool:
            raise TypeError("ordered_unit_chains must be boolean")
        packed = "sample_lengths" in batch
        if packed:
            # Chain-based weightings normalize anchors within each document.
            options["sequence_ids"] = blocks.sequence_ids[..., None]
        if ordered_unit_chains:
            from .predictions import OrderedUnitChains

            options["ordered_unit_chains"] = OrderedUnitChains(
                batch["sample_lengths"].numel()
                if packed
                else batch["input_ids"].shape[0]
            )
        slots = protocol.num_model_slots
        slot_ids = torch.arange(slots, device=blocks.labels.device)
        # compared, not indexed: a host index list is a synchronizing copy
        acceptance_slots = torch.zeros_like(slot_ids, dtype=torch.bool)
        for position in protocol.candidate_positions:
            acceptance_slots |= slot_ids == position
        sp_active = (
            self.sequence_parallel is not None and self.sequence_parallel.size > 1
        )
        if sp_active and "reduce_statistics" not in options:
            options["reduce_statistics"] = self.sequence_parallel.reduce_statistics
        return self.predictions(
            output.hidden_states,
            batch,
            blocks.label_positions - 1,
            mask=blocks.weights,
            labels=blocks.labels,
            unit_size=slots,
            positions=slot_ids - protocol.prediction_positions[0],
            acceptance_slots=acceptance_slots,
            sharded_teacher=sp_active,
            **options,
        )

    def host_inputs(self, tensors, *, sample_ids, epoch):
        """Extra batch tensors the objective derives on the host, before placement.

        Args:
            tensors: The batch tensors, on the host.
            sample_ids: One ID per sample, including each document in a pack.
            epoch: The epoch the batch belongs to.
        """
        training = self.registration.training if self.registration else None
        sp_active = (
            self.sequence_parallel is not None and self.sequence_parallel.size > 1
        )
        if self.anchor_sampling == "host":
            # The anchors replace the anchor capacity, the only host input an
            # objective that samples anchors has (``validate_anchor_sampling``).
            from .inputs import host_anchor_inputs

            if epoch is None:
                raise ValueError("host-drawn anchors need the batch's epoch")
            protocol = self.draft_model.config.draft.spec_config.protocol
            anchor_tensors = tensors
            if sp_active:
                device = next(self.parameters()).device
                local_loss = tensors["loss_mask"].to(device)
                local_attn = (
                    tensors.get(
                        "attention_mask",
                        torch.ones_like(tensors["loss_mask"], dtype=torch.bool),
                    )
                    .bool()
                    .to(device)
                )
                packed = torch.stack((local_loss > 0.5, local_attn), dim=-1)
                gathered = self.sequence_parallel.all_gather_sequence(
                    packed, dim=1
                ).cpu()
                full_loss = gathered[..., 0].to(tensors["loss_mask"].dtype)
                full_attn = gathered[..., 1]
                anchor_tensors = {
                    "input_ids": torch.zeros(full_loss.shape, dtype=torch.long),
                    "loss_mask": full_loss,
                    "attention_mask": full_attn,
                }
            return host_anchor_inputs(
                anchor_tensors,
                num_anchors=self.objective.num_anchors,
                seed=self.anchor_seed,
                sample_ids=sample_ids,
                epoch=epoch,
                draws_per_anchor=training.draws_per_anchor,
                min_anchor=protocol.min_anchor,
                anchor_span=protocol.anchor_span,
            )
        if sp_active and training is not None and training.samples_anchors:
            # Global anchor capacity is determined after gathering the 1D mask across SP peers.
            return {}
        prepare = training.host_inputs if training else None
        return (
            {} if prepare is None else prepare(tensors, self.draft_model.config.draft)
        )

    @property
    def delayed_scales(self):
        return self.draft_model.delayed_scales

    def kernel_record(self):
        """The loss kernels resolved so far, by the group they compute."""
        return dict(self.loss_implementations.names)

    def draft_state(self, state):
        """The draft's entries of this module's state dict, under the draft's keys.

        A parameter the draft holds under several names is kept under its
        first name only.
        """
        seen, repeated = set(), set()
        for key, value in self.draft_model.named_parameters(remove_duplicate=False):
            if id(value) in seen:
                repeated.add(key)
            seen.add(id(value))
        prefix = "draft_model."
        return {
            key[len(prefix) :]: value
            for key, value in state.items()
            if key.startswith(prefix) and key[len(prefix) :] not in repeated
        }

    def replay_arguments(self, replay_values, *, prepass=False):
        """The forward's keyword argument that carries the declared window statistic.

        Zero in a prepass. In a replay, the ratio of the statistic's sums over
        the whole optimizer window and every rank, guarded against an empty
        denominator and detached. Otherwise None: the objective then uses the
        batch's own value. Empty for an objective without a statistic.

        A runner calls this outside its wrapper so the division runs in the
        precision the sums were pooled in, and hands the result to forward
        uncast.

        Args:
            replay_values: The pooled sums by statistic name; empty outside a
                replay.
            prepass: Whether the forward only collects the statistic.
        """
        statistic = (
            self.registration.training.window_statistic if self.registration else None
        )
        if statistic is None:
            return {}
        if prepass:
            value = torch.zeros((), device=next(self.parameters()).device)
        elif replay_values:
            numerator, denominator = replay_values[statistic.argument_name]
            denominator = denominator.where(denominator > 0, 1)
            value = (numerator / denominator).detach()
        else:
            value = None
        return {statistic.argument_name: value}

    def apply_statistics(self, values):
        """Apply pooled after-step statistics once an optimizer update succeeds.

        Issues no collective; every rank computes identical buffer updates
        before any checkpoint snapshot.
        """
        metrics = {}
        if self.statistics is not None and self.statistics.statistic in values:
            metrics.update(self.statistics.apply(values))
        if hasattr(self.objective, "apply_statistics"):
            extra = self.objective.apply_statistics(self, values)
            if extra:
                overlap = set(metrics) & set(extra)
                if overlap:
                    raise ValueError(
                        f"duplicate after-step statistic metrics: {sorted(overlap)}"
                    )
                metrics.update(extra)
        return metrics

    def forward(self, batch, *, step, total_steps, prepass=False, **context):
        """Run the objective on one batch.

        Args:
            batch: Captured batch tensors.
            step: Optimizer updates applied so far.
            total_steps: The schedule's horizon, or None.
            prepass: Collect the window statistic only: the result carries
                this rank's sums of it.
            **context: Passed to the objective, with what ``replay_arguments``
                returned for this call.
        """
        from .inputs import valid_tokens

        statistic = (
            self.registration.training.window_statistic if self.registration else None
        )
        packed_blocks = (
            "sample_lengths" in batch
            and self.registration is not None
            and self.registration.training.samples_anchors
        )
        valid_tokens(batch, min_length=1 if packed_blocks else 2)
        if self.anchor_sampling == "host":
            missing = {"anchors", "anchor_keep"} | (
                {"anchor_draws"}
                if self.registration.training.draws_per_anchor
                else set()
            )
            missing -= batch.keys()
            if missing:
                raise ValueError(
                    f"this model draws anchors on the host; the batch lacks "
                    f"{sorted(missing)}: pass it through host_inputs first"
                )
        # Detach capture tensors centrally, including offline MTP features.
        batch = {
            key: value.detach() if isinstance(value, Tensor) else value
            for key, value in batch.items()
        }
        dtype = self.draft_model.embed_tokens.weight.dtype
        for key in ("hidden_states", "mtp_hidden_states"):
            if key in batch:
                batch[key] = batch[key].to(dtype=dtype)
        if self.target_head is not None and "target_last_hidden_states" in batch:
            # the teacher projects in its head's dtype, whatever the records hold
            batch["target_last_hidden_states"] = batch["target_last_hidden_states"].to(
                dtype=self.target_head.weight.dtype
            )
        from .execution import execute_batch

        prepared = self.objective(
            self, batch, step=step, total_steps=total_steps, **context
        )
        if self.registration is not None:
            declared = self.registration.training.reduction
            if (prepared.reduction == "global_microbatch") != (
                declared == "microbatch"
            ):
                # In evaluation no runner is there to notice.
                raise ValueError(
                    f"{self.objective_name} declares the {declared!r} reduction and "
                    f"returned a {prepared.reduction!r} prediction batch"
                )
        expected_aux = self.loss_configuration.aux_coefficients
        actual_aux = {
            name: term.coefficient for name, term in prepared.aux_losses.items()
        }
        if actual_aux != expected_aux:
            raise ValueError(
                f"aux_losses {actual_aux} do not match configured terms {expected_aux}"
            )
        result = execute_batch(
            prepared,
            None,
            self.weighting,
            training=self.draft_model.training,
            execution=self.execution,
            selection=self.loss_implementations,
            sequence_parallel=self.sequence_parallel,
        )
        if prepared.diagnostics is not None:
            with torch.no_grad():
                ratios, sums = prepared.diagnostics()
            overlap = set(prepared.aux_losses) & set(ratios)
            if overlap:
                raise ValueError(
                    f"diagnostic ratios collide with aux losses: {sorted(overlap)}"
                )
            result.ratios.update(ratios)
            result.sums.update(sums)
        if self.training and not prepass:
            # The after-step statistics this forward emits, as declared at build time.
            result.statistics.update(prepared.statistics)
        if statistic is not None and prepass:
            result.statistics[statistic.argument_name] = torch.stack(
                result.ratios[statistic.ratio_name]
            )
        return result


def check_options(**groups):
    """Small scalar validators opted into by each objective, not registry policy."""
    for group, values in groups.items():
        for name, value in values.items():
            if value is None:
                continue
            valid = type(value) in (int, float) and math.isfinite(value)
            if group in ("counts", "zero_counts"):
                valid = valid and type(value) is int
            if group in ("positive", "counts"):
                valid = valid and value > 0
            else:
                valid = valid and value >= 0
            if group == "probabilities":
                valid = valid and value <= 1
            if not valid:
                raise ValueError(f"invalid {name}: {value!r} ({group})")
