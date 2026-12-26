"""Deferred prediction heads and aligned targets, independent of loss execution."""

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace

import torch
from torch import Tensor

from .losses import TokenLoss
from .plan import LossPlan
from .projection import Projection


@dataclass(frozen=True)
class Teacher:
    """Detached teacher input, projected only when supervision needs it.

    Attributes:
        values: Hidden states when head is set; otherwise already-computed logits.
        head: Optional callable mapping values to full-vocabulary logits.
    """

    values: Tensor
    head: Callable | None = None

    def logits(self):
        """Return teacher logits, evaluating the optional head under no_grad."""
        with torch.no_grad():
            return self.head(self.values) if self.head is not None else self.values

    def _compact_weight(self, vocab_mask):
        from specforge.modeling.draft.bindings import BoundLMHead

        if isinstance(self.head, BoundLMHead):
            weight = self.head.bound_weight()
        elif isinstance(self.head, torch.nn.Linear) and self.head.bias is None:
            weight = self.head.weight
        else:
            raise ValueError(
                "compact teacher requires hidden states and a linear teacher head"
            )
        if vocab_mask is None or vocab_mask.shape != (weight.shape[0],):
            raise ValueError(
                "compact teacher requires a matching draft vocabulary mask"
            )
        return weight

    def compact_argmax(self, vocab_mask, chunk_size, columns=None):
        """Skip normalization for top-token IDs when inputs and weights share a dtype."""
        from .teacher import tiled_argmax

        weight = self._compact_weight(vocab_mask)
        if self.values.dtype != weight.dtype:
            # Keep mixed-dtype projections on the same path as the loss.
            return self.compact(vocab_mask, chunk_size, columns)[1]
        return tiled_argmax(self.values, weight, chunk_size=chunk_size)

    def compact(self, vocab_mask, chunk_size, columns=None):
        """Project a linear teacher in vocabulary tiles.

        Args:
            vocab_mask: Boolean mask of selected tokens in the full target vocabulary.
            chunk_size: Positive number of vocabulary columns per tile.
            columns: Optional ascending indices of the mask's true entries.

        Returns:
            (selected_logits, full_vocabulary_argmax, retained_probability_mass),
            preserving full-vocabulary normalization without retaining full logits.

        Raises:
            ValueError: The head is not a supported linear projection or the
                vocabulary mask does not match its weight rows.
        """
        from .teacher import tiled_logsumexp_argmax

        weight = self._compact_weight(vocab_mask)
        ids = vocab_mask.nonzero().flatten() if columns is None else columns
        log_z, argmax, logits = tiled_logsumexp_argmax(
            self.values, weight, chunk_size=chunk_size, selected_token_ids=ids
        )
        mass = (logits - log_z).exp().sum(-1)
        return logits, argmax, mass

    def select(self, units):
        """Return teacher input indexed by a slice/tensor of complete units."""
        return replace(self, values=self.values[units])

    def select_positions(self, positions):
        """Return teacher input indexed along the position dimension."""
        # A strided view sends the frozen head's matmul to a slow batched GEMM.
        return replace(self, values=self.values[:, positions].contiguous())


@dataclass(frozen=True)
class OrderedUnitChains:
    """Declare complete, slot-ordered chains in the prediction-unit dimension.

    This is a structural guarantee from the objective that constructs the blocks,
    not a property inferred by scanning IDs at execution time. Every unit is one
    chain in increasing slot order and belongs to one dense, zero-based sequence
    ID. ``sequence_count`` includes sequences with no supervised proposal.
    """

    sequence_count: int

    def __post_init__(self):
        if type(self.sequence_count) is not int or self.sequence_count < 0:
            raise ValueError("ordered-unit sequence_count must be a nonnegative int")


@dataclass(frozen=True, kw_only=True)
class Predictions:
    """Each row is an indivisible projection unit: a block or independent token.

    All aligned tensors have [units, positions, ...] shape. select() preserves
    whole units, including recurrent head inputs. No full-vocabulary projection
    is retained here; project() can be invoked by an eager or chunked executor.

    An optional compute(LossComputation) procedure executes the plan inside each
    chunk. It may call model heads, request intermediate loss values, and supply
    computed terms. Every declared term must execute exactly once. Without a
    procedure, all plan groups execute directly. Statistics retain gradients;
    the algorithm decides where supervision must be detached.

    ``acceptance_slots`` (bool over a unit's positions) marks the slots the
    verifier accepts in order as one chain. ``ordered_unit_chains`` additionally
    certifies complete slot-ordered chains and their dense source-sequence count,
    allowing chain loss execution to avoid generic ID canonicalization.
    Objectives whose chains span prediction units (EAGLE3, P-EAGLE) leave both
    as None and report per-depth ``acc_<depth>`` pairs instead.
    """

    hidden: Tensor
    projection: Projection
    mask: Tensor
    positions: Tensor
    chain_ids: Tensor | None = None
    sequence_ids: Tensor | None = None
    labels: Tensor | None = None
    teacher: Teacher | None = None
    projection_inputs: dict[str, Tensor] = field(default_factory=dict)
    context_inputs: dict[str, Tensor] = field(default_factory=dict)
    compute: Callable | None = None
    requires: frozenset[str] = frozenset()
    default_loss: TokenLoss = field(default_factory=lambda: TokenLoss(kind="ce"))
    plan: LossPlan = field(default_factory=LossPlan)
    vocab_mask: Tensor | None = None
    vocab_columns: Tensor | None = None
    draft_to_target: Tensor | None = None
    denominator: Tensor | None = None
    prediction_index: int | None = None
    accuracy_name: str = "acc"
    acceptance_slots: Tensor | None = None
    ordered_unit_chains: OrderedUnitChains | None = None
    chunk_safe: bool = True
    reduce_statistics: Callable | None = None

    def __post_init__(self):
        shape = self.hidden.shape[:2]
        if self.acceptance_slots is not None and (
            self.acceptance_slots.dtype != torch.bool
            or self.acceptance_slots.shape != shape[1:]
            or self.acceptance_slots.device != self.hidden.device
        ):
            raise ValueError(
                "acceptance_slots must be a bool vector over a unit's positions "
                "on the hidden states' device"
            )
        if (
            self.hidden.ndim != 3
            or self.mask.shape != shape
            or self.positions.shape != shape
        ):
            raise ValueError(
                "predictions must align [units, positions] with hidden states"
            )
        if self.vocab_columns is not None:
            if self.vocab_mask is None:
                raise ValueError("vocab_columns index vocab_mask; pass both")
            if (
                self.vocab_columns.ndim != 1
                or self.vocab_columns.dtype not in (torch.int32, torch.int64)
                or self.vocab_columns.device != self.vocab_mask.device
            ):
                raise ValueError(
                    "vocab_columns must be a 1D integer index tensor on vocab_mask's device"
                )
            if (
                self.draft_to_target is not None
                and self.vocab_columns.shape != self.draft_to_target.shape
            ):
                raise ValueError("vocab_columns must align with draft_to_target")
        if self.prediction_index is not None and (
            type(self.prediction_index) is not int or self.prediction_index < 0
        ):
            raise ValueError("prediction_index must be a non-negative integer")
        if self.labels is not None and self.labels.shape != shape:
            raise ValueError("prediction labels must align with hidden states")
        for value in (self.chain_ids, self.sequence_ids):
            if value is not None and (
                value.shape != shape or value.dtype != torch.long
            ):
                raise ValueError("chain and sequence IDs must be aligned int64 tensors")
        if self.ordered_unit_chains is not None:
            if not isinstance(self.ordered_unit_chains, OrderedUnitChains):
                raise TypeError(
                    "ordered_unit_chains requires an OrderedUnitChains layout"
                )
            if self.chain_ids is None or self.sequence_ids is None:
                raise ValueError(
                    "ordered unit chains still require chain and sequence IDs"
                )
        for term in self.plan.terms:
            if term.mask is not None and term.mask.shape != shape:
                raise ValueError("Loss masks must align with prediction units")
        aligned = [*self.projection_inputs.values(), *self.context_inputs.values()]
        if self.teacher is not None:
            aligned.append(self.teacher.values)
        if any(value.shape[:2] != shape for value in aligned):
            raise ValueError("prediction context must align with projection units")

    @property
    def capabilities(self):
        """Return the supervision/chain capabilities provided by these inputs."""
        flags = {"logits", "chain_positions"}
        if self.chain_ids is not None and self.sequence_ids is not None:
            flags.add("acceptance_chain")
        if self.labels is not None or self.vocab_mask is not None:
            flags.add("labels")
        if self.teacher is not None:
            flags.add("teacher_logits")
        return frozenset(flags)

    def project(self):
        """Return named tensors from the ordinary projection without rerunning the backbone."""
        return self.projection.project(self.hidden, **self.projection_inputs)

    def select(self, units: slice):
        """Select complete projection units and all aligned supervision tensors.

        Args:
            units: Slice or tensor index along the first dimension.

        Returns:
            A new Predictions object with the selected hidden states, term masks,
            teacher/context inputs and chain IDs. Fixed denominators are unchanged.
        """
        return replace(
            self,
            hidden=self.hidden[units],
            plan=self.plan.select(units),
            mask=self.mask[units],
            positions=self.positions[units],
            chain_ids=None if self.chain_ids is None else self.chain_ids[units],
            sequence_ids=(
                None if self.sequence_ids is None else self.sequence_ids[units]
            ),
            labels=None if self.labels is None else self.labels[units],
            teacher=None if self.teacher is None else self.teacher.select(units),
            projection_inputs={
                key: value[units] for key, value in self.projection_inputs.items()
            },
            context_inputs={
                key: value[units] for key, value in self.context_inputs.items()
            },
        )

    def select_positions(self, positions: slice):
        """Select a slice along the position axis across all aligned tensors.

        Used to drop statically unsupervised leading slots (such as DFlash /
        DFlash2 anchor slot 0) before vocabulary projection without altering
        loss values, gradients, or acceptance chains.
        """
        return replace(
            self,
            # A strided view sends the vocabulary matmul to a slow batched GEMM.
            hidden=self.hidden[:, positions].contiguous(),
            plan=self.plan.select_positions(positions),
            mask=self.mask[:, positions],
            positions=self.positions[:, positions],
            chain_ids=None if self.chain_ids is None else self.chain_ids[:, positions],
            sequence_ids=(
                None if self.sequence_ids is None else self.sequence_ids[:, positions]
            ),
            labels=None if self.labels is None else self.labels[:, positions],
            teacher=(
                None
                if self.teacher is None
                else self.teacher.select_positions(positions)
            ),
            projection_inputs={
                key: value[:, positions]
                for key, value in self.projection_inputs.items()
            },
            context_inputs={
                key: value[:, positions] for key, value in self.context_inputs.items()
            },
            acceptance_slots=(
                None
                if self.acceptance_slots is None
                else self.acceptance_slots[positions]
            ),
        )


def trim_leading_unsupervised_slots(predictions: Predictions, protocol) -> Predictions:
    """Drop the block slots before ``protocol.prediction_start`` before loss projection.

    Prediction and candidate slots both start at ``prediction_start``, so the
    dropped slots carry no supervision and no serving candidate.
    """
    start = protocol.prediction_start
    if start == 0:
        return predictions
    return predictions.select_positions(slice(start, None))


#: Proposal blocks projected per loss chunk for each batch row. The block
#: objectives were tuned with this bound: it caps the vocabulary logits alive at
#: once, and with checkpointing the logits saved for backward.
BLOCK_CHUNK_BLOCKS = 128


def block_chunk_size(batch):
    """Default loss chunk for block objectives, in flattened row x block units."""
    return BLOCK_CHUNK_BLOCKS * batch["input_ids"].shape[0]


@dataclass(frozen=True)
class AuxLoss:
    """Pre-computed scalar loss term carried on a PredictionBatch.

    Attributes:
        value: Scalar tensor retaining gradients to the draft model.
        coefficient: Finite positive multiplier bound from LossConfiguration.
    """

    value: Tensor
    coefficient: float = 1.0

    def __post_init__(self):
        if self.value.ndim != 0:
            raise ValueError(
                "aux loss value must be a scalar tensor, "
                f"got shape {tuple(self.value.shape)}"
            )
        if (
            isinstance(self.coefficient, bool)
            or not isinstance(self.coefficient, (int, float))
            or not math.isfinite(self.coefficient)
            or self.coefficient <= 0
        ):
            raise ValueError(
                "aux loss coefficient must be a finite positive number, "
                f"got {self.coefficient!r}"
            )


@dataclass(frozen=True)
class PredictionBatch:
    """Protocol output consumed by the shared executor.

    Attributes:
        predictions: Iterable of deferred prediction sets, possibly a rollout.
        reduction: "tokens", "sum_means" or "global_microbatch".
        chunk_size: Protocol's default unit chunk size; zero means unsplit.
            An explicit runtime chunk_size overrides this value.
    """

    predictions: Iterable[Predictions]
    reduction: str = "tokens"
    chunk_size: int = 0
    diagnostics: Callable | None = (
        None  # Detached (ratio pairs, additive counts), run once after loss.
    )
    #: Under "sum_means": callable(per-set PlanResults) returning detached ratio
    #: pairs that name what each set's loss already computed.
    set_metrics: Callable | None = None
    # Optional protocol reduction after all chunks of a microbatch are combined.
    finalize: Callable | None = None
    #: Pre-computed forward-level scalar losses folded after chunk reduction.
    aux_losses: Mapping[str, AuxLoss] = field(default_factory=dict)
    # This forward's after-step statistics by name (ObjectiveModel.collect_balancing).
    statistics: Mapping[str, Tensor] = field(default_factory=dict)
    #: Under "sum_means": independent samples whose per-sample losses the
    #: prediction sets add up; it becomes the batch denominator
    samples: int = 1

    def __post_init__(self):
        if type(self.samples) is not int or self.samples < 1:
            raise ValueError("samples must be a positive integer")
