"""Shared eager and chunked loss execution over deferred predictions."""

import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace

import torch

from specforge.losses.position_weights import DPACE_LOSS_TYPES

from .base import ObjectiveResult
from .computation import LossComputation
from .execution_options import LossExecution
from .implementations.registry import ExecutionRequest, ExecutionSelection, TermInputs
from .losses import LossContext, PositionWeighting
from .reductions import PlanResult, combine_results


@dataclass
class Projected:
    """Prepared supervision and a per-evaluation projection cache.

    Attributes:
        output: Named draft outputs, initially empty for lazy projection.
        teacher: Optional teacher logits, restricted to the draft vocabulary.
        teacher_ids: Optional teacher argmax IDs in the full target vocabulary.
        labels: Effective loss targets, shaped [units, positions].
        mask: Effective supervision mask, including vocabulary eligibility.
        teacher_mass: Optional teacher probability mass retained by the draft
            vocabulary, needed by contextual losses.
    """

    output: dict
    teacher: torch.Tensor | None
    teacher_ids: torch.Tensor | None
    labels: torch.Tensor
    mask: torch.Tensor
    teacher_mass: torch.Tensor | None


def selected_losses(predictions, loss):
    """Resolve each term's loss against prediction and runtime defaults.

    Args:
        predictions: Prediction set containing the plan and algorithm default.
        loss: Optional runtime selection; None or kind="default" uses the prediction default.

    Returns:
        A tuple of concrete TokenLoss selections in plan term order.
    """
    default = (
        predictions.default_loss if loss is None or loss.kind == "default" else loss
    )
    return tuple(
        term.loss if term.loss is not None and term.loss.kind != "default" else default
        for term in predictions.plan.terms
    )


def prepare_supervision(predictions, loss, weighting, execution, *, teacher_mass=False):
    """Resolve targets and teacher data without projecting draft logits.

    Args:
        predictions: Deferred prediction set and its supervision inputs.
        loss: Runtime loss selection, overridden by explicit per-term losses.
        weighting: Runtime position-weighting rule.
        execution: Execution options, including optional tiled teacher projection.
        teacher_mass: Also return the teacher mass the draft vocabulary keeps
            when no loss reads it, as a diagnostic does.

    Returns:
        Projected supervision with an empty draft output cache. Teacher logits
        are computed only when required; vocabulary mapping adjusts labels/masks.

    Raises:
        ValueError: Required capabilities or compact-teacher inputs are missing.
    """
    losses = selected_losses(predictions, loss)
    required = weighting.requires | predictions.requires
    for term, selected in zip(predictions.plan.terms, losses):
        required |= selected.requires
        if term.weighting is not None:
            required |= term.weighting.requires
    missing = required - predictions.capabilities
    if missing:
        raise ValueError(f"predictions lack required capabilities: {sorted(missing)}")
    teacher = teacher_ids = mass = None
    labels, mask = predictions.labels, predictions.mask
    if "teacher_logits" in required:
        if execution.teacher_chunk_size:
            teacher, teacher_ids, mass = predictions.teacher.compact(
                predictions.vocab_mask,
                execution.teacher_chunk_size,
                predictions.vocab_columns,
            )
        else:
            teacher = predictions.teacher.logits()
            teacher_ids = teacher.argmax(-1)
            if predictions.vocab_mask is not None:
                columns = predictions.vocab_columns
                if columns is None:
                    columns = predictions.vocab_mask.nonzero().flatten()
                # A callback may request a formula that reads the mass.
                if (
                    teacher_mass
                    or predictions.compute is not None
                    or any(
                        "teacher_mass"
                        in selected.context_statistics(fixed_denominator=True)
                        for selected in losses
                    )
                ):
                    mass = teacher.float().softmax(-1).index_select(-1, columns).sum(-1)
                teacher = teacher.index_select(-1, columns)
    if predictions.vocab_mask is not None:
        mask = mask * predictions.vocab_mask[teacher_ids]
        labels = teacher.argmax(-1)
    return Projected({}, teacher, teacher_ids, labels, mask, mass)


def project_predictions(predictions, loss, weighting, execution=LossExecution()):
    """Prepare supervision and materialize the ordinary draft outputs.

    Args:
        predictions: Deferred prediction set to evaluate.
        loss: Runtime mathematical loss selection.
        weighting: Runtime position-weighting rule.
        execution: Teacher-projection and execution options.

    Returns:
        Projected data containing both resolved supervision and draft outputs.
        This path is also used to obtain complete-chain weighting statistics.
    """
    projected = prepare_supervision(predictions, loss, weighting, execution)
    projected.output = predictions.project()
    return projected


def evaluate_predictions(
    predictions,
    loss,
    weighting,
    *,
    projected=None,
    weights=None,
    denominator=None,
    execution=LossExecution(),
    selection=None,
    prediction_index=None,
    context_counts=None,
    chain_weighting=None,
):
    """Execute a prediction set and retain separate statistics per term.

    Args:
        predictions: One complete set or chunk of aligned prediction units.
        loss: Runtime loss selection; explicit term losses take precedence.
        weighting: Default position-weighting rule.
        projected: Optional previously prepared/projected data to reuse.
        weights: Optional externally prepared weights aligned with the mask,
            used by complete-chain weighting.
        denominator: Optional scalar contribution overriding local denominators.
        execution: Options controlling optimized implementation selection.
        selection: Run-local resolved implementations and resume checks.
        prediction_index: Stable index of this set within the protocol batch.
        chain_weighting: Optional local ordered-chain plan. The first CE/CE-L1
            forward supplies detached weights for its own and all shared terms.

    Returns:
        PlanResult with weighted, unnormalized term sums and metric counts.
        Joint ranges may fall back to independent execution. No chunk means
        or term coefficients are combined here.

    Raises:
        ValueError: Inputs lack required capabilities, a kernel returns the
            wrong term indices, or auxiliary reduction contracts are unsupported.
        RuntimeError: A selected kernel fails; errors are not silently retried.
    """
    p = predictions
    if denominator is None and chain_weighting is not None:
        denominator = chain_weighting.denominator
    selection = selection or ExecutionSelection()
    projected = projected or prepare_supervision(
        p, loss, weighting if weights is None else PositionWeighting(), execution
    )
    losses = selected_losses(p, loss)
    if weights is not None:
        default_weights = weights
    elif chain_weighting is not None:
        # A shape-correct placeholder is replaced immediately after raw CE runs.
        default_weights = projected.mask.float()
    else:
        default_weights = weighting(projected.mask.float(), p.positions)
    inputs = []
    for index, (term, selected) in enumerate(zip(p.plan.terms, losses)):
        mask = projected.mask
        if term.mask is not None:
            mask = term.mask
            if p.vocab_mask is not None:
                mask = mask * p.vocab_mask[projected.teacher_ids]
        term_weights = default_weights
        if term.mask is not None or term.weighting is not None:
            term_weights = (term.weighting or weighting)(mask.float(), p.positions)
        fixed = term.denominator if term.denominator is not None else p.denominator
        term_denominator = denominator if denominator is not None else fixed
        if term_denominator is None:
            term_denominator = term_weights.sum().detach()
        if term.reduction == "scalar":
            term_denominator = term_weights.new_ones(())
        inputs.append(
            TermInputs(
                selected,
                mask,
                term_weights,
                term_denominator,
                LossContext(
                    mask,
                    projected.teacher_mass,
                    fixed if denominator is None else None,
                    None if context_counts is None else context_counts[index],
                    reduce_statistics=p.reduce_statistics,
                ),
                term.reduction,
            )
        )

    def outputs():
        if not projected.output:
            projected.output.update(p.project())
        return projected.output

    request = ExecutionRequest(
        p,
        tuple(inputs),
        projected.labels,
        projected.teacher,
        outputs,
        projected.output,
        frozen_head_precision=execution.frozen_head_precision,
    )

    resolved_index = (
        (0 if p.prediction_index is None else p.prediction_index)
        if prediction_index is None
        else prediction_index
    )
    computation = LossComputation(
        request,
        selection,
        execution,
        resolved_index,
        chain_weighting=chain_weighting,
    )
    if p.compute is None:
        computation.run()
    else:
        p.compute(computation)
    if chain_weighting is not None and computation.chain_weights is None:
        raise ValueError("Ordered-chain execution did not evaluate its raw-CE term")
    if set(computation.numerators) != set(range(len(p.plan.terms))):
        raise ValueError("Chunk computation must execute every declared loss term")
    numerators = computation.numerators
    predicted = computation.predicted
    ratios = computation.ratios

    prediction = predicted.get("logits")
    if prediction is None:
        prediction = outputs()["logits"].argmax(-1)
    metric_weights, target = projected.mask.float(), projected.labels
    if p.draft_to_target is not None:
        prediction = prediction + p.draft_to_target[prediction]
        target, metric_weights = projected.teacher_ids, p.mask
    hit = prediction == target
    accuracy = (
        (hit * metric_weights).sum().detach(),
        metric_weights.sum().detach(),
    )
    # a set under its own name also counts toward the pooled accuracy
    ratios[p.accuracy_name] = ratios["acc"] = accuracy
    if p.acceptance_slots is not None and "accepted_draft_tokens" not in ratios:
        ratios["accepted_draft_tokens"] = accepted_draft_tokens(
            hit, metric_weights > 0, p.acceptance_slots
        )
    terms = tuple(
        ObjectiveResult(numerators[i], item.denominator)
        for i, item in enumerate(inputs)
    )
    coefficients = tuple(term.coefficient for term in p.plan.terms)
    return PlanResult(
        terms, coefficients, p.plan.shared_reduction, ratios, computation.partials
    )


@torch.no_grad()
def accepted_draft_tokens(hit, supervised, slots):
    """Greedy accepted draft tokens over chains that are one unit each.

    A chain accepts its ``slots`` in order up to the first slot that is missed
    or unsupervised; the unit's other slots are skipped. Only units whose first
    chain slot is supervised count as a chain.

    Args:
        hit: Bool [units, positions], the draft's token equals the target.
        supervised: Bool [units, positions], the position carries supervision.
        slots: Bool [positions], the unit's chain slots.

    Returns:
        A ratio pair: the accepted tokens summed over the chains whose first
        slot is supervised, and the number of those chains.
    """
    in_chain = slots.expand_as(hit)
    alive = (hit & supervised) | ~in_chain
    accepted = (alive.long().cumprod(-1) * in_chain).sum(-1)
    first = slots & (slots.long().cumsum(-1) == 1)
    chains = (supervised & first).any(-1)
    return (accepted * chains).sum().float(), chains.sum().float()


@dataclass
class ChainStatistics:
    """Detached per-position masks and acceptance probabilities."""

    mask: torch.Tensor
    probability: torch.Tensor


@dataclass(frozen=True)
class OrderedChainWeighting:
    """Apply D-PACE credit inside units, then scale by valid anchors per sequence.

    ``scale`` is a detached ``[units, 1]`` tensor computed once over the complete
    original prediction set. Invalid units have scale zero; a valid unit in a
    sequence with ``n`` valid units has scale ``1 / n``. This makes the sum of
    unit weights and denominator contributions independent of chunk boundaries.

    Hard-target probabilities come from the CE already used by the selected loss.
    No logits, full-vocabulary softmax, chain IDs, or position IDs are read here.
    """

    alpha: float
    credit: Callable[..., torch.Tensor]
    scale: torch.Tensor

    @property
    def denominator(self) -> torch.Tensor:
        """Valid-sequence denominator contribution of the selected units."""
        return self.scale.sum()

    def select(self, units):
        """Select whole units while retaining the whole-set normalization scale."""
        return replace(self, scale=self.scale[units])

    @torch.no_grad()
    def weights(self, cross_entropy, mask):
        """Return detached normalized weights from raw CE and eligible supervision."""
        probability = cross_entropy.detach().neg().exp()
        supervision = mask.detach().float()
        credit = self.credit(probability, supervision, alpha=self.alpha)
        return (credit * supervision * self.scale).detach()


@torch.no_grad()
def chain_statistics(projected, weighting):
    """Return detached chain masks/probabilities from resolved logits and labels."""
    probability = weighting.chain_probability(
        projected.output["logits"], projected.labels, projected.teacher
    )
    return ChainStatistics(projected.mask, probability)


@torch.no_grad()
def chain_weights(predictions, projected, weighting):
    """Compute complete-chain weights before any differentiable chunk pass.

    Args:
        predictions: Aligned prediction sets with chain, sequence and position IDs.
        projected: Matching Projected objects or detached ChainStatistics.
        weighting: Complete-chain weighting configuration.

    Returns:
        One pair of flattened (weights, denominator contributions) per set.
        Chain contributions sum to the valid-sequence denominator.

    Raises:
        ValueError: Chain positions repeat or a chain spans multiple sequences.
    """
    statistics = [
        (
            value
            if isinstance(value, ChainStatistics)
            else chain_statistics(value, weighting)
        )
        for value in projected
    ]
    if not any(p.mask.numel() for p in predictions):
        return [(p.mask.float(), p.mask.float()) for p in predictions]
    chain = torch.cat([p.chain_ids.flatten() for p in predictions])
    sequence = torch.cat([p.sequence_ids.flatten() for p in predictions])
    position = torch.cat([p.positions.flatten() for p in predictions])
    supervised = torch.cat([p.mask.flatten().float() for p in predictions])
    mask = torch.cat([p.mask.flatten().float() for p in statistics])
    probability = torch.cat([p.probability.flatten() for p in statistics])
    # the draft can never propose an unreachable target: the chain stops there
    probability = torch.where(mask > 0, probability, 0.0)
    _, chain = chain.unique(return_inverse=True)
    order = position.argsort(stable=True)
    order = order[chain[order].argsort(stable=True)]
    sorted_chain = chain[order]
    counts = torch.bincount(sorted_chain)
    starts = counts.cumsum(0) - counts
    offsets = torch.arange(chain.numel(), device=chain.device) - starts[sorted_chain]
    sorted_position = position[order]
    duplicate = (sorted_chain[1:] == sorted_chain[:-1]) & (
        sorted_position[1:] == sorted_position[:-1]
    )
    if duplicate.any():
        raise ValueError("prediction chains must have unique positions")
    chain_sequence = sequence[order[starts]]
    if (sequence != chain_sequence[chain]).any():
        raise ValueError("a prediction chain cannot span sequences")
    dense_mask = mask.new_zeros((counts.numel(), int(counts.max())))
    dense_supervised = torch.zeros_like(dense_mask)
    dense_probability = torch.ones_like(dense_mask)
    dense_mask[sorted_chain, offsets] = mask[order]
    dense_supervised[sorted_chain, offsets] = supervised[order]
    dense_probability[sorted_chain, offsets] = probability[order]
    credit = weighting.chain_spec.credit(
        dense_probability,
        dense_supervised,
        alpha=weighting.alpha,
    )
    valid = dense_mask.any(-1)
    _, sequence_index = chain_sequence.unique(return_inverse=True)
    anchors = torch.zeros_like(sequence_index, dtype=mask.dtype).scatter_add(
        0, sequence_index, valid.float()
    )
    scale = valid.float() / anchors[sequence_index].clamp_min(1)
    weights = torch.empty_like(mask)
    weights[order] = (credit * dense_mask * scale[:, None])[sorted_chain, offsets]
    # One contribution per valid chain; the total denominator is valid sequences.
    denominator = torch.zeros_like(mask)
    denominator[order[starts]] = scale
    sizes = [p.mask.numel() for p in predictions]
    return list(zip(weights.split(sizes), denominator.split(sizes)))


def _ordered_chain_weighting(predictions, loss, weighting):
    """Build a whole-set normalization plan for eligible unit-contained D-PACE.

    The declaration supplies a host-side sequence count, so this plan needs no
    device-to-host maximum, unique, sorting, or dense chain-table construction.
    Any chain spanning units, non-D-PACE weighting, vocabulary mapping,
    non-shared reduction, or token loss without a raw-CE contract keeps the
    generic implementation.
    """
    if len(predictions) != 1 or weighting.kind not in DPACE_LOSS_TYPES:
        return None
    p = predictions[0]
    layout = p.ordered_unit_chains
    selected = selected_losses(p, loss)
    if (
        layout is None
        or not p.plan.shared_reduction
        or p.plan.joint_groups
        or p.plan.terms[0].output != "logits"
        or selected[0].kind not in ("ce", "ce_l1")
        or p.vocab_mask is not None
        or p.draft_to_target is not None
    ):
        return None

    with torch.no_grad():
        supervision = p.mask.detach().float()
        valid = supervision.any(-1)
        sequence = p.sequence_ids[:, 0]
        counts = supervision.new_zeros(layout.sequence_count).scatter_add(
            0, sequence, valid.float()
        )
        # One contribution per valid chain: chunk sums of scale reconstruct the
        # number of sequences with at least one valid chain.
        scale = valid.float() / counts[sequence].clamp_min(1)
    return OrderedChainWeighting(
        weighting.alpha,
        weighting.chain_spec.credit,
        scale.detach()[:, None],
    )


def prediction_slices(predictions, chunk_size):
    """Return unit-axis slices, including one slice for an empty input.

    Args:
        predictions: Prediction set whose hidden first dimension counts units.
        chunk_size: Maximum units per slice; zero means the entire set.

    Returns:
        A list of slices preserving whole blocks/tokens and empty gradient paths.
    """
    length = predictions.hidden.shape[0]
    size = chunk_size or max(length, 1)
    # An empty projection keeps zero gradients connected to the model.
    return [slice(start, start + size) for start in range(0, max(length, 1), size)]


def evaluate_chunks(
    predictions,
    loss,
    weighting,
    chunk_size,
    *,
    execution=LossExecution(),
    weights=None,
    denominator=None,
    selection=None,
    prediction_index=None,
    chain_weighting=None,
):
    """Evaluate chunks and merge each term before denominator normalization.

    Args:
        predictions: Aligned prediction set and optional per-term overrides.
        loss: Runtime loss selection.
        weighting: Default weighting rule.
        chunk_size: Requested units per chunk; zero disables splitting.
        execution: Trimming, checkpointing and kernel-selection options.
        weights: Optional externally computed per-position weights.
        denominator: Optional per-position denominator contributions, summed
            within each chunk and then merged across chunks.
        selection: Run-local resolved implementations and resume checks.
        prediction_index: Stable index of this set within the protocol batch.
        chain_weighting: Optional whole-set ordered-chain plan, sliced by unit
            for each chunk while preserving shared sequence normalization.

    Returns:
        PlanResult with additive chunk statistics merged and fixed whole-set
        denominators restored once. Contextual/unsafe projections stay unsplit;
        unsafe replay disables checkpointing.
    """
    selection = selection or ExecutionSelection()
    losses = selected_losses(predictions, loss)
    whole_set = any(
        selected.registration.scope == "prediction" for selected in losses
    ) or any(term.reduction == "scalar" for term in predictions.plan.terms)
    if whole_set or not predictions.chunk_safe or not predictions.projection.chunk_safe:
        # A protocol's default bound that cannot apply is not a dropped request.
        if (
            execution.chunk_size is not None
            and chunk_size
            and chunk_size < predictions.hidden.shape[0]
        ):
            warnings.warn(
                "Loss chunking is disabled: the loss or projection requires "
                "the complete prediction set.",
                RuntimeWarning,
                stacklevel=2,
            )
        chunk_size = 0
    # Ranks of one sequence must evaluate the same chunks: a contextual loss
    # reduces its statistics over the group once per chunk.
    reduced = predictions.reduce_statistics is not None and any(
        selected.registration.contextual for selected in losses
    )
    if execution.trim and reduced and not whole_set:
        warnings.warn(
            "Loss trimming is disabled: the loss reduces statistics across "
            "sequence-parallel ranks.",
            RuntimeWarning,
            stacklevel=2,
        )
    if (
        execution.trim
        and not reduced
        and not weighting.is_chain
        and not whole_set
        and predictions.chunk_safe
        and predictions.projection.chunk_safe
    ):
        keep = predictions.mask.any(-1)
        for term in predictions.plan.terms:
            if term.mask is not None:
                keep |= term.mask.any(-1)
        predictions = predictions.select(keep.nonzero().flatten())
    split = 0 < chunk_size < predictions.hidden.shape[0]
    if split and execution.checkpoint and not predictions.projection.recompute_safe:
        warnings.warn(
            "Loss checkpointing is disabled: the projection is not recompute-safe.",
            RuntimeWarning,
            stacklevel=2,
        )
    # Per-position formulas that read the whole-set supervised count keep it
    # when their values are evaluated in smaller chunks. Callbacks may request
    # such formulas for terms declared as precomputed values. Complete-chain
    # weighting supplies its own denominators, so no term is rescaled there.
    context_counts = None
    if split and (
        predictions.compute is not None
        or any(
            "supervised_count"
            in selected.context_statistics(
                fixed_denominator=denominator is None
                and chain_weighting is None
                and (
                    term.denominator is not None or predictions.denominator is not None
                )
            )
            for term, selected in zip(predictions.plan.terms, losses)
        )
    ):
        eligibility = None
        if predictions.vocab_mask is not None:
            # Counts need only vocabulary eligibility, not teacher probabilities.
            eligible = []
            with torch.no_grad():
                for part in prediction_slices(predictions, chunk_size):
                    teacher = predictions.teacher.select(part)
                    if execution.teacher_chunk_size:
                        _, ids, _ = teacher.compact(
                            predictions.vocab_mask,
                            execution.teacher_chunk_size,
                            predictions.vocab_columns,
                        )
                    else:
                        ids = teacher.logits().argmax(-1)
                    eligible.append(predictions.vocab_mask[ids])
            eligibility = torch.cat(eligible)
        context_counts = []
        for term in predictions.plan.terms:
            mask = predictions.mask if term.mask is None else term.mask
            if eligibility is not None:
                mask = mask * eligibility
            context_counts.append(mask.float().sum().detach())
    from torch.utils.checkpoint import checkpoint

    supervision_weighting = weighting if weights is None else PositionWeighting()
    requires_teacher = "teacher_logits" in (
        predictions.requires | supervision_weighting.requires
    )
    requires_teacher = requires_teacher or any(
        "teacher_logits"
        in selected.requires
        | (term.weighting.requires if term.weighting is not None else frozenset())
        for term, selected in zip(predictions.plan.terms, losses)
    )
    results = []
    for part in prediction_slices(predictions, chunk_size):
        item = predictions.select(part)
        kwargs = dict(
            execution=execution,
            selection=selection,
            prediction_index=prediction_index,
            context_counts=context_counts,
            weights=None if weights is None else weights[part],
            denominator=None if denominator is None else denominator[part].sum(),
        )
        if chain_weighting is not None:
            kwargs["chain_weighting"] = chain_weighting.select(part)
        if (
            split
            and execution.checkpoint
            and predictions.projection.recompute_safe
            and torch.is_grad_enabled()
        ):
            # Frozen teacher projections need not participate in checkpoint
            # replay. Keep vocabulary mapping/tiling on the regular path; without
            # them, prepare the raw teacher input without changing supervision
            # preparation or the checkpointed draft projection/loss function.
            # Cached full-vocab values are held by checkpoint frames at least
            # until replay. Across chunks/prediction sets still live for backward,
            # teacher memory adds sum(units*positions*vocab*element_size), not just
            # the latest chunk. Normally this follows the current graph's lifetime,
            # not across optimizer steps; retain_graph or other live references can
            # extend it. This is a shaping term, not a predicted memory delta.
            teacher = item.teacher
            if (
                requires_teacher
                and teacher is not None
                and teacher.head is not None
                and item.vocab_mask is None
                and item.draft_to_target is None
                and execution.teacher_chunk_size is None
            ):
                from specforge.modeling.draft.bindings import BoundLMHead

                if (
                    type(teacher.head) in (torch.nn.Linear, BoundLMHead)
                    and not teacher.head._forward_hooks
                    and not teacher.head._forward_pre_hooks
                ):
                    item = replace(
                        item,
                        teacher=replace(teacher, values=teacher.logits(), head=None),
                    )
            result = checkpoint(
                evaluate_predictions,
                item,
                loss,
                weighting,
                use_reentrant=False,
                **kwargs,
            )
        else:
            result = evaluate_predictions(item, loss, weighting, **kwargs)
        results.append(result)
    result = combine_results(results)
    if denominator is None and chain_weighting is None:
        for index, term in enumerate(predictions.plan.terms):
            fixed = (
                term.denominator
                if term.denominator is not None
                else predictions.denominator
            )
            if term.reduction == "scalar":
                result.terms[index].denominator = result.terms[
                    index
                ].denominator.new_ones(())
            elif fixed is not None:
                result.terms[index].denominator = fixed
    return result


def _apply_aux_losses(
    result,
    aux_losses,
    *,
    sequence_parallel=None,
    pooled_eval=False,
):
    """Fold batch-level scalar losses into an ObjectiveResult after chunk reduction.

    Under sequence parallelism, each rank's ``term.value`` is its additive share
    of the sequence's scalar aux loss (summing over ``sequence_group`` to the
    full-sequence value).
    """
    if not aux_losses:
        return result
    sp_active = sequence_parallel is not None and sequence_parallel.size > 1
    for name, term in aux_losses.items():
        if name == "loss" or name in result.ratios:
            raise ValueError(f"aux loss {name!r} collides with an existing ratio")
        value = term.value
        if result.terms:
            weight = (
                torch.full(
                    (),
                    1.0 / sequence_parallel.size,
                    device=value.device,
                    dtype=torch.float32,
                )
                if sp_active
                else torch.ones((), device=value.device, dtype=torch.float32)
            )
            result.ratios[name] = (value.detach(), weight)
            result.numerator = result.numerator + term.coefficient * value
            result.terms = result.terms + ((term.coefficient, value, weight),)
        elif sp_active and pooled_eval:
            # No-grad global_microbatch eval already pooled the primary loss over
            # sequence_group with denominator 1; pool each aux loss the same way.
            pooled_value = sequence_parallel.all_reduce_sum(value.detach())
            denom = result.denominator.detach()
            result.ratios[name] = (pooled_value * denom, denom)
            result.numerator = (
                result.numerator + term.coefficient * pooled_value * denom
            )
        elif sp_active:
            local_denom = result.denominator.detach()
            global_denom = sequence_parallel.all_reduce_sum(local_denom)
            result.ratios[name] = (value.detach() * global_denom, local_denom)
            result.numerator = (
                result.numerator + term.coefficient * value * global_denom
            )
        else:
            denom = result.denominator.detach()
            result.ratios[name] = (value.detach() * denom, denom)
            result.numerator = result.numerator + term.coefficient * value * denom
    return result


def execute_batch(
    batch,
    loss,
    weighting,
    *,
    training,
    execution=LossExecution(),
    selection=None,
    sequence_parallel=None,
):
    """Execute a protocol's prediction batch under its reduction contract.

    Args:
        batch: PredictionBatch with prediction sets, reduction and chunk default.
        loss: Runtime mathematical loss selection.
        weighting: Runtime position weights or complete-chain weighting policy.
        training: Whether a global_microbatch result carries its terms, for
            the runner to pool each denominator over the ranks.
        execution: Overrides for chunking, checkpointing and optimized execution.
        selection: Persistent implementation choices; standalone calls use a local selection.

    Returns:
        ObjectiveResult containing the trainer loss numerator/denominator and
        metric counts. Acceptance weights are prepared over complete chains.

    Raises:
        ValueError: The batch is empty, its reduction is unknown, or independent
            term reductions are requested with an unsupported batch contract.
    """
    selection = selection or ExecutionSelection()
    chunk_size = (
        batch.chunk_size if execution.chunk_size is None else execution.chunk_size
    )
    if weighting.is_chain:
        method = weighting.chain_name
        predictions = list(batch.predictions)
        requested_split = any(0 < chunk_size < p.hidden.shape[0] for p in predictions)
        if not predictions:
            raise ValueError("protocol must produce at least one prediction set")
        if any(not p.plan.shared_reduction for p in predictions):
            raise ValueError(
                f"{method} currently requires shared loss masks and weighting"
            )
        if any(
            not p.projection.chunk_safe or not p.projection.recompute_safe
            for p in predictions
        ):
            if chunk_size and execution.chunk_size is not None:
                warnings.warn(
                    f"{method} loss chunking is disabled: the projection cannot "
                    "be safely chunked and replayed.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            chunk_size = 0
        if not chunk_size and requested_split and execution.checkpoint:
            warnings.warn(
                f"Loss checkpointing is disabled for unchunked {method}: "
                "chain weighting uses materialized predictions.",
                RuntimeWarning,
                stacklevel=2,
            )
        ordered = _ordered_chain_weighting(predictions, loss, weighting)
        if ordered is not None:
            results = [
                evaluate_chunks(
                    p,
                    loss,
                    weighting,
                    chunk_size,
                    execution=execution,
                    selection=selection,
                    prediction_index=(
                        index if p.prediction_index is None else p.prediction_index
                    ),
                    chain_weighting=ordered,
                )
                for index, p in enumerate(predictions)
            ]
        elif not chunk_size:
            projected = [
                project_predictions(p, loss, weighting, execution) for p in predictions
            ]
            weighted = chain_weights(predictions, projected, weighting)
            results = [
                evaluate_predictions(
                    p,
                    loss,
                    weighting,
                    projected=q,
                    execution=execution,
                    selection=selection,
                    prediction_index=(
                        index if p.prediction_index is None else p.prediction_index
                    ),
                    weights=w.reshape_as(p.mask),
                    denominator=d.sum(),
                )
                for index, (p, q, (w, d)) in enumerate(
                    zip(predictions, projected, weighted)
                )
            ]
        else:
            statistics = []
            device = predictions[0].hidden.device
            devices = [] if device.type == "cpu" else [device.index]
            # This pass collects detached chain probabilities. Restore RNG so the
            # differentiable pass sees the same stochastic projector outputs.
            with (
                torch.random.fork_rng(devices=devices, device_type=device.type),
                torch.no_grad(),
            ):
                for prediction in predictions:
                    pieces = [
                        chain_statistics(
                            project_predictions(
                                prediction.select(part), loss, weighting, execution
                            ),
                            weighting,
                        )
                        for part in prediction_slices(prediction, chunk_size)
                    ]
                    statistics.append(
                        ChainStatistics(
                            torch.cat([p.mask for p in pieces]),
                            torch.cat([p.probability for p in pieces]),
                        )
                    )
            weighted = chain_weights(predictions, statistics, weighting)
            results = [
                evaluate_chunks(
                    p,
                    loss,
                    weighting,
                    chunk_size,
                    execution=execution,
                    selection=selection,
                    prediction_index=(
                        index if p.prediction_index is None else p.prediction_index
                    ),
                    weights=w.reshape_as(p.mask),
                    denominator=d.reshape_as(p.mask),
                )
                for index, (p, (w, d)) in enumerate(zip(predictions, weighted))
            ]
    else:
        results = [
            evaluate_chunks(
                item,
                loss,
                weighting,
                chunk_size,
                execution=execution,
                selection=selection,
                prediction_index=(
                    index if item.prediction_index is None else item.prediction_index
                ),
            )
            for index, item in enumerate(batch.predictions)
        ]
    if not results:
        raise ValueError("protocol must produce at least one prediction set")
    if batch.finalize is not None:
        output = batch.finalize(combine_results(results))
    elif batch.reduction == "sum_means" and not weighting.is_chain:
        # Prediction sets can have distinct plans; only their metrics are additive.
        ratios = {}
        for item in results:
            for name, pair in item.ratios.items():
                ratios[name] = (
                    tuple(a + b for a, b in zip(ratios[name], pair))
                    if name in ratios
                    else pair
                )
        if batch.set_metrics is not None:
            ratios.update(batch.set_metrics(results))
        # The runner divides by the denominators summed over the window and
        # the ranks: the mean of per-sample losses over every sample.
        output = ObjectiveResult(
            sum(item.loss for item in results),
            results[0].terms[0].denominator.new_full((), batch.samples),
            ratios,
        )
    else:
        result = combine_results(results)
        if batch.reduction == "global_microbatch":
            if (
                not training
                and sequence_parallel is not None
                and sequence_parallel.size > 1
            ):
                # Eval has no runner term-pooling step; pool each term's (numerator,
                # denominator) across SP ranks so every rank reports the full-sequence loss.
                pooled = sequence_parallel.all_reduce_sum(
                    torch.stack(
                        [
                            value.detach().to(torch.float64)
                            for term in result.terms
                            for value in (term.numerator, term.denominator)
                        ]
                    )
                )
                terms = tuple(
                    ObjectiveResult(
                        pooled[2 * i].to(term.numerator.dtype),
                        pooled[2 * i + 1].to(term.denominator.dtype),
                    )
                    for i, term in enumerate(result.terms)
                )
                result = replace(result, terms=terms)
            output = result.objective_result(normalize=True, with_terms=training)
        elif batch.reduction not in ("tokens", "sum_means"):
            raise ValueError(f"unknown protocol reduction: {batch.reduction!r}")
        elif not result.shared_reduction:
            raise ValueError(
                "Independent term reductions require sum_means or global_microbatch"
            )
        else:
            output = result.objective_result()
    return _apply_aux_losses(
        output,
        batch.aux_losses,
        sequence_parallel=sequence_parallel,
        pooled_eval=(not training and batch.reduction == "global_microbatch"),
    )
