"""Detached, chunked diagnostics of deferred predictions."""

from functools import partial

import torch

from specforge.algorithms.metrics.dflash import (
    dflash2_selector_diagnostics,
    dflash_greedy_diagnostics,
    dflash_teacher_terms,
    dflash_unary_diagnostics,
    reduce_dflash_metric_terms,
)
from specforge.algorithms.metrics.dflash_terms import DFlashMetricTerms
from specforge.algorithms.metrics.report import format_block_metrics


def accepted_length_tag(protocol) -> str:
    """Accepted-length metric tag: walks that start after an external T1 say so."""
    return "t1_conditioned_" if protocol.num_external_candidates else ""


def _walk_terms(runtime, accepted, anchors, valid, *, step_offset=1):
    """Compute walk accepted length over the full sorted anchor sequence under SP."""
    from specforge.algorithms.metrics.blocks import compute_walk_accepted_length_terms

    sp = runtime.sequence_parallel
    if sp is not None and sp.size > 1:
        accepted = sp.all_gather_sequence(accepted, dim=1)
        anchors = sp.all_gather_sequence(anchors, dim=1)
        valid = sp.all_gather_sequence(valid, dim=1)
        total, visits = compute_walk_accepted_length_terms(
            accepted, anchors, valid, step_offset=step_offset
        )
        return total / sp.size, visits / sp.size
    return compute_walk_accepted_length_terms(
        accepted, anchors, valid, step_offset=step_offset
    )


def block_diagnostics(
    runtime,
    predictions,
    blocks,
    *,
    enabled,
    chunk_size,
    teacher_metrics=False,
    top_k=16,
    selector=None,
    selector_alpha=None,
    length_tag="",
    walk_step=1,
    prediction_start=1,
):
    """Build a deferred report; no projection occurs when diagnostics are disabled.

    chunk_size is the protocol's loss chunk. selector_alpha is the effective
    selector coefficient, or None while the selector objective does not train.
    """
    if not enabled:
        return None
    return partial(
        collect_block_metrics,
        runtime,
        predictions,
        blocks,
        chunk_size=chunk_size,
        top_k=selector.top_k if selector is not None else top_k,
        selector=selector,
        selector_alpha=selector_alpha,
        teacher_metrics=teacher_metrics,
        length_tag=length_tag,
        walk_step=walk_step,
        prediction_start=prediction_start,
    )


def report_token_loss(calc):
    """Report the executed token term as the wrappers named it: ce_loss or lk_loss.

    A loss the wrappers never ran is named after its kind, as ``<kind>_loss``.
    """
    term = calc.request.terms[0]
    kind = term.loss.kind
    name = "lk_loss" if kind.startswith("lk_") else f"{kind}_loss"
    calc.ratios[name] = (calc.numerators[0].detach(), term.denominator)


def diagnostic_slices(runtime, predictions, chunk_size):
    """Split units as the loss does: an explicit size wins and zero means unsplit."""
    explicit = runtime.execution.chunk_size
    units = predictions.mask.shape[0]
    if units == 0:
        return []
    size = (chunk_size if explicit is None else explicit) or units
    return [slice(start, min(start + size, units)) for start in range(0, units, size)]


def diagnostic_weights(runtime, predictions, slices):
    """Reuse objective weighting, including complete-chain acceptance statistics."""
    from .execution import ChainStatistics, chain_weights

    if not slices:
        return predictions.mask.float()
    weighting = predictions.plan.terms[0].weighting or runtime.weighting
    if weighting.is_chain:
        probabilities = []
        for part in slices:
            p = predictions.select(part)
            logits = p.project()["logits"].float()
            teacher = (
                p.teacher.logits() if "teacher_logits" in weighting.requires else None
            )
            probabilities.append(weighting.chain_probability(logits, p.labels, teacher))
            del logits, teacher
        statistics = ChainStatistics(predictions.mask, torch.cat(probabilities))
        return chain_weights([predictions], [statistics], weighting)[0][0].view_as(
            predictions.mask
        )
    return weighting(predictions.mask.float(), predictions.positions)


@torch.no_grad()
def collect_block_metrics(
    runtime,
    predictions,
    blocks,
    *,
    chunk_size,
    top_k,
    selector,
    selector_alpha=None,
    teacher_metrics=True,
    length_tag="",
    walk_step=1,
    prediction_start=1,
):
    """Project bounded chunks and return additive ratios/counts without changing loss."""
    units, size = predictions.mask.shape
    slices = diagnostic_slices(runtime, predictions, chunk_size)
    weights = diagnostic_weights(runtime, predictions, slices)
    terms = None
    for part in slices:
        p = predictions.select(part)
        hidden = p.hidden.unsqueeze(0)
        labels, mask = p.labels.unsqueeze(0), p.mask.unsqueeze(0)
        logits = p.project()["logits"].float().unsqueeze(0)
        width = min(top_k, logits.shape[-1])
        unary = dflash_unary_diagnostics(logits, labels, top_k=width)
        del logits
        loss_weights = weights[part].unsqueeze(0)
        position_den = mask.sum((0, 1))
        predecessors = blocks.predecessors.reshape(units, size)[part].unsqueeze(0)
        selected = None
        if selector is not None:
            selected = dflash2_selector_diagnostics(
                candidate_selector=selector,
                unary=unary,
                hidden=hidden,
                target_ids=labels,
                predecessor_ids=predecessors,
                loss_weights=loss_weights,
                weight_mask=mask,
            )
        greedy = dflash_greedy_diagnostics(
            candidate_selector=selector,
            unary=unary,
            hidden=hidden,
            target_ids=labels,
            predecessor_ids=predecessors,
            weight_mask=mask,
            position_den=position_den,
            prediction_start=prediction_start,
        )
        teacher = dflash_teacher_terms(
            lambda value: value,
            unary=unary,
            greedy_ids=greedy.selected_ids,
            aligned_target_hidden=(
                p.teacher.logits().unsqueeze(0)
                if teacher_metrics and p.teacher is not None
                else None
            ),
            weight_mask=mask,
            position_den=position_den,
            prediction_start=prediction_start,
        )
        chunk = reduce_dflash_metric_terms(
            unary=unary,
            selector=selected,
            greedy=greedy,
            teacher=teacher,
            target_ids=labels,
            weight_mask=mask,
            loss_weights=loss_weights,
            position_den=position_den,
            block_index=torch.arange(part.start, part.stop, device=hidden.device)[None],
            total_blocks=units,
            prediction_start=prediction_start,
        )
        del unary
        terms = (
            chunk
            if terms is None
            else DFlashMetricTerms(*(a + b for a, b in zip(terms, chunk)))
        )
    if terms is None:
        width = min(top_k, predictions.project()["logits"].shape[-1])
        terms = DFlashMetricTerms.zeros(
            size,
            anchors_shape=blocks.anchors.shape,
            has_selector=selector is not None,
            device=predictions.mask.device,
        )
    else:
        terms = terms._replace(
            unary_block_accepted=terms.unary_block_accepted.view_as(blocks.anchors),
            selector_block_accepted=(
                terms.selector_block_accepted.view_as(blocks.anchors)
                if selector is not None
                else terms.selector_block_accepted
            ),
        )
    token, kl_weight = predictions.plan.terms[0].loss, None
    if token.kind == "lk_lambda" and token.options.get("target", "labels") == "labels":
        kl_weight = (
            token.options.get("kl_scale", 1.0),
            token.options.get("kl_decay", 1.0),
        )
    ratios, sums = format_block_metrics(
        terms,
        blocks.weights,
        blocks.anchors,
        width,
        has_selector=selector is not None,
        has_teacher=teacher_metrics and predictions.teacher is not None,
        selector_alpha=selector_alpha,
        kl_weight=kl_weight,
        length_tag=length_tag,
        step_offset=walk_step,
        prediction_start=prediction_start,
        walk_fn=partial(_walk_terms, runtime),
    )
    sp = runtime.sequence_parallel
    if kl_weight is not None and sp is not None and sp.size > 1:
        kl_scale, kl_decay = kl_weight
        accepted, count = ratios["target_probability"]
        g_accepted, g_count, _ = sp.reduce_statistics(accepted, count, None)
        share = kl_scale * torch.exp(-kl_decay * g_accepted / g_count.clamp_min(1.0))
        ratios["objective/lk_kl_weight"] = (share * count, count)
    return ratios, sums


def diagnostic_requirements(objective):
    """Request teacher capture only when the objective enables teacher diagnostics."""
    if type(objective.teacher_metrics) is not bool:
        raise ValueError("teacher_metrics must be boolean")
    return frozenset({"teacher_logits"}) if objective.teacher_metrics else frozenset()


def prediction_diagnostics(
    runtime,
    predictions,
    blocks,
    measure,
    *,
    enabled,
    chunk_size,
    slots=slice(None),
    step_offset=1,
    length_tag="",
):
    """Defer algorithm metrics over whole prediction blocks until a logging step."""
    if not enabled:
        return None
    return partial(
        collect_prediction_metrics,
        runtime,
        predictions,
        blocks,
        measure,
        chunk_size=chunk_size,
        slots=slots,
        step_offset=step_offset,
        length_tag=length_tag,
    )


@torch.no_grad()
def collect_prediction_metrics(
    runtime,
    predictions,
    blocks,
    measure,
    *,
    chunk_size,
    slots,
    step_offset=1,
    length_tag="",
):
    """Merge additive chunk reports before computing walks across sampled anchors.

    The measure callback receives projected outputs, labels, masks and optional
    teacher logits. It returns ratio pairs and named greedy token predictions.
    """
    ratios, prefixes = {}, {}
    slices = diagnostic_slices(runtime, predictions, chunk_size)
    weights = diagnostic_weights(runtime, predictions, slices)
    # Run one empty slice when a rank has zero units so it still emits zero
    # numerator/denominator pairs with the populated schema for all_reduce.
    for part in slices or (slice(0, 0),):
        chunk = predictions.select(part)
        teacher = chunk.teacher.logits() if chunk.teacher is not None else None
        values, tokens = measure(
            chunk.project(), chunk.labels, chunk.mask, teacher, weights[part]
        )
        del teacher
        for name, pair in values.items():
            ratios[name] = (
                tuple(a + b for a, b in zip(ratios[name], pair))
                if name in ratios
                else pair
            )
        for name, ids in tokens.items():
            accepted = (ids[..., slots] == chunk.labels[..., slots]) & (
                chunk.mask[..., slots] > 0
            )
            prefixes.setdefault(name, []).append(
                accepted.long().cumprod(-1).sum(-1).float()
            )
    valid = (predictions.mask[..., slots] > 0).any(-1).view_as(blocks.anchors)
    for name, chunks in prefixes.items():
        ratios[f"{name}/{length_tag}walk_accepted_length"] = _walk_terms(
            runtime,
            torch.cat(chunks).view_as(blocks.anchors),
            blocks.anchors,
            valid,
            step_offset=step_offset,
        )
    sums = {}
    if getattr(blocks, "sequence_ids", None) is not None:
        sums[f"{runtime.objective_name}/supervised_slots"] = (
            predictions.mask.count_nonzero()
        )
    return ratios, sums


@torch.no_grad()
def measure_predictions(runtime, predictions, measure):
    """Sum a measure over the supervised units of one unsplit prediction set.

    An explicit loss chunk size bounds the units projected at once here too.
    The measure receives each chunk, its projected outputs and the supervision
    the loss resolves for it (labels, vocabulary-eligible mask, teacher logits
    and teacher mass in the draft vocabulary) and returns additive tensors by
    name.
    """
    from .execution import prediction_slices, prepare_supervision

    supervised = predictions.select(predictions.mask.any(-1).nonzero().flatten())
    totals = {}
    for part in prediction_slices(supervised, runtime.execution.chunk_size or 0):
        chunk = supervised.select(part)
        supervision = prepare_supervision(
            chunk, None, runtime.weighting, runtime.execution, teacher_mass=True
        )
        for name, value in measure(chunk, chunk.project(), supervision).items():
            totals[name] = totals[name] + value if name in totals else value
        del supervision
    return totals
