"""Execution implementations selected by projection and loss contracts."""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field

import torch

from ..losses import LossContext, TokenLoss
from ..predictions import Predictions

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TermInputs:
    """Resolved inputs for one loss term.

    Attributes:
        loss: Mathematical loss and its options, including precomputed values.
        mask: Supervised positions, shaped [units, positions].
        weights: Effective per-position weights, aligned with mask.
        denominator: Scalar used after additive chunk statistics are merged.
        context: Teacher-mass and normalization inputs for contextual losses.
    """

    loss: TokenLoss
    mask: torch.Tensor
    weights: torch.Tensor
    denominator: torch.Tensor
    context: LossContext
    reduction: str = "positions"


@dataclass
class GroupResult:
    """Unnormalized output of an execution implementation.

    Attributes:
        numerators: Term indices mapped to weighted scalar loss sums. Values
            must not include the term coefficient or division by its denominator.
        predictions: Optional output names mapped to predicted token IDs,
            shaped [units, positions], for metric computation.
        values: Per-position values by term, returned for unreduced requests.
        statistics: Term indices mapped to reusable named tensors. They retain gradients;
            algorithms detach supervision explicitly.
    """

    numerators: dict[int, torch.Tensor]
    predictions: dict[str, torch.Tensor] = field(default_factory=dict)
    statistics: dict[int, dict[str, torch.Tensor]] = field(default_factory=dict)
    values: dict[int, torch.Tensor] = field(default_factory=dict)


@dataclass(frozen=True)
class ExecutionRequest:
    """Data shared by applicability checks and kernel execution.

    Attributes:
        predictions: Deferred model predictions, or None for direct tensor requests.
        tensors: Supplied tensors by term index; reading them never projects the model.
        terms: Resolved inputs in the same order as LossPlan.terms.
        labels: Token targets shaped [units, positions].
        teacher: Optional teacher logits aligned with the selected vocabulary.
        outputs: Zero-argument callable that lazily projects and caches named
            outputs within this evaluation. Only compute callbacks may call it.
        requested_outputs: Extra intermediate results, separate from mathematical loss options.
        materialized: The same output cache; applicability checks may inspect
            whether it is populated without triggering projection.
    """

    predictions: Predictions | None
    terms: tuple[TermInputs, ...]
    labels: torch.Tensor
    teacher: torch.Tensor | None
    outputs: Callable | None
    materialized: dict
    # Intermediate requests require differentiable per-position results.
    unreduced: bool = False
    requested_outputs: dict = field(default_factory=dict)
    tensors: dict[int, torch.Tensor] = field(default_factory=dict)
    frozen_head_precision: str = "none"

    def tensor(self, index):
        """Get a supplied tensor or lazily project the named model output."""
        if index in self.tensors:
            return self.tensors[index]
        return self.outputs()[self.predictions.plan.terms[index].output]

    @property
    def input_tensor(self):
        """Tensor describing the actual execution device, dtype and emptiness."""
        return (
            next(iter(self.tensors.values()))
            if self.tensors
            else self.predictions.hidden
        )


@dataclass(frozen=True)
class Implementation:
    """A registered optimization and its applicability contract.

    Attributes:
        name: Unique identifier, also used to break equal-priority ties.
        priority: Selection priority; larger values are considered first.
        supports: Callable(request, group) returning None when applicable,
            otherwise a human-readable rejection reason. It must not project.
        category: Reference, generic optimization, or projection-specific optimization.
        losses: Mathematical definitions accepted by this implementation.
        compute: Callable(request, group) returning a GroupResult. Runtime
            failures propagate; they are not treated as applicability failures.
        auto: Whether the default (fused=None) may select it. An implementation
            that is not yet validated as a default registers False and runs
            only when fused is True.
        quantizes_frozen_head: Whether it projects the frozen head at
            frozen_head_precision. Such implementations alone serve the
            deferred logits term when that precision is set, and never
            otherwise.
    """

    name: str
    priority: int
    supports: Callable
    compute: Callable
    category: str = "generic"
    losses: tuple[str, ...] = ()
    auto: bool = True
    quantizes_frozen_head: bool = False


_IMPLEMENTATIONS = {}


def register_implementation(
    name,
    *,
    supports,
    priority=0,
    category="generic",
    losses=(),
    auto=True,
    quantizes_frozen_head=False,
):
    """Register an optimized implementation for one or more loss terms.

    Args:
        name: Unique implementation identifier.
        supports: Callable(request, group) returning None if supported or a
            rejection-reason string. It checks capabilities without projection.
        priority: Selection priority; higher values take precedence.
        category: "generic" for automatic optimization, "specialized" for projection-specific
            optimization, or "reference" for portable mathematical evaluation.
        losses: Supported mathematical loss names. Without a declaration, optimizations
            receive only ordinary categorical prediction requests. The reference
            implementation may accept all request forms.
        auto: False keeps the implementation out of default selection; it then
            runs only when fused is True.
        quantizes_frozen_head: True registers a frozen-head quantization for
            the declared losses; frozen_head_precision then accepts them.

    Returns:
        A decorator that registers and returns the compute callable unchanged.
        The callable accepts an ExecutionRequest and a tuple of term indices.

    Raises:
        ValueError: The decorated implementation's name is already registered.
    """

    if category not in ("generic", "specialized", "reference"):
        raise ValueError(f"Unknown implementation category: {category!r}")

    def register(compute):
        if name in _IMPLEMENTATIONS:
            raise ValueError(f"Execution implementation {name!r} is already registered")
        _IMPLEMENTATIONS[name] = Implementation(
            name,
            priority,
            supports,
            compute,
            category,
            tuple(losses),
            auto,
            quantizes_frozen_head,
        )
        return compute

    return register


def implementation_registrations():
    """Return registered contracts for inspection and generated documentation."""
    from . import (  # noqa: F401
        domino_ce,
        linear_ce,
        quantized_frozen_head,
        reference,
        token_kernels,
    )

    return dict(_IMPLEMENTATIONS)


def select_implementation(request, group=(0,), *, rejections=None, fused=False):
    """Choose the highest-priority compatible optimization or a reference.

    Args:
        fused: False evaluates the reference. None considers the
            implementations enabled by default and uses the reference where
            none applies; an unsupported device or dtype and a missing optional
            dependency are reasons to skip, not errors. True considers every
            implementation, propagates their dependency errors, and raises
            when no optimized implementation supports a categorical loss.

    Under frozen_head_precision, the deferred logits term considers only the
    implementations that quantize the frozen head and propagates their errors;
    it never falls back to full precision. Other terms select as usual.
    fused=False ignores the setting: compute_loss evaluates that reference on
    empty ranks.

    Support checks must not materialize predictions.
    """
    quantized = (
        fused is not False
        and request.frozen_head_precision != "none"
        and request.predictions is not None
        and any(request.predictions.plan.terms[i].output == "logits" for i in group)
    )
    candidates = sorted(
        (
            entry
            for entry in implementation_registrations().values()
            if entry.quantizes_frozen_head == quantized
            and (
                entry.category == "reference"
                or fused is True
                or (fused is None and entry.auto)
            )
        ),
        key=lambda entry: (entry.category == "reference", -entry.priority, entry.name),
    )
    relevant = []
    for entry in candidates:
        if entry.losses and any(
            request.terms[i].loss.kind not in entry.losses for i in group
        ):
            reason = "mathematical loss does not match"
        elif (
            entry.category != "reference"
            and not entry.losses
            and (
                request.predictions is None
                or request.unreduced
                or any(
                    request.terms[i].loss.registration.input_kind != "categorical"
                    for i in group
                )
            )
        ):
            reason = "intermediate and non-categorical requests require declared losses"
        else:
            try:
                reason = entry.supports(request, group)
            except (ImportError, ValueError) as error:
                if fused is not None or quantized:
                    raise
                reason = str(error)
            if reason is not None:
                relevant.append(f"{entry.name}: {reason}")
        if reason is None:
            if (
                fused is True
                and entry.category == "reference"
                and any(
                    request.terms[i].loss.registration.input_kind == "categorical"
                    for i in group
                )
            ):
                tensor = request.input_tensor
                if tensor.device.type not in ("cuda", "npu") or tensor.dtype not in (
                    torch.float16,
                    torch.bfloat16,
                    torch.float32,
                ):
                    raise ValueError(
                        "fused loss requires CUDA/ROCm/NPU FP16/BF16/FP32 inputs"
                    )
                kinds = ", ".join(request.terms[i].loss.kind for i in group)
                details = "; ".join(relevant)
                raise ValueError(
                    f"No fused implementation supports categorical loss ({kinds})"
                    + (f": {details}" if details else "")
                )
            return entry
        if rejections is not None:
            rejections.append(f"{entry.name}: {reason}")
    if quantized and len(group) == 1:
        kinds = ", ".join(request.terms[i].loss.kind for i in group)
        details = "; ".join(relevant)
        raise ValueError(
            f"frozen_head_precision={request.frozen_head_precision!r} has no "
            f"implementation for loss ({kinds})" + (f": {details}" if details else "")
        )
    return None


def compute_loss(request, group=(0,), *, fused=False, selection=None, key=0):
    """Execute declared terms through the common loss entry point.

    Args:
        request: Resolved supervision and direct or deferred prediction inputs.
        group: Term indices to compute together.
        fused: None selects a default-enabled optimization where one applies,
            True requires optimized execution, False evaluates the reference.
        selection: Optional distributed/resume selection tracker.
        key: Stable request identity within the algorithm.

    Returns:
        GroupResult with values or weighted numerators and requested statistics.
        Joint reference groups are evaluated independently without changing weights.
    """
    entry = (
        selection.resolve(request, group, key, fused=fused)
        if selection is not None
        else select_implementation(request, group, fused=fused)
    )
    if entry is not None and request.input_tensor.numel():
        return entry.compute(request, group)
    # Empty ranks still resolve the same kernel, but avoid zero-sized GPU launches.
    if len(group) == 1:
        reference = select_implementation(request, group)
        if reference is None:
            raise ValueError(
                "No reference implementation for the requested loss outputs"
            )
        return reference.compute(request, group)
    empty_fallback = entry is not None and not request.input_tensor.numel()
    result = GroupResult({})
    for index in group:
        item = compute_loss(
            request,
            (index,),
            fused=False if empty_fallback else fused,
            selection=None if empty_fallback else selection,
            key=key,
        )
        result.numerators.update(item.numerators)
        result.predictions.update(item.predictions)
        result.statistics.update(item.statistics)
        result.values.update(item.values)
    return result


class ExecutionSelection:
    """Validate group selections and retain their resume identity.

    The names dict is a live checkpoint mapping. Empty batches use the same
    selection, but the executor evaluates their zero-gradient reference path.
    Ranks resolve independently, so a host missing an optional kernel package
    would train with another implementation than the others: the step runner
    compares the ranks' names before a checkpoint records them.
    """

    def __init__(self):
        self.names = {}
        self._expected = None

    def restore(self, names):
        """Set the saved selections to check when real prediction inputs arrive."""
        self._expected = dict(names)
        self.names.clear()

    def resolve(self, request, group, prediction_index, *, fused=True):
        """Select on each call; log once per key and reject rank or resume disagreement."""
        if fused is False:
            return select_implementation(request, group)
        key = f"{prediction_index}:" + ",".join(map(str, group))
        reasons = []
        # Honor checkpoints written before automatic-mode NPU kernels existed.
        fallback = "split" if len(group) > 1 else "reference"
        effective_fused = (
            False
            if (
                fused is None
                and self._expected is not None
                and self._expected.get(key) == fallback
                and request.input_tensor.device.type == "npu"
            )
            else fused
        )
        entry = select_implementation(
            request, group, fused=effective_fused, rejections=reasons
        )
        name = entry.name if entry else fallback
        self.record(key, name, reasons=reasons)
        return entry

    def record(self, key, name, *, reasons=()):
        """Record a main or auxiliary implementation once and check consistency."""
        if key in self.names:
            if self.names[key] != name:
                raise ValueError(
                    f"Loss implementation changed for {key}: {self.names[key]} -> {name}"
                )
            return
        if self._expected is not None and self._expected.get(key) != name:
            raise ValueError(
                f"loss implementation {key} changed on resume: "
                f"{self._expected.get(key)!r} -> {name!r}"
            )
        self.names[key] = name
        logger.info(
            "Loss group %s uses %s%s",
            key,
            name,
            f"; skipped: {'; '.join(reasons)}" if reasons else "",
        )
