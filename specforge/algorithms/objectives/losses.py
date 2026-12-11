"""Token losses and position weights, independent of algorithm execution."""

import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial

import torch
import torch.nn.functional as F

from specforge.losses import fused as fused_loss
from specforge.losses.position_weights import (
    DPACE_LOSS_TYPES,
    dpace_weights,
    e2e_tv_weights,
)

from .base import check_options


@dataclass
class LossOutput:
    """Per-position loss values and reusable named statistics.

    Values and statistics retain gradients and are local to one chunk.
    Algorithms explicitly detach results used as supervision.
    """

    values: torch.Tensor
    statistics: dict[str, torch.Tensor] = field(default_factory=dict)


@dataclass(frozen=True)
class LossRegistration:
    """Mathematical loss definition and its data requirements.

    Attributes:
        compute: Reference per-position loss callable.
        requires: Capabilities the prediction set must provide.
        inputs: Additional batch/capture fields needed by the loss.
        contextual: Whether the mathematical formula receives LossContext.
        scope: Whether statistics require a whole prediction set.
        context_statistics: Names of the count/mass statistics consumed by the
            formula, or a callable(options, *, fixed_denominator) returning them
            when the need depends on the selected options.
    """

    compute: Callable
    requires: frozenset[str]
    inputs: tuple[str, ...] = ()
    contextual: bool = False
    outputs: Callable | None = None
    scope: str = "positions"
    input_kind: str = "categorical"
    capabilities: frozenset[str] = frozenset()
    context_statistics: frozenset[str] | Callable = frozenset()


_LOSSES = {}
_RESERVED_OPTIONS = {"logits", "labels", "teacher", "context"}
_CONTEXT_STATISTICS = frozenset(("supervised_count", "teacher_mass"))


def loss_registrations():
    """Return mathematical definitions and their input/statistics contracts."""
    return dict(_LOSSES)


def register_loss(
    name,
    *,
    requires=("logits", "labels"),
    inputs=(),
    contextual=False,
    outputs=None,
    scope=None,
    input_kind="categorical",
    capabilities=(),
    context_statistics=None,
):
    """Register a mathematical per-position loss and its reference formula.

    Args:
        name: Unique loss identifier; "default" is reserved.
        requires: Prediction capabilities required by this formula.
        inputs: Additional batch fields required for supervision/capture.
        scope: "positions" for independent values or "prediction" for whole-set
            statistics. Contextual extensions default to prediction scope.
        outputs: Optional reference callable for extra output requests. It receives
            (logits, labels, teacher, options, requested_outputs, context).
        context_statistics: Required context statistics: supervised_count and/or
            teacher_mass. Contextual extensions default to both for compatibility.
            A callable(options, *, fixed_denominator) may return them instead
            when the need depends on the selected options; a declared
            statistic is always delivered.
        contextual: Whether compute also accepts LossContext. scope separately
            declares whether values depend on whole-set statistics.

    Returns:
        A decorator preserving the callable. It must accept
        (logits, labels, teacher, **options), plus context when contextual, and
        return a tensor aligned with labels or a LossOutput with reusable
        statistics. Optimized kernels register separately.

    Raises:
        ValueError: The identifier is reserved or already registered.
    """

    if input_kind not in {"categorical", "binary", "features", "value"}:
        raise ValueError(f"Unknown loss input kind: {input_kind!r}")
    if callable(context_statistics):
        statistics = context_statistics
    else:
        statistics = frozenset(
            _CONTEXT_STATISTICS
            if context_statistics is None and contextual
            else context_statistics or ()
        )
    if (statistics and not contextual) or (
        not callable(statistics) and statistics - _CONTEXT_STATISTICS
    ):
        raise ValueError(
            "Context statistics require a contextual loss and supported names"
        )
    resolved_scope = scope or ("prediction" if contextual else "positions")
    if resolved_scope not in ("positions", "prediction"):
        raise ValueError(f"Unknown loss statistics scope: {resolved_scope!r}")

    def register(compute):
        if name == "default" or name in _LOSSES:
            raise ValueError(f"loss already registered or reserved: {name!r}")
        required = frozenset(requires)
        capture_inputs = tuple(inputs)
        if (
            "teacher_logits" in required
            and "target_last_hidden_states" not in capture_inputs
        ):
            capture_inputs += ("target_last_hidden_states",)
        _LOSSES[name] = LossRegistration(
            compute,
            required,
            capture_inputs,
            contextual,
            outputs,
            resolved_scope,
            input_kind,
            frozenset(capabilities),
            statistics,
        )
        return compute

    return register


def ce_outputs(
    compute,
    logits,
    labels,
    teacher=None,
    *,
    top_k=None,
    teacher_l1=False,
    teacher_l1_grad=True,
):
    """Return CE and explicitly requested intermediate outputs."""
    if teacher_l1 and (teacher is None or teacher.shape != logits.shape):
        raise ValueError("teacher_l1 requires aligned teacher and draft logits")
    result = compute(
        logits,
        labels,
        teacher_logits=teacher if teacher_l1 else None,
        top_k=top_k or 0,
        teacher_l1_grad=teacher_l1_grad,
    )
    statistics = {}
    if teacher_l1:
        statistics["teacher_l1"] = result.teacher_l1
    if top_k is not None:
        statistics.update(topk_ids=result.topk_ids, topk_values=result.topk_values)
    return LossOutput(result.cross_entropy, statistics)


def ce_output_options(requested):
    """Validate CE's optional outputs, shared by reference and fused execution."""
    unknown = requested.keys() - {"return_teacher_l1", "teacher_l1_grad", "top_k"}
    if unknown:
        raise ValueError(f"Unknown CE outputs: {sorted(unknown)}")
    teacher_l1 = requested.get("return_teacher_l1", False)
    teacher_l1_grad = requested.get("teacher_l1_grad", True)
    k = requested.get("top_k")
    if type(teacher_l1) is not bool:
        raise ValueError("return_teacher_l1 must be boolean")
    if type(teacher_l1_grad) is not bool:
        raise ValueError("teacher_l1_grad must be boolean")
    if k is not None and (type(k) is not int or k < 1):
        raise ValueError("top_k must be a positive integer")
    return {
        "teacher_l1": teacher_l1,
        "teacher_l1_grad": teacher_l1_grad,
        "top_k": k,
    }


def ce_reference_outputs(logits, labels, teacher, options, requested_outputs, context):
    """Compute ordinary CE plus requested statistics without changing its formula."""
    return ce_outputs(
        fused_loss.ce_l1_loss,
        logits,
        labels,
        teacher,
        **ce_output_options(requested_outputs),
    )


@register_loss("value", requires=(), input_kind="value")
def computed_value(values, labels, teacher=None):
    """Accept an already-computed per-position loss, preserving its gradient."""
    return values


@register_loss("bce", input_kind="binary")
def binary_cross_entropy(logits, labels, teacher=None):
    """Binary CE with soft targets, without position weighting or reduction."""
    return F.binary_cross_entropy_with_logits(logits, labels, reduction="none")


@register_loss("ce", outputs=ce_reference_outputs)
def cross_entropy(logits, labels, teacher=None):
    return F.cross_entropy(
        logits.to(torch.promote_types(logits.dtype, torch.float32)).reshape(
            -1, logits.shape[-1]
        ),
        labels.reshape(-1),
        reduction="none",
    ).reshape(labels.shape)


@register_loss(
    "soft_ce",
    requires=("logits", "labels", "teacher_logits"),
)
def soft_cross_entropy(logits, labels, teacher):
    return -(teacher.float().softmax(-1) * logits.float().log_softmax(-1)).sum(-1)


def ce_l1_output_options(requested):
    """Validate CE/L1's optional outputs, shared by reference and fused execution."""
    unknown = requested.keys() - {"top_k"}
    if unknown:
        raise ValueError(f"Unknown CE/L1 outputs: {sorted(unknown)}")
    k = requested.get("top_k")
    if k is not None and (type(k) is not int or k < 1):
        raise ValueError("top_k must be a positive integer")
    return {"top_k": k}


def ce_l1_outputs(
    compute,
    logits,
    labels,
    teacher,
    *,
    context=None,
    ce_weight=0.1,
    l1_weight=0.9,
    top_k=None,
):
    """Compute CE/L1 plus optional top-k candidates in a single pass."""
    terms = compute(
        logits,
        labels,
        teacher_logits=teacher,
        top_k=top_k or 0,
    )
    output = combine_ce_l1(
        terms.cross_entropy, terms.teacher_l1, context, ce_weight, l1_weight
    )
    if top_k is not None:
        output.statistics.update(topk_ids=terms.topk_ids, topk_values=terms.topk_values)
    return output


def ce_l1_reference_outputs(
    logits, labels, teacher, options, requested_outputs, context
):
    """Compute CE/L1 with optional top-k candidates."""
    return ce_l1_outputs(
        fused_loss.ce_l1_loss,
        logits,
        labels,
        teacher,
        context=context,
        **options,
        **ce_l1_output_options(requested_outputs),
    )


@register_loss(
    "ce_l1",
    requires=("logits", "labels", "teacher_logits"),
    contextual=True,
    outputs=ce_l1_reference_outputs,
    scope="positions",
    capabilities=("component_masks", "masked_ce_l1"),
    context_statistics=(),
)
def ce_l1(logits, labels, teacher, *, context=None, ce_weight=0.1, l1_weight=0.9):
    return ce_l1_outputs(
        fused_loss.ce_l1_loss,
        logits,
        labels,
        teacher,
        context=context,
        ce_weight=ce_weight,
        l1_weight=l1_weight,
    )


def combine_ce_l1(ce, l1, context, ce_weight, l1_weight):
    """Apply optional component supervision before combining CE and teacher L1."""
    raw_ce, raw_l1 = ce, l1
    if context is not None:
        if context.ce_mask is not None:
            ce = ce * context.ce_mask
        if context.l1_mask is not None:
            l1 = l1 * context.l1_mask
    ce = ce_weight * ce
    l1 = l1_weight * l1
    statistics = {"cross_entropy": raw_ce, "teacher_l1": raw_l1}
    if context is not None and context.ce_mask is not None:
        statistics.update(masked_ce=ce, masked_l1=l1)
    return LossOutput(ce + l1, statistics)


@register_loss("cosine", input_kind="features")
def cosine_alignment(logits, labels, teacher=None):
    """Sum cosine distances across feature groups, returning one value per position."""
    return (1 - F.cosine_similarity(logits.float(), labels.float(), dim=-1)).sum(-1)


def distillation_loss(compute):
    """Adapt a logits/teacher formula to the common token-loss signature."""

    def loss(logits, labels, teacher, **options):
        return compute(logits, teacher, **options)

    loss._options_from = compute
    return loss


for _name, _compute in {
    "renyi_half": fused_loss.renyi_half_loss,
    "neg_log_overlap": fused_loss.neg_log_overlap_loss,
    "kl": fused_loss.kl_div_loss,
    "reverse_kl": fused_loss.reverse_kl_div_loss,
    "js": fused_loss.js_div_loss,
    "tv": fused_loss.tv_loss,
    "nla": fused_loss.neg_log_acceptance_loss,
    "lk": fused_loss.lk_hybrid_loss,
}.items():
    register_loss(_name, requires=("logits", "labels", "teacher_logits"))(
        distillation_loss(_compute)
    )


@dataclass(frozen=True)
class LossContext:
    mask: torch.Tensor
    teacher_mass: torch.Tensor | None = None
    denominator: torch.Tensor | None = None
    supervised_count: torch.Tensor | None = None
    ce_mask: torch.Tensor | None = None
    l1_mask: torch.Tensor | None = None
    reduce_statistics: Callable | None = None


def lk_loss(mode, *, ce_compute=None):
    """Build an LK formula using the supplied CE primitive or its reference."""

    def compute(
        logits, labels, teacher, *, context, target="labels", kl_scale=1.0, kl_decay=1.0
    ):
        if target == "labels":
            ce = (
                ce_compute(logits, labels)
                if ce_compute is not None
                else -logits.float()
                .log_softmax(-1)
                .gather(-1, labels[..., None])
                .squeeze(-1)
            )
            acceptance = (-ce).exp()
        else:
            log_q = logits.float().log_softmax(-1)
            p = teacher.float().softmax(-1)
            ce = -(p * log_q).sum(-1)
            if context.teacher_mass is not None:
                p = p * context.teacher_mass[..., None]
            acceptance = torch.minimum(p, log_q.exp()).sum(-1)
        # Legacy EAGLE normalizes CE by all positions, acceptance by supervised ones.
        scale = 1
        mask = context.mask.float()
        count = (
            mask.sum() if context.supervised_count is None else context.supervised_count
        )
        accepted = (acceptance.detach() * mask).sum()
        denominator = context.denominator
        if context.reduce_statistics is not None:
            accepted, count, denominator = context.reduce_statistics(
                accepted, count, denominator
            )
        if denominator is not None:
            scale = denominator / count.where(count > 0, 1)
        if mode == "alpha":
            return (
                ce
                if target == "labels"
                else -torch.where(acceptance > 0, acceptance, 1).log() * scale
            )
        tv = (1 - acceptance) * scale
        if mode == "tv":
            return tv
        mean_acceptance = accepted / count.where(count > 0, 1)
        weight = kl_scale * torch.exp(-kl_decay * mean_acceptance)
        return weight * ce + (1 - weight) * tv

    return compute


def _lk_statistics(mode):
    """Statistics an LK selection reads.

    The teacher mass rescales teacher probabilities, so only a teacher target
    reads it. lk_lambda averages acceptance over the whole set; lk_alpha and
    lk_tv use the whole-set count only to rescale to a fixed denominator.
    """

    def statistics(options, *, fixed_denominator):
        needed = set()
        if options.get("target", "labels") == "teacher":
            needed.add("teacher_mass")
        if mode == "lambda" or fixed_denominator:
            needed.add("supervised_count")
        return needed

    return statistics


for _mode in ("alpha", "tv", "lambda"):
    register_loss(
        f"lk_{_mode}",
        contextual=True,
        scope="prediction" if _mode == "lambda" else "positions",
        context_statistics=_lk_statistics(_mode),
    )(lk_loss(_mode))


def _accepted_options(compute):
    """Keyword options a loss accepts, or None when its signature cannot tell."""
    try:
        parameters = inspect.signature(
            getattr(compute, "_options_from", compute), follow_wrapped=False
        ).parameters.values()
    except (TypeError, ValueError):
        return None
    parameters = list(parameters)
    if any(p.kind is p.VAR_KEYWORD for p in parameters):
        return None
    # The executor binds the data inputs by position: (logits, labels, teacher)
    # for a registered formula, (logits, targets) for a wrapped divergence.
    positional = [
        p for p in parameters if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    data = {p.name for p in positional[: 2 if hasattr(compute, "_options_from") else 3]}
    return {
        p.name
        for p in parameters
        if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        and p.name not in _RESERVED_OPTIONS | data
    }


def decay_weighting(gamma):
    """A block protocol's default weighting: exponential decay when gamma is set."""
    if gamma is None:
        return {"kind": "uniform"}
    return {"kind": "exponential", "gamma": gamma}


@dataclass(frozen=True)
class TokenLoss:
    """Select a common loss without replacing algorithm execution or auxiliary loss."""

    kind: str = "default"
    options: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.kind != "default" and self.kind not in _LOSSES:
            raise ValueError(f"unknown token loss: {self.kind!r}")
        if self.kind == "default" and self.options:
            raise ValueError("loss options require an explicit loss kind")
        if self.options:
            accepted = _accepted_options(self.registration.compute)
            unknown = self.options.keys() & _RESERVED_OPTIONS
            if accepted is not None:
                unknown |= self.options.keys() - accepted
            if unknown:
                raise ValueError(f"unknown {self.kind} options: {sorted(unknown)}")

        if self.kind == "ce_l1":
            check_options(
                nonnegative={
                    key: self.options.get(key, default)
                    for key, default in (("ce_weight", 0.1), ("l1_weight", 0.9))
                }
            )

        if self.kind in ("lk_alpha", "lk_tv", "lk_lambda"):
            accepted = {"target"} | (
                {"kl_scale", "kl_decay"} if self.kind == "lk_lambda" else set()
            )
            unknown = self.options.keys() - accepted
            if unknown:
                raise ValueError(f"unknown LK options: {sorted(unknown)}")
            if self.options.get("target", "labels") not in ("labels", "teacher"):
                raise ValueError("LK target must be labels or teacher")
            check_options(
                nonnegative={
                    key: self.options.get(key, 1.0) for key in ("kl_scale", "kl_decay")
                }
            )

    @property
    def registration(self):
        return _LOSSES["ce" if self.kind == "default" else self.kind]

    @property
    def requires(self):
        required = self.registration.requires
        if self.registration.contextual and self.options.get("target") == "teacher":
            required |= {"teacher_logits"}
        return required

    def context_statistics(self, *, fixed_denominator):
        """Context statistics the executor has to prepare for this selection.

        Args:
            fixed_denominator: Whether the term is normalized by a denominator
                fixed for the whole prediction set.
        """
        declared = self.registration.context_statistics
        if callable(declared):
            declared = frozenset(
                declared(self.options, fixed_denominator=fixed_denominator)
            )
            if declared - _CONTEXT_STATISTICS:
                raise ValueError(
                    f"unknown {self.kind} context statistics: "
                    f"{sorted(declared - _CONTEXT_STATISTICS)}"
                )
        return declared

    @property
    def inputs(self):
        inputs = self.registration.inputs
        if self.requires_teacher and "target_last_hidden_states" not in inputs:
            inputs += ("target_last_hidden_states",)
        return inputs

    @property
    def requires_teacher(self):
        return "teacher_logits" in self.requires

    def __call__(self, logits, labels, *, teacher=None, default=None, context=None):
        """Return per-position reference values, preserving the tensor-only API."""
        if self.kind == "default" and default is not None:
            return default
        return self.evaluate(logits, labels, teacher=teacher, context=context).values

    def evaluate(
        self, logits, labels, *, teacher=None, context=None, requested_outputs=None
    ):
        """Evaluate the mathematical reference loss without weighting or reduction.

        Args:
            logits: Draft scores with vocabulary in the final dimension.
            labels: Token IDs aligned with the scores' leading dimensions.
            teacher: Optional aligned teacher logits required by distillation.
            context: Optional supervision/normalization context for contextual losses.

        Returns:
            LossOutput containing per-position values and optional statistics.

        Raises:
            ValueError: Distillation teacher logits are absent or misaligned.
        """
        if self.requires_teacher and (teacher is None or teacher.shape != logits.shape):
            raise ValueError("distillation requires aligned teacher and draft logits")
        if requested_outputs:
            if self.registration.outputs is None:
                raise ValueError(
                    f"{self.kind} does not provide requested extra outputs"
                )
            return self.registration.outputs(
                logits, labels, teacher, self.options, requested_outputs, context
            )
        kwargs = {"context": context} if self.registration.contextual else {}
        result = self.registration.compute(
            logits, labels, teacher, **kwargs, **self.options
        )
        return result if isinstance(result, LossOutput) else LossOutput(result)


@torch.no_grad()
def _hard_token_probability(logits, labels, teacher):
    return logits.float().softmax(-1).gather(-1, labels[..., None]).squeeze(-1)


@torch.no_grad()
def _overlap_probability(logits, labels, teacher):
    return torch.minimum(logits.float().softmax(-1), teacher.float().softmax(-1)).sum(
        -1
    )


@dataclass(frozen=True)
class ChainWeightingSpec:
    """Declarative specification for a complete-chain position weighting rule.

    Decouples chain-level weighting into orthogonal, extensible parts:
    - ``probability``: per-slot acceptance estimator (hard token probability or
      teacher–draft distribution overlap).
    - ``credit``: callable ``(probability, mask, *, alpha) -> Tensor`` computing
      detached per-slot credit weights along each chain.
    - ``extra_requires``: additional supervision capabilities needed by
      ``probability`` (e.g. ``{"teacher_logits"}``).
    - ``compatible_losses`` / ``required_loss_capabilities``: optional token-loss
      pairing constraints enforced during objective resolution.
    """

    display_name: str
    default_alpha: float
    credit: Callable[..., torch.Tensor]
    probability: Callable
    extra_requires: frozenset[str] = frozenset()
    compatible_losses: frozenset[str] | None = None
    required_loss_capabilities: frozenset[str] = frozenset()
    incompatibility_hint: str = ""


_STATIC_WEIGHTINGS = frozenset({"uniform", "exponential", "geometric"})
_CHAIN_SPECS: dict[str, ChainWeightingSpec] = {}


def chain_weighting_registrations() -> dict[str, ChainWeightingSpec]:
    """Return registered complete-chain position weighting specifications."""
    return dict(_CHAIN_SPECS)


def register_chain_weighting(kind: str, spec: ChainWeightingSpec) -> ChainWeightingSpec:
    """Register a declarative complete-chain position weighting rule."""
    if kind in _STATIC_WEIGHTINGS:
        raise ValueError(f"cannot shadow built-in static weighting: {kind!r}")
    if kind in _CHAIN_SPECS:
        raise ValueError(f"chain weighting already registered: {kind!r}")
    _CHAIN_SPECS[kind] = spec
    return spec


for _dpace_kind in sorted(DPACE_LOSS_TYPES):
    register_chain_weighting(
        _dpace_kind,
        ChainWeightingSpec(
            "D-PACE",
            0.5,
            partial(dpace_weights, mode=_dpace_kind),
            _hard_token_probability,
        ),
    )

# D-PAL retains the current-slot overlap factor a_j in its suffix weight, which
# cancels the 1 / a_j derivative of log-acceptance losses (e.g. neg_log_overlap).
register_chain_weighting(
    "dpal",
    ChainWeightingSpec(
        "D-PAL",
        0.3,
        dpace_weights,
        _overlap_probability,
        extra_requires=frozenset({"teacher_logits"}),
    ),
)

# E2E-TV is a chain weighting (not a standalone token loss) whose credit omits
# current-slot a_j. Exactness with respect to -E[L] = -sum_k m_k prod_{i<=k}(1 - TV_i)
# holds for linear teacher-overlap TV losses ("tv", and "lk_tv" with
# target="teacher") at alpha == 0.0. Cold-start hybrid losses ("lk", "lk_lambda"
# with target="teacher", and "ce_l1") are also permitted: they add KL/CE terms
# to bootstrap low-overlap training and are therefore approximate rather than
# exact -E[L] gradients. At alpha == 0.0, a slot whose overlap rounds to 0 (for
# example early in BF16 training) zeroes downstream weights; set alpha > 0
# (e.g. 0.3) or pair with a hybrid loss for cold-start protection. Because
# weights are detached, the logged tv_loss scalar is a surrogate value rather
# than -E[L]; monitor accepted-length metrics for true chain progress.
register_chain_weighting(
    "e2e_tv",
    ChainWeightingSpec(
        "E2E-TV",
        0.0,
        e2e_tv_weights,
        _overlap_probability,
        extra_requires=frozenset({"teacher_logits"}),
        compatible_losses=frozenset({"tv", "lk_tv", "lk", "lk_lambda", "ce_l1"}),
        required_loss_capabilities=frozenset({"teacher_logits"}),
        incompatibility_hint=(
            "use 'dpal' or 'dpace' weighting for log-acceptance losses"
        ),
    ),
)


@dataclass(frozen=True)
class PositionWeighting:
    kind: str = "uniform"
    gamma: float | None = None
    factor: float | None = None
    alpha: float | None = None

    @property
    def chain_spec(self) -> ChainWeightingSpec | None:
        return _CHAIN_SPECS.get(self.kind)

    @property
    def is_chain(self) -> bool:
        return self.kind in _CHAIN_SPECS

    @property
    def requires(self):
        if self.kind == "uniform":
            return frozenset()
        flags = {"chain_positions"}
        spec = self.chain_spec
        if spec is not None:
            flags |= {"logits", "labels", "acceptance_chain"} | spec.extra_requires
        return frozenset(flags)

    def __post_init__(self):
        if self.kind not in _STATIC_WEIGHTINGS | _CHAIN_SPECS.keys():
            raise ValueError(f"unknown position weighting: {self.kind!r}")
        check_options(
            positive={"gamma": self.gamma},
            probabilities={"factor": self.factor, "alpha": self.alpha},
        )
        if (self.kind == "exponential") != (self.gamma is not None):
            raise ValueError("gamma is required only for exponential weighting")

        if (self.kind == "geometric") != (self.factor is not None):
            raise ValueError("factor is required only for geometric weighting")

        spec = self.chain_spec
        if spec is not None:
            if self.alpha is None:
                object.__setattr__(self, "alpha", spec.default_alpha)
        elif self.alpha is not None:
            names = " / ".join(
                dict.fromkeys(s.display_name for s in _CHAIN_SPECS.values())
            )
            raise ValueError(f"alpha is only valid for chain weightings ({names})")

    @property
    def chain_name(self) -> str:
        return self.chain_spec.display_name

    def chain_probability(self, logits, labels, teacher):
        """Return per-slot acceptance for the configured chain weighting."""
        return self.chain_spec.probability(logits, labels, teacher)

    def validate_losses(self, loss_configuration) -> None:
        """Verify that active categorical plan terms match this weighting's contract."""
        spec = self.chain_spec
        if spec is None:
            return
        active_categorical = [
            (name, term)
            for name, term in loss_configuration.terms.items()
            if term.in_plan
            and term.coefficient != 0
            and term.loss.registration.input_kind == "categorical"
        ]
        if spec.compatible_losses is not None:
            incompatible = [
                f"{name}={term.loss.kind!r}"
                for name, term in active_categorical
                if term.loss.kind not in spec.compatible_losses
            ]
            if incompatible:
                allowed = ", ".join(sorted(spec.compatible_losses))
                hint = (
                    f"; {spec.incompatibility_hint}"
                    if spec.incompatibility_hint
                    else ""
                )
                raise ValueError(
                    f"{spec.display_name} weighting is only compatible with token "
                    f"losses ({allowed}), got {', '.join(incompatible)}{hint}"
                )
        if spec.required_loss_capabilities:
            missing_caps = [
                f"{name}={term.loss.kind!r} (missing "
                f"{sorted(spec.required_loss_capabilities - term.loss.requires)})"
                for name, term in active_categorical
                if not spec.required_loss_capabilities <= term.loss.requires
            ]
            if missing_caps:
                raise ValueError(
                    f"{spec.display_name} weighting requires token losses providing "
                    f"{sorted(spec.required_loss_capabilities)}, got "
                    f"{', '.join(missing_caps)} "
                    "(for LK losses, set options.target='teacher')"
                )

    def __call__(self, weights, positions):
        if self.is_chain:
            raise ValueError(
                "Chain weighting requires complete chains in the batch executor"
            )
        if self.kind == "uniform":
            return weights
        if self.kind == "geometric":
            return weights * self.factor ** positions.clamp_min(0)
        return weights * torch.exp(-positions.float().clamp_min(0) / self.gamma)
