"""Training-only registry; no checkpoint, data-provider or launch registrations."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Optional

from .base import ObjectiveModel, SequenceParallelGroups, validate_anchor_sampling
from .configuration import (
    LossConfiguration,
    loss_definitions,
    resolve_loss_configuration,
)
from .execution_options import LossExecution
from .losses import PositionWeighting
from .moe_balance import BALANCING_OPTIONS, MoEBalancer, balancing_settings


@dataclass(frozen=True)
class WindowStatistic:
    """Window-wide ratio passed back to the objective during replay."""

    ratio_name: str
    argument_name: str

    def __post_init__(self):
        # The objective model's forward and the step runner pass these keywords
        # explicitly alongside ``**replay``.
        if self.argument_name in (
            "batch",
            "step",
            "total_steps",
            "prepass",
            "collect_detailed_metrics",
        ):
            raise ValueError(
                f"a window statistic cannot be passed as {self.argument_name!r}: "
                "the objective model's forward takes that keyword itself"
            )


@dataclass(frozen=True)
class TrainingRequirements:
    """Data and execution requirements used by canonical training composition."""

    capture_method: str | None = None
    explicit_initialization: bool = False
    supports_vocab_mapping: bool = False
    required_batch_size: int | None = None
    minimum_loss_tokens: int | None = None
    loss_mask_filter: Callable[[object], bool] | None = None
    supports_sequence_parallel: bool = False
    supports_ring_sequence_parallel: bool = False
    attention_backends: frozenset[str] = frozenset({"eager", "sdpa", "flex_attention"})
    #: Backends accepting ``training.batching=varlen``: one packed row whose
    #: samples are isolated by sequence metadata. Empty means padded only.
    varlen_attention_backends: frozenset[str] = frozenset()
    window_statistic: WindowStatistic | None = None
    #: Additive statistics returned in ``ObjectiveResult.statistics`` on every
    #: training forward, summed over the window and all data-parallel ranks and
    #: delivered to ``apply_statistics`` after the optimizer update succeeds.
    after_step_statistics: tuple[str, ...] = ()
    host_inputs: Callable | None = (
        None  # (batch tensors, draft config) -> extra tensors
    )
    #: Feature-loader workers when data.dataloader_num_workers is unset; None
    #: leaves the trainer's own default.
    dataloader_workers: int | None = None
    #: Whether an unset model.use_liger_kernel enables Liger RMSNorm/SwiGLU on a
    #: CUDA/ROCm trainer with a silu/swish draft. Only set where that
    #: combination was validated.
    liger_by_default: bool = False
    #: Whether supervised predictions never depend on prompt embeddings at media
    #: placeholders. ``spec_config.mtp`` turns this off for a single draft.
    supports_media: bool = False
    #: Whether evaluation runs the objective's diagnostics, for an objective
    #: whose evaluation reports them.
    evaluation_diagnostics: bool = False
    #: How a runner normalizes the loss: "window" pools one denominator over
    #: the optimizer window and the ranks; "microbatch" pools every term's
    #: denominator over the ranks of each micro-batch (the protocol's batches
    #: use the "global_microbatch" reduction).
    reduction: str = "window"
    #: Whether the objective samples block anchors (``prepare_blocks``); only
    #: such an objective can have its anchors drawn on the host.
    samples_anchors: bool = False
    #: Uniform numbers the objective draws per anchor besides the anchors
    #: (DSpine's replacement draw); a host draw provides them with the anchors.
    draws_per_anchor: int = 0

    def __post_init__(self):
        if self.reduction not in ("window", "microbatch"):
            raise ValueError(f"unknown reduction: {self.reduction!r}")
        if self.draws_per_anchor and not self.samples_anchors:
            raise ValueError("draws_per_anchor needs an objective that samples anchors")
        if self.supports_ring_sequence_parallel and not self.supports_sequence_parallel:
            raise ValueError(
                "supports_ring_sequence_parallel requires supports_sequence_parallel"
            )
        if len(set(self.after_step_statistics)) != len(self.after_step_statistics):
            raise ValueError(
                f"duplicate after_step_statistics: {self.after_step_statistics!r}"
            )
        if any(not isinstance(n, str) or not n for n in self.after_step_statistics):
            raise ValueError(
                "after_step_statistics entries must be non-empty strings, got "
                f"{self.after_step_statistics!r}"
            )
        if (
            self.window_statistic is not None
            and self.window_statistic.argument_name in self.after_step_statistics
        ):
            raise ValueError(
                f"statistic {self.window_statistic.argument_name!r} cannot be both "
                "a replay window_statistic and an after_step statistic"
            )


@dataclass(frozen=True)
class ProtocolRegistration:
    factory: type
    architectures: tuple[str, ...]
    inputs: tuple[str, ...]
    provides: frozenset[str]
    trains: tuple[str, ...]
    frozen: tuple[str, ...] = ()
    requires: frozenset[str] = frozenset()
    training: TrainingRequirements = TrainingRequirements()
    runtime_name: str | None = None  # Preserve existing data/rendezvous identifiers.
    resolve_requires: Callable | None = None
    validate_draft: Callable | None = None


_PROTOCOLS = {}
_DEFAULTS = {}


def register_protocol(
    name,
    *,
    architectures,
    inputs,
    provides,
    trains,
    frozen=(),
    requires=(),
    default=True,
    training=TrainingRequirements(),
    runtime_name=None,
    resolve_requires=None,
    validate_draft=None,
):
    """Register an algorithm objective and its training requirements.

    Args:
        name: Unique protocol identifier.
        architectures: Canonical architecture names supported by the protocol.
        inputs: Required batch tensor names.
        provides: Capabilities made available by the protocol's predictions.
        trains: Module paths that the objective trains.
        requires: Capabilities required regardless of the selected common loss.
        default: Whether this becomes the default for the listed architectures.
        training: Data, capture and execution requirements used by composition.
        runtime_name: Stable data/checkpoint identifier, when different from the objective.

    Returns:
        A decorator registering and returning the objective factory unchanged.

    The optional resolve_requires callback receives the configured objective
    and returns extra input capabilities, such as teacher logits for diagnostics.

    Raises:
        ValueError: The name or an architecture's default is already registered.
    """

    def register(factory):
        if name in _PROTOCOLS:
            raise ValueError(f"objective already registered: {name}")
        if default and any(architecture in _DEFAULTS for architecture in architectures):
            raise ValueError("architecture already has a default objective")
        _PROTOCOLS[name] = ProtocolRegistration(
            factory,
            tuple(architectures),
            tuple(inputs),
            frozenset(provides),
            tuple(trains),
            tuple(frozen),
            frozenset(requires),
            training,
            runtime_name,
            resolve_requires,
            validate_draft,
        )
        if default:
            _DEFAULTS.update(dict.fromkeys(architectures, name))
        return factory

    return register


@dataclass(frozen=True)
class ResolvedObjective:
    name: str
    registration: ProtocolRegistration
    objective: object
    weighting: PositionWeighting
    execution: LossExecution
    losses: LossConfiguration
    statistics_settings: dict = field(default_factory=dict)

    def required_inputs(self, draft_config) -> tuple[str, ...]:
        """Validate protocol draft constraints and union active MTP inputs."""
        if self.registration.validate_draft is not None:
            self.registration.validate_draft(draft_config)
        mtp = draft_config.spec_config.mtp_conditioning
        if mtp is None:
            return self.registration.inputs
        return tuple(dict.fromkeys(self.registration.inputs + mtp.REQUIRED_INPUTS))

    def sample_requirements(self, draft_config) -> tuple[int, Callable | None]:
        """Resolve (minimum_loss_tokens, loss_mask_filter) from static overrides or protocol."""
        from specforge.data.loss_mask import has_valid_anchor

        training = self.registration.training
        protocol = draft_config.spec_config.protocol
        if protocol is None:
            return (
                training.minimum_loss_tokens
                if training.minimum_loss_tokens is not None
                else 1
            ), training.loss_mask_filter
        min_tokens = (
            training.minimum_loss_tokens
            if training.minimum_loss_tokens is not None
            else protocol.anchor_span
        )
        loss_filter = (
            training.loss_mask_filter
            if training.loss_mask_filter is not None
            else partial(
                has_valid_anchor,
                min_anchor=protocol.min_anchor,
                anchor_span=protocol.anchor_span,
            )
        )
        return min_tokens, loss_filter

    @property
    def frozen_parameters(self):
        """Modules frozen by the protocol or disabled by zero loss coefficients."""
        disabled = tuple(
            module
            for key, definition in loss_definitions(self.objective).items()
            if self.losses.terms[key].coefficient == 0
            for module in definition.modules
        )
        return tuple(dict.fromkeys(self.registration.frozen + disabled))

    @property
    def requires_teacher(self):
        return "teacher_logits" in self.registration.requires | self.losses.requires


def _training_options(factory, options, training):
    """Let a protocol inherit defaults from the run before constructing it."""
    resolve = getattr(factory, "resolve_training_options", None)
    return resolve(options, dict(training)) if resolve is not None else options


def objective_record(name, options, *, training=None):
    """Options that fix the training trajectory: what a resume compares.

    An objective lists the options that only select what is logged in
    ``logging_options``; they are left out, for a saved record as well.
    """
    factory = _PROTOCOLS[name].factory
    if training is not None:
        options = _training_options(factory, options, training)
    logged = getattr(factory, "logging_options", ())
    # Keep text-only runs compatible with checkpoints predating vision masking.
    if name in ("dflash", "dspark") and not options.get("vision_token_ids"):
        logged = (*logged, "vision_token_ids")
    return {key: value for key, value in options.items() if key not in logged}


def resolve_objective(
    architecture, *, name=None, options=None, loss=None, weighting=None, training=None
):
    """Resolve algorithm and loss settings without constructing a model.

    Args:
        architecture: Canonical draft architecture name.
        name: Optional protocol name; otherwise use the architecture's default.
        options: Algorithm-specific objective constructor options.
        training: Optional run settings used by the protocol to fill omitted options.
        loss: Common mathematical loss configuration, or algorithm defaults.
        weighting: Common position-weighting configuration, or algorithm defaults.

    Returns:
        ResolvedObjective with the objective, concrete loss/weighting, execution
        options and registration updated with required capture inputs.

    Raises:
        ValueError: Selection is unknown/incompatible, options are shadowed,
            or required capabilities are unavailable.
    """
    name = name or default_protocol(architecture)
    if name not in _PROTOCOLS:
        raise ValueError(f"unknown objective: {name!r}")
    entry = _PROTOCOLS[name]
    if architecture not in entry.architectures:
        raise ValueError(f"objective {name!r} does not support {architecture}")
    options = dict(options or {})
    statistics = {}
    if "expert_routing" in entry.provides:
        taken = {key: options.pop(key) for key in BALANCING_OPTIONS if key in options}
        statistics = balancing_settings(taken)
    if training is not None:
        options = _training_options(entry.factory, options, training)
    objective = entry.factory(**options)
    if entry.resolve_requires is not None:
        entry = replace(
            entry, requires=entry.requires | entry.resolve_requires(objective)
        )
    loss_configuration, execution = resolve_loss_configuration(
        objective, {} if loss is None else loss
    )
    _reject_shadowed_options(
        options,
        weighting is not None,
        getattr(objective, "default_weighting_options", ()),
        "weighting",
    )
    if weighting is None:
        weighting = getattr(objective, "default_weighting", None) or {}
    position_weighting = PositionWeighting(**weighting)
    if "teacher_logits" in position_weighting.requires:
        if entry.training.supports_vocab_mapping:
            raise ValueError(
                f"{position_weighting.chain_name} weighting is not supported for "
                "protocols with vocabulary mapping: its weights would read a "
                "teacher renormalized over the draft vocabulary"
            )
        entry = replace(entry, requires=entry.requires | {"teacher_logits"})
    if execution.teacher_chunk_size and not entry.training.supports_vocab_mapping:
        raise ValueError("compact teacher requires a vocabulary-aware protocol")
    missing = (
        entry.requires | loss_configuration.requires | position_weighting.requires
    ) - entry.provides
    if missing:
        raise ValueError(
            f"protocol {name!r} lacks required capabilities: {sorted(missing)}"
        )
    position_weighting.validate_losses(loss_configuration)
    entry = replace(
        entry,
        inputs=tuple(
            dict.fromkeys(
                entry.inputs
                + loss_configuration.inputs
                + (
                    ("target_last_hidden_states",)
                    if "teacher_logits" in entry.requires
                    else ()
                )
            )
        ),
    )
    return ResolvedObjective(
        name,
        entry,
        objective,
        position_weighting,
        execution,
        loss_configuration,
        statistics_settings=statistics,
    )


def refuse_chain_weighting_over_sequence_shards(weighting, *, sp_size):
    """Refuse complete-chain weighting (D-PACE / D-PAL) for a sequence split over ranks.

    Args:
        weighting: The resolved position weighting.
        sp_size: Number of ranks one sequence is split over.

    Raises:
        ValueError: The weighting is a chain weighting and ``sp_size`` is above one.
    """
    if sp_size > 1 and weighting.is_chain:
        raise ValueError(
            f"{weighting.chain_name} weighting is not supported with sequence "
            "parallelism: chain weights are normalized within each sequence shard"
        )


def build_objective_model(
    draft_model,
    *,
    name=None,
    options=None,
    training=None,
    frozen=(),
    target_head=None,
    loss=None,
    weighting=None,
    frozen_modules=(),
    attention_backend=None,
    sequence_parallel: Optional[SequenceParallelGroups] = None,
    anchor_sampling="device",
    anchor_seed=None,
    has_media: bool = False,
):
    """Compose a draft model with its objective and selected loss execution.

    Args:
        draft_model: Constructed canonical draft model.
        name: Optional protocol name; defaults from the draft architecture.
        options: Algorithm-specific objective options.
        training: Optional run settings used by the protocol to fill omitted options.
        frozen: Additional module/parameter paths to freeze.
        target_head: Optional teacher head; it is frozen and kept in eval mode.
        loss: Common mathematical loss configuration.
        weighting: Common position-weighting configuration.
        frozen_modules: Frozen modules of the composed model that a runner
            keeps out of sharding and out of the optimizer (bound target
            tables, the teacher head).
        attention_backend: The attention backend the run trains with, for a
            protocol whose rollout depends on it.
        sequence_parallel: The process groups of the sequence-parallel axis
            (the ring group, the Ulysses group and their product, over which
            loss statistics of one sequence are reduced). Given with the
            ``usp`` backend and with no other.
        anchor_sampling: "device" draws block anchors in the forward from the
            global generator; "host" draws them before placement from
            (anchor_seed, sample id, epoch). Only an objective that samples
            anchors accepts "host".
        anchor_seed: The run's seed for host-drawn anchors.

    Returns:
        ObjectiveModel wrapping the existing draft and optional teacher head.
        Parameter freezing is applied to these modules after compatibility checks.

    Raises:
        ValueError: Requested capabilities, vocabulary optimization, or freezing
            settings are incompatible with the model/protocol.
    """
    resolved = resolve_objective(
        draft_model.config.draft.architecture,
        name=name,
        options=options,
        training=training,
        loss=loss,
        weighting=weighting,
    )
    name, entry, objective = resolved.name, resolved.registration, resolved.objective
    entry = replace(entry, inputs=resolved.required_inputs(draft_model.config.draft))
    # Before anything below changes the supplied draft (freezing).
    validate_anchor_sampling(name, entry.training, anchor_sampling, anchor_seed)
    if type(has_media) is not bool:
        raise TypeError("has_media must be a bool")
    if has_media and (
        not entry.training.supports_media
        or draft_model.config.draft.spec_config.mtp_conditioning is not None
    ):
        raise ValueError(
            f"objective {name!r} with this draft config does not support prompts with media"
        )
    if (
        attention_backend is not None
        and attention_backend not in entry.training.attention_backends
    ):
        raise ValueError(
            f"objective {name!r} does not train with attention backend "
            f"{attention_backend!r}; it supports "
            f"{sorted(entry.training.attention_backends)}"
        )
    if sequence_parallel is not None and not entry.training.supports_sequence_parallel:
        raise ValueError(f"objective {name!r} does not support sequence parallelism")
    if (
        sequence_parallel is not None
        and not entry.training.supports_ring_sequence_parallel
    ):
        ring_group = getattr(sequence_parallel, "ring_group", None)
        ring_size_fn = getattr(ring_group, "size", None)
        ring_size = int(ring_size_fn()) if callable(ring_size_fn) else 1
        if ring_size > 1:
            raise ValueError(
                f"objective {name!r} does not yet support ring sequence parallelism "
                f"(sp_ring_size={ring_size}); set training.sp_ring_size=1 to use Ulysses SP"
            )
    if attention_backend == "usp" and sequence_parallel is None:
        raise ValueError("attention backend 'usp' needs the sequence-parallel groups")
    if sequence_parallel is not None:
        if attention_backend != "usp":
            raise ValueError(
                "sequence-parallel groups need attention backend 'usp', not "
                f"{attention_backend!r}: no other backend splits the sequence, "
                "and its loss statistics would still be reduced over the groups"
            )
        refuse_chain_weighting_over_sequence_shards(
            resolved.weighting, sp_size=sequence_parallel.size
        )
    if resolved.execution.teacher_chunk_size:
        from torch import nn

        from specforge.modeling.draft.bindings import BoundLMHead

        if not (
            isinstance(target_head, BoundLMHead)
            or isinstance(target_head, nn.Linear)
            and target_head.bias is None
        ):
            raise ValueError("compact teacher requires a linear teacher head")
        draft = draft_model.config.draft
        if draft.draft_vocab_size >= draft.vocab_size:
            raise ValueError("compact teacher requires a reduced draft vocabulary")
    requested = tuple(frozen)
    # a protocol may freeze an optional head this draft disables (set to None)
    declared = resolved.frozen_parameters
    frozen, to_freeze = [], []
    for prefix in requested + tuple(declared):
        try:
            try:
                module = draft_model.get_submodule(prefix)
            except AttributeError:
                module = draft_model.get_parameter(prefix)
        except AttributeError as error:
            if (
                prefix in declared
                and prefix not in requested
                and hasattr(draft_model, prefix)
                and getattr(draft_model, prefix) is None
            ):
                continue
            raise ValueError(
                f"unknown frozen parameter or module: {prefix!r}"
            ) from error
        frozen.append(prefix)
        to_freeze.append(module)
    frozen = tuple(frozen)
    uncovered = [
        key
        for key, parameter in draft_model.named_parameters()
        if parameter.requires_grad
        and not any(
            key == prefix or key.startswith(prefix + ".")
            for prefix in entry.trains + frozen
        )
    ]
    if uncovered:
        raise ValueError(
            f"objective {name!r} does not train serving parameters: {uncovered}"
        )
    for module in to_freeze:
        module.requires_grad_(False)
    return ObjectiveModel(
        draft_model,
        objective,
        target_head,
        registration=entry,
        name=name,
        loss_configuration=resolved.losses,
        weighting=resolved.weighting,
        frozen_parameters=frozen,
        execution=resolved.execution,
        frozen_modules=frozen_modules,
        attention_backend=attention_backend,
        sequence_parallel=sequence_parallel,
        anchor_sampling=anchor_sampling,
        anchor_seed=anchor_seed,
        has_media=has_media,
        statistics=MoEBalancer.from_settings(
            draft_model,
            resolved.statistics_settings,
            balance_term="moe_balance" in resolved.losses.aux_coefficients,
        ),
    )


def _reject_shadowed_options(options, replaced, names, selection):
    given = {key for key, value in (options or {}).items() if value is not None}
    shadowed = sorted(given & set(names)) if replaced else []
    if shadowed:
        raise ValueError(
            f"{shadowed} only configure the default {selection}; "
            f"set them in the explicit {selection} instead"
        )


def protocol_registrations():
    """Return a shallow copy of the protocol-name to registration mapping."""
    return dict(_PROTOCOLS)


def default_protocol(architecture):
    """Return the default protocol name for an architecture.

    Args:
        architecture: Canonical draft architecture name.

    Returns:
        The registered default protocol identifier.

    Raises:
        ValueError: No default is registered for the architecture.
    """
    if architecture not in _DEFAULTS:
        raise ValueError(f"no default objective for {architecture!r}")
    return _DEFAULTS[architecture]


# Existing training callers use these names until the entry-point PR is updated.
objective_registrations = protocol_registrations
default_objective = default_protocol
register_objective = register_protocol
