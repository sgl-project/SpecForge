"""Public draft loading: files and weight plans, never training state."""

import logging

import torch

from specforge.checkpoint import apply_weight_plan, make_weight_plan
from specforge.checkpoint.initialization import (
    make_initialization_plan,
    resolve_bindings,
)
from specforge.checkpoint.resolve import (
    read_checkpoint,
    read_target_config,
    resolve_directory,
)
from specforge.checkpoint.target import TargetWeights
from specforge.checkpoint.tensors import TensorStore
from specforge.config.draft import DraftConfig
from specforge.config.draft.architecture import PEagleSpec
from specforge.config.draft.architecture.features import TargetFeatureSpec
from specforge.config.draft.codec.target import validate_target
from specforge.modeling import build_draft_model
from specforge.modeling.draft.models.vocabulary import DraftVocabulary


logger = logging.getLogger(__name__)

_MASK_TOKEN_MIN_REFERENCE_RATIO = 1e-2


def _mask_token_id(config: DraftConfig) -> int | None:
    """Return the mask token id for specs that define one."""
    spec = config.spec_config
    target_features = getattr(spec, "target_features", None)
    if isinstance(target_features, TargetFeatureSpec):
        return target_features.mask_token_id
    if isinstance(spec, PEagleSpec):
        return spec.mask_token_id
    return None


def _warn_if_mask_token_weight_is_dead(
    embedding_weight: torch.Tensor,
    mask_token_id: int,
    *,
    sample_size: int = 1024,
) -> bool:
    """Warn when a mask token row is near-zero relative to sampled live rows."""
    if embedding_weight.device.type == "meta":
        return False

    with torch.no_grad():
        weight = embedding_weight.detach()
        mask_norm = weight[mask_token_id].float().norm()
        num_rows = weight.shape[0]
        sample_rows = min(num_rows, max(sample_size, 1))
        indices = (
            torch.linspace(
                0,
                num_rows - 1,
                steps=sample_rows,
                device=weight.device,
            )
            .long()
            .unique()
        )
        reference_norm = weight[indices].float().norm(dim=1).median()

    if reference_norm <= 0 or not torch.isfinite(reference_norm):
        return False
    ratio = float(mask_norm / reference_norm)
    if ratio < _MASK_TOKEN_MIN_REFERENCE_RATIO:
        logger.warning(
            "mask_token_id=%d has embedding norm %.6g, only %.4g%% of the "
            "sampled median %.6g. This row may be untrained; use a live "
            "token id or initialize the row.",
            mask_token_id,
            float(mask_norm),
            ratio * 100,
            float(reference_norm),
        )
        return True
    return False


def _check_mask_token_embedding(model, config: DraftConfig) -> None:
    mask_token_id = _mask_token_id(config)
    if mask_token_id is None:
        return
    embedding = getattr(model, "embed_tokens", None)
    weight = getattr(embedding, "weight", None)
    if weight is None:
        return
    if getattr(embedding, "_bound", True) is False:
        return
    _warn_if_mask_token_weight_is_dead(weight, mask_token_id)


def _target_config(source, cache_dir):
    if isinstance(source, TargetWeights):
        return source.config
    if source is None:
        return None
    return read_target_config(source, cache_dir=cache_dir)


def _target_store(source, config, from_target, cache_dir):
    if source is None or not (config.target_bindings or from_target):
        return None
    return (
        source
        if isinstance(source, TargetWeights)
        else TensorStore(resolve_directory(source, cache_dir=cache_dir))
    )


def read_draft(
    source,
    *,
    target=None,
    adapter=None,
    cache_dir=None,
):
    """Read structure and tensor references without constructing/loading a model.

    target is a checkpoint path/repository, not a target model instance. A source
    must contain a canonical config.json.
    """
    target_config = _target_config(target, cache_dir)
    return read_checkpoint(
        source,
        target_config=target_config,
        adapter=adapter,
        cache_dir=cache_dir,
    )


def _fixed_state(config, backend):
    preview = build_draft_model(
        config, device="meta", dtype=torch.float32, backend=backend
    )
    return {
        f"{prefix}.{name}" if prefix else name
        for prefix, module in preview.named_modules()
        for name in getattr(module, "fixed_dtype_buffers", ())
    }


def _dtype(requested, checkpoint, backend):
    if requested is not None:
        if not isinstance(requested, torch.dtype) or not requested.is_floating_point:
            raise ValueError("dtype must be a floating-point torch.dtype")
        return requested
    fixed = _fixed_state(checkpoint.config, backend)
    types = {
        ref.info.dtype
        for name, ref in checkpoint.weights.items()
        if name not in fixed
        and isinstance(ref.info.dtype, torch.dtype)
        and ref.info.dtype.is_floating_point
    }
    if len(types) != 1:
        raise ValueError(
            "checkpoint has mixed/no floating dtypes; pass dtype explicitly"
        )
    return types.pop()


def _validate_vocabulary(model, plan):
    loaded = dict(plan.weights).keys()
    for name, module in model.named_modules():
        if not isinstance(module, DraftVocabulary):
            continue
        keys = {f"{name}.t2d", f"{name}.d2t"}
        if keys <= loaded:
            module.validate_draft_state()
        elif keys & loaded:
            raise ValueError("load t2d and d2t together as one vocabulary mapping")


def load_draft(
    source,
    *,
    target=None,
    draft=None,
    adapter=None,
    device="cpu",
    dtype=None,
    backend="eager",
    cache_dir=None,
):
    """Restore canonical draft weights; optional draft is an equality check.

    Constructs on meta for preflight, then constructs the real model once and
    copies into its initialized tensors. Missing weights are never randomized.
    """
    target_config = _target_config(target, cache_dir)
    checkpoint = read_checkpoint(
        source,
        target_config=target_config,
        adapter=adapter,
        cache_dir=cache_dir,
    )
    if draft is not None and (
        type(draft) is not DraftConfig or draft != checkpoint.config
    ):
        raise ValueError(
            "supplied draft does not match checkpoint structure; use weights_from for a new structure"
        )
    dtype = _dtype(dtype, checkpoint, backend)
    preview = build_draft_model(
        checkpoint.config, device="meta", dtype=dtype, backend=backend
    )
    target_store = _target_store(target, checkpoint.config, None, cache_dir)
    plan = make_weight_plan(
        preview,
        checkpoint.weights,
        bindings=resolve_bindings(checkpoint.config, target_store, target_config),
    )
    model = build_draft_model(
        checkpoint.config, device=device, dtype=dtype, backend=backend
    )
    # dtype is the caller's; the artifact format and auto_map describe the source dir
    skipped = {"dtype", "torch_dtype", "specforge_artifact", "auto_map"}
    for key, value in checkpoint.hf_metadata.items():
        if key not in skipped:
            setattr(model.config, key, value)
    apply_weight_plan(model, plan)
    _validate_vocabulary(model, plan)
    _check_mask_token_embedding(model, checkpoint.config)
    return model.eval()


def initialize_draft(
    draft,
    *,
    target=None,
    weights_from=None,
    mapping=None,
    allow_new=(),
    require_loaded=(),
    cast_target_copies=(),
    from_target=None,
    device="cpu",
    dtype=torch.float32,
    backend="eager",
    cache_dir=None,
):
    """Construct scratch/new-structure weights, optionally copying explicit sources.

    This entry point accepts neither checkpoint continuation nor training resume;
    those use load_draft and the training layer's state restoration respectively.
    require_loaded names parameter/module prefixes that may not be initialized anew;
    a prefix naming a head the draft disables (None) requires nothing.
    cast_target_copies names from_target destinations that cast to dtype.
    """
    if type(draft) is not DraftConfig:
        raise TypeError("draft must be a resolved DraftConfig")
    target_config = _target_config(target, cache_dir)
    if target_config is not None:
        validate_target(draft, target_config)
        from specforge.checkpoint.native import validate_target_initialization

        validate_target_initialization(draft, target_config, from_target)
    checkpoint = (
        None
        if weights_from is None
        else read_checkpoint(
            weights_from,
            check_target=False,
            target_config=target_config,
            cache_dir=cache_dir,
        )
    )
    preview = build_draft_model(draft, device="meta", dtype=dtype, backend=backend)
    target_store = _target_store(target, draft, from_target, cache_dir)
    plan = make_initialization_plan(
        preview,
        weights_from=checkpoint,
        mapping=mapping,
        allow_new=allow_new,
        target_store=target_store,
        target_config=target_config,
        from_target=from_target,
        cast_target_copies=cast_target_copies,
    )
    loaded = set(dict(plan.weights)) | {name + ".weight" for name, _ in plan.bindings}
    parameters = dict(preview.named_parameters(remove_duplicate=False))
    loaded_parameters = {id(parameters[name]) for name in loaded if name in parameters}
    for prefix in require_loaded:
        selected = {
            name: parameter
            for name, parameter in parameters.items()
            if not prefix or name == prefix or name.startswith(prefix + ".")
        }
        if not selected:
            # an optional head this draft disables (None) has nothing to load
            if prefix and hasattr(preview, prefix) and getattr(preview, prefix) is None:
                continue
            raise ValueError(f"unknown required parameter or module: {prefix!r}")
        missing = [
            name
            for name, parameter in selected.items()
            if id(parameter) not in loaded_parameters
        ]
        if missing:
            raise ValueError(f"Frozen parameters require loaded weights: {missing}")
    model = build_draft_model(draft, device=device, dtype=dtype, backend=backend)
    apply_weight_plan(model, plan)
    _validate_vocabulary(model, plan)
    model.finalize_initialization(loaded_keys=frozenset(dict(plan.weights)))
    _check_mask_token_embedding(model, draft)
    return model


__all__ = ["apply_weight_plan", "initialize_draft", "load_draft", "read_draft"]
