# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""FSDP2-native hybrid matrix optimizer family: Muon, Moonlight, and MuonH.

All three presets share a single :class:`torch.optim.Optimizer` subclass
(:class:`HybridMatrixOptimizer`) with matrix and auxiliary AdamW parameter
groups, strict FP32/BF16 numerical stratification, and full support for
single-device, ``NO_SHARD`` replicated, and ``Shard(0)`` sharded FSDP2
(``SHARD_GRAD_OP`` / ``FULL_SHARD``) layouts:

* ``muon``: Keller Jordan's Muon (``adjust_lr_fn="original"``), bitwise-aligned
  with :class:`torch.optim.Muon` on single rank and across sharded FSDP2 ranks.
* ``moonlight``: Moonshot's RMS-matched scaling (``adjust_lr_fn="match_rms_adamw"``),
  defaulting ``matrix_lr`` and ``matrix_weight_decay`` to the AdamW values.
* ``muonH``: MuonH, Muon with the Hyperball Frobenius-sphere pullback
  (``adjust_lr_fn="hyperball"``), persisting each matrix's target radius ``R``
  in ``state[param]["sphere_radius"]`` and performing sharded sphere pullback
  with a single packed FP32 vector ``all_reduce`` (zero weight gathers).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
from torch import nn
from torch.optim.adamw import adamw as _functional_adamw

from specforge.training.contracts import OptimizerSpec
from specforge.utils import print_on_rank0

logger = logging.getLogger(__name__)

#: Built-in matrix optimizer preset names registered in ``specforge.optimizer``.
MATRIX_OPTIMIZERS: Tuple[str, ...] = ("moonlight", "muon", "muonH")

#: Quintic Newton-Schulz coefficients matching ``torch.optim.Muon``.
DEFAULT_NS_COEFFICIENTS: Tuple[float, float, float] = (3.4445, -4.7750, 2.0315)
DEFAULT_NS_STEPS: int = 5
DEFAULT_NS_EPS: float = 1e-7
DEFAULT_MOMENTUM: float = 0.95

_NS_DTYPE_BY_NAME: Dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}

_STANDARD_ADJUST_LR_FNS: Tuple[str, ...] = (
    "original",
    "match_rms_adamw",
    "spectral_unclamped",
    "none",
)

_SPHERE_RADIUS_MODES: Tuple[str, ...] = (
    "init_norm",
    "sqrt_fan_out",
    "sqrt_min_dim",
    "sqrt_max_dim",
    "unit",
)

_COMMON_EXTRA_KEYS = frozenset(
    {
        "matrix_lr",
        "matrix_weight_decay",
        "momentum",
        "nesterov",
        "ns_steps",
        "ns_dtype",
        "ns_coefficients",
        "ns_eps",
        "adjust_lr_fn",
        "replica_check_interval",
    }
)
_MUONH_EXTRA_KEYS = _COMMON_EXTRA_KEYS | frozenset({"sphere_radius_mode"})

# Path tokens that always stay on auxiliary AdamW even if a parameter is 2-D
# inside a decoder block (e.g. zero-initialized conv kernel_projection, norms,
# embeddings, output heads, and recurrent heads).
_EXCLUDED_EXACT_SEGMENTS = frozenset(
    {
        "attention_conv",
        "candidate_selector",
        "classifier",
        "confidence_head",
        "embed_proj",
        "embed_tokens",
        "fc",
        "gru_head",
        "hidden_projection",
        "kernel_projection",
        "lm_head",
        "markov_head",
        "mlp_conv",
        "output",
        "prefix_gru",
        "score",
    }
)

_EXCLUDED_SUBSTRING_TOKENS = (
    "bias",
    "codebook",
    "conv",
    "embed",
    "gru",
    "norm",
)

_WRAPPER_SEGMENTS = frozenset({"_fsdp_wrapped_module", "module"})


def _local_tensor(tensor: Any) -> Any:
    """Return this rank's local shard of a DTensor, or ``tensor`` itself."""
    from torch.distributed.tensor import DTensor

    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _is_real_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass(frozen=True)
class MatrixOptimizerConfig:
    """Validated, fully resolved hyperparameters for :class:`HybridMatrixOptimizer`."""

    kind: str
    matrix_lr: float
    matrix_weight_decay: float
    adamw_lr: float
    adamw_weight_decay: float
    betas: Tuple[float, float]
    adamw_eps: float
    momentum: float
    nesterov: bool
    ns_steps: int
    ns_dtype_name: str
    ns_coefficients: Tuple[float, float, float]
    ns_eps: float
    adjust_lr_fn: str
    sphere_radius_mode: Optional[str] = None
    replica_check_interval: Optional[int] = None

    @property
    def ns_dtype(self) -> torch.dtype:
        return _NS_DTYPE_BY_NAME[self.ns_dtype_name]


def resolve_matrix_optimizer_config(spec: OptimizerSpec) -> MatrixOptimizerConfig:
    """Validate and resolve a matrix optimizer :class:`OptimizerSpec`.

    Raises:
        ValueError: Unknown preset, unsupported option key, missing required
            ``matrix_lr``, non-zero ``matrix_weight_decay`` on ``muonH``,
            incompatible ``param_group_policy`` or ``offload_master``, or
            out-of-range numeric hyperparameters.
    """
    kind = spec.kind
    if kind not in MATRIX_OPTIMIZERS:
        raise ValueError(
            f"unsupported matrix optimizer={kind!r}; expected one of {list(MATRIX_OPTIMIZERS)}"
        )
    if spec.offload_master:
        raise ValueError(
            f"optimizer={kind!r} does not support optimizer_cpu_offload=True; "
            "Newton-Schulz orthogonalization requires parameters on the training device"
        )
    if spec.param_group_policy == "no_decay_1d":
        raise ValueError(
            f"optimizer={kind!r} does not accept param_group_policy='no_decay_1d'; "
            "use 'muon_matrix' (or omit it to default to 'muon_matrix'), which "
            "already applies no_decay_1d to auxiliary AdamW parameters"
        )

    extra = dict(spec.extra)
    allowed_keys = _MUONH_EXTRA_KEYS if kind == "muonH" else _COMMON_EXTRA_KEYS
    unknown = sorted(set(extra) - allowed_keys)
    if unknown:
        hint = (
            " (sphere_radius_mode is only valid for optimizer='muonH')"
            if "sphere_radius_mode" in unknown
            else ""
        )
        raise ValueError(
            f"{kind} optimizer received unknown optimizer_options {unknown}; "
            f"allowed={sorted(allowed_keys)}{hint}"
        )

    # matrix_lr: required for muon and muonH (step scale differs by ~9-23x
    # from AdamW); moonlight matches AdamW RMS so it defaults to spec.lr.
    if "matrix_lr" in extra and extra["matrix_lr"] is not None:
        raw_matrix_lr = extra["matrix_lr"]
        if not _is_real_number(raw_matrix_lr) or float(raw_matrix_lr) <= 0.0:
            raise ValueError(
                f"{kind} optimizer_options.matrix_lr must be a positive finite float, "
                f"got {raw_matrix_lr!r}"
            )
        matrix_lr = float(raw_matrix_lr)
    elif kind in ("muon", "muonH"):
        raise ValueError(
            f"optimizer={kind!r} requires training.optimizer_options.matrix_lr "
            "(no default, because matrix LR scale differs substantially from AdamW LR)"
        )
    else:
        matrix_lr = float(spec.lr)

    # matrix_weight_decay: muonH has no weight decay term and refuses non-zero.
    if kind == "muonH":
        if "matrix_weight_decay" in extra and extra["matrix_weight_decay"] is not None:
            raw_mwd = extra["matrix_weight_decay"]
            if not _is_real_number(raw_mwd) or float(raw_mwd) != 0.0:
                raise ValueError(
                    "optimizer='muonH' fixes matrix_weight_decay=0.0 because "
                    "its Hyperball update has no weight-decay term; "
                    f"got matrix_weight_decay={raw_mwd!r}"
                )
        matrix_weight_decay = 0.0
    else:
        if "matrix_weight_decay" in extra and extra["matrix_weight_decay"] is not None:
            raw_mwd = extra["matrix_weight_decay"]
            if not _is_real_number(raw_mwd) or float(raw_mwd) < 0.0:
                raise ValueError(
                    f"{kind} optimizer_options.matrix_weight_decay must be a "
                    f"non-negative finite float, got {raw_mwd!r}"
                )
            matrix_weight_decay = float(raw_mwd)
        else:
            matrix_weight_decay = float(spec.weight_decay)

    raw_momentum = extra.get("momentum", DEFAULT_MOMENTUM)
    if not _is_real_number(raw_momentum) or not (0.0 <= float(raw_momentum) < 1.0):
        raise ValueError(
            f"{kind} optimizer_options.momentum must be in [0.0, 1.0), "
            f"got {raw_momentum!r}"
        )
    momentum = float(raw_momentum)

    raw_nesterov = extra.get("nesterov", True)
    if not isinstance(raw_nesterov, bool):
        raise ValueError(
            f"{kind} optimizer_options.nesterov must be a bool, got {raw_nesterov!r}"
        )
    nesterov = raw_nesterov

    raw_ns_steps = extra.get("ns_steps", DEFAULT_NS_STEPS)
    if not _is_strict_int(raw_ns_steps) or not (1 <= raw_ns_steps < 100):
        raise ValueError(
            f"{kind} optimizer_options.ns_steps must be an int in [1, 99], "
            f"got {raw_ns_steps!r}"
        )
    ns_steps = int(raw_ns_steps)

    raw_ns_dtype = extra.get("ns_dtype", "bfloat16")
    if not isinstance(raw_ns_dtype, str) or raw_ns_dtype not in _NS_DTYPE_BY_NAME:
        raise ValueError(
            f"{kind} optimizer_options.ns_dtype must be one of "
            f"{sorted(_NS_DTYPE_BY_NAME)}, got {raw_ns_dtype!r}"
        )
    ns_dtype_name = raw_ns_dtype

    raw_coeffs = extra.get("ns_coefficients", DEFAULT_NS_COEFFICIENTS)
    if (
        not isinstance(raw_coeffs, (tuple, list))
        or len(raw_coeffs) != 3
        or not all(_is_real_number(c) for c in raw_coeffs)
    ):
        raise ValueError(
            f"{kind} optimizer_options.ns_coefficients must be a 3-element sequence "
            f"of finite floats, got {raw_coeffs!r}"
        )
    ns_coefficients = (float(raw_coeffs[0]), float(raw_coeffs[1]), float(raw_coeffs[2]))

    raw_ns_eps = extra.get("ns_eps", DEFAULT_NS_EPS)
    if not _is_real_number(raw_ns_eps) or float(raw_ns_eps) <= 0.0:
        raise ValueError(
            f"{kind} optimizer_options.ns_eps must be a positive finite float, "
            f"got {raw_ns_eps!r}"
        )
    ns_eps = float(raw_ns_eps)

    default_adjust_lr = {
        "muon": "original",
        "moonlight": "match_rms_adamw",
        "muonH": "hyperball",
    }[kind]
    raw_adjust_lr = extra.get("adjust_lr_fn", default_adjust_lr)
    if kind == "muonH":
        if raw_adjust_lr != "hyperball":
            raise ValueError(
                "optimizer='muonH' requires adjust_lr_fn='hyperball', "
                f"got {raw_adjust_lr!r}"
            )
    else:
        if raw_adjust_lr not in _STANDARD_ADJUST_LR_FNS:
            raise ValueError(
                f"{kind} optimizer_options.adjust_lr_fn must be one of "
                f"{list(_STANDARD_ADJUST_LR_FNS)}, got {raw_adjust_lr!r}"
            )
    adjust_lr_fn = str(raw_adjust_lr)

    sphere_radius_mode: Optional[str] = None
    if kind == "muonH":
        raw_mode = extra.get("sphere_radius_mode", "init_norm")
        if not isinstance(raw_mode, str) or raw_mode not in _SPHERE_RADIUS_MODES:
            raise ValueError(
                "muonH optimizer_options.sphere_radius_mode must be one of "
                f"{list(_SPHERE_RADIUS_MODES)}, got {raw_mode!r}"
            )
        sphere_radius_mode = raw_mode

    replica_check_interval: Optional[int] = None
    if (
        "replica_check_interval" in extra
        and extra["replica_check_interval"] is not None
    ):
        raw_interval = extra["replica_check_interval"]
        if not _is_strict_int(raw_interval) or raw_interval < 0:
            raise ValueError(
                f"{kind} optimizer_options.replica_check_interval must be an int >= 0, "
                f"got {raw_interval!r}"
            )
        replica_check_interval = int(raw_interval)

    return MatrixOptimizerConfig(
        kind=kind,
        matrix_lr=matrix_lr,
        matrix_weight_decay=matrix_weight_decay,
        adamw_lr=float(spec.lr),
        adamw_weight_decay=float(spec.weight_decay),
        betas=(float(spec.betas[0]), float(spec.betas[1])),
        adamw_eps=float(spec.eps),
        momentum=momentum,
        nesterov=nesterov,
        ns_steps=ns_steps,
        ns_dtype_name=ns_dtype_name,
        ns_coefficients=ns_coefficients,
        ns_eps=ns_eps,
        adjust_lr_fn=adjust_lr_fn,
        sphere_radius_mode=sphere_radius_mode,
        replica_check_interval=replica_check_interval,
    )


# ---------------------------------------------------------------------------
# Parameter partitioning policy (`muon_matrix`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MatrixParameterManifest:
    """Partition of trainable parameters into matrix and auxiliary AdamW buckets."""

    matrix: Tuple[Tuple[str, Tuple[int, ...]], ...]
    adamw_decay: Tuple[Tuple[str, Tuple[int, ...]], ...]
    adamw_no_decay: Tuple[Tuple[str, Tuple[int, ...]], ...]
    high_dim: Tuple[Tuple[str, Tuple[int, ...]], ...]

    def as_group_map(self) -> Dict[str, str]:
        """Map each trainable parameter name to its bucket name."""
        mapping: Dict[str, str] = {}
        for name, _ in self.matrix:
            mapping[name] = "matrix"
        for name, _ in self.adamw_decay:
            mapping[name] = "adamw_decay"
        for name, _ in self.adamw_no_decay:
            mapping[name] = "adamw_no_decay"
        return mapping


def _clean_path_parts(name: str) -> Tuple[str, ...]:
    return tuple(
        part for part in name.split(".") if part and part not in _WRAPPER_SEGMENTS
    )


def _in_decoder_block(module_parts: Sequence[str]) -> bool:
    """Return True if a parameter belongs inside a decoder layer block."""
    for idx, part in enumerate(module_parts):
        if part == "midlayer":
            return True
        if (
            part == "layers"
            and idx + 1 < len(module_parts)
            and module_parts[idx + 1].isdigit()
        ):
            return True
    return False


def _is_excluded_matrix_path(parts: Sequence[str]) -> bool:
    for part in parts:
        lower = part.lower()
        if lower in _EXCLUDED_EXACT_SEGMENTS or lower.startswith("markov_"):
            return True
        if any(token in lower for token in _EXCLUDED_SUBSTRING_TOKENS):
            return True
    return False


def is_muon_matrix_param(
    name: str,
    param: torch.Tensor,
    *,
    ndim: Optional[int] = None,
) -> bool:
    """Return True iff ``(name, param)`` belongs in the matrix optimizer group.

    A parameter enters the matrix group only when ALL of the following hold:
    1. It is trainable (``requires_grad=True``), logically 2-D, and non-degenerate
       (``min(param.shape) > 1``).
    2. Its leaf attribute name is ``weight`` (excludes biases, GRU packed weights,
       codebooks, conv base kernels, and learned masks).
    3. It lives inside a decoder block (``layers.<i>.`` or ``midlayer.``).
    4. No component of its path matches the exclusion list (embeddings, LM head,
       conv/kernel projections, fusion ``fc``, Markov/confidence/GRU heads, norms,
       biases, classifiers, scores, outputs).
    """
    if not param.requires_grad:
        return False
    effective_ndim = param.ndim if ndim is None else ndim
    if effective_ndim != 2 or param.ndim != 2 or min(param.shape) <= 1:
        return False
    parts = _clean_path_parts(name)
    if len(parts) < 2:
        return False
    module_parts, leaf = parts[:-1], parts[-1]
    if leaf != "weight":
        return False
    if not _in_decoder_block(module_parts):
        return False
    if _is_excluded_matrix_path(module_parts):
        return False
    return True


def classify_muon_parameters(
    named_params: Iterable[Tuple[str, nn.Parameter]],
    *,
    param_ndims: Optional[Mapping[int, int]] = None,
) -> MatrixParameterManifest:
    """Classify trainable ``(name, param)`` pairs under the ``muon_matrix`` policy."""
    matrix: List[Tuple[str, Tuple[int, ...]]] = []
    adamw_decay: List[Tuple[str, Tuple[int, ...]]] = []
    adamw_no_decay: List[Tuple[str, Tuple[int, ...]]] = []
    high_dim: List[Tuple[str, Tuple[int, ...]]] = []

    for name, param in named_params:
        if not param.requires_grad:
            continue
        ndim = (
            param_ndims.get(id(param), param.ndim)
            if param_ndims is not None
            else param.ndim
        )
        shape = tuple(int(dim) for dim in param.shape)
        if is_muon_matrix_param(name, param, ndim=ndim):
            matrix.append((name, shape))
            continue
        if ndim > 2:
            high_dim.append((name, shape))
        if ndim >= 2 and not name.endswith(".bias") and name != "bias":
            adamw_decay.append((name, shape))
        else:
            adamw_no_decay.append((name, shape))

    return MatrixParameterManifest(
        matrix=tuple(matrix),
        adamw_decay=tuple(adamw_decay),
        adamw_no_decay=tuple(adamw_no_decay),
        high_dim=tuple(high_dim),
    )


def format_partition_manifest(
    manifest: MatrixParameterManifest, *, optimizer_kind: str
) -> str:
    """Format a human-readable startup summary of matrix vs auxiliary groups."""

    def _fmt(entries: Sequence[Tuple[str, Tuple[int, ...]]]) -> str:
        if not entries:
            return "  (none)"
        return "\n".join(f"  - {name} {list(shape)}" for name, shape in entries)

    lines = [
        f"[{optimizer_kind}] Parameter partition (muon_matrix): "
        f"matrix={len(manifest.matrix)}, "
        f"adamw_decay={len(manifest.adamw_decay)}, "
        f"adamw_no_decay={len(manifest.adamw_no_decay)}, "
        f"ndim>2_on_adamw={len(manifest.high_dim)}",
        "Matrix group:",
        _fmt(manifest.matrix),
        "Auxiliary AdamW (decay):",
        _fmt(manifest.adamw_decay),
        "Auxiliary AdamW (no_decay):",
        _fmt(manifest.adamw_no_decay),
    ]
    if manifest.high_dim:
        lines.extend(
            [
                "Stacked/high-dimensional parameters (ndim > 2, routed to aux AdamW):",
                _fmt(manifest.high_dim),
            ]
        )
    return "\n".join(lines)


def muon_matrix_param_groups(
    named_params: Sequence[Tuple[str, nn.Parameter]],
    spec: OptimizerSpec,
    *,
    param_ndims: Optional[Mapping[int, int]] = None,
) -> List[Dict[str, Any]]:
    """Build matrix and auxiliary AdamW parameter groups under ``muon_matrix``."""
    cfg = resolve_matrix_optimizer_config(spec)
    matrix_params: List[nn.Parameter] = []
    matrix_names: List[str] = []
    decay_params: List[nn.Parameter] = []
    decay_names: List[str] = []
    no_decay_params: List[nn.Parameter] = []
    no_decay_names: List[str] = []

    manifest = classify_muon_parameters(named_params, param_ndims=param_ndims)
    group_map = manifest.as_group_map()

    for name, param in named_params:
        if not param.requires_grad:
            continue
        bucket = group_map[name]
        if bucket == "matrix":
            matrix_params.append(param)
            matrix_names.append(name)
        elif bucket == "adamw_decay":
            decay_params.append(param)
            decay_names.append(name)
        else:
            no_decay_params.append(param)
            no_decay_names.append(name)

    summary = format_partition_manifest(manifest, optimizer_kind=cfg.kind)
    if dist.is_available() and dist.is_initialized():
        print_on_rank0(summary)
    else:
        logger.info("%s", summary)
    if not matrix_params:
        logger.warning(
            "optimizer=%r matched zero matrix parameters under muon_matrix; "
            "all trainable parameters will update with auxiliary AdamW",
            cfg.kind,
        )

    groups: List[Dict[str, Any]] = []
    if matrix_params:
        groups.append(
            {
                "name": "matrix",
                "is_matrix": True,
                "params": matrix_params,
                "param_names": matrix_names,
                "lr": cfg.matrix_lr,
                "weight_decay": cfg.matrix_weight_decay,
            }
        )
    if decay_params:
        groups.append(
            {
                "name": "adamw_decay",
                "is_matrix": False,
                "params": decay_params,
                "param_names": decay_names,
                "lr": cfg.adamw_lr,
                "weight_decay": cfg.adamw_weight_decay,
            }
        )
    if no_decay_params:
        groups.append(
            {
                "name": "adamw_no_decay",
                "is_matrix": False,
                "params": no_decay_params,
                "param_names": no_decay_names,
                "lr": cfg.adamw_lr,
                "weight_decay": 0.0,
            }
        )
    return groups


# ---------------------------------------------------------------------------
# Mathematical primitives and sharded scheduling helpers
# ---------------------------------------------------------------------------


def newton_schulz_orthogonalize(
    matrix: torch.Tensor,
    *,
    ns_coefficients: Tuple[float, float, float] = DEFAULT_NS_COEFFICIENTS,
    ns_steps: int = DEFAULT_NS_STEPS,
    eps: float = DEFAULT_NS_EPS,
    ns_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Compute Newton-Schulz zeroth power / orthogonalization of a 2-D matrix.

    Follows the exact cast, transpose, Frobenius normalization, and ``addmm``
    iteration sequence of :func:`torch.optim._muon._zeropower_via_newtonschulz`
    so ``ns_dtype=torch.bfloat16`` matches :class:`torch.optim.Muon` bit for bit.
    """
    if matrix.ndim != 2:
        raise ValueError(
            f"Newton-Schulz requires a 2-D matrix, got shape {tuple(matrix.shape)}"
        )
    if len(ns_coefficients) != 3:
        raise ValueError(
            f"ns_coefficients must have length 3, got {len(ns_coefficients)}"
        )
    if not (1 <= ns_steps < 100):
        raise ValueError(f"ns_steps must be in [1, 99], got {ns_steps}")
    a, b, c = ns_coefficients
    ortho = matrix.to(ns_dtype) if matrix.dtype != ns_dtype else matrix.clone()
    transposed = ortho.size(0) > ortho.size(1)
    if transposed:
        ortho = ortho.T
    ortho.div_(ortho.norm().clamp(min=eps))
    for _ in range(ns_steps):
        gram = ortho @ ortho.T
        gram_update = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        ortho = torch.addmm(ortho, gram_update, ortho, beta=a)
    if transposed:
        ortho = ortho.T
    return ortho


def adjust_matrix_lr(
    lr: float, adjust_lr_fn: Optional[str], param_shape: Sequence[int]
) -> float:
    """Compute effective matrix learning rate matching :class:`torch.optim.Muon`."""
    rows, cols = int(param_shape[0]), int(param_shape[1])
    if adjust_lr_fn is None or adjust_lr_fn == "original":
        ratio = math.sqrt(max(1.0, rows / cols))
    elif adjust_lr_fn == "match_rms_adamw":
        ratio = 0.2 * math.sqrt(max(rows, cols))
    elif adjust_lr_fn == "spectral_unclamped":
        ratio = math.sqrt(rows / cols)
    elif adjust_lr_fn in ("none", "hyperball"):
        ratio = 1.0
    else:
        raise ValueError(f"unsupported adjust_lr_fn={adjust_lr_fn!r}")
    return float(lr) * ratio


def shard0_row_counts(global_rows: int, shard_world_size: int) -> List[int]:
    """Return each shard rank's row count under FSDP2 ``Shard(0)`` splitting."""
    if shard_world_size <= 0:
        raise ValueError(f"shard_world_size must be positive, got {shard_world_size}")
    chunk = (global_rows + shard_world_size - 1) // shard_world_size
    return [
        max(0, min(chunk, global_rows - rank * chunk))
        for rank in range(shard_world_size)
    ]


def lpt_assign_owners(
    shapes: Sequence[Tuple[int, int]], shard_world_size: int
) -> List[int]:
    """Assign each 2-D matrix to one owner rank via deterministic LPT scheduling.

    Newton-Schulz compute scales with ``m * n * min(m, n)``. Every rank computes
    the same assignment table from global parameter shapes with no communication.
    """
    if shard_world_size <= 0:
        raise ValueError(f"shard_world_size must be positive, got {shard_world_size}")
    costs = [int(m) * int(n) * min(int(m), int(n)) for m, n in shapes]
    order = sorted(range(len(shapes)), key=lambda idx: (-costs[idx], idx))
    loads = [0] * shard_world_size
    owners = [0] * len(shapes)
    for idx in order:
        owner = min(range(shard_world_size), key=lambda r: (loads[r], r))
        owners[idx] = owner
        loads[owner] += costs[idx]
    return owners


def _target_radius_from_shape(mode: str, shape: Tuple[int, int]) -> float:
    rows, cols = int(shape[0]), int(shape[1])
    if mode == "sqrt_fan_out":
        return math.sqrt(rows)
    if mode == "sqrt_min_dim":
        return math.sqrt(min(rows, cols))
    if mode == "sqrt_max_dim":
        return math.sqrt(max(rows, cols))
    if mode == "unit":
        return 1.0
    raise ValueError(f"unsupported shape-based sphere_radius_mode={mode!r}")


@dataclass(frozen=True)
class _MatrixPlacement:
    """Resolved distributed placement for one matrix parameter."""

    shard_group: Any
    shard_world_size: int
    shard_rank: int
    replicate_group: Any
    replicate_world_size: int


def _inspect_matrix_placement(param: torch.Tensor) -> _MatrixPlacement:
    """Inspect a matrix parameter's FSDP2 DTensor mesh and placements."""
    from torch.distributed.tensor import DTensor, Replicate, Shard

    if not isinstance(param, DTensor):
        return _MatrixPlacement(
            shard_group=None,
            shard_world_size=1,
            shard_rank=0,
            replicate_group=None,
            replicate_world_size=1,
        )

    mesh = param.device_mesh
    active_shards: List[Tuple[int, Shard]] = []
    active_replicates: List[int] = []
    for dim_idx, placement in enumerate(param.placements):
        size = mesh.size(dim_idx)
        if isinstance(placement, Shard):
            if size > 1:
                active_shards.append((dim_idx, placement))
        elif isinstance(placement, Replicate):
            if size > 1:
                active_replicates.append(dim_idx)
        else:
            raise ValueError(
                f"HybridMatrixOptimizer does not support DTensor placement {placement!r}"
            )

    if len(active_shards) > 1:
        raise ValueError(
            "HybridMatrixOptimizer supports at most one active Shard(0) mesh "
            f"dimension; got placements={param.placements} on mesh {mesh.shape}"
        )
    if len(active_replicates) > 1:
        raise ValueError(
            "HybridMatrixOptimizer supports at most one active Replicate mesh "
            f"dimension; got placements={param.placements} on mesh {mesh.shape}"
        )

    shard_group = None
    shard_world_size = 1
    shard_rank = 0
    if active_shards:
        shard_dim_idx, shard_placement = active_shards[0]
        if shard_placement.dim != 0:
            raise ValueError(
                "HybridMatrixOptimizer requires Shard(0) for sharded matrix "
                f"parameters; got {shard_placement!r}"
            )
        shard_group = mesh.get_group(shard_dim_idx)
        shard_world_size = mesh.size(shard_dim_idx)
        shard_rank = mesh.get_local_rank(shard_dim_idx)

    replicate_group = None
    replicate_world_size = 1
    if active_replicates:
        rep_dim_idx = active_replicates[0]
        replicate_group = mesh.get_group(rep_dim_idx)
        replicate_world_size = mesh.size(rep_dim_idx)

    return _MatrixPlacement(
        shard_group=shard_group,
        shard_world_size=shard_world_size,
        shard_rank=shard_rank,
        replicate_group=replicate_group,
        replicate_world_size=replicate_world_size,
    )


def _matrix_checksum_pair(tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return an overflow-safe, bit-exact two-component int64 fingerprint.

    Splitting each FP32 IEEE-754 bit pattern into unsigned 16-bit halves keeps
    per-element values bounded below ``2^31`` even after positional weighting,
    preventing ``int64`` overflow for matrices up to billions of elements while
    detecting any 1-ULP single-element drift between ``NO_SHARD`` replicas.
    """
    flat_bits = tensor.detach().contiguous().view(torch.int32).reshape(-1)
    if flat_bits.numel() == 0:
        zero = torch.zeros((), dtype=torch.int64, device=tensor.device)
        return zero, zero
    lo = (flat_bits & 0xFFFF).to(torch.int64)
    hi = ((flat_bits >> 16) & 0xFFFF).to(torch.int64)
    combined = lo + hi * 131
    positions = (
        torch.arange(1, flat_bits.numel() + 1, dtype=torch.int64, device=tensor.device)
        % 251
        + 1
    )
    sum_bits = combined.sum()
    weighted_bits = (combined * positions).sum()
    return sum_bits, weighted_bits


# ---------------------------------------------------------------------------
# HybridMatrixOptimizer
# ---------------------------------------------------------------------------


class HybridMatrixOptimizer(torch.optim.Optimizer):
    """Unified FSDP2 matrix optimizer supporting Muon, Moonlight, and MuonH.

    Each param group carries ``is_matrix: bool``:
    * Matrix groups (``is_matrix=True``) update 2-D hidden weights with FP32
      master weights, FP32 gradients, FP32 momentum/Nesterov blending,
      configurable-dtype Newton-Schulz orthogonalization (BF16 default,
      ``ns_dtype="float32"`` optional), FP32 decoupled weight decay / writeback,
      and (for ``muonH``) FP32 Hyperball Frobenius-sphere pullback.
    * Auxiliary groups (``is_matrix=False``) update all remaining trainable
      parameters with FP32 AdamW (using fused CUDA kernels on CUDA tensors).
    """

    def __init__(
        self,
        params: Sequence[Dict[str, Any]],
        *,
        lr: float = 1e-4,
        weight_decay: float = 0.0,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        momentum: float = DEFAULT_MOMENTUM,
        nesterov: bool = True,
        ns_steps: int = DEFAULT_NS_STEPS,
        ns_dtype: str = "bfloat16",
        ns_coefficients: Tuple[float, float, float] = DEFAULT_NS_COEFFICIENTS,
        ns_eps: float = DEFAULT_NS_EPS,
        adjust_lr_fn: str = "original",
        sphere_radius_mode: Optional[str] = None,
        replica_check_interval: Optional[int] = None,
        fused_adamw: Optional[bool] = None,
    ) -> None:
        if ns_dtype not in _NS_DTYPE_BY_NAME:
            raise ValueError(
                f"ns_dtype must be one of {sorted(_NS_DTYPE_BY_NAME)}, got {ns_dtype!r}"
            )
        if adjust_lr_fn == "hyperball":
            sphere_mode = (
                "init_norm" if sphere_radius_mode is None else sphere_radius_mode
            )
            if sphere_mode not in _SPHERE_RADIUS_MODES:
                raise ValueError(
                    f"sphere_radius_mode must be one of {list(_SPHERE_RADIUS_MODES)}, "
                    f"got {sphere_mode!r}"
                )
        else:
            if sphere_radius_mode is not None:
                raise ValueError(
                    "sphere_radius_mode is only valid when adjust_lr_fn='hyperball'"
                )
            if adjust_lr_fn not in _STANDARD_ADJUST_LR_FNS:
                raise ValueError(
                    f"adjust_lr_fn must be one of {list(_STANDARD_ADJUST_LR_FNS)}, "
                    f"got {adjust_lr_fn!r}"
                )
            sphere_mode = None

        if not (0.0 <= momentum < 1.0):
            raise ValueError(f"momentum must be in [0.0, 1.0), got {momentum!r}")
        if not (1 <= ns_steps < 100):
            raise ValueError(f"ns_steps must be in [1, 99], got {ns_steps!r}")
        if replica_check_interval is not None and replica_check_interval < 0:
            raise ValueError(
                f"replica_check_interval must be >= 0, got {replica_check_interval!r}"
            )

        # Extract optional parameter names before Optimizer.__init__ stores groups
        # so checkpoint param_groups stay compact and standard.
        self._param_names: Dict[int, str] = {}
        cleaned_groups: List[Dict[str, Any]] = []
        for idx, raw_group in enumerate(params):
            if not isinstance(raw_group, dict):
                raise TypeError(
                    "HybridMatrixOptimizer requires parameter group dicts carrying "
                    "'is_matrix'"
                )
            group = dict(raw_group)
            if "is_matrix" not in group:
                raise ValueError(
                    f"param group {idx} is missing required 'is_matrix' boolean flag"
                )
            group_params = list(group["params"])
            group["params"] = group_params
            names = group.pop("param_names", None)
            if names is not None:
                if len(names) != len(group_params):
                    raise ValueError(
                        f"param_names length ({len(names)}) != params length "
                        f"({len(group_params)}) in group {idx}"
                    )
                for p, name in zip(group_params, names):
                    self._param_names[id(p)] = str(name)
            cleaned_groups.append(group)

        defaults: Dict[str, Any] = {
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps),
            "momentum": float(momentum),
            "nesterov": bool(nesterov),
            "ns_steps": int(ns_steps),
            "ns_dtype": str(ns_dtype),
            "ns_coefficients": (
                float(ns_coefficients[0]),
                float(ns_coefficients[1]),
                float(ns_coefficients[2]),
            ),
            "ns_eps": float(ns_eps),
            "adjust_lr_fn": str(adjust_lr_fn),
            "sphere_radius_mode": sphere_mode,
        }
        super().__init__(cleaned_groups, defaults)

        # Validate matrix parameter shapes and muonH zero weight decay.
        for g_idx, group in enumerate(self.param_groups):
            if group["is_matrix"]:
                if (
                    group["adjust_lr_fn"] == "hyperball"
                    and group["weight_decay"] != 0.0
                ):
                    raise ValueError(
                        "muonH / hyperball matrix group requires weight_decay=0.0, "
                        f"got {group['weight_decay']!r}"
                    )
                for p_idx, p in enumerate(group["params"]):
                    self._param_names.setdefault(
                        id(p), f"matrix_group{g_idx}_param{p_idx}"
                    )
                    if p.ndim != 2:
                        raise ValueError(
                            f"matrix parameter {self._param_name(p)!r} must be 2-D, "
                            f"got shape {tuple(p.shape)}"
                        )
                    if min(p.shape) <= 1:
                        raise ValueError(
                            f"matrix parameter {self._param_name(p)!r} must have "
                            f"min(shape) > 1, got shape {tuple(p.shape)}"
                        )
                    if torch.is_complex(p):
                        raise ValueError(
                            f"matrix parameter {self._param_name(p)!r} cannot be complex"
                        )
                    _inspect_matrix_placement(p)
            else:
                for p_idx, p in enumerate(group["params"]):
                    self._param_names.setdefault(
                        id(p), f"aux_group{g_idx}_param{p_idx}"
                    )

        self._replica_check_interval_explicit = replica_check_interval is not None
        self._replica_check_interval: int = (
            int(replica_check_interval) if replica_check_interval is not None else 0
        )
        self._step_count: int = 0
        self._fused_adamw: Optional[bool] = None
        self.restore_kernel_state(fused=fused_adamw)

    def _param_name(self, param: torch.Tensor) -> str:
        return self._param_names.get(id(param), f"param_{id(param)}")

    def set_replica_check_interval(
        self, interval: int, *, only_if_unset: bool = False
    ) -> None:
        """Configure how often ``NO_SHARD`` matrix replicas are cross-checked.

        ``0`` disables periodic checks (call :meth:`verify_replica_consistency`
        directly if needed).
        """
        if not _is_strict_int(interval) or interval < 0:
            raise ValueError(
                f"replica_check_interval must be an int >= 0, got {interval!r}"
            )
        if only_if_unset and self._replica_check_interval_explicit:
            return
        self._replica_check_interval = int(interval)

    def restore_kernel_state(self, *, fused: Optional[bool] = None) -> None:
        """Re-apply device-appropriate aux AdamW ``fused`` flag and scalar devices.

        Called after ``load_state_dict`` so a checkpoint written on CUDA can be
        resumed on CPU (and vice versa) and 0-D ``sphere_radius`` / ``step``
        scalars live on the device their kernels expect.
        """
        aux_params = [
            p
            for group in self.param_groups
            if not group.get("is_matrix", False)
            for p in group["params"]
        ]
        if fused is None:
            resolved_fused = bool(
                aux_params and all(_local_tensor(p).is_cuda for p in aux_params)
            )
        else:
            resolved_fused = bool(fused)
        self._fused_adamw = resolved_fused

        for group in self.param_groups:
            if group.get("is_matrix", False):
                for p in group["params"]:
                    state = self.state.get(p)
                    if state and isinstance(state.get("sphere_radius"), torch.Tensor):
                        state["sphere_radius"] = state["sphere_radius"].to(
                            device=_local_tensor(p).device,
                            dtype=torch.float32,
                        )
            else:
                group["fused"] = resolved_fused
                for p in group["params"]:
                    state = self.state.get(p)
                    if state and isinstance(state.get("step"), torch.Tensor):
                        state["step"] = (
                            state["step"].to(
                                device=_local_tensor(p).device, dtype=torch.float32
                            )
                            if resolved_fused
                            else state["step"].to(device="cpu", dtype=torch.float32)
                        )

    def group_learning_rates(self) -> Dict[str, float]:
        """Return current ``lr_matrix`` and ``lr_adamw`` when present."""
        rates: Dict[str, float] = {}
        for group in self.param_groups:
            if group.get("is_matrix", False):
                rates.setdefault("lr_matrix", float(group["lr"]))
            else:
                rates.setdefault("lr_adamw", float(group["lr"]))
        return rates

    @torch.no_grad()
    def verify_replica_consistency(self) -> None:
        """Assert bit-exact agreement of replicated ``NO_SHARD`` matrix parameters.

        Every rank executes the MIN/MAX ``all_reduce`` collectives before any
        rank raises so a detected drift terminates cleanly across the job.
        """
        if not (dist.is_available() and dist.is_initialized()):
            return
        by_group: Dict[int, Tuple[Any, List[torch.Tensor]]] = {}
        for group in self.param_groups:
            if not group.get("is_matrix", False):
                continue
            for p in group["params"]:
                placement = _inspect_matrix_placement(p)
                if placement.replicate_world_size > 1:
                    key = id(placement.replicate_group)
                    by_group.setdefault(key, (placement.replicate_group, []))[1].append(
                        p
                    )

        for rep_group, params in by_group.values():
            if not params:
                continue
            checksums: List[torch.Tensor] = []
            for p in params:
                s1, s2 = _matrix_checksum_pair(_local_tensor(p))
                checksums.append(s1)
                checksums.append(s2)
            packed = torch.stack(checksums)
            min_vec = packed.clone()
            max_vec = packed.clone()
            dist.all_reduce(min_vec, op=dist.ReduceOp.MIN, group=rep_group)
            dist.all_reduce(max_vec, op=dist.ReduceOp.MAX, group=rep_group)
            mismatch_mask = (min_vec != max_vec).view(len(params), 2).any(dim=1)
            if bool(mismatch_mask.any().item()):
                bad_indices = mismatch_mask.nonzero(as_tuple=False).reshape(-1).tolist()
                bad_names = [self._param_name(params[i]) for i in bad_indices]
                raise RuntimeError(
                    "NO_SHARD matrix parameter replica drift detected at "
                    f"step {self._step_count}: {bad_names}"
                )

    def _ensure_sphere_radii(
        self,
        params: Sequence[torch.Tensor],
        *,
        sphere_radius_mode: str,
        shard_group: Any,
        shard_world_size: int,
    ) -> List[torch.Tensor]:
        """Return FP32 0-D ``sphere_radius`` tensors, initializing any missing ones."""
        missing_indices: List[int] = []
        for idx, p in enumerate(params):
            state = self.state[p]
            if "sphere_radius" not in state:
                missing_indices.append(idx)
            else:
                radius = state["sphere_radius"]
                local_dev = _local_tensor(p).device
                if radius.device != local_dev or radius.dtype != torch.float32:
                    state["sphere_radius"] = radius.to(
                        device=local_dev, dtype=torch.float32
                    )

        if missing_indices:
            if sphere_radius_mode == "init_norm":
                device = _local_tensor(params[missing_indices[0]]).device
                local_sqs: List[torch.Tensor] = []
                for idx in missing_indices:
                    local_w = _local_tensor(params[idx])
                    if local_w.numel() > 0:
                        local_sqs.append(local_w.float().square().sum().to(device))
                    else:
                        local_sqs.append(
                            torch.zeros((), dtype=torch.float32, device=device)
                        )
                sq_vec = torch.stack(local_sqs)
                if shard_world_size > 1:
                    dist.all_reduce(sq_vec, op=dist.ReduceOp.SUM, group=shard_group)
                radii_vec = sq_vec.sqrt()
            else:
                device = _local_tensor(params[missing_indices[0]]).device
                radii_vec = torch.tensor(
                    [
                        _target_radius_from_shape(
                            sphere_radius_mode,
                            (int(params[idx].shape[0]), int(params[idx].shape[1])),
                        )
                        for idx in missing_indices
                    ],
                    dtype=torch.float32,
                    device=device,
                )

            # One host check on step 0 initialization only: never silently freeze
            # a zero-initialized parameter under muonH.
            valid_mask = (radii_vec > 0.0) & torch.isfinite(radii_vec)
            if not bool(valid_mask.all().item()):
                bad_pos = (~valid_mask).nonzero(as_tuple=False).reshape(-1).tolist()
                bad_details = [
                    f"{self._param_name(params[missing_indices[pos]])!r} "
                    f"(R={float(radii_vec[pos].item()):.6g})"
                    for pos in bad_pos
                ]
                raise ValueError(
                    "muonH requires strictly positive finite initial sphere radius; "
                    f"invalid parameters: {', '.join(bad_details)}"
                )

            for pos, idx in enumerate(missing_indices):
                p = params[idx]
                local_dev = _local_tensor(p).device
                self.state[p]["sphere_radius"] = (
                    radii_vec[pos].to(device=local_dev, dtype=torch.float32).clone()
                )

        return [self.state[p]["sphere_radius"] for p in params]

    def _step_matrix_group_replicated(
        self,
        group: Dict[str, Any],
        params: Sequence[torch.Tensor],
    ) -> None:
        lr = float(group["lr"])
        weight_decay = float(group["weight_decay"])
        momentum = float(group["momentum"])
        nesterov = bool(group["nesterov"])
        ns_steps = int(group["ns_steps"])
        ns_dtype = _NS_DTYPE_BY_NAME[group["ns_dtype"]]
        ns_coefficients = tuple(group["ns_coefficients"])
        ns_eps = float(group["ns_eps"])
        adjust_lr_fn = str(group["adjust_lr_fn"])
        is_hyperball = adjust_lr_fn == "hyperball"

        radii: Optional[List[torch.Tensor]] = None
        if is_hyperball:
            radii = self._ensure_sphere_radii(
                params,
                sphere_radius_mode=str(group["sphere_radius_mode"]),
                shard_group=None,
                shard_world_size=1,
            )

        for idx, p in enumerate(params):
            p_local = _local_tensor(p)
            g_local = _local_tensor(p.grad)
            if p_local.dtype != torch.float32:
                raise ValueError(
                    f"HybridMatrixOptimizer requires FP32 master parameter for "
                    f"{self._param_name(p)!r}, got {p_local.dtype}"
                )
            grad_fp32 = (
                g_local if g_local.dtype == torch.float32 else g_local.to(torch.float32)
            )
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(
                    p, dtype=torch.float32, memory_format=torch.preserve_format
                )
            buf_local = _local_tensor(state["momentum_buffer"])
            buf_local.lerp_(grad_fp32, 1.0 - momentum)
            update_fp32 = grad_fp32.lerp(buf_local, momentum) if nesterov else buf_local

            ortho = newton_schulz_orthogonalize(
                update_fp32,
                ns_coefficients=ns_coefficients,
                ns_steps=ns_steps,
                eps=ns_eps,
                ns_dtype=ns_dtype,
            )

            if is_hyperball:
                assert radii is not None
                radius = radii[idx]
                ortho_fp32 = ortho.to(torch.float32)
                unit_dir = ortho_fp32 / (ortho_fp32.norm() + ns_eps)
                p_local.add_(unit_dir * (-lr * radius))
                cand_norm = p_local.norm()
                p_local.mul_(radius / (cand_norm + ns_eps))
            else:
                adjusted_lr = adjust_matrix_lr(lr, adjust_lr_fn, p.shape)
                if weight_decay != 0.0:
                    p_local.mul_(1.0 - lr * weight_decay)
                p_local.add_(ortho.to(torch.float32), alpha=-adjusted_lr)

    def _step_matrix_group_sharded(
        self,
        group: Dict[str, Any],
        params: Sequence[torch.Tensor],
        *,
        shard_group: Any,
        shard_world_size: int,
        shard_rank: int,
    ) -> None:
        lr = float(group["lr"])
        weight_decay = float(group["weight_decay"])
        momentum = float(group["momentum"])
        nesterov = bool(group["nesterov"])
        ns_steps = int(group["ns_steps"])
        ns_dtype = _NS_DTYPE_BY_NAME[group["ns_dtype"]]
        ns_coefficients = tuple(group["ns_coefficients"])
        ns_eps = float(group["ns_eps"])
        adjust_lr_fn = str(group["adjust_lr_fn"])
        is_hyperball = adjust_lr_fn == "hyperball"

        num_params = len(params)
        shapes: List[Tuple[int, int]] = [
            (int(p.shape[0]), int(p.shape[1])) for p in params
        ]
        device = _local_tensor(params[0]).device

        radii: Optional[List[torch.Tensor]] = None
        if is_hyperball:
            radii = self._ensure_sphere_radii(
                params,
                sphere_radius_mode=str(group["sphere_radius_mode"]),
                shard_group=shard_group,
                shard_world_size=shard_world_size,
            )

        # 1. Local FP32 momentum + Nesterov blending, then elementwise cast to
        #    ns_dtype (zero communication).
        row_counts_per_param: List[List[int]] = []
        row_offsets_per_param: List[List[int]] = []
        local_updates_ns: List[torch.Tensor] = []

        for idx, p in enumerate(params):
            m, n = shapes[idx]
            counts = shard0_row_counts(m, shard_world_size)
            offsets: List[int] = []
            cursor = 0
            for c in counts:
                offsets.append(cursor)
                cursor += c
            row_counts_per_param.append(counts)
            row_offsets_per_param.append(offsets)

            p_local = _local_tensor(p)
            g_local = _local_tensor(p.grad)
            expected_local = (counts[shard_rank], n)
            if tuple(p_local.shape) != expected_local:
                raise ValueError(
                    f"parameter {self._param_name(p)!r} local shard shape "
                    f"{tuple(p_local.shape)} does not match expected Shard(0) "
                    f"shape {expected_local}"
                )
            if p_local.dtype != torch.float32:
                raise ValueError(
                    f"HybridMatrixOptimizer requires FP32 master parameter for "
                    f"{self._param_name(p)!r}, got {p_local.dtype}"
                )

            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(
                    p, dtype=torch.float32, memory_format=torch.preserve_format
                )
            buf_local = _local_tensor(state["momentum_buffer"])
            if p_local.numel() > 0:
                grad_fp32 = (
                    g_local
                    if g_local.dtype == torch.float32
                    else g_local.to(torch.float32)
                )
                buf_local.lerp_(grad_fp32, 1.0 - momentum)
                update_fp32 = (
                    grad_fp32.lerp(buf_local, momentum) if nesterov else buf_local
                )
                local_updates_ns.append(update_fp32.to(ns_dtype).contiguous())
            else:
                local_updates_ns.append(
                    torch.empty((0, n), dtype=ns_dtype, device=device)
                )

        # 2. Deterministic LPT owner assignment across shard ranks.
        owners = lpt_assign_owners(shapes, shard_world_size)
        owned_by: List[List[int]] = [[] for _ in range(shard_world_size)]
        for idx, owner in enumerate(owners):
            owned_by[owner].append(idx)

        # 3. First all_to_all_single: send local ns_dtype shards to each matrix's owner.
        send1_chunks: List[torch.Tensor] = []
        send1_splits: List[int] = []
        for dest in range(shard_world_size):
            elems = 0
            for idx in owned_by[dest]:
                chunk = local_updates_ns[idx].reshape(-1)
                if chunk.numel() > 0:
                    send1_chunks.append(chunk)
                    elems += chunk.numel()
            send1_splits.append(elems)

        recv1_splits: List[int] = []
        for src in range(shard_world_size):
            elems = sum(
                row_counts_per_param[idx][src] * shapes[idx][1]
                for idx in owned_by[shard_rank]
            )
            recv1_splits.append(elems)

        send1_buf = (
            torch.cat(send1_chunks)
            if send1_chunks
            else torch.empty(0, dtype=ns_dtype, device=device)
        )
        recv1_buf = torch.empty(sum(recv1_splits), dtype=ns_dtype, device=device)
        dist.all_to_all_single(
            recv1_buf,
            send1_buf,
            output_split_sizes=recv1_splits,
            input_split_sizes=send1_splits,
            group=shard_group,
        )

        # 4. Reconstruct full matrices on owner rank and run Newton-Schulz.
        #    For muonH, normalize the orthogonalized direction in FP32 here
        #    and scatter FP32 slices so W_cand is bit-identical to single-rank.
        return_dtype = torch.float32 if is_hyperball else ns_dtype
        owned_results: Dict[int, torch.Tensor] = {}
        my_owned = owned_by[shard_rank]
        if my_owned:
            per_matrix_shards: Dict[int, List[torch.Tensor]] = {
                idx: [] for idx in my_owned
            }
            src_cursor = 0
            for src in range(shard_world_size):
                src_end = src_cursor + recv1_splits[src]
                block = recv1_buf[src_cursor:src_end]
                src_cursor = src_end
                inner_cursor = 0
                for idx in my_owned:
                    rows = row_counts_per_param[idx][src]
                    cols = shapes[idx][1]
                    count = rows * cols
                    if count > 0:
                        per_matrix_shards[idx].append(
                            block[inner_cursor : inner_cursor + count].view(rows, cols)
                        )
                    inner_cursor += count

            for idx in my_owned:
                full_b_ns = torch.cat(per_matrix_shards[idx], dim=0)
                ortho = newton_schulz_orthogonalize(
                    full_b_ns,
                    ns_coefficients=ns_coefficients,
                    ns_steps=ns_steps,
                    eps=ns_eps,
                    ns_dtype=ns_dtype,
                )
                if is_hyperball:
                    ortho_fp32 = ortho.to(torch.float32)
                    owned_results[idx] = ortho_fp32 / (ortho_fp32.norm() + ns_eps)
                else:
                    owned_results[idx] = ortho

        # 5. Second all_to_all_single: scatter orthogonalized slices back to all ranks.
        send2_chunks: List[torch.Tensor] = []
        send2_splits: List[int] = []
        for dest in range(shard_world_size):
            elems = 0
            for idx in my_owned:
                rows = row_counts_per_param[idx][dest]
                if rows > 0:
                    start = row_offsets_per_param[idx][dest]
                    slice_t = owned_results[idx][start : start + rows].contiguous()
                    send2_chunks.append(slice_t.reshape(-1))
                    elems += slice_t.numel()
            send2_splits.append(elems)

        recv2_splits = list(send1_splits)
        send2_buf = (
            torch.cat(send2_chunks)
            if send2_chunks
            else torch.empty(0, dtype=return_dtype, device=device)
        )
        recv2_buf = torch.empty(sum(recv2_splits), dtype=return_dtype, device=device)
        dist.all_to_all_single(
            recv2_buf,
            send2_buf,
            output_split_sizes=recv2_splits,
            input_split_sizes=send2_splits,
            group=shard_group,
        )

        # Unpack received orthogonalized slices in param order.
        local_orthos: List[Optional[torch.Tensor]] = [None] * num_params
        src_cursor = 0
        for src in range(shard_world_size):
            src_end = src_cursor + recv2_splits[src]
            block = recv2_buf[src_cursor:src_end]
            src_cursor = src_end
            inner_cursor = 0
            for idx in owned_by[src]:
                rows = row_counts_per_param[idx][shard_rank]
                cols = shapes[idx][1]
                count = rows * cols
                if count > 0:
                    local_orthos[idx] = block[inner_cursor : inner_cursor + count].view(
                        rows, cols
                    )
                else:
                    local_orthos[idx] = torch.empty(
                        (0, cols), dtype=return_dtype, device=device
                    )
                inner_cursor += count

        # 6. Local FP32 weight update (+ single packed FP32 vector all_reduce
        #    for muonH Hyperball pullback, with zero weight gather).
        if is_hyperball:
            assert radii is not None
            local_cand_sqs: List[torch.Tensor] = []
            for idx, p in enumerate(params):
                p_local = _local_tensor(p)
                if p_local.numel() > 0:
                    unit_dir_local = local_orthos[idx]
                    assert unit_dir_local is not None
                    p_local.add_(unit_dir_local * (-lr * radii[idx]))
                    local_cand_sqs.append(p_local.square().sum())
                else:
                    local_cand_sqs.append(
                        torch.zeros((), dtype=torch.float32, device=device)
                    )
            sq_vec = torch.stack(local_cand_sqs)
            dist.all_reduce(sq_vec, op=dist.ReduceOp.SUM, group=shard_group)
            global_norms = sq_vec.sqrt()
            for idx, p in enumerate(params):
                p_local = _local_tensor(p)
                if p_local.numel() > 0:
                    p_local.mul_(radii[idx] / (global_norms[idx] + ns_eps))
        else:
            for idx, p in enumerate(params):
                p_local = _local_tensor(p)
                if p_local.numel() == 0:
                    continue
                ortho_local = local_orthos[idx]
                assert ortho_local is not None
                adjusted_lr = adjust_matrix_lr(lr, adjust_lr_fn, shapes[idx])
                if weight_decay != 0.0:
                    p_local.mul_(1.0 - lr * weight_decay)
                p_local.add_(ortho_local.to(torch.float32), alpha=-adjusted_lr)

    def _step_matrix_group(self, group: Dict[str, Any]) -> None:
        params_with_grad: List[torch.Tensor] = []
        for p in group["params"]:
            if p.grad is None:
                continue
            if p.grad.is_sparse:
                raise RuntimeError(
                    "HybridMatrixOptimizer does not support sparse gradients"
                )
            params_with_grad.append(p)
        if not params_with_grad:
            return

        # Partition matrix parameters by active shard group (supports single-device,
        # NO_SHARD replicated, and Shard(0) sharded FSDP2 cleanly).
        replicated_params: List[torch.Tensor] = []
        sharded_buckets: Dict[int, Tuple[Any, int, int, List[torch.Tensor]]] = {}
        for p in params_with_grad:
            placement = _inspect_matrix_placement(p)
            if placement.shard_world_size > 1:
                key = id(placement.shard_group)
                bucket = sharded_buckets.get(key)
                if bucket is None:
                    sharded_buckets[key] = (
                        placement.shard_group,
                        placement.shard_world_size,
                        placement.shard_rank,
                        [p],
                    )
                else:
                    bucket[3].append(p)
            else:
                replicated_params.append(p)

        if replicated_params:
            self._step_matrix_group_replicated(group, replicated_params)
        for (
            shard_group,
            shard_world,
            shard_rank,
            bucket_params,
        ) in sharded_buckets.values():
            self._step_matrix_group_sharded(
                group,
                bucket_params,
                shard_group=shard_group,
                shard_world_size=shard_world,
                shard_rank=shard_rank,
            )

    def _step_aux_adamw_group(self, group: Dict[str, Any]) -> None:
        lr = float(group["lr"])
        weight_decay = float(group["weight_decay"])
        beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
        eps = float(group["eps"])
        use_fused = bool(group.get("fused", self._fused_adamw))

        active_params = [p for p in group["params"] if p.grad is not None]
        if not active_params:
            return
        for p in active_params:
            if p.grad.is_sparse:
                raise RuntimeError(
                    "HybridMatrixOptimizer does not support sparse gradients"
                )

        non_empty_locals = [
            _local_tensor(p) for p in active_params if _local_tensor(p).numel() > 0
        ]
        can_fuse = bool(
            use_fused and non_empty_locals and all(t.is_cuda for t in non_empty_locals)
        )

        params_local: List[torch.Tensor] = []
        grads_local: List[torch.Tensor] = []
        exp_avgs_local: List[torch.Tensor] = []
        exp_avg_sqs_local: List[torch.Tensor] = []
        state_steps: List[torch.Tensor] = []

        for p in active_params:
            p_local = _local_tensor(p)
            g_local = _local_tensor(p.grad)
            state = self.state[p]
            expected_step_dev = p_local.device if can_fuse else torch.device("cpu")
            if len(state) == 0:
                state["step"] = torch.zeros(
                    (), dtype=torch.float32, device=expected_step_dev
                )
                state["exp_avg"] = torch.zeros_like(
                    p, dtype=torch.float32, memory_format=torch.preserve_format
                )
                state["exp_avg_sq"] = torch.zeros_like(
                    p, dtype=torch.float32, memory_format=torch.preserve_format
                )

            if p_local.numel() == 0:
                # Empty shard on this rank: advance step counter to stay aligned
                # with non-empty peer ranks without launching an empty kernel.
                state["step"].add_(1.0)
                continue

            if p_local.dtype != torch.float32:
                raise ValueError(
                    f"HybridMatrixOptimizer requires FP32 master parameter for "
                    f"{self._param_name(p)!r}, got {p_local.dtype}"
                )
            if state["step"].device != expected_step_dev:
                state["step"] = state["step"].to(
                    device=expected_step_dev, dtype=torch.float32
                )
            grad_fp32 = (
                g_local if g_local.dtype == torch.float32 else g_local.to(torch.float32)
            )
            params_local.append(p_local)
            grads_local.append(grad_fp32)
            exp_avgs_local.append(_local_tensor(state["exp_avg"]))
            exp_avg_sqs_local.append(_local_tensor(state["exp_avg_sq"]))
            state_steps.append(state["step"])

        if not params_local:
            return

        _functional_adamw(
            params_local,
            grads_local,
            exp_avgs_local,
            exp_avg_sqs_local,
            [],
            state_steps,
            foreach=None,
            capturable=False,
            differentiable=False,
            fused=can_fuse,
            grad_scale=None,
            found_inf=None,
            has_complex=False,
            amsgrad=False,
            beta1=beta1,
            beta2=beta2,
            lr=lr,
            weight_decay=weight_decay,
            eps=eps,
            maximize=False,
        )

    @torch.no_grad()
    def step(self, closure=None):
        """Perform a single hybrid matrix + auxiliary AdamW optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group.get("is_matrix", False):
                self._step_matrix_group(group)
            else:
                self._step_aux_adamw_group(group)

        self._step_count += 1
        if (
            self._replica_check_interval > 0
            and self._step_count % self._replica_check_interval == 0
        ):
            self.verify_replica_consistency()
        return loss


def build_matrix_optimizer(
    param_groups: List[Dict[str, Any]], spec: OptimizerSpec
) -> HybridMatrixOptimizer:
    """Registry builder for ``muon``, ``moonlight``, and ``muonH``."""
    cfg = resolve_matrix_optimizer_config(spec)
    return HybridMatrixOptimizer(
        param_groups,
        lr=cfg.adamw_lr,
        weight_decay=cfg.adamw_weight_decay,
        betas=cfg.betas,
        eps=cfg.adamw_eps,
        momentum=cfg.momentum,
        nesterov=cfg.nesterov,
        ns_steps=cfg.ns_steps,
        ns_dtype=cfg.ns_dtype_name,
        ns_coefficients=cfg.ns_coefficients,
        ns_eps=cfg.ns_eps,
        adjust_lr_fn=cfg.adjust_lr_fn,
        sphere_radius_mode=cfg.sphere_radius_mode,
        replica_check_interval=cfg.replica_check_interval,
    )
