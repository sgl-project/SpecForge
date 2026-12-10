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
groups and strict FP32/BF16 numerical stratification. It runs on a single
device and under ``NO_SHARD`` replicated FSDP2; a matrix whose rows FSDP2
splits across ranks is refused:

* ``muon``: Keller Jordan's Muon (original LR scaling), bitwise-aligned with
  :class:`torch.optim.Muon`. ``matrix_lr`` is required and
  ``matrix_weight_decay`` is 0 unless set.
* ``moonlight``: Moonshot's RMS-matched scaling, defaulting ``matrix_lr`` and
  ``matrix_weight_decay`` to the AdamW values.
* ``muonh``: MuonH, Muon with the Hyperball Frobenius-sphere pullback,
  persisting each matrix's initial Frobenius radius ``R = ||W0||_F`` in
  ``state[param]["sphere_radius"]``.

Boundary component placement for the ``muon_matrix`` partition (explicit
contract):

* ``EagleDecoderStage.eh_proj.weight`` (``layers.0.eh_proj.weight``, ``(H, 2H)``)
  sits inside decoder layer 0 and classifies as ``matrix`` alongside ``q_proj``,
  whereas top-level ``fusion.fc.weight`` sits outside ``layers.<i>.`` and stays
  on auxiliary AdamW.
* ``MoEFFN.shared_expert_gate.weight`` (``(1, H)``) stays on auxiliary AdamW via
  the ``min(shape) > 1`` degeneracy guard.
* Residual hyper-connection modules (``attention_connection``, ``mlp_connection``,
  covering both ``MHCConnection`` and ``GatedHCConnection``) stay on auxiliary
  AdamW via ``_EXCLUDED_EXACT_SEGMENTS``.
* ``MAX_MATRIX_ASPECT_RATIO`` (128) acts as a safety rail against skewed
  vocabulary-shaped or per-head/stream gate matrices inside ``layers.<i>.``;
  non-matrix low-aspect-ratio ``nn.Linear`` layers inside future decoder blocks
  should be excluded explicitly when added.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DTensor, Replicate, Shard

# Internal PyTorch functional AdamW helper; coupled to the pinned torch version
# in pyproject.toml (verify signature on PyTorch upgrades).
from torch.optim.adamw import adamw as _functional_adamw

from specforge.optimizers.common import is_no_decay_1d, local_tensor
from specforge.training.contracts import OptimizerSpec
from specforge.utils import print_on_rank0

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _MatrixPreset:
    """Declarative defaults and rules for one built-in matrix optimizer preset."""

    require_matrix_lr: bool
    allow_matrix_weight_decay: bool = True
    inherit_adamw_weight_decay: bool = False
    adjust_lr_fn: Optional[str] = None


_MATRIX_PRESETS: Dict[str, _MatrixPreset] = {
    "moonlight": _MatrixPreset(
        require_matrix_lr=False,
        inherit_adamw_weight_decay=True,
        adjust_lr_fn="match_rms_adamw",
    ),
    "muon": _MatrixPreset(
        require_matrix_lr=True,
        adjust_lr_fn="original",
    ),
    "muonh": _MatrixPreset(
        require_matrix_lr=True,
        allow_matrix_weight_decay=False,
    ),
}

#: Built-in matrix optimizer preset names registered in ``specforge.optimizer``.
MATRIX_OPTIMIZERS: Tuple[str, ...] = tuple(_MATRIX_PRESETS)

#: Quintic Newton-Schulz coefficients matching ``torch.optim.Muon``.
DEFAULT_NS_COEFFICIENTS: Tuple[float, float, float] = (3.4445, -4.7750, 2.0315)
DEFAULT_NS_STEPS: int = 5
DEFAULT_NS_EPS: float = 1e-7
DEFAULT_MOMENTUM: float = 0.95

_NS_DTYPE_BY_NAME: Dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}

_COMMON_EXTRA_KEYS = frozenset(
    {
        "matrix_lr",
        "matrix_weight_decay",
        "momentum",
        "nesterov",
        "ns_steps",
        "ns_dtype",
    }
)

# Exact path segments inside a decoder block (`layers.<i>.`) that always stay
# on auxiliary AdamW even when a parameter is a 2-D `weight` (e.g. MoE
# TopKRouter `mlp.gate.weight`, zero-initialized conv `kernel_projection`, and
# residual hyper-connection modules `attention_connection` / `mlp_connection`).
_EXCLUDED_EXACT_SEGMENTS = frozenset(
    {
        "attention_connection",
        "gate",
        "kernel_projection",
        "mlp_connection",
    }
)

# Underscore-delimited tokens inside `layers.<i>.` that always stay on
# auxiliary AdamW (sublayer convolutions, in-layer codebooks, recurrent cells).
# Token prefix `"embed"` is also excluded for in-layer conditional memory /
# N-gram embedding tables.
_EXCLUDED_PATH_TOKENS = frozenset(
    {
        "codebook",
        "conv",
        "gru",
    }
)

#: A hidden matrix whose longer side is more than this many times its shorter
#: one stays on AdamW. Such a matrix is vocabulary-shaped: per step its gradient
#: has signal in few of the long side's rows or columns, and orthogonalization
#: lifts the others to the same size. Low-rank projections (up to about 64:1
#: for MLA) are well below it.
MAX_MATRIX_ASPECT_RATIO: int = 128


def _parse_finite_float(
    kind: str,
    name: str,
    value: Any,
    *,
    min_val: float = 0.0,
    strict_min: bool = False,
    max_val: Optional[float] = None,
) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(
            f"{kind} optimizer_options.{name} must be a finite float, got {value!r}"
        )
    parsed = float(value)
    if (parsed <= min_val if strict_min else parsed < min_val) or (
        max_val is not None and parsed >= max_val
    ):
        raise ValueError(f"{kind} optimizer_options.{name} is out of range: {value!r}")
    return parsed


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


def resolve_matrix_optimizer_config(spec: OptimizerSpec) -> MatrixOptimizerConfig:
    """Validate and resolve a matrix optimizer :class:`OptimizerSpec`."""
    kind = spec.kind
    preset = _MATRIX_PRESETS.get(kind)
    if preset is None:
        raise ValueError(
            f"unsupported matrix optimizer={kind!r}; expected one of {list(MATRIX_OPTIMIZERS)}"
        )
    if spec.offload_master:
        raise ValueError(
            f"optimizer={kind!r} does not support optimizer_cpu_offload=True; "
            "Newton-Schulz orthogonalization requires parameters on the training device"
        )
    if spec.param_group_policy not in ("default", "muon_matrix"):
        raise ValueError(
            f"optimizer={kind!r} does not accept "
            f"param_group_policy={spec.param_group_policy!r}; use 'muon_matrix' "
            "(or omit it to default to 'muon_matrix'), which already applies "
            "no_decay_1d to auxiliary AdamW parameters"
        )

    extra = dict(spec.extra)
    allowed_keys = (
        _COMMON_EXTRA_KEYS
        if preset.allow_matrix_weight_decay
        else _COMMON_EXTRA_KEYS - frozenset({"matrix_weight_decay"})
    )
    unknown = sorted(set(extra) - allowed_keys)
    if unknown:
        hint = (
            f" ({kind} has no weight-decay term and does not accept matrix_weight_decay)"
            if not preset.allow_matrix_weight_decay and "matrix_weight_decay" in unknown
            else ""
        )
        raise ValueError(
            f"{kind} optimizer received unknown optimizer_options {unknown}; "
            f"allowed={sorted(allowed_keys)}{hint}"
        )

    raw_matrix_lr = extra.get("matrix_lr")
    if raw_matrix_lr is not None:
        matrix_lr = _parse_finite_float(
            kind, "matrix_lr", raw_matrix_lr, min_val=0.0, strict_min=True
        )
    elif preset.require_matrix_lr:
        raise ValueError(
            f"optimizer={kind!r} requires training.optimizer_options.matrix_lr "
            "(no default, because matrix LR scale differs substantially from AdamW LR)"
        )
    else:
        matrix_lr = float(spec.lr)

    raw_mwd = extra.get("matrix_weight_decay")
    if raw_mwd is not None:
        matrix_weight_decay = _parse_finite_float(
            kind, "matrix_weight_decay", raw_mwd, min_val=0.0
        )
    elif preset.inherit_adamw_weight_decay:
        matrix_weight_decay = float(spec.weight_decay)
    else:
        matrix_weight_decay = 0.0

    momentum = _parse_finite_float(
        kind,
        "momentum",
        extra.get("momentum", DEFAULT_MOMENTUM),
        min_val=0.0,
        max_val=1.0,
    )

    nesterov = extra.get("nesterov", True)
    if not isinstance(nesterov, bool):
        raise ValueError(
            f"{kind} optimizer_options.nesterov must be a bool, got {nesterov!r}"
        )

    ns_steps = extra.get("ns_steps", DEFAULT_NS_STEPS)
    if isinstance(ns_steps, bool) or not isinstance(ns_steps, int) or ns_steps < 1:
        raise ValueError(
            f"{kind} optimizer_options.ns_steps must be a positive int, got {ns_steps!r}"
        )

    ns_dtype_name = extra.get("ns_dtype", "bfloat16")
    if not isinstance(ns_dtype_name, str) or ns_dtype_name not in _NS_DTYPE_BY_NAME:
        raise ValueError(
            f"{kind} optimizer_options.ns_dtype must be one of "
            f"{sorted(_NS_DTYPE_BY_NAME)}, got {ns_dtype_name!r}"
        )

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
    #: Listed for the startup summary; each is also in an auxiliary AdamW bucket.
    high_dim: Tuple[Tuple[str, Tuple[int, ...]], ...]
    #: Listed for the startup summary; each is also in ``adamw_decay``.
    skewed: Tuple[Tuple[str, Tuple[int, ...]], ...]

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


def _in_decoder_block(module_parts: Sequence[str]) -> bool:
    """Return True if a parameter belongs inside a ``layers.<i>.`` decoder block."""
    for idx, part in enumerate(module_parts):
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
        if lower in _EXCLUDED_EXACT_SEGMENTS:
            return True
        for token in lower.split("_"):
            if token in _EXCLUDED_PATH_TOKENS or token.startswith("embed"):
                return True
    return False


def _is_skewed(shape: Sequence[int]) -> bool:
    return max(shape) > MAX_MATRIX_ASPECT_RATIO * min(shape)


def _is_hidden_matrix(name: str, param: torch.Tensor) -> bool:
    """Whether a trainable ``(name, param)`` is a hidden weight matrix.

    It is one only when ALL of the following hold:
    1. It is 2-D and non-degenerate (``min(param.shape) > 1``).
    2. Its leaf attribute name is ``weight`` (excludes biases, GRU packed
       weights, codebooks, conv base kernels, mHC ``fn`` projections, and
       learned masks).
    3. It lives inside a decoder block (``layers.<i>.``).
    4. No component of its path matches the in-layer exclusion rules (MoE
       router ``gate``, sublayer ``conv`` / ``kernel_projection``, in-layer
       ``embed*`` / ``codebook`` / ``gru`` modules).
    """
    if param.ndim != 2 or min(param.shape) <= 1:
        return False
    parts = tuple(part for part in name.split(".") if part)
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
) -> MatrixParameterManifest:
    """Classify trainable ``(name, param)`` pairs under the ``muon_matrix`` policy.

    Expects unflattened FSDP2/plain tensors whose ``param.ndim`` and
    ``param.shape`` reflect the parameter's logical dimensions.
    """
    matrix: List[Tuple[str, Tuple[int, ...]]] = []
    adamw_decay: List[Tuple[str, Tuple[int, ...]]] = []
    adamw_no_decay: List[Tuple[str, Tuple[int, ...]]] = []
    high_dim: List[Tuple[str, Tuple[int, ...]]] = []
    skewed: List[Tuple[str, Tuple[int, ...]]] = []

    for name, param in named_params:
        if not param.requires_grad:
            continue
        ndim = param.ndim
        shape = tuple(int(dim) for dim in param.shape)
        if _is_hidden_matrix(name, param):
            if not _is_skewed(shape):
                matrix.append((name, shape))
                continue
            skewed.append((name, shape))
        if ndim > 2:
            high_dim.append((name, shape))
        if is_no_decay_1d(name, ndim):
            adamw_no_decay.append((name, shape))
        else:
            adamw_decay.append((name, shape))

    return MatrixParameterManifest(
        matrix=tuple(matrix),
        adamw_decay=tuple(adamw_decay),
        adamw_no_decay=tuple(adamw_no_decay),
        high_dim=tuple(high_dim),
        skewed=tuple(skewed),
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
        f"ndim>2_on_adamw={len(manifest.high_dim)}, "
        f"skewed_on_adamw={len(manifest.skewed)}",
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
    if manifest.skewed:
        lines.extend(
            [
                f"Hidden matrices over {MAX_MATRIX_ASPECT_RATIO}:1 "
                "(routed to aux AdamW):",
                _fmt(manifest.skewed),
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

    if param_ndims is not None:
        for name, param in named_params:
            if (
                param.requires_grad
                and param_ndims.get(id(param), param.ndim) != param.ndim
            ):
                raise ValueError(
                    f"param_group_policy='muon_matrix' requires unflattened FSDP2 "
                    f"parameters; {name!r} was flattened from "
                    f"{param_ndims[id(param)]}-D to {param.ndim}-D"
                )

    manifest = classify_muon_parameters(named_params)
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

    if not matrix_params:
        raise ValueError(
            f"optimizer={cfg.kind!r} found no matrix parameter: muon_matrix takes "
            "2-D hidden weights inside layers.<i>., and none of this "
            "model's trainable parameters is one. Every parameter would train "
            "with AdamW; use optimizer='adamw'."
        )
    summary = format_partition_manifest(manifest, optimizer_kind=cfg.kind)
    if dist.is_available() and dist.is_initialized():
        print_on_rank0(summary)
    else:
        logger.info("%s", summary)

    groups: List[Dict[str, Any]] = [
        {
            "name": "matrix",
            "is_matrix": True,
            "params": matrix_params,
            "param_names": matrix_names,
            "lr": cfg.matrix_lr,
            "weight_decay": cfg.matrix_weight_decay,
        }
    ]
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
# Mathematical primitives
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


def adjust_matrix_lr(lr: float, adjust_lr_fn: str, param_shape: Sequence[int]) -> float:
    """Compute effective matrix learning rate matching :class:`torch.optim.Muon`."""
    rows, cols = int(param_shape[0]), int(param_shape[1])
    if adjust_lr_fn == "original":
        ratio = math.sqrt(max(1.0, rows / cols))
    elif adjust_lr_fn == "match_rms_adamw":
        ratio = 0.2 * math.sqrt(max(rows, cols))
    else:
        raise ValueError(f"unsupported adjust_lr_fn={adjust_lr_fn!r}")
    return float(lr) * ratio


def _reject_sharded_placement(param: torch.Tensor, name: str) -> None:
    """Refuse a matrix whose rows FSDP2 splits across ranks.

    Newton-Schulz needs the whole matrix, and under ``SHARD_GRAD_OP`` or
    ``FULL_SHARD`` on more than one rank no rank holds it.
    """
    if not isinstance(param, DTensor):
        return
    mesh = param.device_mesh
    for dim_idx, placement in enumerate(param.placements):
        if isinstance(placement, Shard):
            if mesh.size(dim_idx) > 1:
                raise ValueError(
                    f"matrix parameter {name!r} is sharded across "
                    f"{mesh.size(dim_idx)} ranks; matrix optimizers need a single "
                    "device or training.fsdp_sharding=NO_SHARD"
                )
        elif not isinstance(placement, Replicate):
            raise ValueError(
                f"HybridMatrixOptimizer does not support DTensor placement {placement!r}"
            )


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
      and (for ``muonh``) FP32 Hyperball Frobenius-sphere pullback.
    * Auxiliary groups (``is_matrix=False``) update all remaining trainable
      parameters with FP32 AdamW (using fused CUDA kernels on CUDA tensors).

    ``config`` comes from :func:`resolve_matrix_optimizer_config`, the one
    place the hyperparameters are validated.
    """

    def __init__(
        self, params: Sequence[Dict[str, Any]], config: MatrixOptimizerConfig
    ) -> None:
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
            "kind": config.kind,
            "lr": config.adamw_lr,
            "weight_decay": config.adamw_weight_decay,
            "betas": config.betas,
            "eps": config.adamw_eps,
            "momentum": config.momentum,
            "nesterov": config.nesterov,
            "ns_steps": config.ns_steps,
            "ns_dtype": config.ns_dtype_name,
        }
        super().__init__(cleaned_groups, defaults)

        # Validate parameter dtypes, matrix shapes, and placements fail-fast.
        for g_idx, group in enumerate(self.param_groups):
            if group["is_matrix"]:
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
                    p_local = local_tensor(p)
                    if p_local.dtype != torch.float32:
                        raise ValueError(
                            f"HybridMatrixOptimizer requires FP32 master parameter for "
                            f"{self._param_name(p)!r}, got {p_local.dtype}"
                        )
                    _reject_sharded_placement(p, self._param_name(p))
            else:
                for p_idx, p in enumerate(group["params"]):
                    self._param_names.setdefault(
                        id(p), f"aux_group{g_idx}_param{p_idx}"
                    )
                    p_local = local_tensor(p)
                    if p_local.dtype != torch.float32:
                        raise ValueError(
                            f"HybridMatrixOptimizer requires FP32 master parameter for "
                            f"{self._param_name(p)!r}, got {p_local.dtype}"
                        )

        initial_rates = self.group_learning_rates()
        self._emit_group_lrs = (
            "lr_matrix" in initial_rates
            and "lr_adamw" in initial_rates
            and initial_rates["lr_matrix"] != initial_rates["lr_adamw"]
        )
        self.restore_kernel_state()

    def _param_name(self, param: torch.Tensor) -> str:
        return self._param_names.get(id(param), "<unnamed>")

    def restore_kernel_state(self, *, fused: Optional[bool] = None) -> None:
        """Re-apply device-appropriate aux AdamW ``fused`` flag and scalar devices.

        Called after ``load_state_dict`` so a checkpoint written on CUDA can be
        resumed on CPU (and vice versa) and 0-D ``sphere_radius`` / ``step``
        scalars live on the device their kernels expect.
        """
        aux_params = [
            p
            for group in self.param_groups
            if not group["is_matrix"]
            for p in group["params"]
        ]
        if fused is None:
            resolved_fused = bool(
                aux_params and all(local_tensor(p).is_cuda for p in aux_params)
            )
        else:
            resolved_fused = bool(fused)

        for group in self.param_groups:
            if group["is_matrix"]:
                for p in group["params"]:
                    state = self.state.get(p)
                    if state and isinstance(state.get("sphere_radius"), torch.Tensor):
                        state["sphere_radius"] = state["sphere_radius"].to(
                            device=local_tensor(p).device,
                            dtype=torch.float32,
                        )
            else:
                group["fused"] = resolved_fused
                for p in group["params"]:
                    state = self.state.get(p)
                    if state and isinstance(state.get("step"), torch.Tensor):
                        state["step"] = (
                            state["step"].to(
                                device=local_tensor(p).device, dtype=torch.float32
                            )
                            if resolved_fused
                            else state["step"].to(device="cpu", dtype=torch.float32)
                        )

    def group_learning_rates(self) -> Dict[str, float]:
        """Return current ``lr_matrix`` and ``lr_adamw`` when present."""
        rates: Dict[str, float] = {}
        for group in self.param_groups:
            if group["is_matrix"]:
                rates.setdefault("lr_matrix", float(group["lr"]))
            else:
                rates.setdefault("lr_adamw", float(group["lr"]))
        return rates

    def learning_rate_metrics(self) -> Dict[str, float]:
        """Return per-group learning rates when matrix and AdamW rates differ."""
        if not self._emit_group_lrs:
            return {}
        return self.group_learning_rates()

    def _ensure_sphere_radii(
        self,
        params: Sequence[torch.Tensor],
    ) -> List[torch.Tensor]:
        """Return FP32 0-D ``sphere_radius`` tensors, initializing any missing ones."""
        missing_indices = [
            idx for idx, p in enumerate(params) if "sphere_radius" not in self.state[p]
        ]
        if missing_indices:
            device = local_tensor(params[missing_indices[0]]).device
            local_sqs = [
                local_tensor(params[idx]).float().square().sum().to(device)
                for idx in missing_indices
            ]
            init_norms = torch.stack(local_sqs).sqrt()

            # One host check on step 0 initialization only: never silently freeze
            # a zero-initialized parameter under muonh.
            valid_mask = (init_norms > 0.0) & torch.isfinite(init_norms)
            if not bool(valid_mask.all().item()):
                bad_pos = (~valid_mask).nonzero(as_tuple=False).reshape(-1).tolist()
                bad_details = [
                    f"{self._param_name(params[missing_indices[pos]])!r} "
                    f"(||W0||={float(init_norms[pos].item()):.6g})"
                    for pos in bad_pos
                ]
                raise ValueError(
                    "muonh requires strictly positive finite initial norm; "
                    f"invalid parameters: {', '.join(bad_details)}"
                )

            for pos, idx in enumerate(missing_indices):
                p = params[idx]
                p_local = local_tensor(p)
                radius = init_norms[pos].to(device=p_local.device, dtype=torch.float32)
                self.state[p]["sphere_radius"] = radius.clone()

        return [self.state[p]["sphere_radius"] for p in params]

    def _momentum_update(
        self, group: Dict[str, Any], param: torch.Tensor
    ) -> torch.Tensor:
        """Advance ``param``'s FP32 momentum; return this rank's FP32 update rows."""
        grad = local_tensor(param.grad)
        grad_fp32 = grad if grad.dtype == torch.float32 else grad.to(torch.float32)
        state = self.state[param]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(
                param, dtype=torch.float32, memory_format=torch.preserve_format
            )
        buf = local_tensor(state["momentum_buffer"])
        momentum = float(group["momentum"])
        buf.lerp_(grad_fp32, 1.0 - momentum)
        return grad_fp32.lerp(buf, momentum) if group["nesterov"] else buf

    @staticmethod
    def _orthogonalize(group: Dict[str, Any], update: torch.Tensor) -> torch.Tensor:
        """Newton-Schulz of one whole update matrix, with the group's settings."""
        return newton_schulz_orthogonalize(
            update,
            ns_steps=int(group["ns_steps"]),
            ns_dtype=_NS_DTYPE_BY_NAME[group["ns_dtype"]],
        )

    @staticmethod
    def _apply_orthogonal_update(
        group: Dict[str, Any], param: torch.Tensor, ortho: torch.Tensor
    ) -> None:
        """Decoupled weight decay, then the orthogonalized step, on FP32 rows."""
        lr = float(group["lr"])
        weight_decay = float(group["weight_decay"])
        p_local = local_tensor(param)
        if weight_decay != 0.0:
            p_local.mul_(1.0 - lr * weight_decay)
        adjust_lr_fn = _MATRIX_PRESETS[str(group["kind"])].adjust_lr_fn
        if adjust_lr_fn is None:
            raise ValueError(
                f"preset {group['kind']!r} does not define an orthogonal adjust_lr_fn"
            )
        adjusted_lr = adjust_matrix_lr(lr, adjust_lr_fn, param.shape)
        p_local.add_(ortho.to(torch.float32), alpha=-adjusted_lr)

    @staticmethod
    def _unit_direction(group: Dict[str, Any], update: torch.Tensor) -> torch.Tensor:
        """The orthogonalized update scaled to unit Frobenius norm, in FP32."""
        ortho = HybridMatrixOptimizer._orthogonalize(group, update).to(torch.float32)
        return ortho / ortho.norm().clamp(min=DEFAULT_NS_EPS)

    def _step_whole_matrices(
        self, group: Dict[str, Any], params: Sequence[torch.Tensor]
    ) -> None:
        """Update matrices this rank holds whole: orthogonalize and apply locally."""
        if group["kind"] == "muonh":
            lr = float(group["lr"])
            radii = self._ensure_sphere_radii(params)
            for p, radius in zip(params, radii):
                direction = self._unit_direction(group, self._momentum_update(group, p))
                p_local = local_tensor(p)
                direction.mul_(-lr * radius)
                p_local.add_(direction)
                p_local.mul_(radius / p_local.norm().clamp(min=DEFAULT_NS_EPS))
            return
        for p in params:
            update = self._momentum_update(group, p)
            self._apply_orthogonal_update(group, p, self._orthogonalize(group, update))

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
        if params_with_grad:
            self._step_whole_matrices(group, params_with_grad)

    def _step_aux_adamw_group(self, group: Dict[str, Any]) -> None:
        lr = float(group["lr"])
        weight_decay = float(group["weight_decay"])
        beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
        eps = float(group["eps"])
        use_fused = bool(group["fused"])

        active_params = [p for p in group["params"] if p.grad is not None]
        if not active_params:
            return
        for p in active_params:
            if p.grad.is_sparse:
                raise RuntimeError(
                    "HybridMatrixOptimizer does not support sparse gradients"
                )

        non_empty_locals = [
            local_tensor(p) for p in active_params if local_tensor(p).numel() > 0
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
            p_local = local_tensor(p)
            g_local = local_tensor(p.grad)
            state = self.state[p]
            if len(state) == 0:
                step_device = p_local.device if can_fuse else torch.device("cpu")
                state["step"] = torch.zeros((), dtype=torch.float32, device=step_device)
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

            grad_fp32 = (
                g_local if g_local.dtype == torch.float32 else g_local.to(torch.float32)
            )
            params_local.append(p_local)
            grads_local.append(grad_fp32)
            exp_avgs_local.append(local_tensor(state["exp_avg"]))
            exp_avg_sqs_local.append(local_tensor(state["exp_avg_sq"]))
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
            if group["is_matrix"]:
                self._step_matrix_group(group)
            else:
                self._step_aux_adamw_group(group)

        return loss


def build_matrix_optimizer(
    param_groups: List[Dict[str, Any]], spec: OptimizerSpec
) -> HybridMatrixOptimizer:
    """Registry builder for ``muon``, ``moonlight``, and ``muonh``."""
    return HybridMatrixOptimizer(param_groups, resolve_matrix_optimizer_config(spec))
