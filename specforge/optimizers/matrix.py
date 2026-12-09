# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""The ``muon_matrix`` partition: which trainable tensors a matrix optimizer updates.

A parameter is a matrix when it is a 2-D hidden linear weight inside a decoder
block (``layers.<i>.``) and no side is more than ``MAX_MATRIX_ASPECT_RATIO``
times the other; embeddings, heads, norms, biases, convolution kernels, MoE
routers, and stacked (``ndim > 2``) tensors stay on auxiliary AdamW.

Boundary component placement (explicit contract):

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

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
from torch import nn

from specforge.optimizers.common import is_no_decay_1d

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
