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
block and no side is more than ``MAX_MATRIX_ASPECT_RATIO`` times the other;
embeddings, heads, norms, biases, convolution kernels and stacked
(``ndim > 2``) tensors stay on AdamW.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
from torch import nn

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
    #: Listed for the startup summary; each is also in ``adamw_decay``.
    high_dim: Tuple[Tuple[str, Tuple[int, ...]], ...]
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


def _is_skewed(shape: Sequence[int]) -> bool:
    return max(shape) > MAX_MATRIX_ASPECT_RATIO * min(shape)


def is_muon_matrix_param(
    name: str,
    param: torch.Tensor,
    *,
    ndim: Optional[int] = None,
) -> bool:
    """Return True iff ``(name, param)`` belongs in the matrix optimizer group.

    That is a hidden matrix (:func:`_is_hidden_matrix`) whose longer side is at
    most ``MAX_MATRIX_ASPECT_RATIO`` times its shorter one.
    """
    return _is_hidden_matrix(name, param, ndim=ndim) and not _is_skewed(param.shape)


def _is_hidden_matrix(
    name: str,
    param: torch.Tensor,
    *,
    ndim: Optional[int] = None,
) -> bool:
    """Whether ``(name, param)`` is a hidden weight matrix, whatever its shape.

    It is one only when ALL of the following hold:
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
    skewed: List[Tuple[str, Tuple[int, ...]]] = []

    for name, param in named_params:
        if not param.requires_grad:
            continue
        ndim = (
            param_ndims.get(id(param), param.ndim)
            if param_ndims is not None
            else param.ndim
        )
        shape = tuple(int(dim) for dim in param.shape)
        if _is_hidden_matrix(name, param, ndim=ndim):
            if not _is_skewed(shape):
                matrix.append((name, shape))
                continue
            skewed.append((name, shape))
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
