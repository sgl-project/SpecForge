"""Matrix optimizers for SpecForge FSDP2 training."""

from __future__ import annotations

from specforge.optimizers.matrix import (
    DEFAULT_NS_COEFFICIENTS,
    DEFAULT_NS_EPS,
    DEFAULT_NS_STEPS,
    MATRIX_OPTIMIZERS,
    HybridMatrixOptimizer,
    MatrixOptimizerConfig,
    MatrixParameterManifest,
    adjust_matrix_lr,
    build_matrix_optimizer,
    classify_muon_parameters,
    format_partition_manifest,
    is_muon_matrix_param,
    muon_matrix_param_groups,
    newton_schulz_orthogonalize,
    resolve_matrix_optimizer_config,
)

__all__ = [
    "DEFAULT_NS_COEFFICIENTS",
    "DEFAULT_NS_EPS",
    "DEFAULT_NS_STEPS",
    "HybridMatrixOptimizer",
    "MATRIX_OPTIMIZERS",
    "MatrixOptimizerConfig",
    "MatrixParameterManifest",
    "adjust_matrix_lr",
    "build_matrix_optimizer",
    "classify_muon_parameters",
    "format_partition_manifest",
    "is_muon_matrix_param",
    "muon_matrix_param_groups",
    "newton_schulz_orthogonalize",
    "resolve_matrix_optimizer_config",
]
