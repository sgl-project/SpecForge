"""Read-only values and feature validation for Teacher capture."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Mapping

import torch

DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
    "float64": torch.float64,
}
DTYPE_BYTES = {"bfloat16": 2, "float16": 2, "float32": 4, "float64": 8}


class CaptureContractError(ValueError):
    """A malformed plan/span/schema, rather than a recoverable cache miss."""


class AdmissionBudgetError(CaptureContractError):
    """One request cannot fit even when all other reservations are released."""


class CaptureCancelledError(RuntimeError):
    """Execution fenced; all safely reclaimable resources have been drained."""


def checked_int(value: int, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise CaptureContractError(f"{name} must be an integer >= {minimum}")
    return value


def _normalized_error(error: BaseException) -> Exception:
    """Copy the error message without retaining released buffers in a traceback."""
    if isinstance(error, (CaptureContractError, CaptureCancelledError)):
        return type(error)(str(error))
    return RuntimeError(str(error))


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    width: int
    dtype: str
    layer_ids: tuple[int, ...]

    def __post_init__(self):
        if self.name not in ("aux", "last_hidden"):
            raise CaptureContractError(f"unknown feature artifact {self.name!r}")
        checked_int(self.width, "feature width", 1)
        if self.dtype not in DTYPES:
            raise CaptureContractError(f"unsupported canonical dtype {self.dtype!r}")
        if not isinstance(self.layer_ids, tuple):
            raise CaptureContractError("layer_ids must be an immutable tuple")
        for layer in self.layer_ids:
            checked_int(layer, "layer id")
        if len(set(self.layer_ids)) != len(self.layer_ids):
            raise CaptureContractError("duplicate capture layers")
        if self.name == "aux" and not self.layer_ids:
            raise CaptureContractError("aux needs ordered capture layer ids")
        if self.name == "last_hidden" and self.layer_ids:
            raise CaptureContractError("post-norm last_hidden uses layer_ids=()")


@dataclass(frozen=True)
class FeatureSchema:
    features: tuple[FeatureSpec, ...]

    def __post_init__(self):
        names = {spec.name for spec in self.features}
        if not names or len(names) != len(self.features):
            raise CaptureContractError("schema requires distinct feature names")

    @property
    def row_bytes(self) -> int:
        return sum(spec.width * DTYPE_BYTES[spec.dtype] for spec in self.features)

    def validate(
        self, features: Mapping[str, torch.Tensor], rows: int, device: str | None = None
    ) -> None:
        checked_int(rows, "feature rows")
        if set(features) != {f.name for f in self.features}:
            raise CaptureContractError("feature names do not match the complete schema")
        for spec in self.features:
            tensor = features[spec.name]
            if not isinstance(tensor, torch.Tensor):
                raise CaptureContractError(f"{spec.name} is not a tensor")
            if tuple(tensor.shape) != (rows, spec.width):
                raise CaptureContractError(
                    f"{spec.name} shape {tuple(tensor.shape)} != {(rows, spec.width)}"
                )
            if tensor.dtype != DTYPES[spec.dtype]:
                raise CaptureContractError(
                    f"{spec.name} dtype does not match {spec.dtype}"
                )
            if device is not None and tensor.device.type != device:
                raise CaptureContractError(f"{spec.name} must be on {device}")
            if not tensor.is_contiguous():
                raise CaptureContractError(f"{spec.name} must be contiguous")


@dataclass(frozen=True)
class ExecutionIdentity:
    server_epoch: str
    request_id: str
    attempt_id: str
    execution_epoch: int


@dataclass(frozen=True)
class ContentBlockKey:
    namespace: str
    start: int
    end: int
    digest: str
    parent_digest: str


@dataclass(frozen=True, eq=False)
class PrefixLease:
    coverage_end: int


@dataclass(frozen=True)
class OutputReservation:
    execution: ExecutionIdentity
    host_bytes: int
    pinned_bytes: int
    device_bytes: int
    N: int
    L: int


@dataclass(frozen=True)
class CapturePlan:
    execution: ExecutionIdentity
    namespace: str
    tokens: tuple[int, ...]
    N: int
    L: int
    lease: PrefixLease
    reservation: OutputReservation


@dataclass(frozen=True)
class CapturedSpan:
    execution: ExecutionIdentity
    start: int
    end: int
    features: Mapping[str, torch.Tensor]
    ready_event: torch.cuda.Event | None


class MaterializedSample:
    """Own CPU features until the sink releases its final read."""

    def __init__(
        self,
        features: Mapping[str, torch.Tensor],
        on_release: Callable[[], None],
    ) -> None:
        self._features = MappingProxyType(features)
        self._on_release = on_release

    @property
    def features(self) -> Mapping[str, torch.Tensor]:
        if self._on_release is None:
            raise CaptureContractError("sample already released")
        return self._features

    def release(self) -> None:
        if self._on_release is not None:
            self._features = MappingProxyType({})
            release, self._on_release = self._on_release, None
            release()
