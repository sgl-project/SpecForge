"""Loss execution policy, independent of supervision and model structure."""

from dataclasses import dataclass

from .base import check_options

FROZEN_HEAD_PRECISIONS = ("none", "fp8", "nvfp4_fwd", "nvfp4")


@dataclass(frozen=True)
class LossExecution:
    # None preserves the protocol's chunk size; zero explicitly disables chunking.
    """Execution policy independent of mathematical loss and algorithm structure.

    Attributes:
        chunk_size: Units per chunk. None inherits the protocol default;
            zero disables chunking.
        checkpoint: Recompute eligible chunk projections/losses during backward.
        fused: None selects a default-enabled optimization wherever one applies
            and the reference formula elsewhere, including on unsupported devices
            or without the optional kernel packages. True requires optimized
            execution: every registered implementation is considered and a
            categorical loss that cannot be optimized raises. False always
            evaluates the reference.
        trim: Skip units without supervision when the loss contract permits it.
        teacher_chunk_size: Optional positive vocabulary tile size for compact
            offline teacher projection; None uses ordinary teacher projection.
        frozen_head_precision: Opt-in low-precision execution for a frozen
            bias-free ``lm_head`` CE projection: ``"none"`` (default, exact),
            ``"fp8"`` (FP8 forward & backward), ``"nvfp4_fwd"`` (Blackwell
            NVFP4 forward + FP8 backward), or ``"nvfp4"`` (Blackwell NVFP4
            forward & backward). The backward quantizes the logit gradient
            too (FP8: one scale per tensor), so at large vocabularies most
            small entries flush to zero; the quantized modes are a biased
            approximation. Fails loudly if preconditions are unmet. The
            quantized modes save the ``[rows, vocab]`` logits for the
            backward; pair them with chunk_size at large vocabularies to
            bound peak activation memory.
    """
    chunk_size: int | None = None
    checkpoint: bool = True
    fused: bool | None = None
    trim: bool = False
    teacher_chunk_size: int | None = None
    frozen_head_precision: str = "none"

    def __post_init__(self):
        check_options(
            zero_counts={"chunk_size": self.chunk_size},
            counts={"teacher_chunk_size": self.teacher_chunk_size},
        )
        for name in ("checkpoint", "trim"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        if self.fused is not None and type(self.fused) is not bool:
            raise ValueError("fused must be boolean or None")
        if (
            type(self.frozen_head_precision) is not str
            or self.frozen_head_precision not in FROZEN_HEAD_PRECISIONS
        ):
            raise ValueError(
                f"frozen_head_precision must be one of {FROZEN_HEAD_PRECISIONS}, "
                f"got {self.frozen_head_precision!r}"
            )
        if self.frozen_head_precision != "none" and self.fused is False:
            raise ValueError(
                "frozen_head_precision cannot be enabled when training.loss.fused is false"
            )


def fill_absent_execution(record: dict) -> dict:
    """Fill fields a checkpoint's execution record predates.

    Runs from before frozen_head_precision projected the head at full
    precision; an explicit setting in the record is kept as written.
    """
    return {"frozen_head_precision": "none", **record}
