"""Export canonical weights to the speculators layout that SGLang-Omni loads."""

import argparse

import torch

from specforge.checkpoint.draft_dir import write_artifact
from specforge.checkpoint.formats.sglang.converters import serving_weights
from specforge.checkpoint.formats.sglang_omni import (
    artifact_metadata,
    convert_to_speculators,
    omni_format_spec,
)
from specforge.checkpoint.target import TargetWeights

from .model import export_draft


def export_to_sglang_omni(checkpoint_path, output_dir, *, target_model=None):
    """Write a standalone SGLang-Omni serving directory."""
    return export_draft(
        checkpoint_path,
        output_dir,
        converter="sglang_omni",
        target_model=target_model,
    )


def _resolve_target_head(config, fields, target_model):
    if target_model is None:
        raise ValueError(
            "SGLang-Omni export of a DFlash draft requires --target-model: "
            "the draft directory includes the target's output head"
        )
    head_ref = TargetWeights(target_model).resolve("lm_head")
    expected_shape = (fields["draft_vocab_size"], config.hidden_size)
    if head_ref.info.shape != expected_shape:
        raise ValueError(
            f"lm_head <- {head_ref.key}: shape mismatch "
            f"{head_ref.info.shape} != {expected_shape}"
        )
    if not head_ref.info.dtype.is_floating_point:
        raise ValueError(
            f"lm_head <- {head_ref.key}: expected floating-point weight, "
            f"got {head_ref.info.dtype}"
        )
    return head_ref


def prepare_sglang_omni(checkpoint, *, target_model=None):
    """Validate serving schema and target head metadata before reading tensor storage."""
    config = checkpoint.config
    spec = omni_format_spec(config.architecture)
    fields = convert_to_speculators(config, hf_metadata=checkpoint.hf_metadata)
    head_ref = (
        _resolve_target_head(config, fields, target_model)
        if spec.include_target_head
        else None
    )
    return fields, head_ref


def write_sglang_omni(
    checkpoint, state, output_dir, *, target_model=None, prepared=None
):
    config = checkpoint.config
    fields, head_ref = prepared or prepare_sglang_omni(
        checkpoint, target_model=target_model
    )
    weights = serving_weights(config, state)
    dtypes = {t.dtype for t in weights.values() if t.is_floating_point()}
    if len(dtypes) != 1:
        raise ValueError("SGLang-Omni export requires one floating-point dtype")
    draft_dtype = dtypes.pop()
    if head_ref is not None:
        weights["lm_head.weight"] = head_ref.read().to(draft_dtype)
        # offsets from the draft token ID to the target token ID
        weights["d2t"] = torch.zeros(fields["draft_vocab_size"], dtype=torch.long)
    write_artifact(output_dir, fields, weights, metadata=artifact_metadata())
    return output_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--target-model")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    export_to_sglang_omni(
        args.checkpoint, args.output_dir, target_model=args.target_model
    )
    return 0


__all__ = [
    "convert_to_speculators",
    "export_to_sglang_omni",
    "prepare_sglang_omni",
    "write_sglang_omni",
]


if __name__ == "__main__":
    raise SystemExit(main())
