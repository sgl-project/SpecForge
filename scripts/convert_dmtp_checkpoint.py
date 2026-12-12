"""Convert DMTP/DFlash2 checkpoints between sglang-dmtp and SpecForge canonical format."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from specforge.checkpoint import make_weight_plan
from specforge.checkpoint.draft_dir import write_artifact
from specforge.checkpoint.formats.sglang.dmtp import (
    DMTP_ARTIFACT_METADATA,
    canonical_state_to_dmtp,
    dmtp_config_to_draft_config,
    dmtp_state_to_canonical,
    draft_config_to_dmtp_config,
)
from specforge.checkpoint.resolve import (
    read_json,
    read_target_config,
    resolve_checkpoint_path,
    resolve_directory,
)
from specforge.checkpoint.tensors import TensorInfo, TensorRef, TensorStore
from specforge.config.draft.model import DraftConfig
from specforge.export.canonical import read_export
from specforge.modeling import build_draft_model
from specforge.modeling.draft.hf_config import SpecForgeDraftConfig


def _directory(source: Path) -> Path:
    return source.parent if source.is_file() else source


def _require_disjoint(source_dir: Path, output: Path) -> None:
    src, dst = source_dir.resolve(), output.resolve()
    if dst == src or src in dst.parents:
        raise ValueError("output must be outside source")


def _validate_owned_state(config: DraftConfig, state: dict) -> None:
    """Require exactly the owned canonical tensors; bound tables are shape-only."""
    preview = build_draft_model(config, device="meta")
    owned = SimpleNamespace(
        metadata={k: TensorInfo(tuple(v.shape), v.dtype) for k, v in state.items()}
    )
    bound = SimpleNamespace(
        metadata={
            name: TensorInfo(
                tuple(preview.get_submodule(name).weight.shape), torch.float32
            )
            for name in config.target_bindings
        }
    )
    make_weight_plan(
        preview,
        {key: TensorRef(owned, key) for key in state},
        bindings={name: TensorRef(bound, name) for name in bound.metadata},
    )


def import_dmtp_checkpoint(
    source_dir: str | Path, output_dir: str | Path, *, max_shard_size: str = "5GB"
) -> DraftConfig:
    """Convert an sglang-dmtp checkpoint directory into a SpecForge canonical directory."""
    source, output = resolve_directory(source_dir), Path(output_dir)
    directory = _directory(source)
    _require_disjoint(directory, output)
    draft_cfg = dmtp_config_to_draft_config(read_json(directory / "config.json"))
    store = TensorStore(source)
    state = dmtp_state_to_canonical(
        {k: store.read(k) for k in store.metadata}, draft_cfg
    )
    _validate_owned_state(draft_cfg, state)
    write_artifact(
        output,
        SpecForgeDraftConfig(draft_cfg).to_dict(),
        state,
        max_shard_size=max_shard_size,
    )
    return draft_cfg


def _resolve_num_target_layers(
    target_model: str | Path | None, num_target_layers: int | None
) -> int | None:
    if target_model is None:
        return num_target_layers
    target_layers = read_target_config(target_model)["num_hidden_layers"]
    if num_target_layers not in (None, target_layers):
        raise ValueError(
            f"num_target_layers={num_target_layers} contradicts target model "
            f"num_hidden_layers={target_layers}"
        )
    return target_layers


def export_dmtp_checkpoint(
    source_dir: str | Path,
    output_dir: str | Path,
    *,
    target_model: str | Path | None = None,
    num_target_layers: int | None = None,
    max_shard_size: str = "5GB",
) -> dict[str, Any]:
    """Convert a SpecForge canonical DMTP checkpoint directory into sglang-dmtp format.

    ``num_target_layers`` defaults to the target model's depth when one is given.
    """
    source, output = resolve_checkpoint_path(source_dir), Path(output_dir)
    _require_disjoint(_directory(source), output)
    # read_export validates the owned state against the configuration.
    checkpoint, canonical_state, _ = read_export(source, target=target_model)
    dmtp_cfg = draft_config_to_dmtp_config(
        checkpoint.config,
        num_target_layers=_resolve_num_target_layers(target_model, num_target_layers),
    )
    dmtp_state = canonical_state_to_dmtp(canonical_state, checkpoint.config)
    dtypes = {
        str(t.dtype).removeprefix("torch.")
        for t in dmtp_state.values()
        if t.is_floating_point()
    }
    if len(dtypes) != 1:
        raise ValueError("DMTP export requires one floating-point dtype")
    dmtp_cfg["torch_dtype"] = dtypes.pop()
    write_artifact(
        output,
        dmtp_cfg,
        dmtp_state,
        metadata=DMTP_ARTIFACT_METADATA,
        max_shard_size=max_shard_size,
    )
    return dmtp_cfg


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    imp = subparsers.add_parser(
        "import", help="Convert sglang-dmtp checkpoint -> SpecForge canonical format"
    )
    imp.add_argument("--input", required=True, type=Path, help="Source sglang-dmtp dir")
    imp.add_argument(
        "--output", required=True, type=Path, help="Destination SpecForge dir"
    )

    exp = subparsers.add_parser(
        "export", help="Convert SpecForge canonical checkpoint -> sglang-dmtp format"
    )
    exp.add_argument(
        "--input", required=True, type=Path, help="Source SpecForge canonical dir"
    )
    exp.add_argument(
        "--output", required=True, type=Path, help="Destination sglang-dmtp dir"
    )
    exp.add_argument(
        "--target-model",
        type=Path,
        default=None,
        help="Optional target checkpoint; validates target bindings and supplies "
        "num_target_layers",
    )
    exp.add_argument(
        "--num-target-layers",
        type=int,
        default=None,
        help="Target num_hidden_layers metadata when --target-model is omitted",
    )

    args = parser.parse_args(argv)
    if args.command == "import":
        cfg = import_dmtp_checkpoint(args.input, args.output)
        mtp = None if cfg.spec_config.mtp is None else cfg.spec_config.mtp.conditioning
        print(
            f"Imported sglang-dmtp checkpoint -> {args.output} "
            f"(arch={cfg.architecture}, residual={cfg.residual_config.type}, mtp={mtp})"
        )
    else:
        dmtp_cfg = export_dmtp_checkpoint(
            args.input,
            args.output,
            target_model=args.target_model,
            num_target_layers=args.num_target_layers,
        )
        print(
            f"Exported SpecForge checkpoint -> {args.output} "
            f"(arch={dmtp_cfg['architectures'][0]}, "
            f"layers={dmtp_cfg['num_hidden_layers']})"
        )


if __name__ == "__main__":
    main()
