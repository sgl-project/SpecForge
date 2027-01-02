"""Public export modes, independent of draft architecture and serving engines."""

from dataclasses import dataclass
from typing import Callable

from . import CONVERTERS, EXPORT_MODES
from .canonical import read_export


@dataclass(frozen=True)
class _StandaloneConverter:
    write: Callable
    prepare: Callable | None = None


def _prepare_sglang_omni(checkpoint, *, target_model=None):
    from .to_sglang_omni import prepare_sglang_omni

    return prepare_sglang_omni(checkpoint, target_model=target_model)


def _write_sglang(checkpoint, state, output_dir, *, target_model=None, prepared=None):
    from .to_sglang import write_sglang

    return write_sglang(checkpoint, state, output_dir)


def _write_sglang_omni(
    checkpoint, state, output_dir, *, target_model=None, prepared=None
):
    from .to_sglang_omni import write_sglang_omni

    return write_sglang_omni(
        checkpoint,
        state,
        output_dir,
        target_model=target_model,
        prepared=prepared,
    )


_STANDALONE_CONVERTERS = {
    "sglang": _StandaloneConverter(write=_write_sglang),
    "sglang_omni": _StandaloneConverter(
        write=_write_sglang_omni,
        prepare=_prepare_sglang_omni,
    ),
}
if tuple(_STANDALONE_CONVERTERS) != CONVERTERS:
    raise RuntimeError("CONVERTERS does not match registered standalone converters")


def check_export_options(
    *, export_mode=None, converter=None, target_model=None, copy_target=False
):
    """Validate mode/flag combinations without reading checkpoint files."""
    if export_mode not in (None, *EXPORT_MODES):
        raise ValueError(f"unknown export mode: {export_mode}")
    if converter not in (None, *CONVERTERS):
        raise ValueError(f"unknown export converter: {converter}")
    if export_mode == "native" and converter is not None:
        raise ValueError("native export keeps the target format; omit --converter")
    if export_mode == "native" and target_model is None:
        raise ValueError("native export requires --target-model")
    if copy_target and export_mode != "native":
        raise ValueError("--copy-target requires native export")


def export_draft(
    checkpoint_path,
    output_dir,
    *,
    export_mode=None,
    converter=None,
    target_model=None,
    copy_target=False,
):
    """Publish a standalone draft or merge it into a target checkpoint copy.

    Omitting the mode means standalone; native merge-back must be explicit.
    """
    check_export_options(
        export_mode=export_mode,
        converter=converter,
        target_model=target_model,
        copy_target=copy_target,
    )
    mode = export_mode or "standalone"
    entry = _STANDALONE_CONVERTERS[converter] if converter is not None else None
    prepared = None
    if entry is not None and entry.prepare is not None:

        def preflight(ckpt):
            nonlocal prepared
            prepared = entry.prepare(ckpt, target_model=target_model)

        checkpoint, state, model_class = read_export(
            checkpoint_path, target=target_model, preflight=preflight
        )
    else:
        checkpoint, state, model_class = read_export(
            checkpoint_path, target=target_model
        )
    if mode == "native":
        from specforge.checkpoint.formats.native.writer import export_native

        export_native(
            checkpoint.config,
            state,
            target_model,
            output_dir,
            copy_target=copy_target,
        )
    elif entry is None:
        from .to_hf import write_hf

        write_hf(checkpoint, state, model_class, output_dir)
    else:
        entry.write(
            checkpoint,
            state,
            output_dir,
            target_model=target_model,
            prepared=prepared,
        )
    return output_dir
