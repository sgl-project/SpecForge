# coding=utf-8
"""Checkpoint exporters: DataFlow training checkpoints -> serving/HF formats."""

CONVERTERS = ("sglang", "sglang_omni")
EXPORT_MODES = ("standalone", "native")

__all__ = [
    "CONVERTERS",
    "EXPORT_MODES",
    "export_draft",
    "export_to_hf",
    "export_to_sglang",
    "export_to_sglang_omni",
]

_LAZY_EXPORTS = {
    "export_draft": (".model", "export_draft"),
    "export_to_hf": (".to_hf", "export_to_hf"),
    "export_to_sglang": (".to_sglang", "export_to_sglang"),
    "export_to_sglang_omni": (".to_sglang_omni", "export_to_sglang_omni"),
}


def __getattr__(name):
    # Importing CLI option choices must not load torch or transformers.
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    module_name, attr = _LAZY_EXPORTS[name]
    value = getattr(import_module(module_name, __name__), attr)
    globals()[name] = value
    return value
