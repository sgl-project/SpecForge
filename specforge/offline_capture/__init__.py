"""Client-side offline hidden-state preparation against capture servers."""

from importlib import import_module

_MODULES = {
    "OfflineCaptureClient": "client",
    "VllmOfflineCaptureClient": "vllm_client",
    "validate_vllm_capture_support": "vllm_client",
    "vllm_server_args": "vllm_client",
}
__all__ = list(_MODULES)


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{_MODULES[name]}"), name)
    globals()[name] = value
    return value
