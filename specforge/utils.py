import importlib
import importlib.util
import json
import logging
import os
from contextlib import contextmanager
from functools import lru_cache

import torch
import torch.distributed as dist
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from transformers.utils import cached_file

logger = logging.getLogger(__name__)


def _pre_tokenizer_types(pre_tokenizer):
    """Recursively collect the ``type`` of a (possibly nested) pre-tokenizer spec."""
    types = set()
    if not isinstance(pre_tokenizer, dict):
        return types
    if pre_tokenizer.get("type"):
        types.add(pre_tokenizer["type"])
    for sub in pre_tokenizer.get("pretokenizers") or []:
        types |= _pre_tokenizer_types(sub)
    return types


def load_tokenizer(pretrained_model_name_or_path, **kwargs):
    """Load a tokenizer, working around a transformers v5 fast-tokenizer regression.

    Some repos (e.g. ``deepseek-ai/DeepSeek-V3.2``) declare a SentencePiece-style
    ``tokenizer_class`` (``LlamaTokenizerFast``) but actually ship a ByteLevel-BPE
    ``tokenizer.json``. Under transformers v4 ``AutoTokenizer`` loaded the saved
    ``tokenizer.json`` verbatim. Under v5 the subclass ``__init__`` rebuilds the
    tokenizer and overrides the saved ByteLevel pre-tokenizer with a Metaspace one,
    silently dropping word-boundary spaces (``"Who are you?"`` -> ``"Whoareyou?"``)
    and corrupting both training data and our regression references.

    When the loaded fast tokenizer's pre-tokenizer no longer matches the one
    serialized in ``tokenizer.json``, we reload faithfully via
    ``PreTrainedTokenizerFast``, which uses ``tokenizer.json`` as-is.
    """
    faithful_kwargs = {k: v for k, v in kwargs.items() if k != "trust_remote_code"}
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path, **kwargs
        )
    except (AttributeError, ValueError) as exc:
        # The old eager SGLang target import happened to register some remote
        # model configs (for example DeepSeek-V3.2) before tokenizer loading.
        # The refactored target-engine boundary intentionally removed that side
        # effect. A generic fast tokenizer can load tokenizer.json directly and
        # does not need the model config to be registered.
        logger.warning(
            "AutoTokenizer could not resolve %s (%s: %s); loading "
            "tokenizer.json with PreTrainedTokenizerFast instead.",
            pretrained_model_name_or_path,
            type(exc).__name__,
            exc,
        )
        return PreTrainedTokenizerFast.from_pretrained(
            pretrained_model_name_or_path, **faithful_kwargs
        )

    if not getattr(tokenizer, "is_fast", False):
        return tokenizer

    # Locate the serialized fast tokenizer (handles both local paths and the hub cache).
    passthrough = {
        k: kwargs[k]
        for k in ("revision", "token", "cache_dir", "local_files_only")
        if k in kwargs
    }
    try:
        tokenizer_json_path = cached_file(
            pretrained_model_name_or_path,
            "tokenizer.json",
            _raise_exceptions_for_missing_entries=False,
            _raise_exceptions_for_connection_errors=False,
            **passthrough,
        )
    except Exception:
        tokenizer_json_path = None

    if not tokenizer_json_path or not os.path.isfile(tokenizer_json_path):
        return tokenizer

    with open(tokenizer_json_path, "r", encoding="utf-8") as f:
        saved_pre_tokenizer = json.load(f).get("pre_tokenizer")
    loaded_pre_tokenizer = json.loads(tokenizer.backend_tokenizer.to_str()).get(
        "pre_tokenizer"
    )

    saved_types = _pre_tokenizer_types(saved_pre_tokenizer)
    loaded_types = _pre_tokenizer_types(loaded_pre_tokenizer)

    # The regression we guard against drops the saved ByteLevel pre-tokenizer
    # (which maps spaces to a marker) in favor of a SentencePiece Metaspace one,
    # corrupting word-boundary spacing. Only reload in that specific case so we
    # don't needlessly swap the tokenizer class for the (common) tokenizers whose
    # subclass tweaks the pre-tokenizer while keeping ByteLevel intact.
    if "ByteLevel" not in saved_types or "ByteLevel" in loaded_types:
        return tokenizer

    logger.warning(
        "Tokenizer class %s dropped the ByteLevel pre-tokenizer saved in "
        "tokenizer.json (loaded %s); reloading with PreTrainedTokenizerFast to "
        "preserve the saved tokenization.",
        type(tokenizer).__name__,
        sorted(loaded_types) or "none",
    )
    # PreTrainedTokenizerFast loads tokenizer.json verbatim and needs no remote code.
    return PreTrainedTokenizerFast.from_pretrained(
        pretrained_model_name_or_path, **faithful_kwargs
    )


@contextmanager
def rank_0_priority():
    rank = dist.get_rank()

    if rank == 0:
        yield
        dist.barrier()
    else:
        dist.barrier()
        yield


@torch.no_grad()
def padding(tensor, left=True):
    zeropadding = torch.zeros_like(tensor[:, -1:])
    if left:
        tensor = torch.cat((zeropadding, tensor[:, :-1]), dim=1)
    else:
        tensor = torch.cat((tensor[:, 1:], zeropadding), dim=1)
    return tensor


_ACCELERATOR_DEVICE_TYPES = frozenset({"cuda", "npu", "xpu", "musa"})
# Accelerators whose host allocator supports Tensor.pin_memory() and per-thread
# set_device() context binding (excludes CPU and plugin backends like TPU).
_PIN_MEMORY_DEVICE_TYPES = _ACCELERATOR_DEVICE_TYPES
_EXTERNAL_DEVICE_MODULES = {
    "npu": "torch_npu",
    "musa": "torch_musa",
}
_EXTERNAL_DEVICE_PACKAGES = {
    "npu": ("torch_npu", "torch-npu"),
    "musa": ("torch_musa", "torch_musa"),
}


def _device_module(device_type: str):
    """Return the active accelerator module, importing external backends lazily."""
    external = _EXTERNAL_DEVICE_PACKAGES.get(device_type)
    if external is not None and not hasattr(torch, device_type):
        module_name, package_label = external
        try:
            importlib.import_module(module_name)
        except ImportError as exc:
            raise RuntimeError(
                f"SPECFORGE_DEVICE={device_type} requires a compatible {package_label} package"
            ) from exc
    module = getattr(torch, device_type, None)
    if module is None:
        raise RuntimeError(
            f"PyTorch does not expose the requested {device_type!r} device module"
        )
    return module


def _parse_device_spec(
    device: "torch.device | str | tuple[str, int | None]",
) -> tuple[str, int | None]:
    if isinstance(device, tuple):
        if len(device) != 2:
            raise ValueError(
                f"device tuple must be (device_type, index), got {device!r}"
            )
        device_type, index = device
        return str(device_type), (None if index is None else int(index))
    if isinstance(device, torch.device) or (
        hasattr(device, "type") and hasattr(device, "index")
    ):
        return str(device.type), (None if device.index is None else int(device.index))
    if isinstance(device, str):
        device_type, sep, raw_index = device.strip().partition(":")
        if not device_type:
            raise ValueError(f"invalid device specification {device!r}")
        if not sep:
            return device_type, None
        try:
            return device_type, int(raw_index)
        except ValueError as exc:
            raise ValueError(
                f"invalid device index in specification {device!r}"
            ) from exc
    raise TypeError(f"unsupported device specification {device!r}")


def supports_pin_memory(device_type: str) -> bool:
    """Return True when ``device_type`` supports host pinning and its runtime is live."""
    if device_type not in _PIN_MEMORY_DEVICE_TYPES:
        return False
    try:
        module = _device_module(device_type)
    except RuntimeError:
        return False
    is_available = getattr(module, "is_available", None)
    return bool(callable(is_available) and is_available())


def validate_pin_memory_device(
    device: "torch.device | str | tuple[str, int | None]",
) -> tuple[str, int]:
    """Validate an explicit ``pin_memory_device`` and return ``(device_type, index)``."""
    device_type, index = _parse_device_spec(device)
    if device_type == "cpu":
        raise ValueError("pin_memory_device cannot be 'cpu'")
    if device_type not in _PIN_MEMORY_DEVICE_TYPES:
        raise ValueError(
            f"unsupported pin_memory_device {device!r}: device type "
            f"{device_type!r} does not support host memory pinning "
            f"(supported: {sorted(_PIN_MEMORY_DEVICE_TYPES)})"
        )
    if index is not None and index < 0:
        raise ValueError(f"pin_memory_device index must be >= 0, got {index}")
    module = _device_module(device_type)
    is_available = getattr(module, "is_available", None)
    if not (callable(is_available) and is_available()):
        raise RuntimeError(
            f"pin_memory_device {device!r} requested {device_type!r}, "
            "but its accelerator runtime is not available"
        )
    device_count_fn = getattr(module, "device_count", None)
    if callable(device_count_fn):
        raw_count = device_count_fn()
        if isinstance(raw_count, int):
            if raw_count <= 0:
                raise RuntimeError(
                    f"pin_memory_device {device!r} requested {device_type!r}, "
                    "but no devices are visible"
                )
            if index is not None and index >= raw_count:
                raise ValueError(
                    f"pin_memory_device index {index} is outside the "
                    f"{raw_count} visible {device_type} devices"
                )
    if index is None:
        index = int(module.current_device())
    return (device_type, index)


def resolve_pin_memory_device(
    device: "torch.device | str | tuple[str, int | None] | None" = None,
) -> tuple[str, int] | None:
    """Resolve the ``(device_type, local_rank)`` context for host-pinning workers."""
    if device is None:
        device_type = get_device_type()
        index = None
    else:
        device_type, index = _parse_device_spec(device)
    if not supports_pin_memory(device_type):
        return None
    if index is None:
        index = int(_device_module(device_type).current_device())
    return (device_type, index)


def bind_device_context(
    device: "torch.device | str | tuple[str, int | None]",
) -> None:
    """Bind the current thread's active accelerator context via ``set_device``."""
    device_type, index = _parse_device_spec(device)
    if device_type == "cpu":
        return
    module = _device_module(device_type)
    module.set_device(0 if index is None else index)


def _maybe_import_external_device(device_type: str) -> None:
    package = _EXTERNAL_DEVICE_MODULES.get(device_type)
    if (
        package is not None
        and not hasattr(torch, device_type)
        and importlib.util.find_spec(package) is not None
    ):
        importlib.import_module(package)


def get_device_type() -> str:
    """Auto-detect the available accelerator type.

    Priority:
    1. SPECFORGE_DEVICE environment variable
    2. NVIDIA CUDA / AMD ROCm (torch.cuda)
    3. Ascend NPU (torch.npu)
    4. Intel GPU (torch.xpu)
    5. Moore Threads MUSA (torch.musa)
    6. CPU fallback
    """
    dt = os.environ.get("SPECFORGE_DEVICE", None)
    if dt:
        return dt
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "npu") and torch.npu.is_available():
        return "npu"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    _maybe_import_external_device("musa")
    if hasattr(torch, "musa") and torch.musa.is_available():
        return "musa"
    return "cpu"


def get_local_device() -> torch.device:
    """Return the local torch.device for the current process rank."""
    device_type = get_device_type()
    if device_type in _ACCELERATOR_DEVICE_TYPES:
        _maybe_import_external_device(device_type)
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        return torch.device(device_type, local_rank)
    return torch.device("cpu")


def print_with_rank(message):
    if dist.is_available() and dist.is_initialized():
        logger.info(f"rank {dist.get_rank()}: {message}")
    else:
        logger.info(f"non-distributed: {message}")


def print_args_with_dots(args):
    if not dist.is_initialized() or dist.get_rank() == 0:
        args_dict = vars(args)
        max_key_length = max(len(key) for key in args_dict.keys())
        total_width = 50

        print("\n -----------【args】-----------")
        for key, value in args_dict.items():
            key_str = f"{key:<{max_key_length}}"
            value_str = str(value)
            dot_count = total_width - len(key_str) - len(value_str)
            dot_fill = "·" * dot_count
            print(f"{key_str} {dot_fill} {value_str}")


def print_on_rank0(message):
    if not dist.is_initialized() or dist.get_rank() == 0:
        logger.info(message)


@lru_cache(maxsize=1)
def is_xpu() -> bool:
    return hasattr(torch, "xpu") and torch.xpu.is_available()
