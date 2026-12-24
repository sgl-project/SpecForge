"""Canonical structure v1 and homogeneous YAML shorthand; no file I/O.

HF/runtime and artifact metadata are handled by their adapters, not stored in
DraftConfig. This codec accepts resolved structural settings only.
"""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass

from .._validation import positive_int
from ..layer import LayerSpec
from ..model import DraftConfig
from ..registry import architecture_spec
from ._schema import _construct
from .components import decode_component, decode_layer, encode_component, encode_layer
from .nodes import (
    decode_node,
    encode_node,
    fill_absent_component_defaults,
    fill_absent_node_defaults,
)
from .target import resolve_bound_head, validate_target

# Canonical v1 is provisional until the format cutover (design step 6).
SCHEMA_VERSION = 1
MODEL_TYPE = "specforge_draft"
_GROUPS = {
    "attention_configs": "attention",
    "mlp_configs": "mlp",
    "conv_configs": "conv",
}
_COMPONENTS = {
    "norm_config": "norm",
    "residual_config": "residual",
    "rope_parameters": "rope",
    "target_logit_transform": "logits",
}
_DIMENSIONS = (
    "hidden_size",
    "vocab_size",
    "draft_vocab_size",
    "max_position_embeddings",
    "initializer_range",
    "tie_word_embeddings",
)


def _array(value, path):
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{path}: expected an array")
    return tuple(value)


def _map(value, path, decode):
    if not isinstance(value, Mapping):
        raise ValueError(f"{path}: expected an object of named definitions")
    result = {}
    for name, node in value.items():
        try:
            result[name] = decode(node)
        except ValueError as exc:
            raise ValueError(f"{path}.{name}: {exc}") from exc
    return result


_BUILTIN_PACKAGE = "specforge"


def _extension_packages(config: DraftConfig) -> set[str]:
    """Top-level packages that define the configuration's out-of-tree nodes."""
    packages, pending = set(), [config]
    while pending:
        value = pending.pop()
        if isinstance(value, Mapping):
            pending.extend(value.values())
        elif isinstance(value, tuple):
            pending.extend(value)
        elif is_dataclass(value) and not isinstance(value, type):
            module = type(value).__module__
            if module != _BUILTIN_PACKAGE and not module.startswith(
                _BUILTIN_PACKAGE + "."
            ):
                packages.add(module.split(".")[0])
            pending.extend(getattr(value, field.name) for field in fields(value))
    return packages


def _decode_extensions(value) -> tuple[str, ...]:
    if (
        not isinstance(value, (list, tuple))
        or any(type(name) is not str or not name for name in value)
        or list(value) != sorted(set(value))
    ):
        raise ValueError("extensions: expected a sorted list of distinct package names")
    return tuple(value)


def decode_config(
    payload: Mapping, *, target_config: Mapping | None = None
) -> DraftConfig:
    """Decode canonical structure, checking redundant depth against layer_types."""
    if not isinstance(payload, Mapping):
        raise ValueError("draft: expected a configuration object")
    values = dict(payload)
    extensions = _decode_extensions(values.pop("extensions", []))
    try:
        config = _decode_structure(values)
    except ValueError as exc:
        if extensions:
            raise ValueError(
                f"{exc} (the configuration requires extensions {list(extensions)})"
            ) from exc
        raise
    used = _extension_packages(config)
    if used != set(extensions):
        raise ValueError(
            f"extensions: declared {list(extensions)}, but the configuration uses "
            f"kinds from {sorted(used)}"
        )
    if target_config is not None:
        validate_target(config, target_config)
    return config


def _decode_structure(values: dict) -> DraftConfig:
    version = values.pop("schema_version", None)
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version {version!r}")
    if values.pop("model_type", None) != MODEL_TYPE:
        raise ValueError(f"model_type must be {MODEL_TYPE!r}")
    architectures = values.pop("architectures", None)
    if (
        not isinstance(architectures, (list, tuple))
        or len(architectures) != 1
        or type(architectures[0]) is not str
    ):
        raise ValueError("architectures must contain exactly one architecture name")
    if "architecture" in values:
        raise ValueError("unknown field 'architecture'; use 'architectures'")
    values["architecture"] = architectures[0]
    registration = architecture_spec(architectures[0])
    has_declared_depth = "num_hidden_layers" in values
    declared_depth = values.pop("num_hidden_layers", None)
    if has_declared_depth:
        positive_int("num_hidden_layers", declared_depth)
    for field, kind in _GROUPS.items():
        if field in values:
            values[field] = _map(
                values[field], field, lambda node: decode_component(kind, node)
            )
    if "layer_configs" in values:
        values["layer_configs"] = _map(
            values["layer_configs"], "layer_configs", decode_layer
        )
    for name in ("layer_types", "target_bindings"):
        if name in values:
            values[name] = _array(values[name], name)
    for field, kind in (("norm_config", "norm"), ("residual_config", "residual")):
        if field in values:
            values[field] = decode_component(kind, values[field], path=field)
    if "rope_parameters" in values:
        values["rope_parameters"] = decode_component(
            "rope", values["rope_parameters"], path="rope_parameters"
        )
    if "spec_config" in values:
        values["spec_config"] = decode_node(
            registration.schema, values["spec_config"], "spec_config"
        )
    if "lm_head" in values.get("target_bindings", ()):
        if "target_logit_transform" not in values:
            raise ValueError("bound lm_head requires target_logit_transform")
        values["target_logit_transform"] = decode_component(
            "logits", values["target_logit_transform"], path="target_logit_transform"
        )
    else:
        if "target_logit_transform" in values:
            raise ValueError(
                "target_logit_transform requires lm_head in target_bindings"
            )
        values["target_logit_transform"] = None
    config = _construct(DraftConfig, values, "draft")
    if declared_depth is not None and declared_depth != config.num_hidden_layers:
        raise ValueError("num_hidden_layers must equal len(layer_types)")
    return config


def encode_config(config: DraftConfig) -> dict:
    """Produce complete canonical structure without changing the source config."""
    if type(config) is not DraftConfig:
        raise ValueError("expected DraftConfig")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "model_type": MODEL_TYPE,
        "architectures": [config.architecture],
        "extensions": sorted(_extension_packages(config)),
        **{name: getattr(config, name) for name in _DIMENSIONS},
        **{
            field: {
                name: encode_component(kind, node)
                for name, node in getattr(config, field).items()
            }
            for field, kind in _GROUPS.items()
        },
        "layer_configs": {
            name: encode_layer(node) for name, node in config.layer_configs.items()
        },
        "layer_types": list(config.layer_types),
        "num_hidden_layers": config.num_hidden_layers,
        "norm_config": encode_component("norm", config.norm_config),
        "residual_config": encode_component("residual", config.residual_config),
        "rope_parameters": encode_component("rope", config.rope_parameters),
        "spec_config": encode_node(config.spec_config),
        "target_bindings": list(config.target_bindings),
    }
    if config.target_logit_transform is not None:
        payload["target_logit_transform"] = encode_component(
            "logits", config.target_logit_transform
        )
    return payload


def fill_absent_spec_defaults(payload: Mapping) -> dict:
    """Fill omitted optional fields declared by the architecture schema or a nested node.

    Any other payload (including unregistered architectures) is returned
    unchanged so downstream decode_config produces the authoritative
    schema/extension error. decode_config itself stays strict.
    """
    values = dict(payload)
    architectures = values.get("architectures")
    spec = values.get("spec_config")
    if (
        not isinstance(architectures, (list, tuple))
        or len(architectures) != 1
        or type(architectures[0]) is not str
        or not isinstance(spec, Mapping)
    ):
        return values
    try:
        schema = architecture_spec(architectures[0]).schema
    except ValueError:
        return values
    updated_spec = fill_absent_node_defaults(schema, spec)
    if updated_spec != spec:
        values["spec_config"] = updated_spec
    layer_configs = values.get("layer_configs")
    if isinstance(layer_configs, Mapping):
        updated_layers = {
            name: (
                fill_absent_node_defaults(LayerSpec, layer)
                if isinstance(layer, Mapping)
                else layer
            )
            for name, layer in layer_configs.items()
        }
        if updated_layers != layer_configs:
            values["layer_configs"] = updated_layers
    # Components hold nested nodes as well, such as an MoE's experts.
    for field, kind in _GROUPS.items():
        if isinstance(values.get(field), Mapping):
            values[field] = {
                name: fill_absent_component_defaults(kind, node)
                for name, node in values[field].items()
            }
    for field, kind in _COMPONENTS.items():
        if isinstance(values.get(field), Mapping):
            values[field] = fill_absent_component_defaults(kind, values[field])
    return values


def fill_absent_mtp(payload: Mapping) -> dict:
    """Backward-compatible alias for fill_absent_spec_defaults."""
    return fill_absent_spec_defaults(payload)


def parse_draft(payload: Mapping, *, target_config: Mapping | None) -> DraftConfig:
    """Parse a resolved YAML draft mapping, expanding only documented shorthand.

    draft_vocab_size defaults to vocab_size. initializer_range is
    non-structural and defaults to 0.02. Feature layer IDs and mask_token_id
    must be explicit. Only target_logit_transform derives from target_config.
    """
    if not isinstance(payload, Mapping):
        raise ValueError("draft: expected a configuration object")
    values = dict(payload)
    shorthand = {"attention", "mlp", "sublayer_conv"} & values.keys()
    if shorthand:
        named = {*_GROUPS, "layer_configs", "layer_types"} & values.keys()
        if named:
            raise ValueError(
                f"cannot mix shorthand with named definitions: {sorted(named)}"
            )
        missing = {"attention", "mlp", "num_hidden_layers"} - values.keys()
        if missing:
            raise ValueError(f"draft shorthand: missing fields {sorted(missing)}")
        depth = values["num_hidden_layers"]
        positive_int("num_hidden_layers", depth)
        layer = {"attention": "default", "mlp": "default"}
        values["attention_configs"] = {"default": values.pop("attention")}
        values["mlp_configs"] = {"default": values.pop("mlp")}
        values["conv_configs"] = {}
        if "sublayer_conv" in values:
            values["conv_configs"]["default"] = values.pop("sublayer_conv")
            layer["sublayer_conv"] = "default"
        values["layer_configs"] = {"default": layer}
        values["layer_types"] = ["default"] * depth
    values.setdefault("schema_version", SCHEMA_VERSION)
    values.setdefault("model_type", MODEL_TYPE)
    values.setdefault("conv_configs", {})
    # YAML omission means no external MTP conditioning; canonical decode stays strict.
    values = fill_absent_spec_defaults(values)
    # YAML omission means inherit the explicitly supplied model-level RoPE.
    # Canonical decoding remains strict and requires the resolved choice.
    if isinstance(values.get("attention_configs"), Mapping):
        values["attention_configs"] = {
            name: (
                {"rope_parameters": None, **node} if isinstance(node, Mapping) else node
            )
            for name, node in values["attention_configs"].items()
        }
    if "draft_vocab_size" not in values and "vocab_size" in values:
        values["draft_vocab_size"] = values["vocab_size"]
    values.setdefault("initializer_range", 0.02)
    bindings = values.get("target_bindings")
    if (
        target_config is not None
        and isinstance(bindings, (list, tuple))
        and "lm_head" in bindings
        and "target_logit_transform" not in values
    ):
        architectures = values.get("architectures")
        architecture = (
            architectures[0]
            if isinstance(architectures, (list, tuple)) and architectures
            else None
        )
        values["target_logit_transform"] = encode_component(
            "logits", resolve_bound_head(target_config, architecture)
        )
    return decode_config(values, target_config=target_config)
