"""Strict conversion of typed, nested configuration nodes to JSON values."""

from collections.abc import Mapping
from dataclasses import is_dataclass
from types import UnionType
from typing import Union, get_args, get_origin, get_type_hints

from .._validation import finite_number
from ..registry import component_kind, component_schema, component_type_field
from ._schema import _construct, serialized_fields


def _decode_value(annotation, value, path):
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (Union, UnionType):
        if value is None and type(None) in args:
            return None
        choices = [item for item in args if item is not type(None)]
        if len(choices) != 1:
            raise ValueError(f"{path}: union needs an explicit type discriminator")
        return _decode_value(choices[0], value, path)
    if isinstance(annotation, type) and is_dataclass(annotation):
        kind = component_kind(annotation)
        if kind is not None:
            from .components import decode_component

            node = decode_component(kind, value, path=path)
            if not isinstance(node, annotation):
                raise ValueError(f"{path}: expected {annotation.__name__}")
            return node
        return decode_node(annotation, value, path)
    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{path}: expected an array")
        if len(args) != 2 or args[1] is not Ellipsis:
            raise ValueError(f"{path}: expected a homogeneous tuple schema")
        return tuple(
            _decode_value(args[0], item, f"{path}[{index}]")
            for index, item in enumerate(value)
        )
    if annotation is float:
        if type(value) not in (int, float):
            raise ValueError(f"{path}: expected a number, got {_describe(value)}")
        finite_number(path, value)
        return value
    if annotation in (int, bool, str):
        if type(value) is annotation:
            return value
        raise ValueError(
            f"{path}: expected {annotation.__name__}, got {_describe(value)}"
        )
    raise ValueError(f"{path}: unsupported field annotation {annotation!r}")


def _describe(value) -> str:
    if type(value) in (str, int, float, bool):
        return f"{type(value).__name__} {value!r}"
    return type(value).__name__


def decode_node(schema: type, payload: Mapping, path: str):
    if not isinstance(payload, Mapping):
        raise ValueError(f"{path}: expected a configuration object")
    annotations = get_type_hints(schema)
    names = {field.name for field in serialized_fields(schema)}
    values = {
        name: (
            _decode_value(annotations[name], value, f"{path}.{name}")
            if name in names
            else value
        )
        for name, value in payload.items()
    }
    return _construct(schema, values, path)


def fill_absent_node(schema: type, payload):
    """Fill the fields `schema` and its nested nodes declare absent; decoding stays strict."""
    if not isinstance(payload, Mapping):
        return payload
    annotations = get_type_hints(schema)
    values = {
        name: _fill_absent(annotations.get(name), value)
        for name, value in payload.items()
    }
    return {**getattr(schema, "absent_field_defaults", dict)(), **values}


def fill_absent_component(kind: str, payload):
    """`fill_absent_node` for a component payload, whose type field names its schema."""
    try:
        schema = component_schema(kind, payload[component_type_field(kind)])
    except (KeyError, TypeError, ValueError):
        return payload  # decoding reports the malformed component
    return fill_absent_node(schema, payload)


def _fill_absent(annotation, value):
    choices = [item for item in get_args(annotation) if item is not type(None)]
    if get_origin(annotation) in (Union, UnionType) and len(choices) == 1:
        annotation = choices[0]
    if not (isinstance(annotation, type) and is_dataclass(annotation)):
        return value
    kind = component_kind(annotation)
    if kind is None:
        return fill_absent_node(annotation, value)
    return fill_absent_component(kind, value)


def encode_node(value):
    if is_dataclass(value) and not isinstance(value, type):
        kind = component_kind(type(value))
        if kind is not None:
            from .components import encode_component

            return encode_component(kind, value)
        return {
            field.name: encode_node(getattr(value, field.name))
            for field in serialized_fields(value)
        }
    if isinstance(value, tuple):
        return [encode_node(item) for item in value]
    if type(value) is float:
        finite_number("node value", value)
    if value is None or type(value) in (bool, int, float, str):
        return value
    raise ValueError(f"unsupported node value {type(value).__name__}")
