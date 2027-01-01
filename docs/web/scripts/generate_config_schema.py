#!/usr/bin/env python3
"""Generate docs/data/config_schema.json from SpecForge's typed config schemas.

Introspects:
- Run configuration Pydantic models rooted at ``specforge.config.schema.Config``.
- Draft configuration dataclasses rooted at ``specforge.config.draft.DraftConfig``,
  including all registered architectures (``registry._SPECS``), component variants
  (``registry._SCHEMAS``), and nested dataclasses. The Draft Config root lists
  the keys of a draft YAML file as ``codec.parse_draft`` reads them.

Usage:
    python docs/web/scripts/generate_config_schema.py          # write JSON
    python docs/web/scripts/generate_config_schema.py --check  # verify up-to-date
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import inspect
import io
import json
import re
import sys
import textwrap
import tokenize
from collections.abc import Mapping
from pathlib import Path
from types import UnionType
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pydantic import BaseModel
from pydantic_core import PydanticUndefined

import specforge.config.schema as run_schema
from specforge.config.draft import DraftConfig, registry
from specforge.config.draft.architecture import ArchitectureSpec
from specforge.config.draft.codec import v1 as draft_codec
from specforge.config.draft.codec._schema import serialized_fields

DEFAULT_OUTPUT = REPO_ROOT / "docs" / "data" / "config_schema.json"
RUN_README = REPO_ROOT / "examples" / "configs" / "README.md"


def _relative_source(cls: type) -> str:
    try:
        src = Path(inspect.getsourcefile(cls) or "").resolve()
        return str(src.relative_to(REPO_ROOT))
    except (TypeError, ValueError):
        return ""


def _clean_doc(cls: type) -> str:
    """First paragraph of the class's own docstring, never one inherited or generated."""
    doc = cls.__dict__.get("__doc__") or ""
    if dataclasses.is_dataclass(cls) and doc.startswith(f"{cls.__name__}("):
        return ""  # @dataclass writes the signature where the docstring is missing
    doc = inspect.cleandoc(doc)
    if not doc:
        return ""
    first_para = doc.split("\n\n")[0]
    return " ".join(line.strip() for line in first_para.splitlines())


def _comment_text(token: str) -> str:
    """``#: text`` (Sphinx attribute doc) and ``# text`` both read as ``text``."""
    return re.sub(r"^#:?", "", token).strip()


def _own_field_comments(cls: type) -> dict[str, str]:
    """Comments on the annotated attributes declared in ``cls``'s own body.

    An inline comment on the attribute's first line wins over a block of
    comment lines directly above it.
    """
    source = textwrap.dedent("".join(inspect.getsourcelines(cls)[0]))
    lines = source.splitlines()
    comment_by_line = {
        token.start[0]: token.string
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT
    }
    cls_node = ast.parse(source).body[0]
    comments: dict[str, str] = {}
    for stmt in cls_node.body:
        if not isinstance(stmt, ast.AnnAssign) or not isinstance(stmt.target, ast.Name):
            continue
        inline = _comment_text(comment_by_line.get(stmt.lineno, ""))
        if inline and not inline.startswith(("noqa", "type:", "pragma")):
            comments[stmt.target.id] = inline
            continue
        above: list[str] = []
        line_no = stmt.lineno - 1
        while line_no in comment_by_line and lines[line_no - 1].lstrip().startswith(
            "#"
        ):
            above.append(_comment_text(comment_by_line[line_no]))
            line_no -= 1
        if above:
            comments[stmt.target.id] = " ".join(reversed(above))
    return comments


def _field_comments(cls: type) -> dict[str, str]:
    """Field comments of ``cls`` and its SpecForge bases; a subclass's own win."""
    comments: dict[str, str] = {}
    for klass in reversed(cls.__mro__):
        if klass.__module__.split(".")[0] == "specforge":
            comments.update(_own_field_comments(klass))
    return comments


def _find_pydantic_models(ann: Any) -> list[type[BaseModel]]:
    if isinstance(ann, type) and issubclass(ann, BaseModel):
        return [ann]
    origin = get_origin(ann)
    if origin is not None:
        found: list[type[BaseModel]] = []
        for arg in get_args(ann):
            for cls in _find_pydantic_models(arg):
                if cls not in found:
                    found.append(cls)
        return found
    return []


def _find_dataclasses(ann: Any) -> list[type]:
    if isinstance(ann, type) and dataclasses.is_dataclass(ann):
        return [ann]
    origin = get_origin(ann)
    if origin is not None:
        found: list[type] = []
        for arg in get_args(ann):
            for cls in _find_dataclasses(arg):
                if cls not in found:
                    found.append(cls)
        return found
    return []


def _resolve_run_field(path: str) -> tuple[str, str] | None:
    """Owning model and field of a README key such as ``deployment.trainer.nnodes``.

    Returns None for a key inside a free-form mapping (``training.loss.fused``),
    and raises for a key that names no field: the README is out of date.
    """
    cls = run_schema.Config
    *parents, leaf = path.replace("[]", "").split(".")
    for name in parents:
        if name not in cls.model_fields:
            raise ValueError(f"{RUN_README}: {path!r} names no field {name!r}")
        models = _find_pydantic_models(cls.model_fields[name].annotation)
        if not models:
            return None
        (cls,) = models
    if leaf not in cls.model_fields:
        raise ValueError(f"{RUN_README}: {path!r} names no field {leaf!r}")
    return cls.__name__, leaf


def _run_readme_descriptions() -> dict[tuple[str, str], str]:
    """Descriptions from the README's ``| Field | Default | What to write |`` tables."""
    descriptions: dict[tuple[str, str], str] = {}
    for line in RUN_README.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| `"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) != 3:
            continue
        owner = _resolve_run_field(cells[0].strip("`"))
        if owner is not None:
            descriptions[owner] = cells[2]
    return descriptions


def _format_type(ann: Any) -> str:
    if ann is type(None):
        return "null"
    if ann is Any:
        return "any"
    origin = get_origin(ann)
    args = get_args(ann)
    if origin in (Union, UnionType):
        parts = [_format_type(a) for a in args]
        # Put null last for readability.
        non_null = [p for p in parts if p != "null"]
        if len(non_null) < len(parts):
            non_null.append("null")
        return " | ".join(non_null)
    if origin is Literal:
        return " | ".join(json.dumps(a) for a in args)
    if origin in (list, tuple, set, frozenset):
        if origin is tuple and len(args) == 2 and args[1] is Ellipsis:
            return f"list[{_format_type(args[0])}]"
        if args:
            return f"{origin.__name__}[{', '.join(_format_type(a) for a in args)}]"
        return origin.__name__
    if isinstance(origin, type) and issubclass(origin, Mapping):
        if len(args) == 2:
            return f"dict[{_format_type(args[0])}, {_format_type(args[1])}]"
        if len(args) == 1:  # FrozenMap[T]: a name table keyed by str
            return f"dict[str, {_format_type(args[0])}]"
        return "dict"
    if isinstance(ann, type):
        return ann.__name__
    return str(ann).replace("typing.", "")


def _node_container(ann: Any) -> str | None:
    """How YAML holds a field's nested nodes: a list, a name -> node map, or one node."""
    origin = get_origin(ann)
    if origin in (Union, UnionType):
        non_null = [a for a in get_args(ann) if a is not type(None)]
        return _node_container(non_null[0]) if len(non_null) == 1 else None
    if origin in (list, tuple, set, frozenset):
        return "list"
    if isinstance(origin, type) and issubclass(origin, Mapping):
        return "map"
    return None


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _json_safe(dataclasses.asdict(value))
    if isinstance(value, BaseModel):
        return _json_safe(value.model_dump())
    return repr(value)


def _extract_literal_choices(ann: Any) -> list[Any]:
    origin = get_origin(ann)
    args = get_args(ann)
    if origin is Literal:
        return [_json_safe(a) for a in args]
    if origin in (Union, UnionType):
        choices: list[Any] = []
        for a in args:
            choices.extend(_extract_literal_choices(a))
        return choices
    return []


def _field_entry(
    name: str,
    type_text: str,
    *,
    required: bool,
    default: Any = None,
    choices: list[Any] | None = None,
    description: str = "",
    target_node: str | None = None,
    variants: list[dict[str, str]] | None = None,
    container: str | None = None,
    derived_default: str | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "type": type_text,
        "required": required,
        "default": default,
        # What an omitted key resolves to when that is not a fixed value.
        "derivedDefault": derived_default,
        "choices": choices or [],
        "description": description,
        "targetNode": target_node,
        "variants": variants or [],
        # "list" or "map" when the YAML value holds several targetNode/variant nodes.
        "container": container if (target_node or variants) else None,
    }


class SchemaCollector:
    """Collects Run Config and Draft Config schemas into a flat navigable node graph."""

    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        self._readme_descs = _run_readme_descriptions()
        self._component_kinds: dict[str, list[tuple[str, type]]] = {}
        for (kind, type_name), schema_cls in sorted(registry._SCHEMAS.items()):
            self._component_kinds.setdefault(kind, []).append((type_name, schema_cls))

    def collect_all(self) -> dict[str, Any]:
        self._visit_pydantic(run_schema.Config, category="Root")
        self._collect_draft()
        return {
            "version": 1,
            "roots": {
                "run": "run.Config",
                "draft": "draft.DraftConfig",
            },
            "nodes": dict(sorted(self.nodes.items())),
        }

    # --- Run Config (Pydantic) ---

    def _visit_pydantic(self, cls: type[BaseModel], *, category: str) -> str:
        node_id = f"run.{cls.__name__}"
        if node_id in self.nodes:
            return node_id
        # Reserve slot before recursing to avoid cycles.
        self.nodes[node_id] = {}
        comments = _field_comments(cls)
        fields_out: list[dict[str, Any]] = []

        for name, fi in cls.model_fields.items():
            ann = fi.annotation
            required = fi.is_required()
            default: Any = None
            if not required:
                if fi.default is not PydanticUndefined:
                    default = _json_safe(fi.default)
                else:
                    default = _json_safe(fi.default_factory())

            submodels = _find_pydantic_models(ann)
            target_node: str | None = None
            variants: list[dict[str, str]] = []
            if len(submodels) == 1:
                target_node = self._visit_pydantic(submodels[0], category="Run Section")
            elif len(submodels) > 1:
                for sub in submodels:
                    sub_id = self._visit_pydantic(sub, category="Run Section")
                    variants.append({"label": sub.__name__, "nodeId": sub_id})

            fields_out.append(
                _field_entry(
                    name,
                    _format_type(ann),
                    required=required,
                    default=default,
                    choices=_extract_literal_choices(ann),
                    description=(
                        fi.description
                        or self._readme_descs.get((cls.__name__, name), "")
                        or comments.get(name, "")
                    ),
                    target_node=target_node,
                    variants=variants,
                    container=_node_container(ann),
                )
            )

        self.nodes[node_id] = {
            "id": node_id,
            "scope": "run",
            "name": "Run Config" if cls is run_schema.Config else cls.__name__,
            "className": cls.__name__,
            "category": category,
            "summary": _clean_doc(cls),
            "sourcePath": _relative_source(cls),
            "fields": fields_out,
        }
        return node_id

    # --- Draft Config (Dataclasses + Registry) ---

    def _collect_draft(self) -> None:
        for kind, entries in sorted(self._component_kinds.items()):
            type_field = registry.component_type_field(kind)
            for type_name, schema_cls in entries:
                self._add_draft_node(
                    schema_cls,
                    node_id=f"draft.component.{kind}.{type_name}",
                    display_name=f"{kind}: {type_name}",
                    category=f"Component · {kind}",
                    discriminator=(type_field, type_name),
                )
        # parse_draft reads an omitted attention rope_parameters as null: the
        # layer inherits the model-level RoPE.
        for type_name, _ in self._component_kinds["attention"]:
            node = self.nodes[f"draft.component.attention.{type_name}"]
            for field in node["fields"]:
                if field["name"] == "rope_parameters":
                    field.update({"required": False, "default": None})

        for arch_name, reg in sorted(registry._SPECS.items()):
            self._add_draft_node(
                reg.schema,
                node_id=f"draft.arch.{arch_name}",
                display_name=arch_name,
                category="Architecture · spec_config",
            )

        self.nodes["draft.DraftConfig"] = {
            "id": "draft.DraftConfig",
            "scope": "draft",
            "name": "Draft Config",
            "className": DraftConfig.__name__,
            "category": "Root",
            "summary": _clean_doc(DraftConfig),
            "sourcePath": _relative_source(DraftConfig),
            "fields": self._draft_yaml_root_fields(),
        }

    def _draft_yaml_root_fields(self) -> list[dict[str, Any]]:
        """Top-level keys of a draft YAML file, in ``codec.encode_config`` order.

        ``codec.parse_draft`` reads an envelope (``schema_version``,
        ``model_type``, ``architectures``, ``extensions``) in place of
        ``DraftConfig.architecture``, accepts an optional ``num_hidden_layers``,
        and fills some DraftConfig fields that a file omits. The test of this
        script checks every required/default below against the parser.
        """
        by_name = {field["name"]: field for field in self._draft_fields(DraftConfig)}
        del by_name["architecture"]
        by_name["conv_configs"].update({"required": False, "default": {}})
        by_name["initializer_range"].update({"required": False, "default": 0.02})
        by_name["draft_vocab_size"].update(
            {
                "required": False,
                "derivedDefault": "vocab_size",
                "description": "Omitted: equals vocab_size.",
            }
        )
        by_name["spec_config"][
            "description"
        ] = "Settings of the architecture named in architectures."
        by_name["target_logit_transform"].update(
            {
                "required": False,
                "derivedDefault": "target model config",
                "description": (
                    "Allowed only when target_bindings has lm_head; omitted, it is "
                    "resolved from the target model's config."
                ),
            }
        )
        envelope = [
            _field_entry(
                "schema_version",
                "int",
                required=False,
                default=draft_codec.SCHEMA_VERSION,
                choices=[draft_codec.SCHEMA_VERSION],
                description="Canonical draft format version.",
            ),
            _field_entry(
                "model_type",
                json.dumps(draft_codec.MODEL_TYPE),
                required=False,
                default=draft_codec.MODEL_TYPE,
                choices=[draft_codec.MODEL_TYPE],
                description="Marks the file as a canonical SpecForge draft.",
            ),
            _field_entry(
                "architectures",
                "list[str]",
                required=True,
                description=(
                    "Exactly one registered architecture name; it selects the "
                    "spec_config schema."
                ),
                variants=self._architecture_variants(),
            ),
            _field_entry(
                "extensions",
                "list[str]",
                required=False,
                default=[],
                description=(
                    "Sorted packages outside specforge that define node types "
                    "this configuration uses."
                ),
            ),
        ]
        num_hidden_layers = _field_entry(
            "num_hidden_layers",
            "int",
            required=False,
            derived_default="len(layer_types)",
            description="Optional depth check; must equal the length of layer_types.",
        )
        fields_out = envelope
        for name, field in by_name.items():
            fields_out.append(field)
            if name == "layer_types":
                fields_out.append(num_hidden_layers)
        return fields_out

    def _component_variants_for_kind(self, kind: str) -> list[dict[str, str]]:
        return [
            {"label": type_name, "nodeId": f"draft.component.{kind}.{type_name}"}
            for type_name, _ in self._component_kinds[kind]
        ]

    def _architecture_variants(self) -> list[dict[str, str]]:
        return [
            {"label": arch_name, "nodeId": f"draft.arch.{arch_name}"}
            for arch_name in sorted(registry._SPECS)
        ]

    def _add_draft_node(
        self,
        cls: type,
        *,
        node_id: str,
        display_name: str,
        category: str,
        discriminator: tuple[str, str] | None = None,
    ) -> str:
        if node_id in self.nodes:
            return node_id
        self.nodes[node_id] = {}
        fields_out: list[dict[str, Any]] = []
        if discriminator is not None:
            disc_key, disc_val = discriminator
            fields_out.append(
                _field_entry(
                    disc_key,
                    json.dumps(disc_val),
                    required=True,
                    default=disc_val,
                    choices=[disc_val],
                    description=f"Component type discriminator ({disc_val}).",
                )
            )
        fields_out.extend(self._draft_fields(cls))
        self.nodes[node_id] = {
            "id": node_id,
            "scope": "draft",
            "name": display_name,
            "className": cls.__name__,
            "category": category,
            "summary": _clean_doc(cls),
            "sourcePath": _relative_source(cls),
            "fields": fields_out,
        }
        return node_id

    def _add_nested_draft_node(self, cls: type) -> str:
        return self._add_draft_node(
            cls,
            node_id=f"draft.nested.{cls.__name__}",
            display_name=cls.__name__,
            category="Draft Node",
        )

    def _draft_fields(self, cls: type) -> list[dict[str, Any]]:
        annotations = get_type_hints(cls)
        comments = _field_comments(cls)
        defaults_fn = getattr(cls, "absent_field_defaults", None)
        absent_defaults = dict(defaults_fn()) if defaults_fn is not None else {}

        fields_out: list[dict[str, Any]] = []
        for field in serialized_fields(cls):
            name = field.name
            ann = annotations[name]
            has_default = field.default is not dataclasses.MISSING
            has_factory = field.default_factory is not dataclasses.MISSING
            has_absent = name in absent_defaults
            default: Any = None
            if has_default:
                default = _json_safe(field.default)
            elif has_factory:
                default = _json_safe(field.default_factory())
            elif has_absent:
                default = _json_safe(absent_defaults[name])

            target_node: str | None = None
            variants: list[dict[str, str]] = []
            nested = _find_dataclasses(ann)
            if len(nested) == 1:
                (sub_cls,) = nested
                kind = registry.component_kind(sub_cls)
                if issubclass(sub_cls, ArchitectureSpec):
                    variants = self._architecture_variants()
                elif kind is not None:
                    variants = self._component_variants_for_kind(kind)
                else:
                    target_node = self._add_nested_draft_node(sub_cls)
            else:
                variants = [
                    {"label": sub.__name__, "nodeId": self._add_nested_draft_node(sub)}
                    for sub in nested
                ]

            fields_out.append(
                _field_entry(
                    name,
                    _format_type(ann),
                    required=not (has_default or has_factory or has_absent),
                    default=default,
                    choices=_extract_literal_choices(ann),
                    description=comments.get(name, ""),
                    target_node=target_node,
                    variants=variants,
                    container=_node_container(ann),
                )
            )
        return fields_out


def generate_schema() -> dict[str, Any]:
    return SchemaCollector().collect_all()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate docs/data/config_schema.json from SpecForge config schemas."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination JSON path (default: docs/data/config_schema.json).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if the existing JSON file is missing or out of date.",
    )
    args = parser.parse_args(argv)

    rendered = json.dumps(generate_schema(), indent=2, ensure_ascii=False) + "\n"
    if args.check:
        if not args.output.is_file():
            print(f"Missing generated schema: {args.output}", file=sys.stderr)
            return 1
        current = args.output.read_text(encoding="utf-8")
        if current != rendered:
            print(
                f"{args.output} is out of date. Run:\n"
                "  python docs/web/scripts/generate_config_schema.py",
                file=sys.stderr,
            )
            return 1
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8")
    print(f"Wrote {args.output} ({len(rendered)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
