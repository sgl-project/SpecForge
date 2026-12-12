#!/usr/bin/env python3
"""Generate docs/data/config_schema.json from SpecForge's typed config schemas.

Introspects:
- Run configuration Pydantic models rooted at ``specforge.config.schema.Config``.
- Draft configuration dataclasses rooted at ``specforge.config.draft.DraftConfig``,
  including all registered architectures (``registry._SPECS``), component variants
  (``registry._SCHEMAS``), and nested dataclasses.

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
from specforge.config.draft.codec._schema import serialized_fields

DEFAULT_OUTPUT = REPO_ROOT / "docs" / "data" / "config_schema.json"
RUN_README = REPO_ROOT / "examples" / "configs" / "README.md"

_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")


def _strip_md_links(text: str) -> str:
    return _MD_LINK_RE.sub(r"\1", text).strip()


def _relative_source(cls: type) -> str:
    try:
        src = Path(inspect.getsourcefile(cls) or "").resolve()
        return str(src.relative_to(REPO_ROOT))
    except (TypeError, ValueError):
        return ""


def _clean_doc(cls: type) -> str:
    doc = inspect.getdoc(cls) or ""
    if not doc:
        return ""
    first_para = doc.strip().split("\n\n")[0]
    return " ".join(line.strip() for line in first_para.splitlines())


def _clean_comment_text(raw_comment: str) -> str:
    body = raw_comment.lstrip("#").removeprefix(":").strip().replace("``", "`")
    if body.startswith(("noqa", "type:", "fmt:", "pragma:")):
        return ""
    return body


def _extract_class_comments(cls: type) -> dict[str, str]:
    """Extract trailing inline or preceding `#` comments for annotated attributes."""
    try:
        raw_lines, _ = inspect.getsourcelines(cls)
        source = textwrap.dedent("".join(raw_lines))
        lines = source.splitlines(keepends=True)
        tree = ast.parse(source)
    except (OSError, TypeError, SyntaxError):
        return {}

    cls_node = next(
        (
            n
            for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == cls.__name__
        ),
        None,
    )
    if cls_node is None:
        return {}

    token_comments: dict[int, str] = {}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                cleaned = _clean_comment_text(tok.string)
                if cleaned:
                    token_comments[tok.start[0]] = cleaned
    except tokenize.TokenError:
        pass

    comments: dict[str, str] = {}
    for stmt in cls_node.body:
        if not isinstance(stmt, ast.AnnAssign) or not isinstance(stmt.target, ast.Name):
            continue
        field_name = stmt.target.id
        end_lineno = stmt.end_lineno or stmt.lineno
        inline_parts = [
            token_comments[ln]
            for ln in range(stmt.lineno, end_lineno + 1)
            if ln in token_comments
        ]
        if inline_parts:
            comments[field_name] = " ".join(inline_parts)
            continue

        # Otherwise gather contiguous standalone `#` comment lines immediately above.
        above: list[str] = []
        cursor = stmt.lineno - 1
        while cursor >= 1:
            if lines[cursor - 1].strip().startswith("#") and cursor in token_comments:
                above.append(token_comments[cursor])
                cursor -= 1
            else:
                break
        if above:
            comments[field_name] = " ".join(reversed(above))
    return comments


def _extract_source_comments(cls: type) -> dict[str, str]:
    """Extract field comments across `cls` and its base classes (subclass wins)."""
    merged: dict[str, str] = {}
    for base in reversed(cls.__mro__):
        if base is object:
            continue
        merged.update(_extract_class_comments(base))
    return merged


def _parse_run_readme_descriptions() -> dict[str, str]:
    """Parse dotted-path markdown table descriptions from examples/configs/README.md."""
    if not RUN_README.is_file():
        return {}
    text = RUN_README.read_text(encoding="utf-8")
    descriptions: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line.startswith("| `"):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) < 2:
            continue
        raw_keys = [k.strip().strip("`").replace("[]", "") for k in parts[0].split(",")]
        desc = parts[2] if len(parts) >= 3 else parts[1]
        if not desc or desc in ("What to write", "Lifetime and visibility", "Default"):
            continue
        cleaned = _strip_md_links(desc)
        for key in raw_keys:
            if key:
                descriptions.setdefault(key, cleaned)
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
    if origin in (dict, Mapping):
        if len(args) == 2:
            return f"dict[{_format_type(args[0])}, {_format_type(args[1])}]"
        return "dict"
    if isinstance(ann, type):
        return ann.__name__
    return str(ann).replace("typing.", "")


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


class SchemaCollector:
    """Collects Run Config and Draft Config schemas into a flat navigable node graph."""

    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        self._readme_descs = _parse_run_readme_descriptions()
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

    def _visit_pydantic(
        self, cls: type[BaseModel], *, category: str, path_prefix: str = ""
    ) -> str:
        node_id = f"run.{cls.__name__}"
        if node_id in self.nodes:
            return node_id
        # Reserve slot before recursing to avoid cycles.
        self.nodes[node_id] = {}
        comments = _extract_source_comments(cls)
        fields_out: list[dict[str, Any]] = []

        for name, fi in cls.model_fields.items():
            dotted = f"{path_prefix}.{name}" if path_prefix else name
            ann = fi.annotation
            required = fi.is_required()
            default: Any = None
            if not required:
                if fi.default is not PydanticUndefined:
                    default = _json_safe(fi.default)
                elif fi.default_factory is not None:
                    try:
                        default = _json_safe(fi.default_factory())
                    except Exception:
                        default = "<factory>"

            submodels = _find_pydantic_models(ann)
            target_node: str | None = None
            variants: list[dict[str, str]] = []
            if len(submodels) == 1:
                target_node = self._visit_pydantic(
                    submodels[0], category="Run Section", path_prefix=dotted
                )
            elif len(submodels) > 1:
                for sub in submodels:
                    sub_id = self._visit_pydantic(
                        sub, category="Run Section", path_prefix=dotted
                    )
                    variants.append({"label": sub.__name__, "nodeId": sub_id})

            desc = (
                fi.description
                or self._readme_descs.get(dotted, "")
                or comments.get(name, "")
            )
            fields_out.append(
                {
                    "name": name,
                    "type": _format_type(ann),
                    "required": required,
                    "default": default,
                    "choices": _extract_literal_choices(ann),
                    "description": desc,
                    "targetNode": target_node,
                    "variants": variants,
                }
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
        # First register all component schemas and architecture specs.
        for kind, entries in sorted(self._component_kinds.items()):
            type_field = registry.component_type_field(kind)
            for type_name, schema_cls in entries:
                node_id = f"draft.component.{kind}.{type_name}"
                self._visit_draft_dataclass(
                    schema_cls,
                    node_id=node_id,
                    display_name=f"{kind}: {type_name}",
                    category=f"Component · {kind}",
                    discriminator=(type_field, type_name),
                )

        for arch_name, reg in sorted(registry._SPECS.items()):
            node_id = f"draft.arch.{arch_name}"
            self._visit_draft_dataclass(
                reg.schema,
                node_id=node_id,
                display_name=arch_name,
                category="Architecture · spec_config",
                discriminator=None,
            )

        self._visit_draft_dataclass(
            DraftConfig,
            node_id="draft.DraftConfig",
            display_name="Draft Config",
            category="Root",
            discriminator=None,
            is_draft_root=True,
        )

    def _component_variants_for_kind(self, kind: str) -> list[dict[str, str]]:
        return [
            {"label": type_name, "nodeId": f"draft.component.{kind}.{type_name}"}
            for type_name, _ in self._component_kinds.get(kind, [])
        ]

    def _architecture_variants(self) -> list[dict[str, str]]:
        return [
            {"label": arch_name, "nodeId": f"draft.arch.{arch_name}"}
            for arch_name in sorted(registry._SPECS)
        ]

    def _visit_draft_dataclass(
        self,
        cls: type,
        *,
        node_id: str,
        display_name: str,
        category: str,
        discriminator: tuple[str, str] | None,
        is_draft_root: bool = False,
    ) -> str:
        if node_id in self.nodes:
            return node_id
        self.nodes[node_id] = {}

        annotations = get_type_hints(cls)
        comments = _extract_source_comments(cls)
        absent_defaults: dict[str, Any] = {}
        if hasattr(cls, "absent_field_defaults"):
            try:
                absent_defaults = dict(cls.absent_field_defaults())
            except Exception:
                absent_defaults = {}

        fields_out: list[dict[str, Any]] = []
        if discriminator is not None:
            disc_key, disc_val = discriminator
            fields_out.append(
                {
                    "name": disc_key,
                    "type": json.dumps(disc_val),
                    "required": True,
                    "default": disc_val,
                    "choices": [disc_val],
                    "description": f"Component type discriminator ({disc_val}).",
                    "targetNode": None,
                    "variants": [],
                }
            )

        for field in serialized_fields(cls):
            name = field.name
            ann = annotations.get(name, field.type)
            has_default = field.default is not dataclasses.MISSING
            has_factory = field.default_factory is not dataclasses.MISSING
            has_absent = name in absent_defaults
            required = not (has_default or has_factory or has_absent)
            default: Any = None
            if has_default:
                default = _json_safe(field.default)
            elif has_factory:
                default = _json_safe(field.default_factory())
            elif has_absent:
                default = _json_safe(absent_defaults[name])

            target_node: str | None = None
            variants: list[dict[str, str]] = []

            if is_draft_root and name == "spec_config":
                variants = self._architecture_variants()
            elif is_draft_root and name == "attention_configs":
                variants = self._component_variants_for_kind("attention")
            elif is_draft_root and name == "mlp_configs":
                variants = self._component_variants_for_kind("mlp")
            elif is_draft_root and name == "conv_configs":
                variants = self._component_variants_for_kind("conv")
            elif is_draft_root and name == "norm_config":
                variants = self._component_variants_for_kind("norm")
            elif is_draft_root and name == "residual_config":
                variants = self._component_variants_for_kind("residual")
            elif is_draft_root and name == "rope_parameters":
                variants = self._component_variants_for_kind("rope")
            elif is_draft_root and name == "target_logit_transform":
                variants = self._component_variants_for_kind("logits")
            else:
                nested = _find_dataclasses(ann)
                if len(nested) == 1:
                    sub_cls = nested[0]
                    kind = registry.component_kind(sub_cls)
                    if kind is not None:
                        variants = self._component_variants_for_kind(kind)
                    else:
                        sub_id = f"draft.nested.{sub_cls.__name__}"
                        target_node = self._visit_draft_dataclass(
                            sub_cls,
                            node_id=sub_id,
                            display_name=sub_cls.__name__,
                            category="Draft Node",
                            discriminator=None,
                        )
                elif len(nested) > 1:
                    for sub_cls in nested:
                        sub_id = f"draft.nested.{sub_cls.__name__}"
                        self._visit_draft_dataclass(
                            sub_cls,
                            node_id=sub_id,
                            display_name=sub_cls.__name__,
                            category="Draft Node",
                            discriminator=None,
                        )
                        variants.append({"label": sub_cls.__name__, "nodeId": sub_id})

            desc = comments.get(name, "")
            fields_out.append(
                {
                    "name": name,
                    "type": _format_type(ann),
                    "required": required,
                    "default": default,
                    "choices": _extract_literal_choices(ann),
                    "description": desc,
                    "targetNode": target_node,
                    "variants": variants,
                }
            )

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
