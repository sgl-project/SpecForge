"""Unit tests for docs/web/scripts/generate_config_schema.py."""

import dataclasses
import importlib.util
import tempfile
import unittest
from pathlib import Path

from pydantic import BaseModel

import specforge.config.schema as run_schema
from docs.web.scripts.field_descriptions import FIELD_DESCRIPTIONS
from specforge.config.draft import DraftConfig, registry

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "docs" / "web" / "scripts" / "generate_config_schema.py"


def _load_generator():
    spec = importlib.util.spec_from_file_location("generate_config_schema", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _all_live_schema_classes() -> dict[str, set[str]]:
    """Map every live config/draft class name (including bases) to its field names."""
    classes: set[type] = {DraftConfig}
    for name in dir(run_schema):
        obj = getattr(run_schema, name)
        if isinstance(obj, type) and issubclass(obj, BaseModel):
            classes.add(obj)
    for reg in registry._SPECS.values():
        classes.add(reg.schema)
    for schema_cls in registry._SCHEMAS.values():
        classes.add(schema_cls)

    from typing import get_type_hints

    # Walk nested dataclasses reachable from DraftConfig, architectures, and components.
    queue = [cls for cls in classes if dataclasses.is_dataclass(cls)]
    while queue:
        cls = queue.pop()
        hints = get_type_hints(cls)
        for field in dataclasses.fields(cls):
            for sub in registry._dataclasses_in(hints.get(field.name, field.type)):
                if sub not in classes:
                    classes.add(sub)
                    queue.append(sub)

    expanded: set[type] = set()
    for cls in classes:
        for base in cls.__mro__:
            if base is not object:
                expanded.add(base)

    by_name: dict[str, set[str]] = {}
    for cls in expanded:
        names: set[str] = set()
        if isinstance(cls, type) and issubclass(cls, BaseModel):
            names.update(cls.model_fields.keys())
        elif dataclasses.is_dataclass(cls):
            names.update(f.name for f in dataclasses.fields(cls))
        if names:
            by_name.setdefault(cls.__name__, set()).update(names)
    return by_name


class GenerateConfigSchemaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gen = _load_generator()
        cls.schema = cls.gen.generate_schema()

    def test_all_registered_architectures_and_components_present(self):
        nodes = self.schema["nodes"]
        self.assertIn("run.Config", nodes)
        self.assertIn("draft.DraftConfig", nodes)
        for arch in registry._SPECS:
            self.assertIn(f"draft.arch.{arch}", nodes)
        for kind, type_name in registry._SCHEMAS:
            self.assertIn(f"draft.component.{kind}.{type_name}", nodes)

    def test_all_node_references_resolve(self):
        nodes = self.schema["nodes"]
        for node_id, node in nodes.items():
            for field in node["fields"]:
                target = field["targetNode"]
                if target is not None:
                    self.assertIn(
                        target,
                        nodes,
                        f"{node_id}.{field['name']} references missing node {target}",
                    )
                for variant in field["variants"]:
                    self.assertIn(
                        variant["nodeId"],
                        nodes,
                        f"{node_id}.{field['name']} references missing variant {variant['nodeId']}",
                    )

    def test_every_field_has_non_empty_description(self):
        missing = [
            f"{node_id}.{field['name']}"
            for node_id, node in self.schema["nodes"].items()
            for field in node["fields"]
            if not field["description"].strip()
        ]
        self.assertEqual(
            missing,
            [],
            f"Config Explorer fields missing descriptions: {missing}",
        )

    def test_fallback_field_descriptions_have_no_stale_entries(self):
        live = _all_live_schema_classes()
        stale: list[str] = []
        for cls_name, table in FIELD_DESCRIPTIONS.items():
            if cls_name not in live:
                stale.append(cls_name)
                continue
            for field_name in table:
                if field_name not in live[cls_name]:
                    stale.append(f"{cls_name}.{field_name}")
        self.assertEqual(
            stale,
            [],
            f"Stale entries in FIELD_DESCRIPTIONS: {stale}",
        )

    def test_checked_in_schema_is_up_to_date_and_check_detects_drift(self):
        self.assertEqual(self.gen.main(["--check"]), 0)
        with tempfile.TemporaryDirectory() as tmp:
            stale = Path(tmp) / "stale.json"
            stale.write_text("{}\n", encoding="utf-8")
            self.assertEqual(self.gen.main(["--check", "--output", str(stale)]), 1)


if __name__ == "__main__":
    unittest.main()
