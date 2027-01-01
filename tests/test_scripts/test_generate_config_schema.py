"""Unit tests for docs/web/scripts/generate_config_schema.py."""

import copy
import importlib.util
import tempfile
import unittest
from collections.abc import Mapping
from pathlib import Path

import yaml

from specforge.config.draft import registry
from specforge.config.draft.codec import encode_config, parse_draft

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "docs" / "web" / "scripts" / "generate_config_schema.py"
PRESETS = sorted(
    (REPO_ROOT / "specforge" / "config" / "draft" / "presets").glob("*.yaml")
)


def _load_generator():
    spec = importlib.util.spec_from_file_location("generate_config_schema", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _field(node, name):
    return next(field for field in node["fields"] if field["name"] == name)


def _get_path(payload, path):
    for key in path:
        payload = payload[key]
    return payload


class GenerateConfigSchemaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gen = _load_generator()
        cls.schema = cls.gen.generate_schema()
        cls.nodes = cls.schema["nodes"]

    def test_all_registered_architectures_and_components_present(self):
        self.assertIn("run.Config", self.nodes)
        self.assertIn("draft.DraftConfig", self.nodes)
        for arch in registry._SPECS:
            self.assertIn(f"draft.arch.{arch}", self.nodes)
        for kind, type_name in registry._SCHEMAS:
            self.assertIn(f"draft.component.{kind}.{type_name}", self.nodes)

    def test_all_node_references_resolve(self):
        for node_id, node in self.nodes.items():
            for field in node["fields"]:
                target = field["targetNode"]
                if target is not None:
                    self.assertIn(
                        target,
                        self.nodes,
                        f"{node_id}.{field['name']} references missing node {target}",
                    )
                for variant in field["variants"]:
                    self.assertIn(
                        variant["nodeId"],
                        self.nodes,
                        f"{node_id}.{field['name']} references missing variant {variant['nodeId']}",
                    )

    def test_readme_descriptions_reach_nested_run_fields(self):
        cases = {
            ("run.ModelConfig", "target_model_path"): "Local target directory",
            ("run.TrainerDeploymentConfig", "nnodes"): "Number of trainer nodes.",
            ("run.ManagedLocalCaptureServerConfig", "port"): "Unique capture HTTP",
            ("run.ManagedLocalMooncakeConfig", "rpc_port"): "Owned Mooncake RPC",
        }
        for (node_id, name), prefix in cases.items():
            with self.subTest(field=f"{node_id}.{name}"):
                description = _field(self.nodes[node_id], name)["description"]
                self.assertTrue(description.startswith(prefix), description)

    def test_comment_markers_do_not_leak_into_descriptions(self):
        for node_id, node in self.nodes.items():
            for field in node["fields"]:
                self.assertFalse(
                    field["description"].startswith((":", "#")),
                    f"{node_id}.{field['name']}: {field['description']!r}",
                )

    def test_summaries_are_own_docstrings(self):
        for node_id, node in self.nodes.items():
            summary = node["summary"]
            self.assertFalse(summary.startswith(f"{node['className']}("), node_id)
            self.assertNotIn("Usage Documentation", summary, node_id)

    def test_readme_key_naming_no_field_fails(self):
        with self.assertRaisesRegex(ValueError, "names no field 'no_such_field'"):
            self.gen._resolve_run_field("model.no_such_field")
        self.assertIsNone(self.gen._resolve_run_field("training.loss.fused"))

    def _documented_keys(self, root):
        """(path, field) for each documented key that ``root`` sets, depth first."""
        found = []

        def visit(node_id, payload, path):
            node = self.nodes[node_id]
            documented = {field["name"] for field in node["fields"]}
            self.assertLessEqual(
                set(payload),
                documented,
                f"{'.'.join(path) or 'draft'}: undocumented keys",
            )
            for field in node["fields"]:
                if field["name"] not in payload:
                    continue
                key_path = (*path, field["name"])
                found.append((key_path, field))
                for child_path, child_id, child in self._children(
                    root, field, payload[field["name"]], key_path
                ):
                    visit(child_id, child, child_path)

        visit(self.schema["roots"]["draft"], root, ())
        return found

    def _children(self, root, field, value, path):
        if value is None:
            return []
        if field["container"] == "map":
            items = [((*path, name), item) for name, item in value.items()]
        elif field["container"] == "list":
            items = [((*path, index), item) for index, item in enumerate(value)]
        else:
            items = [(path, value)]
        children = []
        for item_path, item in items:
            if field["targetNode"] is not None:
                children.append((item_path, field["targetNode"], item))
            elif field["name"] == "spec_config":
                children.append(
                    (item_path, f"draft.arch.{root['architectures'][0]}", item)
                )
            elif isinstance(item, Mapping):
                for variant in field["variants"]:
                    tag = self.nodes[variant["nodeId"]]["fields"][0]
                    if item.get(tag["name"]) == tag["default"]:
                        children.append((item_path, variant["nodeId"], item))
        return children

    def test_draft_required_and_defaults_match_parse_draft(self):
        """Drop each documented key a preset sets; the parser must agree with the docs."""
        self.assertTrue(PRESETS)
        for preset in PRESETS:
            root = yaml.safe_load(preset.read_text(encoding="utf-8"))
            for path, field in self._documented_keys(root):
                if field["name"] == "target_logit_transform":
                    continue  # resolved from a target model config this test lacks
                fixed_default = (
                    not field["required"] and field["derivedDefault"] is None
                )
                if fixed_default and _get_path(root, path) != field["default"]:
                    continue  # other keys may rely on the non-default value
                with self.subTest(preset=preset.name, key=".".join(map(str, path))):
                    payload = copy.deepcopy(root)
                    del _get_path(payload, path[:-1])[path[-1]]
                    try:
                        config = parse_draft(payload, target_config=None)
                    except ValueError as error:
                        self.assertTrue(
                            field["required"], f"documented optional: {error}"
                        )
                        self.assertIn(field["name"], str(error))
                        continue
                    self.assertFalse(
                        field["required"],
                        "documented required, parser accepts omission",
                    )
                    if field["derivedDefault"] is None:
                        self.assertEqual(
                            _get_path(encode_config(config), path), field["default"]
                        )

    def test_checked_in_schema_is_up_to_date_and_check_detects_drift(self):
        self.assertEqual(self.gen.main(["--check"]), 0)
        with tempfile.TemporaryDirectory() as tmp:
            stale = Path(tmp) / "stale.json"
            stale.write_text("{}\n", encoding="utf-8")
            self.assertEqual(self.gen.main(["--check", "--output", str(stale)]), 1)


if __name__ == "__main__":
    unittest.main()
