"""Unit tests for docs/web/scripts/generate_config_schema.py."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

from specforge.config.draft import registry

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "docs" / "web" / "scripts" / "generate_config_schema.py"


def _load_generator():
    spec = importlib.util.spec_from_file_location("generate_config_schema", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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

    def test_extract_class_comments_supports_inline_multiline_and_above(self):
        class Sample:
            alpha: float  # Inline trailing comment.
            beta: list[str] = []  # Multiline trailing comment after black wrapping.
            # Preceding comment line one
            # and line two.
            gamma: int = 1
            delta: str = "#not-a-comment"  # Real trailing comment after hash literal.

        extracted = self.gen._extract_class_comments(Sample)
        self.assertEqual(extracted["alpha"], "Inline trailing comment.")
        self.assertEqual(
            extracted["beta"],
            "Multiline trailing comment after black wrapping.",
        )
        self.assertEqual(
            extracted["gamma"],
            "Preceding comment line one and line two.",
        )
        self.assertEqual(
            extracted["delta"],
            "Real trailing comment after hash literal.",
        )

    def test_checked_in_schema_is_up_to_date_and_check_detects_drift(self):
        self.assertEqual(self.gen.main(["--check"]), 0)
        with tempfile.TemporaryDirectory() as tmp:
            stale = Path(tmp) / "stale.json"
            stale.write_text("{}\n", encoding="utf-8")
            self.assertEqual(self.gen.main(["--check", "--output", str(stale)]), 1)


if __name__ == "__main__":
    unittest.main()
