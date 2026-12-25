"""Export routing, atomic publication and source-bundling boundaries."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from click.testing import CliRunner

from specforge.checkpoint import save_draft
from specforge.checkpoint.draft_dir import write_artifact
from specforge.checkpoint.formats.hf import bundle_code
from specforge.cli import cli
from specforge.export.canonical import read_export
from specforge.modeling import build_draft_model
from specforge.modeling.draft.pretrained import DraftPreTrainedModel
from specforge.training.checkpoint import CheckpointManager
from tests.test_config.draft_fixtures import draft_config
from tests.test_modeling.test_canonical_dspine import model_config as dspine_config
from tests.test_modeling.test_canonical_eagle3 import model_config as eagle_config


class ExportReviewTest(unittest.TestCase):
    def test_export_delegates_to_components_without_materializing_target(self):
        class Component(torch.nn.Module):
            def validate_export_state(self, state):
                torch.testing.assert_close(state["weight"], torch.ones(1))
                raise ValueError("component rejected state")

        config = draft_config()
        model = build_draft_model(config, device="meta")
        model.add_module("custom", Component())
        with self.assertRaisesRegex(ValueError, "component rejected"):
            model.validate_export_state({"custom.weight": torch.ones(1)})

        validate = DraftPreTrainedModel.validate_export_state

        def check_meta(preview, state):
            self.assertTrue(all(p.is_meta for p in preview.parameters()))
            self.assertNotIn("lm_head.weight", state)
            validate(preview, state)

        with TemporaryDirectory() as temp:
            save_draft(build_draft_model(config), temp)
            with patch.object(
                DraftPreTrainedModel, "validate_export_state", check_meta
            ):
                read_export(temp)

    def test_export_rejects_unready_model_and_component_state(self):
        for config, error in (
            (dspine_config(), "transfer_ready"),
            (eagle_config(), "t2d/d2t"),
        ):
            with (
                self.subTest(architecture=config.architecture),
                TemporaryDirectory() as temp,
            ):
                save_draft(build_draft_model(config), temp)
                with self.assertRaisesRegex(ValueError, error):
                    read_export(temp)

    def test_cli_defaults_to_canonical_and_rejects_legacy_options_early(self):
        args = ["export", "--checkpoint", "missing", "--output-dir", "out"]
        with patch("specforge.export.model.export_draft") as export:
            result = CliRunner().invoke(cli, args)
            self.assertEqual(result.exit_code, 0, result.output)
            export.assert_called_once()
            export.reset_mock()
            # options that could only raise are not offered at all
            for removed in (
                ["--embedding-source", "target"],
                ["--vocab-mapping", "mapping.pt"],
                ["--to", "sglang"],
            ):
                result = CliRunner().invoke(cli, args + removed)
                self.assertEqual(result.exit_code, 2, removed)
                self.assertIn("No such option", result.output)
            export.assert_not_called()

    def test_module_entry_points_offer_only_working_options(self):
        from specforge.export import to_hf, to_sglang

        base = ["--checkpoint", "checkpoint", "--output-dir", "out"]
        for module, removed in (
            (to_hf, ["--vocab-mapping", "m.pt"]),
            (to_hf, ["--embedding-source", "target"]),
            (to_hf, ["--embedding-key", "model.embed_tokens.weight"]),
            (to_sglang, ["--copy-target"]),
        ):
            with (
                self.subTest(module=module.__name__, option=removed[0]),
                patch("specforge.export.model.export_draft") as export,
                patch("sys.stderr"),
                self.assertRaises(SystemExit) as stopped,
            ):
                module.main(base + removed)
            self.assertEqual(stopped.exception.code, 2)
            export.assert_not_called()

    def test_sglang_cli_options_and_forwarding(self):
        args = ["export", "--checkpoint", "checkpoint", "--output-dir", "out"]
        with patch("specforge.export.model.export_draft") as export:
            for options, error in (
                (["--copy-target"], "requires native export"),
                (["--converter", "sglang", "--copy-target"], "requires native export"),
                (["--draft-config", "old.json"], "No such option"),
                (["--converter", "sglang", "--to", "hf"], "No such option"),
                (["--to", "hf", "--copy-target"], "No such option"),
            ):
                result = CliRunner().invoke(cli, args + options)
                self.assertEqual(result.exit_code, 2, result.output)
                self.assertIn(error, result.output)
                export.assert_not_called()
            result = CliRunner().invoke(
                cli,
                args
                + [
                    "--converter",
                    "sglang",
                    "--target-model",
                    "target",
                ],
            )
            self.assertEqual(result.exit_code, 0, result.output)
            export.assert_called_once_with(
                "checkpoint",
                "out",
                target_model="target",
                copy_target=False,
                export_mode=None,
                converter="sglang",
            )

    def test_run_root_uses_complete_steps_and_rejects_multiple_runs(self):
        with TemporaryDirectory() as temp:
            manager = CheckpointManager(temp, "run")
            with patch.object(manager, "_point"):
                manager.save({}, 1)
                latest = manager.save({}, 2)
            with patch(
                "specforge.export.canonical.read_draft",
                side_effect=RuntimeError("selected"),
            ) as read:
                with self.assertRaisesRegex(RuntimeError, "selected"):
                    read_export(temp)
                self.assertEqual(read.call_args.args[0], Path(latest))
            other = Path(temp) / "other-step3"
            other.mkdir()
            torch.save({}, other / "training_state.pt")
            with self.assertRaisesRegex(ValueError, "multiple|several"):
                read_export(temp)

    def test_latest_link_does_not_hide_another_complete_run(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            model = build_draft_model(draft_config())
            state = {
                "canonical_draft_config": model.config.to_dict(),
                "draft_state_dict": model.state_dict(),
            }
            rank = {"optimizer": {}, "rng": {}}
            CheckpointManager(temp, "alpha").save(
                dict(state, global_step=2), 2, rank_state=rank
            )
            with patch("os.symlink", side_effect=OSError):
                CheckpointManager(temp, "beta").save(
                    dict(state, global_step=7), 7, rank_state=rank
                )

            for read in (CheckpointManager.read_resume_state, read_export):
                with (
                    self.subTest(read=read.__name__),
                    self.assertRaisesRegex(ValueError, "multiple checkpoint runs"),
                ):
                    read(root)
            for path, step in (("alpha-latest", 2), ("beta-step7", 7)):
                resumed = CheckpointManager.read_resume_state(root / path)
                self.assertEqual(resumed["global_step"], step)

    def test_writer_preserves_shards_and_does_not_publish_on_failure(self):
        from safetensors.torch import load_file

        with TemporaryDirectory() as temp:
            output = Path(temp) / "model"
            state = {name: torch.randn(32, dtype=torch.bfloat16) for name in ("a", "b")}
            write_artifact(output, {}, state, max_shard_size=64)
            index = json.loads((output / "model.safetensors.index.json").read_text())
            for name, shard in index["weight_map"].items():
                torch.testing.assert_close(
                    load_file(output / shard)[name], state[name], rtol=0, atol=0
                )
            with self.assertRaises(FileExistsError):
                write_artifact(output, {}, state)
            failed = Path(temp) / "failed"
            with self.assertRaisesRegex(RuntimeError, "bundling failed"):
                write_artifact(
                    failed, {}, state, write_code=lambda _: self.fail_bundle()
                )
            self.assertFalse(failed.exists())

    @staticmethod
    def fail_bundle():
        raise RuntimeError("bundling failed")

    def test_bundler_rejects_external_modules_and_ambiguous_sources(self):
        cases = [
            (
                "extension.modeling.draft.models.dflash",
                "class Model: pass",
                "only bundles",
            ),
            (
                "specforge.a_b",
                "from specforge import X\nclass Model: pass",
                "explicit module",
            ),
            ("specforge.a_b", "class Other: pass", "not defined"),
            (
                "specforge.a_b",
                "from specforge.a.b import X\nclass Model: pass",
                "collision",
            ),
        ]
        for module, source, error in cases:
            with self.subTest(module=module, error=error), TemporaryDirectory() as temp:
                root = Path(temp)
                (root / "modeling/draft").mkdir(parents=True)
                (root / "modeling/draft/hf_config.py").write_text(
                    "class SpecForgeDraftConfig: pass"
                )
                (root / "a_b.py").write_text(source)
                (root / "a").mkdir()
                (root / "a/b.py").write_text("X = 1")
                output = root / "output"
                output.mkdir()
                cls = SimpleNamespace(__module__=module, __name__="Model")
                with patch(
                    "specforge.checkpoint.formats.hf.__file__",
                    str(root / "checkpoint/formats/hf.py"),
                ):
                    with self.assertRaisesRegex(ValueError, error):
                        bundle_code(output, cls)

    def test_bundler_keeps_optional_imports_out_of_standalone_requirements(self):
        cases = {
            "def f():\n    import flash_attn\nclass Model: pass": "flash_attn",
            "def f():\n    try:\n        import flash_attn\n"
            "    except ImportError:\n        raise\nclass Model: pass": None,
        }
        for source, error in cases.items():
            with self.subTest(error=error), TemporaryDirectory() as temp:
                root = Path(temp)
                (root / "modeling/draft").mkdir(parents=True)
                (root / "modeling/draft/hf_config.py").write_text(
                    "import torch\nclass SpecForgeDraftConfig: pass"
                )
                (root / "model.py").write_text(source)
                output = root / "output"
                output.mkdir()
                cls = SimpleNamespace(__module__="specforge.model", __name__="Model")
                with patch(
                    "specforge.checkpoint.formats.hf.__file__",
                    str(root / "checkpoint/formats/hf.py"),
                ):
                    if error is None:
                        bundle_code(output, cls)
                    else:
                        with self.assertRaisesRegex(ValueError, error):
                            bundle_code(output, cls)
