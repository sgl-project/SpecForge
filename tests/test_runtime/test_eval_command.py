"""``specforge eval`` scores a checkpoint as evaluation during training does."""

import contextlib
import io
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import torch.distributed as dist
import yaml

from specforge.cli import main
from specforge.config import load_config
from specforge.training.evaluation import evaluation_config
from tests.test_runtime.test_canonical_end_to_end import (
    DISTRIBUTED_ENV,
    STEPS,
    checkpoint_dir,
    current_topology,
    drafts,
    write_features,
    write_run,
)


def run_cli(*args):
    """Run one command as a fresh process would, returning (status, stdout, stderr).

    A default process group that another test left up is reused and left up.
    """
    env = {k: v for k, v in os.environ.items() if k not in DISTRIBUTED_ENV}
    stdout, stderr = io.StringIO(), io.StringIO()
    reuse = contextlib.nullcontext()
    if dist.is_initialized():
        reuse = patch.multiple(
            "specforge.distributed",
            init_distributed=lambda **_: current_topology(),
            destroy_distributed=lambda *_, **__: True,
        )
    with (
        reuse,
        patch.dict(os.environ, env, clear=True),
        contextlib.redirect_stdout(stdout),
        contextlib.redirect_stderr(stderr),
    ):
        status = main([str(arg) for arg in args])
    return status, stdout.getvalue(), stderr.getvalue()


class EvalCommandTest(unittest.TestCase):
    def test_metrics_equal_the_training_runs_own_evaluation(self):
        for draft in drafts():
            with (
                self.subTest(architecture=draft.architecture),
                TemporaryDirectory() as temp,
            ):
                root = Path(temp)
                config = write_run(root, draft)
                # Three rows at the default batch size, then a second set.
                for name, rows in (("held", 3), ("other", 2)):
                    write_features(root / name, draft, rows)
                logged = []
                with patch(
                    "specforge.training.assembly._logger",
                    lambda metrics, step: logged.append((step, metrics)),
                ):
                    status, _, _ = run_cli(
                        "train",
                        "--config",
                        config,
                        f"data.eval_hidden_states_path={root / 'held'}",
                        f"training.eval_interval={STEPS}",
                    )
                self.assertEqual(status, 0)
                expected = [
                    {k: v for k, v in metrics.items() if k.startswith("eval/")}
                    for step, metrics in logged
                    if step == STEPS and "eval/avg_loss" in metrics
                ]
                output = root / "reference"
                files = sorted(output.rglob("*"))
                report = root / "report.json"

                status, stdout, _ = run_cli(
                    "eval",
                    "--config",
                    config,
                    "--checkpoint",
                    checkpoint_dir(output, STEPS),
                    "--hidden-states",
                    root / "held",
                    "--hidden-states",
                    root / "other",
                    "--output-json",
                    report,
                )

                self.assertEqual(status, 0)
                written = json.loads(report.read_text())
                self.assertEqual(json.loads(stdout.splitlines()[-1]), written)
                results = written["results"]
                self.assertEqual(
                    list(results), [str(root / "held"), str(root / "other")]
                )
                self.assertEqual([results[str(root / "held")]], expected)
                self.assertNotEqual(*results.values())
                self.assertEqual(sorted(output.rglob("*")), files)

    def test_an_online_config_needs_no_training_source_or_services(self):
        draft = drafts()[0]
        with TemporaryDirectory() as temp:
            root = Path(temp)
            config = write_run(root, draft)
            self.assertEqual(run_cli("train", "--config", config)[0], 0)
            raw = yaml.safe_load(config.read_text())
            features = raw["data"].pop("hidden_states_path")
            raw["data"]["train_data_path"] = "/absent/train.jsonl"
            raw["deployment"] = {
                "mode": "disaggregated",
                "trainer": {"nproc_per_node": 4},
                "disaggregated": {
                    "control_dir": str(root / "control"),
                    "backend": "mooncake",
                    "server_urls": ["http://capture.invalid:30000"],
                    "mooncake_metadata_server": "http://metadata.invalid:35880/metadata",
                    "mooncake_master_server_addr": "master.invalid:35551",
                    "mooncake_protocol": "tcp",
                },
            }
            online = root / "online.yaml"
            online.write_text(yaml.safe_dump(raw))
            checkpoint = str(root / "reference")

            cfg = evaluation_config(load_config(str(online)), checkpoint, [features])
            self.assertEqual((cfg.mode, cfg.training.role), ("offline", "all"))
            args = ("--checkpoint", checkpoint, "--hidden-states", features)
            status, stdout, _ = run_cli("eval", "--config", online, *args)

            self.assertEqual(status, 0)
            self.assertIn(
                "eval/avg_loss",
                json.loads(stdout.splitlines()[-1])["results"][features],
            )

    def test_a_checkpoint_without_a_draft_config_is_refused(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            config = write_run(root, drafts()[0])
            weights = root / "weights"
            weights.mkdir()
            torch.save({}, weights / "pytorch_model.bin")

            status, _, stderr = run_cli(
                "eval",
                "--config",
                config,
                "--checkpoint",
                weights,
                "--hidden-states",
                root / "features",
            )

            self.assertEqual(status, 2)
            self.assertIn("holds weights but no config.json", stderr)


if __name__ == "__main__":
    unittest.main()
