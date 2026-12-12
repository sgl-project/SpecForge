import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from specforge.benchmarks.plot import main, metric_rows
from specforge.benchmarks.report import BenchmarkReport, RunRecord, TaskMetrics


class Eagle3PlotTest(unittest.TestCase):
    def setUp(self):
        configs = [
            (0, 0, 0, [None]),
            (3, 1, 4, [0.0, 0.5]),
            (None, None, None, [0.0]),
        ]
        self.result = {
            "model": "draft",
            "gsm8k": [
                {
                    "batch_size": 2,
                    "steps": steps,
                    "topk": topk,
                    "num_draft_tokens": tokens,
                    "num_samples": None,
                    "metrics": [
                        {"accuracy": score, "output_throughput": 10} for score in scores
                    ],
                }
                for steps, topk, tokens, scores in configs
            ],
        }

    def test_distinguishes_target_only_and_existing_server(self):
        rows = metric_rows(self.result, "gsm8k", "output_throughput")
        self.assertEqual(rows[0], ("Target only, batch 2", 10))
        self.assertEqual(rows[-1], ("Existing server, batch 2", 10))

    def test_distinguishes_saved_subsets_and_keeps_legacy_labels(self):
        config = self.result["gsm8k"][0]
        dataset = {
            "mtbench": [
                dict(config, subset=["math"], metrics=[{"latency": 3}]),
                dict(config, subset=["coding", "writing"], metrics=[{"latency": 5}]),
                dict(config, metrics=[{"latency": 7}]),
            ]
        }
        self.assertEqual(
            metric_rows(dataset, "mtbench", "latency"),
            [
                ("Target only, batch 2, subset: math", 3),
                ("Target only, batch 2, subset: coding, writing", 5),
                ("Target only, batch 2", 7),
            ],
        )

    def test_averages_repeated_runs_and_keeps_zero_accuracy(self):
        self.assertEqual(
            metric_rows(self.result, "gsm8k", "accuracy"),
            [
                ("3 steps, top-k 1, 4 draft tokens, batch 2", 0.25),
                ("Existing server, batch 2", 0.0),
            ],
        )

    def test_missing_dataset_or_metric(self):
        with self.assertRaisesRegex(ValueError, "no benchmark named 'mtbench'"):
            metric_rows(self.result, "mtbench", "accuracy")
        self.assertEqual(metric_rows(self.result, "gsm8k", "latency"), [])

    @unittest.skipUnless(find_spec("matplotlib"), "plotting requires matplotlib")
    def test_plot_includes_scored_file_when_other_file_has_no_scores(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            scored = root / "scored.jsonl"
            unscored = root / "unscored.jsonl"
            plot = root / "scores.png"
            scored.write_text(json.dumps(self.result))
            unscored.write_text(json.dumps({"gsm8k": self.result["gsm8k"][:1]}))
            argv = [
                "plot_eagle3",
                scored,
                unscored,
                "--dataset",
                "gsm8k",
                "--metric",
                "accuracy",
                "--output",
                plot,
            ]
            with patch("sys.argv", list(map(str, argv))):
                main()
            self.assertTrue(plot.read_bytes().startswith(b"\x89PNG"))

    @staticmethod
    def current_report():
        task = {"name": "mmlu", "subset": ["abstract_algebra"], "num_samples": 3}
        return BenchmarkReport(
            model="target",
            draft_model="draft",
            sampling={},
            concurrency=2,
            runs=[
                RunRecord(None, task, TaskMetrics(3, 3, 16, 2.0, 8.0, accuracy=0.0)),
                RunRecord(
                    {"label": "spec", "batch_size": 4},
                    task,
                    TaskMetrics(
                        3,
                        3,
                        32,
                        2.0,
                        16.0,
                        accept_length_macro=3.0,
                        accept_length_micro=2.5,
                    ),
                ),
            ],
        )

    def test_current_report_metrics(self):
        data = self.current_report().to_dict()
        self.assertEqual(
            metric_rows(data, "mmlu", "output_throughput"),
            [
                (
                    "Existing server, concurrency 2, 3 prompts requested, subset: abstract_algebra",
                    8,
                ),
                (
                    "spec, concurrency 4, 3 prompts requested, subset: abstract_algebra",
                    16,
                ),
            ],
        )
        for metric, values in [
            ("accuracy", [0.0]),
            ("latency", [2, 2]),
            ("accept_length_macro", [3.0]),
            ("accept_length_micro", [2.5]),
            ("accept_length", []),
        ]:
            with self.subTest(metric=metric):
                self.assertEqual(
                    [v for _, v in metric_rows(data, "mmlu", metric)], values
                )
        with self.assertRaisesRegex(ValueError, "no benchmark named"):
            metric_rows(data, "other", "accuracy")

    @unittest.skipUnless(find_spec("matplotlib"), "plotting requires matplotlib")
    def test_long_model_path_fits_exported_figure(self):
        from matplotlib import rc_context
        from matplotlib.textpath import TextPath
        from PIL import Image

        model = (
            "/cache/hub/models--org--"
            + "long-model-name-" * 7
            + "/snapshots/"
            + "a" * 40
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "results.json"
            path.write_text(json.dumps({**self.result, "model": model}))
            output = Path(directory) / "plot.png"
            args = ["plot", str(path), "--dataset", "gsm8k", "--output", str(output)]
            settings = {"savefig.dpi": 100, "axes.titlesize": 12}
            with rc_context(settings), patch("sys.argv", args):
                main()
                title = TextPath((0, 0), model, size=12)
                title_width = title.get_extents().width * 100 / 72
            with Image.open(output) as image:
                self.assertGreaterEqual(image.width, title_width)

    @unittest.skipUnless(find_spec("matplotlib"), "plotting requires matplotlib")
    def test_render_mixed_reports(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            current = self.current_report().write(directory, "new")
            legacy = root / "old.jsonl"
            legacy.write_text(json.dumps({"mmlu": self.result["gsm8k"]}))
            output = root / "comparison.svg"
            with patch(
                "sys.argv",
                [
                    "plot",
                    current,
                    str(legacy),
                    "--dataset",
                    "mmlu",
                    "--output",
                    str(output),
                ],
            ):
                main()
            svg = output.read_text()
            self.assertIn("Existing server, concurrency 2", svg)
            self.assertIn("Target only, batch 2", svg)
