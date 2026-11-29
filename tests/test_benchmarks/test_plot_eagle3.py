import json
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmarks.plot_eagle3 import main, metric_rows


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
