import json
import sys
import unittest
from contextlib import chdir
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.benchmarker.mtbench import MTBenchBenchmarker


class MTBenchSubsetTest(unittest.TestCase):
    def setUp(self):
        tmpdir = self.enterContext(TemporaryDirectory())
        self.enterContext(chdir(tmpdir))
        rows = [
            {"category": category, "turns": [f"{category} Q{i}", f"follow-up {i}"]}
            for i, category in enumerate(["writing", "math", "coding", "math"])
        ]
        Path("mtbench.jsonl").write_text("\n".join(map(json.dumps, rows)))

    def test_filter_precedes_sample_limit_and_keeps_both_turns(self):
        questions, labels = MTBenchBenchmarker(2, ["coding", "math"]).load_data()
        self.assertEqual(
            questions,
            [
                {"question_1": "math Q1", "question_2": "follow-up 1"},
                {"question_1": "coding Q2", "question_2": "follow-up 2"},
            ],
        )
        self.assertEqual(labels, [None, None])

    def test_default_and_all_preserve_dataset_order(self):
        for subset in (None, ["all"]):
            with self.subTest(subset=subset):
                questions, _ = MTBenchBenchmarker(1, subset).load_data()
                self.assertEqual(questions[0]["question_1"], "writing Q0")

    def test_unknown_category_is_reported_even_with_valid_selection(self):
        with self.assertRaisesRegex(ValueError, "matth"):
            MTBenchBenchmarker(2, ["coding", "matth"]).load_data()

    def test_cli_records_only_requested_subsets(self):
        benchmark_dir = Path(__file__).resolve().parents[2] / "benchmarks"
        with patch.object(sys, "path", [str(benchmark_dir), *sys.path]):
            runner = import_module("bench_eagle3")
        args = [
            "bench_eagle3.py",
            "--model-path",
            "unused",
            "--skip-launch-server",
            "--config-list",
            "1,0,0,0",
            "--benchmark-list",
            "mtbench:2:math",
            "mtbench:2:math,coding",
            "mtbench:2",
            "--output-dir",
            ".",
        ]
        with (
            patch.object(sys, "argv", args),
            patch.object(
                runner.ServerArgs,
                "from_cli_args",
                return_value=SimpleNamespace(speculative_draft_model_path=None),
            ),
            patch.object(runner.BENCHMARKS.get("mtbench"), "run", return_value=[]),
            patch.object(runner, "send_flush_cache_request"),
        ):
            runner.main()

        result_file = next(Path.cwd().glob("results_*.jsonl"))
        single, multiple, default = json.loads(result_file.read_text())["mtbench"]
        self.assertEqual(single["subset"], ["math"])
        self.assertEqual(multiple["subset"], ["math", "coding"])
        self.assertNotIn("subset", default)
