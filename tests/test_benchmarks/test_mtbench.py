import json
import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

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
