# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
import builtins
import io
import json
import unittest
from contextlib import redirect_stderr
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from specforge.benchmarks.config import SpeculativeConfig
from specforge.benchmarks.plot import extract_rows, main, metric_rows, plan_layout
from specforge.benchmarks.report import BenchmarkReport, RunRecord, TaskMetrics


class BenchmarkPlotTest(unittest.TestCase):
    def setUp(self):
        configs = [
            (0, 0, 0, [None]),
            (3, 1, 4, [0.0, 0.5]),
            (None, None, None, [0.0]),
        ]
        self.legacy_result = {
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
        rows = metric_rows(self.legacy_result, "gsm8k", "output_throughput")
        self.assertEqual(rows[0], ("Target only, batch 2", 10.0))
        self.assertEqual(rows[-1], ("Existing server, batch 2", 10.0))

    def test_distinguishes_saved_subsets_and_keeps_legacy_labels(self):
        config = self.legacy_result["gsm8k"][0]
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
                ("Target only, batch 2, subset: math", 3.0),
                ("Target only, batch 2, subset: coding, writing", 5.0),
                ("Target only, batch 2", 7.0),
            ],
        )

    def test_averages_repeated_runs_and_keeps_zero_accuracy(self):
        self.assertEqual(
            metric_rows(self.legacy_result, "gsm8k", "accuracy"),
            [
                ("3 steps, top-k 1, 4 draft tokens, batch 2", 0.25),
                ("Existing server, batch 2", 0.0),
            ],
        )

    def test_rejects_malformed_reports_and_missing_datasets_or_matplotlib(self):
        with self.assertRaisesRegex(ValueError, "no benchmark named 'mtbench'"):
            metric_rows(self.legacy_result, "mtbench", "accuracy")
        self.assertEqual(metric_rows(self.legacy_result, "gsm8k", "latency"), [])

        with self.assertRaisesRegex(ValueError, "must be a JSON object"):
            extract_rows([], "gsm8k", "output_throughput")
        with self.assertRaisesRegex(ValueError, "missing 'concurrency'"):
            extract_rows({"runs": []}, "gsm8k", "output_throughput")
        with self.assertRaisesRegex(ValueError, "'model' field must be a string"):
            extract_rows(
                {"model": 123, "runs": [], "concurrency": 1}, "gsm8k", "latency"
            )
        with self.assertRaisesRegex(ValueError, "empty row list"):
            plan_layout(
                [], dataset="gsm8k", metric="output_throughput", multi_file=False
            )

        baseline_only = BenchmarkReport(
            model="target",
            draft_model=None,
            sampling={"temperature": 0.0},
            concurrency=2,
            runs=[
                RunRecord(
                    {"label": "baseline"},
                    {"name": "mmlu"},
                    TaskMetrics(3, 3, 16, 2.0, 8.0),
                )
            ],
        )
        with TemporaryDirectory() as directory:
            report_path = baseline_only.write(directory, "baseline_only")
            stderr = io.StringIO()
            with redirect_stderr(stderr), self.assertRaises(SystemExit):
                main(
                    [
                        report_path,
                        "--dataset",
                        "mmlu",
                        "--metric",
                        "accept_length",
                        "--output",
                        str(Path(directory) / "out.svg"),
                    ]
                )
            self.assertIn("no accept_length measurements", stderr.getvalue())

            # Missing matplotlib fails cleanly through parser.error even in CI without matplotlib
            real_import = builtins.__import__

            def block_matplotlib(name, *args, **kwargs):
                if name == "matplotlib" or name.startswith("matplotlib."):
                    err = ModuleNotFoundError("No module named 'matplotlib'")
                    err.name = "matplotlib"
                    raise err
                return real_import(name, *args, **kwargs)

            stderr_mp = io.StringIO()
            with (
                patch("builtins.__import__", side_effect=block_matplotlib),
                redirect_stderr(stderr_mp),
                self.assertRaises(SystemExit),
            ):
                main(
                    [
                        report_path,
                        "--dataset",
                        "mmlu",
                        "--metric",
                        "output_throughput",
                        "--output",
                        str(Path(directory) / "out.png"),
                    ]
                )
            self.assertIn("plotting requires matplotlib", stderr_mp.getvalue())

    @staticmethod
    def current_report():
        task = {"name": "mmlu", "subset": ["abstract_algebra"], "num_samples": 3}
        return BenchmarkReport(
            model="target",
            draft_model=None,
            sampling={
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "max_new_tokens": 512,
            },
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
                    8.0,
                ),
                (
                    "spec, concurrency 4, 3 prompts requested, subset: abstract_algebra",
                    16.0,
                ),
            ],
        )
        for metric, values in [
            ("accuracy", [0.0]),
            ("latency", [2.0, 2.0]),
            ("accept_length_macro", [3.0]),
            ("accept_length_micro", [2.5]),
            ("accept_length", [2.5, 3.0]),
        ]:
            with self.subTest(metric=metric):
                self.assertEqual(
                    [v for _, v in metric_rows(data, "mmlu", metric)], values
                )
        with self.assertRaisesRegex(ValueError, "no benchmark named"):
            metric_rows(data, "other", "accuracy")

    def test_speedup_requires_the_same_target_and_task(self):
        def row(model="target", count=100, label="spec", **task):
            report = BenchmarkReport(
                model=model,
                draft_model=None,
                sampling={"temperature": 0.0},
                concurrency=4,
                runs=[
                    RunRecord(
                        {"label": label},
                        {"name": "jsonl", "path": "/a/test.jsonl", **task},
                        TaskMetrics(count, count, count * 10, count / 10, 100.0),
                    )
                ],
            )
            return extract_rows(report.to_dict(), "jsonl", "latency")[0]

        rows = [
            row(label="baseline"),
            row(count=10),
            row(model="other"),
            row(path="/b/test.jsonl"),
            row(options={"history_mode": "live"}),
            row(num_samples=100),
            row(),
        ]
        layout = plan_layout(rows, dataset="jsonl", metric="latency", multi_file=True)
        for bar in layout.bars[1:-1]:
            self.assertNotIn("\u00d7", bar.annotation)
        self.assertIn("1.00\u00d7", layout.bars[-1].annotation)

    def test_speedup_uses_the_unique_baseline_for_each_subset(self):
        base, spec = self.legacy_result["gsm8k"][:2]
        report = {
            "mtbench": [
                dict(base, subset=["math"]),
                dict(base, subset=["coding"], metrics=[{"output_throughput": 5}]),
                dict(spec, subset=["coding"]),
                dict(spec, subset=["math"]),
                dict(spec, subset=["writing"]),
            ]
        }
        rows = extract_rows(report, "mtbench", "output_throughput")
        layout = plan_layout(
            rows, dataset="mtbench", metric="output_throughput", multi_file=False
        )
        self.assertIn("2.00\u00d7", layout.bars[2].annotation)
        self.assertIn("1.00\u00d7", layout.bars[3].annotation)
        self.assertNotIn("\u00d7", layout.bars[4].annotation)

    def test_all_methods_custom_baseline_cross_concurrency_colors_and_sampling(self):
        """Pure-Python layout verification across all methods, custom baselines, and temperatures."""
        entries = [
            SpeculativeConfig(
                label="qwen3-8b-fp8"
            ),  # custom-named non-speculative baseline!
            SpeculativeConfig(algorithm="EAGLE3", steps=3, topk=4, draft_tokens=16),
            SpeculativeConfig(algorithm="DFLASH", draft_model="/ckpts/qwen3-dflash1"),
            SpeculativeConfig(algorithm="DFLASH", draft_model="/ckpts/qwen3-dflash2"),
            SpeculativeConfig(
                algorithm="DSPARK",
                block_size=5,
                args=["--speculative-dspark-threshold", "0.6"],
            ),
            SpeculativeConfig(
                algorithm="DSPARK",
                block_size=5,
                args=["--speculative-dspark-threshold", "0.8"],
            ),
            SpeculativeConfig(label="dmtp-b8", algorithm="DFLASH", block_size=8),
            SpeculativeConfig(label="domino-b8", algorithm="DFLASH", block_size=8),
            SpeculativeConfig(
                label="eagle4-s3-k4-d16",
                algorithm="EAGLE3",
                steps=3,
                topk=4,
                draft_tokens=16,
            ),
            SpeculativeConfig(algorithm="NEXTN", steps=1, topk=1, draft_tokens=2),
        ]
        task = {"name": "jsonl", "num_samples": 100, "path": "/data/arena_bench.jsonl"}
        runs = []
        for idx, entry in enumerate(entries):
            cfg = {"label": entry.describe(), **entry.model_dump(exclude={"label"})}
            is_base = not entry.enabled
            runs.append(
                RunRecord(
                    config=cfg,
                    task=task,
                    metrics=TaskMetrics(
                        num_samples=100,
                        num_requests=100,
                        output_tokens=1000,
                        latency_seconds=10.0 / (idx + 1),
                        throughput_tokens_per_second=100.0 * (idx + 1),
                        accept_length_macro=None if is_base else 3.0 + 0.1 * idx,
                        accept_length_micro=None if is_base else 2.9 + 0.1 * idx,
                    ),
                )
            )
        # Add only dflash1 at concurrency=8 to verify cross-concurrency label & color consistency
        c8_dflash1 = SpeculativeConfig(
            algorithm="DFLASH", batch_size=8, draft_model="/ckpts/qwen3-dflash1"
        )
        runs.append(
            RunRecord(
                config={
                    "label": c8_dflash1.describe(),
                    **c8_dflash1.model_dump(exclude={"label"}),
                },
                task=task,
                metrics=TaskMetrics(
                    100,
                    100,
                    1000,
                    2.0,
                    500.0,
                    accept_length_macro=3.5,
                    accept_length_micro=3.4,
                ),
            )
        )

        report = BenchmarkReport(
            model="Qwen/Qwen3-8B",
            draft_model="/ckpts/default-draft",
            sampling={
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": -1,
                "max_new_tokens": 1024,
            },
            concurrency=4,
            runs=runs,
        ).to_dict()

        extracted = extract_rows(report, "jsonl", "output_throughput")
        self.assertTrue(extracted[0].is_baseline)
        self.assertTrue(all(not r.is_baseline for r in extracted[1:]))

        layout = plan_layout(
            extracted, dataset="jsonl", metric="output_throughput", multi_file=False
        )
        self.assertIn("Model: Qwen/Qwen3-8B", layout.subtitle)
        self.assertIn("temp=0, max_tokens=1024", layout.subtitle)
        self.assertIn("File: arena_bench.jsonl", layout.subtitle)
        # Custom-named baseline qwen3-8b-fp8 anchors speedup for c=4 speculative rows
        self.assertIn("2.00\u00d7", layout.bars[1].annotation)
        # dflash1 keeps the exact same qualified identity and color at c=4 and c=8
        self.assertIn("dflash (qwen3-dflash1)   c=4", layout.y_labels)
        self.assertIn("dflash (qwen3-dflash1)   c=8", layout.y_labels)
        c4_idx = layout.y_labels.index("dflash (qwen3-dflash1)   c=4")
        c8_idx = layout.y_labels.index("dflash (qwen3-dflash1)   c=8")
        self.assertEqual(layout.bars[c4_idx].color, layout.bars[c8_idx].color)

        # Multi-temperature comparison keeps temperatures on bar labels and does not cross-divide speedups
        temp0_rows = extract_rows(
            BenchmarkReport(
                model="Qwen/Qwen3-8B",
                draft_model=None,
                sampling={"temperature": 0.0, "top_p": 1.0, "top_k": -1},
                concurrency=1,
                runs=[
                    RunRecord(
                        {"label": "baseline", "algorithm": None},
                        {"name": "gsm8k"},
                        TaskMetrics(10, 10, 100, 1.0, 100.0),
                    )
                ],
            ).to_dict(),
            "gsm8k",
            "output_throughput",
            source_name="t0",
            multi_file=True,
        )
        temp1_rows = extract_rows(
            BenchmarkReport(
                model="Qwen/Qwen3-8B",
                draft_model="/ckpts/dflash2",
                sampling={"temperature": 1.0, "top_p": 0.9, "top_k": -1},
                concurrency=1,
                runs=[
                    RunRecord(
                        {"label": "dflash2-b8", "algorithm": "DFLASH"},
                        {"name": "gsm8k"},
                        TaskMetrics(
                            10,
                            10,
                            100,
                            0.5,
                            200.0,
                            accept_length_micro=3.8,
                            accept_length_macro=3.9,
                        ),
                    )
                ],
            ).to_dict(),
            "gsm8k",
            "output_throughput",
            source_name="t1",
            multi_file=True,
        )
        mixed_temp_layout = plan_layout(
            [*temp0_rows, *temp1_rows],
            dataset="gsm8k",
            metric="output_throughput",
            multi_file=True,
        )
        self.assertIn("[temp=0]", mixed_temp_layout.y_labels[0])
        self.assertIn("[temp=1, top_p=0.9]", mixed_temp_layout.y_labels[1])
        # No speedup ratio across mismatched temperatures
        self.assertNotIn("\u00d7", mixed_temp_layout.bars[1].annotation)

    @unittest.skipUnless(find_spec("matplotlib"), "plotting requires matplotlib")
    def test_plot_includes_scored_file_and_creates_parent_directory(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            scored = root / "scored.jsonl"
            unscored = root / "unscored.jsonl"
            plot = root / "nested" / "plots" / "scores.png"
            scored.write_text(json.dumps(self.legacy_result))
            unscored.write_text(json.dumps({"gsm8k": self.legacy_result["gsm8k"][:1]}))
            argv = [
                "plot",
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
            path.write_text(json.dumps({**self.legacy_result, "model": model}))
            output = Path(directory) / "plot.png"
            args = [str(path), "--dataset", "gsm8k", "--output", str(output)]
            settings = {"savefig.dpi": 100, "axes.titlesize": 12}
            with rc_context(settings):
                main(args)
                subtitle = f"Model: {model}  \u00b7  Concurrency: 2"
                subtitle_size = max(9.5, 12 * 0.82)
                expected_width = (
                    TextPath((0, 0), subtitle, size=subtitle_size).get_extents().width
                    * 100
                    / 72
                )
            with Image.open(output) as image:
                self.assertGreaterEqual(image.width, expected_width)

    @unittest.skipUnless(find_spec("matplotlib"), "plotting requires matplotlib")
    def test_render_mixed_and_multi_file_same_model_reports(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            base_report = BenchmarkReport(
                model="Qwen/Qwen3-8B",
                draft_model=None,
                sampling={"temperature": 0.6, "top_p": 0.95, "top_k": -1},
                concurrency=4,
                runs=[
                    RunRecord(
                        None,
                        {"name": "gsm8k", "num_samples": 200},
                        TaskMetrics(200, 200, 1000, 10.0, 100.0),
                    )
                ],
            )
            dmtp_report = BenchmarkReport(
                model="Qwen/Qwen3-8B",
                draft_model="/ckpts/qwen3-dmtp",
                sampling={"temperature": 0.6, "top_p": 0.95, "top_k": -1},
                concurrency=4,
                runs=[
                    RunRecord(
                        None,
                        {"name": "gsm8k", "num_samples": 200},
                        TaskMetrics(
                            200,
                            200,
                            1000,
                            4.0,
                            250.0,
                            accept_length_macro=4.2,
                            accept_length_micro=4.1,
                        ),
                    )
                ],
            )
            base_file = base_report.write(directory, "baseline")
            dmtp_file = dmtp_report.write(directory, "dmtp")
            compare_svg = root / "same_model.svg"
            main(
                [
                    base_file,
                    dmtp_file,
                    "--dataset",
                    "gsm8k",
                    "--output",
                    str(compare_svg),
                ]
            )
            svg_text = compare_svg.read_text(encoding="utf-8")
            self.assertIn("Model: Qwen/Qwen3-8B", svg_text)
            self.assertIn("temp=0.6, top_p=0.95", svg_text)
            self.assertIn("2.50", svg_text)
            self.assertIn("dmtp", svg_text)

            current = self.current_report().write(directory, "new")
            legacy = root / "old.jsonl"
            legacy.write_text(json.dumps({"mmlu": self.legacy_result["gsm8k"]}))
            mixed_svg = root / "comparison.svg"
            main(
                [
                    current,
                    str(legacy),
                    "--dataset",
                    "mmlu",
                    "--output",
                    str(mixed_svg),
                ]
            )
            mixed_text = mixed_svg.read_text(encoding="utf-8")
            self.assertIn("Target only", mixed_text)
            self.assertIn("spec", mixed_text)

            accept_svg = root / "accept_both.svg"
            main(
                [
                    current,
                    "--dataset",
                    "mmlu",
                    "--metric",
                    "accept_length",
                    "--output",
                    str(accept_svg),
                ]
            )
            accept_text = accept_svg.read_text(encoding="utf-8")
            self.assertIn("2.50  (micro)", accept_text)
            self.assertIn("3.00  (macro)", accept_text)
            self.assertIn("Micro (step-level)", accept_text)
            self.assertIn("Macro (request-level)", accept_text)
            self.assertIn("temp=0.6, top_p=0.95, top_k=20, max_tokens=512", accept_text)


if __name__ == "__main__":
    unittest.main()
