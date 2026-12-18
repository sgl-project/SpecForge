import json
import os
import tempfile
import unittest

from specforge.benchmarks.config import (
    BenchmarkConfig,
    SamplingConfig,
    SpeculativeConfig,
    TaskConfig,
    build_config,
)


class TaskSpecParsingTest(unittest.TestCase):
    def test_name_only(self):
        self.assertEqual(TaskConfig.parse("gsm8k"), TaskConfig(name="gsm8k"))

    def test_name_and_count(self):
        self.assertEqual(
            TaskConfig.parse("gsm8k:200"), TaskConfig(name="gsm8k", num_samples=200)
        )

    def test_name_count_and_subsets(self):
        self.assertEqual(
            TaskConfig.parse("ceval:5:accountant,law"),
            TaskConfig(name="ceval", num_samples=5, subset=["accountant", "law"]),
        )

    def test_subsets_without_count(self):
        self.assertEqual(
            TaskConfig.parse("mmlu::abstract_algebra"),
            TaskConfig(name="mmlu", subset=["abstract_algebra"]),
        )

    def test_rejects_malformed_specs(self):
        for spec in ("", "gsm8k:many", "a:1:b:c"):
            with self.assertRaises(ValueError, msg=spec):
                TaskConfig.parse(spec)


class SpeculativeConfigTest(unittest.TestCase):
    def test_labels_are_derived_from_the_tree_shape(self):
        self.assertEqual(SpeculativeConfig().describe(), "baseline")
        self.assertEqual(
            SpeculativeConfig(steps=3, topk=1, draft_tokens=4).describe(),
            "eagle3-s3-k1-d4",
        )
        self.assertEqual(
            SpeculativeConfig(label="fast", steps=3, topk=1, draft_tokens=4).describe(),
            "fast",
        )

    def test_enabled_entries_need_a_full_tree_shape(self):
        with self.assertRaisesRegex(ValueError, "positive topk and draft_tokens"):
            SpeculativeConfig(steps=3)
        with self.assertRaisesRegex(ValueError, "positive steps"):
            SpeculativeConfig(algorithm="EAGLE3")
        with self.assertRaisesRegex(ValueError, "block_size is only supported"):
            SpeculativeConfig(
                algorithm="EAGLE", steps=3, topk=1, draft_tokens=4, block_size=8
            )
        with self.assertRaisesRegex(ValueError, "block_size is only supported"):
            SpeculativeConfig(algorithm="NEXTN", block_size=8)

    def test_dflash_and_dspark_entries(self):
        dflash = SpeculativeConfig(algorithm="dflash")
        self.assertTrue(dflash.enabled)
        self.assertEqual(dflash.algorithm, "DFLASH")
        self.assertEqual(dflash.describe(), "dflash")

        dflash_b16 = SpeculativeConfig(algorithm="DFLASH", block_size=16)
        self.assertEqual(dflash_b16.describe(), "dflash-b16")

        dflash_d8 = SpeculativeConfig(algorithm="DFLASH", draft_tokens=8)
        self.assertEqual(dflash_d8.describe(), "dflash-d8")

        dspark = SpeculativeConfig(algorithm="dspark", block_size=16)
        self.assertEqual(dspark.algorithm, "DSPARK")
        self.assertEqual(dspark.describe(), "dspark-b16")

        with self.assertRaisesRegex(ValueError, "does not use steps or topk"):
            SpeculativeConfig(algorithm="DFLASH", steps=3)
        with self.assertRaisesRegex(ValueError, "does not use steps or topk"):
            SpeculativeConfig(algorithm="DSPARK", topk=2)
        with self.assertRaisesRegex(ValueError, "both block_size and draft_tokens"):
            SpeculativeConfig(algorithm="DFLASH", block_size=16, draft_tokens=16)
        with self.assertRaisesRegex(ValueError, "algorithm"):
            SpeculativeConfig(block_size=16)


class SamplingConfigTest(unittest.TestCase):
    def test_temperature_override_is_not_pinned_to_greedy(self):
        """top_k=1 decodes greedily whatever the temperature is."""
        config = build_config(
            None, {"model": "m"}, ["gsm8k"], ["sampling.temperature=0.6"]
        )
        self.assertEqual(config.sampling.top_k, -1)

    def test_top_k_zero_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "top_k must be -1"):
            SamplingConfig(top_k=0)
        self.assertEqual(SamplingConfig(top_k=40).top_k, 40)


class BenchmarkConfigValidationTest(unittest.TestCase):
    def _config(self, **fields):
        base = {"model": "m", "tasks": [{"name": "gsm8k"}]}
        base.update(fields)
        return BenchmarkConfig.model_validate(base)

    def test_launch_only_settings_require_launch(self):
        with self.assertRaisesRegex(ValueError, "server.launch"):
            self._config(matrix=[{}])
        with self.assertRaisesRegex(ValueError, "server.launch"):
            self._config(server={"reasoning_parser": "qwen3"})

    def test_launch_defaults_to_a_baseline_matrix(self):
        config = self._config(server={"launch": True})
        self.assertEqual([entry.describe() for entry in config.matrix], ["baseline"])

    def test_speculative_launch_requires_a_draft_model(self):
        with self.assertRaisesRegex(ValueError, "draft_model is required"):
            self._config(
                server={"launch": True},
                matrix=[{"steps": 3, "topk": 1, "draft_tokens": 4}],
            )
        with self.assertRaisesRegex(ValueError, "draft_model is required"):
            self._config(
                server={"launch": True},
                matrix=[{"algorithm": "DFLASH", "block_size": 16}],
            )

    def test_per_entry_draft_model_supports_mixed_eagle_and_dflash_matrix(self):
        config = self._config(
            server={"launch": True},
            matrix=[
                {"label": "baseline"},
                {
                    "algorithm": "EAGLE3",
                    "draft_model": "/models/eagle3",
                    "steps": 3,
                    "topk": 1,
                    "draft_tokens": 4,
                },
                {
                    "algorithm": "DFLASH",
                    "draft_model": "/models/dflash2",
                    "block_size": 16,
                    "args": ["--speculative-draft-attention-backend", "fa4"],
                },
                {
                    "algorithm": "DSPARK",
                    "draft_model": "/models/dspark",
                    "block_size": 16,
                },
            ],
        )
        self.assertEqual(
            [entry.describe() for entry in config.matrix],
            ["baseline", "eagle3-s3-k1-d4", "dflash-b16", "dspark-b16"],
        )

    def test_example_matrix_configs_validate(self):
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        for filename in ("eagle3_matrix.yaml", "dflash_matrix.yaml"):
            path = os.path.join(repo_root, "examples", "benchmarks", filename)
            config = BenchmarkConfig.from_file(path)
            self.assertTrue(config.server.launch)
            self.assertGreaterEqual(len(config.matrix), 2)

    def test_matrix_labels_must_be_unique(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            self._config(
                draft_model="d",
                server={"launch": True},
                matrix=[
                    {"steps": 3, "topk": 1, "draft_tokens": 4},
                    {"steps": 3, "topk": 1, "draft_tokens": 4},
                ],
            )

    def test_unknown_fields_are_rejected(self):
        with self.assertRaises(ValueError):
            self._config(num_prompts=3)

    def test_at_least_one_task(self):
        with self.assertRaises(ValueError):
            BenchmarkConfig.model_validate({"model": "m", "tasks": []})


class BuildConfigTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "bench.json")
        with open(self.path, "w") as handle:
            json.dump(
                {
                    "model": "file-model",
                    "tasks": [{"name": "mtbench"}],
                    "server": {"base_url": "http://file:1"},
                    "concurrency": 4,
                },
                handle,
            )

    def test_flags_override_file_and_tasks_replace_them(self):
        config = build_config(
            self.path,
            {"model": "flag-model", "concurrency": None, "trust_remote_code": True},
            ["gsm8k:10"],
            [],
        )
        self.assertEqual(config.model, "flag-model")
        self.assertEqual(config.concurrency, 4)
        self.assertEqual(config.server.base_url, "http://file:1")
        self.assertTrue(config.trust_remote_code)
        self.assertEqual(config.tasks, [TaskConfig(name="gsm8k", num_samples=10)])

    def test_overrides_win_over_flags(self):
        config = build_config(
            self.path, {"concurrency": 8}, [], ["concurrency=16", "sampling.top_p=0.9"]
        )
        self.assertEqual(config.concurrency, 16)
        self.assertEqual(config.sampling.top_p, 0.9)

    def test_overrides_must_name_existing_fields(self):
        with self.assertRaisesRegex(ValueError, "does not exist"):
            build_config(self.path, {}, [], ["sampling.temp=1"])
        with self.assertRaisesRegex(ValueError, "does not exist"):
            build_config(self.path, {}, [], ["concurrency.sub=1"])

    def test_overrides_apply_before_validation(self):
        matrix_path = os.path.join(self.tmp.name, "matrix_no_draft.json")
        with open(matrix_path, "w") as handle:
            json.dump(
                {
                    "model": "file-model",
                    "tasks": [{"name": "gsm8k"}],
                    "server": {"launch": True},
                    "matrix": [{"steps": 3, "topk": 1, "draft_tokens": 4}],
                },
                handle,
            )
        config = build_config(
            matrix_path,
            {},
            [],
            ["draft_model=/path/to/draft", "sampling.temperature=0.6"],
        )
        self.assertEqual(config.draft_model, "/path/to/draft")
        self.assertEqual(config.sampling.temperature, 0.6)

        # Also works when matrix is defined in file and server.launch is enabled via override,
        # or when server.launch=false and matrix=null are cleared via overrides.
        pending_launch_path = os.path.join(self.tmp.name, "matrix_unlaunched.json")
        with open(pending_launch_path, "w") as handle:
            json.dump(
                {
                    "model": "file-model",
                    "draft_model": "/path/to/draft",
                    "tasks": [{"name": "gsm8k"}],
                    "matrix": [{"steps": 3, "topk": 1, "draft_tokens": 4}],
                },
                handle,
            )
        launched = build_config(
            pending_launch_path,
            {},
            [],
            ["server.launch=true", "server.env.CUDA_VISIBLE_DEVICES=0,1"],
        )
        self.assertTrue(launched.server.launch)
        self.assertEqual(launched.server.env, {"CUDA_VISIBLE_DEVICES": "0,1"})

        cleared = build_config(pending_launch_path, {}, [], ["matrix=null"])
        self.assertFalse(cleared.server.launch)
        self.assertIsNone(cleared.matrix)

    def test_works_without_a_file(self):
        config = build_config(
            None, {"model": "m", "base_url": "http://x:2"}, ["gsm8k"], []
        )
        self.assertEqual(config.model, "m")
        self.assertEqual(config.server.base_url, "http://x:2")


if __name__ == "__main__":
    unittest.main()
