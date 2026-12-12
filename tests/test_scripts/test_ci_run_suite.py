"""Unit tests for the parallel CI test runner (tests/ci/run_suite.py)."""

CI_TIER = "parallel"
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests.ci import run_suite as rs

REPO_TESTS = Path(__file__).resolve().parents[1]


class CIRunSuiteTest(unittest.TestCase):
    def test_discovery_matches_unittest_package_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Package with __init__.py is discovered; plain directory is skipped.
            pkg = root / "pkg_a"
            pkg.mkdir()
            (pkg / "__init__.py").touch()
            (pkg / "test_alpha.py").write_text("import unittest\n")
            (pkg / "helper.py").write_text("x = 1\n")

            no_init = root / "not_a_pkg"
            no_init.mkdir()
            (no_init / "test_ignored.py").write_text("import unittest\n")

            found = rs.discover_modules(root)
            self.assertEqual([m.name for m in found], ["pkg_a.test_alpha"])

    def test_classify_module_tiers_and_explicit_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            plain = root / "test_plain.py"
            plain.write_text("import unittest\nclass T(unittest.TestCase): pass\n")
            self.assertEqual(rs.classify_module(plain), "parallel")

            dc = root / "test_dc.py"
            dc.write_text("import torch\nN = torch.cuda.device_count()\n")
            self.assertEqual(rs.classify_module(dc), "multi_gpu")

            dc_mock = root / "test_dc_mock.py"
            dc_mock.write_text("accelerator.device_count.return_value = 4\n")
            self.assertEqual(rs.classify_module(dc_mock), "parallel")

            traj = root / "test_traj.py"
            traj.write_text("from tests.test_runtime.trajectories import record\n")
            self.assertEqual(rs.classify_module(traj), "multi_gpu")

            srv = root / "test_srv.py"
            srv.write_text(
                'execute_shell_command("python3 -m sglang.launch_server --tp 1")\n'
            )
            self.assertEqual(rs.classify_module(srv), "exclusive_gpu")

            override = root / "test_override.py"
            override.write_text(
                'CI_TIER = "exclusive_gpu"\nimport torch\nN = torch.cuda.device_count()\n'
            )
            self.assertEqual(rs.classify_module(override), "exclusive_gpu")

            bad = root / "test_bad.py"
            bad.write_text('CI_TIER = "invalid"\n')
            with self.assertRaisesRegex(ValueError, "invalid CI_TIER"):
                rs.classify_module(bad)

    def test_repo_tests_classify_all_multi_gpu_and_exclusive_modules(self):
        modules = {m.name: m for m in rs.discover_modules(REPO_TESTS)}
        self.assertGreater(len(modules), 200)
        # Known 2-GPU NCCL / trajectory modules must never be placed in 1-GPU workers.
        for name in (
            "test_layers.test_decoder",
            "test_runtime.test_checkpoint_resume",
            "test_runtime.test_conformance",
            "test_runtime.test_fsdp2_cuda",
            "test_runtime.test_no_sync_equiv",
            "test_runtime.test_program_spec",
            "test_runtime.test_trajectories",
        ):
            self.assertEqual(modules[name].tier, "multi_gpu", name)
        # Heavy 1-GPU SGLang server test gets its own exclusive GPU slot.
        self.assertEqual(
            modules["test_scripts.test_regenerate_train_data"].tier, "exclusive_gpu"
        )
        # Self-test and CPU-mocked device_count tests stay in parallel.
        self.assertEqual(modules["test_scripts.test_ci_run_suite"].tier, "parallel")
        self.assertEqual(modules["test_runtime.test_npu_portability"].tier, "parallel")
        # Non-package test_training is excluded just like `unittest discover -s ./tests`.
        self.assertNotIn("test_training.test_liger_kernel", modules)

    def test_build_shards_balances_size_and_preserves_alphabetical_order(self):
        mods = [
            rs.TestModule("test_z", Path("z.py"), 1000, "parallel"),
            rs.TestModule("test_a", Path("a.py"), 900, "parallel"),
            rs.TestModule("test_m", Path("m.py"), 200, "parallel"),
            rs.TestModule("test_b", Path("b.py"), 100, "parallel"),
        ]
        shards = rs.build_shards(mods, num_shards=2)
        self.assertEqual(len(shards), 2)
        for shard in shards:
            self.assertEqual([m.name for m in shard], sorted(m.name for m in shard))
        totals = sorted(sum(m.size for m in s) for s in shards)
        self.assertEqual(totals, [1100, 1100])

    def test_build_multi_gpu_shards_keeps_colocated_modules_together(self):
        mods = [
            rs.TestModule(
                "test_runtime.test_conformance", Path("c.py"), 500, "multi_gpu"
            ),
            rs.TestModule(
                "test_runtime.test_trajectories", Path("t.py"), 800, "multi_gpu"
            ),
            rs.TestModule(
                "test_runtime.test_fsdp2_cuda", Path("f.py"), 600, "multi_gpu"
            ),
            rs.TestModule("test_layers.test_decoder", Path("d.py"), 300, "multi_gpu"),
        ]
        shards = rs.build_multi_gpu_shards(mods, num_shards=2)
        self.assertEqual(len(shards), 2)
        self.assertEqual(
            [m.name for m in shards[0]],
            ["test_runtime.test_trajectories", "test_runtime.test_conformance"],
        )
        self.assertEqual(
            [m.name for m in shards[1]],
            ["test_layers.test_decoder", "test_runtime.test_fsdp2_cuda"],
        )
        single = rs.build_multi_gpu_shards(mods, num_shards=1)
        self.assertEqual(len(single), 1)
        self.assertEqual(
            [m.name for m in single[0]],
            [
                "test_runtime.test_trajectories",
                "test_runtime.test_conformance",
                "test_layers.test_decoder",
                "test_runtime.test_fsdp2_cuda",
            ],
        )

    def test_run_suite_executes_all_tiers_and_propagates_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "tests"
            pkg = root / "pkg"
            pkg.mkdir(parents=True)
            (pkg / "__init__.py").touch()
            (pkg / "test_ok.py").write_text(
                "import unittest\n"
                "class T(unittest.TestCase):\n"
                "    def test_a(self): self.assertEqual(1 + 1, 2)\n"
            )
            (pkg / "test_mgpu.py").write_text(
                'CI_TIER = "multi_gpu"\n'
                "import unittest\n"
                "class T(unittest.TestCase):\n"
                "    def test_b(self): self.assertTrue(True)\n"
            )
            with mock.patch.object(rs, "_visible_gpus", return_value=[]):
                self.assertEqual(rs.run_suite(root, workers=2), 0)

            (pkg / "test_fail.py").write_text(
                "import unittest\n"
                "class T(unittest.TestCase):\n"
                "    def test_boom(self): self.fail('expected failure')\n"
            )
            with mock.patch.object(rs, "_visible_gpus", return_value=[]):
                self.assertEqual(rs.run_suite(root, workers=2), 1)


if __name__ == "__main__":
    unittest.main()
