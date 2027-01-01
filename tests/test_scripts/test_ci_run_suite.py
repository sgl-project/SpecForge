"""Unit tests for the parallel CI test runner (tests/ci/run_suite.py)."""

CI_TIER = "parallel"
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests.ci import run_suite as rs

REPO_TESTS = Path(__file__).resolve().parents[1]


class CIRunSuiteTest(unittest.TestCase):
    def test_discovery_covers_both_pytest_filename_patterns_in_packages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Package with __init__.py is discovered; plain directory is skipped.
            pkg = root / "pkg_a"
            pkg.mkdir()
            (pkg / "__init__.py").touch()
            (pkg / "test_alpha.py").write_text("import unittest\n")
            (pkg / "beta_test.py").write_text("def test_beta(): pass\n")
            (pkg / "helper.py").write_text("x = 1\n")

            fixtures = root / "fixtures"
            fixtures.mkdir()
            (fixtures / "helper_data.py").write_text("x = 2\n")

            found = rs.discover_modules(root)
            self.assertEqual(
                [m.name for m in found], ["pkg_a.beta_test", "pkg_a.test_alpha"]
            )
            filtered = rs.discover_modules(root, pattern="test_*.py")
            self.assertEqual([m.name for m in filtered], ["pkg_a.test_alpha"])

            no_init = root / "not_a_pkg"
            no_init.mkdir()
            (no_init / "orphan_test.py").write_text("def test_x(): pass\n")
            with self.assertRaisesRegex(ValueError, "missing __init__.py"):
                rs.discover_modules(root)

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
        self.assertEqual(
            modules["test_runtime.test_trajectory_topologies"].tier, "parallel"
        )
        for name in (
            "test_training.test_ddp_accumulation",
            "test_training.test_dflash_strategy_ddp",
            "test_training.test_kernel_defaults",
            "test_training.test_liger_kernel",
        ):
            self.assertIn(name, modules)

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

    def test_run_suite_validates_positive_worker_and_shard_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "tests"
            root.mkdir()
            with self.assertRaisesRegex(ValueError, "workers"):
                rs.run_suite(root, workers=0)
            with self.assertRaisesRegex(ValueError, "shards_per_worker"):
                rs.run_suite(root, shards_per_worker=0)
            with self.assertRaisesRegex(ValueError, "multi_gpu_workers"):
                rs.run_suite(root, multi_gpu_workers=0)

    def test_run_suite_two_gpu_exclusive_drain_and_concurrent_multi_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "tests"
            pkg = root / "pkg"
            pkg.mkdir(parents=True)
            (pkg / "__init__.py").touch()
            (pkg / "test_excl.py").write_text(
                'CI_TIER = "exclusive_gpu"\n'
                "import unittest\n"
                "class T(unittest.TestCase):\n"
                "    def test_e(self): self.assertTrue(True)\n"
            )
            for idx in range(4):
                (pkg / f"test_par_{idx}.py").write_text(
                    "import unittest\n"
                    "class T(unittest.TestCase):\n"
                    f"    def test_p{idx}(self): self.assertTrue(True)\n"
                )
            for idx in range(2):
                (pkg / f"test_mgpu_{idx}.py").write_text(
                    'CI_TIER = "multi_gpu"\n'
                    "import unittest\n"
                    "class T(unittest.TestCase):\n"
                    f"    def test_m{idx}(self): self.assertTrue(True)\n"
                )

            recorded = []
            orig_run_shard = rs._run_shard

            def spy_run_shard(label, modules, **kwargs):
                res = orig_run_shard(label, modules, **kwargs)
                recorded.append((label, res.gpu, res.modules))
                return res

            with (
                mock.patch.object(rs, "_visible_gpus", return_value=["0", "1"]),
                mock.patch.object(rs, "_run_shard", side_effect=spy_run_shard),
            ):
                rc = rs.run_suite(
                    root, workers=2, shards_per_worker=2, multi_gpu_workers=2
                )
            self.assertEqual(rc, 0)

            by_label = {label: (gpu, mods) for label, gpu, mods in recorded}
            self.assertEqual(
                by_label["exclusive-0-pkg.test_excl"], ("1", ("pkg.test_excl",))
            )
            par_labels = [l for l in by_label if l.startswith("shard-")]
            self.assertEqual(len(par_labels), 4)
            for label in par_labels:
                self.assertIn(by_label[label][0], ("0", "1"))
            mgpu_labels = sorted(l for l in by_label if l.startswith("multi-gpu-"))
            self.assertEqual(mgpu_labels, ["multi-gpu-0", "multi-gpu-1"])
            for label in mgpu_labels:
                self.assertEqual(by_label[label][0], "0,1")

            # Failure in a concurrent multi_gpu shard must propagate.
            (pkg / "test_mgpu_1.py").write_text(
                'CI_TIER = "multi_gpu"\n'
                "import unittest\n"
                "class T(unittest.TestCase):\n"
                "    def test_boom(self): self.fail('mgpu boom')\n"
            )
            with mock.patch.object(rs, "_visible_gpus", return_value=["0", "1"]):
                rc = rs.run_suite(
                    root, workers=2, shards_per_worker=2, multi_gpu_workers=2
                )
            self.assertEqual(rc, 1)

    def test_shard_ignores_inherited_pytest_selection_and_collection_options(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            root = repo / "tests"
            root.mkdir()
            (root / "test_pair.py").write_text(
                "def test_ok(): pass\ndef test_bad(): assert False\n"
            )
            for options in ("--collect-only", "-k test_ok"):
                with (
                    self.subTest(options=options),
                    mock.patch.dict("os.environ", PYTEST_ADDOPTS=options),
                ):
                    shard = rs._run_shard(
                        "pair",
                        rs.discover_modules(root),
                        tests_root=root,
                        repo_root=repo,
                        gpu=None,
                        verbose=False,
                    )
                    self.assertEqual(shard.ran, 2, shard.output)
                    self.assertEqual(shard.returncode, 1, shard.output)

    def test_run_shard_executes_mixed_unittest_and_pytest_with_exact_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            root = repo / "tests"
            pkg = root / "pkg"
            pkg.mkdir(parents=True)
            (root / "__init__.py").touch()
            (pkg / "__init__.py").touch()

            u_file = pkg / "test_unit_style.py"
            u_file.write_text(
                "import os, unittest\n"
                "class UnitCases(unittest.TestCase):\n"
                "    def test_ok_and_subtests_and_clean_tmpdir(self):\n"
                "        self.assertEqual(__name__, 'tests.pkg.test_unit_style')\n"
                "        self.assertEqual(os.listdir(os.environ['TMPDIR']), [])\n"
                "        for i in range(5):\n"
                "            with self.subTest(i=i):\n"
                "                self.assertEqual(i * 2, i + i)\n"
                "    def test_dynamic_skip(self):\n"
                "        self.skipTest('runtime skip')\n"
                "    @unittest.skip('unit skip')\n"
                "    def test_skip(self): pass\n"
                "    @unittest.expectedFailure\n"
                "    def test_xfail(self): self.assertEqual(1, 2)\n"
            )
            p_file = pkg / "test_pytest_style.py"
            p_file.write_text(
                "import pytest\n"
                "@pytest.mark.parametrize('val', [10, 20])\n"
                "def test_param_and_fixture(val, tmp_path):\n"
                "    p = tmp_path / f'{val}.txt'\n"
                "    p.write_text(str(val))\n"
                "    assert int(p.read_text()) == val\n"
                "@pytest.mark.skip(reason='pytest skip')\n"
                "def test_p_skip(): pass\n"
                "@pytest.mark.xfail(reason='pytest xfail')\n"
                "def test_p_xfail(): assert False\n"
            )

            modules = rs.discover_modules(root)
            res = rs._run_shard(
                "shard-mixed",
                modules,
                tests_root=root,
                repo_root=repo,
                gpu=None,
                verbose=True,
            )
            self.assertEqual(res.returncode, 0, res.output)
            self.assertEqual(res.ran, 8)
            self.assertEqual(res.skipped, 3)
            self.assertEqual(res.expected_failures, 2)

    def test_run_shard_fails_on_empty_module_xpass_subtest_import_or_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            root = repo / "tests"
            pkg = root / "pkg"
            pkg.mkdir(parents=True)
            (root / "__init__.py").touch()
            (pkg / "__init__.py").touch()

            # Empty module (pytest exit code 5) must fail rather than pass silently.
            empty = pkg / "test_empty.py"
            empty.write_text("import unittest\nclass Empty(unittest.TestCase): pass\n")
            empty_res = rs._run_shard(
                "shard-empty",
                rs.discover_modules(root),
                tests_root=root,
                repo_root=repo,
                gpu=None,
                verbose=False,
            )
            self.assertEqual(empty_res.returncode, 5)
            self.assertEqual(
                (empty_res.ran, empty_res.skipped, empty_res.expected_failures),
                (0, 0, 0),
            )
            empty.unlink()

            # Multiple failing subtests in one method still count as 1 failed test.
            sub_fail = pkg / "test_subtest_fail.py"
            sub_fail.write_text(
                "import unittest\n"
                "class SubFail(unittest.TestCase):\n"
                "    def test_many(self):\n"
                "        for i in range(3):\n"
                "            with self.subTest(i=i):\n"
                "                self.assertEqual(i, -1)\n"
            )
            sub_res = rs._run_shard(
                "shard-sub-fail",
                rs.discover_modules(root),
                tests_root=root,
                repo_root=repo,
                gpu=None,
                verbose=False,
            )
            self.assertNotEqual(sub_res.returncode, 0)
            self.assertEqual(sub_res.ran, 1)
            sub_fail.unlink()

            # Strict xfail: unexpected pass must fail the shard.
            xpass = pkg / "test_xpass.py"
            xpass.write_text(
                "import pytest\n"
                "@pytest.mark.xfail(reason='should fail if passing')\n"
                "def test_unexpectedly_green():\n"
                "    assert True\n"
            )
            xpass_res = rs._run_shard(
                "shard-xpass",
                rs.discover_modules(root),
                tests_root=root,
                repo_root=repo,
                gpu=None,
                verbose=False,
            )
            self.assertNotEqual(xpass_res.returncode, 0)
            self.assertEqual(xpass_res.ran, 1)
            xpass.unlink()

            # Abrupt process crash (missing summary.json) preserves unbuffered output.
            crash = pkg / "test_crash.py"
            crash.write_text(
                "import os, sys\n"
                "def test_hard_exit():\n"
                "    sys.stderr.write('FATAL_CUDA_CRASH_MARKER\\n')\n"
                "    sys.stderr.flush()\n"
                "    os._exit(137)\n"
            )
            crash_res = rs._run_shard(
                "shard-crash",
                rs.discover_modules(root),
                tests_root=root,
                repo_root=repo,
                gpu=None,
                verbose=False,
            )
            self.assertEqual(crash_res.returncode, 137)
            self.assertEqual(crash_res.ran, 0)
            self.assertIn("FATAL_CUDA_CRASH_MARKER", crash_res.output)
            crash.write_text("import os\ndef test_early_exit(): os._exit(0)\n")
            early_exit = rs._run_shard(
                "shard-early-exit",
                rs.discover_modules(root),
                tests_root=root,
                repo_root=repo,
                gpu=None,
                verbose=False,
            )
            self.assertNotEqual(early_exit.returncode, 0, early_exit.output)
            self.assertIn("no test results", early_exit.output)
            crash.unlink()

            # Collection ImportError (pytest exit code 2) must fail the shard.
            broken = pkg / "test_broken_import.py"
            broken.write_text("import missing_module_for_ci_test_xyz\n")
            err_res = rs._run_shard(
                "shard-import-error",
                rs.discover_modules(root),
                tests_root=root,
                repo_root=repo,
                gpu=None,
                verbose=False,
            )
            self.assertNotEqual(err_res.returncode, 0)


if __name__ == "__main__":
    unittest.main()
