"""Exercise CI cache snapshots and FA installation without downloading packages."""

import json
import os
import shlex
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github/workflows/test.yaml"
ENSURE_FA = ROOT / ".github/workflows/scripts/ensure_flash_attention.sh"
CI_CACHE = ROOT / ".github/workflows/scripts/ci_cache.sh"


class CIDependencyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cache = self.root / "persistent cache"
        self.cache.mkdir()
        self.model_cache = self.root / "model_cache"
        self.modules = self.root / "modules"
        self.modules.mkdir()
        self.bin = self.root / "bin"
        self.bin.mkdir()
        # A relocated Python symlink can lose the interpreter's virtualenv.
        python = self.bin / "python"
        python.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
        python.chmod(0o755)
        self.job = yaml.safe_load(WORKFLOW.read_text())["jobs"]["unit-test"]
        self.steps = {step["name"]: step for step in self.job["steps"]}
        self.github_env = self.root / "github_env"
        self.env = {
            **os.environ,
            "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}",
            "PYTHONPATH": str(self.modules),
            "SPECFORGE_CI_CACHE": str(self.cache),
            "SPECFORGE_MODEL_CACHE": str(self.model_cache),
            "TORCH_VERSION": self.job["env"]["TORCH_VERSION"],
            "FLASH_ATTN_VERSION": self.job["env"]["FLASH_ATTN_VERSION"],
            "SGLANG_COMMIT": self.job["env"]["SGLANG_COMMIT"],
            "GITHUB_ENV": str(self.github_env),
            "TEST_ROOT": str(self.root),
        }

    def run_shell(self, script, *, env=None):
        return subprocess.run(
            ["bash", "-ec", script],
            cwd=self.root,
            env=env or self.env,
            capture_output=True,
            text=True,
        )

    def run_step(self, name, *, env=None):
        result = self.run_shell(self.steps[name]["run"], env=env)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def run_ci_cache(self, subcommand, *, extra_env=None, check=True):
        self.github_env.write_text("")
        env = {**self.env, **(extra_env or {})}
        result = subprocess.run(
            ["bash", str(CI_CACHE), subcommand],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
        )
        if check:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        exported = {}
        for line in self.github_env.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                exported[k] = v
        return result, exported

    def setup_fa(self):
        # Fake uv manages only fixture metadata, not the host's real FA install.
        (self.modules / "sitecustomize.py").write_text(
            "import os\n"
            "from importlib import metadata\n"
            "original = metadata.distributions\n"
            "def distributions(**kwargs):\n"
            "    if kwargs.get('name') == 'flash-attn':\n"
            "        kwargs['path'] = [os.path.dirname(__file__)]\n"
            "    return original(**kwargs)\n"
            "metadata.distributions = distributions\n"
        )
        (self.modules / "torch.py").write_text(
            "import os\n"
            "__version__ = os.environ.get('TEST_TORCH', '2.13.0+cu130')\n"
            "class version: cuda = os.environ.get('TEST_CUDA', '13.0')\n"
            "class _C: _GLIBCXX_USE_CXX11_ABI = True\n"
        )
        transformers = self.modules / "transformers"
        transformers.mkdir()
        (transformers / "__init__.py").touch()
        (transformers / "modeling_flash_attention_utils.py").write_text(
            "import os\nfrom pathlib import Path\n"
            "def lazy_import_flash_attention(backend):\n"
            "    assert backend == 'flash_attention_2'\n"
            "    if not (Path(os.environ['TEST_ROOT']) / 'ready').exists():\n"
            "        raise ImportError('undefined symbol: test_abi')\n"
        )
        uv = self.bin / "uv"
        uv.write_text(
            f"#!{sys.executable}\n"
            + textwrap.dedent(
                """\
                import json
                import os
                import shutil
                import sys
                from pathlib import Path

                root = Path(os.environ["TEST_ROOT"])
                modules = root / "modules"
                cache = Path(os.environ["UV_CACHE_DIR"])
                version = os.environ["FLASH_ATTN_VERSION"]
                with (root / "calls").open("a") as log:
                    log.write(json.dumps({"args": sys.argv[1:], "cache": str(cache)}) + "\\n")
                if sys.argv[2] == "uninstall":
                    for entry in modules.glob("flash_attn-*.dist-info"):
                        shutil.rmtree(entry)
                else:
                    metadata = modules / f"flash_attn-{version}.dist-info"
                    metadata.mkdir(exist_ok=True)
                    (metadata / "METADATA").write_text(
                        f"Name: flash-attn\\nVersion: {version}\\n")
                    if not os.environ.get("TEST_ABI_FAIL"):
                        (root / "ready").touch()
                """
            )
        )
        uv.chmod(0o755)
        # curl serves the PyPI JSON and an sdist tarball whose setup.py builds a
        # real (trivial) wheel once the CI script patches its -std flag.
        curl = self.bin / "curl"
        curl.write_text(
            f"#!{sys.executable}\n"
            + textwrap.dedent(
                """\
                import io
                import json
                import os
                import sys
                import tarfile

                args = sys.argv[1:]
                if "-o" not in args:
                    print(json.dumps({"urls": [{
                        "packagetype": "sdist",
                        "url": "https://files.example.invalid/flash_attn.tar.gz",
                    }]}))
                    sys.exit(0)
                out = args[args.index("-o") + 1]
                version = os.environ["FLASH_ATTN_VERSION"]
                payload = (
                    "import os, sys\\n"
                    "# flags: -std=c++17\\n"
                    "if os.environ.get('TEST_INSTALL_FAIL'):\\n"
                    "    sys.exit(1)\\n"
                    "src = open(__file__).read()\\n"
                    "assert '-std=' + 'c++17' not in src, \\"setup.py not patched\\"\\n"
                    "from setuptools import setup\\n"
                    "setup(name='flash-attn', version=os.environ['FLASH_ATTN_VERSION'])\\n"
                ).encode()
                with tarfile.open(out, "w:gz") as tar:
                    info = tarfile.TarInfo(f"flash_attn-{version}/setup.py")
                    info.size = len(payload)
                    tar.addfile(info, io.BytesIO(payload))
                """
            )
        )
        curl.chmod(0o755)

    def run_fa(self, success=True):
        result = subprocess.run(
            ["bash", str(ENSURE_FA)],
            cwd=self.root,
            env=self.env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)

    def calls(self):
        return [
            json.loads(line) for line in (self.root / "calls").read_text().splitlines()
        ]

    def test_keyed_cache_restore_commit_hit_and_prune(self):
        (self.root / "pyproject.toml").write_text("[project]\nname = 'specforge'\n")
        # 1. Cold miss: stages in .staging.*, symlinks ./cache -> model_cache.
        _, exported = self.run_ci_cache("restore")
        self.assertEqual(exported["CI_ENV_HIT"], "0")
        self.assertTrue((self.root / "cache").is_symlink())
        self.assertEqual((self.root / "cache").resolve(), self.model_cache.resolve())
        staging = Path(exported["CI_STAGING_DIR"])
        for env_name in ("sf", "sf-capture"):
            (staging / env_name).mkdir()
            (staging / env_name / "marker").write_text(env_name)
        self.run_ci_cache("commit", extra_env=exported)
        first_env = Path(exported["CI_ENV_DIR"])
        self.assertTrue((first_env / ".ready").is_file())
        self.assertTrue((self.root / "sf").is_symlink())
        self.assertEqual((self.root / "sf").resolve(), (first_env / "sf").resolve())

        # 2. Second restore with identical inputs is a zero-copy hit.
        _, hit_exported = self.run_ci_cache("restore")
        self.assertEqual(hit_exported["CI_ENV_HIT"], "1")
        self.assertEqual(hit_exported["CI_ENV_DIR"], str(first_env))
        self.run_ci_cache("commit", extra_env=hit_exported)

        # 3. Changing pyproject.toml creates a new keyed env without touching first_env.
        (self.root / "pyproject.toml").write_text("[project]\nname = 'specforge-v2'\n")
        _, miss2 = self.run_ci_cache("restore")
        self.assertEqual(miss2["CI_ENV_HIT"], "0")
        self.assertNotEqual(miss2["CI_ENV_DIR"], str(first_env))
        self.run_ci_cache("commit", extra_env=miss2)
        self.assertTrue((first_env / ".ready").is_file())
        self.assertTrue((Path(miss2["CI_ENV_DIR"]) / ".ready").is_file())

        # 4. A third distinct key prunes the oldest env when SPECFORGE_CI_MAX_ENVS=2.
        (self.root / "pyproject.toml").write_text("[project]\nname = 'specforge-v3'\n")
        _, miss3 = self.run_ci_cache("restore")
        self.run_ci_cache(
            "commit",
            extra_env={**miss3, "SPECFORGE_CI_MAX_ENVS": "2"},
        )
        ready_envs = list((self.cache / "envs").glob("*/.ready"))
        self.assertEqual(len(ready_envs), 2)

    def test_failed_commit_preserves_previous_snapshot(self):
        (self.root / "pyproject.toml").write_text("[project]\nname = 'specforge'\n")
        _, exported = self.run_ci_cache("restore")
        staging = Path(exported["CI_STAGING_DIR"])
        for env_name in ("sf", "sf-capture"):
            (staging / env_name).mkdir()
        self.run_ci_cache("commit", extra_env=exported)
        valid_env = Path(exported["CI_ENV_DIR"])

        # A failed build on a new dependency key must clean staging and keep valid_env.
        (self.root / "pyproject.toml").write_text("[project]\nname = 'broken'\n")
        _, broken = self.run_ci_cache("restore")
        broken_staging = Path(broken["CI_STAGING_DIR"])
        # Simulate failed install leaving sf missing.
        for env_name in ("sf", "sf-capture"):
            if (broken_staging / env_name).exists():
                import shutil

                shutil.rmtree(broken_staging / env_name)
        res, _ = self.run_ci_cache("commit", extra_env=broken, check=False)
        self.assertNotEqual(res.returncode, 0)
        self.assertTrue((valid_env / ".ready").is_file())
        self.assertFalse(broken_staging.exists())

    def test_fa_install_then_healthy_environment_skips_install(self):
        self.setup_fa()
        self.run_fa()
        calls = self.calls()
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["args"], ["pip", "uninstall", "flash-attn"])
        install = calls[1]
        self.assertEqual(install["args"][:2], ["pip", "install"])
        self.assertTrue(install["args"][-1].endswith(".whl"))
        self.assertIn("--no-deps", install["args"])
        self.run_fa()
        self.assertEqual(self.calls(), calls)

    def test_abi_failure_repairs_then_rechecks(self):
        self.setup_fa()
        self.run_fa()
        (self.root / "ready").unlink()
        self.run_fa()
        self.assertEqual(len(self.calls()), 4)
        self.assertEqual(self.calls()[1]["cache"], self.calls()[3]["cache"])

    def test_duplicate_metadata_requires_repair_even_if_import_works(self):
        self.setup_fa()
        self.run_fa()
        old = self.modules / "flash_attn-2.8.3.post1.dist-info"
        old.mkdir()
        (old / "METADATA").write_text("Name: flash-attn\nVersion: 2.8.3.post1\n")
        self.run_fa()
        self.assertEqual(len(self.calls()), 4)
        self.assertFalse(old.exists())

    def test_build_cache_changes_with_torch_cuda_and_fa(self):
        self.setup_fa()
        self.run_fa()
        keys = {self.calls()[-1]["cache"]}
        for name, value in (
            ("TEST_TORCH", "2.13.1+cu130"),
            ("TEST_CUDA", "13.1"),
            ("FLASH_ATTN_VERSION", "2.8.4"),
        ):
            self.env[name] = value
            (self.root / "ready").unlink()
            self.run_fa()
            keys.add(self.calls()[-1]["cache"])
        self.assertEqual(len(keys), 4)

    def test_install_or_final_abi_failure_stops_ci(self):
        self.setup_fa()
        self.env["TEST_INSTALL_FAIL"] = "1"
        self.run_fa(success=False)
        del self.env["TEST_INSTALL_FAIL"]
        self.env["TEST_ABI_FAIL"] = "1"
        self.run_fa(success=False)

    def test_workflow_orders_install_check_and_snapshot_before_tests(self):
        workflow = yaml.safe_load(WORKFLOW.read_text())
        self.assertEqual(list(workflow["jobs"]), ["unit-test"])
        names = list(self.steps)
        ordered = [
            "Restore cache",
            "Install dependencies",
            "Install pinned plugin capture environment",
            "Ensure FlashAttention ABI",
            "Save dependency cache",
            "Run live server-capture numerics gate",
            "Run test",
            "Prune stale Docker networks",
        ]
        self.assertEqual(sorted(ordered, key=names.index), ordered)
        self.assertNotIn("flash-attn", self.steps["Install dependencies"]["run"])
        self.assertNotIn("Save cache", self.steps)

    def test_both_environments_install_ci_pin_without_package_manifest(self):
        uv = self.bin / "uv"
        uv.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "with (Path(os.environ['TEST_ROOT']) / 'calls').open('a') as log:\n"
            "    log.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        )
        uv.chmod(0o755)
        for environment in ("sf", "sf-capture"):
            bin_dir = self.root / environment / "bin"
            bin_dir.mkdir(parents=True)
            (bin_dir / "activate").touch()
            # Stub only the capture environment's post-install import check.
            python = bin_dir / "python"
            python.write_text("#!/bin/sh\nexit 0\n")
            python.chmod(0o755)
        miss_env = {**self.env, "CI_ENV_HIT": "0", "CI_VENV_ROOT": str(self.root)}
        self.run_step("Install dependencies", env=miss_env)
        self.run_step("Install pinned plugin capture environment", env=miss_env)
        requirement = (
            "sglang @ git+https://github.com/sgl-project/sglang.git@"
            f"{self.env['SGLANG_COMMIT']}#subdirectory=python"
        )
        all_calls = self.calls()
        self.assertTrue(
            any(
                "pytest>=9,<10" in args and f"{self.root}/sf/bin/python" in args
                for args in all_calls
            ),
            "Install dependencies must install pytest into the sf CI environment",
        )
        installs = [args for args in all_calls if requirement in args]
        self.assertEqual(len(installs), 2)
        self.assertIn(".", installs[0])
        self.assertIn(f"{self.root}/sf-capture/bin/python", installs[1])

        # On cache hit, Install dependencies only reinstalls the current checkout.
        (self.root / "calls").unlink()
        hit_env = {**self.env, "CI_ENV_HIT": "1", "CI_VENV_ROOT": str(self.root)}
        self.run_step("Install dependencies", env=hit_env)
        hit_calls = self.calls()
        self.assertEqual(len(hit_calls), 1)
        self.assertIn("--no-deps", hit_calls[0])
        self.assertIn(".", hit_calls[0])

    def test_cuda_image_installs_ci_sglang_pin(self):
        dockerfile = (ROOT / "docker/Dockerfile").read_text()
        lines = dockerfile.splitlines()
        self.assertIn(f"ARG SGLANG_COMMIT={self.job['env']['SGLANG_COMMIT']}", lines)
        rust_toolchain = self.steps["Install capture server Rust toolchain"]["with"][
            "toolchain"
        ]
        self.assertIn(f"ARG RUST_TOOLCHAIN={rust_toolchain}", lines)
        self.assertIn("-e .", dockerfile)
        self.assertIn("-e ./plugins/sglang-spec-capture", dockerfile)


if __name__ == "__main__":
    unittest.main()
