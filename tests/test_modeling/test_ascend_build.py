"""Exercise the AscendC build cache without requiring an NPU or CANN."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from specforge.modeling.draft.layers.attention.backends import ascend_build


class TestAscendBuild(unittest.TestCase):
    def setUp(self):
        build = ascend_build.build_merge_library
        build.cache_clear()
        self.addCleanup(build.cache_clear)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        (self.home / "lib64").mkdir()
        (self.home / "lib64/libascendcl.so").touch()
        compiler = self.home / "bisheng"
        compiler.touch(mode=0o755)
        self.enterContext(
            patch.dict(
                os.environ,
                ASCEND_HOME_PATH=tmp.name,
                XDG_CACHE_HOME=tmp.name,
                PATH=tmp.name,
            )
        )

    def test_cache_and_toolchain_change(self):
        def compile_kernel(args, **kwargs):
            Path(args[args.index("-o") + 1]).write_bytes(b"kernel")

        build = ascend_build.build_merge_library
        with patch.object(subprocess, "run", side_effect=compile_kernel) as run:
            path = build()
            self.assertEqual(Path(path).read_bytes(), b"kernel")
            build.cache_clear()
            self.assertEqual(build(), path)
            run.assert_called_once()
            os.utime(self.home / "bisheng", (1, 1))
            build.cache_clear()
            changed = build()
            self.assertNotEqual(changed, path)
            self.assertEqual(run.call_count, 2)
            # Reproducible images may preserve the timestamp across upgrades.
            (self.home / "bisheng").write_bytes(b"new compiler")
            os.utime(self.home / "bisheng", (1, 1))
            build.cache_clear()
            self.assertNotEqual(build(), changed)
            self.assertEqual(run.call_count, 3)

    def test_failure_does_not_publish(self):
        error = subprocess.CalledProcessError(1, "bisheng", stderr="bad compiler")
        with patch.object(subprocess, "run", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "bad compiler"):
                ascend_build.build_merge_library()
        self.assertFalse(list(self.home.rglob("libascend_merge.so")))

    def test_missing_toolkit(self):
        with patch.dict(os.environ, PATH=""):
            with self.assertRaisesRegex(RuntimeError, "set_env.sh"):
                ascend_build.build_merge_library()
