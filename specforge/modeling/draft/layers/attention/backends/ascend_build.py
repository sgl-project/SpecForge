"""Build the AscendC merge kernel for the executing NPU and CANN toolchain."""

import hashlib
import logging
import os
import platform
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

from filelock import FileLock


@lru_cache(maxsize=16)
def build_merge_library(soc: str) -> str:
    source = Path(__file__).resolve().with_name("ascend_merge.asc")
    home = os.getenv("ASCEND_HOME_PATH") or os.getenv("ASCEND_TOOLKIT_HOME")
    compiler = shutil.which("bisheng")
    if not home or not compiler:
        raise RuntimeError(
            "AscendC merge needs the CANN toolkit. Source its set_env.sh to "
            "set ASCEND_HOME_PATH and put bisheng on PATH, or select "
            "training.attention_backend=sdpa."
        )
    flags = ("-x", "asc", f"--npu-soc={soc}", "-O3", "-fPIC", "-shared")
    libdir = Path(home).resolve() / "lib64"
    try:
        key = hashlib.sha256(source.read_bytes())
        for path in (Path(compiler).resolve(), libdir / "libascendcl.so"):
            stat = path.stat()
            key.update(f"{path}:{stat.st_mtime_ns}:{stat.st_size}".encode())
        key.update(repr((flags, platform.machine())).encode())
        cache = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
        cache = cache.resolve() / "specforge" / "ascend" / key.hexdigest()[:24]
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        target = cache / "libascend_merge.so"
        if target.is_file():
            return str(target)
        with FileLock(str(target) + ".lock", timeout=300):
            if not target.is_file():
                logging.getLogger(__name__).info(
                    "Building AscendC merge for %s in %s", soc, cache
                )
                with tempfile.TemporaryDirectory(dir=cache) as tmp:
                    output = Path(tmp) / target.name
                    subprocess.run(
                        [
                            compiler,
                            *flags,
                            str(source),
                            "-o",
                            str(output),
                            f"-L{libdir}",
                            "-lascendcl",
                        ],
                        cwd=tmp,
                        check=True,
                        capture_output=True,
                        text=True,
                        timeout=240,
                    )
                    output.replace(target)
        return str(target)
    except (OSError, subprocess.SubprocessError) as exc:
        detail = getattr(exc, "stderr", None) or str(exc)
        raise RuntimeError(
            f"AscendC merge build failed: {detail}. Check the CANN toolkit and "
            "writable XDG_CACHE_HOME, or set training.attention_backend=sdpa."
        ) from exc
