"""Lossless parallel test runner for SpecForge CI.

Discovers test modules with the same package-walk contract as
``python -m unittest discover -s ./tests -p "test_*.py"`` and executes each
shard through ``pytest`` so both ``unittest.TestCase`` suites and native
``pytest`` tests run seamlessly under one scheduler:

- ``exclusive_gpu``: heavy single-GPU modules (e.g., launching a full SGLang
  server with ``--mem-frac=0.8``) run alone on a dedicated GPU.
- ``parallel``: lightweight unit/CPU/single-GPU modules run in size-balanced,
  alphabetically-ordered ``pytest`` shards across worker processes.
- ``multi_gpu``: modules calling ``device_count()`` or importing multi-rank CUDA
  trajectories run in Wave 2 across balanced concurrent shards with all GPUs
  visible (keeping co-located trajectory/conformance modules in one shard).

Any test module may explicitly declare ``CI_TIER = "parallel" | "exclusive_gpu"
| "multi_gpu"`` at top level to override automatic AST classification.
"""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import os
import queue
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

VALID_TIERS = ("parallel", "exclusive_gpu", "multi_gpu")
_PYTEST_NO_TESTS_COLLECTED = 5

# Trajectory recording is reused by conformance MutationTest when run in one process.
_COLOCATED_MULTI_GPU = {
    "test_runtime.test_trajectories": 0,
    "test_runtime.test_conformance": 1,
}


@dataclass(frozen=True)
class TestModule:
    name: str
    path: Path
    size: int
    tier: str


@dataclass(frozen=True)
class ShardResult:
    label: str
    gpu: str
    modules: tuple[str, ...]
    returncode: int
    duration: float
    ran: int
    skipped: int
    expected_failures: int
    output: str


def discover_modules(tests_root: Path, pattern: str = "test_*.py") -> list[TestModule]:
    """Discover test modules matching ``unittest discover -s tests -p test_*.py``."""
    tests_root = tests_root.resolve()
    modules: list[TestModule] = []

    def walk(directory: Path, prefix: str) -> None:
        for entry in sorted(directory.iterdir()):
            if entry.is_dir():
                if (entry / "__init__.py").is_file():
                    sub_prefix = f"{prefix}.{entry.name}" if prefix else entry.name
                    walk(entry, sub_prefix)
            elif entry.is_file() and entry.match(pattern):
                stem = entry.stem
                mod_name = f"{prefix}.{stem}" if prefix else stem
                modules.append(
                    TestModule(
                        name=mod_name,
                        path=entry,
                        size=entry.stat().st_size,
                        tier=classify_module(entry),
                    )
                )

    walk(tests_root, "")
    return modules


def classify_module(path: Path) -> str:
    """Classify a test module into ``parallel``, ``exclusive_gpu``, or ``multi_gpu``."""
    source = path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(source, filename=str(path))

    # 1. Explicit module-level override: CI_TIER = "..."
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == "CI_TIER"
                    and isinstance(node.value, ast.Constant)
                    and isinstance(node.value.value, str)
                ):
                    tier = node.value.value
                    if tier not in VALID_TIERS:
                        raise ValueError(
                            f"{path}: invalid CI_TIER={tier!r}; expected one of {VALID_TIERS}"
                        )
                    return tier

    # 2. Conservative AST detection for multi-GPU CUDA tests.
    #    Promoting any module that checks device_count or imports trajectories /
    #    init_rank_distributed guarantees no >=2-GPU test is ever silently skipped
    #    in a single-GPU worker.
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "device_count"
        ):
            return "multi_gpu"
        if isinstance(node, ast.Attribute) and node.attr == "init_rank_distributed":
            return "multi_gpu"
        if isinstance(node, ast.Name) and node.id == "init_rank_distributed":
            return "multi_gpu"
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.endswith("trajectories"):
                return "multi_gpu"
            if any(alias.name == "init_rank_distributed" for alias in node.names):
                return "multi_gpu"

    # 3. Heavy single-GPU live inference server tests (non-env-gated).
    if "sglang.launch_server" in source and "execute_shell_command" in source:
        return "exclusive_gpu"

    return "parallel"


def build_shards(
    modules: Sequence[TestModule], num_shards: int
) -> list[list[TestModule]]:
    """Pack modules into size-balanced shards while keeping alphabetical order inside each shard."""
    if not modules:
        return []
    count = max(1, min(num_shards, len(modules)))
    buckets: list[list[TestModule]] = [[] for _ in range(count)]
    totals = [0] * count
    # Longest-processing-time (file-size proxy) first balances worker completion times.
    for mod in sorted(modules, key=lambda m: (-m.size, m.name)):
        idx = min(range(count), key=totals.__getitem__)
        buckets[idx].append(mod)
        totals[idx] += mod.size
    # Preserve alphabetical order inside each shard (matching unittest discover).
    for bucket in buckets:
        bucket.sort(key=lambda m: m.name)
    # Schedule heaviest shards first so long tails start at t=0.
    buckets.sort(key=lambda b: -sum(m.size for m in b))
    return buckets


def build_multi_gpu_shards(
    modules: Sequence[TestModule], num_shards: int
) -> list[list[TestModule]]:
    """Split multi-GPU modules into balanced shards while keeping co-located modules together."""
    if not modules:
        return []
    colocated = sorted(
        (m for m in modules if m.name in _COLOCATED_MULTI_GPU),
        key=lambda m: _COLOCATED_MULTI_GPU[m.name],
    )
    others = [m for m in modules if m.name not in _COLOCATED_MULTI_GPU]
    if num_shards <= 1 or not others:
        return [colocated + sorted(others, key=lambda m: m.name)]
    if not colocated:
        return build_shards(others, num_shards=num_shards)
    # Keep co-located trajectory/conformance modules together in shard 0 so
    # conformance reuses the in-process trajectory recording, and balance the
    # remaining multi-GPU modules across the other shard(s).
    other_shards = build_shards(others, num_shards=num_shards - 1)
    return [colocated, *other_shards]


def _visible_gpus() -> list[str]:
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is not None:
        devs = [d.strip() for d in env.split(",") if d.strip()]
        return devs
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return [line.strip() for line in out.splitlines() if line.strip()]
    except Exception:
        return []


def _parse_junit_xml(junit_path: Path) -> tuple[int, int, int]:
    """Extract (ran, skipped, expected_failures) from a pytest JUnit XML report."""
    if not junit_path.is_file():
        return 0, 0, 0
    root = ET.parse(junit_path).getroot()
    ran = sum(int(suite.attrib["tests"]) for suite in root.iter("testsuite"))
    skipped = 0
    xfail = 0
    for tag in root.iter("skipped"):
        if tag.attrib.get("type") == "pytest.xfail":
            xfail += 1
        else:
            skipped += 1
    return ran, skipped, xfail


def _build_pytest_command(
    modules: Sequence[TestModule],
    *,
    repo_root: Path,
    junit_path: Path,
    verbose: bool,
) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-p",
        "no:cacheprovider",
        f"--rootdir={repo_root}",
        f"--junitxml={junit_path}",
    ]
    if verbose:
        cmd.append("-v")
    cmd.extend(str(m.path) for m in modules)
    return cmd


def _run_shard(
    label: str,
    modules: Sequence[TestModule],
    *,
    tests_root: Path,
    repo_root: Path,
    gpu: str | None,
    verbose: bool,
) -> ShardResult:
    start = time.monotonic()
    mod_names = tuple(m.name for m in modules)

    with tempfile.TemporaryDirectory(prefix=f"sf_ci_{label}_") as tmpdir:
        junit_path = Path(tmpdir) / "junit.xml"
        cmd = _build_pytest_command(
            modules,
            repo_root=repo_root,
            junit_path=junit_path,
            verbose=verbose,
        )
        env = os.environ.copy()
        env["TMPDIR"] = tmpdir
        # Keep both repo_root and tests_root on PYTHONPATH to match `unittest discover -s ./tests`.
        existing_pp = env.get("PYTHONPATH", "")
        pp_parts = [str(repo_root), str(tests_root)]
        if existing_pp:
            pp_parts.append(existing_pp)
        env["PYTHONPATH"] = os.pathsep.join(pp_parts)
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = gpu

        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        ran, skipped, xfail = _parse_junit_xml(junit_path)

    elapsed = time.monotonic() - start
    returncode = 0 if proc.returncode == _PYTEST_NO_TESTS_COLLECTED else proc.returncode
    return ShardResult(
        label=label,
        gpu=gpu if gpu is not None else "all",
        modules=mod_names,
        returncode=returncode,
        duration=elapsed,
        ran=ran,
        skipped=skipped,
        expected_failures=xfail,
        output=proc.stdout,
    )


def _print_result(res: ShardResult) -> None:
    status = "OK" if res.returncode == 0 else f"FAILED (rc={res.returncode})"
    extra = []
    if res.skipped:
        extra.append(f"skipped={res.skipped}")
    if res.expected_failures:
        extra.append(f"xfail={res.expected_failures}")
    suffix = f" ({', '.join(extra)})" if extra else ""
    print(
        f"[ci_suite] {res.label} [gpu={res.gpu}]: {status} — "
        f"{res.ran} tests across {len(res.modules)} module(s) in {res.duration:.1f}s{suffix}",
        flush=True,
    )
    if res.returncode != 0:
        print(f"--- BEGIN FAILURE LOG: {res.label} ---", flush=True)
        print(res.output, flush=True)
        print(f"--- END FAILURE LOG: {res.label} ---", flush=True)


def run_suite(
    tests_root: Path,
    *,
    workers: int = 4,
    shards_per_worker: int = 8,
    multi_gpu_workers: int = 2,
    verbose: bool = False,
    dry_run: bool = False,
) -> int:
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if shards_per_worker < 1:
        raise ValueError(f"shards_per_worker must be >= 1, got {shards_per_worker}")
    if multi_gpu_workers < 1:
        raise ValueError(f"multi_gpu_workers must be >= 1, got {multi_gpu_workers}")

    repo_root = tests_root.resolve().parent
    modules = discover_modules(tests_root)
    by_tier = {tier: [m for m in modules if m.tier == tier] for tier in VALID_TIERS}

    gpus = _visible_gpus()
    parallel_shards = build_shards(
        by_tier["parallel"],
        num_shards=workers * shards_per_worker,
    )
    multi_gpu_shards = build_multi_gpu_shards(
        by_tier["multi_gpu"],
        num_shards=multi_gpu_workers,
    )

    print(
        f"[ci_suite] Discovered {len(modules)} modules "
        f"(parallel={len(by_tier['parallel'])} in {len(parallel_shards)} shards, "
        f"exclusive_gpu={len(by_tier['exclusive_gpu'])}, "
        f"multi_gpu={len(by_tier['multi_gpu'])} in {len(multi_gpu_shards)} shards) "
        f"| visible_gpus={gpus}",
        flush=True,
    )

    if dry_run:
        for tier in VALID_TIERS:
            print(
                f"  [{tier}] ({len(by_tier[tier])}): {[m.name for m in by_tier[tier]]}"
            )
        for idx, shard in enumerate(parallel_shards):
            print(
                f"  [shard-{idx}] ({len(shard)} modules, {sum(m.size for m in shard)} bytes)"
            )
        for idx, shard in enumerate(multi_gpu_shards):
            print(
                f"  [multi-gpu-{idx}] ({len(shard)} modules): {[m.name for m in shard]}"
            )
        return 0

    wall_start = time.monotonic()
    results: list[ShardResult] = []

    # Wave 1: run exclusive_gpu modules on dedicated GPU 1 (when >=2 GPUs) in parallel
    # with `workers` parallel shard workers on GPU 0 (or across all GPUs if no exclusive work).
    shard_queue: queue.Queue[tuple[str, list[TestModule]]] = queue.Queue()
    for idx, shard in enumerate(parallel_shards):
        shard_queue.put((f"shard-{idx}", shard))

    def drain_parallel(gpu_id: str | None) -> list[ShardResult]:
        local: list[ShardResult] = []
        while True:
            try:
                label, shard = shard_queue.get_nowait()
            except queue.Empty:
                break
            res = _run_shard(
                label,
                shard,
                tests_root=tests_root,
                repo_root=repo_root,
                gpu=gpu_id,
                verbose=verbose,
            )
            _print_result(res)
            local.append(res)
        return local

    def run_exclusive(gpu_id: str | None, *, helper_workers: int) -> list[ShardResult]:
        local: list[ShardResult] = []
        for idx, mod in enumerate(by_tier["exclusive_gpu"]):
            res = _run_shard(
                f"exclusive-{idx}-{mod.name}",
                [mod],
                tests_root=tests_root,
                repo_root=repo_root,
                gpu=gpu_id,
                verbose=verbose,
            )
            _print_result(res)
            local.append(res)
        if helper_workers > 0:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=helper_workers
            ) as helper_pool:
                futs = [
                    helper_pool.submit(drain_parallel, gpu_id)
                    for _ in range(helper_workers)
                ]
                for fut in concurrent.futures.as_completed(futs):
                    local.extend(fut.result())
        return local

    has_exclusive = bool(by_tier["exclusive_gpu"])
    if len(gpus) >= 2 and has_exclusive:
        # Dedicate GPU 1 to exclusive_gpu modules; run parallel workers on GPU 0.
        # Once exclusive_gpu finishes, GPU 1 helps drain any remaining parallel shards.
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers + 1) as pool:
            futs = [pool.submit(run_exclusive, gpus[1], helper_workers=workers)]
            futs.extend(pool.submit(drain_parallel, gpus[0]) for _ in range(workers))
            for fut in concurrent.futures.as_completed(futs):
                results.extend(fut.result())
    else:
        # Single-GPU or CPU host, or no exclusive_gpu modules.
        if has_exclusive:
            results.extend(run_exclusive(gpus[0] if gpus else None, helper_workers=0))
        if parallel_shards:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [
                    pool.submit(
                        drain_parallel,
                        gpus[i % len(gpus)] if gpus else None,
                    )
                    for i in range(workers)
                ]
                for fut in concurrent.futures.as_completed(futs):
                    results.extend(fut.result())

    # Wave 2: multi-GPU modules run with all visible GPUs across balanced shards.
    if multi_gpu_shards:
        all_gpus = ",".join(gpus) if gpus else None
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=len(multi_gpu_shards)
        ) as pool:
            futs = [
                pool.submit(
                    _run_shard,
                    f"multi-gpu-{idx}",
                    shard,
                    tests_root=tests_root,
                    repo_root=repo_root,
                    gpu=all_gpus,
                    verbose=verbose,
                )
                for idx, shard in enumerate(multi_gpu_shards)
            ]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                _print_result(res)
                results.append(res)

    total_wall = time.monotonic() - wall_start
    total_ran = sum(r.ran for r in results)
    total_skipped = sum(r.skipped for r in results)
    total_xfail = sum(r.expected_failures for r in results)
    failed = [r for r in results if r.returncode != 0]

    print(
        f"\n[ci_suite] SUMMARY: Ran {total_ran} tests across {len(modules)} modules "
        f"in {total_wall:.1f}s (skipped={total_skipped}, expected failures={total_xfail}, "
        f"failed_shards={len(failed)})",
        flush=True,
    )
    return 1 if failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run SpecForge test suite in parallel."
    )
    parser.add_argument("--tests-root", type=Path, default=Path("tests"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--shards-per-worker", type=int, default=8)
    parser.add_argument("--multi-gpu-workers", type=int, default=2)
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    return run_suite(
        args.tests_root,
        workers=args.workers,
        shards_per_worker=args.shards_per_worker,
        multi_gpu_workers=args.multi_gpu_workers,
        verbose=args.verbose,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    raise SystemExit(main())
