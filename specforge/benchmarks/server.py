# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Launch an SGLang server for one matrix entry and tear it down afterwards."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple
from urllib.parse import urlparse

from specforge.benchmarks.client import SGLangClient
from specforge.benchmarks.config import (
    DFLASH_ALGORITHMS,
    BenchmarkConfig,
    SpeculativeConfig,
)

_BLOCK_SIZE_FLAGS: Dict[str, str] = {
    "DFLASH": "--speculative-dflash-block-size",
    "DSPARK": "--speculative-dspark-block-size",
}


def build_server_args(config: BenchmarkConfig, entry: SpeculativeConfig) -> List[str]:
    """Compose ``sglang.launch_server`` arguments for one matrix entry.

    Supports target-only baselines, EAGLE-family algorithms (``EAGLE``,
    ``EAGLE3``), and DFlash-family algorithms (``DFLASH`` / DFlash2,
    ``DSPARK``).  Anything not derived from the matrix entry comes from
    ``server.args`` and ``entry.args`` verbatim, so every SGLang flag stays
    available without being mirrored here.
    """
    host, port = _server_endpoint(config.server.base_url)
    batch_size = entry.batch_size or config.concurrency
    args = [
        "--model-path", config.model,
        "--host", host,
        "--port", str(port),
        "--cuda-graph-max-bs-decode", str(batch_size),
        "--max-running-requests", str(batch_size),
    ]  # fmt: skip
    if entry.enabled:
        draft_model = entry.draft_model or config.draft_model
        args += [
            "--speculative-algorithm", entry.algorithm,
            "--speculative-draft-model-path", draft_model,
        ]  # fmt: skip
        if entry.algorithm in DFLASH_ALGORITHMS:
            if entry.block_size is not None:
                args += [_BLOCK_SIZE_FLAGS[entry.algorithm], str(entry.block_size)]
            elif entry.draft_tokens is not None and entry.draft_tokens > 0:
                args += ["--speculative-num-draft-tokens", str(entry.draft_tokens)]
        else:
            if entry.steps is not None and entry.steps > 0:
                args += ["--speculative-num-steps", str(entry.steps)]
            if entry.topk is not None and entry.topk > 0:
                args += ["--speculative-eagle-topk", str(entry.topk)]
            if entry.draft_tokens is not None and entry.draft_tokens > 0:
                args += ["--speculative-num-draft-tokens", str(entry.draft_tokens)]
    if config.trust_remote_code:
        args.append("--trust-remote-code")
    if config.server.reasoning_parser is not None:
        args += ["--reasoning-parser", config.server.reasoning_parser]
    return args + list(config.server.args) + list(entry.args)


class ManagedServer:
    """Context manager owning one ``python -m sglang.launch_server`` process."""

    def __init__(
        self,
        client: SGLangClient,
        args: List[str],
        env: Optional[dict] = None,
        launch_timeout_seconds: float = 600.0,
        poll_seconds: float = 2.0,
    ):
        self._client = client
        self._args = args
        self._env = {**os.environ, **(env or {})}
        self._launch_timeout = launch_timeout_seconds
        self._poll_seconds = poll_seconds
        self._process: Optional[subprocess.Popen] = None
        self._pgid: Optional[int] = None
        self._signal_handlers: Dict[int, object] = {}

    @property
    def command(self) -> List[str]:
        return [sys.executable, "-m", "sglang.launch_server", *self._args]

    def _install_signal_handlers(self) -> None:
        """Translate default SIGTERM/SIGHUP into stack unwinding so stop() runs."""
        if os.name != "posix":
            return
        signals = [signal.SIGTERM]
        if hasattr(signal, "SIGHUP"):
            signals.append(signal.SIGHUP)

        def _unwind(signum, _frame):
            for installed in self._signal_handlers:
                signal.signal(installed, signal.SIG_IGN)
            raise SystemExit(128 + signum)

        for signum in signals:
            try:
                if signal.getsignal(signum) == signal.SIG_DFL:
                    self._signal_handlers[signum] = signal.signal(signum, _unwind)
            except ValueError:
                break

    def _restore_signal_handlers(self) -> None:
        for signum, previous in self._signal_handlers.items():
            signal.signal(signum, previous)
        self._signal_handlers.clear()

    def __enter__(self) -> "ManagedServer":
        host, port = _server_endpoint(self._client.base_url)
        if _is_port_listening(host, port):
            raise RuntimeError(
                f"cannot launch server: {self._client.base_url} (port {port}) "
                "is already in use by another process"
            )
        print("Launching server:", " ".join(self.command))
        self._install_signal_handlers()
        popen_kwargs = {"env": self._env}
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
        try:
            self._process = subprocess.Popen(self.command, **popen_kwargs)
            self._pgid = self._process.pid if os.name == "posix" else None
            self._wait_until_ready()
        except BaseException:
            self.stop()
            raise
        return self

    def __exit__(self, *exc_info) -> None:
        self.stop()

    def _wait_until_ready(self) -> None:
        _, port = _server_endpoint(self._client.base_url)
        deadline = time.monotonic() + self._launch_timeout
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise RuntimeError(
                    f"server exited with status {self._process.returncode} "
                    "before becoming ready"
                )
            if (
                _process_tree_owns_port(self._process.pid, port, pgid=self._pgid)
                and self._client.is_ready()
                and self._process.poll() is None
            ):
                return
            time.sleep(self._poll_seconds)
        raise TimeoutError(
            f"server did not become ready within {self._launch_timeout:.0f}s"
        )

    def stop(self) -> None:
        process = self._process
        pgid = self._pgid
        self._process = None
        self._pgid = None
        try:
            if process is None:
                return
            _terminate_tree(process.pid, pgid=pgid)
            if process.poll() is None:
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        finally:
            self._restore_signal_handlers()


def _server_endpoint(base_url: str) -> Tuple[str, int]:
    url = urlparse(base_url)
    host = url.hostname or "127.0.0.1"
    port = url.port or (443 if url.scheme == "https" else 80)
    return host, port


def _is_port_listening(host: str, port: int, timeout: float = 0.5) -> bool:
    probe_hosts = ("127.0.0.1", "::1") if host in ("0.0.0.0", "::", "") else (host,)
    for probe_host in probe_hosts:
        try:
            with socket.create_connection((probe_host, port), timeout=timeout):
                return True
        except OSError:
            continue
    return False


def _collect_managed_processes(pid: int, pgid: Optional[int] = None):
    """Collect live processes in the tree rooted at ``pid`` or in ``pgid``."""
    import psutil

    self_pid = os.getpid()
    found: Dict[int, psutil.Process] = {}

    try:
        parent = psutil.Process(pid)
        for proc in parent.children(recursive=True) + [parent]:
            if proc.pid != self_pid:
                found[proc.pid] = proc
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass

    if pgid is not None and os.name == "posix":
        for proc in psutil.process_iter(["pid"]):
            if proc.pid == self_pid or proc.pid in found:
                continue
            try:
                if os.getpgid(proc.pid) == pgid:
                    found[proc.pid] = proc
            except (
                ProcessLookupError,
                PermissionError,
                OSError,
                psutil.NoSuchProcess,
            ):
                continue

    live = []
    for proc in found.values():
        try:
            if proc.status() != psutil.STATUS_ZOMBIE:
                live.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return live


def _process_tree_owns_port(pid: int, port: int, pgid: Optional[int] = None) -> bool:
    """Return True if our launched process tree/group is listening on ``port``."""
    import psutil

    for proc in _collect_managed_processes(pid, pgid=pgid):
        try:
            get_conns = getattr(proc, "net_connections", proc.connections)
            conns = get_conns(kind="inet")
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        for conn in conns:
            if (
                conn.status == psutil.CONN_LISTEN
                and conn.laddr
                and conn.laddr.port == port
            ):
                return True
    return False


def _signal_processes(processes, pgid: Optional[int], sig: int) -> None:
    """Signal ``pgid`` once if occupied, plus any managed processes outside it."""
    import psutil

    sent_pgid = False
    outside = []
    for proc in processes:
        in_pgid = False
        if pgid is not None and os.name == "posix":
            try:
                in_pgid = os.getpgid(proc.pid) == pgid
            except (ProcessLookupError, PermissionError, OSError):
                in_pgid = False
        if in_pgid:
            if not sent_pgid:
                try:
                    os.killpg(pgid, sig)
                    sent_pgid = True
                except (ProcessLookupError, PermissionError, OSError):
                    outside.append(proc)
        else:
            outside.append(proc)

    for proc in outside:
        try:
            proc.send_signal(sig)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass


def _terminate_tree(pid: int, pgid: Optional[int] = None) -> None:
    """SIGTERM a process tree/group and its descendants, then SIGKILL stragglers."""
    import psutil

    processes = _collect_managed_processes(pid, pgid=pgid)
    if not processes:
        return

    _signal_processes(processes, pgid, signal.SIGTERM)
    _, alive = psutil.wait_procs(processes, timeout=15)

    remaining = {proc.pid: proc for proc in alive}
    for proc in _collect_managed_processes(pid, pgid=pgid):
        remaining.setdefault(proc.pid, proc)
    alive = list(remaining.values())

    if alive:
        _signal_processes(alive, pgid, signal.SIGKILL)
        psutil.wait_procs(alive, timeout=5)


__all__ = ["ManagedServer", "build_server_args"]
