"""Minimal pytest plugin recording top-level test counts for ``run_suite``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


class _SummaryRecorder:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._seen: set[str] = set()
        self._skipped = 0
        self._expected_failures = 0

    def _record_skip(self, report: pytest.TestReport) -> None:
        if hasattr(report, "wasxfail"):
            self._expected_failures += 1
        else:
            self._skipped += 1

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if isinstance(report, pytest.SubtestReport):
            return
        if report.when == "call":
            self._seen.add(report.nodeid)
            if report.skipped:
                self._record_skip(report)
        elif report.when == "setup" and (report.skipped or report.failed):
            self._seen.add(report.nodeid)
            if report.skipped:
                self._record_skip(report)
        elif report.when == "teardown" and report.failed:
            self._seen.add(report.nodeid)

    def pytest_sessionfinish(self) -> None:
        payload = {
            "ran": len(self._seen),
            "skipped": self._skipped,
            "expected_failures": self._expected_failures,
        }
        tmp = self._path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(self._path)


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--sf-summary", action="store", default=None)


def pytest_configure(config: pytest.Config) -> None:
    target = config.getoption("--sf-summary")
    if target:
        config.pluginmanager.register(_SummaryRecorder(Path(target)), "_sf_summary")
