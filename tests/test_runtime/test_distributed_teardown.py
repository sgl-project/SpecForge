"""Bounded distributed teardown and failed-rank exit regressions."""

import io
import os
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from specforge import cli
from specforge.distributed import Topology, _teardown_timeout_s, destroy_distributed


class DistributedTeardownTest(unittest.TestCase):
    def test_normal_teardown_runs_synchronously_on_calling_thread(self):
        caller = threading.get_ident()
        seen = []
        group_a = object()
        group_b = object()
        topology = Topology(
            tp_group=group_a,
            dp_group=group_b,
            world_group=group_b,  # aliased with dp_group; destroyed once
        )

        def record_destroy(group):
            seen.append((group, threading.get_ident()))

        with mock.patch(
            "specforge.distributed.dist.destroy_process_group",
            side_effect=record_destroy,
        ):
            clean = destroy_distributed(topology, abort=False)

        self.assertTrue(clean)
        self.assertEqual(seen, [(group_a, caller), (group_b, caller)])

    def test_abort_teardown_returns_true_when_groups_finish_in_time(self):
        aborted = []

        class _Group:
            def abort(self):
                aborted.append(True)

        topology = Topology(dp_group=_Group())
        self.assertTrue(destroy_distributed(topology, abort=True, timeout=1.0))
        self.assertEqual(aborted, [True])

    def test_abort_teardown_returns_false_when_group_blocks(self):
        release = threading.Event()
        entered = threading.Event()

        class _HangingGroup:
            def abort(self):
                entered.set()
                release.wait(timeout=5.0)

        topology = Topology(dp_group=_HangingGroup())
        try:
            clean = destroy_distributed(topology, abort=True, timeout=0.05)
            self.assertTrue(entered.is_set())
            self.assertFalse(clean)
        finally:
            release.set()

    def test_abort_teardown_shares_deadline_across_multiple_groups(self):
        release = threading.Event()

        class _HangingGroup:
            def abort(self):
                release.wait(timeout=5.0)

        topology = Topology(
            tp_group=_HangingGroup(),
            dp_group=_HangingGroup(),
            world_group=_HangingGroup(),
        )
        started = time.monotonic()
        try:
            clean = destroy_distributed(topology, abort=True, timeout=0.1)
            elapsed = time.monotonic() - started
            self.assertFalse(clean)
            # Total wait is bounded by one shared budget, not 3x per-group.
            self.assertLess(elapsed, 0.25)
        finally:
            release.set()

    def test_teardown_timeout_reads_env_and_rejects_non_positive(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(_teardown_timeout_s(), 30.0)
        with mock.patch.dict(os.environ, {"SPECFORGE_TEARDOWN_TIMEOUT_S": "12.5"}):
            self.assertEqual(_teardown_timeout_s(), 12.5)
        with mock.patch.dict(os.environ, {"SPECFORGE_TEARDOWN_TIMEOUT_S": "0"}):
            with self.assertRaises(ValueError):
                _teardown_timeout_s()


class CliTrainTeardownTest(unittest.TestCase):
    def _resolved(self):
        cfg = SimpleNamespace(
            training=SimpleNamespace(
                role="trainer",
                tp_size=1,
                sp_ulysses_size=1,
                sp_ring_size=1,
                dist_timeout=5,
                seed=0,
            ),
            deployment=SimpleNamespace(mode="local_colocated"),
            draft=SimpleNamespace(),
        )
        return SimpleNamespace(config=cfg)

    def test_train_exits_immediately_when_failure_teardown_is_unclean(self):
        stderr = io.StringIO()
        topology = Topology()
        run = mock.Mock()
        run.run.side_effect = RuntimeError("boom")
        with (
            mock.patch("specforge.distributed.init_distributed", return_value=topology),
            mock.patch(
                "specforge.distributed.destroy_distributed", return_value=False
            ) as destroy,
            mock.patch.object(cli, "_validate_world_size"),
            mock.patch("specforge.application.build_application_run", return_value=run),
            mock.patch("sys.stderr", stderr),
            mock.patch.object(os, "_exit", side_effect=SystemExit(1)) as hard_exit,
        ):
            with self.assertRaises(SystemExit) as ctx:
                cli._train(self._resolved())
        self.assertEqual(ctx.exception.code, 1)
        destroy.assert_called_once_with(topology, abort=True)
        hard_exit.assert_called_once_with(1)
        self.assertIn("RuntimeError: boom", stderr.getvalue())

    def test_train_reraises_normally_when_failure_teardown_is_clean(self):
        stderr = io.StringIO()
        topology = Topology()
        run = mock.Mock()
        run.run.side_effect = RuntimeError("boom")
        with (
            mock.patch("specforge.distributed.init_distributed", return_value=topology),
            mock.patch(
                "specforge.distributed.destroy_distributed", return_value=True
            ) as destroy,
            mock.patch.object(cli, "_validate_world_size"),
            mock.patch("specforge.application.build_application_run", return_value=run),
            mock.patch("sys.stderr", stderr),
            mock.patch.object(os, "_exit") as hard_exit,
        ):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                cli._train(self._resolved())
        destroy.assert_called_once_with(topology, abort=True)
        hard_exit.assert_not_called()
        self.assertIn("RuntimeError: boom", stderr.getvalue())

    def test_train_success_uses_non_abort_teardown_and_no_hard_exit(self):
        topology = Topology()
        run = mock.Mock()
        run.run.return_value = 0
        with (
            mock.patch("specforge.distributed.init_distributed", return_value=topology),
            mock.patch(
                "specforge.distributed.destroy_distributed", return_value=True
            ) as destroy,
            mock.patch.object(cli, "_validate_world_size"),
            mock.patch("specforge.application.build_application_run", return_value=run),
            mock.patch.object(os, "_exit") as hard_exit,
        ):
            self.assertEqual(cli._train(self._resolved()), 0)
        destroy.assert_called_once_with(topology, abort=False)
        hard_exit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
