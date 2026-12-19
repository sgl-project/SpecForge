# coding=utf-8
"""Typed profiler-window lifecycle for the unified trainer."""

import tempfile
import unittest
from unittest import mock

from specforge.training.profiling import ProfilingOptions, StepProfiler


class _FakeProfiler:
    def __init__(self):
        self.started = 0
        self.stopped = 0
        self.exported = []

    def start(self):
        self.started += 1

    def stop(self):
        self.stopped += 1

    def export_chrome_trace(self, path):
        self.exported.append(path)


class ProfilingTest(unittest.TestCase):
    def test_window_starts_before_requested_step_and_exports_after_length(self):
        fake = _FakeProfiler()
        with tempfile.TemporaryDirectory() as output_dir:
            profiler = StepProfiler(
                ProfilingOptions(
                    enabled=True,
                    start_step=2,
                    num_steps=3,
                    record_shapes=True,
                ),
                output_dir=output_dir,
            )
            with (
                mock.patch("torch.cuda.is_available", return_value=False),
                mock.patch("torch.npu", None, create=True),
                mock.patch("torch.profiler.profile", return_value=fake) as build,
            ):
                profiler.before_micro_step(1)
                profiler.before_micro_step(2)
                profiler.before_micro_step(2)
                profiler.after_optimizer_step(4)
                self.assertEqual(fake.stopped, 0)
                profiler.after_optimizer_step(5)

        self.assertEqual(fake.started, 1)
        self.assertEqual(fake.stopped, 1)
        self.assertEqual(len(fake.exported), 1)
        self.assertEqual(profiler.output_path, fake.exported[0])
        self.assertIn("profile_rank", profiler.output_path)
        self.assertTrue(build.call_args.kwargs["record_shapes"])

    def test_close_exports_a_partial_window_exactly_once(self):
        fake = _FakeProfiler()
        with tempfile.TemporaryDirectory() as output_dir:
            profiler = StepProfiler(
                ProfilingOptions(enabled=True, start_step=0, num_steps=4),
                output_dir=output_dir,
            )
            with (
                mock.patch("torch.cuda.is_available", return_value=False),
                mock.patch("torch.npu", None, create=True),
                mock.patch("torch.profiler.profile", return_value=fake),
            ):
                profiler.before_micro_step(0)
                profiler.close(1)
                profiler.close(1)

        self.assertEqual(fake.started, 1)
        self.assertEqual(fake.stopped, 1)
        self.assertEqual(len(fake.exported), 1)

    def test_resume_inside_window_profiles_the_remaining_steps(self):
        fake = _FakeProfiler()
        with tempfile.TemporaryDirectory() as output_dir:
            profiler = StepProfiler(
                ProfilingOptions(enabled=True, start_step=2, num_steps=4),
                output_dir=output_dir,
            )
            with (
                mock.patch("torch.cuda.is_available", return_value=False),
                mock.patch("torch.npu", None, create=True),
                mock.patch("torch.profiler.profile", return_value=fake),
            ):
                profiler.before_micro_step(4)
                profiler.after_optimizer_step(6)

        self.assertEqual(fake.started, 1)
        self.assertEqual(fake.stopped, 1)

    def test_npu_profiler_captures_cpu_and_npu_activities(self):
        import gzip
        import json
        import os
        import sys
        from types import ModuleType, SimpleNamespace

        import torch

        class _FakeNPUProfiler(_FakeProfiler):
            def export_chrome_trace(self, path):
                if not path.endswith(".json"):
                    raise ValueError("output_path must be a json file")
                super().export_chrome_trace(path)
                with open(path, "w", encoding="utf-8") as handle:
                    json.dump({"traceEvents": [{"name": "aclnnMatmul"}]}, handle)

        fake = _FakeNPUProfiler()
        fake_activities = SimpleNamespace(CPU="cpu_act", NPU="npu_act")
        build = mock.Mock(return_value=fake)
        fake_torch_npu = ModuleType("torch_npu")
        fake_torch_npu.profiler = SimpleNamespace(
            ProfilerActivity=fake_activities,
            profile=build,
        )
        fake_npu = mock.Mock()
        fake_npu.is_available.return_value = True

        with tempfile.TemporaryDirectory() as output_dir:
            profiler = StepProfiler(
                ProfilingOptions(
                    enabled=True,
                    start_step=0,
                    num_steps=1,
                    record_shapes=True,
                ),
                output_dir=output_dir,
            )
            with (
                mock.patch.object(torch, "npu", fake_npu, create=True),
                mock.patch.dict(sys.modules, {"torch_npu": fake_torch_npu}),
            ):
                profiler.before_micro_step(0)
                profiler.after_optimizer_step(1)

            self.assertEqual(len(fake.exported), 1)
            self.assertTrue(fake.exported[0].endswith(".json"))
            self.assertFalse(os.path.exists(fake.exported[0]))
            self.assertTrue(profiler.output_path.endswith(".trace.json.gz"))
            with gzip.open(profiler.output_path, "rt", encoding="utf-8") as handle:
                payload = json.load(handle)
            self.assertEqual(payload["traceEvents"][0]["name"], "aclnnMatmul")

        build.assert_called_once_with(
            activities=["cpu_act", "npu_act"],
            with_stack=True,
            record_shapes=True,
        )
        self.assertEqual(fake.started, 1)
        self.assertEqual(fake.stopped, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
