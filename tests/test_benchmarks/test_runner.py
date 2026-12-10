import contextlib
import io
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Optional
from unittest import mock

import psutil
import requests

from specforge.benchmarks import runner as runner_module
from specforge.benchmarks.client import Generation, PromptRenderer, SGLangClient
from specforge.benchmarks.config import BenchmarkConfig
from specforge.benchmarks.report import (
    BenchmarkReport,
    RunRecord,
    TaskMetrics,
    format_summary,
)
from specforge.benchmarks.runner import (
    TaskRunner,
    build_task,
    run_benchmark,
    sampling_params_for,
)
from specforge.benchmarks.server import ManagedServer, build_server_args
from specforge.benchmarks.tasks import BenchmarkTask, Sample


class FakeRenderer:
    def render(self, messages):
        parts = []
        for msg in messages:
            content = msg["content"]
            if isinstance(content, list):
                rendered = "".join(
                    "<image>" if item.get("type") == "image" else item.get("text", "")
                    for item in content
                )
            else:
                rendered = content
            parts.append(f"{msg['role']}:{rendered}")
        return " | ".join(parts)


class FakeClient:
    """Echoes a canned reply and counts requests."""

    def __init__(
        self, reply="reply 4", tokens=2, verify=1, accept=None, responses=None
    ):
        self.reply = reply
        self.tokens = tokens
        self.verify = verify
        self.accept = accept
        self._responses = list(responses) if responses is not None else None
        self._response_index = 0
        self.prompts = []
        self.image_paths = []
        self.flushes = 0

    def flush_cache(self):
        self.flushes += 1
        return True

    def generate(self, prompt, sampling_params, image_path=None):
        self.prompts.append(prompt)
        self.image_paths.append(image_path)
        if self._responses is not None:
            response = self._responses[self._response_index]
            self._response_index += 1
            if isinstance(response, BaseException):
                raise response
            return response
        return Generation(
            text=self.reply,
            completion_tokens=self.tokens,
            spec_verify_count=self.verify,
            spec_accept_length=self.accept,
        )


class NumberTask(BenchmarkTask):
    name = "numbers"

    def __init__(self, samples, **kwargs):
        super().__init__(**kwargs)
        self._samples = samples

    def load(self):
        return self._samples

    def score(self, output: str, label) -> Optional[bool]:
        if label is None:
            return None
        return output.endswith(label)


class ChatTask(BenchmarkTask):
    name = "chat"
    system_prompt = "be brief"

    def load(self):
        return [Sample(turns=["hi", "again"])]


def _runner(task, client, concurrency=2, warmup=True):
    return TaskRunner(
        task=task,
        client=client,
        renderer=FakeRenderer(),
        sampling_params={"max_new_tokens": 8},
        concurrency=concurrency,
        warmup=warmup,
        progress=False,
    )


class TaskRunnerTest(unittest.TestCase):
    def test_warmup_is_excluded_from_totals_and_flushes_cache(self):
        samples = [Sample(turns=["q"], label="4") for _ in range(3)]
        client = FakeClient()
        metrics = _runner(NumberTask(samples), client).run()

        # 2 warmup requests + 3 timed requests.
        self.assertEqual(len(client.prompts), 5)
        self.assertEqual(client.flushes, 1)
        self.assertEqual(metrics.num_samples, 3)
        self.assertEqual(metrics.num_requests, 3)
        self.assertEqual(metrics.output_tokens, 6)
        self.assertEqual(metrics.spec_verify_count, 3)
        self.assertEqual(metrics.accept_length_macro, 2.0)
        self.assertEqual(metrics.accept_length_micro, 2.0)
        self.assertEqual(metrics.num_requests_with_acceptance_stats, 3)
        self.assertGreater(metrics.throughput_tokens_per_second, 0)

    def test_accuracy_counts_only_scored_samples(self):
        samples = [
            Sample(turns=["q"], label="4"),
            Sample(turns=["q"], label="5"),
            Sample(turns=["q"], label=None),
        ]
        metrics = _runner(NumberTask(samples), FakeClient(), warmup=False).run()
        self.assertEqual(metrics.num_scored, 2)
        self.assertEqual(metrics.accuracy, 0.5)

    def test_unscored_tasks_report_no_accuracy(self):
        metrics = _runner(ChatTask(), FakeClient(), warmup=False).run()
        self.assertIsNone(metrics.accuracy)
        self.assertEqual(metrics.num_scored, 0)

    def test_multi_turn_replays_history_with_system_prompt(self):
        client = FakeClient(reply="ok")
        metrics = _runner(ChatTask(), client, warmup=False).run()
        self.assertEqual(metrics.num_samples, 1)
        self.assertEqual(metrics.num_requests, 2)
        self.assertEqual(
            client.prompts,
            [
                "system:be brief | user:hi",
                "system:be brief | user:hi | assistant:ok | user:again",
            ],
        )

    def test_no_speculation_leaves_accept_length_unset(self):
        client = FakeClient(verify=None)
        metrics = _runner(ChatTask(), client, warmup=False).run()
        self.assertIsNone(metrics.accept_length_macro)
        self.assertIsNone(metrics.accept_length_micro)
        self.assertIsNone(metrics.spec_verify_count)
        self.assertEqual(metrics.num_requests_with_acceptance_stats, 0)

    def test_macro_and_micro_acceptance_length_differ_by_verify_rounds(self):
        # Request A: R=20, tau=5.0 (L=100); Request B: R=50, tau=2.0 (L=100).
        # macro = (5 + 2) / 2 = 3.5; micro = (100 + 100) / (20 + 50) = 200 / 70.
        samples = [Sample(turns=["a"]), Sample(turns=["b"])]
        client = FakeClient(
            responses=[
                Generation(
                    text="a",
                    completion_tokens=100,
                    spec_verify_count=20,
                    spec_accept_length=5.0,
                ),
                Generation(
                    text="b",
                    completion_tokens=100,
                    spec_verify_count=50,
                    spec_accept_length=2.0,
                ),
            ]
        )
        metrics = _runner(
            NumberTask(samples), client, concurrency=1, warmup=False
        ).run()
        self.assertAlmostEqual(metrics.accept_length_macro, 3.5)
        self.assertAlmostEqual(metrics.accept_length_micro, 200.0 / 70.0)
        self.assertEqual(metrics.spec_verify_count, 70)
        self.assertEqual(metrics.num_requests_with_acceptance_stats, 2)

    def test_zero_verify_and_missing_verify_requests_handled_without_bias(self):
        # Turn 1: R=0 (excluded from both); Turn 2: R=None, tau=4.0 (macro only);
        # Turn 3: R=4, tau=None, completion_tokens=12 (L=12, tau=3.0).
        samples = [Sample(turns=["t1"]), Sample(turns=["t2"]), Sample(turns=["t3"])]
        client = FakeClient(
            responses=[
                Generation(
                    text="r1",
                    completion_tokens=1,
                    spec_verify_count=0,
                    spec_accept_length=0.0,
                ),
                Generation(
                    text="r2",
                    completion_tokens=8,
                    spec_verify_count=None,
                    spec_accept_length=4.0,
                ),
                Generation(
                    text="r3",
                    completion_tokens=12,
                    spec_verify_count=4,
                    spec_accept_length=None,
                ),
            ]
        )
        metrics = _runner(
            NumberTask(samples), client, concurrency=1, warmup=False
        ).run()
        self.assertAlmostEqual(metrics.accept_length_macro, 3.5)
        # Micro uses only Turn 3 (12 / 4 = 3.0), not Turn 1 or Turn 2's tokens.
        self.assertAlmostEqual(metrics.accept_length_micro, 3.0)
        self.assertEqual(metrics.spec_verify_count, 4)
        self.assertEqual(metrics.num_requests_with_acceptance_stats, 2)

    def test_multi_turn_computes_macro_and_micro_per_request(self):
        client = FakeClient(
            responses=[
                Generation(
                    text="ok1",
                    completion_tokens=10,
                    spec_verify_count=2,
                    spec_accept_length=5.0,
                ),
                Generation(
                    text="ok2",
                    completion_tokens=16,
                    spec_verify_count=8,
                    spec_accept_length=2.0,
                ),
            ]
        )
        metrics = _runner(ChatTask(), client, concurrency=1, warmup=False).run()
        self.assertAlmostEqual(metrics.accept_length_macro, 3.5)
        self.assertAlmostEqual(metrics.accept_length_micro, 2.6)
        self.assertEqual(metrics.spec_verify_count, 10)
        self.assertEqual(metrics.num_requests_with_acceptance_stats, 2)

    def test_recorded_jsonl_multi_turn_replays_dataset_history(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "conv.jsonl")
            record = {
                "conversations": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "u1"},
                    {"role": "assistant", "content": "recorded-a1"},
                    {"role": "tool", "content": "tool-out"},
                    {"role": "assistant", "content": "recorded-a2"},
                ]
            }
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")

            cfg = BenchmarkConfig.model_validate(
                {"model": "m", "tasks": [{"name": "jsonl", "path": path}]}
            )
            task = build_task(cfg.tasks[0], cfg.seed)
            client = FakeClient(
                responses=[
                    Generation(
                        text="live-1",
                        completion_tokens=10,
                        spec_verify_count=2,
                        spec_accept_length=5.0,
                    ),
                    Generation(
                        text="live-2",
                        completion_tokens=16,
                        spec_verify_count=8,
                        spec_accept_length=2.0,
                    ),
                ]
            )
            metrics = _runner(task, client, concurrency=1, warmup=False).run()

        self.assertEqual(
            client.prompts,
            [
                "system:sys | user:u1",
                "system:sys | user:u1 | assistant:recorded-a1 | tool:tool-out",
            ],
        )
        self.assertEqual(metrics.num_samples, 1)
        self.assertEqual(metrics.num_requests, 2)
        self.assertAlmostEqual(metrics.accept_length_macro, 3.5)
        self.assertAlmostEqual(metrics.accept_length_micro, 2.6)

    def test_empty_task_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "no samples"):
            _runner(NumberTask([]), FakeClient()).run()

    def test_single_request_failure_is_recorded_without_aborting_task(self):
        samples = [Sample(turns=["q1"], label="4"), Sample(turns=["q2"], label="4")]
        client = FakeClient(
            responses=[
                requests.ReadTimeout("timed out"),
                Generation(text="reply 4", completion_tokens=5, spec_verify_count=2),
            ]
        )
        metrics = _runner(
            NumberTask(samples), client, concurrency=1, warmup=False
        ).run()
        self.assertEqual(metrics.num_samples, 2)
        self.assertEqual(metrics.num_failed, 1)
        self.assertEqual(metrics.num_requests, 1)
        self.assertEqual(metrics.output_tokens, 5)
        self.assertEqual(metrics.num_scored, 1)
        self.assertEqual(metrics.accuracy, 1.0)

    def test_interrupt_cancels_queued_samples(self):
        started = threading.Event()
        release = threading.Event()
        executed = []

        class BlockingClient(FakeClient):
            def generate(self, prompt, sampling_params, image_path=None):
                executed.append(prompt)
                started.set()
                release.wait(timeout=2.0)
                return Generation(text="ok", completion_tokens=1)

        samples = [Sample(turns=[f"q{i}"]) for i in range(6)]
        client = BlockingClient()

        def interrupt_first(futures):
            started.wait(timeout=2.0)
            raise KeyboardInterrupt

        with mock.patch("specforge.benchmarks.runner.as_completed", interrupt_first):
            with self.assertRaises(KeyboardInterrupt):
                _runner(NumberTask(samples), client, concurrency=1, warmup=False).run()
        release.set()
        self.assertEqual(len(executed), 1)

    def test_multimodal_mmstar_renders_image_placeholder_and_passes_image_path(self):
        from specforge.benchmarks.tasks.mmstar import MMStarTask

        class _FakeImage:
            def convert(self, mode):
                return self

            def save(self, path, fmt):
                with open(path, "wb") as handle:
                    handle.write(b"fake")

        rows = [
            {
                "image": _FakeImage(),
                "question": "Color?\nOptions:\nA. Red\nB. Blue",
                "answer": "B",
            }
        ]
        client = FakeClient(reply="Answer: B")
        with mock.patch("datasets.load_dataset", return_value=rows):
            with MMStarTask(num_samples=1) as task:
                metrics = _runner(task, client, concurrency=1, warmup=False).run()
        self.assertEqual(metrics.accuracy, 1.0)
        self.assertIn("<image>", client.prompts[0])
        self.assertIsNotNone(client.image_paths[0])


class SamplingParamsTest(unittest.TestCase):
    def test_precedence_task_override_then_global_then_task_default(self):
        class Capped(BenchmarkTask):
            name = "capped"
            max_new_tokens = 111
            stop = ["END"]

            def load(self):
                return []

        base = {"model": "m", "tasks": [{"name": "gsm8k"}]}
        config = BenchmarkConfig.model_validate(base)
        params = sampling_params_for(config, config.tasks[0], Capped())
        self.assertEqual(params["max_new_tokens"], 111)
        self.assertEqual(params["stop"], ["END"])
        self.assertEqual(params["temperature"], 0.0)

        config = BenchmarkConfig.model_validate(
            {**base, "sampling": {"max_new_tokens": 222}}
        )
        self.assertEqual(
            sampling_params_for(config, config.tasks[0], Capped())["max_new_tokens"],
            222,
        )

        config = BenchmarkConfig.model_validate(
            {**base, "tasks": [{"name": "gsm8k", "max_new_tokens": 333}]}
        )
        self.assertEqual(
            sampling_params_for(config, config.tasks[0], Capped())["max_new_tokens"],
            333,
        )


class ServerArgsTest(unittest.TestCase):
    def test_baseline_and_speculative_entries(self):
        config = BenchmarkConfig.model_validate(
            {
                "model": "target",
                "draft_model": "draft",
                "tasks": [{"name": "gsm8k"}],
                "concurrency": 4,
                "trust_remote_code": True,
                "server": {
                    "launch": True,
                    "base_url": "http://0.0.0.0:31000",
                    "args": ["--tp-size", "2"],
                },
                "matrix": [
                    {},
                    {"steps": 3, "topk": 1, "draft_tokens": 4, "batch_size": 8},
                ],
            }
        )
        baseline, spec = config.matrix
        args = build_server_args(config, baseline)
        self.assertEqual(
            args[:6], ["--model-path", "target", "--host", "0.0.0.0", "--port", "31000"]
        )
        self.assertIn("--max-running-requests", args)
        self.assertEqual(args[args.index("--cuda-graph-max-bs-decode") + 1], "4")
        self.assertEqual(args[args.index("--max-running-requests") + 1], "4")
        self.assertNotIn("--speculative-algorithm", args)
        self.assertIn("--trust-remote-code", args)
        self.assertEqual(args[-2:], ["--tp-size", "2"])

        args = build_server_args(config, spec)
        self.assertEqual(args[args.index("--max-running-requests") + 1], "8")
        self.assertEqual(args[args.index("--speculative-algorithm") + 1], "EAGLE3")
        self.assertEqual(
            args[args.index("--speculative-draft-model-path") + 1], "draft"
        )
        self.assertEqual(args[args.index("--speculative-num-steps") + 1], "3")
        self.assertEqual(args[args.index("--speculative-eagle-topk") + 1], "1")
        self.assertEqual(args[args.index("--speculative-num-draft-tokens") + 1], "4")

    def test_dflash_and_dspark_entries_omit_eagle_tree_flags(self):
        config = BenchmarkConfig.model_validate(
            {
                "model": "target",
                "draft_model": "default-draft",
                "tasks": [{"name": "gsm8k"}],
                "server": {
                    "launch": True,
                    "args": ["--tp-size", "2"],
                },
                "matrix": [
                    {"algorithm": "DFLASH"},
                    {
                        "algorithm": "DFLASH",
                        "draft_model": "dflash2-draft",
                        "block_size": 16,
                        "args": ["--speculative-draft-attention-backend", "fa4"],
                    },
                    {"algorithm": "DFLASH", "draft_tokens": 8},
                    {
                        "algorithm": "DSPARK",
                        "draft_model": "dspark-draft",
                        "block_size": 12,
                        "args": [
                            "--speculative-dspark-sps-table-path",
                            "/tmp/sps.json",
                        ],
                    },
                ],
            }
        )
        dflash_default, dflash_b16, dflash_d8, dspark_b12 = config.matrix

        args = build_server_args(config, dflash_default)
        self.assertEqual(args[args.index("--speculative-algorithm") + 1], "DFLASH")
        self.assertEqual(
            args[args.index("--speculative-draft-model-path") + 1], "default-draft"
        )
        for forbidden in (
            "--speculative-num-steps",
            "--speculative-eagle-topk",
            "--speculative-num-draft-tokens",
            "--speculative-dflash-block-size",
        ):
            self.assertNotIn(forbidden, args)

        args = build_server_args(config, dflash_b16)
        self.assertEqual(args[args.index("--speculative-algorithm") + 1], "DFLASH")
        self.assertEqual(
            args[args.index("--speculative-draft-model-path") + 1], "dflash2-draft"
        )
        self.assertEqual(args[args.index("--speculative-dflash-block-size") + 1], "16")
        self.assertNotIn("--speculative-num-steps", args)
        self.assertNotIn("--speculative-eagle-topk", args)
        self.assertEqual(
            args[-4:],
            ["--tp-size", "2", "--speculative-draft-attention-backend", "fa4"],
        )

        args = build_server_args(config, dflash_d8)
        self.assertEqual(args[args.index("--speculative-num-draft-tokens") + 1], "8")
        self.assertNotIn("--speculative-dflash-block-size", args)

        args = build_server_args(config, dspark_b12)
        self.assertEqual(args[args.index("--speculative-algorithm") + 1], "DSPARK")
        self.assertEqual(
            args[args.index("--speculative-draft-model-path") + 1], "dspark-draft"
        )
        self.assertEqual(args[args.index("--speculative-dspark-block-size") + 1], "12")
        self.assertNotIn("--speculative-num-steps", args)
        self.assertNotIn("--speculative-eagle-topk", args)
        self.assertEqual(
            args[-4:],
            ["--tp-size", "2", "--speculative-dspark-sps-table-path", "/tmp/sps.json"],
        )

    def test_base_url_without_port_uses_consistent_launch_and_probe_port(self):
        from specforge.benchmarks.server import _server_endpoint

        for url, expected_port in (
            ("http://127.0.0.1", 80),
            ("https://127.0.0.1", 443),
        ):
            config = BenchmarkConfig.model_validate(
                {
                    "model": "target",
                    "tasks": [{"name": "gsm8k"}],
                    "server": {"launch": True, "base_url": url},
                }
            )
            args = build_server_args(config, config.matrix[0])
            _, probed_port = _server_endpoint(url)
            self.assertEqual(probed_port, expected_port)
            self.assertEqual(args[args.index("--port") + 1], str(expected_port))


class RunBenchmarkTest(unittest.TestCase):
    def test_requires_a_healthy_server_when_not_launching(self):
        config = BenchmarkConfig.model_validate(
            {"model": "m", "tasks": [{"name": "gsm8k"}]}
        )
        with (
            mock.patch("specforge.benchmarks.runner.PromptRenderer"),
            mock.patch.object(SGLangClient, "is_ready", return_value=False),
        ):
            with self.assertRaisesRegex(RuntimeError, "no healthy SGLang server"):
                run_benchmark(config, progress=False)

    def test_unknown_task_fails_before_any_server_work(self):
        config = BenchmarkConfig.model_validate(
            {"model": "m", "tasks": [{"name": "nope"}]}
        )
        with mock.patch("specforge.benchmarks.runner.PromptRenderer") as renderer:
            with self.assertRaises(KeyError):
                run_benchmark(config, progress=False)
        renderer.assert_not_called()

    def test_invalid_task_settings_fail_before_any_server_work(self):
        invalid_tasks = [
            {"name": "jsonl"},
            {"name": "ceval", "subset": ["not_a_subject"]},
            {"name": "gsm8k", "options": {"unexpected": True}},
        ]
        for task_spec in invalid_tasks:
            config = BenchmarkConfig.model_validate(
                {"model": "m", "tasks": [task_spec]}
            )
            with mock.patch("specforge.benchmarks.runner.PromptRenderer") as renderer:
                with self.assertRaises(ValueError):
                    run_benchmark(config, progress=False)
            renderer.assert_not_called()

    def test_matrix_run_launches_one_server_per_entry(self):
        config = BenchmarkConfig.model_validate(
            {
                "model": "m",
                "draft_model": "d",
                "tasks": [{"name": "gsm8k", "num_samples": 1}],
                "server": {"launch": True},
                "matrix": [{}, {"steps": 3, "topk": 1, "draft_tokens": 4}],
            }
        )
        rows = [{"question": "q", "answer": "#### 4"}]
        with (
            mock.patch(
                "specforge.benchmarks.runner.PromptRenderer",
                return_value=FakeRenderer(),
            ),
            mock.patch(
                "specforge.benchmarks.runner.SGLangClient", return_value=FakeClient()
            ),
            mock.patch("specforge.benchmarks.runner.ManagedServer") as server,
            mock.patch("datasets.load_dataset", return_value=rows),
        ):
            report = run_benchmark(config, progress=False)

        self.assertEqual(server.call_count, 2)
        self.assertEqual(
            [run.config_label for run in report.runs], ["baseline", "eagle3-s3-k1-d4"]
        )
        self.assertEqual(report.runs[1].config["steps"], 3)
        self.assertEqual(report.runs[0].metrics.accuracy, 1.0)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class _HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, *args):
        return


class ManagedServerLifecycleTest(unittest.TestCase):
    def test_rejects_launch_when_port_already_has_healthy_server(self):
        httpd = HTTPServer(("127.0.0.1", 0), _HealthHandler)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(httpd.shutdown)
        self.addCleanup(httpd.server_close)

        client = SGLangClient(f"http://127.0.0.1:{port}")
        server = ManagedServer(
            client, args=[], launch_timeout_seconds=2.0, poll_seconds=0.05
        )
        with mock.patch("subprocess.Popen") as popen:
            with self.assertRaisesRegex(RuntimeError, "already in use"):
                with server:
                    pass
        popen.assert_not_called()

    def test_wait_does_not_accept_unrelated_healthy_service_on_port(self):
        port = _free_port()
        client = SGLangClient(f"http://127.0.0.1:{port}")
        server = ManagedServer(
            client, args=[], launch_timeout_seconds=0.4, poll_seconds=0.05
        )
        # Spawn a child that never binds the port while /health is mocked healthy.
        sleep_cmd = [sys.executable, "-c", "import time; time.sleep(30)"]
        with (
            mock.patch.object(
                ManagedServer,
                "command",
                new_callable=mock.PropertyMock,
                return_value=sleep_cmd,
            ),
            mock.patch.object(client, "is_ready", return_value=True),
        ):
            with self.assertRaises(TimeoutError):
                with server:
                    pass
        self.assertIsNone(server._process)

    def test_launches_verifies_owned_server_and_stops_cleanly(self):
        port = _free_port()
        client = SGLangClient(f"http://127.0.0.1:{port}")
        server = ManagedServer(
            client, args=[], launch_timeout_seconds=5.0, poll_seconds=0.05
        )
        serve_code = (
            "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
            "class H(BaseHTTPRequestHandler):\n"
            "    def do_GET(self):\n"
            "        self.send_response(200); self.end_headers(); self.wfile.write(b'ok')\n"
            "    def log_message(self, *a): pass\n"
            f"HTTPServer(('127.0.0.1', {port}), H).serve_forever()\n"
        )
        cmd = [sys.executable, "-c", serve_code]
        with mock.patch.object(
            ManagedServer, "command", new_callable=mock.PropertyMock, return_value=cmd
        ):
            with server:
                self.assertTrue(client.is_ready())
                pid = server._process.pid
        self.assertFalse(psutil.pid_exists(pid))

    def test_stop_terminates_descendants_even_after_main_process_exits(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            child_pid_file = os.path.join(tmpdir, "child.pid")
            parent_code = (
                "import subprocess, sys\n"
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                f"open({child_pid_file!r}, 'w').write(str(child.pid))\n"
            )
            client = SGLangClient(f"http://127.0.0.1:{_free_port()}")
            server = ManagedServer(client, args=[])
            server._process = subprocess.Popen(
                [sys.executable, "-c", parent_code], start_new_session=True
            )
            server._pgid = server._process.pid
            # Wait for main process to exit completely (leaving orphaned child behind).
            server._process.wait(timeout=5)
            self.assertIsNotNone(server._process.poll())

            deadline = time.monotonic() + 5.0
            while not os.path.exists(child_pid_file) and time.monotonic() < deadline:
                time.sleep(0.02)
            child_pid = int(open(child_pid_file).read().strip())
            self.assertTrue(psutil.pid_exists(child_pid))

            server.stop()
            self.assertIsNone(server._process)
            self.assertFalse(psutil.pid_exists(child_pid))

    def test_sigterm_stops_managed_server_process_group(self):
        port = _free_port()
        with tempfile.TemporaryDirectory() as tmpdir:
            pid_file = os.path.join(tmpdir, "server.pid")
            server_code = (
                "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
                "import os\n"
                f"open({pid_file!r}, 'w').write(str(os.getpid()))\n"
                "class H(BaseHTTPRequestHandler):\n"
                "    def do_GET(self):\n"
                "        self.send_response(200); self.end_headers(); self.wfile.write(b'ok')\n"
                "    def log_message(self, *a): pass\n"
                f"HTTPServer(('127.0.0.1', {port}), H).serve_forever()\n"
            )
            driver_code = (
                "import sys, time\n"
                "from unittest import mock\n"
                "from specforge.benchmarks.client import SGLangClient\n"
                "from specforge.benchmarks.server import ManagedServer\n"
                f"client = SGLangClient('http://127.0.0.1:{port}')\n"
                "server = ManagedServer(client, args=[], launch_timeout_seconds=5.0, poll_seconds=0.05)\n"
                f"cmd = [sys.executable, '-c', {server_code!r}]\n"
                "with mock.patch.object(ManagedServer, 'command', new_callable=mock.PropertyMock, return_value=cmd):\n"
                "    with server:\n"
                "        time.sleep(30)\n"
            )
            driver = subprocess.Popen(
                [sys.executable, "-c", driver_code], start_new_session=True
            )
            try:
                deadline = time.monotonic() + 5.0
                while not os.path.exists(pid_file) and time.monotonic() < deadline:
                    time.sleep(0.05)
                server_pid = int(open(pid_file).read().strip())
                # Wait until server is actually serving /health before sending SIGTERM.
                client = SGLangClient(f"http://127.0.0.1:{port}")
                while not client.is_ready() and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertTrue(client.is_ready())

                os.killpg(driver.pid, signal.SIGTERM)
                driver.wait(timeout=10)
            finally:
                if driver.poll() is None:
                    driver.kill()
                    driver.wait()
            self.assertFalse(psutil.pid_exists(server_pid))

    def test_signal_unwind_ignores_repeat_signals_and_restores_on_stop(self):
        client = SGLangClient(f"http://127.0.0.1:{_free_port()}")
        server = ManagedServer(client, args=[])
        prev = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        try:
            server._install_signal_handlers()
            handler = signal.getsignal(signal.SIGTERM)
            self.assertNotEqual(handler, signal.SIG_DFL)
            with self.assertRaises(SystemExit) as ctx:
                handler(signal.SIGTERM, None)
            self.assertEqual(ctx.exception.code, 128 + signal.SIGTERM)
            self.assertEqual(signal.getsignal(signal.SIGTERM), signal.SIG_IGN)
            server.stop()
            self.assertEqual(signal.getsignal(signal.SIGTERM), signal.SIG_DFL)
        finally:
            signal.signal(signal.SIGTERM, prev)


class PromptRendererTest(unittest.TestCase):
    def _renderer(self, apply_fn, enable_thinking=False):
        tok = mock.Mock(bos_token=None)
        tok.apply_chat_template.side_effect = apply_fn
        with mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=tok):
            return PromptRenderer("fake-model", enable_thinking=enable_thinking), tok

    def test_passes_enable_thinking_and_retries_only_when_unsupported(self):
        calls = []

        def no_thinking(messages, **kwargs):
            calls.append(dict(kwargs))
            if "enable_thinking" in kwargs:
                raise TypeError("unexpected keyword argument 'enable_thinking'")
            return "rendered"

        renderer, _ = self._renderer(no_thinking, enable_thinking=True)
        self.assertEqual(
            renderer.render([{"role": "user", "content": "hi"}]), "rendered"
        )
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[0]["enable_thinking"])
        self.assertNotIn("enable_thinking", calls[1])

    def test_does_not_swallow_unrelated_template_type_error(self):
        calls = []

        def template_bug(messages, **kwargs):
            calls.append(dict(kwargs))
            raise TypeError("Can only get item pairs from a mapping.")

        renderer, _ = self._renderer(template_bug, enable_thinking=False)
        with self.assertRaisesRegex(TypeError, "mapping"):
            renderer.render([{"role": "user", "content": "hi"}])
        self.assertEqual(len(calls), 1)


class FakeBosTokenizer:
    """A tokenizer whose template writes BOS, like Llama 3's."""

    def __init__(self, bos_token="<|begin_of_text|>", adds_bos=True):
        self.bos_token = bos_token
        self.bos_token_id = 1 if bos_token is not None else None
        self.adds_bos = adds_bos

    def encode(self, text):
        return ([self.bos_token_id] if self.adds_bos else []) + [2] * len(text)

    def apply_chat_template(self, messages, **kwargs):
        body = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        return (self.bos_token or "") + body + "<assistant>"


class PromptRendererBosTest(unittest.TestCase):
    def _render(self, tokenizer):
        with mock.patch(
            "transformers.AutoTokenizer.from_pretrained", return_value=tokenizer
        ):
            renderer = PromptRenderer("fake-model")
        return renderer.render([{"role": "user", "content": "hi"}])

    def test_drops_the_template_bos_the_server_adds_again(self):
        self.assertEqual(self._render(FakeBosTokenizer()), "<user>hi<assistant>")

    def test_keeps_the_template_bos_when_the_tokenizer_does_not_add_one(self):
        self.assertEqual(
            self._render(FakeBosTokenizer(adds_bos=False)),
            "<|begin_of_text|><user>hi<assistant>",
        )

    def test_keeps_prompts_of_tokenizers_without_bos(self):
        self.assertEqual(
            self._render(FakeBosTokenizer(bos_token=None, adds_bos=False)),
            "<user>hi<assistant>",
        )

    def test_drops_only_one_bos(self):
        tokenizer = FakeBosTokenizer()
        tokenizer.apply_chat_template = (
            lambda messages, **kwargs: "<|begin_of_text|><|begin_of_text|>x"
        )
        self.assertEqual(self._render(tokenizer), "<|begin_of_text|>x")


class _FakeQwen4Tokenizer:
    """Minimal Qwen4-protocol tokenizer with distinct control token IDs."""

    bos_token = None
    bos_token_id = None
    _CONTROLS = {
        "<think>": 1000,
        "</think>": 1001,
        "<tool_call>": 1002,
        "</tool_call>": 1003,
        "<|im_end|>": 1004,
    }
    _ID_TO_CONTROL = {token_id: tag for tag, token_id in _CONTROLS.items()}

    def tokenize_segment(self, text: str, *, allow_special: bool = False):
        if allow_special and text in self._CONTROLS:
            return [self._CONTROLS[text]]
        return [ord(ch) for ch in text]

    def decode(self, token_ids):
        parts = []
        for token_id in token_ids:
            if token_id in self._ID_TO_CONTROL:
                parts.append(self._ID_TO_CONTROL[token_id])
            else:
                parts.append(chr(token_id))
        return "".join(parts)

    def apply_chat_template(self, messages, *, enable_thinking=False, **kwargs):
        out = []
        for msg in messages:
            role = msg["role"]
            if role in ("system", "user"):
                out.append(f"<|im_start|>{role}\n{msg['content']}<|im_end|>\n")
            elif role == "assistant":
                reasoning = (msg.get("reasoning_content") or "").strip()
                content = (msg.get("content") or "").strip()
                out.append(
                    f"<|im_start|>assistant\n<think>{reasoning}</think>"
                    f"{content}<|im_end|>\n"
                )
        if kwargs.get("add_generation_prompt"):
            out.append("<|im_start|>assistant\n<think>")
            if not enable_thinking:
                out.append("</think>")
        return "".join(out)

    @staticmethod
    def parse_assistant_response_ids(token_ids, tokenizer):
        think_o = tokenizer.tokenize_segment("<think>", allow_special=True)[0]
        think_c = tokenizer.tokenize_segment("</think>", allow_special=True)[0]
        tc_o = tokenizer.tokenize_segment("<tool_call>", allow_special=True)[0]
        tc_c = tokenizer.tokenize_segment("</tool_call>", allow_special=True)[0]
        im_end = tokenizer.tokenize_segment("<|im_end|>", allow_special=True)[0]

        ids = list(token_ids)
        if im_end in ids:
            ids = ids[: ids.index(im_end)]

        reasoning = None
        start = 0
        if ids and ids[0] == think_o:
            if think_c not in ids[1:]:
                raise ValueError("incomplete assistant block: missing </think>")
            close = ids.index(think_c, 1)
            reasoning = tokenizer.decode(ids[1:close])
            start = close + 1

        first_tc = next((i for i in range(start, len(ids)) if ids[i] == tc_o), len(ids))
        content = tokenizer.decode(ids[start:first_tc]) or None
        if first_tc < len(ids) and tc_c not in ids[first_tc + 1 :]:
            raise ValueError("incomplete assistant block: missing </tool_call>")
        return {
            "reasoning_content": reasoning,
            "content": content,
            "tool_calls": [],
        }


class PromptRendererAssistantMessageTest(unittest.TestCase):
    def _renderer(self, tokenizer=None, enable_thinking=True):
        tok = tokenizer if tokenizer is not None else _FakeQwen4Tokenizer()
        with mock.patch("transformers.AutoTokenizer.from_pretrained", return_value=tok):
            return PromptRenderer("fake-qwen4", enable_thinking=enable_thinking), tok

    def test_generation_from_response_captures_output_ids_and_preserves_missing_spec_fields(
        self,
    ):
        gen = Generation.from_response(
            {
                "text": "123",
                "output_ids": [49, 1001, 50, 51, 1004],
                "meta_info": {"completion_tokens": 5},
            }
        )
        self.assertEqual(gen.output_ids, [49, 1001, 50, 51, 1004])
        self.assertIsNone(gen.spec_verify_count)
        self.assertIsNone(gen.spec_accept_length)

        without_ids = Generation.from_response(
            {"text": "hi", "meta_info": {"completion_tokens": 1}}
        )
        self.assertIsNone(without_ids.output_ids)

    def test_parses_all_think_boundary_placements_from_output_ids(self):
        renderer, tok = self._renderer(enable_thinking=True)
        think_c = tok._CONTROLS["</think>"]
        im_end = tok._CONTROLS["<|im_end|>"]
        turn1 = [{"role": "user", "content": "q1"}]
        prompt1 = renderer.render(turn1)

        for split in range(1, 9):
            with self.subTest(split=split):
                reasoning = "123456789"[:split]
                answer = "123456789"[split:]
                out_ids = (
                    tok.tokenize_segment(reasoning, allow_special=False)
                    + [think_c]
                    + tok.tokenize_segment(answer, allow_special=False)
                    + [im_end]
                )
                # /generate text with special tokens stripped is identical across all 8 splits.
                gen = Generation(
                    text="123456789",
                    completion_tokens=len(out_ids),
                    output_ids=out_ids,
                )
                msg = renderer.assistant_message(prompt1, gen)
                self.assertEqual(
                    msg,
                    {
                        "role": "assistant",
                        "content": answer,
                        "reasoning_content": reasoning,
                    },
                )
                prompt2 = renderer.render(
                    turn1 + [msg, {"role": "user", "content": "q2"}]
                )
                self.assertIn(
                    f"<|im_start|>assistant\n<think>{reasoning}</think>{answer}<|im_end|>\n",
                    prompt2,
                )

    def test_distinguishes_literal_think_text_from_control_token_id(self):
        renderer, tok = self._renderer(enable_thinking=True)
        think_c = tok._CONTROLS["</think>"]
        im_end = tok._CONTROLS["<|im_end|>"]
        prompt1 = renderer.render([{"role": "user", "content": "q1"}])
        reasoning = "mention </think> literally"
        answer = "done"
        out_ids = (
            tok.tokenize_segment(reasoning, allow_special=False)
            + [think_c]
            + tok.tokenize_segment(answer, allow_special=False)
            + [im_end]
        )
        gen = Generation(
            text=reasoning + answer,
            completion_tokens=len(out_ids),
            output_ids=out_ids,
        )
        self.assertEqual(
            renderer.assistant_message(prompt1, gen),
            {
                "role": "assistant",
                "content": answer,
                "reasoning_content": reasoning,
            },
        )

    def test_adaptive_empty_thinking_and_thinking_off(self):
        renderer_on, tok = self._renderer(enable_thinking=True)
        think_c = tok._CONTROLS["</think>"]
        im_end = tok._CONTROLS["<|im_end|>"]
        prompt_on = renderer_on.render([{"role": "user", "content": "q1"}])
        out_ids = (
            [think_c] + tok.tokenize_segment("direct", allow_special=False) + [im_end]
        )
        self.assertEqual(
            renderer_on.assistant_message(
                prompt_on,
                Generation(
                    text="direct", completion_tokens=len(out_ids), output_ids=out_ids
                ),
            ),
            {"role": "assistant", "content": "direct", "reasoning_content": ""},
        )

        renderer_off, _ = self._renderer(enable_thinking=False)
        prompt_off = renderer_off.render([{"role": "user", "content": "q1"}])
        out_ids_off = tok.tokenize_segment("plain", allow_special=False) + [im_end]
        self.assertEqual(
            renderer_off.assistant_message(
                prompt_off,
                Generation(
                    text="plain",
                    completion_tokens=len(out_ids_off),
                    output_ids=out_ids_off,
                ),
            ),
            {"role": "assistant", "content": "plain"},
        )

    def test_truncated_before_closing_think_keeps_tokens_in_reasoning_content(self):
        renderer, tok = self._renderer(enable_thinking=True)
        prompt1 = renderer.render([{"role": "user", "content": "q1"}])
        partial = "step 1 </think> still thinking"
        out_ids = tok.tokenize_segment(partial, allow_special=False)
        gen = Generation(
            text=partial, completion_tokens=len(out_ids), output_ids=out_ids
        )
        msg = renderer.assistant_message(prompt1, gen)
        self.assertEqual(
            msg,
            {"role": "assistant", "reasoning_content": partial, "content": ""},
        )
        prompt2 = renderer.render(
            [{"role": "user", "content": "q1"}, msg, {"role": "user", "content": "q2"}]
        )
        self.assertIn(
            f"<|im_start|>assistant\n<think>{partial}</think><|im_end|>\n", prompt2
        )

    def test_truncated_tool_call_after_think_preserves_completed_reasoning(self):
        renderer, tok = self._renderer(enable_thinking=True)
        think_c = tok._CONTROLS["</think>"]
        tc_o = tok._CONTROLS["<tool_call>"]
        prompt1 = renderer.render([{"role": "user", "content": "q1"}])
        out_ids = (
            tok.tokenize_segment("plan", allow_special=False)
            + [think_c]
            + tok.tokenize_segment("calling ", allow_special=False)
            + [tc_o]
            + tok.tokenize_segment("fn", allow_special=False)
        )
        gen = Generation(
            text="plancalling fn", completion_tokens=len(out_ids), output_ids=out_ids
        )
        msg = renderer.assistant_message(prompt1, gen)
        self.assertEqual(msg["reasoning_content"], "plan")
        self.assertEqual(msg["content"], "calling <tool_call>fn")

    def test_resolves_parser_from_sibling_encoding_module(self):
        import types

        enc_mod = types.ModuleType("_fake_qwen4_pkg.encoding_qwen4")
        enc_mod.Qwen4ChatEncoder = type(
            "Qwen4ChatEncoder", (), {"__module__": enc_mod.__name__}
        )
        enc_mod.parse_assistant_response_ids = (
            _FakeQwen4Tokenizer.parse_assistant_response_ids
        )
        tok_mod = types.ModuleType("_fake_qwen4_pkg.tokenization_qwen4")
        tok_mod.Qwen4ChatEncoder = enc_mod.Qwen4ChatEncoder

        class _ModuleBackedTokenizer:
            bos_token = None
            bos_token_id = None
            _CONTROLS = _FakeQwen4Tokenizer._CONTROLS
            _ID_TO_CONTROL = _FakeQwen4Tokenizer._ID_TO_CONTROL
            tokenize_segment = _FakeQwen4Tokenizer.tokenize_segment
            decode = _FakeQwen4Tokenizer.decode
            apply_chat_template = _FakeQwen4Tokenizer.apply_chat_template

        _ModuleBackedTokenizer.__module__ = tok_mod.__name__
        tok = _ModuleBackedTokenizer()

        with mock.patch.dict(
            sys.modules,
            {enc_mod.__name__: enc_mod, tok_mod.__name__: tok_mod},
        ):
            renderer, _ = self._renderer(tokenizer=tok, enable_thinking=True)
            prompt1 = renderer.render([{"role": "user", "content": "q1"}])
            out_ids = (
                tok.tokenize_segment("r", allow_special=False)
                + [tok._CONTROLS["</think>"]]
                + tok.tokenize_segment("a", allow_special=False)
            )
            self.assertEqual(
                renderer.assistant_message(
                    prompt1,
                    Generation(
                        text="ra", completion_tokens=len(out_ids), output_ids=out_ids
                    ),
                ),
                {"role": "assistant", "reasoning_content": "r", "content": "a"},
            )

    def test_falls_back_to_plain_content_without_output_ids_or_id_parser(self):
        renderer, _ = self._renderer(enable_thinking=True)
        prompt1 = renderer.render([{"role": "user", "content": "q1"}])
        self.assertEqual(
            renderer.assistant_message(
                prompt1, Generation(text="plain", completion_tokens=1, output_ids=None)
            ),
            {"role": "assistant", "content": "plain"},
        )

        # Plain mock tokenizer without an ID parser must not trigger false positives.
        plain_tok = mock.Mock(bos_token=None)
        plain_tok.apply_chat_template.return_value = "<user>q1<assistant>"
        with mock.patch(
            "transformers.AutoTokenizer.from_pretrained", return_value=plain_tok
        ):
            plain_renderer = PromptRenderer("plain-model")
        self.assertEqual(
            plain_renderer.assistant_message(
                "<user>q1<assistant>",
                Generation(text="plain", completion_tokens=2, output_ids=[1, 2]),
            ),
            {"role": "assistant", "content": "plain"},
        )

    def test_live_multi_turn_runner_passes_structured_assistant_history_to_next_turn(
        self,
    ):
        renderer, tok = self._renderer(enable_thinking=True)
        think_c = tok._CONTROLS["</think>"]
        im_end = tok._CONTROLS["<|im_end|>"]
        out_ids_1 = (
            tok.tokenize_segment("reason1", allow_special=False)
            + [think_c]
            + tok.tokenize_segment("ans1", allow_special=False)
            + [im_end]
        )
        out_ids_2 = (
            tok.tokenize_segment("reason2", allow_special=False)
            + [think_c]
            + tok.tokenize_segment("ans2", allow_special=False)
            + [im_end]
        )
        client = FakeClient(
            responses=[
                Generation(
                    text="reason1ans1",
                    completion_tokens=len(out_ids_1),
                    spec_verify_count=2,
                    output_ids=out_ids_1,
                ),
                Generation(
                    text="reason2ans2",
                    completion_tokens=len(out_ids_2),
                    spec_verify_count=3,
                    output_ids=out_ids_2,
                ),
            ]
        )
        runner = TaskRunner(
            task=ChatTask(),
            client=client,
            renderer=renderer,
            sampling_params={"max_new_tokens": 16},
            concurrency=1,
            warmup=False,
            progress=False,
        )
        metrics = runner.run()
        self.assertEqual(metrics.num_requests, 2)
        self.assertIn(
            "<|im_start|>assistant\n<think>reason1</think>ans1<|im_end|>\n",
            client.prompts[1],
        )
        self.assertNotIn("<think></think>reason1ans1", client.prompts[1])


class ReportTest(unittest.TestCase):
    def test_summary_table_and_json_round_trip(self):
        report = BenchmarkReport(
            model="m", draft_model=None, sampling={}, concurrency=1
        )
        report.runs.append(
            RunRecord(
                config=None,
                task={"name": "gsm8k"},
                metrics=TaskMetrics(
                    num_samples=2,
                    num_requests=2,
                    output_tokens=10,
                    latency_seconds=2.0,
                    throughput_tokens_per_second=5.0,
                    accept_length_macro=3.5,
                    accept_length_micro=2.857,
                    spec_verify_count=70,
                    num_requests_with_acceptance_stats=2,
                    accuracy=0.5,
                    num_scored=2,
                ),
            )
        )
        table = format_summary(report)
        self.assertIn("server", table)
        self.assertIn("failed", table.splitlines()[0])
        self.assertIn("accept_macro", table)
        self.assertIn("accept_micro", table)
        self.assertIn("3.500", table)
        self.assertIn("2.857", table)
        self.assertIn("50.0%", table)
        self.assertEqual(report.to_dict()["runs"][0]["metrics"]["output_tokens"], 10)
        self.assertEqual(
            report.to_dict()["runs"][0]["metrics"]["accept_length_macro"], 3.5
        )
        self.assertEqual(
            report.to_dict()["runs"][0]["metrics"]["accept_length_micro"], 2.857
        )
        self.assertEqual(report.to_dict()["runs"][0]["config"], None)

    def test_failed_samples_make_the_exit_code_non_zero(self):
        """A run whose requests failed must not look like a clean one."""

        def report_with(num_failed):
            report = BenchmarkReport(
                model="m", draft_model=None, sampling={}, concurrency=1
            )
            report.runs.append(
                RunRecord(
                    config=None,
                    task={"name": "gsm8k"},
                    metrics=TaskMetrics(
                        num_samples=4,
                        num_requests=4 - num_failed,
                        output_tokens=10,
                        latency_seconds=1.0,
                        throughput_tokens_per_second=10.0,
                        num_failed=num_failed,
                    ),
                )
            )
            return report

        with tempfile.TemporaryDirectory() as out:
            config = BenchmarkConfig.model_validate(
                {"model": "m", "tasks": [{"name": "gsm8k"}], "output": {"dir": out}}
            )
            for num_failed, exit_code in ((0, 0), (3, 1)):
                stdout = io.StringIO()
                with (
                    mock.patch.object(
                        runner_module,
                        "run_benchmark",
                        return_value=report_with(num_failed),
                    ),
                    contextlib.redirect_stdout(stdout),
                ):
                    self.assertEqual(runner_module.main(config), exit_code)
                self.assertEqual(len(os.listdir(out)), 1, "report must be written")
                self.assertEqual(
                    "3 sample(s) failed" in stdout.getvalue(), bool(num_failed)
                )


if __name__ == "__main__":
    unittest.main()
