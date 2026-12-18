import contextlib
import copy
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
        self.chat_requests = []
        self.flushes = 0

    def flush_cache(self):
        self.flushes += 1
        return True

    def generate(self, prompt, sampling_params, image_path=None):
        self.prompts.append(prompt)
        self.image_paths.append(image_path)
        return self._next_generation()

    def chat(self, messages, sampling_params, enable_thinking=False):
        self.chat_requests.append(
            (copy.deepcopy(messages), dict(sampling_params), enable_thinking)
        )
        return self._next_generation()

    def _next_generation(self):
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

    def test_scoring_ignores_reasoning_and_unfinished_thoughts(self):
        samples = [
            Sample(turns=["closed"], label="4"),
            Sample(turns=["truncated"], label="4"),
            Sample(turns=["wrong final"], label="4"),
        ]
        client = FakeClient(
            responses=[
                Generation(
                    text="<think>\nmaybe 5\n</think>\n\nso 4", completion_tokens=6
                ),
                # max_new_tokens hit mid-thought: no final answer was given.
                Generation(text="<think>\nthe answer is 4", completion_tokens=6),
                Generation(text="<think>\nit is 4\n</think>\n\n5", completion_tokens=6),
            ]
        )
        metrics = _runner(
            NumberTask(samples), client, concurrency=1, warmup=False
        ).run()
        self.assertEqual(metrics.num_scored, 3)
        self.assertAlmostEqual(metrics.accuracy, 1 / 3)

    def test_scoring_treats_reasoning_opened_by_the_prompt_as_unfinished(self):
        class OpenThinkRenderer(FakeRenderer):
            # DeepSeek-R1 style templates end the prompt with an open <think>.
            def render(self, messages):
                return super().render(messages) + " | assistant:<think>\n"

        for output, expected in (
            ("thinking 4\n</think>\n\n4", 1.0),
            ("still thinking about 4", 0.0),
            ("</think>4", 1.0),
        ):
            with self.subTest(output=output):
                sample = Sample(turns=["a"], label="4")
                client = FakeClient(reply=output)
                runner = _runner(NumberTask([sample]), client, warmup=False)
                runner.renderer = OpenThinkRenderer()
                metrics = runner.run()
                self.assertEqual(metrics.num_scored, 1)
                self.assertEqual(metrics.accuracy, expected)

    def test_scored_multi_turn_uses_server_parsed_reasoning_without_client_render(self):
        class NoLocalChatTemplateRenderer:
            # Models served via SGLang chat_encoding (e.g. DeepSeek-V4) have no
            # HuggingFace tokenizer.chat_template on the client.
            def render(self, messages):
                raise AssertionError("live multi-turn must not render client-side")

        cases = (
            (
                Generation(text="\n\n4", completion_tokens=6, reasoning="thinking 4"),
                1.0,
            ),
            (Generation(text="4", completion_tokens=2, reasoning=""), 1.0),
            (
                Generation(
                    text="", completion_tokens=6, reasoning="still thinking about 4"
                ),
                0.0,
            ),
            (
                Generation(
                    text="XML uses <think> tags; answer 4",
                    completion_tokens=8,
                    reasoning="done",
                ),
                1.0,
            ),
        )
        for final_reply, expected in cases:
            with self.subTest(final_reply=final_reply):
                client = FakeClient(
                    responses=[
                        Generation(text="step 1", completion_tokens=4, reasoning="r1"),
                        final_reply,
                    ]
                )
                runner = _runner(
                    NumberTask([Sample(turns=["a", "b"], label="4")]),
                    client,
                    concurrency=1,
                    warmup=False,
                )
                runner.renderer = NoLocalChatTemplateRenderer()
                runner.enable_thinking = True
                metrics = runner.run()
                self.assertEqual(metrics.num_scored, 1)
                self.assertEqual(metrics.accuracy, expected)
                self.assertEqual(
                    [params for _, params, _ in client.chat_requests],
                    [{"max_new_tokens": 8}, {"max_new_tokens": 8}],
                )

    def test_unscored_tasks_report_no_accuracy(self):
        metrics = _runner(ChatTask(), FakeClient(), warmup=False).run()
        self.assertIsNone(metrics.accuracy)
        self.assertEqual(metrics.num_scored, 0)

    def test_multi_turn_replays_history_with_system_prompt(self):
        client = FakeClient(reply="ok")
        metrics = _runner(ChatTask(), client, warmup=False).run()
        self.assertEqual(metrics.num_samples, 1)
        self.assertEqual(metrics.num_requests, 2)
        self.assertEqual(client.prompts, [])
        system = {"role": "system", "content": "be brief"}
        params = {"max_new_tokens": 8}
        self.assertEqual(
            client.chat_requests,
            [
                ([system, {"role": "user", "content": "hi"}], params, False),
                (
                    [
                        system,
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "ok"},
                        {"role": "user", "content": "again"},
                    ],
                    params,
                    False,
                ),
            ],
        )

    def test_multi_turn_keeps_reasoning_out_of_the_assistant_content(self):
        client = FakeClient(
            responses=[
                Generation(text="42", completion_tokens=9, reasoning="6 * 7"),
                Generation(text="because 6 * 7 = 42", completion_tokens=7),
            ]
        )
        runner = _runner(ChatTask(), client, concurrency=1, warmup=False)
        runner.enable_thinking = True
        runner.run()
        history, params, enable_thinking = client.chat_requests[1]
        self.assertEqual(params, {"max_new_tokens": 8})
        self.assertTrue(enable_thinking)
        self.assertEqual(
            history[2],
            {"role": "assistant", "content": "42", "reasoning_content": "6 * 7"},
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
        self.assertEqual(client.chat_requests, [])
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
                    "reasoning_parser": "qwen3",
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
        self.assertEqual(args[args.index("--reasoning-parser") + 1], "qwen3")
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


class _ChatHandler(BaseHTTPRequestHandler):
    bodies: list = []
    reply: dict = {}
    responder = None

    def do_POST(self):
        length = int(self.headers["Content-Length"])
        body = json.loads(self.rfile.read(length))
        cls = type(self)
        cls.bodies.append((self.path, body))
        if cls.responder is not None:
            status, reply = cls.responder(body)
        else:
            status, reply = 200, cls.reply
        payload = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        return


class ChatClientTest(unittest.TestCase):
    def _chat(self, reply, enable_thinking=False):
        handler = type("Handler", (_ChatHandler,), {"bodies": [], "reply": reply})
        httpd = HTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        client = SGLangClient(f"http://127.0.0.1:{httpd.server_address[1]}")
        generation = client.chat(
            [{"role": "user", "content": "hi"}],
            {"temperature": 0.0, "max_new_tokens": 64, "stop": ["\n\n"]},
            enable_thinking,
        )
        return generation, handler.bodies

    def test_chat_requests_spec_details_and_keeps_reasoning(self):
        generation, bodies = self._chat(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "hello",
                            "reasoning_content": "greet back",
                        }
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 12},
                "sglext": {
                    "spec_tokens_details": {
                        "spec_verify_ct": 4,
                        "spec_accept_length": 3.0,
                        "spec_accept_rate": 0.0,
                    }
                },
            },
            enable_thinking=True,
        )
        self.assertEqual(
            bodies,
            [
                (
                    "/v1/chat/completions",
                    {
                        "messages": [{"role": "user", "content": "hi"}],
                        "chat_template_kwargs": {"enable_thinking": True},
                        "return_spec_tokens_details": True,
                        "min_p": 0.0,
                        "repetition_penalty": 1.0,
                        "temperature": 0.0,
                        "max_completion_tokens": 64,
                        "stop": ["\n\n"],
                    },
                )
            ],
        )
        self.assertEqual(
            generation,
            Generation(
                text="hello",
                completion_tokens=12,
                spec_verify_count=4,
                spec_accept_length=3.0,
                reasoning="greet back",
            ),
        )

    def test_chat_zero_filled_or_missing_spec_details_read_as_absent(self):
        message = {"role": "assistant", "content": "ok"}
        for sglext in (
            {"spec_tokens_details": {"spec_verify_ct": 0, "spec_accept_length": 0.0}},
            None,
        ):
            reply = {
                "choices": [{"message": message}],
                "usage": {"completion_tokens": 1},
            }
            if sglext is not None:
                reply["sglext"] = sglext
            generation, _ = self._chat(reply)
            self.assertIsNone(generation.spec_verify_count)
            self.assertIsNone(generation.spec_accept_length)
            self.assertIsNone(generation.reasoning)
            self.assertEqual(generation.assistant_message(), message)

    def _start_chat_server(self, responder):
        handler = type(
            "Handler",
            (_ChatHandler,),
            {"bodies": [], "responder": staticmethod(responder)},
        )
        httpd = HTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return SGLangClient(f"http://127.0.0.1:{httpd.server_address[1]}"), handler

    def test_chat_drops_enable_thinking_once_when_server_template_rejects_kwarg(self):
        def responder(body):
            if "chat_template_kwargs" in body:
                return 400, {
                    "error": {
                        "message": (
                            "TypeError: apply_chat_template() got an unexpected "
                            "keyword argument 'enable_thinking'"
                        )
                    }
                }
            return 200, {
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                "usage": {"completion_tokens": 2},
            }

        client, handler = self._start_chat_server(responder)
        first = client.chat(
            [{"role": "user", "content": "hi"}],
            {"max_new_tokens": 16},
            enable_thinking=False,
        )
        second = client.chat(
            [{"role": "user", "content": "again"}],
            {"max_new_tokens": 16},
            enable_thinking=False,
        )
        self.assertEqual(first.text, "ok")
        self.assertEqual(second.text, "ok")
        self.assertEqual(len(handler.bodies), 3)
        self.assertIn("chat_template_kwargs", handler.bodies[0][1])
        self.assertNotIn("chat_template_kwargs", handler.bodies[1][1])
        self.assertNotIn("chat_template_kwargs", handler.bodies[2][1])

    def test_chat_surfaces_unrelated_bad_request_without_retrying(self):
        def responder(_body):
            return 400, {
                "error": {
                    "message": (
                        "Conflicting thinking settings for Qwen4: "
                        "enable_thinking=True with reasoning_effort='off'"
                    )
                }
            }

        client, handler = self._start_chat_server(responder)
        with self.assertRaises(requests.HTTPError):
            client.chat(
                [{"role": "user", "content": "hi"}],
                {"max_new_tokens": 16},
                enable_thinking=True,
            )
        self.assertEqual(len(handler.bodies), 1)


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
