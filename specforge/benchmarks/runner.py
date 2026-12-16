# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Drive tasks against an SGLang server and collect metrics.

Request scheduling is adapted from z-lab/dflash's MIT-licensed benchmark:
https://github.com/z-lab/dflash/blob/main/dflash/benchmark.py

The runner is speculative-algorithm agnostic; it reads whatever telemetry the
server returns.
"""

from __future__ import annotations

import importlib
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from specforge.benchmarks.client import PromptRenderer, SGLangClient
from specforge.benchmarks.config import BenchmarkConfig, SpeculativeConfig, TaskConfig
from specforge.benchmarks.report import (
    BenchmarkReport,
    RunRecord,
    TaskMetrics,
    format_summary,
)
from specforge.benchmarks.server import ManagedServer, build_server_args
from specforge.benchmarks.tasks import TASKS, BenchmarkTask, Sample
from specforge.benchmarks.tasks.answers import prompt_opens_reasoning, strip_reasoning


@dataclass(frozen=True)
class RequestStats:
    """Per-request token count and speculative verification telemetry."""

    completion_tokens: int
    spec_verify_count: Optional[int] = None
    spec_accept_length: Optional[float] = None


@dataclass
class SampleOutcome:
    """Everything one conversation produced across its turns."""

    final_output: str
    requests: List[RequestStats] = field(default_factory=list)
    failed: bool = False
    #: Prompt that produced ``final_output``; tells whether it opened reasoning.
    final_prompt: str = ""

    @property
    def output_tokens(self) -> int:
        return sum(req.completion_tokens for req in self.requests)

    @property
    def spec_verify_count(self) -> int:
        return sum(
            req.spec_verify_count
            for req in self.requests
            if req.spec_verify_count is not None and req.spec_verify_count > 0
        )

    @property
    def num_requests(self) -> int:
        return len(self.requests)


@dataclass
class TaskRunner:
    """Runs one task's samples through the server and aggregates the result."""

    task: BenchmarkTask
    client: SGLangClient
    renderer: PromptRenderer
    sampling_params: Dict[str, Any]
    concurrency: int
    warmup: bool = True
    progress: bool = True
    enable_thinking: bool = False

    def run(self) -> TaskMetrics:
        samples = self.task.samples()
        if not samples:
            raise ValueError(f"task {self.task.name!r} produced no samples")
        if self.warmup:
            self._run_batch(samples[: self.concurrency], timed=False)
            self.client.flush_cache()
        start = time.perf_counter()
        outcomes = self._run_batch(samples, timed=True)
        elapsed = time.perf_counter() - start
        return self._aggregate(samples, outcomes, elapsed)

    def _run_batch(self, samples: List[Sample], timed: bool) -> List[SampleOutcome]:
        outcomes: List[Optional[SampleOutcome]] = [None] * len(samples)
        stop_event = threading.Event()
        executor = ThreadPoolExecutor(max_workers=self.concurrency)
        interrupted = False
        try:
            futures = {
                executor.submit(self._run_sample, sample, stop_event): index
                for index, sample in enumerate(samples)
            }
            iterator = as_completed(futures)
            if self.progress:
                from tqdm import tqdm

                label = self.task.name + ("" if timed else " (warmup)")
                iterator = tqdm(iterator, total=len(futures), desc=label, leave=False)
            for future in iterator:
                outcomes[futures[future]] = future.result()
        except BaseException:
            interrupted = True
            stop_event.set()
            raise
        finally:
            executor.shutdown(wait=not interrupted, cancel_futures=interrupted)
        return outcomes  # type: ignore[return-value]

    def _run_sample(
        self, sample: Sample, stop_event: Optional[threading.Event] = None
    ) -> SampleOutcome:
        import requests

        outcome = SampleOutcome(final_output="")
        try:
            if sample.request_messages is not None:
                for prefix in sample.request_messages:
                    if stop_event is not None and stop_event.is_set():
                        return outcome
                    prompt = self.renderer.render(prefix)
                    generation = self.client.generate(
                        prompt,
                        self.sampling_params,
                        image_path=sample.image,
                    )
                    outcome.final_output = generation.text
                    outcome.final_prompt = prompt
                    outcome.requests.append(
                        RequestStats(
                            completion_tokens=generation.completion_tokens,
                            spec_verify_count=generation.spec_verify_count,
                            spec_accept_length=generation.spec_accept_length,
                        )
                    )
                return outcome

            messages: List[Dict[str, Any]] = []
            system_prompt = (
                sample.system_prompt
                if sample.system_prompt is not None
                else self.task.system_prompt
            )
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            # A live conversation sends each reply back as the next turn's history.
            # The chat endpoint returns it in the fields the chat template renders,
            # keeping reasoning separate from the answer.
            live_conversation = len(sample.turns) > 1
            for index, turn in enumerate(sample.turns):
                if stop_event is not None and stop_event.is_set():
                    return outcome
                messages.append({"role": "user", "content": turn})
                if live_conversation:
                    params = self.sampling_params
                    if self.task.scored and index == len(sample.turns) - 1:
                        prompt = self.renderer.render(messages)
                        if prompt_opens_reasoning(prompt):
                            # This reply is scored, never replayed. Keep the closing
                            # marker so an empty thought differs from a cut-off one.
                            outcome.final_prompt = prompt
                            params = dict(
                                params,
                                separate_reasoning=False,
                                skip_special_tokens=False,
                            )
                    generation = self.client.chat(
                        messages, params, self.enable_thinking
                    )
                else:
                    outcome.final_prompt = self.renderer.render(messages)
                    generation = self.client.generate(
                        outcome.final_prompt,
                        self.sampling_params,
                    )
                messages.append(generation.assistant_message())
                outcome.final_output = generation.text
                outcome.requests.append(
                    RequestStats(
                        completion_tokens=generation.completion_tokens,
                        spec_verify_count=generation.spec_verify_count,
                        spec_accept_length=generation.spec_accept_length,
                    )
                )
            return outcome
        except requests.RequestException as exc:
            print(f"Warning: request failed in {self.task.name}: {exc}")
            outcome.failed = True
            return outcome

    def _aggregate(
        self, samples: List[Sample], outcomes: List[SampleOutcome], elapsed: float
    ) -> TaskMetrics:
        num_failed = sum(1 for outcome in outcomes if outcome.failed)
        all_requests = [
            req
            for outcome in outcomes
            if not outcome.failed
            for req in outcome.requests
        ]
        output_tokens = sum(req.completion_tokens for req in all_requests)

        macro_values: List[float] = []
        micro_length_sum = 0.0
        micro_verify_sum = 0
        for req in all_requests:
            verify = req.spec_verify_count
            accept = req.spec_accept_length
            if verify is not None:
                if verify <= 0:
                    continue
                if accept is not None:
                    tau_i = accept
                    length_i = verify * accept
                else:
                    length_i = float(req.completion_tokens)
                    tau_i = length_i / verify
                macro_values.append(tau_i)
                micro_length_sum += length_i
                micro_verify_sum += verify
            elif accept is not None:
                macro_values.append(accept)

        accept_length_macro = statistics.fmean(macro_values) if macro_values else None
        accept_length_micro = (
            micro_length_sum / micro_verify_sum if micro_verify_sum > 0 else None
        )

        accuracy = None
        num_scored = 0
        if self.task.scored:
            verdicts = [
                self.task.score(
                    strip_reasoning(outcome.final_output, outcome.final_prompt),
                    sample.label,
                )
                for sample, outcome in zip(samples, outcomes)
                if not outcome.failed
            ]
            scored = [verdict for verdict in verdicts if verdict is not None]
            num_scored = len(scored)
            accuracy = sum(scored) / num_scored if num_scored else None
        return TaskMetrics(
            num_samples=len(samples),
            num_requests=len(all_requests),
            output_tokens=output_tokens,
            latency_seconds=elapsed,
            throughput_tokens_per_second=output_tokens / max(elapsed, 1e-12),
            accept_length_macro=accept_length_macro,
            accept_length_micro=accept_length_micro,
            spec_verify_count=micro_verify_sum or None,
            num_requests_with_acceptance_stats=len(macro_values),
            accuracy=accuracy,
            num_scored=num_scored,
            num_failed=num_failed,
        )


def load_plugins(modules: List[str]) -> None:
    """Import modules whose side effect is registering extra tasks."""
    for module in modules:
        importlib.import_module(module)


def build_task(spec: TaskConfig, seed: int) -> BenchmarkTask:
    kwargs: Dict[str, Any] = {
        "num_samples": spec.num_samples,
        "subset": spec.subset,
        "seed": seed,
    }
    if spec.path is not None:
        kwargs["path"] = spec.path
    if spec.options:
        kwargs["options"] = spec.options
    return TASKS.get(spec.name)(**kwargs)


def validate_tasks(config: BenchmarkConfig) -> None:
    """Load configured plugins and construct every task to fail fast on bad specs."""
    load_plugins(config.plugins)
    for spec in config.tasks:
        build_task(spec, config.seed)


def sampling_params_for(config: BenchmarkConfig, spec: TaskConfig, task: BenchmarkTask):
    """Per-task override wins over the global override, which wins over task default."""
    max_new_tokens = (
        spec.max_new_tokens or config.sampling.max_new_tokens or task.max_new_tokens
    )
    params: Dict[str, Any] = {
        "temperature": config.sampling.temperature,
        "top_p": config.sampling.top_p,
        "top_k": config.sampling.top_k,
        "max_new_tokens": max_new_tokens,
    }
    if task.stop:
        params["stop"] = list(task.stop)
    return params


def run_tasks(
    config: BenchmarkConfig,
    client: SGLangClient,
    renderer: PromptRenderer,
    entry: Optional[SpeculativeConfig],
    report: BenchmarkReport,
    progress: bool = True,
) -> None:
    """Run every configured task against the current server, appending to report."""
    concurrency = (entry.batch_size if entry else None) or config.concurrency
    for spec in config.tasks:
        label = f"[{entry.describe() if entry else 'server'}] {spec.name}"
        print(f"Running {label} (num_samples={spec.num_samples or 'all'})")
        with build_task(spec, config.seed) as task:
            metrics = TaskRunner(
                task=task,
                client=client,
                renderer=renderer,
                sampling_params=sampling_params_for(config, spec, task),
                concurrency=concurrency,
                warmup=config.warmup,
                progress=progress,
                enable_thinking=config.enable_thinking,
            ).run()
        client.flush_cache()
        report.runs.append(
            RunRecord(
                config=(
                    {"label": entry.describe(), **entry.model_dump(exclude={"label"})}
                    if entry
                    else None
                ),
                task=spec.model_dump(),
                metrics=metrics,
            )
        )


def run_benchmark(config: BenchmarkConfig, progress: bool = True) -> BenchmarkReport:
    """Execute the whole config: every matrix entry, every task."""
    validate_tasks(config)
    client = SGLangClient(config.server.base_url, config.server.request_timeout_seconds)
    renderer = PromptRenderer(
        config.model,
        trust_remote_code=config.trust_remote_code,
        enable_thinking=config.enable_thinking,
    )
    report = BenchmarkReport(
        model=config.model,
        draft_model=config.draft_model,
        sampling=config.sampling.model_dump(),
        concurrency=config.concurrency,
    )
    if config.server.launch:
        for entry in config.matrix:
            server = ManagedServer(
                client,
                build_server_args(config, entry),
                env=config.server.env,
                launch_timeout_seconds=config.server.launch_timeout_seconds,
            )
            with server:
                run_tasks(config, client, renderer, entry, report, progress)
    else:
        if not client.is_ready():
            raise RuntimeError(
                f"no healthy SGLang server at {config.server.base_url}; start one "
                "or set server.launch=true"
            )
        run_tasks(config, client, renderer, None, report, progress)
    return report


def main(config: BenchmarkConfig) -> int:
    report = run_benchmark(config)
    print()
    print(format_summary(report))
    path = report.write(config.output.dir, config.output.name)
    print(f"\nReport written to {path}")
    num_failed = sum(run.metrics.num_failed for run in report.runs)
    if num_failed:
        # tok/s and accuracy above cover only the samples that succeeded
        print(f"{num_failed} sample(s) failed; see the 'failed' column.")
        return 1
    return 0


__all__ = [
    "RequestStats",
    "SampleOutcome",
    "TaskRunner",
    "build_task",
    "load_plugins",
    "main",
    "run_benchmark",
    "run_tasks",
    "sampling_params_for",
    "validate_tasks",
]
