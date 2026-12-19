# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""HumanEval: Python function completion prompts."""

from __future__ import annotations

from typing import Iterable

from specforge.benchmarks.tasks.base import TASKS, BenchmarkTask, Sample

PROMPT = (
    "Write a solution to the following problem and make sure that it passes "
    "the tests:\n```python\n{prompt}\n```"
)


@TASKS.register
class HumanEvalTask(BenchmarkTask):
    name = "humaneval"
    description = "HumanEval; Python function completion prompts"
    max_new_tokens = 1024

    def load(self) -> Iterable[Sample]:
        from datasets import load_dataset

        rows = load_dataset("openai/openai_humaneval", split="test")
        for row in self.limit(rows):
            yield Sample(turns=[PROMPT.format(prompt=row["prompt"])])
