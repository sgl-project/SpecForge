# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""MBPP (sanitized): short Python synthesis prompts with reference asserts."""

from __future__ import annotations

from typing import Iterable, List

from specforge.benchmarks.tasks.base import TASKS, BenchmarkTask, Sample

PROMPT = (
    "You are an expert Python programmer, and here is your task: {text}\n"
    "Your code should pass these tests:\n\n{tests}\n"
)


@TASKS.register
class MBPPTask(BenchmarkTask):
    name = "mbpp"
    description = "MBPP sanitized test split; Python synthesis prompts"
    max_new_tokens = 1024

    def load(self) -> Iterable[Sample]:
        from datasets import load_dataset

        rows = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
        for row in self.limit(rows):
            tests: List[str] = list(row.get("test_list") or [])
            yield Sample(
                turns=[PROMPT.format(text=row["prompt"], tests="\n".join(tests))]
            )
