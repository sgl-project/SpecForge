# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""GSM8K: grade-school math word problem prompts."""

from __future__ import annotations

from typing import Iterable

from specforge.benchmarks.tasks.base import TASKS, BenchmarkTask, Sample

REASON_STEP_BY_STEP = (
    "\nPlease reason step by step, and put your final answer within \\boxed{}."
)


@TASKS.register
class GSM8KTask(BenchmarkTask):
    name = "gsm8k"
    description = "GSM8K test split; grade-school math reasoning prompts"

    def load(self) -> Iterable[Sample]:
        from datasets import load_dataset

        rows = load_dataset("openai/gsm8k", "main", split="test")
        for row in self.limit(rows):
            yield Sample(turns=[row["question"] + REASON_STEP_BY_STEP])
