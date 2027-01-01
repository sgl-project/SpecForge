# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""AIME 2024: olympiad math prompts with long reasoning generations."""

from __future__ import annotations

from typing import Iterable

from specforge.benchmarks.tasks.base import TASKS, BenchmarkTask, Sample
from specforge.benchmarks.tasks.prompts import REASON_STEP_BY_STEP


@TASKS.register
class AIMETask(BenchmarkTask):
    name = "aime"
    description = "AIME 2024; olympiad math prompts with 32k generation cap"
    max_new_tokens = 32768

    def load(self) -> Iterable[Sample]:
        from datasets import load_dataset

        rows = load_dataset("Maxwell-Jia/AIME_2024", split="train")
        for row in self.limit(rows):
            yield Sample(turns=[row["Problem"] + REASON_STEP_BY_STEP])
