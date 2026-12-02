# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""MT-Bench: two-turn open-ended conversations, unscored."""

from __future__ import annotations

from typing import Iterable

from specforge.benchmarks.tasks.base import TASKS, BenchmarkTask, Sample


CATEGORIES = {
    "coding",
    "extraction",
    "humanities",
    "math",
    "reasoning",
    "roleplay",
    "stem",
    "writing",
}


@TASKS.register
class MTBenchTask(BenchmarkTask):
    name = "mtbench"
    description = "MT-Bench 80 two-turn prompts; throughput and acceptance only"
    supports_subsets = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        unknown = sorted(set(self.subset or ()) - CATEGORIES - {"all"})
        if unknown:
            raise ValueError(f"unknown MT-Bench categories {unknown}")

    def load(self) -> Iterable[Sample]:
        from datasets import load_dataset

        rows = load_dataset("HuggingFaceH4/mt_bench_prompts", split="train")
        if self.subset and "all" not in self.subset:
            rows = (row for row in rows if row["category"] in self.subset)
        for row in self.limit(rows):
            yield Sample(turns=list(row["prompt"]))
