# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""MMStar: multimodal visual question prompts for vision-language models."""

from __future__ import annotations

import os
import shutil
import tempfile
from typing import Iterable, Optional

from specforge.benchmarks.tasks.base import TASKS, BenchmarkTask, Sample


@TASKS.register
class MMStarTask(BenchmarkTask):
    name = "mmstar"
    description = "MMStar val split; multimodal image-question prompts"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._image_dir: Optional[str] = None

    def load(self) -> Iterable[Sample]:
        from datasets import load_dataset

        self._image_dir = tempfile.mkdtemp(prefix="specforge-mmstar-")
        rows = load_dataset("Lin-Chen/MMStar", split="val")
        for index, row in enumerate(self.limit(rows)):
            path = os.path.join(self._image_dir, f"{index}.jpg")
            row["image"].convert("RGB").save(path, "JPEG")
            yield Sample(
                request_messages=[
                    [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image"},
                                {"type": "text", "text": row["question"]},
                            ],
                        }
                    ]
                ],
                image=path,
            )

    def cleanup(self) -> None:
        if self._image_dir and os.path.isdir(self._image_dir):
            shutil.rmtree(self._image_dir, ignore_errors=True)
        self._image_dir = None
