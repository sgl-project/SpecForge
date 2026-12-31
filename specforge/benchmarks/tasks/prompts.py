# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Prompt templates shared across built-in benchmark tasks."""

from __future__ import annotations

from typing import Any, Mapping

REASON_STEP_BY_STEP = (
    "\nPlease reason step by step, and put your final answer within \\boxed{}."
)

MULTIPLE_CHOICE_PROMPT = """\
Answer the following multiple choice question. The last line of your response \
should be of the following format: 'Answer: $LETTER' (without quotes) where \
LETTER is one of ABCD. Think step by step before answering.

{question}

A) {A}
B) {B}
C) {C}
D) {D}"""


def format_multiple_choice(question: str, choices: Mapping[str, Any]) -> str:
    return MULTIPLE_CHOICE_PROMPT.format(question=question.strip(), **choices)
