# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Answer extraction and comparison helpers shared by scored tasks."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import textwrap
import uuid
from typing import Optional

REASON_STEP_BY_STEP = (
    "\nPlease reason step by step, and put your final answer within \\boxed{}."
)

_NUMBER = re.compile(r"[-+]?\d*\.?\d+(?:e[-+]?\d+)?", re.IGNORECASE)
_GROUPED_NUMBER = re.compile(
    # A complete scalar or a numeric TeX argument; commas in a tuple delimit entries.
    r"(?:^|(?<=\{))[-+]?\d{1,3}(?:,\d{3})+(?:\.\d*)?(?:e[-+]?\d+)?"
    r"(?=(?:_(?:\d+|\{\d+\}))?(?:\}|$))",
    re.IGNORECASE,
)
_CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
_FUNCTION = re.compile(r"(def\s+\w+\s*\(.*?)(?=\n\S|\Z)", re.DOTALL)
_UNIT = re.compile(r"\\(?:text|mbox)\{\s")
_BRACED_COMMAND = re.compile(r"\\(frac|sqrt)(?![A-Za-z])")
_TEX_COMMAND = re.compile(r"\\(?:[A-Za-z]+|.)")
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


def strip_reasoning(output: str, prompt: str = "") -> str:
    """Return the part of ``output`` a reasoning model gives as its answer.

    ``/generate`` returns raw text, so a thinking model's reply carries its
    ``<think>...</think>`` block, and some chat templates (e.g. DeepSeek-R1)
    open that block in the prompt so the reply only has the closing tag.
    Scoring the reasoning would read draft code, intermediate numbers, or a
    rejected choice as the answer.  Text after the last ``</think>`` is the
    answer; a reply whose reasoning never closed (``<think>`` in the reply or
    left open at the end of ``prompt``) has no answer and maps to ``""``.
    """
    close = output.rfind(_THINK_CLOSE)
    if close >= 0:
        return output[close + len(_THINK_CLOSE) :].lstrip()
    if _THINK_OPEN in output or prompt.rfind(_THINK_OPEN) > prompt.rfind(_THINK_CLOSE):
        return ""
    return output


def extract_boxed(text: str) -> Optional[str]:
    """Return the content of the last ``\\boxed{...}``, handling nested braces."""
    start = text.rfind("\\boxed")
    if start < 0:
        return None
    index = start + len("\\boxed")
    while index < len(text) and text[index].isspace():
        index += 1
    if index >= len(text):
        return None
    if text[index] != "{":
        # ``\boxed 42`` without braces: take the next token.
        match = re.match(r"\S+", text[index:])
        return match.group(0) if match else None
    depth = 0
    for end in range(index, len(text)):
        if text[end] == "{":
            depth += 1
        elif text[end] == "}":
            depth -= 1
            if depth == 0:
                return text[index + 1 : end].strip()
    return None


def extract_last_number(text: str) -> Optional[str]:
    """Return the last number in ``text`` with thousands separators removed."""
    matches = _NUMBER.findall(text.replace(",", ""))
    return matches[-1] if matches else None


def extract_final_number(text: str) -> Optional[str]:
    """Boxed answer when present, otherwise the last number in the text."""
    boxed = extract_boxed(text)
    if boxed is not None:
        return extract_last_number(boxed) or boxed
    return extract_last_number(text)


def _normalize_number(answer: str) -> str:
    answer = answer.strip().rstrip(".")
    if "," not in answer:
        return answer
    return _GROUPED_NUMBER.sub(lambda match: match[0].replace(",", ""), answer)


def numbers_equal(prediction: Optional[str], label: Optional[str]) -> bool:
    """Compare two answers as numbers, falling back to normalized strings."""
    if prediction is None or label is None:
        return False
    pred = _normalize_number(prediction)
    ref = _normalize_number(label)
    if pred == ref:
        return True
    try:
        return abs(float(pred) - float(ref)) < 1e-6
    except ValueError:
        return False


def _drop_units(text: str) -> str:
    """Drop a trailing unit such as ``5.4 \\text{ cents}`` or ``15\\mbox{ cm}^2``.

    As in the reference MATH answer normalization, a ``\\text{`` or ``\\mbox{``
    group that starts with a space is a unit; the answer is what precedes it.
    """
    match = _UNIT.search(text)
    if match is None or not text[: match.start()].strip():
        return text
    return text[: match.start()]


def _argument_end(text: str, start: int) -> Optional[int]:
    """Return where the TeX argument starting at ``start`` ends, or ``None``."""
    if start >= len(text) or text[start] == "}":
        return None
    if text[start] == "{":
        depth = 0
        for end in range(start, len(text)):
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
                if depth == 0:
                    return end + 1
        return None
    if text[start] == "\\":
        command = _TEX_COMMAND.match(text, start)
        return command.end() if command else None
    return start + 1


def _brace_arguments(text: str) -> str:
    """Brace the shorthand arguments of ``\\frac`` and ``\\sqrt``.

    TeX reads ``\\frac43`` as ``\\frac{4}{3}`` and ``\\sqrt2`` as ``\\sqrt{2}``;
    MATH labels use both spellings, so they are compared in the braced form.
    """
    parts = []
    index = 0
    while (match := _BRACED_COMMAND.search(text, index)) is not None:
        parts.append(text[index : match.end()])
        index = match.end()
        if match[1] == "sqrt" and text.startswith("[", index):
            close = text.find("]", index)
            if close < 0:
                break
            parts.append(text[index : close + 1])
            index = close + 1
        for _ in range(2 if match[1] == "frac" else 1):
            end = _argument_end(text, index)
            if end is None:
                break
            argument = text[index:end]
            if argument.startswith("{"):
                argument = argument[1:-1]
            parts.append("{" + _brace_arguments(argument) + "}")
            index = end
    parts.append(text[index:])
    return "".join(parts)


def normalize_math(answer: str) -> str:
    """Canonicalize a LaTeX/plain math answer for string comparison."""
    text = _drop_units(answer.strip())
    text = re.sub(r"\\(?:text|mbox)\{([^}]*)\}", r"\1", text)
    text = text.replace("\\left", "").replace("\\right", "")
    text = text.replace("\\!", "").replace("\\,", "").replace("\\;", "")
    # Drop an escaped dollar sign whole; removing only "$" leaves a backslash.
    text = text.replace("\\$", "").replace("$", "").replace(" ", "")
    # Degree markers, as in the reference MATH answer normalization.
    text = re.sub(r"\^\{\\circ\}|\^\\circ", "", text)
    text = re.sub(r"\\dfrac|\\tfrac", r"\\frac", text)
    text = _brace_arguments(text)
    text = _normalize_number(text)
    return text.lower()


def math_answers_equal(prediction: Optional[str], label: Optional[str]) -> bool:
    if prediction is None or label is None:
        return False
    return numbers_equal(normalize_math(prediction), normalize_math(label))


def extract_choice(text: str, choices: str = "ABCD") -> Optional[str]:
    """Return the selected multiple-choice letter.

    Explicit ``\\boxed{X}`` and ``Answer: X`` style markers win; otherwise the
    last standalone uppercase letter from ``choices`` is used.
    """
    letters = re.escape(choices)
    explicit = [
        rf"\\boxed\{{\s*(?:\\text\{{\s*)?([{letters}])(?:\s*\}})?\s*\}}",
        rf"(?:(?i:answer)|答案)\s*(?:\*\*|__|\*)?\s*"
        rf"(?:(?i:is)|为|是|[:：])"
        rf"(?:\s*(?:(?i:is)|为|是|[:：]|\*\*|__|\*|`|\(|\[))*\s*"
        rf"([{letters}])(?![A-Za-z])",
    ]
    for pattern in explicit:
        matches = re.findall(pattern, text)
        if matches:
            return matches[-1]
    matches = re.findall(rf"(?<![A-Za-z])([{letters}])(?![A-Za-z])", text)
    return matches[-1] if matches else None


def _dedent_block(code: str) -> Optional[str]:
    # str.strip() would unindent only the first line of an indented body
    cleaned = textwrap.dedent(code).strip("\r\n")
    return cleaned if cleaned.strip() else None


def extract_python_code(text: str) -> Optional[str]:
    """Return the first fenced Python block, else the first function, else all."""
    blocks = _CODE_BLOCK.findall(text)
    if blocks:
        return _dedent_block(blocks[0])
    match = _FUNCTION.search(text)
    if match:
        return match.group(1).strip()
    return _dedent_block(text)


def run_python_tests(program: str, timeout_seconds: float = 10.0) -> bool:
    """Run ``program`` in a fresh interpreter and verify it reaches the end marker.

    The program is model-generated code plus test assertions.  Checking an
    end-of-script marker prevents model code that exits early with status 0
    (e.g. ``unittest.main()``) from skipping the test harness.  A subprocess
    isolates the benchmark from infinite loops and crashes, but it is not a
    security sandbox: only run scored code tasks in an isolated environment.
    """
    with tempfile.TemporaryDirectory(prefix="specforge-bench-") as workdir:
        path = os.path.join(workdir, "program.py")
        # a file, not stdout: generated code may print without bound
        marker = os.path.join(workdir, f"passed-{uuid.uuid4().hex}")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(
                f"{program}\n"
                "import pathlib as _specforge_pathlib\n"
                f"_specforge_pathlib.Path({marker!r}).touch()\n"
            )
        try:
            completed = subprocess.run(
                [sys.executable, path],
                cwd=workdir,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False
        return completed.returncode == 0 and os.path.exists(marker)


__all__ = [
    "REASON_STEP_BY_STEP",
    "extract_boxed",
    "extract_choice",
    "extract_final_number",
    "extract_last_number",
    "extract_python_code",
    "math_answers_equal",
    "normalize_math",
    "numbers_equal",
    "run_python_tests",
    "strip_reasoning",
]
