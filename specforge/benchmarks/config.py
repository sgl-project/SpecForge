# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Typed configuration for ``specforge benchmark``.

A benchmark run is described by one validated :class:`BenchmarkConfig`.  It can
come from a YAML/JSON file, from CLI flags, or from both (flags win), and dotted
``section.field=value`` overrides re-validate through the same schema, exactly
like ``specforge train``.
"""

from __future__ import annotations

import json
import types
from typing import Any, Dict, List, Mapping, Optional, Type, Union, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _unwrap_optional(annotation: Any) -> Any:
    if get_origin(annotation) in (Union, types.UnionType):
        non_none = [arg for arg in get_args(annotation) if arg is not type(None)]
        if len(non_none) == 1:
            return non_none[0]
    return annotation


def _is_mapping_annotation(annotation: Any) -> bool:
    return annotation is dict or get_origin(annotation) in (dict, Mapping)


def _is_structured_annotation(annotation: Any) -> bool:
    if annotation is Any:
        return True
    if isinstance(annotation, type) and issubclass(annotation, (BaseModel, dict, list)):
        return True
    return get_origin(annotation) in (dict, list, Mapping)


def _schema_field_annotation(schema: Any, key: str, path: str) -> Any:
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        if key not in schema.model_fields:
            raise ValueError(f"override path {path!r} does not exist")
        return _unwrap_optional(schema.model_fields[key].annotation)
    if _is_mapping_annotation(schema):
        args = get_args(schema)
        return _unwrap_optional(args[1]) if len(args) == 2 else Any
    raise ValueError(f"override path {path!r} does not exist")


def apply_dotted_overrides(
    raw: dict,
    overrides: List[str],
    *,
    model_cls: Type[BaseModel],
) -> dict:
    """Apply dotted ``section.field=value`` items to a plain config mapping.

    Paths are validated against ``model_cls`` so overrides can be applied
    before full validation (including populating omitted optional sections).
    ``null`` (or ``~``) clears a field to ``None``; structured values that look
    like YAML/JSON are parsed with ``yaml.safe_load``.
    """
    import yaml

    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override {item!r} is not of the form path=value")
        path, value = item.split("=", 1)
        keys = path.split(".")
        node = raw
        schema: Any = model_cls
        for key in keys[:-1]:
            schema = _schema_field_annotation(schema, key, path)
            is_model = isinstance(schema, type) and issubclass(schema, BaseModel)
            if not (is_model or _is_mapping_annotation(schema)):
                raise ValueError(f"override path {path!r} does not exist")
            existing = node.get(key)
            if existing is None:
                node[key] = {}
            elif not isinstance(existing, dict):
                raise ValueError(f"override path {path!r} does not exist")
            node = node[key]

        untyped = _is_mapping_annotation(schema)
        leaf_schema = _schema_field_annotation(schema, keys[-1], path)
        structured = _is_structured_annotation(leaf_schema)
        parse_untyped = untyped and leaf_schema is not str

        if value.strip() in ("null", "~"):
            value = None
        elif parse_untyped or (structured and value.lstrip().startswith(("[", "{"))):
            try:
                value = yaml.safe_load(value)
            except yaml.YAMLError as exc:
                raise ValueError(
                    f"override {path!r} contains an invalid structured value"
                ) from exc
        node[keys[-1]] = value
    return raw


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TaskConfig(StrictModel):
    """One task to run: a registered dataset plus how much of it to use."""

    #: Registered task name (see ``specforge benchmark --list-tasks``).
    name: str
    #: Number of samples to run; ``None`` runs the whole dataset.
    num_samples: Optional[int] = Field(default=None, gt=0)
    #: Dataset subsets/configs for tasks that support them (C-Eval, MMLU).
    subset: Optional[List[str]] = None
    #: Per-task generation cap; ``None`` uses the task's own default.
    max_new_tokens: Optional[int] = Field(default=None, gt=0)
    #: Local dataset path for file-backed tasks (e.g. ``jsonl``).
    path: Optional[str] = None
    #: Optional task-specific settings (e.g. ``{"history_mode": "live"}``).
    options: Dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def parse(cls, spec: str) -> "TaskConfig":
        """Parse the compact CLI form ``name[:num_samples[:subset,subset...]]``."""
        parts = spec.split(":")
        if len(parts) > 3 or not parts[0]:
            raise ValueError(
                f"invalid task spec {spec!r}; expected name[:num_samples[:subset,...]]"
            )
        name = parts[0]
        num_samples = None
        subset = None
        if len(parts) >= 2 and parts[1]:
            try:
                num_samples = int(parts[1])
            except ValueError as exc:
                raise ValueError(
                    f"invalid task spec {spec!r}; num_samples must be an integer"
                ) from exc
        if len(parts) == 3 and parts[2]:
            subset = [item for item in parts[2].split(",") if item]
        return cls(name=name, num_samples=num_samples, subset=subset)


class SamplingConfig(StrictModel):
    """Sampling parameters sent with every request."""

    temperature: float = Field(default=0.0, ge=0.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    #: ``-1`` disables top-k.  ``1`` is greedy at every temperature; SGLang
    #: already decodes greedily when ``temperature`` is 0.
    top_k: int = Field(default=-1, ge=-1)
    #: Global override replacing each task's default ``max_new_tokens`` when set.
    max_new_tokens: Optional[int] = Field(default=None, gt=0)

    @field_validator("top_k")
    @classmethod
    def _reject_zero_top_k(cls, value: int) -> int:
        if value == 0:
            raise ValueError("top_k must be -1 (disabled) or at least 1")
        return value


class ServerConfig(StrictModel):
    """Where the SGLang server is, or how to launch it."""

    base_url: str = "http://127.0.0.1:30000"
    #: Launch a server per matrix entry instead of using a running one.
    launch: bool = False
    #: Seconds to wait for a launched server to report healthy.
    launch_timeout_seconds: int = Field(default=600, gt=0)
    #: Per-request HTTP timeout.
    request_timeout_seconds: int = Field(default=3600, gt=0)
    #: ``--reasoning-parser`` for a launched server (e.g. ``qwen3``, ``qwen4``,
    #: ``deepseek-r1``). Reasoning models need it so live multi-turn history
    #: keeps reasoning separate from the answer; Qwen4 requires ``qwen4``
    #: because ``</think>`` is a special token in its tokenizer.
    reasoning_parser: Optional[str] = None
    #: Extra ``sglang.launch_server`` arguments passed through verbatim, e.g.
    #: ``["--tp-size", "2", "--mem-fraction-static", "0.8"]``.
    args: List[str] = Field(default_factory=list)
    #: Extra environment variables for the launched server process.
    env: Dict[str, str] = Field(default_factory=dict)


EAGLE_ALGORITHMS = frozenset({"EAGLE", "EAGLE3"})
DFLASH_ALGORITHMS = frozenset({"DFLASH", "DSPARK"})


class SpeculativeConfig(StrictModel):
    """One server configuration in the benchmark matrix.

    An entry without an algorithm (and with ``steps`` unset or ``0``) is the
    target-only baseline.  Speculative entries support both EAGLE-family
    algorithms (``EAGLE``, ``EAGLE3``, configured via ``steps`` / ``topk`` /
    ``draft_tokens``) and DFlash-family algorithms (``DFLASH`` including
    DFlash2, and ``DSPARK``, configured via optional ``block_size`` or
    ``draft_tokens``).
    """

    #: Human-readable label; derived from the fields when omitted.
    label: Optional[str] = None
    #: Request concurrency and server ``--max-running-requests`` for this
    #: entry; ``None`` uses the top-level ``concurrency``.
    batch_size: Optional[int] = Field(default=None, gt=0)
    #: Speculative algorithm name (e.g. ``EAGLE``, ``EAGLE3``, ``DFLASH``,
    #: ``DSPARK``).  Defaults to ``EAGLE3`` when ``steps > 0`` is given.
    algorithm: Optional[str] = None
    #: Per-entry draft model path; overrides the top-level ``draft_model``.
    draft_model: Optional[str] = None
    #: EAGLE-family tree parameters (``steps: 0`` is accepted as a baseline).
    steps: Optional[int] = Field(default=None, ge=0)
    topk: Optional[int] = Field(default=None, gt=0)
    #: EAGLE-family total draft tokens, or explicit DFlash/DSpark verify window.
    draft_tokens: Optional[int] = Field(default=None, gt=0)
    #: DFlash/DSpark block size (``--speculative-dflash-block-size`` or
    #: ``--speculative-dspark-block-size``); omit to infer from draft checkpoint.
    block_size: Optional[int] = Field(default=None, gt=0)
    #: Extra ``sglang.launch_server`` flags appended for this entry only.
    args: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_speculative(self) -> "SpeculativeConfig":
        if self.algorithm is not None:
            self.algorithm = self.algorithm.strip().upper() or None

        steps = self.steps or 0
        if self.algorithm is None:
            if steps > 0:
                self.algorithm = "EAGLE3"
            elif self.topk is not None or self.draft_tokens is not None:
                raise ValueError(
                    "algorithm is required when setting topk or draft_tokens "
                    "without positive steps"
                )
            elif self.block_size is not None:
                raise ValueError(
                    "algorithm (e.g. DFLASH or DSPARK) is required when setting "
                    "block_size"
                )
            else:
                return self

        if self.block_size is not None and self.algorithm not in DFLASH_ALGORITHMS:
            raise ValueError(
                "block_size is only supported for DFlash-family algorithms, "
                f"not {self.algorithm}"
            )
        if self.algorithm in EAGLE_ALGORITHMS:
            if steps <= 0:
                raise ValueError(
                    f"{self.algorithm} speculative entries need positive steps, "
                    f"topk, and draft_tokens (got steps={self.steps}, "
                    f"topk={self.topk}, draft_tokens={self.draft_tokens})"
                )
            if self.topk is None or self.draft_tokens is None:
                raise ValueError(
                    f"{self.algorithm} speculative entries need positive topk and "
                    f"draft_tokens (got steps={self.steps}, topk={self.topk}, "
                    f"draft_tokens={self.draft_tokens})"
                )
        elif self.algorithm in DFLASH_ALGORITHMS:
            if steps > 0 or self.topk is not None:
                raise ValueError(
                    f"{self.algorithm} does not use steps or topk; configure "
                    "block_size or draft_tokens instead"
                )
            if self.block_size is not None and self.draft_tokens is not None:
                raise ValueError(
                    f"{self.algorithm} entry cannot set both block_size and "
                    "draft_tokens"
                )
        return self

    @property
    def enabled(self) -> bool:
        return self.algorithm is not None

    def describe(self) -> str:
        if self.label:
            return self.label
        if not self.enabled:
            return "baseline"
        alg = self.algorithm.lower()
        if self.algorithm in EAGLE_ALGORITHMS:
            return f"{alg}-s{self.steps}-k{self.topk}-d{self.draft_tokens}"
        if self.algorithm in DFLASH_ALGORITHMS:
            if self.block_size is not None:
                return f"{alg}-b{self.block_size}"
            if self.draft_tokens is not None and self.draft_tokens > 0:
                return f"{alg}-d{self.draft_tokens}"
            return alg
        parts = [alg]
        if self.steps:
            parts.append(f"s{self.steps}")
        if self.topk:
            parts.append(f"k{self.topk}")
        if self.draft_tokens:
            parts.append(f"d{self.draft_tokens}")
        return "-".join(parts)


class OutputConfig(StrictModel):
    """Where the JSON report goes: ``<dir>/<name>_<timestamp>.json``."""

    dir: str = "./benchmark_results"
    name: str = "benchmark"


class BenchmarkConfig(StrictModel):
    """Everything ``specforge benchmark`` needs for one invocation."""

    #: Target model path or Hugging Face id; supplies the tokenizer and chat
    #: template, and the served model when launching.
    model: str
    #: Draft model path; required to launch a speculative server.
    draft_model: Optional[str] = None
    tasks: List[TaskConfig] = Field(min_length=1)
    #: Server configurations to sweep.  Requires ``server.launch: true``;
    #: rejected when measuring an already-running server.
    matrix: Optional[List[SpeculativeConfig]] = None
    server: ServerConfig = Field(default_factory=ServerConfig)
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    #: Concurrent requests during the timed phase.
    concurrency: int = Field(default=1, gt=0)
    #: Send one concurrency-sized untimed batch before measuring.
    warmup: bool = True
    #: Pass ``enable_thinking`` to chat templates that support it.
    enable_thinking: bool = False
    trust_remote_code: bool = False
    #: Seed for tasks that randomize (e.g. GPQA choice order).
    seed: int = 42
    #: Importable modules that register additional tasks on import.
    plugins: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_launch_settings(self) -> "BenchmarkConfig":
        if not self.server.launch:
            if self.matrix is not None:
                raise ValueError(
                    "matrix is only used when server.launch is true; a running "
                    "server is measured with its current configuration"
                )
            if self.server.reasoning_parser is not None:
                raise ValueError(
                    "server.reasoning_parser is only used when server.launch is "
                    "true; start a running server with --reasoning-parser instead"
                )
            return self
        if self.matrix is None:
            self.matrix = [SpeculativeConfig()]
        if not self.matrix:
            raise ValueError("matrix must list at least one entry when launching")
        for entry in self.matrix:
            if entry.enabled and not (entry.draft_model or self.draft_model):
                raise ValueError(
                    "draft_model is required to launch a speculative server "
                    f"(missing for matrix entry {entry.describe()!r})"
                )
        labels = [entry.describe() for entry in self.matrix]
        if len(set(labels)) != len(labels):
            raise ValueError(f"matrix labels must be unique, got {labels}")
        return self

    @classmethod
    def from_file(cls, path: str) -> "BenchmarkConfig":
        return cls.model_validate(_read_mapping(path))

    def with_overrides(self, overrides: List[str]) -> "BenchmarkConfig":
        if not overrides:
            return self
        return type(self).model_validate(
            apply_dotted_overrides(
                self.model_dump(), list(overrides), model_cls=type(self)
            )
        )


def _read_mapping(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        if path.endswith((".yaml", ".yml")):
            import yaml

            raw = yaml.safe_load(handle)
        else:
            raw = json.load(handle)
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"benchmark config {path!r} must be a mapping")
    return raw


#: CLI flag name -> dotted config path.  Flags override the config file.
CLI_FIELD_PATHS = {
    "model": "model",
    "draft_model": "draft_model",
    "base_url": "server.base_url",
    "launch_server": "server.launch",
    "concurrency": "concurrency",
    "max_new_tokens": "sampling.max_new_tokens",
    "output_dir": "output.dir",
    "name": "output.name",
    "trust_remote_code": "trust_remote_code",
    "enable_thinking": "enable_thinking",
    "reasoning_parser": "server.reasoning_parser",
}


def build_config(
    config_path: Optional[str],
    cli_values: Dict[str, Any],
    tasks: List[str],
    overrides: List[str],
) -> BenchmarkConfig:
    """Compose a config from a file, CLI flags, and dotted overrides.

    Precedence, lowest to highest: file, flags in ``cli_values`` whose value is
    not ``None``, ``--task`` specs (which replace any file tasks), overrides.
    Validation runs once after all sources (including overrides) are merged.
    """
    raw: Dict[str, Any] = _read_mapping(config_path) if config_path else {}
    for flag, path in CLI_FIELD_PATHS.items():
        value = cli_values.get(flag)
        if value is None:
            continue
        node = raw
        *parents, leaf = path.split(".")
        for key in parents:
            existing = node.get(key)
            if existing is None:
                node[key] = {}
            elif not isinstance(existing, dict):
                raise ValueError(f"config section {key!r} must be a mapping")
            node = node[key]
        node[leaf] = value
    if tasks:
        raw["tasks"] = [TaskConfig.parse(spec).model_dump() for spec in tasks]
    if overrides:
        raw = apply_dotted_overrides(raw, list(overrides), model_cls=BenchmarkConfig)
    return BenchmarkConfig.model_validate(raw)


__all__ = [
    "BenchmarkConfig",
    "DFLASH_ALGORITHMS",
    "EAGLE_ALGORITHMS",
    "OutputConfig",
    "SamplingConfig",
    "ServerConfig",
    "SpeculativeConfig",
    "TaskConfig",
    "build_config",
    "CLI_FIELD_PATHS",
]
