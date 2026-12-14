# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Plot a metric from saved SpecForge benchmark reports."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

METRICS: Dict[str, str] = {
    "output_throughput": "Output Throughput (tokens/s)",
    "accept_length": "Mean Acceptance Length — Micro & Macro (tokens)",
    "accept_length_macro": "Request-Level Mean Acceptance Length (tokens)",
    "accept_length_micro": "Step-Level Mean Acceptance Length (tokens)",
    "latency": "Total Elapsed Latency (s)",
    "accuracy": "Accuracy (%)",
}

_METRIC_TITLES: Dict[str, str] = {
    "output_throughput": "Output Throughput",
    "accept_length": "Mean Acceptance Length (Micro & Macro)",
    "accept_length_macro": "Request-Level Mean Acceptance Length",
    "accept_length_micro": "Step-Level Mean Acceptance Length",
    "latency": "Total Elapsed Latency",
    "accuracy": "Accuracy",
}

_PALETTE: Tuple[str, ...] = (
    "#2563EB",  # blue
    "#0D9488",  # teal
    "#7C3AED",  # violet
    "#D97706",  # amber
    "#E11D48",  # rose
    "#0284C7",  # sky
    "#4F46E5",  # indigo
    "#059669",  # emerald
)
_BASELINE_COLOR = "#94A3B8"
_TIMESTAMP_SUFFIX = re.compile(r"_\d{8}_\d{6}$")


@dataclass(frozen=True)
class PlotRow:
    """One measured row extracted from a current or legacy benchmark report."""

    method: str
    value: float
    concurrency: int
    concurrency_unit: str = "concurrency"
    is_baseline: bool = False
    primary_tag: Optional[str] = None
    secondary_value: Optional[float] = None
    secondary_tag: Optional[str] = None
    sampling: Optional[str] = None
    num_samples: Optional[int] = None
    subset: Tuple[str, ...] = ()
    task_path: Optional[str] = None
    qualifier: Optional[str] = None
    source_name: str = ""
    model: Optional[str] = None
    measured_samples: Optional[int] = None
    # The task_path display label omits parent directories.
    input_path: Optional[str] = None
    task_options: str = "{}"

    @property
    def baseline_key(self) -> Tuple[Any, ...]:
        """Match the workload, not the draft method or the plot label."""
        return (
            self.model,
            self.concurrency_unit,
            self.concurrency,
            self.sampling,
            self.num_samples,
            self.measured_samples,
            self.subset,
            self.input_path or self.task_path,
            self.task_options,
        )


@dataclass(frozen=True)
class BarSpec:
    """Positioned bar and annotation ready for rendering."""

    y: float
    value: float
    height: float
    color: str
    outlined: bool
    annotation: str
    bold: bool


@dataclass(frozen=True)
class PlotLayout:
    """Pure-Python layout plan computed before importing Matplotlib."""

    title: str
    subtitle: str
    xlabel: str
    has_paired: bool
    num_groups: int
    y_ticks: Tuple[float, ...]
    y_labels: Tuple[str, ...]
    bars: Tuple[BarSpec, ...]
    separators: Tuple[float, ...]


def _is_baseline_label(name: str) -> bool:
    normalized = name.strip().lower()
    return normalized in {
        "baseline",
        "target only",
        "target-only",
        "target_only",
    } or normalized.startswith(
        ("baseline-", "baseline_", "target-only-", "target_only_")
    )


def _short_stem(paths: Sequence[Path]) -> Dict[Path, str]:
    """Strip ``BenchmarkReport.write`` timestamps unless two stems would collide."""
    stripped = {
        path: _TIMESTAMP_SUFFIX.sub("", path.stem) or path.stem for path in paths
    }
    counts = Counter(stripped.values())
    return {
        path: (name if counts[name] == 1 else path.stem)
        for path, name in stripped.items()
    }


def _format_sampling(
    sampling: Optional[Dict[str, Any]], task_max_new_tokens: Optional[int]
) -> Optional[str]:
    """Format compact, non-redundant sampling parameters for subtitles or labels."""
    if not sampling and task_max_new_tokens is None:
        return None
    parts: List[str] = []
    if sampling:
        if "temperature" in sampling and sampling["temperature"] is not None:
            parts.append(f"temp={float(sampling['temperature']):g}")
        top_p = sampling.get("top_p")
        if top_p is not None and float(top_p) != 1.0:
            parts.append(f"top_p={float(top_p):g}")
        top_k = sampling.get("top_k")
        if top_k is not None and int(top_k) != -1:
            parts.append(f"top_k={int(top_k)}")
    max_tokens = (
        task_max_new_tokens
        if task_max_new_tokens is not None
        else (sampling.get("max_new_tokens") if sampling else None)
    )
    if max_tokens is not None:
        parts.append(f"max_tokens={int(max_tokens)}")
    return ", ".join(parts) if parts else None


def extract_rows(
    result: Any,
    dataset: str,
    metric: str,
    *,
    source_name: str = "",
    multi_file: bool = False,
) -> List[PlotRow]:
    """Extract structured rows for ``dataset`` and ``metric`` from one report."""
    if not isinstance(result, dict):
        raise ValueError("benchmark report must be a JSON object")

    model_name = result.get("model")
    if model_name is not None and not isinstance(model_name, str):
        raise ValueError("report 'model' field must be a string")

    if "runs" in result:
        if "concurrency" not in result:
            raise ValueError("current benchmark report is missing 'concurrency'")
        sampling_raw = result.get("sampling")
        if sampling_raw is not None and not isinstance(sampling_raw, dict):
            raise ValueError("report 'sampling' field must be an object")

        records = [run for run in result["runs"] if run["task"]["name"] == dataset]
        if not records:
            raise ValueError(f"no benchmark named {dataset!r}")

        field = {
            "output_throughput": "throughput_tokens_per_second",
            "latency": "latency_seconds",
        }.get(metric, metric)

        rows: List[PlotRow] = []
        for run in records:
            metrics_dict = run["metrics"]
            primary_tag: Optional[str] = None
            secondary_val: Optional[float] = None
            secondary_tag: Optional[str] = None

            if metric == "accept_length":
                micro = metrics_dict.get("accept_length_micro")
                macro = metrics_dict.get("accept_length_macro")
                if micro is None and macro is None:
                    continue
                if micro is not None and macro is not None:
                    value = float(micro)
                    primary_tag = "micro"
                    secondary_val = float(macro)
                    secondary_tag = "macro"
                elif micro is not None:
                    value = float(micro)
                    primary_tag = "micro"
                else:
                    value = float(macro)
                    primary_tag = "macro"
            else:
                raw_value = metrics_dict.get(field)
                if raw_value is None:
                    continue
                value = float(raw_value)

            config = run["config"]
            task = run["task"]
            subset = tuple(task.get("subset") or ())
            task_path = Path(task["path"]).name if task.get("path") else None
            sampling_str = _format_sampling(sampling_raw, task.get("max_new_tokens"))

            if config is None:
                draft_top = result.get("draft_model")
                if multi_file and source_name:
                    method = source_name
                elif draft_top:
                    method = Path(draft_top).name
                else:
                    method = "Existing server"
                concurrency = int(result["concurrency"])
                has_spec = (
                    metrics_dict.get("accept_length_micro") is not None
                    or metrics_dict.get("accept_length_macro") is not None
                    or bool(draft_top)
                )
                is_baseline = _is_baseline_label(method) or (
                    not has_spec
                    and bool(source_name)
                    and _is_baseline_label(source_name)
                )
                qualifier = None
            else:
                raw_label = config.get("label")
                if not isinstance(raw_label, str) or not raw_label.strip():
                    raise ValueError("run config 'label' must be a non-empty string")
                if (
                    multi_file
                    and source_name
                    and raw_label in {"Existing server", "server"}
                ):
                    method = source_name
                else:
                    method = raw_label
                concurrency = int(config.get("batch_size") or result["concurrency"])
                if "algorithm" in config or "steps" in config:
                    is_baseline = config.get("algorithm") is None and not config.get(
                        "steps"
                    )
                else:
                    is_baseline = _is_baseline_label(method)
                draft_override = config.get("draft_model")
                extra_args = config.get("args") or []
                qualifier = (
                    Path(draft_override).name
                    if draft_override
                    else (" ".join(map(str, extra_args)) if extra_args else None)
                )

            rows.append(
                PlotRow(
                    method=method,
                    value=value,
                    concurrency=concurrency,
                    concurrency_unit="concurrency",
                    is_baseline=is_baseline,
                    primary_tag=primary_tag,
                    secondary_value=secondary_val,
                    secondary_tag=secondary_tag,
                    sampling=sampling_str,
                    num_samples=task.get("num_samples"),
                    subset=subset,
                    task_path=task_path,
                    input_path=task.get("path"),
                    task_options=json.dumps(task.get("options") or {}, sort_keys=True),
                    measured_samples=metrics_dict.get("num_samples"),
                    qualifier=qualifier,
                    source_name=source_name,
                    model=model_name,
                )
            )
        return rows

    if dataset == "model" or dataset not in result:
        raise ValueError(f"no benchmark named {dataset!r}")

    rows = []
    for config in result[dataset]:
        runs = config["metrics"]
        values = [run[metric] for run in runs if run.get(metric) is not None]
        if not values:
            continue
        if config["steps"] is None:
            method = source_name if (multi_file and source_name) else "Existing server"
            is_baseline = _is_baseline_label(method)
        elif config["steps"] == 0:
            method = "Target only"
            is_baseline = True
        else:
            method = (
                f"{config['steps']} steps, top-k {config['topk']}, "
                f"{config['num_draft_tokens']} draft tokens"
            )
            is_baseline = False
        rows.append(
            PlotRow(
                method=method,
                value=float(fmean(values)),
                concurrency=int(config["batch_size"]),
                concurrency_unit="batch",
                is_baseline=is_baseline,
                primary_tag="legacy" if metric == "accept_length" else None,
                num_samples=config.get("num_samples"),
                subset=tuple(config.get("subset") or ()),
                source_name=source_name,
                model=model_name,
            )
        )
    return rows


def metric_rows(
    result: Dict[str, Any], dataset: str, metric: str
) -> List[Tuple[str, float]]:
    """Return ``(descriptive_label, value)`` pairs for one report file."""
    rows = extract_rows(result, dataset, metric)
    pairs: List[Tuple[str, float]] = []
    for row in rows:
        label = f"{row.method}, {row.concurrency_unit} {row.concurrency}"
        if row.qualifier and row.qualifier not in row.method:
            label += f" ({row.qualifier})"
        if row.task_path:
            label += f", path: {row.task_path}"
        if row.num_samples is not None:
            label += f", {row.num_samples} prompts requested"
        if row.subset:
            label += f", subset: {', '.join(row.subset)}"
        if row.secondary_value is not None and row.primary_tag and row.secondary_tag:
            pairs.append((f"{label} ({row.primary_tag})", row.value))
            pairs.append((f"{label} ({row.secondary_tag})", row.secondary_value))
        elif row.primary_tag in {"micro", "macro"}:
            pairs.append((f"{label} ({row.primary_tag})", row.value))
        else:
            pairs.append((label, row.value))
    return pairs


def _format_value(metric: str, value: float) -> str:
    if metric == "accuracy":
        return f"{value * 100:.1f}%"
    if metric in {"accept_length", "accept_length_macro", "accept_length_micro"}:
        return f"{value:.2f}"
    if metric == "latency":
        return f"{value:,.1f}s"
    return f"{value:,.1f}"


def _resolve_identities(entries: Sequence[PlotRow], *, multi_file: bool) -> List[str]:
    """Resolve consistent method identities across all concurrency groups."""
    need_qualifier = {
        method_name
        for group in _group_by_conc_and_sampling(entries).values()
        for method_name, count in Counter(r.method for r in group).items()
        if count > 1
    }
    qualified: List[str] = []
    for row in entries:
        name = row.method
        if row.method in need_qualifier and row.qualifier and row.qualifier not in name:
            name = f"{name} ({row.qualifier})"
        qualified.append(name)

    need_source: set[str] = set()
    if multi_file:
        # Group rows by concurrency + sampling + task metadata to detect remaining collisions
        buckets: Dict[Tuple[Any, ...], List[str]] = {}
        for row, qname in zip(entries, qualified):
            key = (
                row.concurrency,
                row.sampling,
                row.num_samples,
                row.subset,
                row.task_path,
            )
            buckets.setdefault(key, []).append(qname)
        for names in buckets.values():
            for qname, count in Counter(names).items():
                if count > 1:
                    need_source.add(qname)

    identities: List[str] = []
    for row, qname in zip(entries, qualified):
        if qname in need_source and row.source_name and row.source_name != qname:
            identities.append(f"{row.source_name} \u00b7 {qname}")
        else:
            identities.append(qname)
    return identities


def _group_by_conc_and_sampling(
    entries: Sequence[PlotRow],
) -> "OrderedDict[Tuple[int, Optional[str]], List[PlotRow]]":
    grouped: "OrderedDict[Tuple[int, Optional[str]], List[PlotRow]]" = OrderedDict()
    for row in entries:
        grouped.setdefault((row.concurrency, row.sampling), []).append(row)
    return grouped


def plan_layout(
    rows: Iterable[PlotRow], *, dataset: str, metric: str, multi_file: bool
) -> PlotLayout:
    """Compute subtitle deduplication, grouping, colors, and speedup labels without Matplotlib."""
    entries = list(rows)
    if not entries:
        raise ValueError("cannot plan layout for an empty row list")

    has_paired = any(r.secondary_value is not None for r in entries)
    models = list(OrderedDict.fromkeys(r.model for r in entries if r.model))
    concurrencies = list(OrderedDict.fromkeys(r.concurrency for r in entries))
    samplings = list(OrderedDict.fromkeys(r.sampling for r in entries if r.sampling))
    has_unsampled = any(r.sampling is None for r in entries)
    prompts = list(
        OrderedDict.fromkeys(
            r.num_samples for r in entries if r.num_samples is not None
        )
    )
    has_unbounded_prompts = any(r.num_samples is None for r in entries)
    subsets = list(OrderedDict.fromkeys(r.subset for r in entries))
    paths = list(OrderedDict.fromkeys(r.task_path for r in entries if r.task_path))
    has_unpathed = any(r.task_path is None for r in entries)

    shared_sampling = len(samplings) == 1 and not has_unsampled
    vary_sampling = bool(samplings) and not shared_sampling
    shared_prompts = len(prompts) == 1 and not has_unbounded_prompts
    vary_prompts = bool(prompts) and not shared_prompts
    shared_subset = len(subsets) == 1
    vary_subsets = not shared_subset
    shared_path = len(paths) == 1 and not has_unpathed
    vary_paths = bool(paths) and not shared_path
    multi_conc = len(concurrencies) > 1

    subtitle_parts: List[str] = []
    if len(models) == 1:
        subtitle_parts.append(f"Model: {models[0]}")
    if not multi_conc:
        subtitle_parts.append(f"Concurrency: {concurrencies[0]}")
    if shared_sampling:
        subtitle_parts.append(samplings[0])
    if shared_path:
        subtitle_parts.append(f"File: {paths[0]}")
    if shared_prompts:
        subtitle_parts.append(f"{prompts[0]} prompts")
    if shared_subset and subsets[0]:
        subtitle_parts.append(f"Subset: {', '.join(subsets[0])}")

    identities = _resolve_identities(entries, multi_file=multi_file)
    indexed_entries = list(zip(entries, identities))

    baseline_values: Dict[Tuple[Any, ...], List[float]] = {}
    for row in entries:
        if row.is_baseline:
            baseline_values.setdefault(row.baseline_key, []).append(row.value)
    baselines = {
        key: values[0]
        for key, values in baseline_values.items()
        if len(values) == 1 and values[0] > 0
    }

    grouped_by_conc: "OrderedDict[int, List[Tuple[PlotRow, str]]]" = OrderedDict(
        (conc, [pair for pair in indexed_entries if pair[0].concurrency == conc])
        for conc in concurrencies
    )

    row_step = 0.96 if has_paired else 0.78
    y_ticks: List[float] = []
    y_labels: List[str] = []
    bars: List[BarSpec] = []
    separators: List[float] = []
    color_map: Dict[str, str] = {}

    cursor = 0.0
    for group_index, (conc, group) in enumerate(grouped_by_conc.items()):
        if group_index > 0:
            separators.append(cursor - row_step * 0.24)
            cursor += 0.44
        for row, identity in group:
            if row.is_baseline:
                color = _BASELINE_COLOR
            else:
                if identity not in color_map:
                    color_map[identity] = _PALETTE[len(color_map) % len(_PALETTE)]
                color = color_map[identity]

            display_label = identity
            extras: List[str] = []
            if vary_sampling and row.sampling:
                extras.append(row.sampling)
            if vary_paths and row.task_path:
                extras.append(row.task_path)
            if vary_prompts and row.num_samples is not None:
                extras.append(f"{row.num_samples} prompts")
            if vary_subsets and row.subset:
                extras.append(", ".join(row.subset))
            if extras:
                display_label = f"{display_label} [{'; '.join(extras)}]"
            if multi_conc:
                display_label = f"{display_label}   c={row.concurrency}"

            y_ticks.append(cursor)
            y_labels.append(display_label)

            base_key = row.baseline_key
            if row.secondary_value is not None:
                p_text = f"{_format_value(metric, row.value)}  ({row.primary_tag})"
                bars.append(
                    BarSpec(cursor - 0.17, row.value, 0.30, color, False, p_text, True)
                )
                s_text = f"{_format_value(metric, row.secondary_value)}  ({row.secondary_tag})"
                bars.append(
                    BarSpec(
                        cursor + 0.17,
                        row.secondary_value,
                        0.30,
                        color,
                        True,
                        s_text,
                        False,
                    )
                )
            else:
                text = _format_value(metric, row.value)
                if has_paired and row.primary_tag:
                    text += f"  ({row.primary_tag})"
                elif base_key in baselines and not row.is_baseline:
                    if metric == "output_throughput":
                        text += f"  ({row.value / baselines[base_key]:.2f}\u00d7)"
                    elif metric == "latency" and row.value > 0:
                        text += f"  ({baselines[base_key] / row.value:.2f}\u00d7)"
                bars.append(
                    BarSpec(
                        cursor,
                        row.value,
                        0.50 if has_paired else 0.54,
                        color,
                        False,
                        text,
                        not row.is_baseline,
                    )
                )

            cursor += row_step

    metric_title = (
        "Mean Acceptance Length"
        if (metric == "accept_length" and not has_paired)
        else _METRIC_TITLES[metric]
    )
    xlabel = (
        "Mean Acceptance Length (tokens)"
        if (metric == "accept_length" and not has_paired)
        else METRICS[metric]
    )
    return PlotLayout(
        title=f"{dataset.upper()} \u2014 {metric_title}",
        subtitle="  \u00b7  ".join(subtitle_parts),
        xlabel=xlabel,
        has_paired=has_paired,
        num_groups=len(grouped_by_conc),
        y_ticks=tuple(y_ticks),
        y_labels=tuple(y_labels),
        bars=tuple(bars),
        separators=tuple(separators),
    )


def build_figure(
    rows: Iterable[PlotRow], *, dataset: str, metric: str, multi_file: bool
):
    """Render ``rows`` into a Matplotlib ``Figure``."""
    from matplotlib import rcParams
    from matplotlib.colors import to_rgba
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter

    layout = plan_layout(rows, dataset=dataset, metric=metric, multi_file=multi_file)
    row_unit_h = 0.66 if layout.has_paired else 0.52
    fig_height = max(
        3.0,
        1.55 + row_unit_h * len(layout.y_ticks) + 0.25 * max(0, layout.num_groups - 1),
    )
    figure = Figure(figsize=(10.4, fig_height), facecolor="white")
    ax = figure.subplots()
    ax.set_facecolor("white")

    ax.grid(axis="x", linestyle="--", linewidth=0.8, color="#E2E8F0", zorder=0)
    ax.set_axisbelow(True)
    for hidden_spine in ("top", "right"):
        ax.spines[hidden_spine].set_visible(False)
    for visible_spine in ("left", "bottom"):
        ax.spines[visible_spine].set_color("#CBD5E1")
        ax.spines[visible_spine].set_linewidth(0.9)

    for bar in layout.bars:
        face = to_rgba(bar.color, 0.34) if bar.outlined else bar.color
        edge = bar.color if bar.outlined else "none"
        ax.barh(
            bar.y,
            bar.value,
            height=bar.height,
            color=face,
            edgecolor=edge,
            linewidth=1.1 if bar.outlined else 0.0,
            zorder=3,
        )
    for sep in layout.separators:
        ax.axhline(sep, color="#E2E8F0", linestyle=":", linewidth=1.0, zorder=1)

    peak = max(bar.value for bar in layout.bars)
    span = peak if peak > 0 else 1.0
    if metric == "accuracy":
        ax.set_xlim(0.0, max(1.16, span * 1.18))
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda x, _: f"{x * 100:.0f}%" if x <= 1.0 else "")
        )
    else:
        ax.set_xlim(0.0, span * (1.28 if layout.has_paired else 1.25))

    pad = span * 0.016
    for bar in layout.bars:
        ax.text(
            bar.value + pad,
            bar.y,
            bar.annotation,
            va="center",
            ha="left",
            fontsize=9.2 if layout.has_paired else 9.5,
            fontweight="bold" if bar.bold else "normal",
            color="#0F172A" if bar.bold else "#475569",
            zorder=4,
        )

    if layout.has_paired:
        legend_handles = [
            Patch(facecolor="#334155", edgecolor="none", label="Micro (step-level)"),
            Patch(
                facecolor=to_rgba("#334155", 0.30),
                edgecolor="#334155",
                linewidth=1.1,
                label="Macro (request-level)",
            ),
        ]
        ax.legend(
            handles=legend_handles,
            loc="lower left",
            bbox_to_anchor=(-0.005, 1.005),
            ncol=2,
            frameon=False,
            fontsize=9.0,
            handlelength=1.4,
            handleheight=0.9,
            columnspacing=1.6,
            labelcolor="#334155",
        )

    ax.set_yticks(layout.y_ticks)
    ax.set_yticklabels(layout.y_labels, fontsize=10, color="#1E293B")
    ax.tick_params(axis="x", labelsize=9.5, colors="#475569")
    ax.tick_params(axis="y", length=0, pad=8)
    ax.invert_yaxis()
    ax.set_xlabel(layout.xlabel, fontsize=10, color="#334155", labelpad=8)

    raw_title_size = rcParams["axes.titlesize"]
    title_size = (
        float(raw_title_size) if isinstance(raw_title_size, (int, float)) else 12.5
    )
    subtitle_size = max(9.5, title_size * 0.82)
    if layout.has_paired and layout.subtitle:
        title_pad, subtitle_pts = 38, 20
    elif layout.has_paired:
        title_pad, subtitle_pts = 24, 6
    elif layout.subtitle:
        title_pad, subtitle_pts = 22, 5
    else:
        title_pad, subtitle_pts = 12, 5

    ax.set_title(
        layout.title,
        loc="left",
        fontsize=title_size,
        fontweight="bold",
        color="#0F172A",
        pad=title_pad,
    )
    if layout.subtitle:
        ax.annotate(
            layout.subtitle,
            xy=(0.0, 1.0),
            xycoords="axes fraction",
            xytext=(0, subtitle_pts),
            textcoords="offset points",
            fontsize=subtitle_size,
            color="#64748B",
            va="bottom",
            ha="left",
        )

    return figure


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path, help="Benchmark report files")
    parser.add_argument("--dataset", required=True, help="Dataset key, e.g. gsm8k")
    parser.add_argument("--metric", choices=METRICS, default="output_throughput")
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Plot path, e.g. plot.png or plot.svg",
    )
    args = parser.parse_args(argv)

    multi_file = len(args.results) > 1
    stems = _short_stem(args.results)
    all_rows: List[PlotRow] = []

    for path in args.results:
        try:
            with path.open(encoding="utf-8") as stream:
                result = json.load(stream)
            rows = extract_rows(
                result,
                args.dataset,
                args.metric,
                source_name=stems[path],
                multi_file=multi_file,
            )
        except (OSError, ValueError) as error:
            parser.error(f"{path}: {error}")
        all_rows.extend(rows)

    if not all_rows:
        parser.error(
            f"no {args.metric} measurements for {args.dataset!r} in the result files"
        )

    try:
        import matplotlib  # noqa: F401
    except ModuleNotFoundError as error:
        if error.name == "matplotlib":
            parser.error("plotting requires matplotlib")
        raise

    figure = build_figure(
        all_rows,
        dataset=args.dataset,
        metric=args.metric,
        multi_file=multi_file,
    )
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.output, bbox_inches="tight", facecolor="white")
    except OSError as error:
        parser.error(f"{args.output}: {error}")


if __name__ == "__main__":
    main()
