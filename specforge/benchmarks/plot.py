"""Plot a metric from saved SpecForge benchmark reports."""

import argparse
import json
from pathlib import Path
from statistics import fmean

METRICS = {
    "output_throughput": "Output throughput (tokens/s)",
    "accept_length": "Legacy acceptance length (tokens)",
    "accept_length_macro": "Request-level mean acceptance length (tokens)",
    "accept_length_micro": "Step-level mean acceptance length (tokens)",
    "latency": "Total latency (s)",
    "accuracy": "Accuracy (fraction)",
}


def metric_rows(result, dataset: str, metric: str):
    if "runs" in result and "concurrency" in result:
        records = [run for run in result["runs"] if run["task"]["name"] == dataset]
        if not records:
            raise ValueError(f"no benchmark named {dataset!r}")

        field = {
            "output_throughput": "throughput_tokens_per_second",
            "latency": "latency_seconds",
        }.get(metric, metric)
        rows = []
        for run in records:
            value = run["metrics"].get(field)
            if value is None:
                continue
            config = run["config"] or {}
            label = config.get("label", "Existing server")
            concurrency = config.get("batch_size") or result["concurrency"]
            label += f", concurrency {concurrency}"
            if run["task"].get("num_samples") is not None:
                label += f", {run['task']['num_samples']} prompts requested"
            if run["task"].get("subset"):
                label += f", subset: {', '.join(run['task']['subset'])}"
            rows.append((label, value))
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
            label = "Existing server"
        elif config["steps"] == 0:
            label = "Target only"
        else:
            label = (
                f"{config['steps']} steps, top-k {config['topk']}, "
                f"{config['num_draft_tokens']} draft tokens"
            )
        label += f", batch {config['batch_size']}"
        if config.get("num_samples") is not None:
            label += f", {config['num_samples']} prompts requested"
        if config.get("subset"):
            label += f", subset: {', '.join(config['subset'])}"
        rows.append((label, fmean(values)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path, help="Benchmark report files")
    parser.add_argument("--dataset", required=True, help="Dataset key, e.g. gsm8k")
    parser.add_argument("--metric", choices=METRICS, default="output_throughput")
    parser.add_argument(
        "--output", required=True, type=Path, help="Plot path, e.g. plot.png"
    )
    args = parser.parse_args()

    title = args.dataset
    labels, values = [], []
    for path in args.results:
        try:
            with path.open(encoding="utf-8") as stream:
                result = json.load(stream)
            rows = metric_rows(result, args.dataset, args.metric)
        except (OSError, ValueError) as error:
            parser.error(f"{path}: {error}")
        if len(args.results) == 1 and result.get("model"):
            title += f"\n{result['model']}"
        for label, value in rows:
            labels.append(f"{path.stem}\n{label}" if len(args.results) > 1 else label)
            values.append(value)
    if not values:
        parser.error(
            f"no {args.metric} measurements for {args.dataset!r} in the result files"
        )

    try:
        from matplotlib.figure import Figure
    except ModuleNotFoundError as error:
        if error.name == "matplotlib":
            parser.error("plotting requires matplotlib")
        raise

    figure = Figure(figsize=(10, max(3, 1.5 + 0.65 * len(values))), tight_layout=True)
    ax = figure.subplots()
    positions = range(len(values))
    ax.barh(positions, values)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel(METRICS[args.metric])
    ax.set_title(title)
    figure.savefig(args.output, bbox_inches="tight")


if __name__ == "__main__":
    main()
