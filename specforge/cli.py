# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""The single public SpecForge training entry point.

``specforge train --config run.yaml [section.field=value ...]`` builds the
validated :class:`~specforge.config.Config`, assembles the models, and runs
training through the DataFlow launch builders — the same wiring the
programmatic path uses, behind one typed config.

``deployment.trainer`` defines the process topology. The CLI self-launches
multi-rank workers and recognizes an existing torchrun worker environment
without nesting another launcher.

Model/data assembly lives in :mod:`specforge.training.assembly`; this module is
deliberately limited to click command definitions and distributed process
lifecycle.
"""

from __future__ import annotations

import os
import signal
import socket
import sys
import traceback
from contextlib import contextmanager
from typing import Iterator, Optional, Sequence

import click

from specforge.plugins import load_plugins

# Activate platform plugins before importing the CLI configuration and training code.
load_plugins()

from specforge.config import Config, load_config  # noqa: E402
from specforge.export import CONVERTERS, EXPORT_MODES  # noqa: E402


class _WorkerTermination(BaseException):
    """Translate a process signal into normal Python stack unwinding."""

    def __init__(self, signum: int):
        self.signum = signum


@contextmanager
def _worker_signal_unwind() -> Iterator[None]:
    """Make worker termination run training and distributed cleanup blocks.

    Managed supervisors terminate worker process groups with SIGTERM.  Python's
    default SIGTERM action exits immediately, bypassing ``finally`` blocks.  The
    first managed signal is therefore raised as a ``BaseException``; subsequent
    signals are ignored while cleanup runs, after which the original handlers
    are restored.  A supervising parent may still enforce its grace period with
    SIGKILL if cleanup cannot finish.
    """
    managed_signals = [signal.SIGINT, signal.SIGTERM]
    if hasattr(signal, "SIGHUP"):
        managed_signals.append(signal.SIGHUP)
    previous_handlers = {}

    def unwind(signum, _frame):
        for installed in previous_handlers:
            signal.signal(installed, signal.SIG_IGN)
        raise _WorkerTermination(signum)

    try:
        for signum in managed_signals:
            try:
                previous_handlers[signum] = signal.signal(signum, unwind)
            except ValueError:
                # Embedded callers may execute the CLI from a non-main thread,
                # where Python does not permit signal handler installation.
                for installed, handler in previous_handlers.items():
                    signal.signal(installed, handler)
                previous_handlers.clear()
                break
        yield
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


def _bootstrap_single_process_env() -> None:
    """Provide ``env://`` rendezvous values for a direct one-GPU invocation."""
    required = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT")
    present = [name for name in required if name in os.environ]
    if present:
        missing = [name for name in required if name not in os.environ]
        if missing:
            raise ValueError(
                "distributed environment is incomplete; present="
                f"{present}, missing={missing}. Launch with torchrun or unset the "
                "partial distributed variables for a one-process run."
            )
        return

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as rendezvous:
        rendezvous.bind(("127.0.0.1", 0))
        port = rendezvous.getsockname()[1]
    os.environ.update(
        {
            "RANK": "0",
            "WORLD_SIZE": "1",
            "LOCAL_RANK": "0",
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
        }
    )


def _validate_world_size(cfg: Config, world_size: int) -> None:
    cfg.validate_world_size(world_size)


def _run_distributed(cfg: Config, work):
    """Run ``work(topology)`` as one rank of the job, then tear the job down."""
    from specforge.distributed import destroy_distributed, init_distributed

    _bootstrap_single_process_env()
    _validate_world_size(cfg, int(os.environ["WORLD_SIZE"]))
    topology = init_distributed(
        timeout=cfg.training.dist_timeout,
        tp_size=cfg.training.tp_size,
        sp_ulysses_size=cfg.training.sp_ulysses_size,
        sp_ring_size=cfg.training.sp_ring_size,
    )
    failed = True
    try:
        _validate_world_size(cfg, topology.world_size)
        result = work(topology)
        failed = False
        return result
    except BaseException:
        # Print before teardown: teardown talks to the NCCL backend and can block
        # for the whole collective timeout (see destroy_distributed). If the
        # traceback were left to the normal exit path, a blocked teardown would
        # swallow it entirely and the job would die with no diagnosis at all.
        traceback.print_exc()
        raise
    finally:
        # On failure abort instead of collectively destroying; see destroy_distributed.
        clean = destroy_distributed(topology, abort=failed)
        if failed and not clean:
            # The backend never finished aborting (peers are still inside a
            # collective, so the abort waits on work that cannot complete).
            # Returning to Python would let interpreter shutdown — atexit hooks,
            # CUDA/NCCL finalizers — block on the same dead communicator and hang
            # the job in the platform as "Running" forever. The traceback is
            # already out, so leave the process now.
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(1)


def _train(resolved) -> int:
    from accelerate.utils import set_seed

    cfg = resolved.config
    set_seed(cfg.training.seed)
    if cfg.training.role == "producer":
        # A server-capture/offline-ingest producer owns no trainer process
        # group and must not initialize CUDA merely to publish feature refs.
        from specforge.application import build_application_run

        return build_application_run(resolved).run()

    def work(topology):
        from specforge.application import build_application_run

        return build_application_run(resolved, topology=topology).run()

    return _run_distributed(cfg, work)


def _config_for_role(cfg: Config, role: str) -> Config:
    """Resolve a launch role without changing the persisted run config.

    A shared disaggregated config may contain trainer-only state used by the
    consumer child.  The capture-only producer must ignore that state when the
    launcher derives its role from the shared config.
    """
    raw = cfg.model_dump(exclude_unset=True)
    if cfg.draft is not None:
        raw["draft"] = cfg.draft
    training_raw = cfg.training.model_dump(exclude_unset=True)
    if cfg.training.objective is not None:
        training_raw["objective"] = cfg.training.objective
    if cfg.training.objective_options:
        training_raw["objective_options"] = dict(cfg.training.objective_options)
    training_raw["role"] = role
    raw["training"] = training_raw
    disaggregated = raw.get("deployment", {}).get("disaggregated")
    if disaggregated is not None and disaggregated.get("managed_local") is not None:
        # This field describes services owned by the parent supervisor.  A role
        # child consumes the already-derived environment and must not attempt to
        # validate or own that stack again.
        disaggregated["managed_local"] = None
    if role == "producer" and cfg.profiling.enabled:
        profiling_raw = cfg.profiling.model_dump(exclude_unset=True)
        profiling_raw["enabled"] = False
        raw["profiling"] = profiling_raw
    return Config.model_validate(raw)


_CONTEXT_SETTINGS = {"help_option_names": ["-h", "--help"]}


@click.group(context_settings=_CONTEXT_SETTINGS)
def cli() -> None:
    """SpecForge: speculative decoding training framework."""


@cli.command(short_help="train a draft model from a typed config")
@click.option(
    "-c",
    "--config",
    "config_path",
    required=True,
    metavar="PATH",
    help="YAML or JSON run config.",
)
@click.option(
    "--role",
    type=click.Choice(("auto", "all", "producer", "consumer", "both")),
    default="auto",
    show_default=True,
    help=(
        "Launch selection: offline local 'all' or online/disaggregated "
        "producer+consumer when 'auto'."
    ),
)
@click.option(
    "--node-rank",
    type=int,
    default=None,
    help="Node-local rank for an explicit multi-node trainer launch.",
)
@click.option(
    "--plan",
    is_flag=True,
    help="Print the resolved process plan without starting workers.",
)
@click.argument("overrides", nargs=-1)
def train(
    config_path: str,
    role: str,
    node_rank: Optional[int],
    plan: bool,
    overrides: Sequence[str],
) -> int:
    """Train a draft model from a typed run config.

    OVERRIDES are dotted ``section.field=value`` assignments applied on top of
    the config file, e.g. ``training.learning_rate=1e-4``.
    """
    overrides = list(overrides)
    cfg = load_config(config_path, overrides)
    from specforge.application import bind_run, resolve_run
    from specforge.launch_plan import build_launch_plan, run_commands
    from specforge.training.model_loading import training_target_config

    target_config = training_target_config(cfg)
    resolved = resolve_run(cfg, target_config=target_config)
    launch = build_launch_plan(
        resolved.config,
        algorithm=resolved.algorithm,
        config_path=config_path,
        overrides=overrides,
        requested_role=role,
        node_rank=node_rank,
    )
    if plan:
        print(launch.render())
        # The plan renders anywhere; launching it on this host would fail.
        if launch.managed_rdma_error is not None:
            click.echo(f"warning: {launch.managed_rdma_error}", err=True)
        if launch.server_capture_error is not None:
            click.echo(
                f"warning: {launch.server_capture_error}; the capture servers are "
                "shown without capture flags",
                err=True,
            )
        return 0
    if launch.kind == "worker":
        for key, value in launch.worker_env.items():
            if value is None:
                # CommandSpec.env contract: None unsets the variable.
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        role_config = _config_for_role(resolved.config, launch.role)
        try:
            with _worker_signal_unwind():
                _train(bind_run(role_config, resolved.algorithm))
        except _WorkerTermination as received:
            return 128 + received.signum
        return 0
    return run_commands(launch)


@cli.command(short_help="materialize a runtime checkpoint as a model directory")
@click.option("--converter", type=click.Choice(CONVERTERS), default=None)
@click.option(
    "--export-mode",
    type=click.Choice(EXPORT_MODES),
    default=None,
    help="Standalone draft (default) or native target merge-back.",
)
@click.option(
    "--copy-target",
    is_flag=True,
    help="Copy unchanged native target shards. Required for exports across filesystems; otherwise shards are hard-linked.",
)
@click.option("--checkpoint", required=True, metavar="PATH")
@click.option(
    "--target-model",
    default=None,
    metavar="PATH",
    help="Target checkpoint for binding validation, native merge-back, or the output head of an SGLang-Omni DFlash draft.",
)
@click.option("--output-dir", required=True, metavar="PATH")
@click.pass_context
def export(
    ctx: click.Context,
    converter: Optional[str],
    export_mode: Optional[str],
    copy_target: bool,
    checkpoint: str,
    target_model: Optional[str],
    output_dir: str,
) -> int:
    """Materialize a runtime checkpoint as a model directory."""
    from specforge.export.model import check_export_options, export_draft

    options = dict(
        export_mode=export_mode,
        converter=converter,
        target_model=target_model,
        copy_target=copy_target,
    )
    try:
        check_export_options(**options)
    except ValueError as error:
        raise click.UsageError(str(error), ctx) from error
    export_draft(checkpoint, output_dir, **options)
    return 0


@cli.command(
    "eval", short_help="score a draft checkpoint on captured features, offline"
)
@click.option(
    "-c",
    "--config",
    "config_path",
    required=True,
    metavar="PATH",
    help="YAML or JSON run config; its data source and deployment are not used.",
)
@click.option(
    "--checkpoint",
    required=True,
    metavar="PATH",
    help="Canonical draft: a training checkpoint, a run root, or a model directory.",
)
@click.option(
    "--hidden-states",
    "hidden_states",
    required=True,
    multiple=True,
    metavar="DIR",
    help="Directory of captured features to score (repeatable).",
)
@click.option(
    "--output-json",
    default=None,
    metavar="PATH",
    help="Also write the result to this file.",
)
@click.argument("overrides", nargs=-1)
def evaluate(
    config_path: str,
    checkpoint: str,
    hidden_states: Sequence[str],
    output_json: Optional[str],
    overrides: Sequence[str],
) -> int:
    """Score a draft checkpoint on captured features and print JSON.

    Reports the same ``eval/*`` metrics as evaluation during training. The target
    model is not loaded, no optimizer is built and no checkpoint is written.
    Runs as one process, or as the ranks of a surrounding torchrun.

    OVERRIDES are dotted ``section.field=value`` assignments applied on top of
    the config file, e.g. ``training.batch_size=4``.
    """
    import json
    from pathlib import Path

    from accelerate.utils import set_seed

    from specforge.training.evaluation import (
        evaluate_checkpoint,
        load_evaluation_config,
        resolve_evaluation_run,
    )

    output_path: Optional[Path] = None
    try:
        if output_json is not None:
            output_path = Path(output_json).expanduser()
            if int(os.environ.get("RANK", "0")) == 0:
                if output_path.is_dir():
                    raise ValueError(
                        f"--output-json path {output_json!r} is a directory"
                    )
                if not output_path.parent.is_dir():
                    raise ValueError(
                        "--output-json parent directory does not exist: "
                        f"{output_path.parent}"
                    )
        cfg = load_evaluation_config(config_path, checkpoint, hidden_states, overrides)
        cfg.validate_world_size(int(os.environ.get("WORLD_SIZE", "1")))
        resolved = resolve_evaluation_run(cfg, hidden_states)
    except (ValueError, OSError) as error:
        raise click.UsageError(str(error)) from error

    def work(topology):
        set_seed(resolved.config.training.seed)
        results = evaluate_checkpoint(resolved, hidden_states, topology=topology)
        if topology.rank == 0:
            report = json.dumps({"checkpoint": checkpoint, "results": results})
            print(report, flush=True)
            if output_path is not None:
                output_path.write_text(report + "\n")
        return 0

    try:
        with _worker_signal_unwind():
            return _run_distributed(resolved.config, work)
    except _WorkerTermination as received:
        return 128 + received.signum


@cli.command(short_help="benchmark an SGLang server across tasks and configurations")
@click.option(
    "-c",
    "--config",
    "config_path",
    default=None,
    metavar="PATH",
    help="YAML or JSON benchmark config; flags below override its fields.",
)
@click.option("--model", default=None, help="Target model path or id.")
@click.option(
    "--draft-model",
    default=None,
    metavar="PATH",
    help="Draft model used when launching speculative servers.",
)
@click.option(
    "--task",
    "tasks",
    multiple=True,
    metavar="NAME[:N[:SUBSET,...]]",
    help="Task to run (repeatable); replaces the config file's task list.",
)
@click.option("--base-url", default=None, help="SGLang server URL.")
@click.option(
    "--launch-server/--no-launch-server",
    default=None,
    help="Launch a server per matrix entry instead of using a running one.",
)
@click.option("--concurrency", type=int, default=None)
@click.option("--max-new-tokens", type=int, default=None)
@click.option("--output-dir", default=None, metavar="PATH")
@click.option("--name", default=None, help="Report file name prefix.")
@click.option("--trust-remote-code", is_flag=True, default=None)
@click.option("--enable-thinking", is_flag=True, default=None)
@click.option(
    "--reasoning-parser",
    default=None,
    help="SGLang --reasoning-parser for launched servers (e.g. qwen3, qwen4).",
)
@click.option("--list-tasks", is_flag=True, help="Print the available tasks and exit.")
@click.argument("overrides", nargs=-1)
def benchmark(
    config_path: Optional[str],
    tasks: Sequence[str],
    list_tasks: bool,
    overrides: Sequence[str],
    **flags,
) -> int:
    """Measure throughput and acceptance length on an SGLang server.

    Tasks are ``name[:num_samples[:subset,...]]``, e.g. ``gsm8k:200`` or
    ``ceval:50:accountant,law``.  OVERRIDES are dotted ``section.field=value``
    assignments such as ``sampling.temperature=0.6``.
    """
    from specforge.benchmarks.tasks import TASKS

    if list_tasks:
        width = max(len(name) for name in TASKS.names())
        for task in TASKS:
            print(f"{task.name:<{width}}  {task.description}")
        return 0
    from specforge.benchmarks.config import build_config
    from specforge.benchmarks.runner import main as run_benchmark
    from specforge.benchmarks.runner import validate_tasks

    try:
        config = build_config(config_path, flags, list(tasks), list(overrides))
        validate_tasks(config)
    except (ValueError, KeyError, OSError, ImportError) as error:
        # OSError: unreadable --config; ImportError: a module listed in plugins
        message = (
            error.args[0] if isinstance(error, KeyError) and error.args else str(error)
        )
        raise click.UsageError(message)
    try:
        with _worker_signal_unwind():
            return run_benchmark(config)
    except _WorkerTermination as received:
        return 128 + received.signum


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the ``specforge`` CLI and return its exit status.

    Unlike click's standalone mode this never calls ``sys.exit`` itself, so the
    console-script and ``python -m`` entries own process exit while embedded
    callers and tests receive the status as a plain integer.
    """
    try:
        status = cli.main(args=argv, prog_name="specforge", standalone_mode=False)
    except click.ClickException as error:
        error.show()
        return error.exit_code
    return int(status or 0)


if __name__ == "__main__":
    raise SystemExit(main())
