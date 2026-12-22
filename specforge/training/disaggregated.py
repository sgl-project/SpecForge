# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Disaggregated run assembly used by ``specforge train``.

The role is configuration, not a different Python entry point. Producer and
consumer processes load the same run file with ``training.role`` set to their
respective role. Cross-process transport values intentionally remain environment
variables because they are deployment secrets/addresses rather than model
hyperparameters.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from contextlib import suppress
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Sequence

from specforge.algorithms.registry import AlgorithmRegistration
from specforge.config import Config
from specforge.config.schema import resolve_dispatch_watermarks

if TYPE_CHECKING:
    from specforge.distributed import Topology

_PRODUCER_CLAIM_SUFFIX = ".producer_claim"
_ONLINE_SCHEDULE_SUFFIX = ".schedule.json"
_ONLINE_CONTROL_SUFFIXES = (
    ".closed",
    ".consumed_count",
    ".failed",
    ".consumer_done",
    ".consumer_failed",
    ".consumer_quantum",
    _ONLINE_SCHEDULE_SUFFIX,
)
_OFFLINE_CONTROL_SUFFIXES = (".done", ".consumed", ".failed", ".consumer_failed")


def _new_claim_token() -> str:
    return f"pid={os.getpid()}:{uuid.uuid4().hex}"


def _write_control(path: str, value: str = "") -> None:
    """Atomically publish one small filesystem control record."""
    from specforge.runtime.data_plane.streaming_ref_channel import atomic_write_text

    atomic_write_text(path, value, fsync=True)


def _read_control(path: str) -> Optional[str]:
    try:
        with open(path, encoding="utf-8") as stream:
            return stream.read().strip() or "unknown remote failure"
    except FileNotFoundError:
        return None


def _publish_control_failure(path: str, exc: BaseException) -> None:
    """Best-effort peer notification that never hides the root exception."""
    try:
        _write_control(path, f"{type(exc).__name__}: {exc}")
    except Exception as signal_exc:
        print(
            f"failed to publish role failure to {path}: {signal_exc}",
            flush=True,
        )


def _claim_fresh_control_path(
    path: str,
    suffixes: Sequence[str],
    *,
    claim_token: Optional[str] = None,
) -> str:
    """Reject artifact reuse and atomically claim a new producer attempt."""
    claim = path + _PRODUCER_CLAIM_SUFFIX
    artifacts = [path, claim, *(path + suffix for suffix in suffixes)]
    existing = [item for item in artifacts if os.path.exists(item)]
    if existing:
        raise ValueError(
            f"control path {path!r} has artifacts from an existing attempt: "
            f"{existing}; choose a new attempt-specific path"
        )
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    token = claim_token or _new_claim_token()
    tmp = f"{claim}.tmp.{uuid.uuid4().hex}"
    fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(f"{token}\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(tmp, claim)
        except FileExistsError as exc:
            raise ValueError(
                f"control path {path!r} is already claimed by another producer; "
                "choose a new attempt-specific path"
            ) from exc
    finally:
        with suppress(OSError):
            os.unlink(tmp)
    return token


def _publish_role_assembly_failure(
    cfg: Config,
    exc: BaseException,
    *,
    claim_token: Optional[str] = None,
) -> None:
    """Notify the peer when a role fails before its run closure is returned.

    Producer notification is allowed only when this assembly scope holds the
    matching unique claim token, preventing another container sharing PID 1
    from poisoning a live producer's channel.
    """
    env_name = "DISAGG_MANIFEST" if cfg.mode == "offline" else "DISAGG_REF_CHANNEL"
    path = os.environ.get(env_name)
    if not path:
        return
    if cfg.training.role == "producer":
        if not claim_token:
            return
        claim = _read_control(path + _PRODUCER_CLAIM_SUFFIX)
        if claim != claim_token:
            return
        failure_path = path + ".failed"
    else:
        failure_path = path + ".consumer_failed"
    _publish_control_failure(failure_path, exc)


def _primary_rank() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def _env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"disaggregated training requires environment variable {name}")
    return value


def _mooncake_store(cfg: Config, *, retain_on_release: bool = False):
    from specforge.config.schema import (
        ARENA_PROTOCOLS,
        MOONCAKE_PROTOCOLS,
        validate_receive_buffers,
    )
    from specforge.runtime.data_plane.disaggregated import AuthPolicy
    from specforge.runtime.data_plane.mooncake_store import MooncakeFeatureStore

    token = os.environ.get("DISAGG_AUTH_TOKEN") or None
    local_hostname = os.environ.get("MOONCAKE_LOCAL_HOSTNAME", "127.0.0.1")
    protocol = os.environ.get("MOONCAKE_PROTOCOL", "tcp")
    deployment = cfg.deployment.disaggregated
    receive_kwargs: Dict[str, Any] = {
        "receive_buffers": deployment.receive_buffers if deployment else "pinned"
    }
    if os.environ.get("DISAGG_RECEIVE_BUFFERS"):
        receive_kwargs["receive_buffers"] = os.environ["DISAGG_RECEIVE_BUFFERS"]
    if protocol not in MOONCAKE_PROTOCOLS:
        raise ValueError(
            f"unsupported MOONCAKE_PROTOCOL {protocol!r}; "
            f"expected one of {MOONCAKE_PROTOCOLS}"
        )
    sp_size = cfg.training.sp_ulysses_size * cfg.training.sp_ring_size
    validate_receive_buffers(
        receive_kwargs["receive_buffers"], protocol, sp_size=sp_size
    )
    if protocol in ARENA_PROTOCOLS:
        from specforge.runtime.data_plane.mooncake_arena import ArenaObjectClient

        store_kwargs: Dict[str, Any] = {
            "store": ArenaObjectClient(
                local_hostname=local_hostname, protocol=protocol
            ),
            "close_store": True,
        }
    else:
        setup_kwargs = {
            "local_hostname": local_hostname,
            "metadata_server": _env("MOONCAKE_METADATA_SERVER"),
            "master_server_addr": _env("MOONCAKE_MASTER_SERVER_ADDR"),
            "protocol": protocol,
            "rdma_devices": os.environ.get("MOONCAKE_RDMA_DEVICES", ""),
        }
        for env_name, key in (
            ("MOONCAKE_GLOBAL_SEGMENT_SIZE", "global_segment_size"),
            ("DISAGG_CLIENT_SEGMENT_SIZE", "global_segment_size"),
            ("MOONCAKE_LOCAL_BUFFER_SIZE", "local_buffer_size"),
            ("DISAGG_CLIENT_BUFFER_SIZE", "local_buffer_size"),
        ):
            if os.environ.get(env_name):
                setup_kwargs[key] = int(os.environ[env_name])
        store_kwargs = {"setup_kwargs": setup_kwargs}
    if os.environ.get("DISAGG_RECEIVE_POOL_BYTES"):
        receive_kwargs["receive_pool_bytes"] = int(
            os.environ["DISAGG_RECEIVE_POOL_BYTES"]
        )
    return MooncakeFeatureStore(
        store_id=os.environ.get("DISAGG_STORE_ID", cfg.run_id),
        **store_kwargs,
        auth=AuthPolicy(token),
        credential=token,
        retain_on_release=retain_on_release,
        max_quarantined_bytes=cfg.runtime.feature_store_max_quarantined_bytes,
        **receive_kwargs,
    )


def _offline_store(cfg: Config, *, retain_on_release: bool = False):
    backend = os.environ.get("DISAGG_BACKEND", "shared_dir")
    if backend == "mooncake":
        return _mooncake_store(cfg, retain_on_release=retain_on_release)
    if backend != "shared_dir":
        raise ValueError(
            f"unknown DISAGG_BACKEND={backend!r}; expected shared_dir or mooncake"
        )
    from specforge.runtime.data_plane.disaggregated import (
        AuthPolicy,
        SharedDirFeatureStore,
    )

    token = os.environ.get("DISAGG_AUTH_TOKEN") or None
    return SharedDirFeatureStore(
        _env("DISAGG_STORE_ROOT"),
        store_id=os.environ.get("DISAGG_STORE_ID", cfg.run_id),
        auth=AuthPolicy(token),
        credential=token,
        retain_on_release=retain_on_release,
    )


def _server_urls(cfg: Config) -> list[str]:
    deployment = cfg.deployment.disaggregated
    if deployment is not None and deployment.server_urls:
        return list(deployment.server_urls)
    raw = os.environ.get("DISAGG_SERVER_URLS") or os.environ.get("DISAGG_SERVER_URL")
    if not raw:
        raise ValueError(
            "online producer requires deployment.disaggregated.server_urls, "
            "DISAGG_SERVER_URLS, or DISAGG_SERVER_URL"
        )
    return [item.strip() for item in raw.split(",") if item.strip()]


def _server_capture(cfg: Config) -> str:
    """Capture backend of the servers: explicit deployment config, else
    DISAGG_SERVER_CAPTURE (a managed supervisor exports its resolution), else
    ``auto``, which each adapter detects from its server's /server_info."""
    from specforge.launch_plan import requested_server_capture

    return requested_server_capture(cfg, os.environ)


def _consumer_database_path(cfg: Config) -> Optional[str]:
    configured = os.environ.get("DISAGG_DB")
    if configured:
        return configured
    deployment = cfg.deployment.disaggregated
    if deployment is None:
        return None
    state_dir = deployment.consumer_state_dir or deployment.control_dir
    return os.path.join(state_dir, "consumer.sqlite")


def _consumer_async_ack(cfg: Config) -> Optional[bool]:
    """An explicit ``DISAGG_ASYNC_ACK`` wins; otherwise the typed switch.

    ``None`` lets the consumer builder parse the environment value, so a worker
    started without the launch plan still honours ``async_ack: false``.
    """
    if os.environ.get("DISAGG_ASYNC_ACK", "").strip():
        return None
    deployment = cfg.deployment.disaggregated
    return None if deployment is None else deployment.async_ack


def _online_prompt_seed(cfg: Config) -> int:
    """Resolve prompt ordering independently while preserving old configs."""
    configured = getattr(cfg.training, "prompt_seed", None)
    return cfg.training.seed if configured is None else configured


def _effective_accumulation_steps(cfg: Config) -> int:
    """Scale user accumulation units by SP group size so one unit is one full sequence."""
    accumulation_steps = cfg.training.accumulation_steps
    if cfg.training.attention_backend == "usp":
        accumulation_steps *= cfg.training.sp_ulysses_size * cfg.training.sp_ring_size
    return accumulation_steps


def _online_dp_and_accumulation(cfg: Config) -> tuple[int, int]:
    """Return logical (dp_size, accumulation_steps) shared by producer and consumer."""
    trainer = cfg.deployment.trainer
    world_size = trainer.nnodes * trainer.nproc_per_node
    sp_size = cfg.training.sp_ulysses_size * cfg.training.sp_ring_size
    if world_size % sp_size != 0:
        raise ValueError(
            f"trainer world_size={world_size} must be divisible by draft "
            f"sequence parallel size {sp_size} (sp_ulysses_size * sp_ring_size)"
        )
    return world_size // sp_size, _effective_accumulation_steps(cfg)


def _online_schedule_payload(cfg: Config, *, num_prompts: int) -> dict:
    """Describe the exact finite online schedule prepared by the producer."""
    from specforge.training.schedule import resolve_online_total_steps

    dp_size, accumulation_steps = _online_dp_and_accumulation(cfg)
    total_steps = resolve_online_total_steps(
        num_prompts=num_prompts,
        prompt_epochs=cfg.training.num_epochs,
        dp_size=dp_size,
        batch_size=cfg.training.batch_size,
        accumulation_steps=accumulation_steps,
    )
    return {
        "version": 1,
        "total_steps": total_steps,
        "num_prompts": num_prompts,
        "prompt_epochs": cfg.training.num_epochs,
        "prompt_seed": _online_prompt_seed(cfg),
        "dp_size": dp_size,
        "batch_size": cfg.training.batch_size,
        "accumulation_steps": accumulation_steps,
    }


def _read_online_total_steps(cfg: Config, channel_path: str) -> int:
    """Read and validate the producer-owned online schedule contract."""
    schedule_path = channel_path + _ONLINE_SCHEDULE_SUFFIX
    _wait_for(
        schedule_path,
        timeout_s=_optional_timeout_s("DISAGG_PEER_WAIT_TIMEOUT"),
        failure_path=channel_path + ".failed",
    )
    try:
        with open(schedule_path, encoding="utf-8") as stream:
            payload = json.load(stream)
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"invalid online schedule record {schedule_path}: {exc}"
        ) from exc

    dp_size, accumulation_steps = _online_dp_and_accumulation(cfg)
    expected = {
        "version": 1,
        "prompt_epochs": cfg.training.num_epochs,
        "prompt_seed": _online_prompt_seed(cfg),
        "dp_size": dp_size,
        "batch_size": cfg.training.batch_size,
        "accumulation_steps": accumulation_steps,
    }
    mismatches = {
        key: (payload.get(key), value)
        for key, value in expected.items()
        if payload.get(key) != value
    }
    if mismatches:
        raise ValueError(
            f"online schedule record {schedule_path} does not match this "
            f"consumer configuration: {mismatches}"
        )
    total_steps = payload.get("total_steps")
    if not isinstance(total_steps, int) or total_steps < 1:
        raise ValueError(
            f"online schedule record {schedule_path} has invalid "
            f"total_steps={total_steps!r}"
        )
    return total_steps


def _optional_timeout_s(name: str) -> Optional[float]:
    """Read an explicitly configured positive timeout.

    Long-running producer/consumer coordination is unbounded by default.  A
    deployment may opt into a terminal timeout through the corresponding
    environment variable, but zero and negative values are almost certainly a
    configuration mistake and match neither the schema nor useful semantics.
    """
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        timeout_s = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive number, got {raw!r}") from exc
    if timeout_s <= 0:
        raise ValueError(f"{name} must be positive, got {raw!r}")
    return timeout_s


def _wait_for(
    path: str,
    *,
    timeout_s: Optional[float] = None,
    failure_path: Optional[str] = None,
) -> None:
    deadline = time.monotonic() + timeout_s if timeout_s is not None else None
    while not os.path.exists(path):
        failure = _read_control(failure_path) if failure_path else None
        if failure is not None:
            raise RuntimeError(
                f"remote role failed while waiting for {path}: {failure}"
            )
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError(f"timed out waiting for {path}")
        time.sleep(0.25)


def _hold_mooncake_producer(manifest: str) -> None:
    if os.environ.get("DISAGG_BACKEND", "shared_dir") != "mooncake":
        return
    consumed = manifest + ".consumed"
    _wait_for(
        consumed,
        timeout_s=_optional_timeout_s("DISAGG_PRODUCER_HOLD_S"),
        failure_path=manifest + ".consumer_failed",
    )


def _cleanup_offline_mooncake_refs(store, refs: Sequence, *, reason: str) -> None:
    """Remove every object owned by one terminal offline producer attempt."""
    from specforge.runtime.data_plane.feature_store import drain_feature_store_removals

    cleanup_errors = []
    for ref in refs:
        try:
            store.abort(ref.sample_id, reason=reason)
        except Exception as exc:
            cleanup_errors.append(f"{ref.sample_id}: {type(exc).__name__}: {exc}")
    try:
        drain_feature_store_removals(store)
    except Exception as exc:
        cleanup_errors.append(f"pending-remove drain: {type(exc).__name__}: {exc}")
    if cleanup_errors:
        raise RuntimeError(
            "offline Mooncake cleanup did not remove every ingested sample: "
            f"{cleanup_errors}"
        )


def _close_store(store: Any) -> None:
    close = getattr(store, "close", None)
    if callable(close):
        close()


def _close_store_on_error(store: Any) -> None:
    try:
        _close_store(store)
    except Exception as close_exc:
        print(
            f"failed to close feature store during assembly cleanup: {close_exc}",
            flush=True,
        )


def _optimizer_kwargs(
    cfg: Config, optimizer_factory: Optional[Callable]
) -> Dict[str, Any]:
    if optimizer_factory is not None:
        return {"optimizer_factory": optimizer_factory(cfg)}
    from specforge.training.assembly import _optimizer_spec, _scheduler_spec

    return {
        "optimizer_spec": _optimizer_spec(cfg),
        "scheduler_spec": _scheduler_spec(cfg),
        "max_grad_norm": cfg.training.max_grad_norm,
    }


def _build_offline(
    cfg: Config,
    *,
    algorithm: AlgorithmRegistration,
    topology: Optional[Topology],
    build_model_bundle: Callable,
    optimizer_factory: Optional[Callable] = None,
    training_runtime: Callable,
    logger: Callable,
    preflight_model_bundle: Optional[Callable] = None,
    claim_token: Optional[str] = None,
):
    from specforge.training.assembly import (
        TrainingRun,
        _dataloader_num_workers,
        _profiling_options,
    )

    manifest = _env("DISAGG_MANIFEST")
    done = manifest + ".done"

    if cfg.training.role == "producer":
        _claim_fresh_control_path(
            manifest, _OFFLINE_CONTROL_SUFFIXES, claim_token=claim_token
        )

        def produce() -> int:
            from specforge.runtime.data_plane.disagg_ingest import (
                ingest_offline_features,
                write_ref_manifest,
            )

            store = None
            tracked_refs = []
            produced = 0
            primary_exc = None
            cleanup_exc = None
            try:
                try:
                    store = _offline_store(cfg)
                    refs = ingest_offline_features(
                        store,
                        cfg.data.hidden_states_path,
                        algorithm_name=algorithm.name,
                        build_reader=algorithm.providers.offline_for(
                            cfg.model.input_modality
                        ).build_reader,
                        run_id=cfg.run_id,
                        ttt_length=cfg.training.objective_options.get("ttt_length", 7),
                        max_len=cfg.data.max_length,
                        on_ref=tracked_refs.append,
                    )
                    produced = len(refs)
                    write_ref_manifest(refs, manifest)
                    _write_control(done)
                    _hold_mooncake_producer(manifest)
                except BaseException as exc:
                    primary_exc = exc
                    # Publish the failure sentinel BEFORE the Mooncake abort sweep:
                    # the sweep can take minutes over thousands of refs, and a
                    # supervisor SIGKILL at grace expiry mid-sweep must not leave a
                    # remote consumer waiting forever on a sentinel that never
                    # arrives. A cleanup failure below overwrites this record with
                    # the combined error.
                    _publish_control_failure(manifest + ".failed", primary_exc)

                if (
                    store is not None
                    and os.environ.get("DISAGG_BACKEND", "shared_dir") == "mooncake"
                ):
                    try:
                        _cleanup_offline_mooncake_refs(
                            store,
                            tracked_refs,
                            reason=(
                                "offline-attempt-failed"
                                if primary_exc is not None
                                else "offline-attempt-finished"
                            ),
                        )
                    except Exception as exc:
                        cleanup_exc = exc

                if primary_exc is not None and cleanup_exc is not None:
                    combined = RuntimeError(
                        f"offline producer failed ({type(primary_exc).__name__}: "
                        f"{primary_exc}) and Mooncake cleanup also failed "
                        f"({type(cleanup_exc).__name__}: {cleanup_exc})"
                    )
                    _publish_control_failure(manifest + ".failed", combined)
                    raise combined from primary_exc
                if primary_exc is not None:
                    raise primary_exc
                if cleanup_exc is not None:
                    _publish_control_failure(manifest + ".failed", cleanup_exc)
                    raise cleanup_exc
                return produced
            finally:
                try:
                    _close_store(store)
                except Exception as close_exc:
                    if primary_exc is None and cleanup_exc is None:
                        raise
                    print(
                        f"failed to close offline feature store: {close_exc}",
                        flush=True,
                    )

        return TrainingRun(execute=produce)

    if preflight_model_bundle is not None:
        # The model is otherwise first built only after the whole ingest.
        preflight_model_bundle(cfg)
    _wait_for(done, failure_path=manifest + ".failed")
    from specforge.launch import build_disagg_offline_runtime
    from specforge.runtime.data_plane.disagg_ingest import read_ref_manifest

    bundle = build_model_bundle(cfg)
    accumulation_steps = _effective_accumulation_steps(cfg)
    store = _offline_store(cfg, retain_on_release=True)
    try:
        trainer = build_disagg_offline_runtime(
            algorithm=algorithm,
            modality=cfg.model.input_modality,
            feature_store=store,
            refs=read_ref_manifest(manifest),
            draft_model=bundle.model,
            target_head=bundle.target_head,
            **_optimizer_kwargs(cfg, optimizer_factory),
            runtime=training_runtime(cfg),
            run_id=cfg.run_id,
            output_dir=cfg.output_dir,
            ttt_length=cfg.training.objective_options.get("ttt_length", 7),
            max_len=cfg.data.max_length,
            batch_size=cfg.training.batch_size,
            accumulation_steps=accumulation_steps,
            num_epochs=cfg.training.num_epochs,
            max_steps=cfg.training.max_steps,
            total_steps=cfg.training.total_steps,
            save_interval=cfg.training.save_interval,
            eval_interval=cfg.training.eval_interval,
            eval_hidden_states_path=cfg.data.eval_hidden_states_path or None,
            logger=logger,
            log_interval=cfg.training.log_interval,
            strategy_kwargs=bundle.strategy_kwargs,
            resume_from=cfg.resume_path,
            max_checkpoints=cfg.training.max_checkpoints,
            topology=topology,
            fsdp_sharding=cfg.training.fsdp_sharding,
            ddp_bucket_cap_mb=cfg.training.ddp_bucket_cap_mb,
            use_usp_preprocess=(cfg.training.attention_backend == "usp"),
            seed=cfg.training.seed,
            dataloader_num_workers=_dataloader_num_workers(cfg, algorithm),
            profiling_options=_profiling_options(cfg),
        )

        def mark_consumed(_step: int) -> None:
            if _primary_rank():
                _write_control(manifest + ".consumed")

        def mark_consumer_failed(exc: BaseException) -> None:
            _publish_control_failure(manifest + ".consumer_failed", exc)

        return TrainingRun(
            trainer=trainer,
            on_success=mark_consumed,
            on_failure=mark_consumer_failed,
            on_finally=getattr(store, "close", None),
        )
    except BaseException:
        _close_store_on_error(store)
        raise


def _producer_capture_metadata(cfg: Config, algorithm: AlgorithmRegistration):
    from specforge.training.capture_contract import resolve_server_capture_contract

    contract = resolve_server_capture_contract(cfg, algorithm=algorithm)
    return (
        list(contract.aux_layer_ids),
        contract.target_hidden_size,
        contract.target_vocab_size,
        contract.draft_vocab_size,
        contract.mtp_hidden_size,
        contract.target_hidden_source,
    )


def _build_online(
    cfg: Config,
    *,
    algorithm: AlgorithmRegistration,
    topology: Optional[Topology],
    build_model_bundle: Callable,
    prepare_prompts: Callable,
    resolve_media: Optional[Callable] = None,
    optimizer_factory: Optional[Callable] = None,
    training_runtime: Callable,
    logger: Callable,
    preflight_model_bundle: Optional[Callable] = None,
    claim_token: Optional[str] = None,
):
    from specforge.training.assembly import (
        TrainingRun,
        _dataloader_num_workers,
        _load_input_tools,
        _profiling_options,
        build_media_options,
    )

    modality = cfg.model.input_modality
    streaming = algorithm.providers.server_streaming_for(modality)
    channel_path = _env("DISAGG_REF_CHANNEL")
    if cfg.training.role == "producer":
        trainer_cfg = cfg.deployment.trainer
        cfg.validate_world_size(trainer_cfg.nnodes * trainer_cfg.nproc_per_node)
        _claim_fresh_control_path(
            channel_path, _ONLINE_CONTROL_SUFFIXES, claim_token=claim_token
        )
    elif preflight_model_bundle is not None:
        # Check trainer dependencies before opening the store or waiting on
        # the producer, so a failed preflight owns no transport resources.
        preflight_model_bundle(cfg)
    # The producer owns capture and explicit attempt cleanup. The consumer must
    # retain materialized features until DPAckController commits the optimizer
    # boundary and explicitly aborts the acknowledged ids.
    store = _mooncake_store(cfg, retain_on_release=cfg.training.role == "consumer")
    try:
        from specforge.runtime.data_plane.feature_store import (
            drain_feature_store_removals,
        )
        from specforge.runtime.data_plane.streaming_ref_channel import (
            StreamingRefChannel,
        )

        channel = StreamingRefChannel(channel_path)

        if cfg.training.role == "producer":
            from specforge.algorithms.common.providers import (
                resolve_server_capture_layout,
            )
            from specforge.inference.adapters.server_capture import (
                ServerCaptureSchema,
                SGLangServerCaptureAdapter,
            )
            from specforge.launch import build_disagg_online_producer
            from specforge.training.model_loading import resolve_draft_config

            # This check is independent of dataset size. Keep it before tokenizer
            # loading and prompt preparation so an invalid window fails cheaply.
            in_flight_high_watermark, in_flight_low_watermark = (
                resolve_dispatch_watermarks(cfg)
            )
            input_adapter = streaming.create_input_adapter(cfg)
            is_omni = cfg.model.target_backend == "sglang_omni"
            input_tools = (
                None  # the server builds the prompts
                if is_omni
                else _load_input_tools(cfg, algorithm, input_adapter=input_adapter)
            )
            draft_config = resolve_draft_config(cfg)
            media_options = None
            if is_omni:
                from specforge.data.speech import read_speech_prompts

                media_options = build_media_options(
                    cfg, algorithm, draft_config, expansion_rules={}
                )
                prompts = read_speech_prompts(
                    cfg.data.train_data_path,
                    reply_source=cfg.data.speech_reply_source,
                    max_prompts=cfg.data.max_prompts,
                )
            elif input_adapter is None:
                if cfg.data.media_kinds:
                    if resolve_media is None:
                        raise ValueError(
                            "data.media_kinds requires a media resolver from assembly"
                        )
                    media_support, media_options = resolve_media(
                        cfg, draft_config, input_tools
                    )
                    prompts = prepare_prompts(
                        cfg,
                        input_tools,
                        draft_config=draft_config,
                        media_support=media_support,
                    )
                else:
                    prompts = prepare_prompts(
                        cfg,
                        input_tools,
                        draft_config=draft_config,
                    )
            else:
                if cfg.data.media_kinds:
                    raise ValueError(
                        f"algorithm {algorithm.name!r} uses a custom ServerInputAdapter, "
                        "which is incompatible with data.media_kinds"
                    )
                prompts = input_adapter.prepare_prompts(
                    cfg,
                    input_tools,
                    draft_config=draft_config,
                )
            if not prompts:
                raise ValueError(
                    f"no prompts satisfy {algorithm.name} training eligibility"
                )
            if cfg.training.total_steps is None and cfg.training.max_steps is None:
                schedule = _online_schedule_payload(cfg, num_prompts=len(prompts))
                _write_control(
                    channel_path + _ONLINE_SCHEDULE_SUFFIX,
                    json.dumps(schedule, sort_keys=True),
                )
            (
                layers,
                hidden_size,
                target_vocab,
                draft_vocab,
                mtp_hidden_size,
                target_hidden_source,
            ) = _producer_capture_metadata(cfg, algorithm)
            layout = resolve_server_capture_layout(algorithm, cfg, modality=modality)
            capture_schema = ServerCaptureSchema(
                aux_feature=layout.aux_feature,
                last_hidden_feature=layout.last_hidden_feature,
                passthrough=layout.passthrough,
                attention_mask_feature=layout.attention_mask_feature,
                mtp_hidden_feature=layout.mtp_hidden_feature,
            )
            deployment = cfg.deployment.disaggregated
            server_urls = _server_urls(cfg)
            make_adapter = SGLangServerCaptureAdapter
            if is_omni:
                from specforge.inference.adapters.omni_capture import (
                    OmniServerCaptureAdapter,
                )

                make_adapter = partial(OmniServerCaptureAdapter, media=media_options)
            elif media_options is not None:
                from specforge.inference.adapters.media_capture import (
                    MediaProcessingConsistency,
                    MediaServerCaptureAdapter,
                )

                consistency = (
                    MediaProcessingConsistency() if len(server_urls) > 1 else None
                )
                make_adapter = partial(
                    MediaServerCaptureAdapter,
                    media=media_options,
                    media_processing=consistency,
                )
            prompt_seed = _online_prompt_seed(cfg)
            prefix_mode = (
                deployment.server_capture_prefix_cache if deployment else "auto"
            )
            if prefix_mode is True:
                if input_adapter is not None:
                    raise ValueError(
                        "deployment.disaggregated.server_capture_prefix_cache=true "
                        "requires standard text capture without a custom "
                        "request_input_adapter"
                    )
                if layout.mtp_hidden_feature is not None:
                    raise ValueError(
                        "deployment.disaggregated.server_capture_prefix_cache=true "
                        "is incompatible with mtp_hidden capture"
                    )
            effective_prefix_mode: bool | str = prefix_mode
            prefix_auto_plans = [None] * len(server_urls)
            if prefix_mode == "auto":
                if (
                    input_adapter is not None
                    or media_options is not None
                    or layout.mtp_hidden_feature is not None
                ):
                    effective_prefix_mode = False
                else:
                    from specforge.inference.prefix_cache import (
                        PrefixCacheAutoPlan,
                        sample_prompt_token_ids,
                    )

                    sampled_token_ids = sample_prompt_token_ids(
                        prompts, seed=prompt_seed
                    )
                    prefix_auto_plans = [
                        PrefixCacheAutoPlan(
                            sampled_token_ids=sampled_token_ids,
                            endpoint=endpoint,
                            num_endpoints=len(server_urls),
                            lease=cfg.runtime.producer_lease,
                        )
                        for endpoint in range(len(server_urls))
                    ]
            adapters = [
                make_adapter(
                    url,
                    store,
                    run_id=cfg.run_id,
                    algorithm=algorithm.name,
                    schema=capture_schema,
                    request_input_adapter=input_adapter,
                    target_model_version=cfg.model.target_model_path,
                    server_capture=_server_capture(cfg),
                    target_hidden_source=target_hidden_source,
                    prefix_cache=effective_prefix_mode,
                    prefix_auto_plan=auto_plan,
                )
                for url, auto_plan in zip(server_urls, prefix_auto_plans, strict=True)
            ]
            target_repr = streaming.target_representation
            peer_wait_timeout_s = _optional_timeout_s("DISAGG_PEER_WAIT_TIMEOUT")
            _workers, drive = build_disagg_online_producer(
                algorithm=algorithm,
                modality=modality,
                prompts=prompts,
                feature_store=store,
                channel=channel,
                feature_source=adapters if len(adapters) > 1 else adapters[0],
                num_rollout_workers=len(adapters),
                producer_concurrency=cfg.runtime.producer_concurrency,
                run_id=cfg.run_id,
                target_hidden_size=hidden_size,
                target_vocab_size=target_vocab,
                draft_vocab_size=draft_vocab,
                target_repr=target_repr,
                aux_hidden_state_layer_ids=layers,
                mtp_hidden_size=mtp_hidden_size,
                target_hidden_source=target_hidden_source,
                prompt_epochs=cfg.training.num_epochs,
                prompt_seed=prompt_seed,
                lease=cfg.runtime.producer_lease,
                in_flight_high_watermark=in_flight_high_watermark,
                in_flight_low_watermark=in_flight_low_watermark,
                resident_high_watermark_bytes=(
                    int(os.environ["DISAGG_RESIDENT_HIGH_WATERMARK_BYTES"])
                    if os.environ.get("DISAGG_RESIDENT_HIGH_WATERMARK_BYTES")
                    else cfg.runtime.resident_high_watermark_bytes
                ),
                resident_low_watermark_bytes=(
                    int(os.environ["DISAGG_RESIDENT_LOW_WATERMARK_BYTES"])
                    if os.environ.get("DISAGG_RESIDENT_LOW_WATERMARK_BYTES")
                    else cfg.runtime.resident_low_watermark_bytes
                ),
                feature_store_max_resident_bytes=(
                    cfg.runtime.feature_store_max_resident_bytes
                ),
                peer_wait_timeout_s=peer_wait_timeout_s,
                max_skipped_fraction=cfg.data.max_skipped_fraction,
            )

            def produce() -> int:
                produced = 0
                primary_exc = None
                cleanup_errors = []
                try:
                    try:
                        produced = drive(should_stop=channel.consumer_stopped)
                        deadline = (
                            time.monotonic() + peer_wait_timeout_s
                            if peer_wait_timeout_s is not None
                            else None
                        )
                        while not channel.consumer_stopped():
                            if deadline is not None and time.monotonic() >= deadline:
                                raise TimeoutError(
                                    "producer timed out waiting for the consumer result "
                                    f"after {peer_wait_timeout_s:.0f}s"
                                )
                            time.sleep(0.25)
                        consumer_failure = channel.consumer_failure()
                        if consumer_failure is not None:
                            raise RuntimeError(f"consumer failed: {consumer_failure}")
                    except BaseException as exc:
                        primary_exc = exc
                        try:
                            channel.fail(f"{type(exc).__name__}: {exc}")
                        except Exception as signal_exc:
                            print(
                                f"failed to publish producer failure: {signal_exc}",
                                flush=True,
                            )
                    try:
                        store.stop_external_attempts(wait=True)
                    except Exception as exc:
                        cleanup_errors.append(
                            f"stop-external-attempts: {type(exc).__name__}: {exc}"
                        )
                    try:
                        reader = StreamingRefChannel(channel_path)
                        while True:
                            refs = reader.poll(max_n=1024)
                            if not refs:
                                break
                            for ref in refs:
                                try:
                                    store.abort(
                                        ref.sample_id, reason="online-attempt-finished"
                                    )
                                except Exception as exc:
                                    cleanup_errors.append(
                                        f"{ref.sample_id}: {type(exc).__name__}: {exc}"
                                    )
                    except Exception as exc:
                        cleanup_errors.append(
                            f"published-ref scan: {type(exc).__name__}: {exc}"
                        )
                    try:
                        store.discard_external_attempts(
                            reason="online-attempt-unadopted-capture"
                        )
                    except Exception as exc:
                        cleanup_errors.append(
                            f"unadopted-capture cleanup: {type(exc).__name__}: {exc}"
                        )
                    try:
                        drain_feature_store_removals(store)
                    except Exception as exc:
                        cleanup_errors.append(
                            f"pending-remove drain: {type(exc).__name__}: {exc}"
                        )
                    if primary_exc is not None and cleanup_errors:
                        raise RuntimeError(
                            f"producer failed ({type(primary_exc).__name__}: "
                            f"{primary_exc}) and Mooncake cleanup also failed: "
                            f"{cleanup_errors}"
                        ) from primary_exc
                    if primary_exc is not None:
                        raise primary_exc
                    if cleanup_errors:
                        raise RuntimeError(
                            "producer could not clean all published Mooncake features: "
                            f"{cleanup_errors}"
                        )
                    return produced
                finally:
                    try:
                        _close_store(store)
                    except Exception as close_exc:
                        if primary_exc is None and not cleanup_errors:
                            raise
                        print(
                            f"failed to close online feature store: {close_exc}",
                            flush=True,
                        )

            return TrainingRun(execute=produce)

        from specforge.launch import build_disagg_online_consumer

        total_steps = cfg.training.total_steps
        if total_steps is None and cfg.training.max_steps is None:
            total_steps = _read_online_total_steps(cfg, channel_path)
        bundle = build_model_bundle(cfg)
        accumulation_steps = _effective_accumulation_steps(cfg)
        streaming = algorithm.providers.server_streaming_for(modality)
        per_sample_transform = streaming.create_sample_transform(cfg, topology)
        trainer = build_disagg_online_consumer(
            algorithm=algorithm,
            modality=modality,
            feature_store=store,
            channel=channel,
            draft_model=bundle.model,
            target_head=bundle.target_head,
            **_optimizer_kwargs(cfg, optimizer_factory),
            runtime=training_runtime(cfg),
            run_id=cfg.run_id,
            output_dir=cfg.output_dir,
            batch_size=cfg.training.batch_size,
            accumulation_steps=accumulation_steps,
            max_steps=cfg.training.max_steps,
            total_steps=total_steps,
            save_interval=cfg.training.save_interval,
            idle_timeout_s=float(os.environ.get("DISAGG_IDLE_TIMEOUT", "0")) or None,
            metadata_db_path=_consumer_database_path(cfg),
            logger=logger,
            log_interval=cfg.training.log_interval,
            strategy_kwargs=bundle.strategy_kwargs,
            max_checkpoints=cfg.training.max_checkpoints,
            topology=topology,
            fsdp_sharding=cfg.training.fsdp_sharding,
            ddp_bucket_cap_mb=cfg.training.ddp_bucket_cap_mb,
            inbox_dir=os.environ.get("DISAGG_INBOX_DIR") or None,
            resume_from=cfg.resume_path,
            dataloader_num_workers=_dataloader_num_workers(cfg, algorithm),
            profiling_options=_profiling_options(cfg),
            async_ack=_consumer_async_ack(cfg),
            per_sample_transform=per_sample_transform,
            consumer_dispatch=cfg.runtime.consumer_dispatch,
            dispatch_num_anchors=cfg.training.objective_options.get("num_anchors", 512),
        )

        return TrainingRun(trainer=trainer, on_finally=store.close)
    except BaseException:
        _close_store_on_error(store)
        raise


def build_disaggregated_run(
    cfg: Config,
    *,
    algorithm: AlgorithmRegistration,
    topology: Optional[Topology],
    build_model_bundle: Callable,
    prepare_prompts: Callable,
    resolve_media: Optional[Callable] = None,
    optimizer_factory: Optional[Callable] = None,
    training_runtime: Callable,
    logger: Callable,
    preflight_model_bundle: Optional[Callable] = None,
):
    """Assemble the configured producer or consumer role.

    ``topology`` is the job's shape; a producer, which trains nothing, has none.
    ``preflight_model_bundle(cfg)`` runs on the consumer before it waits on the
    producer, so dependencies ``build_model_bundle`` needs fail at startup.
    """
    if cfg.training.role not in ("producer", "consumer"):
        raise ValueError(
            "disaggregated runs require training.role=producer or consumer"
        )
    claim_token = _new_claim_token() if cfg.training.role == "producer" else None
    try:
        if cfg.mode == "offline":
            return _build_offline(
                cfg,
                algorithm=algorithm,
                topology=topology,
                build_model_bundle=build_model_bundle,
                optimizer_factory=optimizer_factory,
                training_runtime=training_runtime,
                logger=logger,
                preflight_model_bundle=preflight_model_bundle,
                claim_token=claim_token,
            )
        return _build_online(
            cfg,
            algorithm=algorithm,
            topology=topology,
            build_model_bundle=build_model_bundle,
            prepare_prompts=prepare_prompts,
            resolve_media=resolve_media,
            optimizer_factory=optimizer_factory,
            training_runtime=training_runtime,
            logger=logger,
            preflight_model_bundle=preflight_model_bundle,
            claim_token=claim_token,
        )
    except BaseException as exc:
        _publish_role_assembly_failure(cfg, exc, claim_token=claim_token)
        raise


__all__ = ["build_disaggregated_run"]
