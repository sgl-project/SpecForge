# coding=utf-8
"""Pure launch planning and process supervision for ``specforge train``."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal, Mapping, Optional, Sequence
from urllib import error as urllib_error
from urllib import request as urllib_request
from urllib.parse import urlsplit, urlunsplit

from specforge.config import SGLANG_CAPTURE_CONTEXT_HEADROOM, Config, ModelConfig
from specforge.config.schema import (
    ARENA_PROTOCOLS,
    MOONCAKE_PROTOCOLS,
    SGLANG_PASSTHROUGH_FIELDS,
    SGLANG_SECRET_FLAGS,
    resolve_dispatch_watermarks,
    sglang_field_flag,
    validate_arena_transport_env,
    validate_receive_buffers,
)
from specforge.runtime.data_plane.mooncake_rdma import (
    check_rdma_environment,
    memlock_shortfall,
    resolve_rdma_devices,
)

if TYPE_CHECKING:
    from specforge.algorithms.registry import AlgorithmRegistration

LaunchRole = Literal["auto", "all", "producer", "consumer", "both"]
PlanKind = Literal["worker", "command", "supervisor", "managed_supervisor"]
ReadinessKind = Literal["http", "mooncake"]

_DIST_ENV = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT")
_MANAGED_CHILD_ENV = "SPECFORGE_MANAGED_LOCAL_CHILD"
_SECRET_NAMES = (
    "auth_token",
    "password",
    "secret",
    "credential",
    "wandb_key",
    "swanlab_key",
    # Passthrough SGLang flags (``--api-key``) and server env (``HF_TOKEN``).
    "api_key",
    "access_key",
    "hf_token",
    "hub_token",
)


class _ForwardedSignal(BaseException):
    def __init__(self, signum: int):
        self.signum = signum


def _is_secret_name(name: str) -> bool:
    normalized = name.lower().replace("-", "_")
    return any(fragment in normalized for fragment in _SECRET_NAMES) or (
        name.startswith("--")
        and len(name) > 2
        and any(flag.startswith(name) for flag in SGLANG_SECRET_FLAGS)
    )


def _redacted(value: str) -> str:
    name = None
    raw = value
    if "=" in value:
        name, raw = value.split("=", 1)
        if _is_secret_name(name):
            return f"{name}=<redacted>"
    try:
        parsed = urlsplit(raw)
    except ValueError:
        parsed = None
    if parsed is not None and parsed.scheme and parsed.hostname and parsed.username:
        hostname = parsed.hostname
        if ":" in hostname and not hostname.startswith("["):
            hostname = f"[{hostname}]"
        try:
            port = parsed.port
        except ValueError:
            port = None
        if port is not None:
            hostname = f"{hostname}:{port}"
        raw = urlunsplit(
            (
                parsed.scheme,
                f"<redacted>@{hostname}",
                parsed.path,
                parsed.query,
                parsed.fragment,
            )
        )
    return f"{name}={raw}" if name is not None else raw


def _redacted_argv(argv: Sequence[str]) -> list[str]:
    """Redact ``name=value`` secrets and the value after a ``--secret`` flag."""
    redacted: list[str] = []
    for index, value in enumerate(argv):
        previous = argv[index - 1] if index else ""
        if (
            previous.startswith("--")
            and "=" not in previous
            and _is_secret_name(previous)
            and not value.startswith("--")
        ):
            redacted.append("<redacted>")
        else:
            redacted.append(_redacted(value))
    return redacted


def _redacted_env(values: Mapping[str, Optional[str]]) -> dict[str, Optional[str]]:
    return {
        name: (
            "<redacted>"
            if _is_secret_name(name)
            else (_redacted(value) if value is not None else None)
        )
        for name, value in sorted(values.items())
    }


@dataclass(frozen=True)
class CommandSpec:
    label: str
    argv: tuple[str, ...]
    #: Child environment overrides; a None value unsets the inherited
    #: variable (Ascend rejects an empty ASCEND_RT_VISIBLE_DEVICES).
    env: Mapping[str, Optional[str]] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "argv": _redacted_argv(self.argv),
            "env": _redacted_env(self.env),
        }


@dataclass(frozen=True)
class ReadinessSpec:
    kind: ReadinessKind
    url: str
    timeout_s: float
    tcp_host: Optional[str] = None
    tcp_port: Optional[int] = None
    probe_timeout_s: float = 5.0

    def as_dict(self) -> dict:
        return {
            "kind": self.kind,
            "url": _redacted(self.url),
            "timeout_s": self.timeout_s,
            "probe_timeout_s": self.probe_timeout_s,
            "tcp_host": self.tcp_host,
            "tcp_port": self.tcp_port,
        }


@dataclass(frozen=True)
class ServiceSpec:
    command: CommandSpec
    readiness: ReadinessSpec
    log_path: str
    phase: int

    def as_dict(self) -> dict:
        return {
            "command": self.command.as_dict(),
            "readiness": self.readiness.as_dict(),
            "log_path": self.log_path,
            "phase": self.phase,
        }


@dataclass(frozen=True)
class LaunchPlan:
    kind: PlanKind
    role: Literal["all", "producer", "consumer", "both"]
    commands: tuple[CommandSpec, ...] = ()
    #: In-process environment overrides for kind="worker". Shares the
    #: CommandSpec.env contract: a None value unsets the variable.
    worker_env: Mapping[str, Optional[str]] = field(default_factory=dict)
    services: tuple[ServiceSpec, ...] = ()
    managed_root: Optional[str] = None
    managed_ports: tuple[int, ...] = ()
    #: How managed capture servers implement spec capture (preflight checks it);
    #: ``auto`` only while ``server_capture_error`` says why it is unresolved.
    server_capture: Literal["auto", "plugin"] = "plugin"
    #: True when ``auto`` was resolved by probing every capture server's
    #: interpreter, which already covers the preflight's module check.
    server_capture_detected: bool = False
    #: Why ``auto`` could not be resolved on this host. Like
    #: ``managed_rdma_error``, the plan still renders (without capture flags)
    #: and the managed preflight raises it before anything starts.
    server_capture_error: Optional[str] = None
    #: Host bytes the largest owned Mooncake client registers over RDMA, which
    #: RLIMIT_MEMLOCK must cover; None when the managed stack uses TCP or its
    #: RDMA devices are unresolved.
    managed_rdma_memlock_bytes: Optional[int] = None
    #: Why the managed stack's RDMA devices could not be resolved on this host.
    #: The plan still renders (``--plan`` off the training node); the managed
    #: preflight raises it before anything starts.
    managed_rdma_error: Optional[str] = None
    #: Deferred trainer-side dependency checks a supervisor runs before it
    #: starts any service or worker; planning itself stays side-effect free.
    preflight_checks: tuple[Callable[[], None], ...] = ()
    # SIGTERM-trapped workers run Mooncake drains, checkpoint flushes, and
    # failure-sentinel publication inside this window before SIGKILL.
    shutdown_grace_s: float = 30.0

    def render(self) -> str:
        payload = {
            "kind": self.kind,
            "role": self.role,
            "commands": [command.as_dict() for command in self.commands],
            "worker_env": _redacted_env(self.worker_env),
        }
        if self.kind == "managed_supervisor":
            payload.update(
                {
                    "services": [service.as_dict() for service in self.services],
                    "managed_root": self.managed_root,
                    "managed_ports": list(self.managed_ports),
                    "server_capture": self.server_capture,
                    "server_capture_detected": self.server_capture_detected,
                    "server_capture_error": self.server_capture_error,
                    "managed_rdma_memlock_bytes": self.managed_rdma_memlock_bytes,
                    "managed_rdma_error": self.managed_rdma_error,
                    "shutdown_grace_s": self.shutdown_grace_s,
                }
            )
        return json.dumps(
            payload,
            indent=2,
            sort_keys=True,
        )


def _distributed_state(env: Mapping[str, str]) -> bool:
    present = [name for name in _DIST_ENV if name in env]
    if present and len(present) != len(_DIST_ENV):
        missing = [name for name in _DIST_ENV if name not in env]
        raise ValueError(
            f"distributed environment is incomplete; present={present}, "
            f"missing={missing}"
        )
    return bool(present)


def _resolve_role(
    cfg: Config, requested: LaunchRole, *, distributed: bool
) -> Literal["all", "producer", "consumer", "both"]:
    disaggregated = cfg.deployment.mode == "disaggregated"
    if requested == "auto":
        legacy_role = cfg.training.role
        if disaggregated and legacy_role in ("producer", "consumer"):
            requested = legacy_role
        elif disaggregated and cfg.resume_path:
            requested = "consumer"
        else:
            requested = "both" if disaggregated else "all"

    if disaggregated and requested == "all":
        raise ValueError("disaggregated training does not support --role all")
    if not disaggregated and requested != "all":
        raise ValueError("--role producer/consumer/both requires disaggregated mode")
    if requested == "both" and cfg.resume_path:
        raise ValueError(
            "--role both cannot resume a disaggregated producer; use --role consumer"
        )
    if distributed and requested == "both":
        raise ValueError(
            "an existing torchrun environment requires an explicit "
            "--role consumer for disaggregated training"
        )
    return requested


def _resolved_node_rank(
    cfg: Config, node_rank: Optional[int], env: Mapping[str, str]
) -> Optional[int]:
    if node_rank is None:
        node_rank = cfg.deployment.trainer.node_rank
    if node_rank is None and env.get("NODE_RANK"):
        node_rank = int(env["NODE_RANK"])
    if node_rank is not None and not 0 <= node_rank < cfg.deployment.trainer.nnodes:
        raise ValueError(
            f"node_rank={node_rank} must be in [0, {cfg.deployment.trainer.nnodes})"
        )
    return node_rank


def _offline_producer_segment_size(
    configured: Optional[int], base_env: Mapping[str, str]
) -> Optional[int]:
    if configured is not None:
        return configured
    raw = base_env.get("DISAGG_CLIENT_SEGMENT_SIZE")
    source = "DISAGG_CLIENT_SEGMENT_SIZE"
    if not raw:
        raw = base_env.get("MOONCAKE_GLOBAL_SEGMENT_SIZE")
        source = "MOONCAKE_GLOBAL_SEGMENT_SIZE"
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{source} must be a positive integer, got {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"{source} must be positive for an offline producer")
    return value


def _disaggregated_env(
    cfg: Config,
    base_env: Mapping[str, str],
    *,
    role: Literal["producer", "consumer"],
) -> dict[str, str]:
    deployment = cfg.deployment.disaggregated
    if deployment is None:
        # Legacy configs continue to consume their existing environment contract.
        return {}

    control_dir = Path(deployment.control_dir)
    consumer_state_dir = Path(deployment.consumer_state_dir or control_dir)
    values: dict[str, str] = {
        "DISAGG_BACKEND": deployment.backend,
        "DISAGG_STORE_ID": deployment.store_id or cfg.run_id,
    }
    if deployment.inbox_server_url:
        values["DISAGG_INBOX_SERVER_URL"] = deployment.inbox_server_url
    if cfg.mode == "online":
        if deployment.backend != "mooncake":
            raise ValueError("online disaggregated training requires Mooncake")
        # Online feature objects are allocated by the external capture server.
        # SpecForge roles only read or publish references to those objects.
        values["DISAGG_CLIENT_SEGMENT_SIZE"] = "0"
        values.update(
            {
                "DISAGG_REF_CHANNEL": str(control_dir / "refs.jsonl"),
                "DISAGG_DB": str(consumer_state_dir / "consumer.sqlite"),
                # SQLite/WAL stays on rank 0's local filesystem. Inboxes are
                # shared normally or served by rank 0 when the HTTP relay is
                # configured.
                "DISAGG_INBOX_DIR": str(
                    (
                        control_dir
                        if cfg.deployment.trainer.nnodes > 1
                        else consumer_state_dir
                    )
                    / "inboxes"
                ),
                "DISAGG_ASYNC_ACK": base_env.get(
                    "DISAGG_ASYNC_ACK", "1" if deployment.async_ack else "0"
                ),
            }
        )
    else:
        values["DISAGG_MANIFEST"] = str(control_dir / "manifest.json")
        if deployment.backend == "mooncake":
            if role == "producer":
                segment_size = _offline_producer_segment_size(
                    deployment.producer_segment_size, base_env
                )
                if segment_size is None:
                    raise ValueError(
                        "offline Mooncake producer requires a positive "
                        "deployment.disaggregated.producer_segment_size or "
                        "MOONCAKE_GLOBAL_SEGMENT_SIZE"
                    )
                values["DISAGG_CLIENT_SEGMENT_SIZE"] = str(segment_size)
            else:
                values["DISAGG_CLIENT_SEGMENT_SIZE"] = "0"
    if deployment.store_root:
        values["DISAGG_STORE_ROOT"] = deployment.store_root
    if deployment.backend == "mooncake":
        values["DISAGG_CLIENT_BUFFER_SIZE"] = str(deployment.client_buffer_size)
        values["DISAGG_RECEIVE_BUFFERS"] = deployment.receive_buffers
        values["DISAGG_RECEIVE_POOL_BYTES"] = str(deployment.receive_pool_bytes)

    optional_values = {
        "MOONCAKE_METADATA_SERVER": deployment.mooncake_metadata_server,
        "MOONCAKE_MASTER_SERVER_ADDR": deployment.mooncake_master_server_addr,
        "MOONCAKE_LOCAL_HOSTNAME": deployment.mooncake_local_hostname,
        "MOONCAKE_PROTOCOL": deployment.mooncake_protocol,
        "MOONCAKE_RDMA_DEVICES": deployment.mooncake_rdma_devices,
        "DISAGG_IDLE_TIMEOUT": deployment.idle_timeout_s,
        "DISAGG_PEER_WAIT_TIMEOUT": deployment.peer_wait_timeout_s,
        "DISAGG_PRODUCER_HOLD_S": deployment.producer_hold_s,
    }
    for name, configured in optional_values.items():
        value = base_env.get(name, configured)
        if value is not None:
            values[name] = str(value)

    if deployment.backend == "mooncake":
        protocol = values.get("MOONCAKE_PROTOCOL", "tcp")
        if protocol not in MOONCAKE_PROTOCOLS:
            raise ValueError(
                f"unsupported MOONCAKE_PROTOCOL {protocol!r}; "
                f"expected one of {MOONCAKE_PROTOCOLS}"
            )
        sp_size = cfg.training.sp_ulysses_size * cfg.training.sp_ring_size
        validate_receive_buffers(
            values["DISAGG_RECEIVE_BUFFERS"], protocol, sp_size=sp_size
        )
        if protocol == "nvlink_intra" and (
            cfg.mode != "online" or cfg.deployment.trainer.nnodes != 1
        ):
            raise ValueError(
                "MOONCAKE_PROTOCOL=nvlink_intra requires online capture and "
                "training on the same node (deployment.trainer.nnodes=1)"
            )
        if (
            protocol in ARENA_PROTOCOLS
            and cfg.runtime.resident_high_watermark_bytes is None
        ):
            raise ValueError(
                f"MOONCAKE_PROTOCOL={protocol} keeps objects in capture-server HBM; set "
                "runtime.resident_high_watermark_bytes at or below the servers' "
                "summed SGLANG_SPEC_CAPTURE_ARENA_BYTES"
            )
        values.update(_mooncake_transport_env(protocol))
        if protocol in ARENA_PROTOCOLS:
            validate_arena_transport_env(
                protocol, {**base_env, **values}, error_cls=ValueError
            )
        # Arena objects stay on the capture servers, with no store endpoints.
        required = (
            ()
            if protocol in ARENA_PROTOCOLS
            else ("MOONCAKE_METADATA_SERVER", "MOONCAKE_MASTER_SERVER_ADDR")
        )
        missing = [
            name for name in required if not values.get(name) and not base_env.get(name)
        ]
        if missing:
            raise ValueError(
                "Mooncake endpoints must be provided by deployment config or "
                f"environment: {missing}"
            )
    return values


def _resolve_managed_rdma_devices(
    requested: Optional[str], *, defaulted: bool, env: Mapping[str, str]
) -> str:
    return resolve_rdma_devices(
        requested,
        selected_by=(
            "managed_local.mooncake.protocol "
            + ("defaulted to rdma" if defaulted else "is rdma")
        ),
        devices_setting="managed_local.mooncake.rdma_devices",
        opt_out="set managed_local.mooncake.protocol: tcp",
        env=env,
    )


def _managed_mooncake_transport(
    cfg: Config,
    base_env: Mapping[str, str],
    *,
    managed_child: bool,
    rdma_device_resolver: Callable[..., str],
) -> tuple[str, Optional[str], Optional[str]]:
    """Resolve the owned stack's Mooncake protocol and RDMA devices once.

    Returns ``(protocol, rdma_devices, error)``; *error* says why the RDMA
    devices could not be resolved on this host.
    """
    deployment = cfg.deployment.disaggregated
    assert deployment is not None and deployment.managed_local is not None
    managed = deployment.managed_local
    mooncake = managed.mooncake
    if managed_child and base_env.get("MOONCAKE_PROTOCOL"):
        # The supervisor rendered its resolution into this child's environment.
        return (
            base_env["MOONCAKE_PROTOCOL"],
            base_env.get("MOONCAKE_RDMA_DEVICES"),
            None,
        )
    if mooncake.protocol is not None:
        protocol = mooncake.protocol
    elif _device_visibility_env_var() == "ASCEND_RT_VISIBLE_DEVICES":
        # Ascend stacks keep TCP (the detection behind the NPU attention
        # backend default).
        protocol = "tcp"
    else:
        protocol = "rdma"
    sp_size = cfg.training.sp_ulysses_size * cfg.training.sp_ring_size
    if protocol in ARENA_PROTOCOLS:
        validate_receive_buffers(deployment.receive_buffers, protocol, sp_size=sp_size)
        return protocol, None, None
    if protocol == "rdma":
        validate_receive_buffers(deployment.receive_buffers, protocol, sp_size=sp_size)
        try:
            devices = rdma_device_resolver(
                mooncake.rdma_devices,
                defaulted=mooncake.protocol is None,
                env=base_env,
            )
        except RuntimeError as error:
            # Keep --plan usable off the training node; the configured list, if
            # any, is rendered and nothing starts (see _managed_rdma_preflight).
            return protocol, mooncake.rdma_devices, str(error)
        return protocol, devices, None
    # The schema rejects these with an explicit tcp; recheck the Ascend default.
    if any(server.gpu_put for server in managed.capture_servers):
        raise ValueError(
            "managed_local capture_servers[].gpu_put needs Mooncake RDMA, but "
            "managed_local.mooncake.protocol defaulted to tcp on this Ascend host "
            "and the tcp transport cannot read device memory; set "
            "managed_local.mooncake.protocol: rdma or remove gpu_put"
        )
    if deployment.receive_buffers == "cuda":
        raise ValueError(
            "deployment.disaggregated.receive_buffers=cuda needs Mooncake RDMA, "
            "but managed_local.mooncake.protocol defaulted to tcp on this Ascend "
            "host and the tcp transport cannot write into device memory; set "
            "managed_local.mooncake.protocol: rdma or use pinned receive buffers"
        )
    return protocol, mooncake.rdma_devices, None


def _managed_local_environment(
    cfg: Config, *, protocol: str, rdma_devices: Optional[str]
) -> dict[str, str]:
    deployment = cfg.deployment.disaggregated
    assert deployment is not None and deployment.managed_local is not None
    managed = deployment.managed_local
    mooncake = managed.mooncake
    server_urls = [
        f"http://127.0.0.1:{server.port}" for server in managed.capture_servers
    ]
    values = {
        "MOONCAKE_LOCAL_HOSTNAME": mooncake.local_hostname,
        "MOONCAKE_PROTOCOL": protocol,
        "DISAGG_SERVER_URLS": ",".join(server_urls),
    }
    if protocol not in ARENA_PROTOCOLS:
        values["MOONCAKE_METADATA_SERVER"] = (
            f"http://127.0.0.1:{mooncake.metadata_port}/metadata"
        )
        values["MOONCAKE_MASTER_SERVER_ADDR"] = f"127.0.0.1:{mooncake.rpc_port}"
    # Under rdma the list is always resolved; Mooncake treats an empty one as
    # auto-discovery with a silent TCP fallback.
    if rdma_devices:
        values["MOONCAKE_RDMA_DEVICES"] = rdma_devices
    values.update(_mooncake_transport_env(protocol))
    return values


def _managed_rdma_memlock_bytes(
    cfg: Config, environment: Mapping[str, str]
) -> Optional[int]:
    """Host bytes one owned Mooncake client may register under RDMA.

    Mooncake registers each host buffer with every selected HCA, and the kernel
    charges each registration to the process's RLIMIT_MEMLOCK, which every
    child inherits from the supervisor. The largest client is a capture server
    (global segment plus local buffer) or a trainer rank (client buffer plus a
    pinned receive pool; cuda pools live in device memory and pageable reads
    register one transient buffer per fetch).
    """
    if environment["MOONCAKE_PROTOCOL"] != "rdma":
        return None
    if not environment.get("MOONCAKE_RDMA_DEVICES"):
        # Unresolved; the preflight refuses the plan before sizing matters.
        return None
    deployment = cfg.deployment.disaggregated
    assert deployment is not None and deployment.managed_local is not None
    mooncake = deployment.managed_local.mooncake
    server_bytes = mooncake.global_segment_size_bytes + mooncake.local_buffer_size_bytes
    trainer_bytes = deployment.client_buffer_size + (
        deployment.receive_pool_bytes if deployment.receive_buffers == "pinned" else 0
    )
    devices = environment["MOONCAKE_RDMA_DEVICES"].split(",")
    return len(devices) * max(server_bytes, trainer_bytes)


def _mooncake_transport_env(protocol: str) -> dict[str, str]:
    # Mooncake picks NVLink over present RDMA NICs only when this is set.
    if protocol == "nvlink_intra":
        return {"MC_INTRANODE_NVLINK": "1"}
    if protocol == "nvlink":
        return {"MC_FORCE_MNNVL": "1"}
    if (
        protocol == "tcp"
        and _device_visibility_env_var() == "ASCEND_RT_VISIBLE_DEVICES"
    ):
        # mooncake-transfer-engine-npu still probes the Ascend transport on TCP
        # unless MC_FORCE_TCP=1 forces the pure TCP transport.
        return {"MC_FORCE_TCP": "1"}
    return {}


def _device_visibility_env_var() -> str:
    """Visible-devices env var for the active accelerator.

    Kept torch-free for supervisor processes: external accelerator packages are
    detected by module availability, after explicit env markers.
    """
    forced = os.environ.get("SPECFORGE_DEVICE")
    if forced == "npu":
        return "ASCEND_RT_VISIBLE_DEVICES"
    if forced == "musa":
        return "MUSA_VISIBLE_DEVICES"
    if forced == "cuda":
        return "CUDA_VISIBLE_DEVICES"
    if os.environ.get("ASCEND_RT_VISIBLE_DEVICES") or os.environ.get(
        "ASCEND_VISIBLE_DEVICES"
    ):
        return "ASCEND_RT_VISIBLE_DEVICES"
    if os.environ.get("MUSA_VISIBLE_DEVICES"):
        return "MUSA_VISIBLE_DEVICES"
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        return "CUDA_VISIBLE_DEVICES"
    if importlib.util.find_spec("torch_npu") is not None:
        return "ASCEND_RT_VISIBLE_DEVICES"
    if importlib.util.find_spec("torch_musa") is not None:
        return "MUSA_VISIBLE_DEVICES"
    return "CUDA_VISIBLE_DEVICES"


def _hidden_devices_env_value(device_visibility_env: str) -> Optional[str]:
    """Env value that hides accelerators from a managed child process.

    The Ascend driver rejects an empty ``ASCEND_RT_VISIBLE_DEVICES``, so
    there the variable must be unset (``None``) instead of emptied.
    """
    return None if device_visibility_env == "ASCEND_RT_VISIBLE_DEVICES" else ""


def _sglang_argv(
    model: ModelConfig,
    *,
    overrides: Optional[Mapping[str, object]] = None,
) -> list[str]:
    """Derive SGLang CLI args from all ``sglang_*`` fields on *model*.

    Flag names follow the naming convention ``sglang_foo_bar`` -> ``--foo-bar``
    unless :func:`sglang_field_flag` records SGLang's own spelling.
    Fields whose values require non-trivial resolution (server-level overrides,
    fallback computations) are passed via *overrides* keyed by the original
    field name; every other ``sglang_*`` field is read directly from *model*.
    Raw passthrough tokens (``sglang_extra_args``) are appended by the caller.
    """
    resolved = overrides or {}
    argv: list[str] = []
    for name in ModelConfig.model_fields:
        if not name.startswith("sglang_") or name in SGLANG_PASSTHROUGH_FIELDS:
            continue
        value = resolved[name] if name in resolved else getattr(model, name)
        flag = sglang_field_flag(name)
        if isinstance(value, bool):
            if value:
                argv.append(flag)
        elif value is not None:
            argv.extend((flag, str(value)))
    return argv


def _capture_flags(server_capture: str, contract) -> tuple[str, ...]:
    """SGLang flags enabling the plugin's native auxiliary capture."""
    if server_capture != "plugin":
        raise ValueError(f"Unsupported server capture backend: {server_capture!r}")
    # With aux capture enabled, the algorithm names the capture convention only;
    # SGLang resets it so no draft runs.
    flags = [
        "--speculative-algorithm",
        contract.method.upper(),
        "--enable-return-aux-hidden-states",
        "--return-aux-hidden-state-layer-ids",
        *(str(layer) for layer in contract.aux_layer_ids),
        "--return-hidden-states-mode",
        "full",
    ]
    if contract.target_hidden_source is not None:
        flags.extend(
            ("--return-aux-hidden-state-source", contract.target_hidden_source)
        )
    if contract.mtp_hidden_size is not None:
        flags.append("--enable-return-mtp-hidden-states")
    return tuple(flags)


def _omni_server_argv(cfg: Config, server, contract) -> list[str]:
    """Arguments of an SGLang-Omni server that captures through the plugin."""
    if contract is None:
        raise ValueError("an SGLang-Omni capture server needs a capture contract")
    if contract.target_hidden_source is not None:
        raise ValueError(
            "SGLang-Omni capture does not support "
            f"target_hidden_source={contract.target_hidden_source!r}"
        )
    mem_fraction_static = (
        server.mem_fraction_static
        if server.mem_fraction_static is not None
        else cfg.model.sglang_mem_fraction_static
    )
    return [
        server.python_executable or sys.executable,
        "-m",
        _OMNI_SERVER_MODULE,
        "--layer-ids",
        ",".join(str(layer) for layer in contract.aux_layer_ids),
        "--method",
        contract.method.upper(),
        "serve",
        "--model-path",
        cfg.model.target_model_path,
        "--host",
        "127.0.0.1",
        "--port",
        str(server.port),
        "--mem-fraction-static",
        str(mem_fraction_static),
        # several replicas would share one GPU through CUDA MPS
        "--mps",
        "off",
        *server.extra_args,
    ]


def _sglang_server_argv(
    cfg: Config,
    server,
    contract,
    *,
    server_capture: Optional[str],
    capture_context_length: int,
    device_visibility_env: str,
) -> list[str]:
    """Arguments of a managed SGLang server that captures through the plugin."""
    argv = [
        server.python_executable or sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        cfg.model.target_model_path,
        "--dtype",
        cfg.model.torch_dtype,
    ]
    if cfg.model.trust_remote_code:
        argv.append("--trust-remote-code")
    if cfg.model.cache_dir:
        argv.extend(("--download-dir", cfg.model.cache_dir))
    argv.extend(
        [
            # prompts with media are sent as text
            *(() if cfg.data.media_kinds else ("--skip-tokenizer-init",)),
            "--tp-size",
            str(server.tp_size),
            "--chunked-prefill-size",
            "-1",
            *(
                _capture_flags(server_capture, contract)
                if server_capture is not None
                else ()
            ),
            "--host",
            "127.0.0.1",
            "--port",
            str(server.port),
        ]
    )
    attention_backend = server.attention_backend or cfg.model.sglang_attention_backend
    if (
        server.attention_backend is None
        and attention_backend == "flashinfer"
        and device_visibility_env == "ASCEND_RT_VISIBLE_DEVICES"
    ):
        # flashinfer does not exist on Ascend; default to the NPU backend.
        attention_backend = "ascend"
    argv.extend(
        _sglang_argv(
            cfg.model,
            overrides={
                "sglang_context_length": capture_context_length,
                "sglang_mem_fraction_static": (
                    server.mem_fraction_static
                    if server.mem_fraction_static is not None
                    else cfg.model.sglang_mem_fraction_static
                ),
                "sglang_attention_backend": attention_backend,
            },
        )
    )
    # The schema rejects passthrough flags that repeat any flag above.
    argv.extend(cfg.model.sglang_extra_args)
    argv.extend(server.extra_args)
    return argv


def _managed_local_services(
    cfg: Config,
    *,
    contract,
    shared_env: Mapping[str, str],
    server_capture: Optional[str],
) -> tuple[ServiceSpec, ...]:
    """The owned Mooncake master and capture servers.

    *server_capture* selects the capture flags; None (``auto`` before or
    without resolution) renders the servers without them.
    """
    deployment = cfg.deployment.disaggregated
    assert deployment is not None and deployment.managed_local is not None
    if (
        server_capture is not None
        and contract is not None
        and contract.mtp_hidden_size is not None
        and not cfg.model.sglang_disable_radix_cache
    ):
        raise ValueError(
            "mtp_hidden capture requires --disable-radix-cache "
            "(set model.sglang_disable_radix_cache=true)"
        )
    managed = deployment.managed_local
    mooncake = managed.mooncake
    control_dir = Path(deployment.control_dir)
    log_dir = control_dir / "logs"
    device_visibility_env = _device_visibility_env_var()
    capture_context_length = cfg.model.sglang_context_length or (
        cfg.data.max_length + SGLANG_CAPTURE_CONTEXT_HEADROOM
    )
    # GPU publication also needs GPUDirect RDMA (nvidia_peermem or DMA-BUF),
    # which the preflight cannot see and the sink meets only at its first
    # capture, so only an explicit protocol: rdma turns it on automatically.
    default_gpu_put = (
        False
        if mooncake.protocol is None and shared_env["MOONCAKE_PROTOCOL"] == "rdma"
        else None
    )

    uses_store = shared_env["MOONCAKE_PROTOCOL"] not in ARENA_PROTOCOLS
    mooncake_services: tuple[ServiceSpec, ...] = ()
    if uses_store:
        mooncake_services = (
            ServiceSpec(
                command=CommandSpec(
                    "mooncake",
                    (
                        "mooncake_master",
                        "--enable_http_metadata_server=true",
                        "--http_metadata_server_host=127.0.0.1",
                        f"--rpc_port={mooncake.rpc_port}",
                        f"--http_metadata_server_port={mooncake.metadata_port}",
                        f"--metrics_port={mooncake.metrics_port}",
                        *(
                            (
                                f"--default_kv_lease_ttl={mooncake.default_kv_lease_ttl_ms}",
                            )
                            if mooncake.default_kv_lease_ttl_ms is not None
                            else ()
                        ),
                    ),
                    {
                        device_visibility_env: _hidden_devices_env_value(
                            device_visibility_env
                        )
                    },
                ),
                readiness=ReadinessSpec(
                    "mooncake",
                    shared_env["MOONCAKE_METADATA_SERVER"]
                    + "?key=specforge-health-check",
                    mooncake.startup_timeout_s,
                    tcp_host="127.0.0.1",
                    tcp_port=mooncake.rpc_port,
                    probe_timeout_s=mooncake.probe_timeout_s,
                ),
                log_path=str(log_dir / "mooncake.log"),
                phase=0,
            ),
        )

    is_omni = cfg.model.target_backend == "sglang_omni"
    capture_services = []
    for index, server in enumerate(managed.capture_servers):
        argv = (
            _omni_server_argv(cfg, server, contract)
            if is_omni
            else _sglang_server_argv(
                cfg,
                server,
                contract,
                server_capture=server_capture,
                capture_context_length=capture_context_length,
                device_visibility_env=device_visibility_env,
            )
        )
        gpu_put = server.gpu_put if server.gpu_put is not None else default_gpu_put
        python_env: dict[str, Optional[str]] = {}
        if server.python_executable:
            python_env = {"PYTHONPATH": None, "VIRTUAL_ENV": None}
            if directory := os.path.dirname(server.python_executable):
                python_env["PATH"] = directory + os.pathsep + os.environ.get("PATH", "")
        cache_env = (
            {"HF_HUB_CACHE": cfg.model.cache_dir}
            if is_omni and cfg.model.cache_dir
            else {}
        )
        service_env = {
            **python_env,
            **cache_env,
            # Validated not to overlap the keys below, which win regardless.
            **server.env,
            **shared_env,
            device_visibility_env: ",".join(server.cuda_visible_devices),
            **(
                {"SGLANG_SPEC_CAPTURE_GPU_PUT": "1" if gpu_put else "0"}
                if gpu_put is not None
                else {}
            ),
            **(
                {
                    "SGLANG_SPEC_CAPTURE_PREFIX_CACHE_BYTES": str(
                        server.prefix_cache_bytes
                    )
                }
                if server.prefix_cache_bytes is not None
                else {}
            ),
            **({"SPECFORGE_SPEC_CAPTURE": "1"} if server_capture is not None else {}),
            "FLASHINFER_DISABLE_VERSION_CHECK": "1",
            "MOONCAKE_GLOBAL_SEGMENT_SIZE": str(mooncake.global_segment_size_bytes),
            "MOONCAKE_LOCAL_BUFFER_SIZE": str(mooncake.local_buffer_size_bytes),
            **(
                {"SGLANG_SPEC_CAPTURE_ARENA_BYTES": str(mooncake.arena_bytes)}
                if mooncake.arena_bytes is not None
                else {}
            ),
        }
        capture_services.append(
            ServiceSpec(
                command=CommandSpec(
                    f"capture-server-{index}", tuple(argv), service_env
                ),
                readiness=ReadinessSpec(
                    "http",
                    f"http://127.0.0.1:{server.port}/health",
                    server.startup_timeout_s,
                    probe_timeout_s=server.probe_timeout_s,
                ),
                log_path=str(log_dir / f"capture-server-{index}.log"),
                phase=1,
            )
        )
    return (*mooncake_services, *capture_services)


def _trainer_preflight_checks(
    cfg: Config,
    algorithm: Optional["AlgorithmRegistration"],
) -> tuple[Callable[[], None], ...]:
    """Trainer-side import checks a supervisor runs before it spawns anything.

    The supervisor runs on the trainer host, so its device matches the
    trainer's; the trainer rank still owns the authoritative resolution.
    """
    if algorithm is None:
        return ()
    from specforge.training.model_loading import preflight_draft_kernels

    return (partial(preflight_draft_kernels, cfg, algorithm=algorithm),)


def _worker_argv(
    command_prefix: Sequence[str],
    config_path: str,
    role: Literal["all", "producer", "consumer"],
    overrides: Sequence[str],
) -> list[str]:
    return [
        *command_prefix,
        "train",
        "--config",
        config_path,
        "--role",
        role,
        *overrides,
    ]


def _trainer_command(
    cfg: Config,
    *,
    config_path: str,
    role: Literal["all", "consumer"],
    overrides: Sequence[str],
    worker_prefix: Sequence[str],
    torchrun_prefix: Sequence[str],
    distributed_entry: Sequence[str],
    node_rank: Optional[int],
    env: Mapping[str, str],
) -> CommandSpec:
    topology = cfg.deployment.trainer
    worker = _worker_argv(worker_prefix, config_path, role, overrides)
    world_size = topology.nnodes * topology.nproc_per_node
    cfg.validate_world_size(world_size)
    if world_size == 1:
        return CommandSpec(role, tuple(worker), env)
    if topology.nnodes == 1:
        launch = [
            *torchrun_prefix,
            "--standalone",
            "--nproc_per_node",
            str(topology.nproc_per_node),
        ]
    else:
        if node_rank is None:
            raise ValueError(
                "multi-node training requires --node-rank on each trainer node"
            )
        launch = [
            *torchrun_prefix,
            "--nnodes",
            str(topology.nnodes),
            "--node_rank",
            str(node_rank),
            "--master_addr",
            str(topology.master_addr),
            "--master_port",
            str(topology.master_port),
            "--nproc_per_node",
            str(topology.nproc_per_node),
        ]
    worker_args = worker[len(worker_prefix) :]
    return CommandSpec(role, tuple([*launch, *distributed_entry, *worker_args]), env)


def _validate_consumer_database(
    cfg: Config,
    *,
    role: Literal["all", "producer", "consumer", "both"],
    launch_env: Mapping[str, str],
    base_env: Mapping[str, str],
    distributed: bool,
    node_rank: Optional[int],
) -> None:
    if (
        cfg.mode != "online"
        or cfg.deployment.mode != "disaggregated"
        or role not in ("consumer", "both")
    ):
        return
    database = launch_env.get("DISAGG_DB") or base_env.get("DISAGG_DB")
    deployment = cfg.deployment.disaggregated
    if not database and deployment is not None:
        state_dir = deployment.consumer_state_dir or deployment.control_dir
        database = str(Path(state_dir) / "consumer.sqlite")
    if not database:
        raise ValueError("online disaggregated consumer requires a metadata database")
    state_owner = int(base_env["RANK"]) == 0 if distributed else node_rank in (None, 0)
    if cfg.resume_path:
        if state_owner and not os.path.exists(database):
            raise ValueError(
                f"consumer resume requires the retained metadata database: {database}"
            )
        return
    stale = [
        path
        for path in (database, f"{database}-wal", f"{database}-shm")
        if os.path.exists(path)
    ]
    if state_owner and stale:
        raise ValueError(
            "online consumer metadata database must use a fresh attempt path; "
            f"found {stale}"
        )


def _refuse_unnamed_migration(cfg: Config) -> None:
    """Refuse a resume the trainer would refuse, before a worker starts.

    An online consumer that fails publishes its failure, and the producer then
    drops every capture of the attempt: the run could no longer follow the
    advice in the error.
    """
    resume_from = cfg.resume_path
    if resume_from is None or cfg.training.runtime is not None:
        return
    from specforge.training.checkpoint import CheckpointManager, unnamed_migration

    try:
        saved_runtime = CheckpointManager.recorded_runtime(resume_from)
    except FileNotFoundError:
        # planned on a host without the checkpoint: the trainer reads it
        return
    if saved_runtime in (None, "fsdp"):
        raise unnamed_migration(resume_from)


def _validate_capture_urls(
    cfg: Config,
    *,
    role: Literal["all", "producer", "consumer", "both"],
    base_env: Mapping[str, str],
) -> None:
    if (
        cfg.mode != "online"
        or cfg.deployment.mode != "disaggregated"
        or role not in ("producer", "both")
    ):
        return
    deployment = cfg.deployment.disaggregated
    if deployment is not None and deployment.managed_local is not None:
        return
    if deployment is not None and deployment.server_urls:
        return
    if base_env.get("DISAGG_SERVER_URLS") or base_env.get("DISAGG_SERVER_URL"):
        return
    raise ValueError(
        "online disaggregated producer requires server URLs in "
        "deployment.disaggregated.server_urls or DISAGG_SERVER_URL(S)"
    )


def build_launch_plan(
    cfg: Config,
    *,
    algorithm: Optional["AlgorithmRegistration"] = None,
    config_path: str,
    overrides: Sequence[str] = (),
    requested_role: LaunchRole = "auto",
    node_rank: Optional[int] = None,
    env: Optional[Mapping[str, str]] = None,
    worker_prefix: Optional[Sequence[str]] = None,
    torchrun_prefix: Optional[Sequence[str]] = None,
    rdma_device_resolver: Optional[Callable[..., str]] = None,
    capture_module_probe: Optional[
        Callable[[CommandSpec, Sequence[str]], list[str]]
    ] = None,
) -> LaunchPlan:
    """Resolve one validated config into a side-effect-free process plan.

    A managed-local stack on RDMA reads the host's HCAs from sysfs;
    *rdma_device_resolver* replaces that probe (``(rdma_devices, *, defaulted,
    env) -> device list``). A probe that fails is recorded as
    ``managed_rdma_error`` instead of raising, so the plan still renders on a
    host without the HCAs, and the managed preflight refuses to launch it.
    A managed-local stack with ``server_capture`` ``auto`` likewise inspects
    each capture server's interpreter; *capture_module_probe* replaces that
    probe (``(command, modules) -> missing modules``) and a failed resolution
    is recorded as ``server_capture_error``.
    """
    if cfg.mode == "online":
        if cfg.deployment.mode != "disaggregated":
            raise ValueError(
                "online launch planning requires disaggregated producer/consumer "
                "mode; colocated online training is no longer supported"
            )
    base_env = os.environ if env is None else env
    distributed = _distributed_state(base_env)
    deployment = cfg.deployment.disaggregated
    managed_local = deployment.managed_local if deployment is not None else None
    if managed_local is not None and algorithm is None:
        raise ValueError(
            "managed_local launch planning requires a resolved algorithm registration"
        )
    managed_child = base_env.get(_MANAGED_CHILD_ENV) == "1"
    if managed_local is not None:
        if managed_child:
            if requested_role not in ("producer", "consumer"):
                raise ValueError(
                    "managed_local child workers require an explicit producer "
                    "or consumer role"
                )
            if not Path(deployment.control_dir, "logs").is_dir():
                raise ValueError(
                    "managed_local child worker requires an active supervisor "
                    f"control_dir: {deployment.control_dir}"
                )
        else:
            if distributed:
                raise ValueError("managed_local cannot run inside an existing torchrun")
            if requested_role not in ("auto", "both"):
                raise ValueError(
                    "managed_local supports only --role auto or --role both"
                )
            if node_rank is not None:
                raise ValueError("managed_local does not accept --node-rank")
            if os.path.exists(deployment.control_dir):
                raise ValueError(
                    "managed_local requires a fresh control_dir, but it already "
                    f"exists: {deployment.control_dir}"
                )
    role = _resolve_role(cfg, requested_role, distributed=distributed)
    if cfg.mode == "online" and role in ("producer", "both"):
        resolve_dispatch_watermarks(cfg, env=base_env)
    topology = cfg.deployment.trainer
    if role == "both" and topology.nnodes > 1:
        raise ValueError(
            "automatic disaggregated --role both supports one trainer node only; "
            "launch producer and each consumer node explicitly"
        )
    resolved_rank = (
        _resolved_node_rank(cfg, node_rank, base_env)
        if role in ("all", "consumer", "both")
        else None
    )
    producer_env: dict[str, str] = {}
    consumer_env: dict[str, str] = {}
    if cfg.deployment.mode == "disaggregated":
        role_base_env = base_env
        managed_environment: dict[str, str] = {}
        managed_rdma_error: Optional[str] = None
        if managed_local is not None:
            protocol, rdma_devices, managed_rdma_error = _managed_mooncake_transport(
                cfg,
                base_env,
                managed_child=managed_child,
                rdma_device_resolver=(
                    rdma_device_resolver or _resolve_managed_rdma_devices
                ),
            )
            managed_environment = _managed_local_environment(
                cfg, protocol=protocol, rdma_devices=rdma_devices
            )
            role_base_env = {**base_env, **managed_environment}
        if role in ("producer", "both"):
            producer_env = _disaggregated_env(cfg, role_base_env, role="producer")
        if role in ("consumer", "both"):
            consumer_env = _disaggregated_env(cfg, role_base_env, role="consumer")
        if managed_local is not None:
            device_visibility_env = _device_visibility_env_var()
            producer_env.update(managed_environment)
            producer_env[device_visibility_env] = _hidden_devices_env_value(
                device_visibility_env
            )
            producer_env[_MANAGED_CHILD_ENV] = "1"
            consumer_env.update(managed_environment)
            consumer_env[device_visibility_env] = ",".join(
                managed_local.trainer_cuda_visible_devices
            )
            consumer_env[_MANAGED_CHILD_ENV] = "1"

    _validate_capture_urls(cfg, role=role, base_env=base_env)
    _refuse_unnamed_migration(cfg)
    _validate_consumer_database(
        cfg,
        role=role,
        launch_env=consumer_env,
        base_env=base_env,
        distributed=distributed,
        node_rank=resolved_rank,
    )
    if distributed:
        assert role != "both"
        if role == "producer":
            if int(base_env["WORLD_SIZE"]) > 1:
                raise ValueError(
                    "producer must be a direct single process, not a multi-rank "
                    "torchrun worker"
                )
            cfg.validate_world_size(topology.nnodes * topology.nproc_per_node)
        else:
            actual_world_size = int(base_env["WORLD_SIZE"])
            expected_world_size = topology.nnodes * topology.nproc_per_node
            if actual_world_size != expected_world_size:
                raise ValueError(
                    f"torchrun WORLD_SIZE={actual_world_size} does not match YAML "
                    "deployment.trainer topology "
                    f"({topology.nnodes} * {topology.nproc_per_node} = "
                    f"{expected_world_size})"
                )
            cfg.validate_world_size(actual_world_size)
        worker_env = producer_env if role == "producer" else consumer_env
        return LaunchPlan("worker", role, worker_env=worker_env)

    worker_prefix = tuple(worker_prefix or (sys.executable, "-m", "specforge.cli"))
    use_module_entry = torchrun_prefix is None
    torchrun_prefix = tuple(
        torchrun_prefix or (sys.executable, "-m", "torch.distributed.run")
    )
    distributed_entry = (
        ("--module", "specforge.cli") if use_module_entry else worker_prefix
    )
    if role == "producer":
        cfg.validate_world_size(topology.nnodes * topology.nproc_per_node)
        return LaunchPlan("worker", role, worker_env=producer_env)
    if role in ("all", "consumer"):
        command = _trainer_command(
            cfg,
            config_path=config_path,
            role=role,
            overrides=overrides,
            worker_prefix=worker_prefix,
            torchrun_prefix=torchrun_prefix,
            distributed_entry=distributed_entry,
            node_rank=resolved_rank,
            env=consumer_env,
        )
        if command.argv[: len(worker_prefix)] == worker_prefix:
            return LaunchPlan("worker", role, worker_env=consumer_env)
        if deployment is not None:
            return LaunchPlan(
                "command",
                role,
                commands=(command,),
                shutdown_grace_s=deployment.shutdown_grace_s,
            )
        return LaunchPlan("command", role, commands=(command,))

    if managed_local is not None:
        from specforge.training.capture_contract import resolve_server_capture_contract

        contract = resolve_server_capture_contract(cfg, algorithm=algorithm)
        requested_capture = requested_server_capture(cfg, base_env)
        server_capture: str = requested_capture
        server_capture_error: Optional[str] = None
        if requested_capture == "auto":
            server_capture, server_capture_error = _detect_server_capture(
                _managed_local_services(
                    cfg,
                    contract=contract,
                    shared_env=managed_environment,
                    server_capture=None,
                ),
                capture_module_probe or _missing_capture_modules,
                mtp_hidden=contract.mtp_hidden_size is not None,
            )
        if server_capture != "auto":
            # The managed producer reads the resolution instead of re-probing.
            producer_env["DISAGG_SERVER_CAPTURE"] = server_capture
    producer = CommandSpec(
        "producer",
        tuple(_worker_argv(worker_prefix, config_path, "producer", overrides)),
        producer_env,
    )
    consumer = _trainer_command(
        cfg,
        config_path=config_path,
        role="consumer",
        overrides=overrides,
        worker_prefix=worker_prefix,
        torchrun_prefix=torchrun_prefix,
        distributed_entry=distributed_entry,
        node_rank=resolved_rank,
        env=consumer_env,
    )
    if managed_local is not None:
        return LaunchPlan(
            "managed_supervisor",
            "both",
            commands=(producer, consumer),
            services=_managed_local_services(
                cfg,
                contract=contract,
                shared_env=managed_environment,
                server_capture=None if server_capture == "auto" else server_capture,
            ),
            managed_root=deployment.control_dir,
            managed_ports=(
                *(
                    (
                        managed_local.mooncake.rpc_port,
                        managed_local.mooncake.metadata_port,
                        managed_local.mooncake.metrics_port,
                    )
                    if managed_environment["MOONCAKE_PROTOCOL"] not in ARENA_PROTOCOLS
                    else ()
                ),
                *[server.port for server in managed_local.capture_servers],
            ),
            server_capture=server_capture,
            server_capture_detected=(
                requested_capture == "auto" and server_capture != "auto"
            ),
            server_capture_error=server_capture_error,
            managed_rdma_memlock_bytes=_managed_rdma_memlock_bytes(
                cfg, managed_environment
            ),
            managed_rdma_error=managed_rdma_error,
            preflight_checks=_trainer_preflight_checks(cfg, algorithm),
            shutdown_grace_s=managed_local.shutdown_grace_s,
        )
    return LaunchPlan(
        "supervisor",
        "both",
        commands=(producer, consumer),
        preflight_checks=_trainer_preflight_checks(cfg, algorithm),
        shutdown_grace_s=deployment.shutdown_grace_s,
    )


def _process_group_exists(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except (AttributeError, ProcessLookupError):
        return False
    except PermissionError:
        return True
    return True


def _signal_process_group(process: subprocess.Popen, signum: int) -> bool:
    try:
        os.killpg(process.pid, signum)
    except (AttributeError, ProcessLookupError, PermissionError):
        return False
    return True


def _terminate_processes(
    processes: Sequence[subprocess.Popen],
    *,
    grace_s: float = 5.0,
    exited_group_leaders: Sequence[subprocess.Popen] = (),
) -> None:
    """Terminate child sessions, including descendants of a dead group leader."""
    tracked_groups: set[int] = set()
    for process in processes:
        if process.poll() is None:
            if _signal_process_group(process, signal.SIGTERM):
                tracked_groups.add(process.pid)
            else:
                process.terminate()
    # A leader killed directly by the OOM killer can already have a terminal
    # poll status while its children remain in the detached session. The PID is
    # passed only from the poll that observed that failure, minimizing reuse risk.
    for process in exited_group_leaders:
        if _signal_process_group(process, signal.SIGTERM):
            tracked_groups.add(process.pid)
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline and (
        any(process.poll() is None for process in processes)
        or any(_process_group_exists(pgid) for pgid in tracked_groups)
    ):
        time.sleep(0.05)
    killed_groups: set[int] = set()
    for process in processes:
        if process.poll() is None:
            if _signal_process_group(process, signal.SIGKILL):
                killed_groups.add(process.pid)
            else:
                process.kill()
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
    for pgid in tracked_groups - killed_groups:
        if _process_group_exists(pgid):
            try:
                os.killpg(pgid, signal.SIGKILL)
            except (AttributeError, ProcessLookupError, PermissionError):
                pass


#: What each capture backend needs in a capture server's interpreter: a module,
#: or ``module:attribute`` for an attribute the module must define.
_SERVER_CAPTURE_REQUIREMENTS = {
    "plugin": (
        "specforge_sglang_capture",
        "sglang.srt.model_executor.forward_observer",
        # Scheduler.defer_response(req, completion) takes this completion
        # protocol; the earlier deferred-output revision lacks both.
        "sglang.srt.managers.deferred_output:ResponseCompletion",
    ),
}
_OMNI_SERVER_MODULE = "specforge_sglang_capture.omni_server"
_MTP_CAPTURE_REQUIREMENTS = ("sglang.srt.state_capturer.mtp_hidden:MTPHiddenCapturer",)
_SERVER_CAPTURE_INSTALL = {
    "plugin": (
        "the specforge-sglang-capture plugin (pip install --no-deps "
        "plugins/sglang-spec-capture) on an SGLang build with forward "
        "observers and deferred outputs"
    ),
}


def _capture_requirements(
    backend: str, command: CommandSpec, *, mtp_hidden: bool = False
) -> tuple[str, ...]:
    requirements = _SERVER_CAPTURE_REQUIREMENTS[backend]
    if _OMNI_SERVER_MODULE in command.argv:
        return (*requirements, _OMNI_SERVER_MODULE, "sglang_omni")
    if mtp_hidden:
        return (*requirements, *_MTP_CAPTURE_REQUIREMENTS)
    return requirements


def _capture_install_hint(
    backend: str,
    command: Optional[CommandSpec] = None,
    *,
    mtp_hidden: bool = False,
) -> str:
    hint = _SERVER_CAPTURE_INSTALL[backend]
    if command is not None and _OMNI_SERVER_MODULE in command.argv:
        return (
            f"sglang-omni and {hint} (set capture_servers[].python_executable "
            "to the SGLang-Omni Python environment)"
        )
    if mtp_hidden:
        return f"{hint} and --enable-return-mtp-hidden-states support"
    return hint


def _module_available(name: str) -> bool:
    module, _, attribute = name.partition(":")
    try:
        if importlib.util.find_spec(module) is None:
            return False
        return not attribute or hasattr(importlib.import_module(module), attribute)
    except Exception:
        return False


def _missing_capture_modules(command: CommandSpec, modules: Sequence[str]) -> list[str]:
    """Entries of *modules* (``module`` or ``module:attribute``) that the
    capture server's interpreter cannot resolve."""
    if command.argv[0] == sys.executable and "PYTHONPATH" not in command.env:
        return [module for module in modules if not _module_available(module)]
    # Probe the server's environment without enabling its plugin.
    env = {
        name: value
        for name, value in {**os.environ, **command.env}.items()
        if value is not None
    }
    env.update(
        SPECFORGE_SPEC_CAPTURE="0",
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        MUSA_VISIBLE_DEVICES="",
    )
    env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
    env.pop("ASCEND_VISIBLE_DEVICES", None)
    probe = """import importlib, importlib.util, json, sys
missing = []
for name in sys.argv[1:]:
    module, _, attribute = name.partition(":")
    try:
        found = importlib.util.find_spec(module) is not None and (
            not attribute or hasattr(importlib.import_module(module), attribute)
        )
    except Exception:
        found = False
    if not found:
        missing.append(name)
print(json.dumps(missing))
"""
    try:
        result = subprocess.run(
            [
                command.argv[0],
                "-c",
                probe,
                (
                    "mooncake.engine"
                    if command.env.get("MOONCAKE_PROTOCOL") in ARENA_PROTOCOLS
                    else "mooncake.store"
                ),
                *modules,
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        return json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        detail = getattr(exc, "stderr", None) or str(exc)
        raise RuntimeError(
            f"Cannot inspect {command.label} Python {command.argv[0]!r}: {detail}. "
            "Check capture_servers[].python_executable and install its capture dependencies."
        ) from exc


def requested_server_capture(cfg: Config, env: Mapping[str, str]) -> str:
    """The requested capture backend: an explicit ``plugin`` in the
    deployment config, else ``DISAGG_SERVER_CAPTURE``, else ``auto``."""
    deployment = cfg.deployment.disaggregated
    configured = deployment.server_capture if deployment is not None else "auto"
    if configured != "auto":
        return configured
    requested = env.get("DISAGG_SERVER_CAPTURE") or "auto"
    if requested not in ("auto", *_SERVER_CAPTURE_REQUIREMENTS):
        raise ValueError(
            "DISAGG_SERVER_CAPTURE must be auto or plugin, " f"got {requested!r}"
        )
    return requested


def _detect_server_capture(
    services: Sequence[ServiceSpec],
    probe: Callable[[CommandSpec, Sequence[str]], list[str]],
    *,
    mtp_hidden: bool = False,
) -> tuple[str, Optional[str]]:
    """Resolve ``auto`` only when every capture server supports the plugin."""
    detected = False
    for service in services:
        command = service.command
        if not command.label.startswith("capture-server-"):
            continue
        requirements = _capture_requirements("plugin", command, mtp_hidden=mtp_hidden)
        try:
            missing = probe(command, requirements)
        except RuntimeError as exc:
            return "auto", str(exc)
        if missing:
            return "auto", (
                "deployment.disaggregated.server_capture=auto found no capture "
                f"backend for {command.label} using {command.argv[0]!r}; "
                f"install {_capture_install_hint('plugin', command, mtp_hidden=mtp_hidden)}; "
                f"missing {missing}"
            )
        detected = True
    if not detected:
        return "auto", "No capture servers were configured for plugin detection"
    return "plugin", None


def _managed_rdma_preflight(plan: LaunchPlan) -> None:
    """Refuse an RDMA stack that would fall back to TCP or fail to register."""
    if plan.managed_rdma_error is not None:
        raise RuntimeError(plan.managed_rdma_error)
    opt_out = "set managed_local.mooncake.protocol: tcp"
    for command in (*(service.command for service in plan.services), *plan.commands):
        if command.env.get("MOONCAKE_PROTOCOL") != "rdma":
            continue
        # Children start from this environment (see _spawn_command).
        child_env = {
            name: value
            for name, value in {**os.environ, **command.env}.items()
            if value is not None
        }
        devices = child_env.get("MOONCAKE_RDMA_DEVICES")
        check_rdma_environment(
            child_env,
            where=f"the {command.label} environment",
            opt_out=opt_out,
            devices=devices,
        )
        # Per-command port/GID overrides can invalidate the list selected when
        # building the plan. Recheck that same list in the child's final env.
        resolve_rdma_devices(
            devices,
            selected_by=f"the {command.label} environment selects RDMA",
            devices_setting=f"{command.label} MOONCAKE_RDMA_DEVICES",
            opt_out=opt_out,
            env=child_env,
        )
    required = plan.managed_rdma_memlock_bytes
    if required is None:
        return
    limit = memlock_shortfall(required)
    if limit is not None:
        raise RuntimeError(
            f"managed_local Mooncake RDMA registers up to {required} bytes "
            f"({required / (1 << 30):.1f} GiB) of host memory in one process "
            "(every host buffer once per selected HCA), but RLIMIT_MEMLOCK is "
            f"{limit} bytes and this process lacks CAP_IPC_LOCK; owned processes "
            "inherit both. Raise the limit before launching (ulimit -l unlimited; "
            "in a container --ulimit memlock=-1 or --cap-add IPC_LOCK), or, to "
            f"use TCP, {opt_out}."
        )


def _managed_nvlink_preflight(plan: LaunchPlan) -> None:
    """Refuse an NVLink stack whose environment overrides the arena transport."""
    for command in (*(service.command for service in plan.services), *plan.commands):
        protocol = command.env.get("MOONCAKE_PROTOCOL")
        if protocol not in ARENA_PROTOCOLS:
            continue
        child_env = {
            name: value
            for name, value in {**os.environ, **command.env}.items()
            if value is not None
        }
        validate_arena_transport_env(
            protocol,
            child_env,
            error_cls=RuntimeError,
            where=f"the {command.label} environment",
        )


def _managed_preflight(plan: LaunchPlan) -> None:
    if plan.managed_root is None:
        raise ValueError("managed supervisor plan is missing managed_root")
    if os.path.exists(plan.managed_root):
        raise ValueError(
            f"managed_local requires a fresh control_dir: {plan.managed_root}"
        )
    uses_store = any(service.command.label == "mooncake" for service in plan.services)
    if uses_store and shutil.which("mooncake_master") is None:
        raise RuntimeError("managed_local requires mooncake_master on PATH")
    required_mooncake_module = "mooncake.store" if uses_store else "mooncake.engine"
    try:
        mooncake_available = (
            importlib.util.find_spec(required_mooncake_module) is not None
        )
    except ModuleNotFoundError:
        mooncake_available = False
    if not mooncake_available:
        raise RuntimeError(
            f"managed_local requires the mooncake Python package ({required_mooncake_module})"
        )
    if plan.server_capture_error is not None:
        raise RuntimeError(plan.server_capture_error)
    # Planning already probed these interpreters when it resolved auto.
    capture_services = () if plan.server_capture_detected else plan.services
    for service in capture_services:
        if not service.command.label.startswith("capture-server-"):
            continue
        mtp_hidden = "--enable-return-mtp-hidden-states" in service.command.argv
        missing = _missing_capture_modules(
            service.command,
            _capture_requirements(
                plan.server_capture, service.command, mtp_hidden=mtp_hidden
            ),
        )
        if missing:
            raise RuntimeError(
                "managed_local requires "
                f"{_capture_install_hint(plan.server_capture, service.command, mtp_hidden=mtp_hidden)} "
                f"for {service.command.label} using {service.command.argv[0]!r}; "
                f"missing {missing}"
            )
    _managed_rdma_preflight(plan)
    _managed_nvlink_preflight(plan)

    for port in plan.managed_ports:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError as exc:
                raise RuntimeError(
                    f"managed_local port 127.0.0.1:{port} is unavailable: {exc}"
                ) from exc
    # Trainer dependencies otherwise fail only after every capture server has
    # warmed up.
    for check in plan.preflight_checks:
        check()


def _http_ready(readiness: ReadinessSpec, *, timeout_s: Optional[float] = None) -> bool:
    if timeout_s is None:
        timeout_s = readiness.probe_timeout_s
    try:
        with urllib_request.urlopen(readiness.url, timeout=timeout_s) as response:
            status = getattr(response, "status", 200)
            return readiness.kind == "mooncake" or 200 <= status < 300
    except urllib_error.HTTPError as exc:
        # Mooncake returns a 4xx missing-key response for this read-only probe.
        # A 5xx means the service is listening but not yet healthy.
        return readiness.kind == "mooncake" and 400 <= exc.code < 500
    except (OSError, urllib_error.URLError):
        return False


def _readiness_satisfied(
    readiness: ReadinessSpec, *, deadline: Optional[float] = None
) -> bool:
    started = time.monotonic()
    probe_deadline = started + readiness.probe_timeout_s
    if deadline is not None:
        probe_deadline = min(probe_deadline, deadline)
    timeout_s = probe_deadline - started
    if timeout_s <= 0 or not _http_ready(readiness, timeout_s=timeout_s):
        return False
    remaining = probe_deadline - time.monotonic()
    if remaining <= 0:
        return False
    if readiness.kind != "mooncake":
        return True
    assert readiness.tcp_host is not None and readiness.tcp_port is not None
    try:
        with socket.create_connection(
            (readiness.tcp_host, readiness.tcp_port), timeout=remaining
        ):
            return time.monotonic() < probe_deadline
    except OSError:
        return False


def _wait_for_service(
    service: ServiceSpec,
    process: subprocess.Popen,
    started: Sequence[tuple[ServiceSpec, subprocess.Popen]],
) -> None:
    deadline = time.monotonic() + service.readiness.timeout_s
    while time.monotonic() < deadline:
        for active_service, active_process in started:
            status = active_process.poll()
            if status is not None:
                raise RuntimeError(
                    f"managed service {active_service.command.label!r} exited "
                    f"with status {status}; see {active_service.log_path}"
                )
        if _readiness_satisfied(service.readiness, deadline=deadline):
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(0.25, remaining))
    if process.poll() is not None:
        raise RuntimeError(
            f"managed service {service.command.label!r} exited during startup; "
            f"see {service.log_path}"
        )
    raise TimeoutError(
        f"managed service {service.command.label!r} did not become ready after "
        f"{service.readiness.timeout_s:.1f}s; see {service.log_path}"
    )


def _spawn_command(
    command: CommandSpec,
    *,
    popen: Callable[..., subprocess.Popen],
    stdout=None,
    stderr=None,
) -> subprocess.Popen:
    child_env = os.environ.copy()
    for key, value in command.env.items():
        if value is None:
            child_env.pop(key, None)
        else:
            child_env[key] = value
    kwargs = {"env": child_env, "start_new_session": True}
    if stdout is not None:
        kwargs["stdout"] = stdout
    if stderr is not None:
        kwargs["stderr"] = stderr
    return popen(command.argv, **kwargs)


def _spawn_service(
    service: ServiceSpec,
    *,
    popen: Callable[..., subprocess.Popen],
) -> subprocess.Popen:
    with open(service.log_path, "x", encoding="utf-8") as log:
        return _spawn_command(
            service.command,
            popen=popen,
            stdout=log,
            stderr=subprocess.STDOUT,
        )


def _stop_services(
    started: Sequence[tuple[ServiceSpec, subprocess.Popen]], *, grace_s: float
) -> None:
    phases = sorted({service.phase for service, _ in started}, reverse=True)
    for phase in phases:
        processes = [process for service, process in started if service.phase == phase]
        running = []
        exited_group_leaders = []
        for process in processes:
            if process.poll() is None:
                running.append(process)
            else:
                # Readiness can fail because the service leader already died
                # while its capture/Mooncake descendants remain in the detached
                # session. Preserve that just-observed PID as a group-cleanup
                # target instead of silently skipping the entire process tree.
                exited_group_leaders.append(process)
        _terminate_processes(
            running,
            grace_s=grace_s,
            exited_group_leaders=exited_group_leaders,
        )


def _normalized_status(status: int, *, unexpected_clean: bool = False) -> int:
    if status < 0:
        return 128 - status
    if status == 0 and unexpected_clean:
        return 1
    return status


def run_commands(
    plan: LaunchPlan,
    *,
    popen: Callable[..., subprocess.Popen] = subprocess.Popen,
    managed_preflight: Optional[Callable[[LaunchPlan], None]] = None,
    readiness_waiter: Optional[
        Callable[
            [
                ServiceSpec,
                subprocess.Popen,
                Sequence[tuple[ServiceSpec, subprocess.Popen]],
            ],
            None,
        ]
    ] = None,
) -> int:
    """Execute workers and, when requested, their local capture services."""
    if plan.kind == "worker":
        raise ValueError("worker plans execute inside specforge.cli")
    processes: list[subprocess.Popen] = []
    services: list[tuple[ServiceSpec, subprocess.Popen]] = []
    previous_handlers = {}
    managed_preflight = managed_preflight or _managed_preflight
    readiness_waiter = readiness_waiter or _wait_for_service

    def forward_signal(signum, _frame):
        # The first signal starts orderly process-group teardown. Ignore later
        # INT/TERM/HUP deliveries until the finally block restores the caller's
        # handlers; otherwise a second Ctrl-C can interrupt cleanup and orphan
        # detached capture-server grandchildren.
        for installed in previous_handlers:
            signal.signal(installed, signal.SIG_IGN)
        raise _ForwardedSignal(signum)

    try:
        managed_signals = [signal.SIGINT, signal.SIGTERM]
        if hasattr(signal, "SIGHUP"):
            managed_signals.append(signal.SIGHUP)
        for signum in managed_signals:
            try:
                previous_handlers[signum] = signal.signal(signum, forward_signal)
            except ValueError:
                # Unit tests or embedding applications may call from a non-main thread.
                for installed, handler in previous_handlers.items():
                    signal.signal(installed, handler)
                previous_handlers.clear()
                break
        if plan.kind == "managed_supervisor":
            managed_preflight(plan)
            assert plan.managed_root is not None
            Path(plan.managed_root, "logs").mkdir(parents=True, exist_ok=False)
            phases = sorted({service.phase for service in plan.services})
            for phase in phases:
                current_phase = [
                    service for service in plan.services if service.phase == phase
                ]
                for service in current_phase:
                    services.append((service, _spawn_service(service, popen=popen)))
                for service, process in services[-len(current_phase) :]:
                    readiness_waiter(service, process, tuple(services))
        elif plan.kind == "supervisor":
            # Otherwise a trainer dependency fails only in the consumer, after
            # the producer has started its work.
            for check in plan.preflight_checks:
                check()
        for command in plan.commands:
            processes.append(_spawn_command(command, popen=popen))
        remaining = set(range(len(processes)))
        first_failure = 0
        while remaining:
            for index in tuple(remaining):
                status = processes[index].poll()
                if status is None:
                    continue
                remaining.remove(index)
                if status != 0 and first_failure == 0:
                    first_failure = _normalized_status(status)
                    _terminate_processes(
                        [processes[item] for item in remaining],
                        grace_s=plan.shutdown_grace_s,
                        exited_group_leaders=(processes[index],),
                    )
                    remaining.clear()
                    break
            if plan.kind == "managed_supervisor" and remaining and not first_failure:
                for service, process in services:
                    status = process.poll()
                    if status is None:
                        continue
                    first_failure = _normalized_status(status, unexpected_clean=True)
                    _terminate_processes(
                        [processes[item] for item in remaining],
                        grace_s=plan.shutdown_grace_s,
                        exited_group_leaders=(process,),
                    )
                    remaining.clear()
                    break
            if remaining:
                time.sleep(0.05)
        if plan.kind == "managed_supervisor":
            _stop_services(services, grace_s=plan.shutdown_grace_s)
            services.clear()
        return first_failure
    except _ForwardedSignal as received:
        _terminate_processes(processes, grace_s=plan.shutdown_grace_s)
        _stop_services(services, grace_s=plan.shutdown_grace_s)
        services.clear()
        return 128 + received.signum
    except BaseException:
        _terminate_processes(processes, grace_s=plan.shutdown_grace_s)
        _stop_services(services, grace_s=plan.shutdown_grace_s)
        services.clear()
        raise
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


__all__ = [
    "CommandSpec",
    "LaunchPlan",
    "LaunchRole",
    "ReadinessSpec",
    "ServiceSpec",
    "build_launch_plan",
    "run_commands",
]
