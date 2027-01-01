# coding=utf-8
"""Dependency-light contracts for the YAML-driven unified launcher."""

from __future__ import annotations

import functools
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError

import torch
from pydantic import ValidationError

from specforge.cli import _config_for_role, main
from specforge.config import Config, apply_overrides
from specforge.config.draft.codec import encode_config
from specforge.launch_plan import (
    _SERVER_CAPTURE_REQUIREMENTS,
    CommandSpec,
    LaunchPlan,
    ReadinessSpec,
    ServiceSpec,
    _http_ready,
    _managed_nvlink_preflight,
    _managed_preflight,
    _managed_rdma_preflight,
    _spawn_command,
)
from specforge.launch_plan import build_launch_plan as _build_launch_plan
from specforge.launch_plan import run_commands
from specforge.runtime.data_plane import mooncake_rdma
from specforge.training.capture_contract import ServerCaptureContract
from tests.test_algorithms.fixtures import builtin_algorithm_registry
from tests.test_config.draft_fixtures import draft_config
from tests.test_runtime.test_mooncake_rdma import FakeHost
from tests.utils import wait_for_processes_to_stop

ALGORITHM = builtin_algorithm_registry().resolve("dflash")


FAKE_RDMA_DEVICES = "mlx5_0,mlx5_1"


def _fake_rdma_devices(requested, *, defaulted, env):
    """Stand in for the sysfs HCA probe so plan tests never read this host."""
    return requested or FAKE_RDMA_DEVICES


def _unexpected_rdma_devices(requested, *, defaulted, env):
    raise AssertionError("this plan must not resolve RDMA devices")


def _installed_capture(*backends):
    """Stand in for the capture-interpreter probe: only *backends* resolve."""
    provided = {
        name for backend in backends for name in _SERVER_CAPTURE_REQUIREMENTS[backend]
    }

    def probe(command, modules):
        return [name for name in modules if name not in provided]

    return probe


def _unexpected_capture_probe(command, modules):
    raise AssertionError("this plan must not probe the capture interpreter")


def build_launch_plan(cfg, **kwargs):
    """Build every test plan with one already-resolved registration.

    Capture interpreters default to SGLang with the plugin, so server_capture=auto
    resolves to the plugin as it does for existing deployments.
    """
    kwargs.setdefault("rdma_device_resolver", _fake_rdma_devices)
    kwargs.setdefault("capture_module_probe", _installed_capture("plugin"))
    return _build_launch_plan(cfg, algorithm=ALGORITHM, **kwargs)


def _managed_raw(control_dir="/fresh/managed-transport", **mooncake):
    raw = _managed_config(control_dir).model_dump()
    raw["deployment"]["disaggregated"]["managed_local"]["mooncake"].update(mooncake)
    return raw


def _build_managed(raw, **kwargs):
    with mock.patch(
        "specforge.training.capture_contract.resolve_server_capture_contract",
        return_value=CAPTURE_CONTRACT,
    ):
        return build_launch_plan(
            Config.model_validate(raw), config_path="run.yaml", env={}, **kwargs
        )


def _mooncake_clients(plan):
    """Every owned command that opens a Mooncake transfer client."""
    return (
        *(
            service.command
            for service in plan.services
            if service.command.label != "mooncake"
        ),
        *plan.commands,
    )


def _config(*, mode="local_colocated", nproc=1, nnodes=1):
    raw = {
        "model": {"target_model_path": "target"},
        "draft": encode_config(draft_config()),
        "data": (
            {"prompts_path": "prompts.jsonl"}
            if mode == "disaggregated"
            else {"hidden_states_path": "features"}
        ),
        "training": {"max_steps": 1},
        "deployment": {
            "mode": mode,
            "trainer": {
                "nnodes": nnodes,
                "nproc_per_node": nproc,
                **({"master_addr": "trainer-0"} if nnodes > 1 else {}),
            },
        },
    }
    if mode == "disaggregated":
        raw["deployment"]["disaggregated"] = {
            "control_dir": "/shared/attempt-1",
            "backend": "mooncake",
            "server_urls": ["http://capture:30000"],
            **({"consumer_state_dir": "/local/attempt-1"} if nnodes > 1 else {}),
        }
    return Config.model_validate(raw)


def _offline_disaggregated_config(*, backend="mooncake", producer_segment_size=None):
    raw = _config(mode="disaggregated").model_dump()
    raw["data"] = {"hidden_states_path": "features"}
    raw["deployment"]["disaggregated"]["backend"] = backend
    raw["deployment"]["disaggregated"]["server_urls"] = []
    if backend == "shared_dir":
        raw["deployment"]["disaggregated"]["store_root"] = "/shared/features"
    if producer_segment_size is not None:
        raw["deployment"]["disaggregated"][
            "producer_segment_size"
        ] = producer_segment_size
    return Config.model_validate(raw)


def _managed_config(control_dir, *, nproc=2, servers=None):
    raw = _config(mode="disaggregated", nproc=nproc).model_dump()
    raw["deployment"]["disaggregated"]["server_urls"] = []
    raw["deployment"]["disaggregated"]["managed_local"] = {
        "trainer_cuda_visible_devices": [str(i + 4) for i in range(nproc)],
        "mooncake": {
            "rpc_port": 35551,
            "metadata_port": 35880,
            "metrics_port": 35903,
            "global_segment_size_bytes": 4096,
            "local_buffer_size_bytes": 1024,
        },
        "capture_servers": servers
        or [
            {
                "port": 30000,
                "cuda_visible_devices": ["0", "1"],
                "tp_size": 2,
            }
        ],
    }
    raw["deployment"]["disaggregated"]["control_dir"] = control_dir
    return Config.model_validate(raw)


CAPTURE_CONTRACT = ServerCaptureContract(
    method="dflash",
    aux_layer_ids=(1, 9, 17, 25, 33),
    target_hidden_size=4096,
    target_vocab_size=151936,
    draft_vocab_size=151936,
)


def _managed_plan(root):
    log_dir = os.path.join(root, "logs")
    return LaunchPlan(
        "managed_supervisor",
        "both",
        commands=(
            CommandSpec("producer", ("producer",)),
            CommandSpec("consumer", ("consumer",)),
        ),
        services=(
            ServiceSpec(
                CommandSpec("mooncake", ("mooncake",)),
                ReadinessSpec(
                    "mooncake",
                    "http://127.0.0.1:35880/metadata?key=health",
                    1,
                    tcp_host="127.0.0.1",
                    tcp_port=35551,
                ),
                os.path.join(log_dir, "mooncake.log"),
                0,
            ),
            ServiceSpec(
                CommandSpec(
                    "capture-server-0", (sys.executable, "-m", "sglang.launch_server")
                ),
                ReadinessSpec("http", "http://127.0.0.1:30000/health", 1),
                os.path.join(log_dir, "capture.log"),
                1,
            ),
        ),
        managed_root=root,
        managed_ports=(35551, 35880, 35903, 30000),
        shutdown_grace_s=0.01,
    )


MOONCAKE_ENV = {
    "MOONCAKE_METADATA_SERVER": "http://metadata:8080/metadata",
    "MOONCAKE_MASTER_SERVER_ADDR": "master:50051",
}


class _FakeProcess:
    _next_pid = 41000

    def __init__(self, poll_results, *, label=None, events=None):
        self.poll_results = list(poll_results)
        self.status = None
        self.terminated = False
        self.killed = False
        self.label = label
        self.events = events
        self.pid = self._next_pid
        type(self)._next_pid += 1

    def poll(self):
        if self.status is not None:
            return self.status
        if not self.poll_results:
            return None
        result = self.poll_results.pop(0)
        if isinstance(result, BaseException):
            raise result
        if result is not None:
            self.status = result
        return result

    def terminate(self):
        self.terminated = True
        self.status = -15
        if self.events is not None:
            self.events.append(f"terminate:{self.label}")

    def kill(self):
        self.killed = True
        self.status = -9
        if self.events is not None:
            self.events.append(f"kill:{self.label}")

    def wait(self, timeout=None):
        return self.status


class LaunchPlanTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            mock.patch(
                "specforge.training.model_loading.training_target_config",
                return_value=None,
            )
        )

    def test_online_producer_plan_checks_dispatch_watermarks(self):
        for policy in ("round_robin", "cost_balanced"):
            with self.subTest(policy=policy):
                raw = _config(mode="disaggregated", nproc=7).model_dump()
                raw["training"]["accumulation_steps"] = 5
                raw["runtime"].update(
                    consumer_dispatch=policy,
                    in_flight_high_watermark=48,
                    in_flight_low_watermark=32,
                )
                cfg = Config.model_validate(raw)
                with self.assertRaisesRegex(ValueError, "low watermark 32.*35 samples"):
                    build_launch_plan(cfg, config_path="run.yaml", env=MOONCAKE_ENV)
                build_launch_plan(
                    cfg,
                    config_path="run.yaml",
                    env={**MOONCAKE_ENV, "DISAGG_IN_FLIGHT_LOW_WATERMARK": "35"},
                )
                build_launch_plan(
                    cfg,
                    config_path="run.yaml",
                    env=MOONCAKE_ENV,
                    requested_role="consumer",
                )

    def test_cuda_receive_buffers_validate_effective_external_protocol(self):
        for configured, override, valid in (
            ("tcp", "rdma", True),
            ("rdma", "tcp", False),
            ("rdma", None, True),
            (None, "rdma", True),
            (None, None, False),
            ("tcp", None, False),
        ):
            with self.subTest(configured=configured, override=override):
                raw = _config(mode="disaggregated").model_dump()
                raw["deployment"]["disaggregated"].update(
                    receive_buffers="cuda", mooncake_protocol=configured
                )
                cfg = Config.model_validate(raw)
                env = {
                    "MOONCAKE_METADATA_SERVER": "http://metadata:8080",
                    "MOONCAKE_MASTER_SERVER_ADDR": "master:50051",
                }
                if override is not None:
                    env["MOONCAKE_PROTOCOL"] = override
                if valid:
                    plan = build_launch_plan(cfg, config_path="run.yaml", env=env)
                    for command in plan.commands:
                        self.assertEqual(command.env["MOONCAKE_PROTOCOL"], "rdma")
                else:
                    with self.assertRaisesRegex(
                        ValueError, "effective MOONCAKE_PROTOCOL"
                    ):
                        build_launch_plan(cfg, config_path="run.yaml", env=env)

    def test_launch_plan_validates_exported_receive_buffers_and_sp_protocol(
        self,
    ):
        # Ambient DISAGG_RECEIVE_BUFFERS must not mask configured receive_buffers=cuda
        # because _disaggregated_env exports deployment.receive_buffers authoritatively.
        cuda_raw = _config(mode="disaggregated").model_dump()
        cuda_raw["deployment"]["disaggregated"].update(
            {"receive_buffers": "cuda", "mooncake_protocol": "rdma"}
        )
        cuda_cfg = Config.model_validate(cuda_raw)
        ambient_tcp_env = {
            "MOONCAKE_METADATA_SERVER": "http://metadata:8080",
            "MOONCAKE_MASTER_SERVER_ADDR": "master:50051",
            "MOONCAKE_PROTOCOL": "tcp",
            "DISAGG_RECEIVE_BUFFERS": "pinned",
        }
        with self.assertRaisesRegex(ValueError, "effective MOONCAKE_PROTOCOL"):
            build_launch_plan(cuda_cfg, config_path="run.yaml", env=ambient_tcp_env)

        ambient_rdma_env = {
            **ambient_tcp_env,
            "MOONCAKE_PROTOCOL": "rdma",
        }
        cuda_plan = build_launch_plan(
            cuda_cfg, config_path="run.yaml", env=ambient_rdma_env
        )
        for command in cuda_plan.commands:
            self.assertEqual(command.env["DISAGG_RECEIVE_BUFFERS"], "cuda")

        raw = _config(mode="disaggregated").model_dump()
        raw["draft"] = "specforge/config/draft/presets/qwen3-8b-dspark.yaml"
        raw["training"].update(
            {
                "batch_size": 1,
                "attention_backend": "usp",
                "sp_ulysses_size": 2,
                "sp_ring_size": 1,
            }
        )
        raw["deployment"]["trainer"]["nproc_per_node"] = 2
        raw["deployment"]["disaggregated"].update(
            {"receive_buffers": "pinned", "mooncake_protocol": None}
        )
        cfg = Config.model_validate(raw)
        for arena_proto in ("nvlink", "nvlink_intra"):
            nvlink_env = {
                "MOONCAKE_METADATA_SERVER": "http://metadata:8080",
                "MOONCAKE_MASTER_SERVER_ADDR": "master:50051",
                "MOONCAKE_PROTOCOL": arena_proto,
            }
            with self.assertRaisesRegex(
                ValueError, f"MOONCAKE_PROTOCOL={arena_proto}.*receive_buffers=cuda"
            ):
                build_launch_plan(cfg, config_path="run.yaml", env=nvlink_env)

        bad_producer = raw.copy()
        bad_producer["training"] = {
            **raw["training"],
            "role": "producer",
            "max_steps": 10,
            "sp_ulysses_size": 4,
        }
        bad_producer["deployment"] = {
            **raw["deployment"],
            "trainer": {"nnodes": 1, "nproc_per_node": 2},
        }
        bad_cfg = Config.model_validate(bad_producer)
        valid_env = {
            "MOONCAKE_METADATA_SERVER": "http://metadata:8080",
            "MOONCAKE_MASTER_SERVER_ADDR": "master:50051",
        }
        with self.assertRaisesRegex(ValueError, "divisible by draft sequence parallel"):
            build_launch_plan(bad_cfg, config_path="run.yaml", env=valid_env)

    def test_managed_cuda_protocol_is_authoritative(self):
        raw = _managed_config("/shared/attempt-cuda").model_dump()
        deployment = raw["deployment"]["disaggregated"]
        deployment["receive_buffers"] = "cuda"
        deployment["managed_local"]["mooncake"]["protocol"] = "tcp"
        with self.assertRaisesRegex(ValidationError, "RDMA"):
            Config.model_validate(raw)
        deployment["managed_local"]["mooncake"]["protocol"] = "rdma"
        with mock.patch(
            "specforge.training.capture_contract.resolve_server_capture_contract",
            return_value=CAPTURE_CONTRACT,
        ):
            plan = build_launch_plan(
                Config.model_validate(raw),
                config_path="run.yaml",
                env={"MOONCAKE_PROTOCOL": "tcp"},
            )
        for command in plan.commands:
            self.assertEqual(command.env["MOONCAKE_PROTOCOL"], "rdma")

    def test_managed_nvlink_needs_device_receives_and_bounded_arenas(self):
        raw = _managed_config("/shared/attempt-nvlink").model_dump()
        deployment = raw["deployment"]["disaggregated"]
        mooncake = deployment["managed_local"]["mooncake"]
        mooncake["protocol"] = "nvlink"
        with self.assertRaisesRegex(ValidationError, "arena_bytes is required"):
            Config.model_validate(raw)
        mooncake["arena_bytes"] = 8192
        with self.assertRaisesRegex(ValidationError, "receive_buffers=cuda"):
            Config.model_validate(raw)
        deployment["receive_buffers"] = "cuda"
        deployment["managed_local"]["capture_servers"][0]["gpu_put"] = False
        with self.assertRaisesRegex(ValidationError, "gpu_put cannot be false"):
            Config.model_validate(raw)
        deployment["managed_local"]["capture_servers"][0]["gpu_put"] = None
        for watermark in (None, 8193):
            raw["runtime"]["resident_high_watermark_bytes"] = watermark
            with self.assertRaisesRegex(ValidationError, "8192 bytes of"):
                Config.model_validate(raw)
        raw["runtime"]["resident_high_watermark_bytes"] = 8192
        with mock.patch(
            "specforge.training.capture_contract.resolve_server_capture_contract",
            return_value=CAPTURE_CONTRACT,
        ):
            plan = build_launch_plan(
                Config.model_validate(raw), config_path="run.yaml", env={}
            )
        server = next(s for s in plan.services if s.command.label == "capture-server-0")
        self.assertEqual(server.command.env["SGLANG_SPEC_CAPTURE_ARENA_BYTES"], "8192")
        for env in [command.env for command in plan.commands] + [server.command.env]:
            self.assertEqual(env["MOONCAKE_PROTOCOL"], "nvlink")
            self.assertEqual(env["MC_FORCE_MNNVL"], "1")

    def test_arena_size_only_applies_to_nvlink(self):
        raw = _managed_config("/shared/attempt-rdma").model_dump()
        raw["deployment"]["disaggregated"]["managed_local"]["mooncake"].update(
            protocol="rdma", arena_bytes=8192
        )
        with self.assertRaisesRegex(ValidationError, "applies only to them"):
            Config.model_validate(raw)

    def test_external_nvlink_needs_a_watermark_but_no_store_endpoints(self):
        raw = _config(mode="disaggregated").model_dump()
        raw["deployment"]["disaggregated"].update(
            receive_buffers="cuda", mooncake_protocol="nvlink"
        )
        with self.assertRaisesRegex(ValueError, "resident_high_watermark_bytes"):
            build_launch_plan(
                Config.model_validate(raw), config_path="run.yaml", env={}
            )
        raw["runtime"]["resident_high_watermark_bytes"] = 1 << 30
        plan = build_launch_plan(
            Config.model_validate(raw), config_path="run.yaml", env={}
        )
        for command in plan.commands:
            self.assertEqual(command.env["MOONCAKE_PROTOCOL"], "nvlink")
            self.assertEqual(command.env["MC_FORCE_MNNVL"], "1")

    def test_managed_intra_node_nvlink_selects_cuda_ipc(self):
        raw = _managed_raw(protocol="nvlink_intra", arena_bytes=8192)
        raw["deployment"]["disaggregated"]["receive_buffers"] = "cuda"
        raw["runtime"]["resident_high_watermark_bytes"] = 8192
        plan = _build_managed(raw)
        self.assertEqual([s.command.label for s in plan.services], ["capture-server-0"])
        self.assertEqual(plan.managed_ports, (30000,))
        for command in _mooncake_clients(plan):
            self.assertEqual(command.env["MOONCAKE_PROTOCOL"], "nvlink_intra")
            self.assertEqual(command.env["MC_INTRANODE_NVLINK"], "1")
            self.assertNotIn("MC_FORCE_MNNVL", command.env)
            self.assertNotIn("MOONCAKE_MASTER_SERVER_ADDR", command.env)
            self.assertNotIn("MOONCAKE_METADATA_SERVER", command.env)
        self.assertEqual(
            plan.services[0].command.env["SGLANG_SPEC_CAPTURE_ARENA_BYTES"], "8192"
        )

    def test_external_intra_node_nvlink_requires_single_node_online_training(self):
        for nnodes in (1, 2):
            with self.subTest(nnodes=nnodes):
                raw = _config(mode="disaggregated", nnodes=nnodes).model_dump()
                raw["deployment"]["disaggregated"].update(
                    receive_buffers="cuda", mooncake_protocol="nvlink_intra"
                )
                raw["runtime"]["resident_high_watermark_bytes"] = 8192
                cfg = Config.model_validate(raw)
                if nnodes == 2:
                    with self.assertRaisesRegex(ValueError, "same node"):
                        build_launch_plan(
                            cfg,
                            config_path="run.yaml",
                            requested_role="producer",
                            env={},
                        )
                    continue
                plan = build_launch_plan(cfg, config_path="run.yaml", env={})
                for command in plan.commands:
                    self.assertEqual(command.env["MC_INTRANODE_NVLINK"], "1")
                    self.assertNotIn("MOONCAKE_MASTER_SERVER_ADDR", command.env)
                for bad_env in (
                    {"MC_FORCE_TCP": "0"},
                    {"MC_FORCE_MNNVL": "1"},
                ):
                    with self.assertRaisesRegex(
                        ValueError, "MOONCAKE_PROTOCOL=nvlink_intra"
                    ):
                        build_launch_plan(cfg, config_path="run.yaml", env=bad_env)
                with self.assertRaisesRegex(
                    ValueError, "unsupported MOONCAKE_PROTOCOL"
                ):
                    build_launch_plan(
                        cfg,
                        config_path="run.yaml",
                        env={"MOONCAKE_PROTOCOL": "nvlink-intra"},
                    )

    def test_managed_nvlink_preflight_rejects_conflicting_transport_flags(self):
        for protocol, conflict in (
            ("nvlink", "MC_INTRANODE_NVLINK"),
            ("nvlink_intra", "MC_FORCE_MNNVL"),
        ):
            raw = _managed_raw(protocol=protocol, arena_bytes=8192)
            raw["deployment"]["disaggregated"]["receive_buffers"] = "cuda"
            raw["runtime"]["resident_high_watermark_bytes"] = 8192
            plan = _build_managed(raw)
            with self.subTest(protocol=protocol):
                with mock.patch.dict(os.environ, {}, clear=True):
                    _managed_nvlink_preflight(plan)
                for bad_var in ("MC_FORCE_TCP", conflict):
                    with mock.patch.dict(os.environ, {bad_var: "0"}, clear=True):
                        with self.assertRaisesRegex(RuntimeError, bad_var):
                            _managed_nvlink_preflight(plan)

    def test_managed_protocol_defaults_to_rdma_on_resolved_devices(self):
        calls = []

        def resolver(requested, *, defaulted, env):
            calls.append((requested, defaulted, env))
            return "mlx5_2,mlx5_3"

        raw = _managed_raw()
        managed = Config.model_validate(raw).deployment.disaggregated.managed_local
        self.assertIsNone(managed.mooncake.protocol)
        plan = _build_managed(raw, rdma_device_resolver=resolver)

        # The probe sees the environment the owned processes inherit.
        self.assertEqual(calls, [(None, True, {})])
        self.assertNotIn("MOONCAKE_PROTOCOL", plan.services[0].command.env)
        for command in _mooncake_clients(plan):
            with self.subTest(command=command.label):
                self.assertEqual(command.env["MOONCAKE_PROTOCOL"], "rdma")
                self.assertEqual(command.env["MOONCAKE_RDMA_DEVICES"], "mlx5_2,mlx5_3")
        # Two HCAs register the largest client: the trainer's 256 MiB client
        # buffer plus its 8 GiB pinned receive pool.
        self.assertEqual(plan.managed_rdma_memlock_bytes, 2 * ((256 << 20) + (8 << 30)))
        rendered = json.loads(plan.render())
        self.assertEqual(
            rendered["services"][1]["command"]["env"]["MOONCAKE_RDMA_DEVICES"],
            "mlx5_2,mlx5_3",
        )
        self.assertEqual(
            rendered["managed_rdma_memlock_bytes"], plan.managed_rdma_memlock_bytes
        )

        calls.clear()
        plan = _build_managed(
            _managed_raw(protocol="rdma", rdma_devices="mlx5_4"),
            rdma_device_resolver=lambda requested, *, defaulted, env: (
                calls.append((requested, defaulted, env)) or requested
            ),
        )
        self.assertEqual(calls, [("mlx5_4", False, {})])
        for command in _mooncake_clients(plan):
            self.assertEqual(command.env["MOONCAKE_RDMA_DEVICES"], "mlx5_4")

    def _build_on_host_without_hcas(self, raw):
        with tempfile.TemporaryDirectory() as root:
            # The default resolver probes sysfs; point it at an empty host.
            with (
                mock.patch(
                    "specforge.launch_plan.resolve_rdma_devices",
                    side_effect=functools.partial(
                        mooncake_rdma.resolve_rdma_devices, root=root
                    ),
                ),
                mock.patch(
                    "specforge.training.capture_contract."
                    "resolve_server_capture_contract",
                    return_value=CAPTURE_CONTRACT,
                ),
            ):
                return _build_launch_plan(
                    Config.model_validate(raw),
                    algorithm=ALGORITHM,
                    config_path="run.yaml",
                    env={},
                    capture_module_probe=_installed_capture("plugin"),
                )

    def test_managed_rdma_without_usable_devices_names_the_opt_out(self):
        # The plan still renders off the training node (--plan on a laptop).
        plan = self._build_on_host_without_hcas(_managed_raw())
        message = plan.managed_rdma_error
        self.assertIn(
            "managed_local.mooncake.protocol defaulted to rdma and "
            "managed_local.mooncake.rdma_devices is unset, but no usable RDMA "
            "device was found on this host:",
            message,
        )
        self.assertIn("To use TCP, set managed_local.mooncake.protocol: tcp.", message)
        self.assertIn("--device /dev/infiniband", message)
        for command in _mooncake_clients(plan):
            self.assertEqual(command.env["MOONCAKE_PROTOCOL"], "rdma")
            self.assertNotIn("MOONCAKE_RDMA_DEVICES", command.env)
        self.assertIsNone(plan.managed_rdma_memlock_bytes)
        self.assertEqual(json.loads(plan.render())["managed_rdma_error"], message)
        # Launching it fails before anything starts.
        with self.assertRaises(RuntimeError) as raised:
            _managed_rdma_preflight(plan)
        self.assertEqual(str(raised.exception), message)

        # A listed device that does not resolve renders as configured.
        plan = self._build_on_host_without_hcas(
            _managed_raw(protocol="rdma", rdma_devices="mlx5_0,mlx5_1")
        )
        self.assertIn(
            "managed_local.mooncake.rdma_devices lists RDMA devices that Mooncake "
            "cannot use",
            plan.managed_rdma_error,
        )
        for command in _mooncake_clients(plan):
            self.assertEqual(command.env["MOONCAKE_RDMA_DEVICES"], "mlx5_0,mlx5_1")
        self.assertIsNone(
            json.loads(_build_managed(_managed_raw()).render())["managed_rdma_error"]
        )

    def test_managed_explicit_tcp_is_unchanged(self):
        plan = _build_managed(
            _managed_raw(protocol="tcp", rdma_devices="mlx5_0"),
            rdma_device_resolver=_unexpected_rdma_devices,
        )
        for command in _mooncake_clients(plan):
            self.assertEqual(command.env["MOONCAKE_PROTOCOL"], "tcp")
            self.assertEqual(command.env["MOONCAKE_RDMA_DEVICES"], "mlx5_0")
            self.assertNotIn("MC_FORCE_TCP", command.env)
            self.assertNotIn("SGLANG_SPEC_CAPTURE_GPU_PUT", command.env)
        self.assertIsNone(plan.managed_rdma_memlock_bytes)
        self.assertIsNone(json.loads(plan.render())["managed_rdma_memlock_bytes"])

    def test_managed_ascend_default_keeps_tcp(self):
        ascend = mock.patch(
            "specforge.launch_plan._device_visibility_env_var",
            return_value="ASCEND_RT_VISIBLE_DEVICES",
        )
        with ascend:
            plan = _build_managed(
                _managed_raw(), rdma_device_resolver=_unexpected_rdma_devices
            )
        for command in _mooncake_clients(plan):
            self.assertEqual(command.env["MOONCAKE_PROTOCOL"], "tcp")
            self.assertEqual(command.env["MC_FORCE_TCP"], "1")
            self.assertNotIn("MOONCAKE_RDMA_DEVICES", command.env)
            self.assertNotIn("SGLANG_SPEC_CAPTURE_GPU_PUT", command.env)
        self.assertIsNone(plan.managed_rdma_memlock_bytes)

        with ascend:
            rdma_plan = _build_managed(_managed_raw(protocol="rdma"))
        for command in _mooncake_clients(rdma_plan):
            self.assertEqual(command.env["MOONCAKE_PROTOCOL"], "rdma")
            self.assertNotIn("MC_FORCE_TCP", command.env)

        gpu_put = _managed_raw()
        managed = gpu_put["deployment"]["disaggregated"]["managed_local"]
        managed["capture_servers"][0]["gpu_put"] = True
        cuda = _managed_raw()
        cuda["deployment"]["disaggregated"]["receive_buffers"] = "cuda"
        for name, raw, message in (
            ("gpu_put", gpu_put, "gpu_put needs Mooncake RDMA"),
            ("cuda", cuda, "receive_buffers=cuda needs Mooncake RDMA"),
        ):
            with self.subTest(feature=name), ascend:
                with self.assertRaisesRegex(
                    ValueError, rf"{message}, but .*defaulted to tcp on this Ascend"
                ):
                    _build_managed(raw, rdma_device_resolver=_unexpected_rdma_devices)

    def test_managed_rdma_features_are_checked_after_resolution(self):
        raw = _managed_raw()
        deployment = raw["deployment"]["disaggregated"]
        deployment["receive_buffers"] = "cuda"
        deployment["managed_local"]["capture_servers"][0]["gpu_put"] = True
        # An unset protocol passes the schema and resolves to rdma here.
        plan = _build_managed(raw)
        self.assertEqual(
            plan.services[1].command.env["SGLANG_SPEC_CAPTURE_GPU_PUT"], "1"
        )
        consumer = plan.commands[1]
        self.assertEqual(consumer.env["DISAGG_RECEIVE_BUFFERS"], "cuda")
        self.assertEqual(consumer.env["MOONCAKE_PROTOCOL"], "rdma")
        # cuda receive pools live in device memory.
        self.assertEqual(plan.managed_rdma_memlock_bytes, 2 * (256 << 20))

    def test_managed_gpu_publication_needs_an_explicit_rdma_protocol(self):
        servers = [
            {"port": 30000, "cuda_visible_devices": ["0"], "tp_size": 1},
            {"port": 30001, "cuda_visible_devices": ["1"], "tp_size": 1},
            {
                "port": 30002,
                "cuda_visible_devices": ["2"],
                "tp_size": 1,
                "gpu_put": True,
            },
        ]
        servers[1]["gpu_put"] = False
        # GPU publication also needs GPUDirect RDMA, which nothing checks before
        # the first capture, so only an explicit rdma turns it on by itself (the
        # sink's default when SGLANG_SPEC_CAPTURE_GPU_PUT is unset).
        for mooncake, unset in (({}, "0"), ({"protocol": "rdma"}, None)):
            with self.subTest(mooncake=mooncake):
                raw = _managed_raw(**mooncake)
                managed = raw["deployment"]["disaggregated"]["managed_local"]
                managed["capture_servers"] = servers
                plan = _build_managed(raw)
                self.assertEqual(
                    [
                        service.command.env.get("SGLANG_SPEC_CAPTURE_GPU_PUT")
                        for service in plan.services
                    ],
                    [None, unset, "0", "1"],
                )

    def test_disaggregated_receives_default_to_pinned_and_allow_override(self):
        for requested, expected in ((None, "pinned"), ("pageable", "pageable")):
            with self.subTest(requested=requested):
                cfg = _config(mode="disaggregated")
                if requested is not None:
                    cfg = apply_overrides(
                        cfg, [f"deployment.disaggregated.receive_buffers={requested}"]
                    )
                plan = build_launch_plan(cfg, config_path="run.yaml", env=MOONCAKE_ENV)
                for command in plan.commands:
                    self.assertEqual(command.env["DISAGG_RECEIVE_BUFFERS"], expected)

    def test_local_multi_rank_self_launches_torchrun(self):
        plan = build_launch_plan(
            _config(nproc=4),
            config_path="run.yaml",
            worker_prefix=("specforge",),
            torchrun_prefix=("torchrun",),
            env={},
        )
        self.assertEqual(plan.kind, "command")
        self.assertEqual(
            plan.commands[0].argv,
            (
                "torchrun",
                "--standalone",
                "--nproc_per_node",
                "4",
                "specforge",
                "train",
                "--config",
                "run.yaml",
                "--role",
                "all",
            ),
        )

    def test_production_command_uses_python_module_entrypoints(self):
        plan = build_launch_plan(
            _config(nproc=2),
            config_path="run.yaml",
            overrides=("training.batch_size=2",),
            env={},
        )
        self.assertEqual(
            plan.commands[0].argv,
            (
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node",
                "2",
                "--module",
                "specforge.cli",
                "train",
                "--config",
                "run.yaml",
                "--role",
                "all",
                "training.batch_size=2",
            ),
        )
        self.assertEqual(plan.commands[0].argv.count("training.batch_size=2"), 1)

    def test_existing_torchrun_becomes_a_worker_without_nested_launch(self):
        distributed = {
            "RANK": "1",
            "WORLD_SIZE": "4",
            "LOCAL_RANK": "1",
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": "29500",
        }
        plan = build_launch_plan(
            _config(nproc=4), config_path="run.yaml", env=distributed
        )
        self.assertEqual(plan.kind, "worker")
        self.assertEqual(plan.role, "all")
        self.assertEqual(plan.commands, ())

    def test_existing_torchrun_must_match_yaml_world_size(self):
        distributed = {
            "RANK": "0",
            "WORLD_SIZE": "2",
            "LOCAL_RANK": "0",
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": "29500",
        }
        with self.assertRaisesRegex(ValueError, "does not match YAML"):
            build_launch_plan(_config(nproc=4), config_path="run.yaml", env=distributed)

    def test_plain_supervisor_consumes_configured_shutdown_grace(self):
        # SIGTERM-trapped workers need this window for Mooncake drains and
        # checkpoint flushes; it must be configurable outside managed_local too.
        default_plan = build_launch_plan(
            _config(mode="disaggregated", nproc=2),
            config_path="run.yaml",
            worker_prefix=("specforge",),
            torchrun_prefix=("torchrun",),
            env=MOONCAKE_ENV,
        )
        self.assertEqual(default_plan.shutdown_grace_s, 30.0)

        raw = _config(mode="disaggregated", nproc=2).model_dump()
        raw["deployment"]["disaggregated"]["shutdown_grace_s"] = 90.0
        plan = build_launch_plan(
            Config.model_validate(raw),
            config_path="run.yaml",
            worker_prefix=("specforge",),
            torchrun_prefix=("torchrun",),
            env=MOONCAKE_ENV,
        )
        self.assertEqual(plan.shutdown_grace_s, 90.0)

    def test_disaggregated_auto_supervises_both_roles_on_one_node(self):
        plan = build_launch_plan(
            _config(mode="disaggregated", nproc=2),
            config_path="run.yaml",
            worker_prefix=("specforge",),
            torchrun_prefix=("torchrun",),
            env=MOONCAKE_ENV,
        )
        self.assertEqual((plan.kind, plan.role), ("supervisor", "both"))
        self.assertEqual(
            [item.label for item in plan.commands], ["producer", "consumer"]
        )
        self.assertEqual(plan.commands[0].argv[-2:], ("--role", "producer"))
        self.assertEqual(
            plan.commands[1].argv[:4],
            ("torchrun", "--standalone", "--nproc_per_node", "2"),
        )
        self.assertEqual(
            plan.commands[0].env["DISAGG_REF_CHANNEL"],
            "/shared/attempt-1/refs.jsonl",
        )
        self.assertEqual(
            plan.commands[1].env["DISAGG_DB"],
            "/shared/attempt-1/consumer.sqlite",
        )
        self.assertEqual(plan.commands[0].env["DISAGG_CLIENT_SEGMENT_SIZE"], "0")
        self.assertEqual(
            plan.commands[1].env["DISAGG_CLIENT_BUFFER_SIZE"], str(256 << 20)
        )

    def test_consumer_state_dir_keeps_refs_shared_and_state_node_local(self):
        raw = _config(mode="disaggregated", nproc=2).model_dump()
        raw["deployment"]["disaggregated"][
            "consumer_state_dir"
        ] = "/local/attempt-state"
        plan = build_launch_plan(
            Config.model_validate(raw),
            config_path="run.yaml",
            worker_prefix=("specforge",),
            torchrun_prefix=("torchrun",),
            env=MOONCAKE_ENV,
        )

        for command in plan.commands:
            self.assertEqual(
                command.env["DISAGG_REF_CHANNEL"],
                "/shared/attempt-1/refs.jsonl",
            )
            self.assertEqual(
                command.env["DISAGG_DB"],
                "/local/attempt-state/consumer.sqlite",
            )
            self.assertEqual(
                command.env["DISAGG_INBOX_DIR"],
                "/local/attempt-state/inboxes",
            )

    def test_online_consumer_async_ack_is_exported_and_env_overridable(self):
        cases = {
            "default": (None, {}, "1"),
            "config off": (False, {}, "0"),
            "env wins": (True, {"DISAGG_ASYNC_ACK": "0"}, "0"),
        }
        for name, (configured, env, expected) in cases.items():
            with self.subTest(case=name):
                raw = _config(mode="disaggregated", nproc=2).model_dump()
                if configured is not None:
                    raw["deployment"]["disaggregated"]["async_ack"] = configured
                plan = build_launch_plan(
                    Config.model_validate(raw),
                    config_path="run.yaml",
                    worker_prefix=("specforge",),
                    torchrun_prefix=("torchrun",),
                    env={**MOONCAKE_ENV, **env},
                )
                for command in plan.commands:
                    self.assertEqual(command.env["DISAGG_ASYNC_ACK"], expected)

    def test_consumer_state_dir_rejects_unsupported_modes_and_whitespace(self):
        cfg = _config(mode="disaggregated")
        invalid_cases = {
            "offline": (
                lambda raw: raw.update(data={"hidden_states_path": "features"}),
                "valid only for online disaggregated",
            ),
            "surrounding whitespace": (
                lambda raw: raw["deployment"]["disaggregated"].update(
                    consumer_state_dir=" /local/attempt-state"
                ),
                "surrounding whitespace",
            ),
        }
        for name, (mutate, message) in invalid_cases.items():
            with self.subTest(case=name):
                raw = cfg.model_dump()
                raw["deployment"]["disaggregated"][
                    "consumer_state_dir"
                ] = "/local/attempt-state"
                mutate(raw)
                with self.assertRaisesRegex(ValidationError, message):
                    Config.model_validate(raw)

    def test_multi_node_requires_node_local_consumer_state(self):
        raw = _config(mode="disaggregated").model_dump()
        raw["deployment"]["trainer"].update(nnodes=2, master_addr="trainer-0")

        with self.assertRaisesRegex(
            ValidationError, "multi-node online consumers require"
        ):
            Config.model_validate(raw)

    def test_multi_node_keeps_wal_local_and_inboxes_shared(self):
        raw = _config(mode="disaggregated", nproc=2, nnodes=2).model_dump()
        raw["deployment"]["disaggregated"][
            "inbox_server_url"
        ] = "http://trainer-0:35900"
        plan = build_launch_plan(
            Config.model_validate(raw),
            config_path="run.yaml",
            requested_role="consumer",
            node_rank=0,
            worker_prefix=("specforge",),
            torchrun_prefix=("torchrun",),
            env=MOONCAKE_ENV,
        )

        command = plan.commands[0]
        self.assertEqual("/local/attempt-1/consumer.sqlite", command.env["DISAGG_DB"])
        self.assertEqual("/shared/attempt-1/inboxes", command.env["DISAGG_INBOX_DIR"])
        self.assertEqual(
            "http://trainer-0:35900", command.env["DISAGG_INBOX_SERVER_URL"]
        )

    def test_inbox_server_url_is_typed_and_online_multinode_only(self):
        cfg = _config(mode="disaggregated", nproc=2, nnodes=2)
        invalid = {
            "https": "https://trainer-0:35900",
            "missing port": "http://trainer-0",
            "path": "http://trainer-0:35900/inboxes",
        }
        for name, value in invalid.items():
            with self.subTest(case=name):
                raw = cfg.model_dump()
                raw["deployment"]["disaggregated"]["inbox_server_url"] = value
                with self.assertRaisesRegex(ValidationError, "http://host:port"):
                    Config.model_validate(raw)

        raw = _config(mode="disaggregated", nproc=2, nnodes=1).model_dump()
        raw["deployment"]["disaggregated"][
            "inbox_server_url"
        ] = "http://trainer-0:35900"
        with self.assertRaisesRegex(ValidationError, "multi-node trainer"):
            Config.model_validate(raw)

    def test_disaggregated_roles_are_independently_selectable(self):
        producer = build_launch_plan(
            _config(mode="disaggregated", nproc=4),
            config_path="run.yaml",
            requested_role="producer",
            env=MOONCAKE_ENV,
        )
        self.assertEqual((producer.kind, producer.role), ("worker", "producer"))

        consumer = build_launch_plan(
            _config(mode="disaggregated", nproc=4),
            config_path="run.yaml",
            requested_role="consumer",
            worker_prefix=("specforge",),
            torchrun_prefix=("torchrun",),
            env=MOONCAKE_ENV,
        )
        self.assertEqual((consumer.kind, consumer.role), ("command", "consumer"))
        self.assertIn("--nproc_per_node", consumer.commands[0].argv)

    def test_managed_local_schema_round_trips_and_validates_resources(self):
        cfg = _managed_config("/fresh/managed-attempt")
        self.assertEqual(Config.model_validate(cfg.model_dump()), cfg)
        managed = cfg.deployment.disaggregated.managed_local
        self.assertEqual(managed.trainer_cuda_visible_devices, ["4", "5"])
        self.assertEqual(managed.capture_servers[0].cuda_visible_devices, ["0", "1"])

        invalid_cases = {
            "trainer count": (
                lambda raw: raw["deployment"]["disaggregated"]["managed_local"].update(
                    trainer_cuda_visible_devices=["4"]
                ),
                "count must equal",
            ),
            "overlapping devices": (
                lambda raw: raw["deployment"]["disaggregated"]["managed_local"].update(
                    trainer_cuda_visible_devices=["0", "5"]
                ),
                "must be disjoint",
            ),
            "tp mismatch": (
                lambda raw: raw["deployment"]["disaggregated"]["managed_local"][
                    "capture_servers"
                ][0].update(tp_size=1),
                "tp_size must equal",
            ),
            "duplicate capture port": (
                lambda raw: raw["deployment"]["disaggregated"]["managed_local"].update(
                    capture_servers=[
                        {
                            "port": 30000,
                            "cuda_visible_devices": ["0"],
                            "tp_size": 1,
                        },
                        {
                            "port": 30000,
                            "cuda_visible_devices": ["1"],
                            "tp_size": 1,
                        },
                    ]
                ),
                "ports must be unique",
            ),
            "mooncake port collision": (
                lambda raw: raw["deployment"]["disaggregated"]["managed_local"][
                    "mooncake"
                ].update(rpc_port=30000),
                "must not overlap",
            ),
            "invalid local hostname": (
                lambda raw: raw["deployment"]["disaggregated"]["managed_local"][
                    "mooncake"
                ].update(local_hostname=" 127.0.0.1"),
                "surrounding whitespace",
            ),
        }
        for name, (mutate, message) in invalid_cases.items():
            with self.subTest(case=name):
                raw = cfg.model_dump()
                mutate(raw)
                with self.assertRaisesRegex(ValidationError, message):
                    Config.model_validate(raw)

    def test_managed_local_rejects_external_and_nonlocal_modes(self):
        cfg = _managed_config("/fresh/managed-attempt")
        invalid_cases = {
            "server urls": (
                lambda raw: raw["deployment"]["disaggregated"].update(
                    server_urls=["http://external:30000"]
                ),
                "derives capture server URLs",
            ),
            "mooncake endpoint": (
                lambda raw: raw["deployment"]["disaggregated"].update(
                    mooncake_metadata_server="http://external/metadata"
                ),
                "derives Mooncake endpoints",
            ),
            "offline": (
                lambda raw: raw.update(data={"hidden_states_path": "features"}),
                "online capture only",
            ),
            "multi-node": (
                lambda raw: raw["deployment"]["trainer"].update(
                    nnodes=2, master_addr="trainer-0"
                ),
                "nnodes=1",
            ),
            "resume": (
                lambda raw: raw["training"].update(resume_from="checkpoint"),
                "does not support resume",
            ),
            "persisted role": (
                lambda raw: raw["training"].update(role="producer"),
                "persisted training role",
            ),
            "SGLang DP": (
                lambda raw: raw["model"].update(sglang_enable_dp_attention=True),
                "do not support SGLang DP",
            ),
            "capture context too short": (
                lambda raw: raw["model"].update(
                    sglang_context_length=raw["data"]["max_length"] + 6
                ),
                r"data.max_length \+ 7",
            ),
        }
        for name, (mutate, message) in invalid_cases.items():
            with self.subTest(case=name):
                raw = cfg.model_dump()
                mutate(raw)
                with self.assertRaisesRegex(ValidationError, message):
                    Config.model_validate(raw)

    def test_managed_local_accepts_minimum_context_and_configures_radix_cache(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = _managed_config(os.path.join(root, "attempt"))
            raw = cfg.model_dump()
            raw["data"]["max_length"] = 128
            raw["model"]["sglang_context_length"] = 135
            validated = Config.model_validate(raw)
            with mock.patch(
                "specforge.training.capture_contract.resolve_server_capture_contract",
                return_value=CAPTURE_CONTRACT,
            ):
                plan = build_launch_plan(validated, config_path="run.yaml", env={})

        argv = plan.services[1].command.argv
        self.assertEqual(argv[argv.index("--context-length") + 1], "135")
        self.assertIn("--disable-radix-cache", argv)

        with tempfile.TemporaryDirectory() as root:
            cfg = _managed_config(os.path.join(root, "attempt"))
            raw = cfg.model_dump()
            raw["model"]["sglang_disable_radix_cache"] = False
            validated = Config.model_validate(raw)
            with mock.patch(
                "specforge.training.capture_contract.resolve_server_capture_contract",
                return_value=CAPTURE_CONTRACT,
            ):
                plan = build_launch_plan(validated, config_path="run.yaml", env={})

        self.assertNotIn("--disable-radix-cache", plan.services[1].command.argv)

    def test_managed_capture_servers_can_use_separate_python(self):
        cfg = _managed_config(
            "/fresh/managed-attempt",
            servers=[
                {"port": 30000, "cuda_visible_devices": ["0"]},
                {
                    "port": 30001,
                    "cuda_visible_devices": ["1"],
                    "python_executable": "/capture-venv/bin/python",
                },
            ],
        )
        plan = _build_managed(cfg.model_dump())

        self.assertEqual(plan.services[1].command.argv[0], sys.executable)
        self.assertEqual(
            plan.services[2].command.argv[:3],
            ("/capture-venv/bin/python", "-m", "sglang.launch_server"),
        )
        env = plan.services[2].command.env
        self.assertIsNone(env["PYTHONPATH"])
        self.assertIsNone(env["VIRTUAL_ENV"])
        self.assertTrue(env["PATH"].startswith("/capture-venv/bin" + os.pathsep))
        self.assertTrue(
            all(command.argv[0] == sys.executable for command in plan.commands)
        )

    def test_managed_local_gpu_put_override_can_disable_rdma_publication(self):
        servers = [
            {"port": 30000, "cuda_visible_devices": ["0"], "tp_size": 1},
            {"port": 30001, "cuda_visible_devices": ["1"], "tp_size": 1},
        ]
        with tempfile.TemporaryDirectory() as root:
            control_dir = os.path.join(root, "attempt")
            cfg = _managed_config(control_dir, servers=servers)
            raw = cfg.model_dump()
            managed = raw["deployment"]["disaggregated"]["managed_local"]
            # gpu_put is only valid with an RDMA transport (see the schema test)
            managed["mooncake"].update(protocol="rdma", rdma_devices="mlx5_0")
            managed["capture_servers"][0]["gpu_put"] = True
            managed["capture_servers"][1]["gpu_put"] = False
            cfg = Config.model_validate(raw)
            with mock.patch(
                "specforge.training.capture_contract.resolve_server_capture_contract",
                return_value=CAPTURE_CONTRACT,
            ):
                plan = build_launch_plan(
                    cfg,
                    config_path="run.yaml",
                    worker_prefix=("specforge",),
                    torchrun_prefix=("torchrun",),
                    env={},
                )
        envs = {service.command.label: service.command.env for service in plan.services}
        self.assertEqual(envs["capture-server-0"]["SGLANG_SPEC_CAPTURE_GPU_PUT"], "1")
        self.assertEqual(envs["capture-server-1"]["SGLANG_SPEC_CAPTURE_GPU_PUT"], "0")
        self.assertNotIn("SGLANG_SPEC_CAPTURE_GPU_PUT", envs["mooncake"])

    def _managed_plan_for(self, server_capture=None, *, servers=None, **kwargs):
        with tempfile.TemporaryDirectory() as root:
            raw = _managed_config(
                os.path.join(root, "attempt"), servers=servers
            ).model_dump()
            if server_capture is not None:
                raw["deployment"]["disaggregated"]["server_capture"] = server_capture
            cfg = Config.model_validate(raw)
            kwargs.setdefault("env", {})
            with mock.patch(
                "specforge.training.capture_contract.resolve_server_capture_contract",
                return_value=CAPTURE_CONTRACT,
            ) as contract:
                plan = build_launch_plan(
                    cfg,
                    config_path="run.yaml",
                    worker_prefix=("specforge",),
                    torchrun_prefix=("torchrun",),
                    **kwargs,
                )
            # Probing for auto reuses the one resolved capture contract.
            contract.assert_called_once()
            return plan

    def _capture_preflight(self, plan):
        """Run the managed preflight up to its capture checks."""
        with (
            mock.patch(
                "specforge.launch_plan.shutil.which",
                return_value="/usr/bin/mooncake_master",
            ),
            mock.patch(
                "specforge.launch_plan.importlib.util.find_spec",
                return_value=object(),
            ),
            mock.patch("specforge.launch_plan._managed_rdma_preflight"),
        ):
            _managed_preflight(replace(plan, managed_ports=(), preflight_checks=()))

    def _assert_capture_flags(self, plan, server_capture):
        producer = plan.commands[0]
        captures = [
            service.command
            for service in plan.services
            if service.command.label.startswith("capture-server-")
        ]
        self.assertTrue(captures)
        for capture in captures:
            if server_capture == "plugin":
                self.assertIn("--enable-return-aux-hidden-states", capture.argv)
                self.assertNotIn("--enable-spec-capture", capture.argv)
                self.assertEqual(capture.env["SPECFORGE_SPEC_CAPTURE"], "1")
            else:
                for flag in (
                    "--enable-spec-capture",
                    "--enable-return-aux-hidden-states",
                    "--speculative-algorithm",
                ):
                    self.assertNotIn(flag, capture.argv)
                self.assertNotIn("SPECFORGE_SPEC_CAPTURE", capture.env)
        if server_capture is None:
            self.assertNotIn("DISAGG_SERVER_CAPTURE", producer.env)
        else:
            self.assertEqual(producer.env["DISAGG_SERVER_CAPTURE"], server_capture)
        self.assertNotIn("DISAGG_SERVER_CAPTURE", plan.commands[1].env)

    def test_server_capture_defaults_to_auto(self):
        cfg = _managed_config("/fresh/attempt")
        self.assertEqual(cfg.deployment.disaggregated.server_capture, "auto")

    def test_managed_auto_capture_resolves_to_the_installed_backend(self):
        for installed, expected in ((("plugin",), "plugin"),):
            with self.subTest(installed=installed):
                plan = self._managed_plan_for(
                    capture_module_probe=_installed_capture(*installed)
                )

                self.assertEqual(plan.server_capture, expected)
                self.assertTrue(plan.server_capture_detected)
                self.assertIsNone(plan.server_capture_error)
                rendered = json.loads(plan.render())
                self.assertEqual(rendered["server_capture"], expected)
                self.assertTrue(rendered["server_capture_detected"])
                self._assert_capture_flags(plan, expected)
                with mock.patch(
                    "specforge.launch_plan._missing_capture_modules",
                    side_effect=AssertionError("planning already probed"),
                ):
                    self._capture_preflight(plan)

    def test_managed_auto_capture_probes_every_server_interpreter(self):
        servers = [
            {
                "port": 30000,
                "cuda_visible_devices": ["0"],
                "tp_size": 1,
                "python_executable": "/envs/sglang-a/bin/python",
            },
            {
                "port": 30001,
                "cuda_visible_devices": ["1"],
                "tp_size": 1,
                "python_executable": "/envs/sglang-b/bin/python",
            },
        ]
        probed = []

        def probe(command, modules):
            probed.append((command.label, command.argv[0], tuple(modules)))
            return _installed_capture("plugin")(command, modules)

        plan = self._managed_plan_for(servers=servers, capture_module_probe=probe)

        self.assertEqual(plan.server_capture, "plugin")
        requirements = tuple(
            name for needed in _SERVER_CAPTURE_REQUIREMENTS.values() for name in needed
        )
        self.assertIn(
            "sglang.srt.managers.deferred_output:ResponseCompletion", requirements
        )
        self.assertEqual(
            probed,
            [
                ("capture-server-0", "/envs/sglang-a/bin/python", requirements),
                ("capture-server-1", "/envs/sglang-b/bin/python", requirements),
            ],
        )

    def test_managed_auto_capture_records_unresolved_backends(self):
        two_servers = [
            {"port": 30000, "cuda_visible_devices": ["0"], "tp_size": 1},
            {"port": 30001, "cuda_visible_devices": ["1"], "tp_size": 1},
        ]
        plugin_only = _installed_capture("plugin")
        no_plugin = _installed_capture()

        def mixed(command, modules):
            probe = plugin_only if command.label == "capture-server-0" else no_plugin
            return probe(command, modules)

        def without_mooncake(command, modules):
            return ["mooncake.store", *plugin_only(command, modules)]

        def uninspectable(command, modules):
            raise RuntimeError("Cannot inspect capture-server-0 Python '/missing'")

        cases = {
            "mixed servers": (
                two_servers,
                mixed,
                r"found no capture backend for capture-server-1",
            ),
            "neither installed": (
                None,
                _installed_capture(),
                "found no capture backend for capture-server-0.*"
                "specforge-sglang-capture plugin",
            ),
            "mooncake missing": (
                None,
                without_mooncake,
                r"specforge-sglang-capture plugin.*missing \['mooncake.store'\]",
            ),
            "uninspectable": (None, uninspectable, "Cannot inspect capture-server-0"),
        }
        for name, (servers, probe, message) in cases.items():
            with self.subTest(name):
                plan = self._managed_plan_for(
                    servers=servers, capture_module_probe=probe
                )

                self.assertEqual(plan.server_capture, "auto")
                self.assertFalse(plan.server_capture_detected)
                self.assertRegex(plan.server_capture_error, message)
                rendered = json.loads(plan.render())
                self.assertEqual(rendered["server_capture"], "auto")
                self.assertEqual(
                    rendered["server_capture_error"], plan.server_capture_error
                )
                self._assert_capture_flags(plan, None)
                with self.assertRaisesRegex(RuntimeError, message):
                    self._capture_preflight(plan)

    def test_explicit_server_capture_skips_the_probe(self):
        for backend in ("plugin",):
            for source in ("config", "env"):
                with self.subTest(backend=backend, source=source):
                    plan = self._managed_plan_for(
                        backend if source == "config" else None,
                        env=(
                            {"DISAGG_SERVER_CAPTURE": backend}
                            if source == "env"
                            else {}
                        ),
                        capture_module_probe=_unexpected_capture_probe,
                    )

                    self.assertEqual(plan.server_capture, backend)
                    self.assertFalse(plan.server_capture_detected)
                    self._assert_capture_flags(plan, backend)
                    # The preflight still checks an explicit choice.
                    with mock.patch(
                        "specforge.launch_plan._missing_capture_modules",
                        return_value=[],
                    ) as probe:
                        self._capture_preflight(plan)
                    probe.assert_called_once_with(
                        plan.services[1].command,
                        _SERVER_CAPTURE_REQUIREMENTS[backend],
                    )

    def test_explicit_config_server_capture_wins_over_the_env(self):
        plan = self._managed_plan_for(
            "plugin",
            env={"DISAGG_SERVER_CAPTURE": "patch"},
            capture_module_probe=_unexpected_capture_probe,
        )
        self._assert_capture_flags(plan, "plugin")

        plan = self._managed_plan_for(
            env={"DISAGG_SERVER_CAPTURE": "auto"},
            capture_module_probe=_installed_capture("plugin"),
        )
        self._assert_capture_flags(plan, "plugin")

        with self.assertRaisesRegex(ValueError, "DISAGG_SERVER_CAPTURE must be"):
            self._managed_plan_for(env={"DISAGG_SERVER_CAPTURE": "sidecar"})
        with self.assertRaises(ValueError):
            self._managed_plan_for(env={"DISAGG_SERVER_CAPTURE": "patch"})
        with self.assertRaises(ValueError):
            self._managed_plan_for("patch")

    def test_producer_reads_the_exported_server_capture(self):
        from specforge.training.disaggregated import _server_capture

        auto = _managed_config("/fresh/attempt")
        raw = auto.model_dump()
        raw["deployment"]["disaggregated"]["server_capture"] = "plugin"
        explicit = Config.model_validate(raw)
        # Legacy configs without deployment.disaggregated use the env contract.
        legacy = _config()
        self.assertIsNone(legacy.deployment.disaggregated)
        for cfg, env, expected in (
            # Unset: each adapter detects its server from /server_info.
            (auto, {}, "auto"),
            (legacy, {}, "auto"),
            # A managed supervisor exports its resolution to the producer.
            (auto, {"DISAGG_SERVER_CAPTURE": "plugin"}, "plugin"),
            (legacy, {"DISAGG_SERVER_CAPTURE": "plugin"}, "plugin"),
            (explicit, {"DISAGG_SERVER_CAPTURE": "plugin"}, "plugin"),
        ):
            with (
                self.subTest(env=env, expected=expected),
                mock.patch.dict(os.environ, env, clear=True),
            ):
                self.assertEqual(_server_capture(cfg), expected)

    def test_managed_local_plugin_capture_renders_plugin_flags(self):
        plan = self._managed_plan_for("plugin")

        self.assertEqual(plan.server_capture, "plugin")
        self.assertEqual(json.loads(plan.render())["server_capture"], "plugin")
        capture = plan.services[1].command
        argv = capture.argv
        for flag in (
            "--enable-spec-capture",
            "--spec-capture-method",
            "--spec-capture-aux-layer-ids",
        ):
            self.assertNotIn(flag, argv)
        self.assertEqual(argv[argv.index("--speculative-algorithm") + 1], "DFLASH")
        self.assertIn("--enable-return-aux-hidden-states", argv)
        layers = argv.index("--return-aux-hidden-state-layer-ids")
        self.assertEqual(argv[layers + 1 : layers + 6], ("1", "9", "17", "25", "33"))
        self.assertEqual(argv[argv.index("--return-hidden-states-mode") + 1], "full")
        self.assertEqual(argv[argv.index("--chunked-prefill-size") + 1], "-1")
        self.assertEqual(capture.env["SPECFORGE_SPEC_CAPTURE"], "1")

    def test_managed_capture_backend_overrides_inherited_plugin_switch(self):
        for backend, inherited, expected in (("plugin", "0", "1"),):
            with (
                self.subTest(backend=backend),
                mock.patch.dict(os.environ, {"SPECFORGE_SPEC_CAPTURE": inherited}),
            ):
                plan = self._managed_plan_for(backend)
                popen = mock.Mock()
                _spawn_command(plan.services[1].command, popen=popen)
                child_env = popen.call_args.kwargs["env"]
                self.assertEqual(child_env["SPECFORGE_SPEC_CAPTURE"], expected)
                self.assertEqual(os.environ["SPECFORGE_SPEC_CAPTURE"], inherited)

    def test_managed_local_plan_owns_mooncake_and_multiple_capture_servers(self):
        servers = [
            {
                "port": 30000,
                "cuda_visible_devices": ["0", "1"],
                "tp_size": 2,
            },
            {
                "port": 30001,
                "cuda_visible_devices": ["2", "3"],
                "tp_size": 2,
                "attention_backend": "triton",
            },
        ]
        with tempfile.TemporaryDirectory() as root:
            control_dir = os.path.join(root, "attempt")
            cfg = _managed_config(control_dir, servers=servers)
            raw = cfg.model_dump()
            raw["model"].update(
                torch_dtype="float32",
                cache_dir="/models/cache",
                sglang_attention_backend="fa3",
                sglang_mem_fraction_static=0.35,
                sglang_ep_size=2,
                sglang_enable_nccl_nvls=True,
                sglang_enable_symm_mem=True,
                sglang_enable_torch_compile=True,
                sglang_max_running_requests=64,
                sglang_max_total_tokens=8192,
                sglang_dp_size=2,
                sglang_moe_a2a_backend="deepep",
                sglang_moe_runner_backend="triton",
                sglang_page_size=64,
                sglang_quantization="fp8",
                sglang_fp4_gemm_runner_backend="cutlass",
                sglang_mamba_radix_cache_strategy="lru",
                sglang_max_mamba_cache_size=1024,
                sglang_swa_full_tokens_ratio=0.5,
                sglang_mamba_full_memory_ratio=0.25,
            )
            cfg = Config.model_validate(raw)
            with mock.patch(
                "specforge.training.capture_contract.resolve_server_capture_contract",
                return_value=CAPTURE_CONTRACT,
            ):
                plan = build_launch_plan(
                    cfg,
                    config_path="run.yaml",
                    worker_prefix=("specforge",),
                    torchrun_prefix=("torchrun",),
                    env={},
                )

        self.assertEqual((plan.kind, plan.role), ("managed_supervisor", "both"))
        self.assertEqual(
            [service.command.label for service in plan.services],
            ["mooncake", "capture-server-0", "capture-server-1"],
        )
        self.assertEqual([service.phase for service in plan.services], [0, 1, 1])
        self.assertEqual(plan.managed_ports, (35551, 35880, 35903, 30000, 30001))
        mooncake = plan.services[0]
        self.assertEqual(
            mooncake.command.argv,
            (
                "mooncake_master",
                "--enable_http_metadata_server=true",
                "--http_metadata_server_host=127.0.0.1",
                "--rpc_port=35551",
                "--http_metadata_server_port=35880",
                "--metrics_port=35903",
                "--default_kv_lease_ttl=500",
            ),
        )
        self.assertEqual(mooncake.readiness.kind, "mooncake")
        for index, service in enumerate(plan.services[1:]):
            argv = service.command.argv
            self.assertIn("--enable-return-aux-hidden-states", argv)
            self.assertIn("--disable-radix-cache", argv)
            self.assertEqual(argv[argv.index("--dtype") + 1], "float32")
            self.assertEqual(argv[argv.index("--download-dir") + 1], "/models/cache")
            self.assertEqual(argv[argv.index("--speculative-algorithm") + 1], "DFLASH")
            layer_index = argv.index("--return-aux-hidden-state-layer-ids")
            self.assertEqual(
                argv[layer_index + 1 : layer_index + 6],
                ("1", "9", "17", "25", "33"),
            )
            self.assertEqual(
                service.command.env["CUDA_VISIBLE_DEVICES"],
                "0,1" if index == 0 else "2,3",
            )
            self.assertEqual(
                argv[argv.index("--attention-backend") + 1],
                "fa3" if index == 0 else "triton",
            )
            self.assertEqual(argv[argv.index("--mem-fraction-static") + 1], "0.35")
            self.assertEqual(argv[argv.index("--ep-size") + 1], "2")
            for flag in (
                "--enable-nccl-nvls",
                "--enable-symm-mem",
                "--enable-torch-compile",
            ):
                self.assertIn(flag, argv)
            self.assertEqual(argv[argv.index("--max-running-requests") + 1], "64")
            self.assertEqual(argv[argv.index("--max-total-tokens") + 1], "8192")
            for flag, expected in (
                ("--dp-size", "2"),
                ("--moe-a2a-backend", "deepep"),
                ("--moe-runner-backend", "triton"),
                ("--page-size", "64"),
                ("--quantization", "fp8"),
                # SGLang v0.5.18 spells this option --fp4-gemm-backend.
                ("--fp4-gemm-backend", "cutlass"),
                ("--mamba-radix-cache-strategy", "lru"),
                ("--max-mamba-cache-size", "1024"),
                ("--swa-full-tokens-ratio", "0.5"),
                ("--mamba-full-memory-ratio", "0.25"),
            ):
                self.assertEqual(argv[argv.index(flag) + 1], expected)
            self.assertEqual(argv[argv.index("--context-length") + 1], "2055")
            self.assertNotIn("--fp4-gemm-runner-backend", argv)
            for flag in (
                "--max-prefill-tokens",
                "--linear-attn-prefill-backend",
                "--fp8-gemm-backend",
                "--disable-cuda-graph",
            ):
                self.assertNotIn(flag, argv)
        producer, consumer = plan.commands
        expected_urls = "http://127.0.0.1:30000,http://127.0.0.1:30001"
        self.assertEqual(producer.env["DISAGG_SERVER_URLS"], expected_urls)
        self.assertEqual(producer.env["CUDA_VISIBLE_DEVICES"], "")
        self.assertEqual(consumer.env["CUDA_VISIBLE_DEVICES"], "4,5")
        self.assertEqual(consumer.env["MOONCAKE_MASTER_SERVER_ADDR"], "127.0.0.1:35551")
        rendered = json.loads(plan.render())
        self.assertEqual(len(rendered["services"]), 3)

    def test_managed_local_plan_renders_server_knobs_and_passthrough(self):
        servers = [
            {
                "port": 30000,
                "cuda_visible_devices": ["0"],
                "tp_size": 1,
                "extra_args": ["--prefill-max-requests", 4],
                "env": {
                    "SGLANG_SPEC_CAPTURE_TIMING": 1,
                    "SGLANG_SPEC_CAPTURE_MAX_PENDING_BATCHES": "2",
                },
            },
            {"port": 30001, "cuda_visible_devices": ["1"], "tp_size": 1},
        ]
        with tempfile.TemporaryDirectory() as root:
            cfg = _managed_config(os.path.join(root, "attempt"), servers=servers)
            raw = cfg.model_dump()
            raw["model"].update(
                sglang_max_prefill_tokens=65536,
                sglang_linear_attn_prefill_backend="triton",
                sglang_fp8_gemm_backend="deep_gemm",
                sglang_disable_cuda_graph=True,
                sglang_extra_args=["--enable-metrics", "--admin-api-key", "top-secret"],
            )
            cfg = Config.model_validate(raw)
            with mock.patch(
                "specforge.training.capture_contract.resolve_server_capture_contract",
                return_value=CAPTURE_CONTRACT,
            ):
                plan = build_launch_plan(cfg, config_path="run.yaml", env={})

        first, second = (service.command for service in plan.services[1:])
        for command in (first, second):
            argv = command.argv
            for flag, expected in (
                ("--max-prefill-tokens", "65536"),
                ("--linear-attn-prefill-backend", "triton"),
                ("--fp8-gemm-backend", "deep_gemm"),
            ):
                self.assertEqual(argv[argv.index(flag) + 1], expected)
            self.assertIn("--disable-cuda-graph", argv)
            self.assertNotIn("--extra-args", argv)
        # Global passthrough closes every command; per-server tokens follow it.
        self.assertEqual(
            first.argv[-5:],
            (
                "--enable-metrics",
                "--admin-api-key",
                "top-secret",
                "--prefill-max-requests",
                "4",
            ),
        )
        self.assertEqual(
            second.argv[-3:], ("--enable-metrics", "--admin-api-key", "top-secret")
        )
        self.assertEqual(first.env["SGLANG_SPEC_CAPTURE_TIMING"], "1")
        self.assertEqual(first.env["SGLANG_SPEC_CAPTURE_MAX_PENDING_BATCHES"], "2")
        self.assertEqual(first.env["CUDA_VISIBLE_DEVICES"], "0")
        self.assertNotIn("SGLANG_SPEC_CAPTURE_TIMING", second.env)

        rendered = plan.render()
        self.assertNotIn("top-secret", rendered)
        services = json.loads(rendered)["services"]
        self.assertEqual(
            services[1]["command"]["argv"][-5:],
            [
                "--enable-metrics",
                "--admin-api-key",
                "<redacted>",
                "--prefill-max-requests",
                "4",
            ],
        )
        self.assertEqual(
            services[1]["command"]["env"]["SGLANG_SPEC_CAPTURE_TIMING"], "1"
        )

    def test_managed_local_passthrough_rejects_owned_and_repeated_settings(self):
        cfg = _managed_config("/fresh/managed-attempt")

        def server(**values):
            def mutate(raw):
                raw["deployment"]["disaggregated"]["managed_local"]["capture_servers"][
                    0
                ].update(values)

            return mutate

        def model(**values):
            return lambda raw: raw["model"].update(values)

        invalid_cases = {
            "launcher-owned flag": (
                model(sglang_extra_args=["--chunked-prefill-size", "8192"]),
                "--chunked-prefill-size; it is rendered from the capture launcher",
            ),
            "owned flag alias": (
                model(sglang_extra_args=["--tensor-parallel-size", "2"]),
                r"--tensor-parallel-size; it is rendered from capture_servers\[\]",
            ),
            "owned flag with inline value": (
                model(sglang_extra_args=["--context-length=4096"]),
                "--context-length; it is rendered from model.sglang_context_length",
            ),
            "flag rendered from a typed field": (
                model(sglang_extra_args=["--mem-fraction-static", "0.5"]),
                "rendered from model.sglang_mem_fraction_static",
            ),
            "flag rendered from a convenience field": (
                model(
                    sglang_max_prefill_tokens=8192,
                    sglang_extra_args=["--max-prefill-tokens", "4096"],
                ),
                "rendered from model.sglang_max_prefill_tokens",
            ),
            "cache dir": (
                model(cache_dir="/models", sglang_extra_args=["--download-dir", "x"]),
                "rendered from model.cache_dir",
            ),
            "leading value": (
                model(sglang_extra_args=["65536"]),
                "must start with a --flag",
            ),
            "flag and value in one item": (
                model(sglang_extra_args=["--max-prefill-tokens 65536"]),
                "list each flag and each value as its own item",
            ),
            "repeated flag": (
                model(sglang_extra_args=["--enable-metrics", "--enable-metrics"]),
                "repeats --enable-metrics",
            ),
            "boolean token": (
                model(sglang_extra_args=["--enable-metrics", True]),
                "quote boolean-looking values",
            ),
            # /health stays open under --api-key; every capture call would 401.
            "api key": (
                model(sglang_extra_args=["--api-key", "x"]),
                "must not set --api-key; the capture adapter sends no API key",
            ),
            # The typed sglang_enable_dp_* fields are rejected for managed_local.
            "dp attention": (
                model(sglang_extra_args=["--enable-dp-attention"]),
                "must not set --enable-dp-attention; managed_local capture "
                "servers do not support SGLang DP options",
            ),
            "server dp lm head": (
                server(extra_args=["--enable-dp-lm-head"]),
                "must not set --enable-dp-lm-head",
            ),
            "sglang config file": (
                model(sglang_extra_args=["--config", "server.yaml"]),
                "must not set --config",
            ),
            # SGLang's argparse expands unambiguous prefixes.
            "abbreviated owned flag": (
                model(sglang_extra_args=["--context-len=4096"]),
                "--context-len is a prefix of --context-length",
            ),
            "server abbreviates a rendered field": (
                server(extra_args=["--mem-fraction", "0.5"]),
                "--mem-fraction is a prefix of --mem-fraction-static",
            ),
            "abbreviated unsupported flag": (
                model(sglang_extra_args=["--enable-dp-att"]),
                "is a prefix of --enable-dp-attention",
            ),
            "server owned flag": (
                server(extra_args=["--port", "30005"]),
                r"--port; it is rendered from capture_servers\[\].port",
            ),
            "server repeats a rendered field": (
                server(extra_args=["--attention-backend", "fa3"]),
                r"capture_servers\[0\].extra_args must not set --attention-backend",
            ),
            "server repeats a global passthrough flag": (
                lambda raw: (
                    model(sglang_extra_args=["--dp-size", "2"])(raw),
                    server(extra_args=["--data-parallel-size", "2"])(raw),
                ),
                "rendered from model.sglang_extra_args",
            ),
            "mooncake env": (
                server(env={"MOONCAKE_PROTOCOL": "rdma"}),
                "must not set MOONCAKE_PROTOCOL",
            ),
            "transport env": (
                server(env={"DISAGG_SERVER_URLS": "http://x:1"}),
                "must not set DISAGG_SERVER_URLS",
            ),
            "device env": (
                server(env={"CUDA_VISIBLE_DEVICES": "3"}),
                r"set from capture_servers\[\].cuda_visible_devices",
            ),
            "gpu put env": (
                server(env={"SGLANG_SPEC_CAPTURE_GPU_PUT": "1"}),
                r"set from capture_servers\[\].gpu_put",
            ),
            "prefix cache bytes env": (
                server(env={"SGLANG_SPEC_CAPTURE_PREFIX_CACHE_BYTES": "4096"}),
                r"set from capture_servers\[\].prefix_cache_bytes",
            ),
            "plugin enable env": (
                server(env={"SPECFORGE_SPEC_CAPTURE": "1"}),
                "set from deployment.disaggregated.server_capture",
            ),
            "plugin capture flag": (
                model(sglang_extra_args=["--enable-return-aux-hidden-states"]),
                "--enable-return-aux-hidden-states; it is rendered from the algorithm",
            ),
            "legacy hidden-state flag": (
                server(extra_args=["--enable-return-hidden-states"]),
                "--enable-return-hidden-states",
            ),
            "invalid env name": (
                server(env={"NOT-A-NAME": "1"}),
                "environment variable names",
            ),
        }
        for name, (mutate, message) in invalid_cases.items():
            with self.subTest(case=name):
                raw = cfg.model_dump()
                mutate(raw)
                with self.assertRaisesRegex(ValidationError, message):
                    Config.model_validate(raw)

        # Distinct flags that merely share a prefix with another stay valid.
        raw = cfg.model_dump()
        model(
            sglang_extra_args=[
                "--enable-metrics-for-all-schedulers",
                "--disable-cuda-graph-padding",
                "--admin-api-key",
                "k",
            ]
        )(raw)
        server(extra_args=["--enable-metrics"])(raw)
        valid = Config.model_validate(raw)
        self.assertEqual(
            valid.deployment.disaggregated.managed_local.capture_servers[0].extra_args,
            ["--enable-metrics"],
        )

    def test_passthrough_rejects_abbreviated_duplicates_in_either_order(self):
        # Include a passthrough-only option: this must not depend on whether
        # ModelConfig has a typed field for the full spelling.
        for full, short in (
            ("--max-prefill-tokens", "--max-prefill-token"),
            ("--prefill-max-requests", "--prefill-max-request"),
        ):
            for first, second in ((full, short), (short, full)):
                for placement in ("global", "server", "both"):
                    with self.subTest(first=first, second=second, placement=placement):
                        raw = _managed_config("/fresh/managed-attempt").model_dump()
                        server = raw["deployment"]["disaggregated"]["managed_local"][
                            "capture_servers"
                        ][0]
                        if placement == "global":
                            raw["model"]["sglang_extra_args"] = [
                                first,
                                "8",
                                second,
                                "4",
                            ]
                        elif placement == "server":
                            server["extra_args"] = [first, "8", second, "4"]
                        else:
                            raw["model"]["sglang_extra_args"] = [first, "8"]
                            server["extra_args"] = [f"{second}=4"]
                        with self.assertRaisesRegex(
                            ValidationError, "spell out the full flag"
                        ):
                            Config.model_validate(raw)

    def test_passthrough_rejects_aliases_of_the_same_option(self):
        pairs = (
            (("--pp-size", "1"), ("--pipeline-parallel-size", "2")),
            (
                ("--speculative-draft-model-path", "a"),
                ("--speculative-draft-model", "b"),
            ),
            (("--lora-strict-loading",), ("--no-lora-strict-loading",)),
        )
        for pair in pairs:
            for first, second in (pair, pair[::-1]):
                for inline in (False, True):
                    args = [
                        (
                            [f"{tokens[0]}={tokens[1]}"]
                            if inline and len(tokens) == 2
                            else list(tokens)
                        )
                        for tokens in (first, second)
                    ]
                    for placement in ("global", "server", "both"):
                        with self.subTest(
                            first=first, inline=inline, placement=placement
                        ):
                            raw = _managed_config("/fresh/managed-attempt").model_dump()
                            server = raw["deployment"]["disaggregated"][
                                "managed_local"
                            ]["capture_servers"][0]
                            if placement == "global":
                                raw["model"]["sglang_extra_args"] = args[0] + args[1]
                            elif placement == "server":
                                server["extra_args"] = args[0] + args[1]
                            else:
                                raw["model"]["sglang_extra_args"] = args[0]
                                server["extra_args"] = args[1]
                            with self.assertRaisesRegex(
                                ValidationError, "repeats|rendered from"
                            ):
                                Config.model_validate(raw)

    def test_secret_abbreviations_are_rejected_and_redacted(self):
        secret = "example-secret-value"
        for flag in ("--admin", "--admin-api-k", "--admin-api-ke"):
            for args in ([flag, secret], [f"{flag}={secret}"]):
                with self.subTest(args=args):
                    # Rendering is defensive even before config validation.
                    command = CommandSpec("capture", tuple(args))
                    self.assertNotIn(secret, json.dumps(command.as_dict()))
                    self.assertIn("<redacted>", json.dumps(command.as_dict()))
                    self.assertEqual(command.argv, tuple(args))
                    for placement in ("global", "server"):
                        raw = _managed_config("/fresh/managed-attempt").model_dump()
                        if placement == "global":
                            raw["model"]["sglang_extra_args"] = args
                        else:
                            raw["deployment"]["disaggregated"]["managed_local"][
                                "capture_servers"
                            ][0]["extra_args"] = args
                        with self.assertRaisesRegex(
                            ValidationError, "spell out the full flag"
                        ):
                            Config.model_validate(raw)

    def test_distinct_full_passthrough_flags_with_shared_prefix_remain_valid(self):
        for short, full in (
            ("--enable-metrics", "--enable-metrics-for-all-schedulers"),
            ("--disable-cuda-graph", "--disable-cuda-graph-padding"),
        ):
            for first, second in ((short, full), (full, short)):
                for placement in ("global", "server", "both"):
                    with self.subTest(first=first, second=second, placement=placement):
                        raw = _managed_config("/fresh/managed-attempt").model_dump()
                        server = raw["deployment"]["disaggregated"]["managed_local"][
                            "capture_servers"
                        ][0]
                        if placement == "global":
                            raw["model"]["sglang_extra_args"] = [first, second]
                        elif placement == "server":
                            server["extra_args"] = [first, second]
                        else:
                            raw["model"]["sglang_extra_args"] = [first]
                            server["extra_args"] = [second]
                        Config.model_validate(raw)

    def test_flag_tables_match_the_installed_sglang_parser(self):
        import argparse

        from sglang.srt.server_args import ServerArgs

        from specforge.config.schema import (
            _SGLANG_EXACT_PREFIX_FLAGS,
            _SGLANG_FLAG_ALIASES,
        )

        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        flags = {
            flag
            for action in parser._actions
            for flag in action.option_strings
            if flag.startswith("--")
        }
        prefixes = {
            flag
            for flag in flags
            if any(other != flag and other.startswith(flag) for other in flags)
        }
        self.assertEqual(_SGLANG_EXACT_PREFIX_FLAGS, prefixes)

        # Deprecated aliases may be separate actions with the same dest.
        # BooleanOptionalAction's positive/negative spellings also write one
        # setting and must not bypass the no-overrides rule.
        by_dest = {}
        for action in parser._actions:
            by_dest.setdefault(action.dest, set()).update(
                flag for flag in action.option_strings if flag.startswith("--")
            )
        actual_groups = {
            frozenset(group) for group in by_dest.values() if len(group) > 1
        }
        configured_groups = {
            frozenset((flag, *aliases))
            for flag, aliases in _SGLANG_FLAG_ALIASES.items()
        }
        self.assertEqual(configured_groups, actual_groups)

    def test_multiserver_example_yaml_builds_the_managed_plan(self):
        path = (
            Path(__file__).resolve().parents[2]
            / "examples/configs/online/disaggregated/managed-local/qwen3.6-27b-dflash-2server-dp2.yaml"
        )
        cfg = Config.from_file(str(path))
        with (
            mock.patch(
                "specforge.training.capture_contract.resolve_server_capture_contract",
                return_value=CAPTURE_CONTRACT,
            ),
            mock.patch("specforge.launch_plan.os.path.exists", return_value=False),
        ):
            plan = build_launch_plan(cfg, config_path=str(path), env={})

        self.assertEqual((plan.kind, plan.role), ("managed_supervisor", "both"))
        self.assertEqual(
            [
                service.command.env.get("CUDA_VISIBLE_DEVICES")
                for service in plan.services
            ],
            ["", "0,1", "2,3"],
        )
        self.assertEqual(plan.commands[1].env["CUDA_VISIBLE_DEVICES"], "4,5")
        for service in plan.services[1:]:
            argv = service.command.argv
            self.assertEqual(argv[argv.index("--context-length") + 1], "2055")

    def test_managed_local_plan_rejects_split_or_existing_runtime(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = _managed_config(os.path.join(root, "attempt"))
            with self.assertRaisesRegex(ValueError, "only --role auto"):
                build_launch_plan(
                    cfg,
                    config_path="run.yaml",
                    requested_role="producer",
                    env={},
                )
            distributed = {
                "RANK": "0",
                "WORLD_SIZE": "2",
                "LOCAL_RANK": "0",
                "MASTER_ADDR": "127.0.0.1",
                "MASTER_PORT": "29500",
            }
            with self.assertRaisesRegex(ValueError, "existing torchrun"):
                build_launch_plan(cfg, config_path="run.yaml", env=distributed)

            os.makedirs(cfg.deployment.disaggregated.control_dir)
            with self.assertRaisesRegex(ValueError, "fresh control_dir"):
                build_launch_plan(cfg, config_path="run.yaml", env={})

    def test_managed_local_role_children_become_workers_without_recursion(self):
        with tempfile.TemporaryDirectory() as root:
            control_dir = os.path.join(root, "attempt")
            cfg = _managed_config(control_dir)
            with mock.patch(
                "specforge.training.capture_contract.resolve_server_capture_contract",
                return_value=CAPTURE_CONTRACT,
            ):
                parent = build_launch_plan(
                    cfg,
                    config_path="run.yaml",
                    worker_prefix=("specforge",),
                    torchrun_prefix=("torchrun",),
                    env={},
                )
            os.makedirs(os.path.join(control_dir, "logs"))

            # Children reuse the supervisor's resolution instead of reprobing.
            producer = build_launch_plan(
                cfg,
                config_path="run.yaml",
                requested_role="producer",
                env=parent.commands[0].env,
                rdma_device_resolver=_unexpected_rdma_devices,
            )
            self.assertEqual((producer.kind, producer.role), ("worker", "producer"))
            self.assertEqual(
                producer.worker_env["MOONCAKE_RDMA_DEVICES"], FAKE_RDMA_DEVICES
            )

            consumer_env = {
                **parent.commands[1].env,
                "RANK": "0",
                "WORLD_SIZE": "2",
                "LOCAL_RANK": "0",
                "MASTER_ADDR": "127.0.0.1",
                "MASTER_PORT": "29500",
            }
            consumer = build_launch_plan(
                cfg,
                config_path="run.yaml",
                requested_role="consumer",
                env=consumer_env,
                rdma_device_resolver=_unexpected_rdma_devices,
            )
            self.assertEqual((consumer.kind, consumer.role), ("worker", "consumer"))
            self.assertEqual(consumer.worker_env["MOONCAKE_PROTOCOL"], "rdma")
            self.assertEqual(
                consumer.worker_env["MOONCAKE_RDMA_DEVICES"], FAKE_RDMA_DEVICES
            )

            for role in ("producer", "consumer"):
                with self.subTest(projected_role=role):
                    projected = _config_for_role(cfg, role)
                    self.assertEqual(projected.training.role, role)
                    self.assertIsNone(projected.deployment.disaggregated.managed_local)

    def test_online_disaggregation_forces_server_owned_client_segments(self):
        raw = _config(mode="disaggregated").model_dump()
        raw["deployment"]["disaggregated"]["producer_segment_size"] = 4096
        config = Config.model_validate(raw)
        plan = build_launch_plan(
            config,
            config_path="run.yaml",
            env={
                **MOONCAKE_ENV,
                "DISAGG_CLIENT_SEGMENT_SIZE": "8192",
            },
        )
        self.assertEqual(plan.commands[0].env["DISAGG_CLIENT_SEGMENT_SIZE"], "0")
        self.assertEqual(plan.commands[1].env["DISAGG_CLIENT_SEGMENT_SIZE"], "0")

    def test_offline_mooncake_uses_role_specific_segment_ownership(self):
        config = _offline_disaggregated_config(producer_segment_size=4096)
        plan = build_launch_plan(
            config,
            config_path="run.yaml",
            env=MOONCAKE_ENV,
        )
        self.assertEqual(plan.commands[0].env["DISAGG_CLIENT_SEGMENT_SIZE"], "4096")
        self.assertEqual(plan.commands[1].env["DISAGG_CLIENT_SEGMENT_SIZE"], "0")

    def test_offline_mooncake_producer_requires_a_positive_segment(self):
        config = _offline_disaggregated_config()
        with self.assertRaisesRegex(ValueError, "positive.*producer_segment_size"):
            build_launch_plan(
                config,
                config_path="run.yaml",
                requested_role="producer",
                env=MOONCAKE_ENV,
            )

        fallback = build_launch_plan(
            config,
            config_path="run.yaml",
            requested_role="producer",
            env={**MOONCAKE_ENV, "MOONCAKE_GLOBAL_SEGMENT_SIZE": "8192"},
        )
        self.assertEqual(fallback.worker_env["DISAGG_CLIENT_SEGMENT_SIZE"], "8192")

    def test_offline_shared_directory_does_not_set_mooncake_segments(self):
        plan = build_launch_plan(
            _offline_disaggregated_config(backend="shared_dir"),
            config_path="run.yaml",
            env={},
        )
        for command in plan.commands:
            self.assertNotIn("DISAGG_CLIENT_SEGMENT_SIZE", command.env)
            self.assertNotIn("DISAGG_CLIENT_BUFFER_SIZE", command.env)

    def test_capture_server_urls_are_required_only_for_producers(self):
        raw = _config(mode="disaggregated").model_dump()
        raw["deployment"]["disaggregated"]["server_urls"] = []
        cfg = Config.model_validate(raw)
        with self.assertRaisesRegex(ValueError, "requires server URLs"):
            build_launch_plan(
                cfg,
                config_path="run.yaml",
                requested_role="producer",
                env=MOONCAKE_ENV,
            )
        consumer = build_launch_plan(
            cfg,
            config_path="run.yaml",
            requested_role="consumer",
            env=MOONCAKE_ENV,
        )
        self.assertEqual(consumer.role, "consumer")

    def test_multi_node_auto_fails_instead_of_remote_spawning(self):
        cfg = _config(mode="disaggregated", nproc=2, nnodes=2)
        with self.assertRaisesRegex(ValueError, "one trainer node only"):
            build_launch_plan(
                cfg,
                config_path="run.yaml",
                node_rank=0,
                env=MOONCAKE_ENV,
            )

    def test_multi_node_producer_ignores_scheduler_node_rank(self):
        plan = build_launch_plan(
            _config(mode="disaggregated", nproc=2, nnodes=2),
            config_path="run.yaml",
            requested_role="producer",
            env={**MOONCAKE_ENV, "NODE_RANK": "99"},
        )
        self.assertEqual((plan.kind, plan.role), ("worker", "producer"))

    def test_multi_node_consumer_requires_rank_before_database_checks(self):
        with self.assertRaisesRegex(ValueError, "requires --node-rank"):
            build_launch_plan(
                _config(mode="disaggregated", nproc=2, nnodes=2),
                config_path="run.yaml",
                requested_role="consumer",
                env=MOONCAKE_ENV,
            )

    def test_multi_node_resume_checks_ledger_only_on_rank_zero_node(self):
        raw = _config(mode="disaggregated", nproc=2, nnodes=2).model_dump()
        raw["training"]["resume_from"] = "/shared/checkpoints/latest"
        distributed = {
            "RANK": "2",
            "WORLD_SIZE": "4",
            "LOCAL_RANK": "0",
            "MASTER_ADDR": "trainer-0",
            "MASTER_PORT": "29500",
        }

        plan = build_launch_plan(
            Config.model_validate(raw),
            config_path="run.yaml",
            requested_role="consumer",
            env={**distributed, **MOONCAKE_ENV},
        )

        self.assertEqual((plan.kind, plan.role), ("worker", "consumer"))

    def test_partial_distributed_environment_fails_before_launch(self):
        with self.assertRaisesRegex(ValueError, "environment is incomplete"):
            build_launch_plan(_config(), config_path="run.yaml", env={"RANK": "0"})

    def test_multi_rank_torchrun_rejects_duplicate_producers(self):
        distributed = {
            "RANK": "0",
            "WORLD_SIZE": "2",
            "LOCAL_RANK": "0",
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": "29500",
        }
        with self.assertRaisesRegex(ValueError, "direct single process"):
            build_launch_plan(
                _config(mode="disaggregated", nproc=2),
                config_path="run.yaml",
                requested_role="producer",
                env={**distributed, **MOONCAKE_ENV},
            )

    def test_online_database_freshness_and_resume_are_checked(self):
        with tempfile.TemporaryDirectory() as root:
            cfg = _config(mode="disaggregated")
            raw = cfg.model_dump()
            raw["deployment"]["disaggregated"]["control_dir"] = root
            cfg = Config.model_validate(raw)
            database = os.path.join(root, "consumer.sqlite")
            open(database, "a", encoding="utf-8").close()
            with self.assertRaisesRegex(ValueError, "fresh attempt path"):
                build_launch_plan(
                    cfg,
                    config_path="run.yaml",
                    requested_role="consumer",
                    env=MOONCAKE_ENV,
                )

            raw = cfg.model_dump()
            raw["training"]["resume_from"] = os.path.join(root, "latest")
            resumed = Config.model_validate(raw)
            plan = build_launch_plan(
                resumed,
                config_path="run.yaml",
                env=MOONCAKE_ENV,
            )
            self.assertEqual(plan.role, "consumer")

            os.remove(database)
            with self.assertRaisesRegex(ValueError, "retained metadata database"):
                build_launch_plan(
                    resumed,
                    config_path="run.yaml",
                    requested_role="consumer",
                    env=MOONCAKE_ENV,
                )

    def test_unnamed_runtime_refuses_an_fsdp_checkpoint_before_a_worker_starts(self):
        """A consumer that fails after it starts costs the attempt its captures."""
        with tempfile.TemporaryDirectory() as root:
            checkpoint = os.path.join(root, "run-step10")
            os.makedirs(checkpoint)
            state = os.path.join(checkpoint, "training_state.pt")
            open(os.path.join(root, "consumer.sqlite"), "a", encoding="utf-8").close()
            raw = _config(mode="disaggregated").model_dump()
            raw["deployment"]["disaggregated"]["control_dir"] = root
            raw["training"]["resume_from"] = checkpoint

            def plan(runtime):
                raw["training"]["runtime"] = runtime
                return build_launch_plan(
                    Config.model_validate(raw), config_path="run.yaml", env=MOONCAKE_ENV
                )

            # A plan renders on a host without the checkpoint: the trainer reads it.
            raw["training"]["resume_from"] = os.path.join(root, "on-another-host")
            self.assertEqual(plan(None).role, "consumer")
            raw["training"]["resume_from"] = checkpoint

            # {}: a checkpoint older than the recorded runtime
            for recorded in ({"runtime": "fsdp"}, {}):
                torch.save(recorded, state)
                with self.assertRaisesRegex(ValueError, "runtime=fsdp to continue"):
                    plan(None)
                self.assertEqual(plan("fsdp").role, "consumer")
                self.assertEqual(plan("fsdp2").role, "consumer")
            torch.save({"runtime": "fsdp2"}, state)
            self.assertEqual(plan(None).role, "consumer")

    def test_online_disaggregated_schema_rejects_shared_directory_store(self):
        raw = _config(mode="disaggregated").model_dump()
        raw["deployment"]["disaggregated"]["backend"] = "shared_dir"
        raw["deployment"]["disaggregated"]["store_root"] = "/shared/features"
        with self.assertRaisesRegex(ValidationError, "backend=mooncake"):
            Config.model_validate(raw)

    def test_deployment_server_url_override_updates_canonical_view(self):
        cfg = _config(mode="disaggregated")
        updated = apply_overrides(
            cfg,
            ["deployment.disaggregated.server_urls=[http://new-capture:31000]"],
        )
        self.assertEqual(
            updated.deployment.disaggregated.server_urls,
            ["http://new-capture:31000"],
        )

    def test_deployment_round_trip_survives_unrelated_overrides(self):
        cfg = _config(mode="disaggregated")
        self.assertEqual(Config.model_validate(cfg.model_dump()), cfg)
        updated = apply_overrides(cfg, ["training.batch_size=2"])
        self.assertEqual(
            updated.deployment.disaggregated.server_urls,
            cfg.deployment.disaggregated.server_urls,
        )

    def test_cli_plan_is_json_and_does_not_execute(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "run.json")
            raw = _config(nproc=2).model_dump(mode="json")
            with open(path, "w", encoding="utf-8") as stream:
                json.dump(raw, stream)
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch("specforge.launch_plan.run_commands") as run,
                mock.patch("builtins.print") as output,
            ):
                self.assertEqual(main(["train", "-c", path, "--plan"]), 0)
            run.assert_not_called()
            rendered = output.call_args.args[0]
            payload = json.loads(rendered)
            self.assertEqual(payload["kind"], "command")
            self.assertEqual(set(payload), {"kind", "role", "commands", "worker_env"})
            self.assertNotIn("--plan", payload["commands"][0]["argv"])

    def test_cli_plan_warns_when_managed_rdma_devices_do_not_resolve(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "run.json")
            raw = Config.model_validate(
                _managed_raw(os.path.join(root, "attempt"))
            ).model_dump(mode="json")
            raw["deployment"]["disaggregated"]["server_capture"] = "plugin"
            with open(path, "w", encoding="utf-8") as stream:
                json.dump(raw, stream)
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                # A host without HCAs, such as a laptop.
                mock.patch(
                    "specforge.launch_plan.resolve_rdma_devices",
                    side_effect=functools.partial(
                        mooncake_rdma.resolve_rdma_devices, root=root
                    ),
                ),
                mock.patch(
                    "specforge.training.capture_contract."
                    "resolve_server_capture_contract",
                    return_value=CAPTURE_CONTRACT,
                ),
                mock.patch("specforge.launch_plan.run_commands") as run,
                mock.patch("builtins.print") as output,
                mock.patch("click.echo") as warning,
            ):
                self.assertEqual(main(["train", "-c", path, "--plan"]), 0)
        run.assert_not_called()
        payload = json.loads(output.call_args.args[0])
        self.assertEqual(payload["kind"], "managed_supervisor")
        error = payload["managed_rdma_error"]
        self.assertIn("no usable RDMA device was found on this host", error)
        warning.assert_called_once_with(f"warning: {error}", err=True)

    def test_cli_plan_warns_when_auto_capture_does_not_resolve(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "run.json")
            raw = Config.model_validate(
                _managed_raw(os.path.join(root, "attempt"), protocol="tcp")
            ).model_dump(mode="json")
            with open(path, "w", encoding="utf-8") as stream:
                json.dump(raw, stream)
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                # A host without the capture server's SGLang, such as a laptop.
                mock.patch(
                    "specforge.launch_plan._missing_capture_modules",
                    side_effect=lambda command, modules: list(modules),
                ),
                mock.patch(
                    "specforge.training.capture_contract."
                    "resolve_server_capture_contract",
                    return_value=CAPTURE_CONTRACT,
                ),
                mock.patch("specforge.launch_plan.run_commands") as run,
                mock.patch("builtins.print") as output,
                mock.patch("click.echo") as warning,
            ):
                self.assertEqual(main(["train", "-c", path, "--plan"]), 0)
        run.assert_not_called()
        payload = json.loads(output.call_args.args[0])
        self.assertEqual(payload["server_capture"], "auto")
        error = payload["server_capture_error"]
        self.assertIn("found no capture backend for capture-server-0", error)
        warning.assert_called_once_with(
            f"warning: {error}; the capture servers are shown without capture flags",
            err=True,
        )

    def test_cli_producer_projection_preserves_canonical_consumer_state(self):
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "run.json")
            raw = _config(mode="disaggregated").model_dump(mode="json")
            state_dir = os.path.join(root, "consumer-state")
            raw["deployment"]["disaggregated"]["consumer_state_dir"] = state_dir
            raw["profiling"]["enabled"] = True
            with open(path, "w", encoding="utf-8") as stream:
                json.dump(raw, stream)

            with (
                mock.patch.dict(os.environ, MOONCAKE_ENV, clear=True),
                mock.patch("specforge.cli._train", return_value=0) as train,
            ):
                self.assertEqual(
                    main(["train", "-c", path, "--role", "producer"]),
                    0,
                )

            projected = train.call_args.args[0]
            self.assertEqual(projected.config.training.role, "producer")
            self.assertEqual(
                projected.config.deployment.disaggregated.consumer_state_dir,
                state_dir,
            )
            self.assertFalse(projected.config.profiling.enabled)
            self.assertEqual(projected.algorithm.name, ALGORITHM.name)

    def test_plan_redacts_secret_overrides(self):
        plan = build_launch_plan(
            _config(nproc=2),
            config_path="run.yaml",
            overrides=("tracking.wandb_key=top-secret",),
            worker_prefix=("specforge",),
            torchrun_prefix=("torchrun",),
            env={},
        )
        rendered = plan.render()
        self.assertNotIn("top-secret", rendered)
        self.assertIn("tracking.wandb_key=<redacted>", rendered)

        url_plan = build_launch_plan(
            _config(nproc=2),
            config_path="run.yaml",
            overrides=("tracking.mlflow_tracking_uri=https://user:pass@mlflow.test/a",),
            worker_prefix=("specforge",),
            torchrun_prefix=("torchrun",),
            env={},
        )
        rendered = url_plan.render()
        self.assertNotIn("user:pass", rendered)
        self.assertIn("<redacted>@mlflow.test", rendered)

        malformed_port = build_launch_plan(
            _config(nproc=2),
            config_path="run.yaml",
            overrides=(
                "tracking.mlflow_tracking_uri=https://user:pass@mlflow.test:bad/a",
            ),
            worker_prefix=("specforge",),
            torchrun_prefix=("torchrun",),
            env={},
        ).render()
        self.assertNotIn("user:pass", malformed_port)

    def test_explicit_both_rejects_consumer_only_resume(self):
        cfg = _config(mode="disaggregated")
        raw = cfg.model_dump()
        raw["training"]["resume_from"] = "/checkpoint/latest"
        cfg = Config.model_validate(raw)
        with self.assertRaisesRegex(ValueError, "--role consumer"):
            build_launch_plan(
                cfg,
                config_path="run.yaml",
                requested_role="both",
                env=MOONCAKE_ENV,
            )

    def test_managed_supervisor_starts_services_by_phase_and_stops_in_reverse(self):
        events = []
        mooncake = _FakeProcess([None], label="mooncake", events=events)
        capture = _FakeProcess([None], label="capture", events=events)
        producer = _FakeProcess([0], label="producer", events=events)
        consumer = _FakeProcess([0], label="consumer", events=events)
        processes = iter((mooncake, capture, producer, consumer))
        with tempfile.TemporaryDirectory() as parent:
            plan = _managed_plan(os.path.join(parent, "attempt"))

            def ready(service, _process, started):
                events.append(f"ready:{service.command.label}")
                if service.command.label == "mooncake":
                    self.assertEqual(len(started), 1)
                else:
                    self.assertEqual(len(started), 2)

            with mock.patch(
                "specforge.launch_plan.os.killpg", side_effect=ProcessLookupError
            ):
                status = run_commands(
                    plan,
                    popen=lambda *_args, **_kwargs: next(processes),
                    managed_preflight=lambda _plan: None,
                    readiness_waiter=ready,
                )

        self.assertEqual(status, 0)
        self.assertEqual(events[:2], ["ready:mooncake", "ready:capture-server-0"])
        self.assertLess(
            events.index("terminate:capture"), events.index("terminate:mooncake")
        )

    def test_managed_supervisor_service_failure_stops_both_roles(self):
        mooncake = _FakeProcess([None])
        capture = _FakeProcess([7])
        producer = _FakeProcess([None])
        consumer = _FakeProcess([None])
        processes = iter((mooncake, capture, producer, consumer))
        with tempfile.TemporaryDirectory() as parent:
            plan = _managed_plan(os.path.join(parent, "attempt"))
            with mock.patch(
                "specforge.launch_plan.os.killpg", side_effect=ProcessLookupError
            ):
                status = run_commands(
                    plan,
                    popen=lambda *_args, **_kwargs: next(processes),
                    managed_preflight=lambda _plan: None,
                    readiness_waiter=lambda *_args: None,
                )
        self.assertEqual(status, 7)
        self.assertTrue(producer.terminated)
        self.assertTrue(consumer.terminated)
        self.assertTrue(mooncake.terminated)

    def test_managed_supervisor_allows_a_clean_producer_to_finish_early(self):
        mooncake = _FakeProcess([None])
        capture = _FakeProcess([None])
        producer = _FakeProcess([0])
        consumer = _FakeProcess([None, 0])
        processes = iter((mooncake, capture, producer, consumer))
        with tempfile.TemporaryDirectory() as parent:
            plan = _managed_plan(os.path.join(parent, "attempt"))
            with mock.patch(
                "specforge.launch_plan.os.killpg", side_effect=ProcessLookupError
            ):
                status = run_commands(
                    plan,
                    popen=lambda *_args, **_kwargs: next(processes),
                    managed_preflight=lambda _plan: None,
                    readiness_waiter=lambda *_args: None,
                )

        self.assertEqual(status, 0)
        self.assertFalse(consumer.terminated)
        self.assertTrue(mooncake.terminated)

    def test_managed_supervisor_signal_cleans_roles_and_services(self):
        handlers = {}
        events = []
        cleanup_handlers = []

        def set_signal(signum, handler):
            previous = handlers.get(signum, signal.SIG_DFL)
            handlers[signum] = handler
            return previous

        class SignalProcess(_FakeProcess):
            def __init__(self):
                super().__init__([None])
                self.sent = False

            def poll(self):
                if not self.sent:
                    self.sent = True
                    handlers[signal.SIGTERM](signal.SIGTERM, None)
                return super().poll()

        class CleanupProcess(_FakeProcess):
            def terminate(self):
                cleanup_handlers.append(handlers[signal.SIGTERM])
                super().terminate()

        mooncake = _FakeProcess([None], label="mooncake", events=events)
        capture = _FakeProcess([None], label="capture", events=events)
        producer = SignalProcess()
        consumer = CleanupProcess([None])
        processes = iter((mooncake, capture, producer, consumer))
        with tempfile.TemporaryDirectory() as parent:
            plan = _managed_plan(os.path.join(parent, "attempt"))
            with (
                mock.patch(
                    "specforge.launch_plan.signal.signal", side_effect=set_signal
                ),
                mock.patch(
                    "specforge.launch_plan.os.killpg", side_effect=ProcessLookupError
                ),
            ):
                status = run_commands(
                    plan,
                    popen=lambda *_args, **_kwargs: next(processes),
                    managed_preflight=lambda _plan: None,
                    readiness_waiter=lambda *_args: None,
                )

        self.assertEqual(status, 128 + signal.SIGTERM)
        self.assertTrue(producer.terminated)
        self.assertTrue(consumer.terminated)
        self.assertEqual(cleanup_handlers, [signal.SIG_IGN])
        self.assertLess(
            events.index("terminate:capture"), events.index("terminate:mooncake")
        )

    def test_managed_supervisor_cleans_services_after_readiness_failure(self):
        mooncake = _FakeProcess([None])
        capture = _FakeProcess([None])
        processes = iter((mooncake, capture))
        with tempfile.TemporaryDirectory() as parent:
            plan = _managed_plan(os.path.join(parent, "attempt"))

            def ready(service, *_args):
                if service.command.label.startswith("capture"):
                    raise TimeoutError("capture timeout")

            with (
                mock.patch(
                    "specforge.launch_plan.os.killpg", side_effect=ProcessLookupError
                ),
                self.assertRaisesRegex(TimeoutError, "capture timeout"),
            ):
                run_commands(
                    plan,
                    popen=lambda *_args, **_kwargs: next(processes),
                    managed_preflight=lambda _plan: None,
                    readiness_waiter=ready,
                )
        self.assertTrue(mooncake.terminated)
        self.assertTrue(capture.terminated)

    def test_readiness_failure_cleans_descendants_of_exited_service_leader(self):
        mooncake = _FakeProcess([None])
        capture = _FakeProcess([7])
        processes = iter((mooncake, capture))
        signals = []

        def ready(service, process, _started):
            if service.command.label.startswith("capture"):
                self.assertEqual(7, process.poll())
                raise RuntimeError("capture exited during readiness")

        def killpg(pgid, signum):
            signals.append((pgid, signum))
            if signum == 0:
                raise ProcessLookupError

        with tempfile.TemporaryDirectory() as parent:
            original = _managed_plan(os.path.join(parent, "attempt"))
            plan = LaunchPlan(
                **{
                    **original.__dict__,
                    "shutdown_grace_s": 0,
                }
            )
            with (
                mock.patch("specforge.launch_plan.os.killpg", side_effect=killpg),
                self.assertRaisesRegex(
                    RuntimeError,
                    "capture exited during readiness",
                ),
            ):
                run_commands(
                    plan,
                    popen=lambda *_args, **_kwargs: next(processes),
                    managed_preflight=lambda _plan: None,
                    readiness_waiter=ready,
                )

        self.assertIn((capture.pid, signal.SIGTERM), signals)
        self.assertIn((mooncake.pid, signal.SIGTERM), signals)

    @mock.patch("specforge.launch_plan._missing_capture_modules", return_value=[])
    def test_managed_preflight_rejects_an_occupied_port_before_spawning(
        self, _capture_modules
    ):
        with tempfile.TemporaryDirectory() as parent:
            root = os.path.join(parent, "attempt")
            port = 30000
            plan = _managed_plan(root)
            plan = LaunchPlan(
                **{
                    **plan.__dict__,
                    "managed_ports": (port,),
                }
            )
            port_probe = mock.MagicMock()
            port_probe.__enter__.return_value = port_probe
            port_probe.bind.side_effect = OSError("occupied")
            with (
                mock.patch(
                    "specforge.launch_plan.shutil.which",
                    return_value="/usr/bin/mooncake_master",
                ),
                mock.patch(
                    "specforge.launch_plan.importlib.util.find_spec",
                    return_value=object(),
                ),
                mock.patch(
                    "specforge.launch_plan.socket.socket", return_value=port_probe
                ),
                self.assertRaisesRegex(RuntimeError, "is unavailable"),
            ):
                run_commands(plan, popen=mock.Mock())

    def test_managed_preflight_requires_the_selected_capture_backend(self):
        cases = (
            ("plugin", "specforge_sglang_capture", "specforge-sglang-capture plugin"),
            ("plugin", "sglang.srt.managers.deferred_output", "deferred_output"),
        )
        for server_capture, missing, message in cases:
            with (
                self.subTest(server_capture=server_capture, missing=missing),
                tempfile.TemporaryDirectory() as parent,
            ):
                plan = _managed_plan(os.path.join(parent, "attempt"))
                plan = LaunchPlan(**{**plan.__dict__, "server_capture": server_capture})
                with (
                    mock.patch(
                        "specforge.launch_plan.shutil.which",
                        return_value="/usr/bin/mooncake_master",
                    ),
                    mock.patch(
                        "specforge.launch_plan.importlib.util.find_spec",
                        side_effect=lambda name: None if name == missing else object(),
                    ),
                    self.assertRaisesRegex(RuntimeError, message),
                ):
                    run_commands(plan, popen=mock.Mock())

    def test_managed_preflight_checks_the_capture_python_environment(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent)
            python = root / "capture-python"
            python.symlink_to(sys.executable)
            packages = root / "packages"
            for name in (
                "mooncake/store",
                "specforge_sglang_capture",
                "sglang/srt/model_executor/forward_observer",
                "sglang/srt/managers/deferred_output",
            ):
                package = packages / name
                package.mkdir(parents=True, exist_ok=True)
                (package / "__init__.py").touch()
            (packages / "sglang" / "__init__.py").write_text(
                "import os\n"
                "assert os.environ['SPECFORGE_SPEC_CAPTURE'] == '0'\n"
                "assert os.environ['CUDA_VISIBLE_DEVICES'] == ''\n"
            )
            deferred_output = packages / "sglang/srt/managers/deferred_output"
            (deferred_output / "__init__.py").write_text(
                "class ResponseCompletion:\n    pass\n"
            )
            plan = _managed_plan(str(root / "attempt"))
            mooncake, capture = plan.services
            capture = replace(
                capture,
                command=CommandSpec(
                    capture.command.label,
                    (str(python), "-m", "sglang.launch_server"),
                    {
                        "PYTHONPATH": str(packages),
                        "SPECFORGE_SPEC_CAPTURE": "1",
                        "CUDA_VISIBLE_DEVICES": "0",
                    },
                ),
            )
            plan = replace(
                plan,
                services=(mooncake, capture),
                managed_ports=(),
                server_capture="plugin",
            )
            with (
                mock.patch(
                    "specforge.launch_plan.shutil.which", return_value="mooncake_master"
                ),
                mock.patch(
                    "specforge.launch_plan.importlib.util.find_spec",
                    return_value=object(),
                ),
                mock.patch(
                    "specforge.launch_plan._module_available",
                    side_effect=AssertionError("must inspect the capture interpreter"),
                ),
            ):
                _managed_preflight(plan)
                # The earlier deferred-output revision lacks the completion API.
                (deferred_output / "__init__.py").write_text(
                    "class DeferredOutputSource:\n    pass\n"
                )
                with self.assertRaisesRegex(
                    RuntimeError, "capture-python.*deferred_output:ResponseCompletion"
                ):
                    _managed_preflight(plan)
                shutil.rmtree(deferred_output)
                with self.assertRaisesRegex(
                    RuntimeError, "capture-python.*deferred_output"
                ):
                    _managed_preflight(plan)
                python.unlink()
                with self.assertRaisesRegex(RuntimeError, "python_executable"):
                    _managed_preflight(plan)

    def _rdma_plan(self, root, *, server_env=None, memlock_bytes=None, protocol="rdma"):
        plan = _managed_plan(root)
        mooncake, capture = plan.services
        env = {
            "MOONCAKE_PROTOCOL": protocol,
            "MOONCAKE_RDMA_DEVICES": "mlx5_0",
            **(server_env or {}),
        }
        capture = ServiceSpec(
            CommandSpec(capture.command.label, capture.command.argv, env),
            capture.readiness,
            capture.log_path,
            capture.phase,
        )
        return LaunchPlan(
            **{
                **plan.__dict__,
                "services": (mooncake, capture),
                "managed_rdma_memlock_bytes": memlock_bytes,
            }
        )

    def _run_preflight(self, plan):
        popen = mock.Mock()
        with (
            mock.patch(
                "specforge.launch_plan.shutil.which",
                return_value="/usr/bin/mooncake_master",
            ),
            mock.patch(
                "specforge.launch_plan.importlib.util.find_spec",
                return_value=object(),
            ),
        ):
            try:
                run_commands(plan, popen=popen)
            finally:
                popen.assert_not_called()

    @mock.patch("specforge.launch_plan._missing_capture_modules", return_value=[])
    def test_managed_preflight_rejects_mooncake_tcp_overrides(self, _capture_modules):
        with (
            tempfile.TemporaryDirectory() as parent,
            mock.patch(
                "specforge.launch_plan.resolve_rdma_devices",
                side_effect=functools.partial(
                    mooncake_rdma.resolve_rdma_devices, root=parent
                ),
            ),
        ):
            FakeHost(parent).add("mlx5_0")
            root = os.path.join(parent, "attempt")
            with mock.patch.dict(os.environ, {"MC_FORCE_TCP": "1"}, clear=True):
                with self.assertRaisesRegex(
                    RuntimeError,
                    r"Mooncake RDMA is selected, but the capture-server-0 "
                    r"environment sets MC_FORCE_TCP='1' \(installs the TCP "
                    r"transport\)\. Unset it, or, to use TCP, set "
                    r"managed_local\.mooncake\.protocol: tcp\.",
                ):
                    self._run_preflight(self._rdma_plan(root))
            with mock.patch.dict(os.environ, {}, clear=True):
                with self.assertRaisesRegex(RuntimeError, "MC_USE_TENT='1'"):
                    self._run_preflight(
                        self._rdma_plan(root, server_env={"MC_USE_TENT": "1"})
                    )
            for environ, plan in (
                ({"MC_MS_AUTO_DISC": "0"}, self._rdma_plan(root)),
                ({"MC_TE_FILTERS": "mlx5_0,mlx5_1"}, self._rdma_plan(root)),
                # TCP stacks ignore every RDMA switch.
                (
                    {"MC_FORCE_TCP": "1", "MC_TE_FILTERS": "mlx5_9"},
                    self._rdma_plan(root, protocol="tcp"),
                ),
                ({"MC_FORCE_TCP": "1"}, _managed_plan(root)),
            ):
                with (
                    self.subTest(environ=environ),
                    mock.patch.dict(os.environ, environ, clear=True),
                ):
                    _managed_rdma_preflight(plan)
            with mock.patch.dict(os.environ, {"MC_MS_AUTO_DISC": "1"}, clear=True):
                with self.assertRaisesRegex(RuntimeError, "MC_MS_AUTO_DISC='1'"):
                    _managed_rdma_preflight(self._rdma_plan(root))
            # A server's own whitelist would silently shrink the rendered list.
            with mock.patch.dict(os.environ, {}, clear=True):
                with self.assertRaisesRegex(
                    RuntimeError,
                    r"capture-server-0 environment sets MC_TE_FILTERS='mlx5_1' "
                    r"\(Mooncake skips mlx5_0 of the RDMA device list without a "
                    r"warning\)",
                ):
                    _managed_rdma_preflight(
                        self._rdma_plan(root, server_env={"MC_TE_FILTERS": "mlx5_1"})
                    )

    def test_managed_preflight_reprobes_final_capture_environment(self):
        with (
            tempfile.TemporaryDirectory() as root,
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch(
                "specforge.launch_plan.resolve_rdma_devices",
                side_effect=functools.partial(
                    mooncake_rdma.resolve_rdma_devices, root=root
                ),
            ),
            mock.patch("specforge.launch_plan.memlock_shortfall", return_value=None),
        ):
            host = FakeHost(root)
            host.add(
                "mlx5_0",
                other_ports=[("2", "1: DOWN"), ("3", "4: ACTIVE")],
                gids=[("IB/RoCE v1", "eth0", "0000:0000:0000:0001")],
            )
            for server_env, error in (
                ({"MC_IB_PORT": "2"}, "port 2 is not ACTIVE"),
                ({"MC_GID_INDEX": "1"}, "no GID at index 1"),
                ({"NCCL_IB_GID_INDEX": "1"}, "no GID at index 1"),
                ({"MC_IB_PORT": "3"}, None),
                ({"MC_GID_INDEX": "0"}, None),
            ):
                with self.subTest(server_env=server_env):
                    raw = _managed_raw(protocol="rdma", rdma_devices="mlx5_0")
                    raw["deployment"]["disaggregated"]["managed_local"][
                        "capture_servers"
                    ][0]["env"] = server_env
                    plan = _build_managed(raw)
                    self.assertIsNone(plan.managed_rdma_error)
                    if error is None:
                        _managed_rdma_preflight(plan)
                    else:
                        with self.assertRaisesRegex(RuntimeError, error) as raised:
                            _managed_rdma_preflight(plan)
                        self.assertIn("capture-server-0", str(raised.exception))

            # Match _spawn_command: a child override wins, and None removes an
            # inherited switch instead of passing it to the resolver.
            with mock.patch.dict(os.environ, {"MC_IB_PORT": "2"}):
                for value in ("3", None):
                    with self.subTest(port_override=value):
                        _managed_rdma_preflight(
                            self._rdma_plan(root, server_env={"MC_IB_PORT": value})
                        )
                with self.assertRaisesRegex(RuntimeError, "port 2 is not ACTIVE"):
                    _managed_rdma_preflight(self._rdma_plan(root))

    @mock.patch("specforge.launch_plan._missing_capture_modules", return_value=[])
    def test_managed_preflight_requires_memlock_for_rdma_registration(
        self, _capture_modules
    ):
        with (
            tempfile.TemporaryDirectory() as parent,
            mock.patch(
                "specforge.launch_plan.resolve_rdma_devices",
                side_effect=functools.partial(
                    mooncake_rdma.resolve_rdma_devices, root=parent
                ),
            ),
        ):
            FakeHost(parent).add("mlx5_0")
            host = os.path.join(parent, "host")
            os.makedirs(os.path.join(host, "proc", "self"))
            with open(
                os.path.join(host, "proc", "self", "status"), "w", encoding="utf-8"
            ) as status:
                status.write("CapEff:\t0000000000000000\n")
            shortfall = mock.patch(
                "specforge.launch_plan.memlock_shortfall",
                side_effect=functools.partial(
                    mooncake_rdma.memlock_shortfall, root=host
                ),
            )
            plan = self._rdma_plan(
                os.path.join(parent, "attempt"), memlock_bytes=1 << 30
            )
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                shortfall,
                mock.patch.object(
                    mooncake_rdma.resource, "getrlimit", return_value=(65536, 65536)
                ),
            ):
                with self.assertRaises(RuntimeError) as raised:
                    self._run_preflight(plan)
            self.assertEqual(
                str(raised.exception),
                "managed_local Mooncake RDMA registers up to 1073741824 bytes "
                "(1.0 GiB) of host memory in one process (every host buffer once "
                "per selected HCA), but RLIMIT_MEMLOCK is 65536 bytes and this "
                "process lacks CAP_IPC_LOCK; owned processes inherit both. Raise "
                "the limit before launching (ulimit -l unlimited; in a container "
                "--ulimit memlock=-1 or --cap-add IPC_LOCK), or, to use TCP, set "
                "managed_local.mooncake.protocol: tcp.",
            )
            unlimited = mooncake_rdma.resource.RLIM_INFINITY
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                shortfall,
                mock.patch.object(
                    mooncake_rdma.resource,
                    "getrlimit",
                    return_value=(unlimited, unlimited),
                ),
            ):
                _managed_rdma_preflight(plan)
            with mock.patch.object(mooncake_rdma.resource, "getrlimit") as getrlimit:
                _managed_rdma_preflight(_managed_plan(os.path.join(parent, "tcp")))
            getrlimit.assert_not_called()

    def test_managed_plan_defers_the_trainer_liger_import_check(self):
        with mock.patch(
            "specforge.training.model_loading.preflight_draft_kernels"
        ) as resolve:
            plan = _build_managed(_managed_raw("/unused"))
            resolve.assert_not_called()
            self.assertEqual(len(plan.preflight_checks), 1)
            plan.preflight_checks[0]()
            resolve.assert_called_once()

    @mock.patch("specforge.launch_plan._missing_capture_modules", return_value=[])
    def test_managed_preflight_runs_trainer_checks_before_spawning(
        self, _capture_modules
    ):
        with tempfile.TemporaryDirectory() as parent:
            root = os.path.join(parent, "attempt")
            check = mock.Mock(side_effect=ImportError("liger missing"))
            plan = LaunchPlan(
                **{
                    **_managed_plan(root).__dict__,
                    "managed_ports": (),
                    "preflight_checks": (check,),
                }
            )
            popen = mock.Mock()
            with (
                mock.patch(
                    "specforge.launch_plan.shutil.which",
                    return_value="/usr/bin/mooncake_master",
                ),
                mock.patch(
                    "specforge.launch_plan.importlib.util.find_spec",
                    return_value=object(),
                ),
                self.assertRaisesRegex(ImportError, "liger missing"),
            ):
                run_commands(plan, popen=popen)
            check.assert_called_once_with()
            popen.assert_not_called()
            self.assertFalse(os.path.exists(root))

    def test_supervisor_runs_trainer_checks_before_spawning_either_role(self):
        popen = mock.Mock()
        with mock.patch(
            "specforge.training.model_loading.preflight_draft_kernels",
            side_effect=RuntimeError("liger missing"),
        ):
            plan = build_launch_plan(
                _config(mode="disaggregated"), config_path="run.yaml", env=MOONCAKE_ENV
            )
            with self.assertRaisesRegex(RuntimeError, "liger missing"):
                run_commands(plan, popen=popen)
        popen.assert_not_called()

    def test_mooncake_readiness_accepts_missing_key_but_rejects_server_errors(self):
        readiness = ReadinessSpec(
            "mooncake",
            "http://127.0.0.1:35880/metadata?key=missing",
            1,
            tcp_host="127.0.0.1",
            tcp_port=35551,
        )
        for status, expected in ((404, True), (500, False), (503, False)):
            with (
                self.subTest(status=status),
                mock.patch(
                    "specforge.launch_plan.urllib_request.urlopen",
                    side_effect=HTTPError(
                        readiness.url, status, "response", None, None
                    ),
                ),
            ):
                self.assertEqual(_http_ready(readiness), expected)

    def test_supervisor_terminates_a_sibling_after_child_failure(self):
        producer = _FakeProcess([None])
        consumer = _FakeProcess([7])
        processes = iter((producer, consumer))
        plan = LaunchPlan(
            "supervisor",
            "both",
            commands=(
                CommandSpec("producer", ("producer",)),
                CommandSpec("consumer", ("consumer",)),
            ),
        )
        with mock.patch(
            "specforge.launch_plan.os.killpg", side_effect=ProcessLookupError
        ):
            status = run_commands(plan, popen=lambda *_args, **_kwargs: next(processes))
        self.assertEqual(status, 7)
        self.assertTrue(producer.terminated)

    def test_supervisor_terminates_descendants_of_oom_killed_group_leader(self):
        producer = _FakeProcess([None])
        consumer = _FakeProcess([-signal.SIGKILL])
        processes = iter((producer, consumer))
        plan = LaunchPlan(
            "supervisor",
            "both",
            commands=(
                CommandSpec("producer", ("producer",)),
                CommandSpec("consumer", ("consumer",)),
            ),
            shutdown_grace_s=0,
        )
        signals = []

        def killpg(pgid, signum):
            signals.append((pgid, signum))
            if pgid == producer.pid:
                raise ProcessLookupError
            if signum == 0:
                raise ProcessLookupError

        with mock.patch("specforge.launch_plan.os.killpg", side_effect=killpg):
            status = run_commands(plan, popen=lambda *_args, **_kwargs: next(processes))

        self.assertEqual(status, 128 + signal.SIGKILL)
        self.assertTrue(producer.terminated)
        self.assertIn((consumer.pid, signal.SIGTERM), signals)

    def test_clean_producer_exit_does_not_cancel_a_running_consumer(self):
        producer = _FakeProcess([0])
        consumer = _FakeProcess([None, 0])
        processes = iter((producer, consumer))
        plan = LaunchPlan(
            "supervisor",
            "both",
            commands=(
                CommandSpec("producer", ("producer",)),
                CommandSpec("consumer", ("consumer",)),
            ),
        )
        with mock.patch("specforge.launch_plan.time.sleep"):
            status = run_commands(plan, popen=lambda *_args, **_kwargs: next(processes))
        self.assertEqual(status, 0)
        self.assertFalse(consumer.terminated)

    def test_keyboard_interrupt_cleans_up_every_child(self):
        producer = _FakeProcess([KeyboardInterrupt()])
        consumer = _FakeProcess([None])
        processes = iter((producer, consumer))
        plan = LaunchPlan(
            "supervisor",
            "both",
            commands=(
                CommandSpec("producer", ("producer",)),
                CommandSpec("consumer", ("consumer",)),
            ),
        )
        with (
            mock.patch(
                "specforge.launch_plan.os.killpg", side_effect=ProcessLookupError
            ),
            self.assertRaises(KeyboardInterrupt),
        ):
            run_commands(plan, popen=lambda *_args, **_kwargs: next(processes))
        self.assertTrue(producer.terminated)
        self.assertTrue(consumer.terminated)

    @unittest.skipUnless(
        hasattr(os, "killpg") and hasattr(signal, "SIGTERM"),
        "requires POSIX process groups",
    )
    def test_sigterm_cleans_the_real_child_process_group(self):
        child_code = """
import os
import subprocess
import sys
import time

grandchild = subprocess.Popen(
    [sys.executable, "-c", "import time; time.sleep(60)"]
)
with open(sys.argv[1], "w", encoding="utf-8") as stream:
    stream.write(f"{os.getpid()} {grandchild.pid}")
time.sleep(60)
"""
        repo_root = os.path.dirname(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        )
        with tempfile.TemporaryDirectory() as root:
            marker = os.path.join(root, "children.txt")
            runner_code = f"""
import sys
from specforge.launch_plan import CommandSpec, LaunchPlan, run_commands

plan = LaunchPlan(
    "command",
    "all",
    commands=(
        CommandSpec(
            "child",
            (sys.executable, "-c", {child_code!r}, {marker!r}),
        ),
    ),
    shutdown_grace_s=1.0,
)
raise SystemExit(run_commands(plan))
"""
            runner = subprocess.Popen(
                [sys.executable, "-c", runner_code],
                cwd=repo_root,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            child_pid = None
            grandchild_pid = None
            try:
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    if os.path.exists(marker):
                        with open(marker, encoding="utf-8") as stream:
                            raw = stream.read().strip()
                        if len(raw.split()) == 2:
                            child_pid, grandchild_pid = map(int, raw.split())
                            break
                    if runner.poll() is not None:
                        break
                    time.sleep(0.02)
                self.assertIsNotNone(child_pid, "managed child never became ready")
                self.assertIsNotNone(
                    grandchild_pid, "managed grandchild never became ready"
                )
                self.assertEqual(os.getpgid(child_pid), child_pid)

                os.kill(runner.pid, signal.SIGTERM)
                stdout, stderr = runner.communicate(timeout=10)
                self.assertEqual(
                    runner.returncode,
                    128 + signal.SIGTERM,
                    f"stdout={stdout!r} stderr={stderr!r}",
                )

                survivors = wait_for_processes_to_stop(
                    (child_pid, grandchild_pid), timeout_s=5
                )
                self.assertFalse(
                    survivors,
                    f"managed processes survived SIGTERM: {survivors}",
                )
            finally:
                if runner.poll() is None:
                    runner.kill()
                    runner.wait(timeout=5)
                if child_pid is not None:
                    try:
                        os.killpg(child_pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

    def test_signal_exit_status_is_normalized(self):
        process = _FakeProcess([-15])
        plan = LaunchPlan(
            "command",
            "consumer",
            commands=(CommandSpec("consumer", ("consumer",)),),
        )
        self.assertEqual(
            run_commands(plan, popen=lambda *_args, **_kwargs: process),
            143,
        )

    def test_managed_capture_servers_keep_a_tokenizer_only_for_media(self):
        """Prompts with media are sent as text, which such a server must tokenize."""
        for media_kinds, skips_tokenizer in (([], True), (["image"], False)):
            with self.subTest(media_kinds=media_kinds):
                raw = _managed_raw()
                raw["data"].update(
                    prompts_path="",
                    train_data_path="train.jsonl",
                    media_kinds=media_kinds,
                )
                argv = _build_managed(raw).services[1].command.argv
                self.assertEqual("--skip-tokenizer-init" in argv, skips_tokenizer)

    def test_speech_targets_are_captured_from_an_omni_server(self):
        from dataclasses import replace

        raw = _managed_raw()
        raw["model"]["target_backend"] = "sglang_omni"
        raw["model"]["cache_dir"] = "/models/hf-cache"
        raw["data"].update(
            prompts_path="", train_data_path="speech.jsonl", media_kinds=["audio"]
        )
        server = raw["deployment"]["disaggregated"]["managed_local"]["capture_servers"]
        server[0].update(python_executable="/omni/bin/python", extra_args=["--x", "1"])
        probed = []

        def probe(command, modules):
            probed.extend(modules)
            return []

        plan = _build_managed(raw, capture_module_probe=probe)
        capture_cmd = plan.services[1].command
        argv = capture_cmd.argv
        self.assertEqual(
            argv[:3], ("/omni/bin/python", "-m", "specforge_sglang_capture.omni_server")
        )
        layers = ",".join(map(str, CAPTURE_CONTRACT.aux_layer_ids))
        self.assertEqual(argv[argv.index("--layer-ids") + 1], layers)
        self.assertLess(argv.index("--layer-ids"), argv.index("serve"))
        self.assertEqual(argv[-2:], ("--x", "1"))
        self.assertNotIn("--skip-tokenizer-init", argv)
        self.assertNotIn("--download-dir", argv)
        self.assertEqual(capture_cmd.env["HF_HUB_CACHE"], "/models/hf-cache")
        self.assertIn("sglang_omni", probed)

        # Missing sglang_omni produces an Omni-specific install hint.
        missing_plan = _build_managed(
            raw, capture_module_probe=lambda _cmd, _mods: ["sglang_omni"]
        )
        self.assertRegex(
            missing_plan.server_capture_error,
            r"install sglang-omni and the specforge-sglang-capture plugin.*"
            r"capture_servers\[\]\.python_executable",
        )

        # Contracts requesting target_hidden_source are refused for Omni servers.
        with (
            mock.patch(
                "specforge.training.capture_contract.resolve_server_capture_contract",
                return_value=replace(
                    CAPTURE_CONTRACT, target_hidden_source="post_next_hc_mix"
                ),
            ),
            self.assertRaisesRegex(ValueError, "target_hidden_source"),
        ):
            build_launch_plan(
                Config.model_validate(raw), config_path="run.yaml", env={}
            )

    def test_managed_capture_prefix_cache_bytes_rendering_and_validation(self):
        raw_default = _managed_raw()
        plan_default = _build_managed(raw_default)
        self.assertNotIn(
            "SGLANG_SPEC_CAPTURE_PREFIX_CACHE_BYTES",
            plan_default.services[1].command.env,
        )

        raw_zero = _managed_raw()
        raw_zero["deployment"]["disaggregated"]["managed_local"]["capture_servers"][0][
            "prefix_cache_bytes"
        ] = 0
        plan_zero = _build_managed(raw_zero)
        self.assertEqual(
            plan_zero.services[1].command.env["SGLANG_SPEC_CAPTURE_PREFIX_CACHE_BYTES"],
            "0",
        )

        raw_positive = _managed_raw()
        raw_positive["model"]["sglang_disable_radix_cache"] = False
        raw_positive["deployment"]["disaggregated"][
            "server_capture_prefix_cache"
        ] = True
        raw_positive["deployment"]["disaggregated"]["managed_local"]["capture_servers"][
            0
        ]["prefix_cache_bytes"] = 1048576
        plan_positive = _build_managed(raw_positive)
        self.assertEqual(
            plan_positive.services[1].command.env[
                "SGLANG_SPEC_CAPTURE_PREFIX_CACHE_BYTES"
            ],
            "1048576",
        )

        missing_budget = _managed_raw()
        missing_budget["model"]["sglang_disable_radix_cache"] = False
        missing_budget["deployment"]["disaggregated"][
            "server_capture_prefix_cache"
        ] = True
        with self.assertRaisesRegex(
            ValidationError, r"positive capture_servers\[\]\.prefix_cache_bytes"
        ):
            Config.model_validate(missing_budget)

        radix_disabled = _managed_raw()
        radix_disabled["deployment"]["disaggregated"]["managed_local"][
            "capture_servers"
        ][0]["prefix_cache_bytes"] = 1048576
        with self.assertRaisesRegex(
            ValidationError, r"model\.sglang_disable_radix_cache=false"
        ):
            Config.model_validate(radix_disabled)


if __name__ == "__main__":
    unittest.main(verbosity=2)
