"""End-to-end DMTP capture tests: plugin, adapter, launcher, offline & training."""

from __future__ import annotations

import copy
import importlib.util
import sys
import tempfile
import types
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scripts.prepare_hidden_states import HiddenStatesGenerator
from specforge.algorithms.common.providers import OfflineCaptureLayout
from specforge.algorithms.metrics.blocks import compute_walk_accepted_length_terms
from specforge.algorithms.objectives import build_objective_model
from specforge.algorithms.objectives.inputs import (
    host_anchor_inputs,
    prepare_anchor_capacity,
    prepare_blocks,
)
from specforge.application.composition import resolve_run
from specforge.config.draft.architecture.block import ExternalFirstBlockSpec
from specforge.config.draft.architecture.dmtp import MTPFeatureSpec
from specforge.config.draft.conv import GroupedCausalConvSpec
from specforge.config.draft.layer import LayerSpec
from specforge.config.draft.norm import RMSNormSpec
from specforge.inference.adapters.server_capture import (
    ServerCaptureFailure,
    ServerCaptureSchema,
    SGLangServerCaptureAdapter,
)
from specforge.inference.capture import CaptureConfig
from specforge.modeling.draft.models import build_draft_model
from specforge.offline_capture import OfflineCaptureClient
from specforge.runtime.contracts import PromptTask
from specforge.runtime.data_plane.mooncake_store import MooncakeFeatureStore
from tests.test_modeling.test_canonical_dmtp import model_config as dmtp_model_config
from tests.test_runtime.test_canonical_training import run_config, target_directory
from tests.test_runtime.test_server_capture import _FakeMooncakeStore, _request_specs
from tests.test_runtime.test_sglang_capture_plugin import (
    _forward_batch,
    _host_copy,
    _logits_output,
    _req,
    _runtime,
    _spec,
)

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "plugins/sglang-spec-capture")
)
from specforge_sglang_capture.sink import SpecCaptureSink


def _dmtp_server_capture_draft():
    """DMTP draft whose mtp_features width matches target_directory hidden_size=32."""
    draft = dmtp_model_config()
    return replace(
        draft,
        spec_config=replace(
            draft.spec_config,
            mtp_features=replace(
                draft.spec_config.mtp_features,
                hidden_size=draft.spec_config.target_features.hidden_size,
            ),
        ),
    )


def _dual_anchor_dflash2_dmtp_draft(*, block_size: int = 5):
    """Dual-anchor DFlash2 + residual_lowrank DMTP draft matching qwen3.6 preset."""
    base = _dmtp_server_capture_draft()
    return replace(
        base,
        conv_configs={"conv": GroupedCausalConvSpec(kernel_size=2, group_size=8)},
        layer_configs={
            "full_dense": LayerSpec(attention="full", mlp="dense", sublayer_conv="conv")
        },
        spec_config=replace(
            base.spec_config,
            block=ExternalFirstBlockSpec(block_size=block_size, mtp_drop_anchor=False),
            mtp_features=MTPFeatureSpec(
                hidden_size=base.spec_config.target_features.hidden_size,
                conditioning="residual_lowrank",
                residual_rank=8,
                residual_eps=1e-6,
            ),
            selector_rank=8,
            selector_top_k=4,
        ),
    )


class DMTPCapturePluginTest(unittest.TestCase):
    def test_sink_publishes_mtp_feature(self):
        from tests.test_runtime.test_sglang_capture_plugin_sink import _BufferStore

        sink = SpecCaptureSink([1])
        self.addCleanup(sink._executor.shutdown)
        store = _BufferStore()
        spec = _spec("s")
        spec["features"] = {"mtp_hidden": "mtp_hidden_states"}
        hidden = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        with patch.object(sink, "_connect", return_value=store):
            result = sink.put_samples([(spec, None, None, hidden)])[0]
        self.assertEqual(result["features"]["mtp_hidden_states"]["shape"], [1, 3, 4])
        self.assertEqual(next(iter(store.values.values())), hidden.numpy().tobytes())

    def test_mixed_requests_keep_native_mtp_rows_and_copy_ownership(self):
        runtime = _runtime()
        spec = _spec("dmtp")
        spec["features"]["mtp_hidden"] = "mtp_hidden_states"
        batch = SimpleNamespace(reqs=[_req("normal", 2), _req("dmtp", 3, spec)])
        logits = _logits_output(5)
        mtp_tensor = (logits.last_hidden_states + 100).clone()
        logits.mtp_hidden_states = mtp_tensor
        expected = mtp_tensor[2:].clone()
        output = runtime.observer.after_forward(
            batch, _forward_batch([2, 3]), logits, can_run_graph=True
        )
        logits.last_hidden_states.zero_()
        logits.mtp_hidden_states.zero_()
        output.copy_to_host(_host_copy).consume(batch, [])
        samples, _ = runtime.sink.submissions[0]
        torch.testing.assert_close(samples[0][3], expected)

    def test_full_capture_batch_under_cuda_graph_copies_mtp_hidden(self):
        runtime = _runtime()
        spec = _spec("dmtp")
        spec["features"]["mtp_hidden"] = "mtp_hidden_states"
        batch = SimpleNamespace(reqs=[_req("dmtp", 3, spec)])
        logits = _logits_output(3)
        mtp_tensor = (logits.last_hidden_states + 50).clone()
        logits.mtp_hidden_states = mtp_tensor
        expected = mtp_tensor.clone()
        output = runtime.observer.after_forward(
            batch, _forward_batch([3]), logits, can_run_graph=True
        )
        logits.hidden_states.zero_()
        logits.last_hidden_states.zero_()
        logits.mtp_hidden_states.zero_()
        output.copy_to_host(_host_copy).consume(batch, [])
        samples, _ = runtime.sink.submissions[0]
        torch.testing.assert_close(samples[0][3], expected)

    def test_non_mtp_request_ignores_server_mtp_hidden(self):
        runtime = _runtime()
        spec = _spec("dflash")
        batch = SimpleNamespace(reqs=[_req("dflash", 3, spec)])
        logits = _logits_output(3)
        logits.mtp_hidden_states = torch.ones(3, 2)
        output = runtime.observer.after_forward(
            batch, _forward_batch([3]), logits, can_run_graph=False
        )
        self.assertIsNone(output.mtp_hidden)
        output.copy_to_host(_host_copy).consume(batch, [])
        samples, _ = runtime.sink.submissions[0]
        self.assertIsNone(samples[0][3])

    def test_missing_mtp_hidden_reports_actionable_error(self):
        runtime = _runtime()
        spec = _spec("dmtp")
        spec["features"]["mtp_hidden"] = "mtp_hidden_states"
        batch = SimpleNamespace(reqs=[_req("dmtp", 3, spec)])
        output = runtime.observer.after_forward(
            batch, _forward_batch([3]), _logits_output(3), can_run_graph=False
        )
        output.copy_to_host(_host_copy).consume(batch, [])
        err = str(runtime.results["dmtp"])
        self.assertIn("mtp_hidden", err)
        self.assertIn("--enable-return-mtp-hidden-states", err)
        self.assertEqual(runtime.sink.submissions, [])

    def test_mtp_row_count_mismatch_fails_request(self):
        runtime = _runtime()
        spec = _spec("dmtp")
        spec["features"]["mtp_hidden"] = "mtp_hidden_states"
        batch = SimpleNamespace(reqs=[_req("dmtp", 3, spec)])
        logits = _logits_output(3)
        logits.mtp_hidden_states = torch.zeros(2, 2)
        output = runtime.observer.after_forward(
            batch, _forward_batch([3]), logits, can_run_graph=False
        )
        output.copy_to_host(_host_copy).consume(batch, [])
        self.assertIn("2 hidden-state rows for 3 tokens", str(runtime.results["dmtp"]))
        self.assertEqual(runtime.sink.submissions, [])

    def test_install_reads_sglang_feature_flag_and_advertises_server_info(self):
        import specforge_sglang_capture as plugin
        from specforge_sglang_capture import capture as plugin_capture

        class _Mode:
            NULL = "null"

        def _fake_sglang_modules(attn_tp_rank, *, mtp_enabled):
            disagg_mod = types.ModuleType("sglang.srt.disaggregation.mode")
            disagg_mod.DisaggregationMode = _Mode
            rt_mod = types.ModuleType("sglang.srt.runtime_context")
            rt_mod.get_exec = lambda: SimpleNamespace(
                features=SimpleNamespace(
                    aux_hidden_state_capture="dflash",
                    return_hidden_states_mode="full",
                    return_aux_hidden_state_layer_ids=[1],
                    enable_return_mtp_hidden_states=mtp_enabled,
                )
            )
            rt_mod.get_parallel = lambda: SimpleNamespace(attn_tp_rank=attn_tp_rank)
            rt_mod.get_schedule = lambda: SimpleNamespace(chunked_prefill_size=-1)
            return {
                "sglang": types.ModuleType("sglang"),
                "sglang.srt": types.ModuleType("sglang.srt"),
                "sglang.srt.disaggregation": types.ModuleType(
                    "sglang.srt.disaggregation"
                ),
                "sglang.srt.disaggregation.mode": disagg_mod,
                "sglang.srt.runtime_context": rt_mod,
            }

        class _Runner:
            forward_observer = None

        def _scheduler():
            return SimpleNamespace(
                disaggregation_mode=_Mode.NULL,
                server_args=SimpleNamespace(),
                tp_worker=SimpleNamespace(model_runner=_Runner()),
                defer_response=lambda *a, **k: None,
                output_streamer=SimpleNamespace(spec_capture_results=None),
            )

        for rank in (0, 1):
            with patch.dict(sys.modules, _fake_sglang_modules(rank, mtp_enabled=True)):
                sched = _scheduler()
                rt = plugin_capture.install(sched)
                self.addCleanup(rt.sink._executor.shutdown)
                self.assertTrue(rt.mtp_hidden_enabled)
                state = SimpleNamespace(internal_state={})
                plugin._capture_internal_state(state, sched)
                self.assertIs(state.internal_state["spec_capture_mtp_hidden"], True)

        with patch.dict(sys.modules, _fake_sglang_modules(0, mtp_enabled=False)):
            plain_sched = _scheduler()
            plain_rt = plugin_capture.install(plain_sched)
            self.addCleanup(plain_rt.sink._executor.shutdown)
            self.assertFalse(plain_rt.mtp_hidden_enabled)
            state = SimpleNamespace(internal_state={})
            plugin._capture_internal_state(state, plain_sched)
            self.assertNotIn("spec_capture_mtp_hidden", state.internal_state)


class DMTPAdapterAndOfflinePipelineTest(unittest.TestCase):
    def test_adapter_validates_capability_repeatedly_and_under_explicit_plugin(self):
        backend = _FakeMooncakeStore()
        store = MooncakeFeatureStore(
            store=backend,
            store_id="dmtp-test",
            receive_buffers="pageable",
            retain_on_release=False,
        )
        schema = ServerCaptureSchema(
            aux_feature="hidden_states",
            last_hidden_feature=None,
            passthrough=(
                ("input_ids", "input_ids", ()),
                ("loss_mask", "loss_mask", ()),
            ),
            mtp_hidden_feature="mtp_hidden_states",
        )
        capture = CaptureConfig.from_strategy(
            required_features=(
                "input_ids",
                "loss_mask",
                "hidden_states",
                "mtp_hidden_states",
            ),
            aux_hidden_state_layer_ids=(1,),
            target_repr=None,
            target_hidden_size=4,
            mtp_hidden_size=4,
        )
        task = PromptTask(
            task_id="t0",
            run_id="r",
            source_id="src",
            payload={"input_ids": [1, 2, 3], "loss_mask": [0, 1, 1]},
            max_length=3,
        )
        no_mtp_info = {"internal_states": [{"spec_capture_backend": "plugin"}]}
        mtp_info = {
            "internal_states": [
                {"spec_capture_backend": "plugin", "spec_capture_mtp_hidden": True}
            ]
        }

        # T1: auto adapter does not mutate server_capture on failure; 2nd call still fails.
        post_calls = []
        auto_adapter = SGLangServerCaptureAdapter(
            "http://capture",
            store,
            run_id="r",
            algorithm="dflash",
            schema=schema,
            server_capture="auto",
            server_info_fn=lambda *_: no_mtp_info,
            post_fn=lambda *a, **k: post_calls.append(a),
        )
        for _ in range(2):
            with self.assertRaisesRegex(
                RuntimeError, "--enable-return-mtp-hidden-states"
            ):
                auto_adapter.produce_refs([task], capture=capture)
        self.assertEqual(auto_adapter.server_capture, "auto")
        self.assertEqual(post_calls, [])

        # T1: explicit server_capture="plugin" also checks /server_info before /generate.
        plugin_adapter = SGLangServerCaptureAdapter(
            "http://capture",
            store,
            run_id="r",
            algorithm="dflash",
            schema=schema,
            server_capture="plugin",
            server_info_fn=lambda *_: no_mtp_info,
            post_fn=lambda *a, **k: post_calls.append(a),
        )
        for _ in range(2):
            with self.assertRaisesRegex(
                RuntimeError, "--enable-return-mtp-hidden-states"
            ):
                plugin_adapter.produce_refs([task], capture=capture)
        self.assertEqual(post_calls, [])

        sink = SpecCaptureSink(aux_layer_ids=[1])
        sink._store = backend
        self.addCleanup(sink._executor.shutdown)

        # Shape mismatches (non-3D, batch != 1, wrong width, missing mtp_hidden_size)
        # must return non-retryable ServerCaptureFailure and abort Mooncake keys.
        def _run_bad_meta(mutator, expected_regex, *, cap=capture):
            def post_mutated(url, json_body, timeout):
                spec = _request_specs(json_body)[0]
                res = sink.put_samples(
                    [(spec, torch.zeros(3, 4), None, torch.zeros(3, 4))]
                )[0]
                mutator(res)
                return [{"meta_info": {"spec_capture": res}}]

            bad_adapter = SGLangServerCaptureAdapter(
                "http://capture",
                store,
                run_id="r",
                algorithm="dflash",
                schema=schema,
                server_capture="plugin",
                server_info_fn=lambda *_: mtp_info,
                post_fn=post_mutated,
            )
            res = bad_adapter.produce_refs([task], capture=cap)[0]
            self.assertIsInstance(res, ServerCaptureFailure)
            self.assertFalse(res.retryable)
            self.assertRegex(res.reason, expected_regex)
            store.drain_pending_removals()
            self.assertEqual(backend._d, {})

        _run_bad_meta(
            lambda r: r["features"]["mtp_hidden_states"].update(
                {"shape": [1, 3, 4, 1]}
            ),
            r"must be \[1, sequence, hidden_size\]",
        )
        _run_bad_meta(
            lambda r: r["features"]["mtp_hidden_states"].update({"shape": [2, 3, 4]}),
            r"must be \[1, sequence, hidden_size\]",
        )
        _run_bad_meta(
            lambda r: r["features"]["mtp_hidden_states"].update({"shape": [1, 3, 8]}),
            r"mtp last-dim 8 != expected 4",
        )
        # T8: capture.mtp_hidden_size must be explicit (no silent target_hidden_size fallback).
        no_mtp_size = CaptureConfig.from_strategy(
            required_features=(
                "input_ids",
                "loss_mask",
                "hidden_states",
                "mtp_hidden_states",
            ),
            aux_hidden_state_layer_ids=(1,),
            target_repr=None,
            target_hidden_size=4,
            mtp_hidden_size=None,
        )
        _run_bad_meta(
            lambda r: None,
            r"without capture\.mtp_hidden_size configured",
            cap=no_mtp_size,
        )

    def test_offline_client_rejects_missing_mtp_server_info(self):
        layout = OfflineCaptureLayout(
            capture_method="dflash",
            aux_feature="hidden_states",
            last_hidden_feature=None,
            passthrough=(("input_ids", "input_ids"), ("loss_mask", "loss_mask")),
            mtp_hidden_feature="mtp_hidden_states",
        )
        info = {
            "model_path": "target",
            "internal_states": [
                {
                    "spec_capture_backend": "plugin",
                    "spec_capture_method": "dflash",
                    "spec_capture_aux_layer_ids": [1],
                }
            ],
        }
        with self.assertRaisesRegex(ValueError, "--enable-return-mtp-hidden-states"):
            OfflineCaptureClient(
                ["http://capture"],
                target_model_path="target",
                capture_layers=[1],
                layout=layout,
                target_hidden_size=4,
                mtp_hidden_size=4,
                server_info_fn=lambda *_: info,
            )

    def test_prepare_hidden_states_build_capture_client_validates_mtp_width(self):
        from scripts.prepare_hidden_states import build_capture_client

        layout = OfflineCaptureLayout(
            capture_method="dflash",
            aux_feature="hidden_states",
            last_hidden_feature=None,
            passthrough=(("input_ids", "input_ids"), ("loss_mask", "loss_mask")),
            mtp_hidden_feature="mtp_hidden_states",
        )
        args = SimpleNamespace(
            server_urls=["http://capture"],
            target_model_path="target",
            capture_timeout=30.0,
        )
        # Mismatched mtp_features.hidden_size (48 != target 32) raises before connecting.
        bad_plan = SimpleNamespace(
            layout=layout,
            draft_config=dmtp_model_config(),
            capture_layers=(1, 3),
        )
        with self.assertRaisesRegex(ValueError, r"mtp_features\.hidden_size"):
            build_capture_client(args, {"hidden_size": 32}, bad_plan)

        good_plan = SimpleNamespace(
            layout=layout,
            draft_config=_dmtp_server_capture_draft(),
            capture_layers=(1, 3),
        )
        with patch("scripts.prepare_hidden_states.OfflineCaptureClient") as client_cls:
            build_capture_client(args, {"hidden_size": 32}, good_plan)
        self.assertEqual(client_cls.call_args.kwargs["mtp_hidden_size"], 32)
        self.assertEqual(client_cls.call_args.kwargs["target_hidden_size"], 32)

    def test_capture_contract_launch_plan_and_preflight_probe_mtp_module(self):
        from specforge.launch_plan import _managed_preflight, build_launch_plan
        from specforge.training.capture_contract import resolve_server_capture_contract

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = target_directory(root / "target")
            data_file = root / "train.jsonl"
            data_file.write_text('{"conversations": []}\n', encoding="utf-8")

            # T8: mismatched mtp_features.hidden_size (48 != target 32) fails at contract resolution.
            bad_cfg = run_config(
                target,
                dmtp_model_config(),
                initialization={},
                data={"train_data_path": str(data_file), "dataloader_num_workers": 0},
                deployment={
                    "mode": "disaggregated",
                    "trainer": {"nnodes": 1, "nproc_per_node": 1},
                    "disaggregated": {
                        "control_dir": str(root / "bad-control"),
                        "backend": "mooncake",
                        "server_urls": ["http://127.0.0.1:30000"],
                    },
                },
            )
            bad_resolved = resolve_run(bad_cfg)
            with self.assertRaisesRegex(ValueError, r"mtp_features\.hidden_size"):
                resolve_server_capture_contract(
                    bad_resolved.config, algorithm=bad_resolved.algorithm
                )

            draft = _dmtp_server_capture_draft()
            cfg = run_config(
                target,
                draft,
                initialization={},
                data={
                    "train_data_path": str(data_file),
                    "dataloader_num_workers": 0,
                },
                deployment={
                    "mode": "disaggregated",
                    "trainer": {"nnodes": 1, "nproc_per_node": 1},
                    "disaggregated": {
                        "control_dir": str(root / "control"),
                        "backend": "mooncake",
                        "managed_local": {
                            "trainer_cuda_visible_devices": ["1"],
                            "mooncake": {"protocol": "tcp"},
                            "capture_servers": [
                                {"port": 30000, "cuda_visible_devices": ["0"]}
                            ],
                        },
                    },
                },
            )
            resolved = resolve_run(cfg)
            contract = resolve_server_capture_contract(
                resolved.config, algorithm=resolved.algorithm
            )
            self.assertEqual(
                contract.mtp_hidden_size, draft.spec_config.mtp_features.hidden_size
            )

            probed_modules = []

            def record_probe(_command, modules):
                probed_modules.append(tuple(modules))
                return []

            plan = build_launch_plan(
                resolved.config,
                algorithm=resolved.algorithm,
                config_path=str(root / "cfg.yaml"),
                env={},
                capture_module_probe=record_probe,
            )
            self.assertEqual(len(probed_modules), 1)
            self.assertIn(
                "sglang.srt.state_capturer.mtp_hidden:MTPHiddenCapturer",
                probed_modules[0],
            )
            server_services = [
                s
                for s in plan.services
                if s.command.label.startswith("capture-server-")
            ]
            self.assertEqual(len(server_services), 1)
            self.assertIn(
                "--enable-return-mtp-hidden-states",
                server_services[0].command.argv,
            )
            self.assertIn(
                "--disable-radix-cache",
                server_services[0].command.argv,
            )
            self.assertNotIn(
                "SPECFORGE_SPEC_CAPTURE_MTP",
                server_services[0].command.env,
            )

            # Missing native SGLang MTPHiddenCapturer fails auto detection and
            # explicit plugin preflight with an actionable hint.
            missing_plan = build_launch_plan(
                resolved.config,
                algorithm=resolved.algorithm,
                config_path=str(root / "cfg.yaml"),
                env={},
                capture_module_probe=lambda _cmd, mods: [
                    m for m in mods if "mtp_hidden" in m
                ],
            )
            self.assertIsNotNone(missing_plan.server_capture_error)
            self.assertIn(
                "--enable-return-mtp-hidden-states", missing_plan.server_capture_error
            )

            explicit_plan = build_launch_plan(
                resolved.config,
                algorithm=resolved.algorithm,
                config_path=str(root / "cfg.yaml"),
                env={"DISAGG_SERVER_CAPTURE": "plugin"},
            )
            with (
                patch(
                    "specforge.launch_plan.shutil.which",
                    return_value="/bin/mooncake_master",
                ),
                patch(
                    "specforge.launch_plan.importlib.util.find_spec",
                    return_value=object(),
                ),
                patch(
                    "specforge.launch_plan._missing_capture_modules",
                    return_value=[
                        "sglang.srt.state_capturer.mtp_hidden:MTPHiddenCapturer"
                    ],
                ) as missing_probe,
            ):
                with self.assertRaisesRegex(
                    RuntimeError, r"--enable-return-mtp-hidden-states"
                ):
                    _managed_preflight(explicit_plan)
            self.assertIn(
                "sglang.srt.state_capturer.mtp_hidden:MTPHiddenCapturer",
                missing_probe.call_args.args[1],
            )

            # Disabling --disable-radix-cache with mtp_hidden fails fast at plan time.
            bad_cfg = cfg.model_copy(
                update={
                    "model": cfg.model.model_copy(
                        update={"sglang_disable_radix_cache": False}
                    )
                }
            )
            bad_resolved = resolve_run(bad_cfg)
            with self.assertRaisesRegex(ValueError, "--disable-radix-cache"):
                build_launch_plan(
                    bad_resolved.config,
                    algorithm=bad_resolved.algorithm,
                    config_path=str(root / "cfg.yaml"),
                    env={"DISAGG_SERVER_CAPTURE": "plugin"},
                )

    def test_offline_capture_to_canonical_dmtp_training_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = target_directory(root / "target")
            draft = _dmtp_server_capture_draft()
            cfg = run_config(target, draft, initialization={})
            resolved = resolve_run(cfg)
            offline_provider = resolved.algorithm.providers.offline_for("text")
            layout = offline_provider.capture_layout
            self.assertIsInstance(layout, OfflineCaptureLayout)
            self.assertEqual(layout.mtp_hidden_feature, "mtp_hidden_states")

            backend = _FakeMooncakeStore()
            sink = SpecCaptureSink(aux_layer_ids=[1, 3])
            sink._store = backend
            self.addCleanup(sink._executor.shutdown)
            store = MooncakeFeatureStore(
                store=backend,
                store_id="dmtp-offline",
                receive_buffers="pageable",
                retain_on_release=False,
            )

            hidden_width = draft.spec_config.target_features.hidden_size
            mtp_width = draft.spec_config.mtp_features.hidden_size

            def post_fn(url, json_body, timeout):
                body = json_body
                specs = _request_specs(body)
                samples = []
                for spec, ids in zip(specs, body["input_ids"], strict=True):
                    n = len(ids)
                    aux = torch.randn(n, hidden_width * 2, dtype=torch.float32)
                    mtp = torch.randn(n, mtp_width, dtype=torch.float32)
                    mtp[0].zero_()
                    samples.append((spec, aux, None, mtp))
                return [
                    {"meta_info": {"spec_capture": res}}
                    for res in sink.put_samples(samples)
                ]

            server_info = {
                "model_path": str(target),
                "internal_states": [
                    {
                        "spec_capture_backend": "plugin",
                        "spec_capture_method": layout.capture_method,
                        "spec_capture_aux_layer_ids": [1, 3],
                        "spec_capture_mtp_hidden": True,
                    }
                ],
            }
            with patch.dict(
                "os.environ",
                {"MOONCAKE_PROTOCOL": "tcp", "SGLANG_SPEC_CAPTURE_GPU_PUT": "0"},
            ):
                client = OfflineCaptureClient(
                    ["http://capture"],
                    target_model_path=str(target),
                    capture_layers=[1, 3],
                    layout=layout,
                    target_hidden_size=hidden_width,
                    mtp_hidden_size=mtp_width,
                    store=store,
                    server_info_fn=lambda *_: server_info,
                    post_fn=post_fn,
                )
                self.addCleanup(client.close)
                out_dir = root / "captured"
                row = {
                    "input_ids": torch.arange(1, 10, dtype=torch.long).unsqueeze(0),
                    "loss_mask": torch.tensor(
                        [[0, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long
                    ),
                    "attention_mask": torch.ones((1, 9), dtype=torch.long),
                }
                with HiddenStatesGenerator(client, layout, num_io_threads=1) as gen:
                    gen.generate(
                        data_loader=[[row]],
                        output_path=str(out_dir),
                        start_idx=0,
                    )

            saved = torch.load(
                out_dir / "rows_0-2000" / "data_0.ckpt", weights_only=True
            )
            self.assertEqual(
                set(saved.keys()),
                {"input_ids", "loss_mask", "hidden_states", "mtp_hidden_states"},
            )

            # Feed the persisted offline record straight into canonical DMTP training.
            normalizer = offline_provider.build_normalizer(32)
            collator = offline_provider.build_collator()
            batch = collator([normalizer(saved)])
            model = build_draft_model(draft, backend="sdpa", dtype=torch.float32)
            runtime = build_objective_model(model, options={"num_anchors": 2})
            before = model.mtp_fusion.fc.weight.detach().clone()
            out = runtime(batch, step=0, total_steps=1)
            self.assertTrue(torch.isfinite(out.loss))
            out.loss.backward()
            self.assertGreater(model.mtp_fusion.fc.weight.grad.abs().sum().item(), 0.0)
            with torch.no_grad():
                model.mtp_fusion.fc.weight -= 1e-2 * model.mtp_fusion.fc.weight.grad
            self.assertFalse(torch.equal(before, model.mtp_fusion.fc.weight))


class DMTPObjectiveDiagnosticsAndAnchorTest(unittest.TestCase):
    def test_dmtp_diagnostics_use_dmtp_names_and_t1_conditioned_walk_step(self):
        # Walk with anchors [1, 3, 4, 6] and suffix counts [1, 2, 0, 2]:
        # - Visit anchor 1: count=1 -> step = 1 + 2 = 3, resume_at = 1 + 3 = 4.
        # - Skip anchor 3 (< 4).
        # - Visit anchor 4: count=0 -> step = 0 + 2 = 2, resume_at = 4 + 2 = 6.
        # - Visit anchor 6: count=2 -> step = 2 + 2 = 4, resume_at = 6 + 4 = 10.
        # Total = 3 + 2 + 4 = 9 over 3 visited anchors.
        anchors = torch.tensor([[1, 3, 4, 6]], dtype=torch.long)
        accepted = torch.tensor([[1.0, 2.0, 0.0, 2.0]], dtype=torch.float32)
        valid = torch.tensor([[True, True, True, True]])
        num, den = compute_walk_accepted_length_terms(
            accepted, anchors, valid, step_offset=2
        )
        self.assertAlmostEqual(num.item(), 9.0)
        self.assertAlmostEqual(den.item(), 3.0)

        # End-to-end DMTPObjective diagnostics emit dmtp/* (never dflash/*).
        torch.manual_seed(0)
        draft = _dmtp_server_capture_draft()
        model = build_draft_model(draft, backend="sdpa", dtype=torch.float32)
        runtime = build_objective_model(model, options={"num_anchors": 4})
        seq_len = 10
        batch = {
            "input_ids": torch.arange(seq_len, dtype=torch.long).unsqueeze(0),
            "loss_mask": torch.tensor(
                [[0, 1, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long
            ),
            "hidden_states": torch.randn(1, seq_len, 64),
            "mtp_hidden_states": torch.randn(1, seq_len, 32),
        }
        result = runtime(batch, step=0, total_steps=1, collect_detailed_metrics=True)
        ratio_keys = set(result.ratios.keys())
        sum_keys = set(result.sums.keys())
        self.assertFalse(any(k.startswith("dflash/") for k in ratio_keys | sum_keys))
        self.assertIn("dmtp/hard_label/t1_conditioned_walk_accepted_length", ratio_keys)
        self.assertIn(
            "dmtp/hard_label/t1_conditioned_unary_greedy_accepted_length", ratio_keys
        )
        self.assertIn("dmtp/hard_label/block_count", sum_keys)
        walk_num, walk_den = result.ratios[
            "dmtp/hard_label/t1_conditioned_walk_accepted_length"
        ]
        # Every visited DMTP round advances at least 2 tokens conditioned on T1.
        self.assertGreaterEqual(walk_num.item() / walk_den.item(), 2.0)

    def test_dual_anchor_dflash2_dmtp_objective_alignment_selector_and_diagnostics(
        self,
    ):
        from specforge.modeling.draft.layers.attention.masks import dense_attention_mask

        torch.manual_seed(3)
        draft = _dual_anchor_dflash2_dmtp_draft(block_size=5)
        seq_len = 12
        batch = {
            "input_ids": torch.arange(seq_len, dtype=torch.long).unsqueeze(0),
            "loss_mask": torch.tensor(
                [[0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long
            ),
            "hidden_states": torch.randn(1, seq_len, 64),
            "mtp_hidden_states": torch.randn(1, seq_len, 32),
        }
        block = draft.spec_config.block
        blocks = prepare_blocks(
            draft,
            batch,
            num_anchors=3,
            input_offset=block.input_offset,
            label_offset=block.input_offset,
            context_offset=draft.spec_config.context_end_offset,
            known_prefix_tokens=block.known_prefix_tokens,
            min_anchor=1,
            anchor_span=3,
        )
        # Dual-anchor layout: slot 0 = A, slot 1 = T1, slots 2..4 = MASK.
        block_ids = blocks.input_ids.reshape_as(blocks.labels)
        self.assertTrue(torch.equal(block_ids[..., 0], blocks.anchors))
        self.assertTrue(torch.equal(block_ids[..., 1], blocks.anchors + 1))
        self.assertTrue(
            torch.all(
                block_ids[..., 2:] == draft.spec_config.target_features.mask_token_id
            )
        )
        # Only suffix slots 2..4 are supervised; predecessor of slot 2 is T1 (anchor + 1).
        self.assertFalse(blocks.weights[..., :2].any())
        self.assertTrue(blocks.weights[..., 2:].any())
        self.assertTrue(torch.equal(blocks.predecessors[..., 2], blocks.anchors + 1))
        # Target context stops strictly before A (keys 0 .. anchor - 1).
        visible = dense_attention_mask(
            blocks.layer_inputs[0].attention_layout,
            is_causal=False,
            sliding_window=None,
        )[0, 0]
        for idx, anchor in enumerate(blocks.anchors[0].tolist()):
            self.assertTrue(visible[idx * 5, :anchor].all())
            self.assertFalse(visible[idx * 5, anchor:seq_len].any())

        # Full objective forward/backward trains backbone, fusion, mtp_fusion, and selector.
        model = build_draft_model(draft, backend="sdpa", dtype=torch.float32)
        runtime = build_objective_model(model, options={"num_anchors": 3})
        result = runtime(batch, step=0, total_steps=2, collect_detailed_metrics=True)
        self.assertTrue(torch.isfinite(result.loss))
        result.loss.backward()
        for name in (
            "mtp_fusion.up.weight",
            "candidate_selector.successor_codebook",
            "backbone.layers.0.attention_conv.kernel_projection.weight",
        ):
            param = model.get_parameter(name)
            self.assertIsNotNone(param.grad, name)
            self.assertGreater(param.grad.abs().sum().item(), 0.0, name)
        # After one step moves zero-initialized factors off zero, upstream factors train too.
        with torch.no_grad():
            for param in model.parameters():
                if param.grad is not None:
                    param -= 1e-2 * param.grad
                    param.grad = None
        step1 = runtime(batch, step=1, total_steps=2, collect_detailed_metrics=False)
        step1.loss.backward()
        for name in (
            "mtp_fusion.down.weight",
            "candidate_selector.hidden_projection.weight",
            "candidate_selector.predecessor_codebook",
        ):
            param = model.get_parameter(name)
            self.assertIsNotNone(param.grad, name)
            self.assertGreater(param.grad.abs().sum().item(), 0.0, name)

        # Diagnostics use dmtp/* with prediction_start=2 (position_1..position_3 only).
        all_keys = set(result.ratios.keys()) | set(result.sums.keys())
        self.assertFalse(any(k.startswith(("dflash/", "dflash2/")) for k in all_keys))
        self.assertIn(
            "dmtp/hard_label/t1_conditioned_walk_accepted_length", result.ratios
        )
        self.assertIn(
            "dmtp/selector/t1_conditioned_walk_accepted_length", result.ratios
        )
        self.assertIn(
            "dmtp/selector/t1_conditioned_greedy_accepted_length", result.ratios
        )
        self.assertIn("dmtp/selector/loss", result.ratios)
        self.assertIn("position_1/hard_label/unary_top1_accuracy", result.ratios)
        self.assertIn("position_3/hard_label/unary_top1_accuracy", result.ratios)
        self.assertNotIn("position_4/hard_label/unary_top1_accuracy", result.ratios)
        for key in (
            "dmtp/hard_label/t1_conditioned_walk_accepted_length",
            "dmtp/selector/t1_conditioned_walk_accepted_length",
        ):
            num, den = result.ratios[key]
            self.assertGreater(den.item(), 0.0, key)
            self.assertGreaterEqual(num.item() / den.item(), 2.0, key)

    def test_dmtp_never_selects_anchor_zero_or_unsupervised_t2(self):
        from specforge.data.loss_mask import has_dmtp_supervised_tokens

        # Dataset filter requires a >= 1 with (a, a+1, a+2) supervised.
        for bad in ([1, 1], [1, 1, 0, 0], [0, 1, 1], [1, 1, 1], [0, 1, 1, 0, 1, 1]):
            self.assertFalse(has_dmtp_supervised_tokens(bad), bad)
        for good in ([0, 1, 1, 1], [1, 1, 1, 1], [0, 0, 1, 1, 1, 0]):
            self.assertTrue(has_dmtp_supervised_tokens(good), good)

        draft = _dmtp_server_capture_draft()
        batch = {
            "input_ids": torch.arange(8, dtype=torch.long).unsqueeze(0),
            "loss_mask": torch.ones((1, 8), dtype=torch.long),
            "hidden_states": torch.randn(1, 8, 64),
            "mtp_hidden_states": torch.randn(1, 8, 32),
        }
        # min_anchor=1, anchor_span=3 excludes row 0 and a=L-2 (T2 out of bounds): [1..5].
        cap = prepare_anchor_capacity(batch, draft, min_anchor=1, anchor_span=3)
        self.assertEqual(cap["anchor_capacity"].numel(), 5)

        blocks = prepare_blocks(
            draft,
            batch,
            num_anchors=16,
            input_offset=1,
            label_offset=1,
            context_offset=-1,
            min_anchor=1,
            anchor_span=3,
        )
        kept = blocks.anchors[blocks.keep]
        self.assertEqual(kept.tolist(), [1, 2, 3, 4, 5])
        # Every kept block supervises at least its first predicted slot T2.
        self.assertTrue((blocks.weights[blocks.keep][:, 1] > 0).all())

        drawn = host_anchor_inputs(
            batch,
            num_anchors=16,
            seed=42,
            sample_ids=["s0"],
            epoch=0,
            min_anchor=1,
            anchor_span=3,
        )
        self.assertEqual(
            drawn["anchors"][drawn["anchor_keep"]].tolist(), [1, 2, 3, 4, 5]
        )

        # Turn boundary [1, 1, 1, 1, 0, 1, 1, 1]: a=2 (T2=4 masked) is excluded;
        # valid anchors are a=1 (1,2,3) and a=5 (5,6,7).
        turn_batch = dict(
            batch,
            loss_mask=torch.tensor([[1, 1, 1, 1, 0, 1, 1, 1]], dtype=torch.long),
        )
        turn_blocks = prepare_blocks(
            draft,
            turn_batch,
            num_anchors=16,
            input_offset=1,
            label_offset=1,
            context_offset=-1,
            min_anchor=1,
            anchor_span=3,
        )
        self.assertEqual(turn_blocks.anchors[turn_blocks.keep].tolist(), [1, 5])

        # ObjectiveModel.host_inputs propagates DMTP's min_anchor=1, anchor_span=3.
        model = build_draft_model(draft, backend="sdpa", dtype=torch.float32)
        dev_runtime = build_objective_model(model, options={"num_anchors": 16})
        self.assertEqual(
            dev_runtime.host_inputs(batch, sample_ids=["s0"], epoch=0)[
                "anchor_capacity"
            ].numel(),
            5,
        )
        host_runtime = build_objective_model(
            model,
            options={"num_anchors": 16},
            anchor_sampling="host",
            anchor_seed=42,
        )
        host_out = host_runtime.host_inputs(batch, sample_ids=["s0"], epoch=0)
        self.assertEqual(
            host_out["anchors"][host_out["anchor_keep"]].tolist(), [1, 2, 3, 4, 5]
        )

    def test_dmtp_chunked_loss_matches_unchunked_loss_grads_and_diagnostics(self):
        from specforge.algorithms.objectives.predictions import block_chunk_size

        for variant, draft in (
            ("dropped_replace", _dmtp_server_capture_draft()),
            ("dual_anchor_dflash2", _dual_anchor_dflash2_dmtp_draft(block_size=5)),
        ):
            with self.subTest(variant=variant):
                torch.manual_seed(11)
                unchunked_model = build_draft_model(
                    draft, backend="sdpa", dtype=torch.float32
                )
                # Move zero-init residual adapter off zero so down/up both get grads.
                if hasattr(unchunked_model.mtp_fusion, "up"):
                    with torch.no_grad():
                        unchunked_model.mtp_fusion.up.weight.normal_(std=0.02)
                chunked_model = copy.deepcopy(unchunked_model)
                seq_len = 16
                batch = {
                    "input_ids": torch.randint(0, draft.vocab_size, (2, seq_len)),
                    "loss_mask": torch.ones((2, seq_len), dtype=torch.long),
                    "hidden_states": torch.randn((2, seq_len, draft.hidden_size * 2)),
                    "mtp_hidden_states": torch.randn(
                        (2, seq_len, draft.spec_config.mtp_features.hidden_size)
                    ),
                }
                batch["loss_mask"][:, 0] = 0
                drawn = host_anchor_inputs(
                    batch,
                    num_anchors=6,
                    seed=99,
                    sample_ids=["a", "b"],
                    epoch=0,
                    min_anchor=1,
                    anchor_span=3,
                )
                batch["anchors"] = drawn["anchors"]
                batch["anchor_keep"] = drawn["anchor_keep"]

                default_rt = build_objective_model(
                    unchunked_model, options={"num_anchors": 6}
                )
                prediction_batch = default_rt.objective(
                    default_rt, batch, step=0, total_steps=1
                )
                self.assertEqual(prediction_batch.chunk_size, block_chunk_size(batch))

                rt_unchunked = build_objective_model(
                    unchunked_model,
                    options={"num_anchors": 6},
                    loss={"execution": {"chunk_size": 0}},
                )
                rt_chunked = build_objective_model(
                    chunked_model,
                    options={"num_anchors": 6},
                    loss={"execution": {"chunk_size": 2}},
                )
                out_u = rt_unchunked(
                    batch, step=0, total_steps=1, collect_detailed_metrics=True
                )
                out_c = rt_chunked(
                    batch, step=0, total_steps=1, collect_detailed_metrics=True
                )
                torch.testing.assert_close(out_c.loss, out_u.loss, atol=1e-6, rtol=1e-6)
                out_u.loss.backward()
                out_c.loss.backward()
                for (name, p_u), (_, p_c) in zip(
                    unchunked_model.named_parameters(),
                    chunked_model.named_parameters(),
                    strict=True,
                ):
                    if p_u.grad is None:
                        self.assertIsNone(p_c.grad, name)
                        continue
                    torch.testing.assert_close(
                        p_c.grad, p_u.grad, atol=1e-5, rtol=1e-5, msg=name
                    )
                self.assertEqual(set(out_c.ratios), set(out_u.ratios))
                for key in out_u.ratios:
                    for actual, expected in zip(
                        out_c.ratios[key], out_u.ratios[key], strict=True
                    ):
                        torch.testing.assert_close(
                            actual, expected, atol=1e-5, rtol=1e-5, msg=key
                        )
                self.assertEqual(set(out_c.sums), set(out_u.sums))
                for key in out_u.sums:
                    torch.testing.assert_close(
                        out_c.sums[key], out_u.sums[key], atol=1e-5, rtol=1e-5, msg=key
                    )

    @unittest.skipUnless(
        torch.cuda.is_available()
        and importlib.util.find_spec("liger_kernel") is not None,
        "requires CUDA and liger_kernel",
    )
    def test_dmtp_liger_kernels_match_eager_forward_and_backward(self):
        from specforge.modeling.draft.layers.kernels import (
            configure_kernels,
            liger_hidden_act,
        )

        device = torch.device("cuda:0")
        variants = (
            ("dropped_replace", _dmtp_server_capture_draft()),
            ("dual_anchor_dflash2", _dual_anchor_dflash2_dmtp_draft(block_size=5)),
        )
        for variant, base_draft in variants:
            for weight_offset in (0, 1):
                for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 1e-2)):
                    with self.subTest(
                        variant=variant, weight_offset=weight_offset, dtype=dtype
                    ):
                        torch.manual_seed(7)
                        draft = replace(
                            base_draft,
                            norm_config=RMSNormSpec(
                                eps=1e-6, weight_offset=weight_offset, has_weight=True
                            ),
                        )
                        eager_model = build_draft_model(
                            draft, backend="sdpa", device=device, dtype=dtype
                        )
                        if hasattr(eager_model.mtp_fusion, "up"):
                            with torch.no_grad():
                                eager_model.mtp_fusion.up.weight.normal_(std=0.02)
                        liger_model = copy.deepcopy(eager_model)
                        self.assertEqual(liger_hidden_act(liger_model), "silu")
                        configure_kernels(liger_model, use_liger=True)
                        if hasattr(liger_model.mtp_fusion, "pre_fc_norm_embedding"):
                            self.assertIsNotNone(
                                liger_model.mtp_fusion.pre_fc_norm_embedding.liger_norm
                            )
                            self.assertIsNotNone(
                                liger_model.mtp_fusion.pre_fc_norm_hidden.liger_norm
                            )
                        self.assertIsNotNone(liger_model.backbone.norm.liger_norm)

                        seq_len = 16
                        batch = {
                            "input_ids": torch.randint(
                                0, draft.vocab_size, (2, seq_len), device=device
                            ),
                            "loss_mask": torch.ones(
                                (2, seq_len), device=device, dtype=torch.long
                            ),
                            "hidden_states": torch.randn(
                                (2, seq_len, draft.hidden_size * 2),
                                device=device,
                                dtype=dtype,
                            ),
                            "mtp_hidden_states": torch.randn(
                                (
                                    2,
                                    seq_len,
                                    draft.spec_config.mtp_features.hidden_size,
                                ),
                                device=device,
                                dtype=dtype,
                            ),
                        }
                        batch["loss_mask"][:, 0] = 0
                        drawn = host_anchor_inputs(
                            batch,
                            num_anchors=6,
                            seed=42,
                            sample_ids=["a", "b"],
                            epoch=0,
                            min_anchor=1,
                            anchor_span=3,
                        )
                        batch["anchors"] = drawn["anchors"].to(device)
                        batch["anchor_keep"] = drawn["anchor_keep"].to(device)

                        eager_rt = build_objective_model(
                            eager_model, options={"num_anchors": 6}
                        )
                        liger_rt = build_objective_model(
                            liger_model, options={"num_anchors": 6}
                        )
                        eager_out = eager_rt(batch, step=0, total_steps=1)
                        liger_out = liger_rt(batch, step=0, total_steps=1)
                        torch.testing.assert_close(
                            liger_out.loss.float(),
                            eager_out.loss.float(),
                            atol=tol,
                            rtol=tol,
                        )
                        eager_out.loss.backward()
                        liger_out.loss.backward()
                        for (name, p_e), (_, p_l) in zip(
                            eager_model.named_parameters(),
                            liger_model.named_parameters(),
                            strict=True,
                        ):
                            if p_e.grad is None:
                                self.assertIsNone(p_l.grad, name)
                                continue
                            torch.testing.assert_close(
                                p_l.grad.float(),
                                p_e.grad.float(),
                                atol=tol,
                                rtol=tol,
                                msg=name,
                            )


if __name__ == "__main__":
    unittest.main()
