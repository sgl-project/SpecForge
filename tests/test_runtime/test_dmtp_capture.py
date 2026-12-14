"""End-to-end DMTP capture tests: adapter, launcher, offline & training pipeline."""

from __future__ import annotations

import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from scripts.prepare_hidden_states import HiddenStatesGenerator
from specforge.algorithms.common.providers import OfflineCaptureLayout
from specforge.algorithms.objectives import build_objective_model
from specforge.application.composition import resolve_run
from specforge.config.draft.architecture.block import AnchoredBlockSpec
from specforge.config.draft.architecture.mtp_conditioning import MTPConditioningSpec
from specforge.config.draft.conv import GroupedCausalConvSpec
from specforge.config.draft.layer import LayerSpec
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
            mtp=replace(
                draft.spec_config.mtp,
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
            block=AnchoredBlockSpec(block_size=block_size, shift_label=False),
            mtp=MTPConditioningSpec(
                hidden_size=base.spec_config.target_features.hidden_size,
                conditioning="residual_lowrank",
                residual_rank=8,
                residual_eps=1e-6,
                drop_anchor=False,
            ),
            selector_rank=8,
            selector_top_k=16,
        ),
    )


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

    def test_offline_client_server_info_url_contract_and_single_probe(self):
        layout = OfflineCaptureLayout(
            capture_method="dflash",
            aux_feature="hidden_states",
            last_hidden_feature=None,
            passthrough=(("input_ids", "input_ids"), ("loss_mask", "loss_mask")),
            mtp_hidden_feature="mtp_hidden_states",
        )
        calls = []

        def info_fn(base_url, timeout_s):
            calls.append(base_url)
            self.assertFalse(base_url.endswith("/server_info"))
            return {
                "model_path": "target",
                "internal_states": [
                    {
                        "spec_capture_backend": "plugin",
                        "spec_capture_method": "dflash",
                        "spec_capture_aux_layer_ids": [1],
                        "spec_capture_mtp_hidden": True,
                    }
                ],
            }

        store = SimpleNamespace(
            store_id="s1",
            adopt=lambda *a, **k: None,
            discard_external_attempts=lambda *a, **k: None,
            track_external_attempt=lambda *a, **k: None,
        )
        client = OfflineCaptureClient(
            ["http://capture"],
            target_model_path="target",
            capture_layers=[1],
            layout=layout,
            target_hidden_size=4,
            mtp_hidden_size=4,
            store=store,
            server_info_fn=info_fn,
        )
        self.assertEqual(calls, ["http://capture"])
        # Already verified during client construction: no duplicate HTTP probe.
        self.assertEqual(client.adapters[0]._resolve_server_capture(), "plugin")
        self.assertEqual(calls, ["http://capture"])
        # Even if re-probed, the wrapped callback preserves base-URL contract.
        client.adapters[0]._mtp_verified = False
        self.assertEqual(client.adapters[0]._resolve_server_capture(), "plugin")
        self.assertEqual(calls, ["http://capture", "http://capture"])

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
            capture_backend="sglang",
            max_length=2048,
            capture_timeout=30.0,
        )
        # Mismatched mtp_features.hidden_size (48 != target 32) raises before connecting.
        bad_plan = SimpleNamespace(
            layout=layout,
            draft_config=dmtp_model_config(),
            capture_layers=(1, 3),
        )
        with self.assertRaisesRegex(ValueError, r"mtp\.hidden_size"):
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
            with self.assertRaisesRegex(ValueError, r"mtp\.hidden_size"):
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
                contract.mtp_hidden_size, draft.spec_config.mtp.hidden_size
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
            mtp_width = draft.spec_config.mtp.hidden_size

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


if __name__ == "__main__":
    unittest.main()
