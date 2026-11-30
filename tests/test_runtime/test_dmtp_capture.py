"""End-to-end DMTP capture tests: FrozenMTPCapture, plugin, adapter, offline & training."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from scripts.prepare_hidden_states import HiddenStatesGenerator
from specforge.algorithms.common.providers import OfflineCaptureLayout
from specforge.algorithms.objectives import build_objective_model
from specforge.application.composition import resolve_run
from specforge.inference.adapters.server_capture import (
    ServerCaptureFailure,
    ServerCaptureSchema,
    SGLangServerCaptureAdapter,
)
from specforge.inference.capture import CaptureConfig
from specforge.inference.mtp_capture import FrozenMTPCapture, build_native_mtp_config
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


def _write_synthetic_qwen35_checkpoint(
    root: Path, *, rope_parameters: dict | None = None
) -> dict:
    """Create a tiny valid dense Qwen3.5/3.6 native MTP safetensors checkpoint."""
    hidden = 32
    vocab = 64
    text_cfg = {
        "model_type": "qwen3_5_text",
        "hidden_size": hidden,
        "vocab_size": vocab,
        "intermediate_size": 64,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 128,
        "attn_output_gate": True,
        "attention_dropout": 0.0,
        "is_causal": True,
        "mtp_num_hidden_layers": 1,
        "rope_parameters": rope_parameters
        or {
            "rope_type": "mrope",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
    }
    raw_cfg = {"model_type": "qwen3_5", "text_config": text_cfg}
    (root / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")

    # Build a canonical MTPDraftModel to materialize exact parameter shapes, then
    # export them under Qwen3.5's native checkpoint tensor names.
    torch.manual_seed(0)
    draft_cfg = build_native_mtp_config(raw_cfg)
    model = build_draft_model(draft_cfg, backend="sdpa", dtype=torch.float32)
    tensors = {
        "model.language_model.embed_tokens.weight": torch.randn(
            vocab, hidden, dtype=torch.float32
        )
    }
    for name, param in model.state_dict().items():
        if name.startswith("backbone.layers."):
            tensors["mtp.layers." + name[len("backbone.layers.") :]] = (
                param.detach().clone()
            )
        elif name.startswith("backbone.final_norm."):
            tensors["mtp.norm." + name[len("backbone.final_norm.") :]] = (
                param.detach().clone()
            )
        elif name.startswith("fusion."):
            tensors["mtp." + name[len("fusion.") :]] = param.detach().clone()
        else:
            raise AssertionError(f"unexpected parameter {name}")
    save_file(tensors, str(root / "model.safetensors"))
    return raw_cfg


class FrozenMTPCaptureTest(unittest.TestCase):
    def test_loads_mrope_and_default_rope_and_preserves_causal_prefix(self):
        for rope in (
            None,
            {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
            },
        ):
            with self.subTest(rope=rope), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                _write_synthetic_qwen35_checkpoint(root, rope_parameters=rope)
                capture = FrozenMTPCapture.from_pretrained(
                    root, device="cpu", dtype=torch.float32
                )
                self.assertIsNone(capture.model.lm_head)
                ids = torch.tensor([3, 7, 11, 15, 19, 23], dtype=torch.long)
                hidden = torch.randn(len(ids), 32, dtype=torch.float32)
                full = capture(ids, hidden)
                self.assertEqual(full.shape, (len(ids), 32))
                self.assertTrue(torch.equal(full[0], torch.zeros(32)))
                # Causal invariance: prefix of length n must match full[n - 1].
                for n in (2, 4, len(ids)):
                    prefix = capture(ids[:n], hidden[:n])
                    torch.testing.assert_close(
                        prefix[-1], full[n - 1], atol=1e-5, rtol=1e-5
                    )
                # Edge case: single-token prompt produces all-zero row 0.
                single = capture(ids[:1], hidden[:1])
                self.assertTrue(torch.equal(single, torch.zeros(1, 32)))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for FA2 check")
    def test_cuda_bfloat16_matches_cpu_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_qwen35_checkpoint(root)
            cpu_cap = FrozenMTPCapture.from_pretrained(
                root, device="cpu", dtype=torch.float32
            )
            cuda_cap = FrozenMTPCapture.from_pretrained(
                root, device="cuda:0", dtype=torch.bfloat16
            )
            ids = torch.tensor([3, 7, 11, 15, 19, 23], dtype=torch.long)
            hidden = torch.randn(len(ids), 32, dtype=torch.float32)
            expected = cpu_cap(ids, hidden)
            actual = cuda_cap(
                ids.cuda(), hidden.to(device="cuda:0", dtype=torch.bfloat16)
            )
            self.assertEqual(actual.dtype, torch.bfloat16)
            self.assertTrue(
                torch.equal(actual[0].cpu(), torch.zeros(32, dtype=torch.bfloat16))
            )
            torch.testing.assert_close(
                actual.float().cpu(), expected, atol=5e-2, rtol=5e-2
            )

    def test_rejects_unsupported_native_configs(self):
        base = {
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 32,
                "vocab_size": 64,
                "intermediate_size": 64,
                "hidden_act": "silu",
                "rms_norm_eps": 1e-6,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "max_position_embeddings": 128,
                "attn_output_gate": True,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 1.0,
                },
            }
        }
        cases = [
            {"quantization_config": {"quant_method": "fp8"}},
            {"text_config": {**base["text_config"], "num_experts": 8}},
            {"text_config": {**base["text_config"], "mtp_num_hidden_layers": 2}},
            {
                "text_config": {
                    **base["text_config"],
                    "mtp_use_dedicated_embeddings": True,
                }
            },
            {"text_config": {**base["text_config"], "model_type": "llama"}},
        ]
        for override in cases:
            cfg = {**base, **override}
            with self.assertRaises(ValueError):
                build_native_mtp_config(cfg)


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

    def test_mixed_requests_keep_mtp_rows_and_copy_ownership(self):
        runtime = _runtime()
        calls = []

        def teacher(ids, hidden):
            calls.append(ids.clone())
            return hidden + 100

        runtime.mtp_capture = teacher
        spec = _spec("dmtp")
        spec["features"]["mtp_hidden"] = "mtp_hidden_states"
        batch = SimpleNamespace(reqs=[_req("normal", 2), _req("dmtp", 3, spec)])
        logits = _logits_output(5)
        output = runtime.observer.after_forward(
            batch, _forward_batch([2, 3]), logits, can_run_graph=True
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].tolist(), [0, 1, 2])
        expected = logits.last_hidden_states[2:].clone() + 100
        logits.last_hidden_states.zero_()
        output.copy_to_host(_host_copy).consume(batch, [])
        samples, _ = runtime.sink.submissions[0]
        torch.testing.assert_close(samples[0][3], expected)

    def test_missing_mtp_capability_and_multimodal_fail_request(self):
        runtime = _runtime()
        spec = _spec("dmtp")
        spec["features"]["mtp_hidden"] = "mtp_hidden_states"
        batch = SimpleNamespace(reqs=[_req("dmtp", 3, spec)])
        output = runtime.observer.after_forward(
            batch, _forward_batch([3]), _logits_output(3), can_run_graph=False
        )
        output.copy_to_host(_host_copy).consume(batch, [])
        self.assertIn("mtp_hidden", str(runtime.results["dmtp"]))
        self.assertEqual(runtime.sink.submissions, [])

        # Multimodal request is rejected even when mtp_capture is loaded.
        runtime.results.clear()
        runtime.mtp_capture = lambda ids, hidden: hidden
        mm_req = _req("mm", 3, spec)
        mm_req.multimodal_inputs = {"images": ["fake"]}
        batch = SimpleNamespace(reqs=[mm_req])
        output = runtime.observer.after_forward(
            batch, _forward_batch([3]), _logits_output(3), can_run_graph=False
        )
        output.copy_to_host(_host_copy).consume(batch, [])
        self.assertIn("text-only", str(runtime.results["mm"]))
        self.assertEqual(runtime.sink.submissions, [])

    def test_install_validates_path_skips_non_writer_and_advertises_state(self):
        import types

        import specforge_sglang_capture as plugin
        from specforge_sglang_capture import capture as plugin_capture

        class _Mode:
            NULL = "null"

        def _fake_sglang_modules(attn_tp_rank):
            disagg_mod = types.ModuleType("sglang.srt.disaggregation.mode")
            disagg_mod.DisaggregationMode = _Mode
            rt_mod = types.ModuleType("sglang.srt.runtime_context")
            rt_mod.get_exec = lambda: SimpleNamespace(
                features=SimpleNamespace(
                    aux_hidden_state_capture="dflash",
                    return_hidden_states_mode="full",
                    return_aux_hidden_state_layer_ids=[1],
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

            def __init__(self, model_path):
                self.model_config = SimpleNamespace(model_path=model_path)
                self.device = torch.device("cpu")
                self.dtype = torch.float32

        def _scheduler(model_path):
            return SimpleNamespace(
                disaggregation_mode=_Mode.NULL,
                tp_worker=SimpleNamespace(model_runner=_Runner(model_path)),
                defer_response=lambda *a, **k: None,
                output_streamer=SimpleNamespace(spec_capture_results=None),
            )

        # Mismatched SPECFORGE_MTP_MODEL_PATH fails startup loudly.
        with (
            patch.dict(sys.modules, _fake_sglang_modules(attn_tp_rank=0)),
            patch.dict("os.environ", {"SPECFORGE_MTP_MODEL_PATH": "/tmp/other"}),
        ):
            with self.assertRaisesRegex(RuntimeError, "must match"):
                plugin_capture.install(_scheduler("/tmp/target"))

        # Non-writer TP rank skips loading FrozenMTPCapture, while writer loads it.
        with (
            patch.dict(sys.modules, _fake_sglang_modules(attn_tp_rank=1)),
            patch.dict("os.environ", {"SPECFORGE_MTP_MODEL_PATH": "/tmp/target"}),
            patch(
                "specforge.inference.mtp_capture.FrozenMTPCapture.from_pretrained",
                side_effect=AssertionError("non-writer must not load MTP"),
            ),
        ):
            rt = plugin_capture.install(_scheduler("/tmp/target"))
            self.addCleanup(rt.sink._executor.shutdown)
            self.assertIsNone(rt.mtp_capture)

        sentinel = object()
        with (
            patch.dict(sys.modules, _fake_sglang_modules(attn_tp_rank=0)),
            patch.dict("os.environ", {"SPECFORGE_MTP_MODEL_PATH": "/tmp/target"}),
            patch(
                "specforge.inference.mtp_capture.FrozenMTPCapture.from_pretrained",
                return_value=sentinel,
            ) as loader,
        ):
            sched = _scheduler("/tmp/target")
            rt = plugin_capture.install(sched)
            self.addCleanup(rt.sink._executor.shutdown)
            self.assertIs(rt.mtp_capture, sentinel)
            loader.assert_called_once()
            state = SimpleNamespace(internal_state={})
            plugin._capture_internal_state(state, sched)
            self.assertIs(state.internal_state["spec_capture_mtp_hidden"], True)

        # Without SPECFORGE_MTP_MODEL_PATH, /server_info must not advertise mtp_hidden.
        with patch.dict("os.environ", {}, clear=False):
            import os

            os.environ.pop("SPECFORGE_MTP_MODEL_PATH", None)
            state = SimpleNamespace(internal_state={})
            plugin._capture_internal_state(state, sched)
            self.assertNotIn("spec_capture_mtp_hidden", state.internal_state)


class DMTPAdapterAndOfflinePipelineTest(unittest.TestCase):
    def test_adapter_validates_capability_and_shape_and_cleans_up_on_mismatch(self):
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
        )
        task = PromptTask(
            task_id="t0",
            run_id="r",
            source_id="src",
            payload={"input_ids": [1, 2, 3], "loss_mask": [0, 1, 1]},
            max_length=3,
        )
        sink = SpecCaptureSink(aux_layer_ids=[1])
        sink._store = backend
        self.addCleanup(sink._executor.shutdown)

        # Server /server_info without mtp_hidden capability fails fast on auto detection.
        auto_adapter = SGLangServerCaptureAdapter(
            "http://capture",
            store,
            run_id="r",
            algorithm="dflash",
            schema=schema,
            server_capture="auto",
            server_info_fn=lambda *_: {
                "internal_states": [{"spec_capture_backend": "plugin"}]
            },
        )
        with self.assertRaisesRegex(RuntimeError, "SPECFORGE_MTP_MODEL_PATH"):
            auto_adapter._resolve_server_capture()

        # Shape mismatches (non-3D, batch != 1, wrong width) must return
        # non-retryable ServerCaptureFailure and abort Mooncake keys.
        def _run_bad_meta(mutator, expected_regex):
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
                post_fn=post_mutated,
            )
            res = bad_adapter.produce_refs([task], capture=capture)[0]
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
        with self.assertRaisesRegex(ValueError, "SPECFORGE_MTP_MODEL_PATH"):
            OfflineCaptureClient(
                ["http://capture"],
                target_model_path="target",
                capture_layers=[1],
                layout=layout,
                target_hidden_size=4,
                server_info_fn=lambda *_: info,
            )

    def test_capture_contract_and_managed_local_launch_plan_inject_mtp_env(self):
        from specforge.launch_plan import build_launch_plan
        from specforge.training.capture_contract import resolve_server_capture_contract

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = target_directory(root / "target")
            draft = dmtp_model_config()
            data_file = root / "train.jsonl"
            data_file.write_text('{"conversations": []}\n', encoding="utf-8")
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
            plan = build_launch_plan(
                resolved.config,
                algorithm=resolved.algorithm,
                config_path=str(root / "cfg.yaml"),
                env={},
                capture_module_probe=lambda _command, _modules: [],
            )
            server_services = [
                s
                for s in plan.services
                if s.command.label.startswith("capture-server-")
            ]
            self.assertEqual(len(server_services), 1)
            self.assertEqual(
                server_services[0].command.env["SPECFORGE_MTP_MODEL_PATH"],
                str(target),
            )

    def test_offline_capture_to_canonical_dmtp_training_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = target_directory(root / "target")
            draft = dmtp_model_config()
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


if __name__ == "__main__":
    unittest.main()
