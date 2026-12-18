"""Tests for native mtp_hidden capture in the standalone SGLang capture plugin."""

from __future__ import annotations

import ctypes
import os
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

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


class _BufferStore:
    """Minimal in-memory Mooncake store stand-in with zero specforge dependency."""

    def __init__(self):
        self.values = {}

    def register_buffer(self, ptr, size):
        return 0

    def unregister_buffer(self, ptr):
        return 0

    def batch_put_from(self, keys, pointers, sizes, config):
        for key, ptr, size in zip(keys, pointers, sizes):
            self.values[key] = ctypes.string_at(ptr, size)
        return [0] * len(keys)


class _InstallMode:
    NULL = "null"


def _fake_sglang_modules(attn_tp_rank, *, mtp_enabled, chunked_prefill_size=-1):
    disagg_mod = types.ModuleType("sglang.srt.disaggregation.mode")
    disagg_mod.DisaggregationMode = _InstallMode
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
    rt_mod.get_schedule = lambda: SimpleNamespace(
        chunked_prefill_size=chunked_prefill_size
    )
    return {
        "sglang": types.ModuleType("sglang"),
        "sglang.srt": types.ModuleType("sglang.srt"),
        "sglang.srt.disaggregation": types.ModuleType("sglang.srt.disaggregation"),
        "sglang.srt.disaggregation.mode": disagg_mod,
        "sglang.srt.runtime_context": rt_mod,
    }


class _InstallRunner:
    forward_observer = None

    def __init__(self):
        self.model_config = SimpleNamespace(
            model_path="org/target", revision="test-revision"
        )
        self.load_config = SimpleNamespace(download_dir="/custom/hf-cache")
        self.device = "cpu"
        self.dtype = torch.float32


def _install_scheduler(*, disable_radix_cache=True):
    return SimpleNamespace(
        disaggregation_mode=_InstallMode.NULL,
        disable_radix_cache=disable_radix_cache,
        server_args=SimpleNamespace(),
        tp_worker=SimpleNamespace(model_runner=_InstallRunner()),
        defer_response=lambda *a, **k: None,
        output_streamer=SimpleNamespace(spec_capture_results=None),
    )


class DMTPCapturePluginTest(unittest.TestCase):
    def test_sink_publishes_mtp_feature(self):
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

    def test_frozen_provider_supplies_missing_native_mtp(self):
        runtime = _runtime()
        runtime.mtp_capture = lambda ids, hidden: hidden + ids[:, None]
        spec = _spec("dmtp")
        spec["features"]["mtp_hidden"] = "mtp_hidden_states"
        batch = SimpleNamespace(reqs=[_req("dmtp", 3, spec)])
        logits = _logits_output(3)
        expected = logits.last_hidden_states + torch.arange(3)[:, None]
        output = runtime.observer.after_forward(
            batch, _forward_batch([3]), logits, can_run_graph=False
        )
        output.copy_to_host(_host_copy).consume(batch, [])
        samples, _ = runtime.sink.submissions[0]
        torch.testing.assert_close(samples[0][3], expected)

    def test_frozen_provider_rejects_partial_prefill_without_failing_batch(self):
        runtime = _runtime()
        runtime.mtp_capture = lambda ids, hidden: hidden + ids[:, None]
        cached_spec = _spec("cached")
        full_spec = _spec("full")
        cached_spec["features"]["mtp_hidden"] = "mtp_hidden_states"
        full_spec["features"]["mtp_hidden"] = "mtp_hidden_states"
        batch = SimpleNamespace(
            reqs=[_req("cached", 5, cached_spec), _req("full", 3, full_spec)]
        )
        logits = _logits_output(5)
        output = runtime.observer.after_forward(
            batch,
            _forward_batch([2, 3], [3, 0]),
            logits,
            can_run_graph=False,
        )
        output.copy_to_host(_host_copy).consume(batch, [])
        self.assertIn("uncached prefill", str(runtime.results["cached"]))
        samples, _ = runtime.sink.submissions[0]
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0][0]["sample_id"], "full")
        expected = logits.last_hidden_states[2:] + torch.arange(3)[:, None]
        torch.testing.assert_close(samples[0][3], expected)

    def test_frozen_provider_rejects_multimodal_request(self):
        runtime = _runtime()
        runtime.mtp_capture = lambda ids, hidden: hidden + ids[:, None]
        spec = _spec("mm")
        spec["features"]["mtp_hidden"] = "mtp_hidden_states"
        request = _req("mm", 3, spec)
        request.multimodal_inputs = SimpleNamespace()
        batch = SimpleNamespace(reqs=[request])
        output = runtime.observer.after_forward(
            batch, _forward_batch([3]), _logits_output(3), can_run_graph=False
        )
        output.copy_to_host(_host_copy).consume(batch, [])
        self.assertIn("text-only", str(runtime.results["mm"]))
        self.assertEqual(runtime.sink.submissions, [])

    def test_native_mtp_takes_priority_over_frozen_provider(self):
        runtime = _runtime()
        runtime.mtp_capture = lambda *_: self.fail("frozen provider must not run")
        spec = _spec("dmtp")
        spec["features"]["mtp_hidden"] = "mtp_hidden_states"
        batch = SimpleNamespace(reqs=[_req("dmtp", 3, spec)])
        logits = _logits_output(3)
        logits.mtp_hidden_states = logits.last_hidden_states + 50
        expected = logits.mtp_hidden_states.clone()
        output = runtime.observer.after_forward(
            batch, _forward_batch([3]), logits, can_run_graph=False
        )
        torch.testing.assert_close(output.mtp_hidden, expected)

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

        for rank in (0, 1):
            with patch.dict(sys.modules, _fake_sglang_modules(rank, mtp_enabled=True)):
                sched = _install_scheduler()
                rt = plugin_capture.install(sched)
                self.addCleanup(rt.sink._executor.shutdown)
                self.assertTrue(rt.mtp_hidden_enabled)
                state = SimpleNamespace(internal_state={})
                plugin._capture_internal_state(state, sched)
                self.assertIs(state.internal_state["spec_capture_mtp_hidden"], True)

        with patch.dict(sys.modules, _fake_sglang_modules(0, mtp_enabled=False)):
            plain_sched = _install_scheduler()
            plain_rt = plugin_capture.install(plain_sched)
            self.addCleanup(plain_rt.sink._executor.shutdown)
            self.assertFalse(plain_rt.mtp_hidden_enabled)
            state = SimpleNamespace(internal_state={})
            plugin._capture_internal_state(state, plain_sched)
            self.assertNotIn("spec_capture_mtp_hidden", state.internal_state)

    def test_install_frozen_fallback_advertises_on_every_rank(self):
        import specforge_sglang_capture as plugin
        from specforge_sglang_capture import capture as plugin_capture

        with (
            patch.dict(os.environ, {"SPECFORGE_FROZEN_MTP_CAPTURE": "1"}),
            patch(
                "specforge_sglang_capture.mtp_capture.FrozenMTPCapture.from_pretrained",
                return_value=lambda ids, hidden: hidden,
            ) as load,
        ):
            for rank in (0, 1):
                with patch.dict(
                    sys.modules,
                    _fake_sglang_modules(
                        rank, mtp_enabled=False, chunked_prefill_size=None
                    ),
                ):
                    sched = _install_scheduler()
                    rt = plugin_capture.install(sched)
                    self.addCleanup(rt.sink._executor.shutdown)
                    self.assertTrue(rt.mtp_hidden_enabled)
                    state = SimpleNamespace(internal_state={})
                    plugin._capture_internal_state(state, sched)
                    self.assertIs(state.internal_state["spec_capture_mtp_hidden"], True)
                    if rank == 0:
                        load.assert_called_once_with(
                            "org/target",
                            device="cpu",
                            dtype=torch.float32,
                            revision="test-revision",
                            download_dir="/custom/hf-cache",
                        )
                        self.assertIsNotNone(rt.mtp_capture)
                    else:
                        load.assert_not_called()
                        self.assertIsNone(rt.mtp_capture)
                load.reset_mock()

    def test_install_frozen_fallback_rejects_invalid_server_configuration(self):
        from specforge_sglang_capture import capture as plugin_capture

        with patch.dict(os.environ, {"SPECFORGE_FROZEN_MTP_CAPTURE": "1"}):
            with patch.dict(
                sys.modules,
                _fake_sglang_modules(0, mtp_enabled=False, chunked_prefill_size=8192),
            ):
                with self.assertRaisesRegex(RuntimeError, "chunked prefill"):
                    plugin_capture.install(_install_scheduler())
            with patch.dict(sys.modules, _fake_sglang_modules(0, mtp_enabled=False)):
                with self.assertRaisesRegex(RuntimeError, "disable-radix-cache"):
                    plugin_capture.install(
                        _install_scheduler(disable_radix_cache=False)
                    )

    def test_install_prefers_native_mtp_over_frozen_env(self):
        from specforge_sglang_capture import capture as plugin_capture

        with (
            patch.dict(os.environ, {"SPECFORGE_FROZEN_MTP_CAPTURE": "1"}),
            patch(
                "specforge_sglang_capture.mtp_capture.FrozenMTPCapture.from_pretrained"
            ) as load,
            patch.dict(
                sys.modules,
                _fake_sglang_modules(0, mtp_enabled=True, chunked_prefill_size=8192),
            ),
        ):
            sched = _install_scheduler()
            rt = plugin_capture.install(sched)
            self.addCleanup(rt.sink._executor.shutdown)
            self.assertTrue(rt.mtp_hidden_enabled)
            self.assertIsNone(rt.mtp_capture)
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
