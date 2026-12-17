# coding=utf-8
"""Unit tests for the server-side spec-capture transport (no GPU, no server).

A stub ``post_fn`` stands in for the SGLang plugin: it writes raw
tensor bytes into the shared fake Mooncake backend at the sink's key layout
(``{store_id}/{sample_id}/g{gen}/{name}``) and returns the
``meta_info["spec_capture"]`` result rows — i.e. it emulates
the plugin's ``SpecCaptureSink`` byte-for-
byte. The tests then drive the REAL client stack over it:
``SGLangServerCaptureAdapter.produce_refs`` -> contract verification from
FeatureSpecs -> ``MooncakeFeatureStore.adopt`` -> ``RolloutWorker`` commit ->
zero-copy ``MooncakeFeatureStore.get``. The real-server end-to-end lives in
``test_server_capture_gate.py`` (opt-in, needs GPU + mooncake master).
"""

import ctypes
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest import mock

import torch

from specforge.algorithms.common.providers import resolve_server_capture_layout
from specforge.inference.adapters.server_capture import (
    ServerCaptureFailure,
    ServerCaptureSchema,
    SGLangServerCaptureAdapter,
    detect_server_capture,
)
from specforge.inference.capture import (
    CaptureConfig,
    CaptureMismatchError,
    verify_capture_specs,
)
from specforge.runtime.contracts import FeatureSpec, PromptTask, SampleRef
from specforge.runtime.data_plane.mooncake_store import MooncakeFeatureStore
from tests.test_algorithms.fixtures import builtin_algorithm_registry

HIDDEN = 8
AUX_LAYERS = (2, 5, 8)


class _FakeMooncakeStore:
    """API-subset fake (mirrors test_mooncake_store's), shared server<->client."""

    def __init__(self) -> None:
        self._d = {}
        self.last_config = None

    def is_exist(self, key):
        return 1 if key in self._d else 0

    def register_buffer(self, ptr, size):
        return 0

    def unregister_buffer(self, ptr):
        return 0

    def put_from(self, key, ptr, size, config=None):
        self.last_config = config
        self._d[key] = ctypes.string_at(ptr, size)
        return 0

    def get_into(self, key, ptr, size):
        data = self._d.get(key)
        if not data:
            return -1
        n = min(size, len(data))
        ctypes.memmove(ptr, data, n)
        return n

    def remove(self, key):
        self._d.pop(key, None)
        return 0

    def get_size(self, key):
        return len(self._d.get(key, b""))


def _dtype_str(t: torch.Tensor) -> str:
    return str(t.dtype).replace("torch.", "")


class _StubCaptureServer:
    """Emulates the plugin server: sink writes + meta_info result rows."""

    def __init__(
        self,
        backend: _FakeMooncakeStore,
        *,
        hidden: int = HIDDEN,
        aux_width: int = len(AUX_LAYERS) * HIDDEN,
        aux_layer_ids=AUX_LAYERS,
        error_sample_ids=(),
    ) -> None:
        self.backend = backend
        self.hidden = hidden
        self.aux_width = aux_width
        self.aux_layer_ids = None if aux_layer_ids is None else list(aux_layer_ids)
        self.error_sample_ids = set(error_sample_ids)
        self.expected: Dict[str, Dict[str, torch.Tensor]] = {}

    def _put(self, key: str, t: torch.Tensor) -> None:
        t = t.detach().cpu().contiguous()
        self.backend.put_from(key, t.data_ptr(), t.element_size() * t.numel())

    def _specs(self, json_body: Dict[str, Any]) -> List[Dict[str, Any]]:
        assert "spec_capture" not in json_body
        params = json_body["sampling_params"]
        assert isinstance(params, list) and len(params) == len(json_body["input_ids"])
        for item in params:
            assert item["max_new_tokens"] == 0 and item["temperature"] == 0.0
        return _request_specs(json_body)

    def _result(self, result: Dict[str, Any]) -> Any:
        return [result]

    def __call__(self, url: str, json_body: Dict[str, Any], timeout: float):
        assert url.endswith("/generate")
        rows: List[Dict[str, Any]] = []
        for input_ids, spec in zip(json_body["input_ids"], self._specs(json_body)):
            sid, gen = spec["sample_id"], int(spec["gen"])
            if sid in self.error_sample_ids:
                rows.append(
                    {
                        "meta_info": {
                            "spec_capture": self._result(
                                {"sample_id": sid, "error": "injected sink error"}
                            )
                        }
                    }
                )
                continue
            length = len(input_ids)
            torch.manual_seed(length + gen)
            written: Dict[str, torch.Tensor] = {}
            feats: Dict[str, Dict[str, Any]] = {}

            def _write(name: str, t: torch.Tensor) -> None:
                self._put(f"{spec['store_id']}/{sid}/g{gen}/{name}", t)
                written[name] = t
                feats[name] = {"shape": list(t.shape), "dtype": _dtype_str(t)}

            mapping = spec["features"]
            if "aux" in mapping:
                _write(
                    mapping["aux"],
                    torch.randn(1, length, self.aux_width, dtype=torch.bfloat16),
                )
            if "last_hidden" in mapping:
                _write(
                    mapping["last_hidden"],
                    torch.randn(1, length, self.hidden, dtype=torch.bfloat16),
                )
            for item in spec.get("passthrough", []):
                _write(
                    item["name"],
                    torch.tensor(item["data"], dtype=torch.int64).reshape(
                        item["shape"]
                    ),
                )
            self.expected[sid] = written
            rows.append(
                {
                    "meta_info": {
                        "spec_capture": self._result(
                            {
                                "sample_id": sid,
                                "store_id": spec["store_id"],
                                "gen": gen,
                                "aux_layer_ids": self.aux_layer_ids,
                                "features": feats,
                            }
                        )
                    }
                }
            )
        return rows


def _request_specs(body):
    return [
        json.loads(p["custom_params"]["spec_capture"]) for p in body["sampling_params"]
    ]


class _FakeController:
    def __init__(self):
        self.committed: List[SampleRef] = []
        self.failed: List[Dict[str, Any]] = []
        self.leased: List[PromptTask] = []

    def register_rollout_worker(self, info):
        return info.get("worker_id") or "w0"

    def lease_prompt_tasks(self, worker_id, max_tasks):
        out, self.leased = self.leased[:max_tasks], self.leased[max_tasks:]
        return out

    def commit_samples(self, worker_id, refs):
        self.committed.extend(refs)

    def fail_prompt_tasks(self, worker_id, task_ids, *, reason, retryable):
        self.failed.append(
            {"task_ids": list(task_ids), "reason": reason, "retryable": retryable}
        )


def _task(i: int, length: int) -> PromptTask:
    return PromptTask(
        task_id=f"t{i}",
        run_id="run0",
        source_id="unit",
        payload={
            "input_ids": list(range(1, length + 1)),
            "loss_mask": [0] * (length // 2) + [1] * (length - length // 2),
        },
        max_length=length,
    )


def _eagle3_contract() -> CaptureConfig:
    return CaptureConfig.from_strategy(
        required_features={
            "input_ids",
            "loss_mask",
            "hidden_states",
            "target_last_hidden_states",
        },
        aux_hidden_state_layer_ids=AUX_LAYERS,
        target_repr="hidden_state",
        target_hidden_size=HIDDEN,
    )


def _dflash_contract() -> CaptureConfig:
    return CaptureConfig.from_strategy(
        required_features={"input_ids", "hidden_states", "loss_mask"},
        aux_hidden_state_layer_ids=AUX_LAYERS,
        target_repr="hidden_state",
        target_hidden_size=HIDDEN,
    )


def _dspark_contract() -> CaptureConfig:
    return CaptureConfig.from_strategy(
        required_features={
            "input_ids",
            "hidden_states",
            "loss_mask",
            "target_last_hidden_states",
        },
        aux_hidden_state_layer_ids=AUX_LAYERS,
        target_repr="hidden_state",
        target_hidden_size=HIDDEN,
    )


def _capture_schema(algorithm: str, *, teacher_metrics: bool = True):
    registration = builtin_algorithm_registry(teacher_metrics=teacher_metrics).resolve(
        algorithm
    )
    config = SimpleNamespace(
        training=SimpleNamespace(objective_options={"teacher_metrics": teacher_metrics})
    )
    layout = resolve_server_capture_layout(registration, config, modality="text")
    return ServerCaptureSchema(
        aux_feature=layout.aux_feature,
        last_hidden_feature=layout.last_hidden_feature,
        passthrough=layout.passthrough,
        attention_mask_feature=layout.attention_mask_feature,
    )


class _GenericRequestInputAdapter:
    def __init__(self, request_inputs):
        self.request_inputs = request_inputs
        self.seen_tasks = None

    def load_input_tools(self, config):
        return config

    def prepare_prompts(self, config, input_tools, *, draft_config):
        return []

    def build_request_inputs(self, tasks):
        self.seen_tasks = list(tasks)
        return self.request_inputs


def _mk(
    algorithm="eagle3",
    server=None,
    backend=None,
    request_input_adapter=None,
    teacher_metrics=True,
    server_capture="plugin",
    server_info_fn=None,
    prefix_cache=False,
    prefix_auto_plan=None,
    prefix_cache_verified=False,
):
    backend = backend or _FakeMooncakeStore()
    if server is None:
        server = _StubCaptureServer(backend)
    if server_info_fn is None and prefix_cache is not False:
        server_info_fn = lambda _url, _timeout: {
            "internal_states": [
                {
                    "spec_capture_backend": "plugin",
                    "spec_capture_prefix_page_size": 4,
                    "spec_capture_prefix_capacity_tokens": 1024,
                }
            ]
        }
    store = MooncakeFeatureStore(store=backend, store_id="run0")
    adapter = SGLangServerCaptureAdapter(
        "http://server:30000",
        store,
        run_id="run0",
        algorithm=algorithm,
        schema=_capture_schema(algorithm, teacher_metrics=teacher_metrics),
        request_input_adapter=request_input_adapter,
        post_fn=server,
        server_capture=server_capture,
        server_info_fn=server_info_fn,
        prefix_cache=prefix_cache,
        prefix_auto_plan=prefix_auto_plan,
        prefix_cache_verified=prefix_cache_verified,
    )
    return backend, server, store, adapter


class TestServerCaptureAdapter(unittest.TestCase):
    def test_prefix_miss_retries_only_missing_request(self):
        backend = _FakeMooncakeStore()
        server = _StubCaptureServer(backend)
        calls = []

        def post(url, json_body, timeout):
            body = json_body
            specs = _request_specs(body)
            calls.append((body["extra_key"], specs))
            if len(calls) == 1:
                first = {key: [values[0]] for key, values in body.items()}
                return server(url, first, timeout) + [
                    {
                        "meta_info": {
                            "spec_capture": [
                                {
                                    "sample_id": specs[1]["sample_id"],
                                    "error": "capture prefix hidden states are unavailable",
                                    "error_code": "prefix_cache_miss",
                                }
                            ]
                        }
                    }
                ]
            return server(url, body, timeout)

        _, _, _, adapter = _mk(
            algorithm="dflash", server=post, backend=backend, prefix_cache=True
        )
        refs = adapter.produce_refs(
            [_task(0, 5), _task(1, 6)], capture=_dflash_contract()
        )
        self.assertTrue(all(isinstance(ref, SampleRef) for ref in refs))
        self.assertEqual(len(calls), 2)
        (initial_keys, initial_specs), (retry_keys, retry_specs) = calls
        self.assertEqual(initial_keys[0], initial_keys[1])
        self.assertNotEqual(initial_keys[1], retry_keys[0])
        self.assertEqual(retry_specs, [dict(initial_specs[1], reuse_prefix=False)])

    def test_prefix_cache_true_fails_fast_when_layout_or_server_is_incompatible(self):
        custom_adapter = SimpleNamespace(
            build_request_inputs=lambda tasks: {
                "input_ids": [t.payload["input_ids"] for t in tasks]
            }
        )
        with self.assertRaisesRegex(ValueError, "request_input_adapter"):
            _mk(
                algorithm="dflash",
                request_input_adapter=custom_adapter,
                prefix_cache=True,
            )
        store = MooncakeFeatureStore(store=_FakeMooncakeStore(), store_id="run0")
        mtp_schema = ServerCaptureSchema(
            aux_feature="hidden_states",
            last_hidden_feature="target_last_hidden_states",
            passthrough=(
                ("input_ids", "input_ids", ()),
                ("loss_mask", "loss_mask", ()),
            ),
            mtp_hidden_feature="mtp_hidden_states",
        )
        with self.assertRaisesRegex(ValueError, "mtp_hidden"):
            SGLangServerCaptureAdapter(
                "http://server:30000",
                store,
                run_id="run0",
                algorithm="dflash",
                schema=mtp_schema,
                prefix_cache=True,
            )
        _, _, _, unconfigured = _mk(
            algorithm="dflash",
            prefix_cache=True,
            server_info_fn=lambda _url, _timeout: {
                "internal_states": [{"spec_capture_backend": "plugin"}]
            },
        )
        with self.assertRaisesRegex(RuntimeError, "does not advertise prefix-cache"):
            unconfigured.produce_refs([_task(0, 5)], capture=_dflash_contract())

    def test_prefix_cache_auto_resolves_lazily_on_first_request_and_retries(self):
        from specforge.inference.prefix_cache import PrefixCacheAutoPlan

        backend = _FakeMooncakeStore()
        server = _StubCaptureServer(backend)
        posted = []

        def recording_post(url, json_body, timeout):
            posted.append(json_body)
            return server(url, json_body, timeout)

        info_calls = 0

        def flaky_server_info(_url, _timeout):
            nonlocal info_calls
            info_calls += 1
            if info_calls == 1:
                raise OSError("server still booting")
            return {
                "internal_states": [
                    {
                        "spec_capture_backend": "plugin",
                        "spec_capture_prefix_page_size": 4,
                        "spec_capture_prefix_capacity_tokens": 1024,
                    }
                ]
            }

        plan = PrefixCacheAutoPlan(
            sampled_token_ids=tuple((1, 2, 3, 4, 10 + i) for i in range(16)),
            endpoint=0,
            num_endpoints=1,
            lease=2,
        )
        _, _, _, adapter = _mk(
            algorithm="dflash",
            server=recording_post,
            backend=backend,
            server_capture="auto",
            server_info_fn=flaky_server_info,
            prefix_cache="auto",
            prefix_auto_plan=plan,
        )
        self.assertEqual(info_calls, 0)
        with self.assertRaisesRegex(RuntimeError, "server still booting"):
            adapter.produce_refs([_task(0, 5)], capture=_dflash_contract())
        self.assertEqual(info_calls, 1)

        refs1 = adapter.produce_refs([_task(0, 5)], capture=_dflash_contract())
        refs2 = adapter.produce_refs([_task(1, 6)], capture=_dflash_contract())
        self.assertTrue(all(isinstance(ref, SampleRef) for ref in refs1 + refs2))
        self.assertEqual(info_calls, 2)
        self.assertEqual(posted[0]["extra_key"], posted[1]["extra_key"])
        self.assertTrue(_request_specs(posted[0])[0]["reuse_prefix"])

    def test_generic_adapter_inputs_merge_with_runtime_owned_request_fields(self):
        backend = _FakeMooncakeStore()
        server = _StubCaptureServer(backend)
        posted = []

        def recording_server(url, json_body, timeout):
            posted.append(json_body)
            return server(url, json_body, timeout)

        tasks = [_task(0, 4), _task(1, 6)]
        model_inputs = {
            "input_ids": [task.payload["input_ids"] for task in tasks],
            "multi_modal_data": {
                "image": ["image-0", "image-1"],
            },
        }
        input_adapter = _GenericRequestInputAdapter(model_inputs)
        _, _, _, capture_adapter = _mk(
            server=recording_server,
            backend=backend,
            request_input_adapter=input_adapter,
        )

        refs = capture_adapter.produce_refs(tasks, capture=_eagle3_contract())

        self.assertTrue(all(isinstance(ref, SampleRef) for ref in refs))
        self.assertEqual(tasks, input_adapter.seen_tasks)
        self.assertEqual(1, len(posted))
        request = posted[0]
        self.assertEqual(model_inputs["input_ids"], request["input_ids"])
        self.assertEqual(
            model_inputs["multi_modal_data"],
            request["multi_modal_data"],
        )
        self.assertEqual(
            {"temperature": 0.0, "max_new_tokens": 0},
            {
                k: request["sampling_params"][0][k]
                for k in ("temperature", "max_new_tokens")
            },
        )
        self.assertEqual(2, len(_request_specs(request)))
        self.assertEqual(2, len(request["extra_key"]))
        self.assertEqual(2, len(set(request["extra_key"])))
        self.assertTrue(all(len(value) == 32 for value in request["extra_key"]))

    def test_prompt_ids_must_match_before_adoption(self):
        backend = _FakeMooncakeStore()
        server = _StubCaptureServer(backend)
        tasks = [_task(i, 4) for i in range(3)]
        ids = [task.payload["input_ids"] for task in tasks]

        def post(url, json_body, timeout):
            self.assertTrue(json_body["return_prompt_token_ids"])
            rows = server(url, {**json_body, "input_ids": ids}, timeout)
            rows[0]["prompt_token_ids"] = ids[0]
            rows[1]["prompt_token_ids"] = [ids[1][0] + 1, *ids[1][1:]]
            return rows

        inputs = _GenericRequestInputAdapter(
            {"text": ["a", "b", "c"], "return_prompt_token_ids": True}
        )
        _, _, _, adapter = _mk(
            server=post, backend=backend, request_input_adapter=inputs
        )
        ref, mismatch, missing = adapter.produce_refs(tasks, capture=_eagle3_contract())
        self.assertIsInstance(ref, SampleRef)
        for failure in (mismatch, missing):
            self.assertFalse(failure.retryable)
            self.assertIn("prompt token IDs", failure.reason)
        self.assertTrue(backend._d)
        self.assertTrue(all(ref.sample_id in key for key in backend._d))

    def test_generic_adapter_cannot_override_runtime_owned_request_fields(self):
        task = _task(0, 4)
        for reserved_field in ("extra_key", "sampling_params", "spec_capture"):
            with self.subTest(field=reserved_field):
                input_adapter = _GenericRequestInputAdapter(
                    {
                        "input_ids": [task.payload["input_ids"]],
                        reserved_field: "plugin-owned",
                    }
                )
                _, _, _, capture_adapter = _mk(request_input_adapter=input_adapter)

                with self.assertRaisesRegex(
                    ValueError,
                    f"runtime-owned request fields: \\['{reserved_field}'\\]",
                ):
                    capture_adapter.produce_refs(
                        [task],
                        capture=_eagle3_contract(),
                    )

    def test_generic_adapter_must_return_nonempty_model_input_mapping(self):
        task = _task(0, 4)
        cases = (
            ([], TypeError, "must return a mapping"),
            ({}, ValueError, "returned no model inputs"),
        )
        for request_inputs, exception_type, message in cases:
            with self.subTest(request_inputs=request_inputs):
                _, _, _, capture_adapter = _mk(
                    request_input_adapter=_GenericRequestInputAdapter(request_inputs)
                )
                with self.assertRaisesRegex(exception_type, message):
                    capture_adapter.produce_refs(
                        [task],
                        capture=_eagle3_contract(),
                    )

    def test_required_loss_mask_never_defaults_to_all_ones(self):
        task = PromptTask(
            task_id="t0",
            run_id="run0",
            source_id="unit",
            payload={"input_ids": [1, 2, 3]},
            max_length=3,
        )
        backend, server, _, adapter = _mk()

        with self.assertRaisesRegex(
            ValueError, "required capture payload 'loss_mask' is missing"
        ):
            adapter.produce_refs([task], capture=_eagle3_contract())

        self.assertFalse(server.expected)
        self.assertFalse(backend._d)

    def test_eagle3_refs_and_zero_copy_roundtrip(self):
        backend, server, store, adapter = _mk()
        tasks = [_task(0, 6), _task(1, 9)]
        refs = adapter.produce_refs(tasks, capture=_eagle3_contract())
        self.assertEqual(len(refs), 2)
        for task, ref in zip(tasks, refs):
            self.assertIsInstance(ref, SampleRef)
            self.assertEqual(ref.sample_id, f"run0:{task.task_id}")
            self.assertEqual(ref.strategy, "eagle3")
            self.assertEqual(ref.metadata["generation"], 1)
            self.assertEqual(ref.metadata["transport"], "sglang_server_capture")
            mask = task.payload["loss_mask"]
            self.assertEqual(
                ref.metadata["valid_anchor_count"],
                sum(left > 0.5 and right > 0.5 for left, right in zip(mask, mask[1:])),
            )
            length = len(task.payload["input_ids"])
            self.assertEqual(
                ref.feature_specs["hidden_states"].shape,
                (1, length, len(AUX_LAYERS) * HIDDEN),
            )
            self.assertEqual(
                ref.feature_specs["target_last_hidden_states"].shape,
                (1, length, HIDDEN),
            )
            self.assertEqual(
                ref.feature_specs["target_last_hidden_states"].target_repr,
                "hidden_state",
            )
            # canonical objective input convention: [batch, sequence]
            self.assertEqual(ref.feature_specs["loss_mask"].shape, (1, length))
            # zero-copy consume: bytes come back bit-exact from the fake store
            out, handle = store.get(ref)
            for name, expected in server.expected[ref.sample_id].items():
                self.assertTrue(
                    torch.equal(out[name], expected),
                    f"{name} mismatch after zero-copy roundtrip",
                )
            store.release(handle)
        # consume-once: released samples are physically freed
        self.assertFalse(any(backend._d))

    def test_dflash_schema_includes_teacher_hidden_for_metrics(self):
        backend, server, store, adapter = _mk(algorithm="dflash")
        refs = adapter.produce_refs([_task(0, 5)], capture=_dflash_contract())
        (ref,) = refs
        self.assertIsInstance(ref, SampleRef)
        self.assertEqual(
            sorted(ref.feature_specs),
            [
                "hidden_states",
                "input_ids",
                "loss_mask",
                "target_last_hidden_states",
            ],
        )
        self.assertEqual(
            ref.feature_specs["hidden_states"].shape,
            (1, 5, len(AUX_LAYERS) * HIDDEN),
        )
        self.assertEqual(ref.feature_specs["loss_mask"].shape, (1, 5))
        out, _ = store.get(ref)
        self.assertEqual(out["input_ids"].tolist(), [list(range(1, 6))])
        self.assertEqual(out["target_last_hidden_states"].shape, (1, 5, HIDDEN))

    def test_dflash_without_teacher_metrics_never_writes_or_fetches_last_hidden(self):
        backend = _FakeMooncakeStore()
        server = _StubCaptureServer(backend)
        posted = []

        def recording_server(url, json_body, timeout):
            posted.append(json_body)
            return server(url, json_body, timeout)

        _, _, store, adapter = _mk(
            algorithm="dflash",
            server=recording_server,
            backend=backend,
            teacher_metrics=False,
        )
        tasks = [_task(0, 5), _task(1, 7)]
        refs = adapter.produce_refs(tasks, capture=_dflash_contract())

        # The server is asked for the aux artifact only, so its sink never
        # stages or puts the final hidden state.
        self.assertEqual(
            [{"aux": "hidden_states"}] * 2,
            [payload["features"] for payload in _request_specs(posted[0])],
        )
        self.assertFalse(any("target_last_hidden_states" in key for key in backend._d))
        teacher_refs = _mk(algorithm="dflash")[3].produce_refs(
            tasks, capture=_dflash_contract()
        )
        collate = (
            builtin_algorithm_registry()
            .resolve("dflash")
            .providers.server_streaming_for("text")
            .build_collator()
        )
        fetched = []
        for ref, teacher_ref, task in zip(refs, teacher_refs, tasks):
            self.assertIsInstance(ref, SampleRef)
            self.assertEqual(
                ["hidden_states", "input_ids", "loss_mask"],
                sorted(ref.feature_specs),
            )
            self.assertEqual(sorted(ref.feature_specs), sorted(ref.feature_keys))
            length = len(task.payload["input_ids"])
            self.assertEqual(
                teacher_ref.estimated_bytes - length * HIDDEN * 2,
                ref.estimated_bytes,
            )
            out, handle = store.get(ref)
            self.assertEqual(["hidden_states", "input_ids", "loss_mask"], sorted(out))
            fetched.append({key: value.clone() for key, value in out.items()})
            store.release(handle)
        batch = collate(fetched)
        self.assertEqual(
            ["attention_mask", "hidden_states", "input_ids", "loss_mask"], sorted(batch)
        )
        self.assertEqual((2, 7, len(AUX_LAYERS) * HIDDEN), batch["hidden_states"].shape)

    def test_dspark_schema_includes_target_last_hidden(self):
        backend, server, store, adapter = _mk(algorithm="dspark")
        refs = adapter.produce_refs([_task(0, 5)], capture=_dspark_contract())
        (ref,) = refs
        self.assertIsInstance(ref, SampleRef)
        self.assertEqual(ref.strategy, "dspark")
        self.assertEqual(
            sorted(ref.feature_specs),
            [
                "hidden_states",
                "input_ids",
                "loss_mask",
                "target_last_hidden_states",
            ],
        )
        self.assertEqual(
            ref.feature_specs["hidden_states"].shape,
            (1, 5, len(AUX_LAYERS) * HIDDEN),
        )
        self.assertEqual(
            ref.feature_specs["target_last_hidden_states"].shape,
            (1, 5, HIDDEN),
        )
        self.assertEqual(
            ref.feature_specs["target_last_hidden_states"].target_repr,
            "hidden_state",
        )
        out, _ = store.get(ref)
        self.assertIn("target_last_hidden_states", out)

    def test_batch_response_wrappers_are_normalized_by_sample_id(self):
        backend = _FakeMooncakeStore()
        server = _StubCaptureServer(backend)

        def wrapped_server(url, json_body, timeout):
            rows = server(url, json_body, timeout)
            results = [row["meta_info"]["spec_capture"] for row in rows]
            for row in rows:
                row["meta_info"]["spec_capture"] = [results]
            return [[row] for row in rows]

        _, _, _, adapter = _mk(
            algorithm="dflash", server=wrapped_server, backend=backend
        )
        refs = adapter.produce_refs(
            [_task(0, 5), _task(1, 6)], capture=_dflash_contract()
        )
        self.assertTrue(all(isinstance(ref, SampleRef) for ref in refs))

    def test_aux_width_mismatch_fails_loud_and_frees_keys(self):
        backend = _FakeMooncakeStore()
        server = _StubCaptureServer(backend, aux_width=HIDDEN)  # wrong width
        _, _, store, adapter = _mk(server=server, backend=backend)
        (result,) = adapter.produce_refs([_task(0, 4)], capture=_eagle3_contract())
        self.assertIsInstance(result, ServerCaptureFailure)
        self.assertFalse(result.retryable)
        self.assertIn("aux width", result.reason)
        # the mismatched sample's server-written keys were freed via abort
        self.assertFalse(any(backend._d), f"leaked keys: {list(backend._d)}")

    def test_missing_aux_layer_ids_fails_loud_and_frees_keys(self):
        backend = _FakeMooncakeStore()
        server = _StubCaptureServer(backend, aux_layer_ids=None)
        _, _, _, adapter = _mk(server=server, backend=backend)

        (result,) = adapter.produce_refs([_task(0, 4)], capture=_eagle3_contract())

        self.assertIsInstance(result, ServerCaptureFailure)
        self.assertFalse(result.retryable)
        self.assertIn("capture omitted aux-layer ids", result.reason)
        self.assertFalse(any(backend._d), f"leaked keys: {list(backend._d)}")

    def test_per_task_server_error_becomes_failure_marker(self):
        backend = _FakeMooncakeStore()
        server = _StubCaptureServer(backend, error_sample_ids={"run0:t0"})
        _, _, store, adapter = _mk(server=server, backend=backend)
        results = adapter.produce_refs(
            [_task(0, 4), _task(1, 4)], capture=_eagle3_contract()
        )
        self.assertIsInstance(results[0], ServerCaptureFailure)
        self.assertIn("injected sink error", results[0].reason)
        self.assertIsInstance(results[1], SampleRef)

    def test_rollout_worker_ref_path(self):
        from specforge.inference.rollout_worker import RolloutWorker

        backend = _FakeMooncakeStore()
        server = _StubCaptureServer(backend, error_sample_ids={"run0:t1"})
        _, _, _, adapter = _mk(server=server, backend=backend)
        controller = _FakeController()
        controller.leased = [_task(0, 4), _task(1, 4), _task(2, 7)]
        worker = RolloutWorker(
            controller,
            adapter,
            _eagle3_contract(),
            worker_id="w0",
        )
        worker.start()
        refs = worker.run_once(max_tasks=8)
        self.assertEqual(len(refs), 2)
        self.assertEqual(len(controller.committed), 2)
        self.assertEqual(len(controller.failed), 1)
        self.assertEqual(controller.failed[0]["task_ids"], ["t1"])
        self.assertIn("injected sink error", controller.failed[0]["reason"])

    def test_adopt_enables_abort_of_server_written_keys(self):
        backend, server, store, adapter = _mk()
        (ref,) = adapter.produce_refs([_task(0, 4)], capture=_eagle3_contract())
        self.assertTrue(any(backend._d))
        store.abort(ref.sample_id, reason="unit")  # adopt() made this effective
        self.assertFalse(any(backend._d))
        with self.assertRaises(KeyError):
            store.get(ref)

    def test_retry_reuses_generation_after_a_lost_response(self):
        backend, server, store, adapter = _mk()
        initial = PromptTask(
            task_id="t0",
            run_id="run0",
            source_id="unit",
            payload={"input_ids": [1, 2, 3], "loss_mask": [0, 1, 1]},
            max_length=3,
        )
        original_post = adapter.post_fn
        requests = []
        cache_keys = []

        def lose_first_response(url, json_body, timeout):
            requests.append(_request_specs(json_body)[0])
            cache_keys.append(json_body["extra_key"][0])
            response = original_post(url, json_body, timeout)
            if len(requests) == 1:
                raise ConnectionError("response lost after server write")
            return response

        adapter.post_fn = lose_first_response
        with self.assertRaisesRegex(ConnectionError, "response lost"):
            adapter.produce_refs([initial], capture=_eagle3_contract())
        self.assertTrue(backend._d)
        self.assertTrue(all("/g1/" in key for key in backend._d))

        retry = PromptTask(
            task_id=initial.task_id,
            run_id=initial.run_id,
            source_id=initial.source_id,
            payload=initial.payload,
            max_length=initial.max_length,
            attempt=1,
        )
        (ref,) = adapter.produce_refs([retry], capture=_eagle3_contract())

        self.assertEqual(1, ref.metadata["generation"])
        self.assertEqual([False, True], [request["replace"] for request in requests])
        self.assertNotEqual(cache_keys[0], cache_keys[1])
        self.assertEqual(0, store.discard_external_attempts())
        self.assertTrue(all("/g1/" in key for key in backend._d))
        self.assertFalse(any("/g2/" in key for key in backend._d))

    def test_terminal_lost_response_is_reclaimed_without_a_ref(self):
        backend, server, store, adapter = _mk()

        def lose_response(url, json_body, timeout):
            server(url, json_body, timeout)
            raise ConnectionError("response lost after server write")

        adapter.post_fn = lose_response
        with self.assertRaisesRegex(ConnectionError, "response lost"):
            adapter.produce_refs([_task(0, 4)], capture=_eagle3_contract())

        self.assertTrue(backend._d)
        self.assertEqual(1, store.health()["provisional_external"])
        self.assertEqual(
            1,
            store.discard_external_attempts(reason="terminal-producer-cleanup"),
        )
        self.assertFalse(backend._d)
        self.assertEqual(0, store.health()["provisional_external"])

    def test_later_invalid_row_does_not_strand_an_adopted_prefix(self):
        backend = _FakeMooncakeStore()
        server = _StubCaptureServer(backend)

        def corrupt_second_identity(url, json_body, timeout):
            rows = server(url, json_body, timeout)
            rows[1]["meta_info"]["spec_capture"][0]["store_id"] = "wrong-store"
            return rows

        _, _, store, adapter = _mk(
            server=corrupt_second_identity,
            backend=backend,
        )
        with self.assertRaisesRegex(RuntimeError, "wrong object identity"):
            adapter.produce_refs(
                [_task(0, 4), _task(1, 4)],
                capture=_eagle3_contract(),
            )

        self.assertEqual(0, store.health()["resident_samples"])
        self.assertEqual(2, store.health()["provisional_external"])
        self.assertEqual(2, store.discard_external_attempts())
        self.assertFalse(backend._d)

    def test_failed_provisional_cleanup_remains_retryable(self):
        backend = _FakeMooncakeStore()
        store = MooncakeFeatureStore(store=backend, store_id="run0")
        key = "run0/run0:t0/g1/input_ids"
        backend._d[key] = b"captured"
        store.track_external_attempt(
            "run0:t0",
            generation=1,
            feature_names=["input_ids"],
        )

        original_remove = backend.remove
        original_exists = backend.is_exist
        backend.remove = lambda _key: -1

        def unavailable(_key):
            raise RuntimeError("metadata unavailable")

        backend.is_exist = unavailable
        with self.assertRaisesRegex(RuntimeError, "metadata unavailable"):
            store.discard_external_attempts()

        health = store.health()
        self.assertEqual(1, health["resident_samples"])
        self.assertEqual(1, health["provisional_external"])
        self.assertEqual(1, health["release_pending"])

        backend.remove = original_remove
        backend.is_exist = original_exists
        store.drain_pending_removals(retry_interval_s=0)
        self.assertFalse(backend._d)
        self.assertEqual(0, store.health()["provisional_external"])

    def test_verify_specs_matches_tensor_verification_semantics(self):
        contract = _eagle3_contract()
        names = dict(
            aux_feature_name="hidden_states",
            target_feature_name="target_last_hidden_states",
        )
        specs = {
            n: FeatureSpec(name=n, shape=s, dtype="bfloat16")
            for n, s in {
                "input_ids": (1, 4),
                "attention_mask": (1, 4),
                "loss_mask": (1, 4, 1),
                "hidden_states": (1, 4, len(AUX_LAYERS) * HIDDEN),
                "target_last_hidden_states": (1, 4, HIDDEN),
            }.items()
        }
        verify_capture_specs(
            specs, contract, sample_id="s0", recorded_aux_layer_ids=AUX_LAYERS, **names
        )
        bad = dict(specs)
        bad["hidden_states"] = FeatureSpec(
            name="hidden_states", shape=(1, 4, HIDDEN), dtype="bfloat16"
        )
        with self.assertRaises(CaptureMismatchError):
            verify_capture_specs(bad, contract, sample_id="s0", **names)
        with self.assertRaises(CaptureMismatchError):
            verify_capture_specs(
                specs,
                contract,
                sample_id="s0",
                recorded_aux_layer_ids=(1, 2, 3),
                **names,
            )

    def test_transport_requires_an_injected_capture_schema(self):
        backend = _FakeMooncakeStore()
        store = MooncakeFeatureStore(store=backend, store_id="run0")
        with self.assertRaisesRegex(TypeError, "injected ServerCaptureSchema"):
            SGLangServerCaptureAdapter(
                "http://server:30000",
                store,
                run_id="run0",
                algorithm="eagle3",
                schema=object(),
            )


class _KeepAliveCaptureHandler(BaseHTTPRequestHandler):
    """HTTP/1.1 front for a stub capture server that records client ports."""

    protocol_version = "HTTP/1.1"

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        sample_ids = [spec["sample_id"] for spec in _request_specs(body)]
        with self.server.lock:
            self.server.requests.append((self.client_address[1], sample_ids))
        if self.server.status != 200:
            payload = b"injected server error"
        else:
            rows = self.server.capture(self.path, body, 0.0)
            payload = json.dumps(rows).encode()
        self.send_response(self.server.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


class TestServerCapturePluginTransport(unittest.TestCase):
    """The same client stack against a server running the capture plugin."""

    def test_spec_rides_custom_params_as_one_json_string_per_request(self):
        posted = []
        backend = _FakeMooncakeStore()
        server = _StubCaptureServer(backend)

        def post(url, json_body, timeout):
            posted.append(json_body)
            return server(url, json_body, timeout)

        _, _, _, adapter = _mk(server=post, backend=backend, server_capture="plugin")
        refs = adapter.produce_refs(
            [_task(0, 4), _task(1, 6)], capture=_eagle3_contract()
        )

        self.assertTrue(all(isinstance(ref, SampleRef) for ref in refs))
        (body,) = posted
        specs = [
            json.loads(item["custom_params"]["spec_capture"])
            for item in body["sampling_params"]
        ]
        self.assertEqual([spec["sample_id"] for spec in specs], ["run0:t0", "run0:t1"])
        self.assertEqual(len(body["extra_key"]), 2)

    def test_eagle3_refs_and_zero_copy_roundtrip(self):
        backend, server, store, adapter = _mk(server_capture="plugin")
        tasks = [_task(0, 6), _task(1, 9)]
        refs = adapter.produce_refs(tasks, capture=_eagle3_contract())
        for task, ref in zip(tasks, refs):
            self.assertIsInstance(ref, SampleRef)
            length = len(task.payload["input_ids"])
            self.assertEqual(
                ref.feature_specs["hidden_states"].shape,
                (1, length, len(AUX_LAYERS) * HIDDEN),
            )
            out, handle = store.get(ref)
            for name, expected in server.expected[ref.sample_id].items():
                self.assertTrue(torch.equal(out[name], expected), name)
            store.release(handle)
        self.assertFalse(any(backend._d))

    def test_dspark_refs_carry_the_target_last_hidden(self):
        _, _, _, adapter = _mk(algorithm="dspark", server_capture="plugin")
        (ref,) = adapter.produce_refs([_task(0, 5)], capture=_dspark_contract())
        self.assertIsInstance(ref, SampleRef)
        self.assertIn("target_last_hidden_states", ref.feature_specs)

    def test_per_task_server_error_becomes_failure_marker(self):
        backend = _FakeMooncakeStore()
        server = _StubCaptureServer(backend, error_sample_ids={"run0:t1"})
        _, _, _, adapter = _mk(server=server, backend=backend, server_capture="plugin")
        ok, failed = adapter.produce_refs(
            [_task(0, 4), _task(1, 4)], capture=_eagle3_contract()
        )
        self.assertIsInstance(ok, SampleRef)
        self.assertIsInstance(failed, ServerCaptureFailure)
        self.assertIn("injected sink error", failed.reason)

    def test_missing_result_names_the_plugin(self):
        _, _, _, adapter = _mk(
            server=lambda url, json_body, timeout: [{"meta_info": {}}],
            server_capture="plugin",
        )
        (failure,) = adapter.produce_refs([_task(0, 4)], capture=_eagle3_contract())
        self.assertIsInstance(failure, ServerCaptureFailure)
        self.assertIn("specforge-sglang-capture plugin", failure.reason)

    def test_unknown_backend_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "server_capture must be one of"):
            _mk(server_capture="sidecar")
        with self.assertRaisesRegex(ValueError, "server_capture must be one of"):
            _mk(server_capture="patch")


PLUGIN_SERVER_INFO = {
    "enable_return_aux_hidden_states": True,
    "internal_states": [{"spec_capture_backend": "plugin"}],
}
PATCH_SERVER_INFO = {"enable_spec_capture": True, "internal_states": [{}]}


class TestServerCaptureAutoDetection(unittest.TestCase):
    """``server_capture="auto"`` reads the backend from ``/server_info``."""

    def _auto(self, *infos, stub=_StubCaptureServer):
        backend = _FakeMooncakeStore()
        server = stub(backend)
        posted, fetched = [], []
        replies = list(infos)

        def post(url, json_body, timeout):
            posted.append(json_body)
            return server(url, json_body, timeout)

        def server_info(url, timeout):
            fetched.append(url)
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

        _, _, store, adapter = _mk(
            server=post,
            backend=backend,
            server_capture="auto",
            server_info_fn=server_info,
        )
        return adapter, store, posted, fetched

    def test_detects_each_backend_once(self):
        for info, stub, expected in (
            (PLUGIN_SERVER_INFO, _StubCaptureServer, "plugin"),
        ):
            with self.subTest(expected):
                adapter, _, posted, fetched = self._auto(info, stub=stub)
                self.assertEqual(adapter.server_capture, "auto")
                for index in range(2):
                    (ref,) = adapter.produce_refs(
                        [_task(index, 4)], capture=_eagle3_contract()
                    )
                    self.assertIsInstance(ref, SampleRef)
                self.assertEqual(adapter.server_capture, expected)
                self.assertEqual(fetched, ["http://server:30000/server_info"])
                for body in posted:
                    self.assertNotIn("spec_capture", body)
                    self.assertIn("custom_params", body["sampling_params"][0])

    def test_server_without_capture_fails_before_any_write(self):
        for info in (
            # Stock SGLang, or the plugin installed without SPECFORGE_SPEC_CAPTURE=1.
            {"enable_return_aux_hidden_states": True, "internal_states": [{}]},
            PATCH_SERVER_INFO,
        ):
            with self.subTest(info=info):
                adapter, store, posted, _ = self._auto(info)
                with (
                    mock.patch.object(store, "track_external_attempt") as track,
                    self.assertRaisesRegex(
                        RuntimeError,
                        "advertises no spec capture.*"
                        "SPECFORGE_SPEC_CAPTURE=1.*DISAGG_SERVER_CAPTURE",
                    ),
                ):
                    adapter.produce_refs([_task(0, 4)], capture=_eagle3_contract())
                track.assert_not_called()
                self.assertEqual(posted, [])
                self.assertEqual(adapter.server_capture, "auto")

    def test_unreadable_server_info_is_detected_again_on_the_next_request(self):
        adapter, _, posted, fetched = self._auto(
            ConnectionError("connection refused"), PLUGIN_SERVER_INFO
        )
        with self.assertRaisesRegex(
            RuntimeError, "cannot read http://server:30000/server_info.*refused"
        ):
            adapter.produce_refs([_task(0, 4)], capture=_eagle3_contract())
        self.assertEqual(posted, [])
        (ref,) = adapter.produce_refs([_task(0, 4)], capture=_eagle3_contract())
        self.assertIsInstance(ref, SampleRef)
        self.assertEqual(adapter.server_capture, "plugin")
        self.assertEqual(len(fetched), 2)

    def test_default_server_info_fetch(self):
        response = mock.Mock()
        response.json.return_value = PLUGIN_SERVER_INFO
        backend = _FakeMooncakeStore()
        _, _, _, adapter = _mk(
            server=_StubCaptureServer(backend),
            backend=backend,
            server_capture="auto",
        )
        with mock.patch("requests.get", return_value=response) as get:
            (ref,) = adapter.produce_refs([_task(0, 4)], capture=_eagle3_contract())
        self.assertIsInstance(ref, SampleRef)
        get.assert_called_once_with("http://server:30000/server_info", timeout=30.0)
        response.raise_for_status.assert_called_once_with()

    def test_detect_server_capture_rejects_legacy_marker(self):
        self.assertEqual(
            detect_server_capture(PLUGIN_SERVER_INFO, server_url="u"), "plugin"
        )
        with self.assertRaisesRegex(RuntimeError, "^u advertises no spec capture"):
            detect_server_capture(PATCH_SERVER_INFO, server_url="u")
        with self.assertRaisesRegex(RuntimeError, "^u advertises no spec capture"):
            detect_server_capture({}, server_url="u")


class TestDefaultHttpTransport(unittest.TestCase):
    """The default ``post_fn`` over a real loopback HTTP/1.1 server."""

    def _serve(self, *, status=200):
        backend = _FakeMooncakeStore()
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), _KeepAliveCaptureHandler)
        httpd.daemon_threads = True
        httpd.capture = _StubCaptureServer(backend)
        httpd.status = status
        httpd.requests = []
        httpd.lock = threading.Lock()
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        store = MooncakeFeatureStore(store=backend, store_id="run0")
        adapter = SGLangServerCaptureAdapter(
            f"http://127.0.0.1:{httpd.server_address[1]}",
            store,
            run_id="run0",
            algorithm="eagle3",
            schema=_capture_schema("eagle3"),
        )
        return httpd, adapter

    def test_each_thread_reuses_one_keep_alive_connection(self):
        httpd, adapter = self._serve()
        contract = _eagle3_contract()
        for index in range(3):
            refs = adapter.produce_refs([_task(index, 5)], capture=contract)
            self.assertIsInstance(refs[0], SampleRef)

        errors = []

        def worker(first):
            try:
                for index in (first, first + 1):
                    refs = adapter.produce_refs([_task(index, 4)], capture=contract)
                    assert isinstance(refs[0], SampleRef), refs
            except Exception as exc:  # surfaced below
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(first,)) for first in (10, 20)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        self.assertEqual(errors, [])

        ports_by_caller = {}
        for port, sample_ids in httpd.requests:
            index = int(sample_ids[0].removeprefix("run0:t"))
            caller = "main" if index < 10 else index // 10 * 10
            ports_by_caller.setdefault(caller, set()).add(port)
        self.assertEqual(len(httpd.requests), 7)
        self.assertEqual(
            {caller: len(ports) for caller, ports in ports_by_caller.items()},
            {"main": 1, 10: 1, 20: 1},
        )
        distinct = set().union(*ports_by_caller.values())
        self.assertEqual(len(distinct), 3)

    def test_http_errors_still_fail_the_lease_batch(self):
        import requests

        _httpd, adapter = self._serve(status=500)
        with self.assertRaises(requests.HTTPError):
            adapter.produce_refs([_task(0, 4)], capture=_eagle3_contract())


class TestLoaderGcPump(unittest.TestCase):
    """Consumer-side frees are lease-deferred by Mooncake (remove during the
    get() read-lease fails, e.g. -706); release() parks them and the LOADER
    must pump gc() or every consumed sample leaks until the segment fills."""

    def test_loader_gc_pump_frees_lease_deferred_removes(self):
        import time as _time

        from specforge.runtime.data_plane.feature_dataloader import FeatureDataLoader

        TTL = 0.05

        class _LeaseFake(_FakeMooncakeStore):
            """Mooncake lease semantics: is_exist GRANTS a read lease (TTL),
            and a remove during a live lease fails (-706). get() probes
            existence, so the release-time remove always fails; a retry frees
            only if it runs after the TTL and is NOT preceded by another
            exist probe (the gc() ordering bug this pins)."""

            def __init__(self):
                super().__init__()
                self._lease_until = {}

            def is_exist(self, key):
                self._lease_until[key] = _time.monotonic() + TTL
                return super().is_exist(key)

            def remove(self, key):
                if _time.monotonic() < self._lease_until.get(key, 0.0):
                    return -706
                return super().remove(key)

        backend = _LeaseFake()
        store = MooncakeFeatureStore(
            store=backend, store_id="run0", max_release_attempts=100
        )
        refs = [
            store.put(
                {"x": torch.ones(2, 2)},
                sample_id=f"s{i}",
                metadata={"run_id": "run0", "strategy": "eagle3"},
            )
            for i in range(3)
        ]
        loader = FeatureDataLoader(
            store, refs=refs, batch_size=1, strategy="eagle3", gc_interval_s=0.0
        )
        for _ in loader:
            pass
        # release-time frees parked: the get() exist-probe held the lease
        self.assertTrue(any(backend._d))
        self.assertEqual(store.health()["release_pending"], 3)
        _time.sleep(TTL * 3)  # pump cadence must exceed the lease TTL
        loader._maybe_gc()  # retries remove FIRST (no re-leasing pre-check)
        self.assertFalse(any(backend._d), f"leaked: {list(backend._d)}")
        self.assertEqual(store.health()["release_pending"], 0)


class TestServerCaptureProducerWiring(unittest.TestCase):
    """The example's exact path: build_disagg_online_producer(feature_source=...)."""

    def test_producer_streams_refs_via_feature_source(self):
        from specforge.launch import build_disagg_online_producer
        from specforge.runtime.data_plane.streaming_ref_channel import (
            StreamingRefChannel,
        )

        backend = _FakeMooncakeStore()
        server = _StubCaptureServer(backend)
        store = MooncakeFeatureStore(store=backend, store_id="run0")
        adapter = SGLangServerCaptureAdapter(
            "http://server:30000",
            store,
            run_id="run0",
            algorithm="dflash",
            schema=_capture_schema("dflash"),
            post_fn=server,
        )
        prompts = [
            {
                "payload": {
                    "input_ids": list(range(1, 5 + i)),
                    "loss_mask": [1] * (4 + i),
                }
            }
            for i in range(3)
        ]
        channel = StreamingRefChannel(
            os.path.join(tempfile.mkdtemp(prefix="sc_prod_"), "refs.jsonl")
        )
        channel.publish_consumer_quantum(1)
        _workers, drive = build_disagg_online_producer(
            algorithm=builtin_algorithm_registry().resolve("dflash"),
            feature_source=adapter,
            prompts=prompts,
            feature_store=store,
            channel=channel,
            run_id="run0",
            target_hidden_size=HIDDEN,
            target_repr=None,
            aux_hidden_state_layer_ids=AUX_LAYERS,
        )
        produced = drive()
        self.assertEqual(produced, len(prompts))
        self.assertEqual(channel.published, len(prompts))
        self.assertTrue(channel.is_closed())


if __name__ == "__main__":
    unittest.main()
