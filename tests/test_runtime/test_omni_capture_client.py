"""Speech rows and the client of an SGLang-Omni capture server.

The stand-in server masks and checks samples with the plugin's own code.
"""

import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest import mock

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(__file__),
        os.pardir,
        os.pardir,
        "plugins",
        "sglang-spec-capture",
    ),
)

from specforge_sglang_capture.expansion import (  # noqa: E402
    IneligibleSampleError,
    build_passthrough,
)

from specforge.data.speech import read_speech_prompts  # noqa: E402
from specforge.inference.adapters.media_capture import (  # noqa: E402
    MediaCaptureOptions,
    MediaServerCaptureAdapter,
    ServerSizedCaptureAdapter,
)
from specforge.inference.adapters.omni_capture import (  # noqa: E402
    ADMIN_API_KEY_ENV,
    OmniCaptureConfigError,
    OmniModelConsistency,
    OmniModelMismatchError,
    OmniServerCaptureAdapter,
)
from specforge.inference.adapters.server_capture import (  # noqa: E402
    ServerCaptureFailure,
    ServerCaptureSchema,
    ServerCaptureSkipped,
    _SessionPost,
)
from specforge.runtime.contracts import PromptTask, SampleRef  # noqa: E402
from specforge.runtime.data_plane.mooncake_store import (  # noqa: E402
    MooncakeFeatureStore,
)
from tests.test_runtime.test_server_capture import (  # noqa: E402
    AUX_LAYERS,
    _dflash_contract,
    _FakeMooncakeStore,
    _StubCaptureServer,
)

AUDIO = 900
_SCHEMA = ServerCaptureSchema(
    aux_feature="hidden_states",
    last_hidden_feature=None,
    passthrough=(
        ("input_ids", "input_ids", ()),
        ("loss_mask", "loss_mask", ()),
    ),
)
_MODEL_INFO = {
    "stages": [
        {
            "stage": "asr",
            "data": {
                "spec_capture_backend": "plugin",
                "spec_capture_method": "dflash",
                "spec_capture_aux_layer_ids": list(AUX_LAYERS),
                "spec_capture_reply_mask": True,
            },
        }
    ]
}


class _HTTPError(Exception):
    def __init__(self, status_code, text):
        super().__init__(str(status_code))
        self.response = SimpleNamespace(status_code=status_code, text=text)


class _OmniServer(_StubCaptureServer):
    """``reply_ids_by_audio`` holds each clip's transcript, or its error."""

    def __init__(self, backend, reply_ids_by_audio):
        super().__init__(backend)
        self.reply_ids_by_audio = reply_ids_by_audio
        self.bodies = []
        self._lock = threading.Lock()

    def __call__(self, url, json_body, timeout):
        assert url.endswith("/spec_capture"), url
        with self._lock:
            self.bodies.append(json_body)
        reply_ids = self.reply_ids_by_audio[json_body["audio"]]
        if isinstance(reply_ids, BaseException):
            raise reply_ids
        spec = dict(json_body["spec_capture"])
        input_ids = [1, AUDIO, AUDIO, AUDIO, 7, *reply_ids]
        loss_mask = [0] * 5 + [1] * len(reply_ids)
        try:
            spec["passthrough"], counts = build_passthrough(
                input_ids, loss_mask, **spec.pop("reply_mask")
            )
        except IneligibleSampleError as exc:
            return {"sample_id": spec["sample_id"], "skipped": str(exc)}
        with self._lock:
            [row] = super().__call__(
                "http://omni:30000/generate",
                {
                    "input_ids": [input_ids],
                    "sampling_params": [
                        {
                            "max_new_tokens": 0,
                            "temperature": 0.0,
                            "custom_params": {"spec_capture": json.dumps(spec)},
                        }
                    ],
                },
                timeout,
            )
        return {**row["meta_info"]["spec_capture"][0], **counts}


def _task(task_id, audio, **options):
    return PromptTask(
        task_id=task_id,
        run_id="run0",
        source_id="unit",
        payload={"audio": audio, **options},
        max_length=12,
    )


def _make_adapter(reply_ids_by_audio, *, model_info=_MODEL_INFO, **kwargs):
    backend = _FakeMooncakeStore()
    server = _OmniServer(backend, reply_ids_by_audio)
    store = MooncakeFeatureStore(store=backend, store_id="run0")
    info_urls = []

    def get_info(url, timeout):
        info_urls.append(url)
        return model_info

    adapter = OmniServerCaptureAdapter(
        "http://omni:30000",
        store,
        run_id="run0",
        algorithm="dflash",
        schema=kwargs.pop("schema", _SCHEMA),
        post_fn=kwargs.pop("post_fn", server),
        server_info_fn=kwargs.pop("server_info_fn", get_info),
        media=kwargs.pop("media", MediaCaptureOptions({}, 12, 2, 0, 2)),
        **kwargs,
    )
    adapter._seen_info_urls = info_urls
    return adapter, server, store


class TestOmniCapture(unittest.TestCase):
    def test_the_server_decides_the_prompt_length_and_mask(self):
        adapter, server, store = _make_adapter(
            {"/a.wav": [50, 51, 2]},
            server_capture="auto",
            prefix_cache="auto",
        )
        [ref] = adapter.produce_refs(
            [_task("a", "/a.wav", language="English")], capture=_dflash_contract()
        )
        self.assertIsInstance(adapter, ServerSizedCaptureAdapter)
        self.assertEqual(adapter.health()["backend"], "sglang_omni_server_capture")
        self.assertEqual(adapter._seen_info_urls, ["http://omni:30000/model_info"])
        self.assertIsInstance(ref, SampleRef)
        self.assertEqual(ref.metadata["transport"], "sglang_server_capture")
        self.assertEqual((ref.num_tokens, ref.metadata["valid_anchor_count"]), (8, 2))
        tensors, _ = store.get(ref, device="cpu")
        self.assertEqual(
            tensors["input_ids"][0].tolist(), [1, AUDIO, AUDIO, AUDIO, 7, 50, 51, 2]
        )
        self.assertEqual(tensors["loss_mask"][0].tolist(), [0] * 5 + [1] * 3)
        self.assertEqual(server.bodies[0]["language"], "English")
        self.assertNotIn("reply", server.bodies[0])

        # Empty task batches do not probe or post.
        self.assertEqual(adapter.produce_refs([], capture=_dflash_contract()), [])
        self.assertEqual(len(adapter._seen_info_urls), 1)
        self.assertEqual(len(server.bodies), 1)

    def test_one_bad_clip_does_not_affect_the_others(self):
        adapter, _, _ = _make_adapter(
            {
                "/ok.wav": [50, 51, 2],
                "/silent.wav": [2],
                "/long.wav": [50] * 9,
                "/missing.wav": _HTTPError(400, "cannot read"),
                "/forbidden.wav": _HTTPError(
                    403, "Local file:// loading requires --allowed-local-media-path."
                ),
                "/bad_body.wav": _HTTPError(422, "invalid field"),
                "/upstream.wav": _HTTPError(502, "remote gateway timeout"),
                "/crash.wav": _HTTPError(500, "boom"),
            }
        )
        names = (
            "missing",
            "ok",
            "silent",
            "forbidden",
            "bad_body",
            "upstream",
            "crash",
            "long",
        )
        (
            missing,
            ok,
            silent,
            forbidden,
            bad_body,
            upstream,
            crash,
            long,
        ) = adapter.produce_refs(
            [_task(name, f"/{name}.wav") for name in names], capture=_dflash_contract()
        )
        self.assertIsInstance(ok, SampleRef)
        for failure, expected_retryable in (
            (forbidden, False),
            (bad_body, False),
            (upstream, True),
            (crash, True),
        ):
            self.assertIsInstance(failure, ServerCaptureFailure)
            self.assertEqual(failure.retryable, expected_retryable)
        for result, category in (
            (missing, "rejected by the server"),
            (silent, "too little supervision"),
            (long, "too long"),
        ):
            with self.subTest(category):
                self.assertIsInstance(result, ServerCaptureSkipped)
                self.assertEqual(result.reason.split(":")[0], category)

    def test_partial_lease_transport_error_reclaims_completed_sibling_writes(self):
        written_gate = threading.Event()
        release_failure = threading.Event()

        class CoordinatedOmniServer(_OmniServer):
            def __call__(self, url, json_body, timeout):
                if json_body["audio"] == "/ok.wav":
                    result = super().__call__(url, json_body, timeout)
                    written_gate.set()
                    return result
                written_gate.wait(timeout=5.0)
                release_failure.set()
                raise ConnectionError("socket reset")

        backend = _FakeMooncakeStore()
        server = CoordinatedOmniServer(backend, {"/ok.wav": [50, 51, 2]})
        store = MooncakeFeatureStore(store=backend, store_id="run0")
        adapter = OmniServerCaptureAdapter(
            "http://omni:30000",
            store,
            run_id="run0",
            algorithm="dflash",
            schema=_SCHEMA,
            post_fn=server,
            server_info_fn=lambda url, timeout: _MODEL_INFO,
            media=MediaCaptureOptions({}, 12, 2, 0, 2),
        )
        try:
            with self.assertRaisesRegex(ConnectionError, "socket reset"):
                adapter.produce_refs(
                    [_task("ok", "/ok.wav"), _task("dead", "/dead.wav")],
                    capture=_dflash_contract(),
                )
            self.assertTrue(release_failure.is_set())
            # Completed sibling /ok.wav had its server-written Mooncake keys reclaimed.
            self.assertEqual(backend._d, {})
        finally:
            adapter.close()

    def test_a_server_without_matching_capture_stage_is_rejected(self):
        wrong_method = {
            "stages": [
                {
                    "stage": "asr",
                    "data": {
                        **_MODEL_INFO["stages"][0]["data"],
                        "spec_capture_method": "dspark",
                    },
                }
            ]
        }
        wrong_layers = {
            "stages": [
                {
                    "stage": "asr",
                    "data": {
                        **_MODEL_INFO["stages"][0]["data"],
                        "spec_capture_aux_layer_ids": [1, 2],
                    },
                }
            ]
        }
        for bad_info, pattern in (
            ({"stages": [{"data": {}}]}, "specforge_sglang_capture.omni_server"),
            (wrong_method, "spec_capture_method='dspark'"),
            (wrong_layers, r"spec_capture_aux_layer_ids=\[1, 2\]"),
        ):
            with self.subTest(pattern=pattern):
                adapter, server, _ = _make_adapter({}, model_info=bad_info)
                with self.assertRaisesRegex(OmniCaptureConfigError, pattern) as ctx:
                    adapter.produce_refs(
                        [_task("a", "/a.wav")], capture=_dflash_contract()
                    )
                self.assertTrue(ctx.exception.fatal_run_error)
                self.assertEqual(server.bodies, [])

        # Unreachable /model_info remains retryable rather than fatal_run_error.
        attempts = 0

        def flaky_info(url, timeout):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise ConnectionError("warming up")
            return _MODEL_INFO

        adapter, _, _ = _make_adapter(
            {"/a.wav": [50, 51, 2]}, server_info_fn=flaky_info
        )
        with self.assertRaisesRegex(RuntimeError, "cannot read") as ctx:
            adapter.produce_refs([_task("a", "/a.wav")], capture=_dflash_contract())
        self.assertFalse(getattr(ctx.exception, "fatal_run_error", False))
        [ref] = adapter.produce_refs([_task("a", "/a.wav")], capture=_dflash_contract())
        self.assertIsInstance(ref, SampleRef)

    def test_multiserver_model_path_consistency(self):
        consistency = OmniModelConsistency()
        info_a = {**_MODEL_INFO, "model_path": "Qwen/Qwen3-ASR-1.7B"}
        info_b = {**_MODEL_INFO, "model_path": "Qwen/Qwen3-ASR-0.6B"}
        adapter_a0, _, _ = _make_adapter(
            {"/a.wav": [50, 51, 2]},
            model_info=info_a,
            model_consistency=consistency,
        )
        adapter_a1 = OmniServerCaptureAdapter(
            "http://omni-1:30000",
            adapter_a0.store,
            run_id="run0",
            algorithm="dflash",
            schema=_SCHEMA,
            post_fn=adapter_a0.post_fn,
            server_info_fn=lambda url, timeout: info_a,
            media=MediaCaptureOptions({}, 12, 2, 0, 2),
            model_consistency=consistency,
        )
        adapter_b = OmniServerCaptureAdapter(
            "http://omni-2:30000",
            adapter_a0.store,
            run_id="run0",
            algorithm="dflash",
            schema=_SCHEMA,
            post_fn=adapter_a0.post_fn,
            server_info_fn=lambda url, timeout: info_b,
            media=MediaCaptureOptions({}, 12, 2, 0, 2),
            model_consistency=consistency,
        )
        adapter_a0.produce_refs([_task("a0", "/a.wav")], capture=_dflash_contract())
        adapter_a1.produce_refs([_task("a1", "/a.wav")], capture=_dflash_contract())
        with self.assertRaisesRegex(OmniModelMismatchError, "model_path") as ctx:
            adapter_b.produce_refs([_task("b", "/a.wav")], capture=_dflash_contract())
        self.assertTrue(ctx.exception.fatal_run_error)

    def test_incompatible_options_and_missing_server_counts_are_rejected(self):
        non_empty_rules = MediaCaptureOptions(
            {
                "audio": {
                    "placeholder_ids": [AUDIO],
                    "prefix": [],
                    "between": None,
                    "suffix": [],
                }
            },
            12,
            2,
            0,
            2,
        )
        with self.assertRaisesRegex(ValueError, "no client expansion_rules"):
            _make_adapter({}, media=non_empty_rules)
        with self.assertRaisesRegex(ValueError, "target_hidden_source"):
            _make_adapter({}, target_hidden_source="post_attention_layernorm")
        # Plain MediaServerCaptureAdapter still requires non-empty expansion_rules.
        store = MooncakeFeatureStore(store=_FakeMooncakeStore(), store_id="run0")
        with self.assertRaisesRegex(ValueError, "non-empty mapping"):
            MediaServerCaptureAdapter(
                "http://sglang:30000",
                store,
                run_id="run0",
                algorithm="dflash",
                schema=_SCHEMA,
                media=MediaCaptureOptions({}, 12, 2, 0, 2),
            )

        for omitted_field in ("num_tokens", "valid_anchor_count"):
            with self.subTest(omitted_field=omitted_field):
                backend = _FakeMooncakeStore()
                base_server = _OmniServer(backend, {"/a.wav": [50, 51, 2]})

                def broken_post(url, json_body, timeout, drop=omitted_field):
                    res = dict(base_server(url, json_body, timeout))
                    res.pop(drop)
                    return res

                adapter, _, _ = _make_adapter({}, post_fn=broken_post)
                # Use same store backend as base_server
                adapter.store = MooncakeFeatureStore(store=backend, store_id="run0")
                with self.assertRaisesRegex(
                    RuntimeError, f"omitted {omitted_field} for server-sized task"
                ):
                    adapter.produce_refs(
                        [_task("a", "/a.wav")], capture=_dflash_contract()
                    )

    def test_live_http_bearer_auth_and_bounded_session_pool(self):
        backend = _FakeMooncakeStore()
        omni_logic = _OmniServer(
            backend,
            {f"/clip_{idx}.wav": [50, 51, 2] for idx in range(6)},
        )
        seen_auth = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def _check_auth(self):
                auth = self.headers.get("Authorization")
                seen_auth.append((self.path, auth))
                if auth != "Bearer secret-omni-key":
                    self.send_response(401)
                    self.end_headers()
                    self.wfile.write(b"missing or invalid bearer token")
                    return False
                return True

            def do_GET(self):
                if not self._check_auth():
                    return
                if self.path != "/model_info":
                    self.send_response(404)
                    self.end_headers()
                    return
                payload = json.dumps(_MODEL_INFO).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self):
                if not self._check_auth():
                    return
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                result = omni_logic(f"http://127.0.0.1{self.path}", body, 30.0)
                payload = json.dumps(result).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        base_url = f"http://127.0.0.1:{httpd.server_port}"
        store = MooncakeFeatureStore(store=backend, store_id="run0")
        try:
            with mock.patch.dict(os.environ, {ADMIN_API_KEY_ENV: "secret-omni-key"}):
                adapter = OmniServerCaptureAdapter(
                    base_url,
                    store,
                    run_id="run0",
                    algorithm="dflash",
                    schema=_SCHEMA,
                    media=MediaCaptureOptions({}, 12, 2, 0, 2),
                    max_media_concurrency=2,
                )
            try:
                self.assertIsInstance(adapter.post_fn, _SessionPost)
                # Run multiple multi-clip leases to verify bounded thread/session reuse.
                for batch_idx in range(3):
                    refs = adapter.produce_refs(
                        [
                            _task(f"b{batch_idx}_0", f"/clip_{batch_idx * 2}.wav"),
                            _task(f"b{batch_idx}_1", f"/clip_{batch_idx * 2 + 1}.wav"),
                        ],
                        capture=_dflash_contract(),
                    )
                    self.assertTrue(all(isinstance(ref, SampleRef) for ref in refs))
                # Calling thread + at most max_media_concurrency worker threads.
                self.assertLessEqual(len(adapter.post_fn._sessions), 3)
                self.assertEqual(
                    seen_auth[0], ("/model_info", "Bearer secret-omni-key")
                )
                self.assertTrue(
                    all(auth == "Bearer secret-omni-key" for _, auth in seen_auth)
                )
            finally:
                adapter.close()
                self.assertEqual(adapter.post_fn._sessions, [])
        finally:
            httpd.shutdown()
            httpd.server_close()


class TestSpeechRows(unittest.TestCase):
    def _read(self, *rows, reply_source="target", **options):
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl") as f:
            f.write("".join(json.dumps(row) + "\n" for row in rows))
            f.flush()
            prompts = read_speech_prompts(f.name, reply_source=reply_source, **options)
        return [prompt["payload"] for prompt in prompts]

    def test_transcripts_are_used_only_on_request(self):
        """Training on them by default would not match what the target says."""
        row = {
            "audio": "/a.wav",
            "text": "hi",
            "language": "English",
            "seconds": 3,
            "path": "/unrelated/manifest.json",
            "fps": 16,
        }
        payload = {"audio": "/a.wav", "language": "English"}
        self.assertEqual(self._read(row), [payload])
        self.assertEqual(
            self._read(row, reply_source="dataset"), [{**payload, "reply": "hi"}]
        )
        # Nested Audio dicts without inline bytes are accepted.
        self.assertEqual(
            self._read({"audio": {"path": "/b.wav"}}), [{"audio": "/b.wav"}]
        )
        self.assertEqual(self._read(row, {"audio": "/b.wav"}, max_prompts=1), [payload])

    def test_rows_the_server_would_misread_are_rejected(self):
        for row, message in (
            ({"text": "hi"}, "absolute path"),
            ({"path": "/not_audio.txt", "text": "hi"}, "absolute path"),
            ({"url": "https://example.com/meta", "text": "hi"}, "absolute path"),
            ({"audio": "a.wav"}, "absolute path"),
            ({"audio": {"bytes": "UklGRg=="}}, "absolute path"),
            ({"audio": {"path": "/a.wav", "bytes": "UklGRg=="}}, "absolute path"),
            ({"audio": "/a.wav", "audio_start": 1.5}, "audio_start"),
            ({"audio": {"path": "/a.wav", "audio_end": 2.0}}, "audio_end"),
            ({"audio": "/a.wav", "prompt": ["SpecForge"]}, "prompt must be a string"),
        ):
            with self.subTest(row=row):
                with self.assertRaisesRegex(ValueError, message):
                    self._read(row)

    def test_invalid_reader_options_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "reply_source"):
            self._read({"audio": "/a.wav"}, reply_source="transcript")
        for bad_max in (False, -1, "2"):
            with self.subTest(max_prompts=bad_max):
                with self.assertRaisesRegex(ValueError, "max_prompts"):
                    self._read({"audio": "/a.wav"}, max_prompts=bad_max)

    def test_dataset_replies_must_be_unambiguous(self):
        for row in (
            {"audio": "/a.wav"},
            {"audio": "/a.wav", "text": "a", "transcript": "b"},
        ):
            with self.subTest(row=row):
                with self.assertRaisesRegex(ValueError, "exactly one string"):
                    self._read(row, reply_source="dataset")


if __name__ == "__main__":
    unittest.main()
