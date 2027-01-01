"""Spec capture in an SGLang-Omni stage and its FastAPI capture route."""

import gc
import hmac
import json
import os
import sys
import tempfile
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import httpx
import torch
from fastapi import FastAPI, Header, HTTPException
from fastapi.testclient import TestClient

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

from specforge_sglang_capture import capture, omni_server  # noqa: E402

AUDIO = 90
EOS = 2
VOCAB = 100
_REQUIREMENTS = {
    "max_length": 12,
    "min_loss_tokens": 2,
    "min_anchor": 0,
    "anchor_span": 2,
    "features": {"input_ids": "input_ids", "loss_mask": "loss_mask"},
}


@dataclass
class _Payload:
    request: SimpleNamespace
    data: object = None


@dataclass
class _DeferredAdmission:
    value: object
    ready: object = None


def _request(prompt=(1, AUDIO, AUDIO, 7), *, delta=0, stop_token_ids=None):
    """A built request: cache hashes stand at the audio positions."""
    audio = [i for i, token in enumerate(prompt) if token == AUDIO]
    length = len(prompt)
    return SimpleNamespace(
        rid="r",
        origin_input_ids=[10**9 if token == AUDIO else token for token in prompt],
        origin_input_ids_unpadded=None,
        vocab_size=AUDIO,  # Fun-ASR leaves its special tokens out of this bound
        sampling_params=SimpleNamespace(
            max_new_tokens=128,
            min_new_tokens=0,
            stop_token_ids={EOS} if stop_token_ids is None else stop_token_ids,
            custom_params=None,
        ),
        multimodal_inputs=SimpleNamespace(
            mm_items=(
                [
                    SimpleNamespace(
                        modality=SimpleNamespace(name="AUDIO"),
                        offsets=[(audio[0], audio[-1])],
                    )
                ]
                if audio
                else []
            ),
            audio_token_id=AUDIO,
            mrope_positions=torch.arange(length, dtype=torch.long)
            .unsqueeze(0)
            .expand(3, -1)
            .clone(),
            mrope_position_delta=torch.tensor([[delta]], dtype=torch.long),
        ),
    )


@dataclass
class _Scheduler:
    """The parts of OmniScheduler that StageCapture wraps."""

    built: object
    log: list = field(default_factory=list)

    def __post_init__(self):
        self.model_config = SimpleNamespace(vocab_size=VOCAB, is_encoder_decoder=False)
        self.tp_size = 1
        self.model_runner = SimpleNamespace(
            prepare_and_forward=lambda *args, **kwargs: SimpleNamespace(
                logits_output="logits",
                can_run_cuda_graph=False,
                forward_auxiliary_output=None,
                auxiliary_host_output=None,
                copy_done=None,
                copied=False,
                copy_auxiliary_output_to_cpu=lambda: None,
            ),
            finalize=lambda batch_result, *args, **kwargs: SimpleNamespace(
                batch_result=batch_result
            ),
        )
        self.request_builder = lambda payload: self.built
        self.result_adapter = lambda data: "transcript"
        self.make_batch_result = lambda output: SimpleNamespace(
            auxiliary_host_output=None, copy_done=None
        )
        self.output_streamer = SimpleNamespace(
            stream_output=lambda reqs, *args: self.log.append([r.rid for r in reqs])
        )
        self.recv_requests = lambda: self.log.append("recv") or []
        self.sleep_during_idle = lambda: self.log.append("sleep")
        self.admin_model_info = lambda: {"success": True, "data": {"stage": "asr"}}
        self.pending = False
        self.deferred_responses = SimpleNamespace(
            stream_released=lambda: self.log.append("released"),
            has_pending=lambda: self.pending,
        )


def _tokenizer(text, add_special_tokens):
    assert not add_special_tokens
    return SimpleNamespace(input_ids=[ord(c) - 60 for c in text])


_tokenizer.eos_token_id = EOS


def _stage(req, params, *, deferred=False, finish_reason="stop"):
    data = SimpleNamespace(
        req=req,
        max_new_tokens=128,
        output_ids=[20, 21, EOS],
        finish_reason=finish_reason,
        stage_payload=_Payload(SimpleNamespace(params=params)),
    )
    built = _DeferredAdmission(value=data) if deferred else data
    scheduler = _Scheduler(built)
    runtime = SimpleNamespace(
        results={},
        observer=None,
        capture_method="dflash",
        sink=SimpleNamespace(aux_layer_ids=[2, 8]),
    )
    stage_capture = omni_server.StageCapture(
        scheduler,
        runtime,
        _tokenizer,
        deferred_admission_cls=(_DeferredAdmission,),
    )
    stage_capture.install()
    return scheduler, runtime, data, stage_capture


class TestCaptureRequests(unittest.TestCase):
    def _build(self, reply, *, deferred=False, **request):
        """Return the built request, its capture spec and adapted result."""
        params = {
            "spec_capture": {"sample_id": "s", "reply_mask": _REQUIREMENTS, **reply}
        }
        req = _request(**request)
        scheduler, runtime, data, stage_capture = _stage(req, params, deferred=deferred)
        scheduler.request_builder(data.stage_payload)
        return req, capture.request_spec(req), runtime, data, stage_capture

    def test_the_reply_follows_the_prompt_in_one_prefill(self):
        req, spec, _, _, _ = self._build({"reply_ids": [20, 21, EOS]})
        self.assertEqual(list(req.origin_input_ids), [1, 10**9, 10**9, 7, 20, 21, EOS])
        self.assertEqual(req.sampling_params.max_new_tokens, 0)
        input_ids, loss_mask = (item["data"] for item in spec["passthrough"])
        self.assertEqual(input_ids, [1, AUDIO, AUDIO, 7, 20, 21, EOS])
        self.assertEqual(loss_mask, [0, 0, 0, 0, 1, 1, 1])
        self.assertEqual(
            spec["prompt_counts"], {"num_tokens": 7, "valid_anchor_count": 2}
        )

    def test_deferred_admission_is_unwrapped_by_type_not_duck_typing(self):
        req, spec, _, _, _ = self._build({"reply_ids": [20, 21, EOS]}, deferred=True)
        self.assertIsNotNone(spec)
        self.assertEqual(
            list(req.origin_input_ids_unpadded), [1, AUDIO, AUDIO, 7, 20, 21, EOS]
        )

        # An unrelated attribute named "value" on RequestData must not be unwrapped.
        req2 = _request()
        params = {
            "spec_capture": {
                "sample_id": "s",
                "reply_mask": _REQUIREMENTS,
                "reply_ids": [20, 21, EOS],
            }
        }
        scheduler, _, data, _ = _stage(req2, params, deferred=False)
        data.value = "unrelated_payload"
        scheduler.request_builder(data.stage_payload)
        self.assertIsNotNone(capture.request_spec(req2))

    def test_reply_text_gets_the_end_token_the_target_would_generate(self):
        req, _, _, _, _ = self._build({"reply": "PQ"})
        self.assertEqual(list(req.origin_input_ids[4:]), [20, 21, EOS])

        # A stage whose single stop_token_id differs from tokenizer.eos_token_id uses that stop ID.
        req_turn_end, _, _, _, _ = self._build({"reply": "PQ"}, stop_token_ids={15})
        self.assertEqual(list(req_turn_end.origin_input_ids[4:]), [20, 21, 15])

    def test_positions_continue_monotonically_after_the_prompt(self):
        """SGLang reads M-RoPE positions for every prefilled token."""
        # Degenerate ASR M-RoPE (Qwen3-ASR / Fun-ASR): delta == 0.
        req, _, _, _, _ = self._build({"reply_ids": [20, EOS]}, delta=0)
        self.assertEqual(
            req.multimodal_inputs.mrope_positions.tolist(),
            [[0, 1, 2, 3, 4, 5]] * 3,
        )

        # Multimodal M-RoPE where max prompt position is 2 across 4 tokens (delta = 2 + 1 - 4 = -1).
        req_mm = _request(delta=-1)
        req_mm.multimodal_inputs.mrope_positions = (
            torch.tensor([0, 1, 1, 2], dtype=torch.int32)
            .unsqueeze(0)
            .expand(3, -1)
            .clone()
        )
        omni_server.append_reply(req_mm, [20, EOS], VOCAB)
        self.assertEqual(req_mm.multimodal_inputs.mrope_positions.dtype, torch.int32)
        self.assertEqual(
            req_mm.multimodal_inputs.mrope_positions.tolist(),
            [[0, 1, 1, 2, 3, 4]] * 3,
        )

    def test_a_reply_too_short_or_too_long_is_skipped_without_touching_runtime_results(
        self,
    ):
        """Ineligible samples never write runtime.results or extend req past max_length."""
        req, spec, runtime, data, stage_capture = self._build({"reply_ids": [EOS]})
        self.assertIsNone(spec)
        self.assertEqual(runtime.results, {})
        self.assertEqual(len(req.origin_input_ids), 4)
        adapted = json.loads(stage_capture.adapt_result(data).data["text"])
        self.assertRegex(adapted["skipped"], "^too little supervision: ")

        # Over-max_length reply must not extend req.origin_input_ids or leak if aborted.
        long_req, long_spec, long_runtime, long_data, long_sc = self._build(
            {"reply_ids": [20] * 20 + [EOS]}
        )
        self.assertIsNone(long_spec)
        self.assertEqual(len(long_req.origin_input_ids), 4)
        self.assertEqual(long_runtime.results, {})
        # Early skip metadata lives on req.sampling_params.custom_params, not in
        # runtime.results, so aborting/dropping req leaves zero retained server state.
        self.assertIn(omni_server._SKIPPED_KEY, long_req.sampling_params.custom_params)
        long_sc.scheduler.built = None
        del long_req, long_data
        gc.collect()
        self.assertEqual(long_runtime.results, {})

    def test_concurrent_request_builds_are_thread_safe(self):
        scheduler = _Scheduler(None)
        runtime = SimpleNamespace(
            results={},
            observer=None,
            capture_method="dflash",
            sink=SimpleNamespace(aux_layer_ids=[1]),
        )
        scheduler.request_builder = lambda payload: SimpleNamespace(
            req=payload.request.req,
            max_new_tokens=128,
            output_ids=[],
            finish_reason="stop",
            stage_payload=payload,
        )
        stage_capture = omni_server.StageCapture(scheduler, runtime, _tokenizer)
        stage_capture.install()

        def build_one(idx: int):
            req = _request()
            req.rid = f"r-{idx}"
            reply = {"reply_ids": [EOS]} if idx % 3 == 0 else {"reply": "PQ"}
            payload = _Payload(
                SimpleNamespace(
                    req=req,
                    params={
                        "spec_capture": {
                            "sample_id": f"s-{idx}",
                            "reply_mask": _REQUIREMENTS,
                            **reply,
                        }
                    },
                )
            )
            built = scheduler.request_builder(payload)
            adapted = json.loads(scheduler.result_adapter(built).data["text"])
            return idx, capture.request_spec(req), adapted

        with ThreadPoolExecutor(max_workers=8) as pool:
            outputs = list(pool.map(build_one, range(48)))

        self.assertEqual(runtime.results, {})
        for idx, spec, adapted in outputs:
            if idx % 3 == 0:
                self.assertIsNone(spec)
                self.assertIn("skipped", adapted)
            else:
                self.assertIsNotNone(spec)
                self.assertIn("without a capture result", adapted["error"])

    def test_vocabulary_and_media_invariants_are_enforced(self):
        req = _request()
        req.multimodal_inputs.mm_items = []
        with self.assertRaisesRegex(ValueError, "at least one audio item"):
            omni_server.append_reply(req, [20], VOCAB)

        req_no_offsets = _request()
        req_no_offsets.multimodal_inputs.mm_items[0].offsets = None
        with self.assertRaisesRegex(ValueError, "no placeholder offsets"):
            omni_server.append_reply(req_no_offsets, [20], VOCAB)

        req_bad_hash = _request()
        req_bad_hash.origin_input_ids[0] = 500
        with self.assertRaisesRegex(ValueError, "prompt token 500 is outside"):
            omni_server.append_reply(req_bad_hash, [20], VOCAB)

        req_bad_reply = _request()
        with self.assertRaisesRegex(ValueError, "reply token 105 is outside"):
            omni_server.append_reply(req_bad_reply, [105], VOCAB)

    def test_ordinary_requests_are_untouched(self):
        req = _request()
        scheduler, _, data, _ = _stage(req, {})
        self.assertIs(scheduler.request_builder(data.stage_payload), data)
        self.assertEqual(len(req.origin_input_ids), 4)
        self.assertEqual(scheduler.result_adapter(data), "transcript")


class TestResultsAndForward(unittest.TestCase):
    def _result(self, capture_params, results, *, finish_reason="stop"):
        scheduler, runtime, data, _ = _stage(
            _request(), {"spec_capture": capture_params}, finish_reason=finish_reason
        )
        runtime.results.update(results)
        return json.loads(scheduler.result_adapter(data).data["text"])

    def test_a_reply_request_returns_generated_ids_and_finish_reason(self):
        self.assertEqual(
            self._result({}, {}, finish_reason="length"),
            {"reply_ids": [20, 21, EOS], "finish_reason": "length"},
        )

    def test_a_capture_returns_its_result_or_a_named_error(self):
        params = {"sample_id": "s"}
        self.assertEqual(
            self._result(params, {"r": {"sample_id": "s", "num_tokens": 7}}),
            {"sample_id": "s", "num_tokens": 7},
        )
        self.assertIn("without a capture result", self._result(params, {})["error"])

    def test_forward_finalize_and_model_info(self):
        scheduler, runtime, _, _ = _stage(_request(), {})
        copied = []

        def fake_forward(*args, **kwargs):
            res = SimpleNamespace(
                logits_output="logits",
                can_run_cuda_graph=False,
                forward_auxiliary_output=None,
                auxiliary_host_output=None,
                copy_done=None,
            )

            def copy_aux():
                copied.append(res.forward_auxiliary_output)
                res.auxiliary_host_output = "host_rows"

            res.copy_auxiliary_output_to_cpu = copy_aux
            return res

        # Re-install with an active observer and custom forward.
        scheduler = _Scheduler(None)
        scheduler.model_runner.prepare_and_forward = fake_forward
        runtime.observer = SimpleNamespace(
            after_forward=lambda sb, fb, lo, *, can_run_graph: "device_rows"
        )
        omni_server.StageCapture(scheduler, runtime, _tokenizer).install()

        batch_result = scheduler.model_runner.prepare_and_forward("fb", "sb", [], True)
        self.assertEqual(copied, ["device_rows"])
        mr_output = scheduler.model_runner.finalize(batch_result)
        final_result = scheduler.make_batch_result(mr_output)
        self.assertEqual(final_result.auxiliary_host_output, "host_rows")

        info = scheduler.admin_model_info()
        self.assertEqual(
            info["data"],
            {
                "stage": "asr",
                "spec_capture_backend": "plugin",
                "spec_capture_method": "dflash",
                "spec_capture_aux_layer_ids": [2, 8],
                "spec_capture_reply_mask": True,
            },
        )


class TestScheduling(unittest.TestCase):
    def test_held_responses_are_not_sent_and_are_polled(self):
        """SGLang-Omni neither filters nor polls them; both would lose captures."""
        scheduler, _, _, _ = _stage(_request(), {})
        scheduler.output_streamer.stream_output(
            [
                SimpleNamespace(rid="held", defer_output=True),
                SimpleNamespace(rid="ready", defer_output=False),
            ]
        )
        scheduler.recv_requests()
        scheduler.sleep_during_idle()
        scheduler.pending = True
        scheduler.sleep_during_idle()
        self.assertEqual(scheduler.log, [["ready"], "released", "recv", "sleep"])


@contextmanager
def _stub_sglang_omni(remote_loader=None):
    """Provide minimal sglang_omni modules so route and stage hooks run in CI."""
    saved = {
        name: sys.modules.get(name)
        for name in list(sys.modules)
        if name == "sglang_omni" or name.startswith("sglang_omni.")
    }

    class AsrEngineBuilder:
        model_name = "Test-ASR"

    class TtsEngineBuilder:
        model_name = "Test-TTS"

    class MediaPolicyError(ValueError):
        pass

    def resolve_local_file(filepath, *, allowed_local_media_path):
        resolved = Path(filepath).expanduser().resolve()
        if allowed_local_media_path is not None and not resolved.is_relative_to(
            allowed_local_media_path
        ):
            raise MediaPolicyError(
                f"File path {resolved} is not within allowed directory."
            )
        return resolved

    class MultiModalResourceConnector:
        def __init__(
            self,
            *,
            allowed_local_media_path=None,
            allowed_media_domains=None,
        ):
            self.allowed_local_media_path = (
                Path(allowed_local_media_path).resolve()
                if allowed_local_media_path
                else None
            )
            self.allowed_media_domains = list(allowed_media_domains or [])

        async def load_http_bytes_async(self, url, *, timeout, max_bytes):
            return await remote_loader(url)

    def resolve_admin_api_key(admin_api_key=None):
        return admin_api_key or None

    def make_admin_auth_dependency(admin_api_key):
        if not admin_api_key:

            async def _no_auth() -> None:
                return

            return _no_auth

        async def _check(authorization: str | None = Header(default=None)) -> None:
            if not authorization or not authorization.lower().startswith("bearer "):
                raise HTTPException(401, "Admin API key required")
            token = authorization.split(None, 1)[1]
            if not hmac.compare_digest(token, admin_api_key):
                raise HTTPException(403, "Invalid admin API key")

        return _check

    def build_speech_to_text_generate_request(**kwargs):
        return SimpleNamespace(**kwargs, extra_params={})

    async def probe_upload_duration_s(audio_bytes, chunking):
        return float(len(audio_bytes))

    def generation_error_status_code(exc):
        return 400 if "could not decode" in str(exc) else 500

    modules = {
        "sglang_omni": types.ModuleType("sglang_omni"),
        "sglang_omni.scheduling": types.ModuleType("sglang_omni.scheduling"),
        "sglang_omni.scheduling.engine_factory": SimpleNamespace(
            AsrEngineBuilder=AsrEngineBuilder,
            TtsEngineBuilder=TtsEngineBuilder,
        ),
        "sglang_omni.scheduling.types": SimpleNamespace(
            DeferredAdmission=_DeferredAdmission
        ),
        "sglang_omni.http": types.ModuleType("sglang_omni.http"),
        "sglang_omni.http.admin_auth": SimpleNamespace(
            make_admin_auth_dependency=make_admin_auth_dependency,
            resolve_admin_api_key=resolve_admin_api_key,
        ),
        "sglang_omni.preprocessing": types.ModuleType("sglang_omni.preprocessing"),
        "sglang_omni.preprocessing.resource_connector": SimpleNamespace(
            MediaPolicyError=MediaPolicyError,
            MultiModalResourceConnector=MultiModalResourceConnector,
            resolve_local_file=resolve_local_file,
        ),
        "sglang_omni.utils": types.ModuleType("sglang_omni.utils"),
        "sglang_omni.utils.audio": SimpleNamespace(audio_request_timeout=lambda: 5),
        "sglang_omni.serve": types.ModuleType("sglang_omni.serve"),
        "sglang_omni.serve.speech_to_text": SimpleNamespace(
            build_speech_to_text_generate_request=build_speech_to_text_generate_request
        ),
        "sglang_omni.serve.openai_errors": SimpleNamespace(
            generation_error_status_code=generation_error_status_code
        ),
        "sglang_omni.serve.transcriptions": SimpleNamespace(
            probe_upload_duration_s=probe_upload_duration_s
        ),
    }
    try:
        sys.modules.update(modules)
        yield SimpleNamespace(
            AsrEngineBuilder=AsrEngineBuilder,
            TtsEngineBuilder=TtsEngineBuilder,
            MediaPolicyError=MediaPolicyError,
        )
    finally:
        for name in modules:
            if saved.get(name) is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = saved[name]


class TestStageInstallationAndRoute(unittest.TestCase):
    def test_import_target_module_distinguishes_missing_target_from_missing_dependency(
        self,
    ):
        self.assertTrue(
            omni_server._import_target_module(
                "specforge_sglang_capture.omni_server.StageCapture.install"
            )
        )
        self.assertFalse(
            omni_server._import_target_module(
                "specforge_sglang_capture.no_such_submodule.Target.fn"
            )
        )

    def test_install_in_stage_rejects_unsupported_pipelines(self):
        with _stub_sglang_omni() as omni:
            scheduler = _Scheduler(None)
            with self.assertRaisesRegex(RuntimeError, "AsrEngineBuilder"):
                omni_server.install_in_stage(scheduler, omni.TtsEngineBuilder())

            asr_builder = omni.AsrEngineBuilder()
            asr_builder.tokenizer = _tokenizer

            scheduler.model_config.is_encoder_decoder = True
            with self.assertRaisesRegex(RuntimeError, "encoder-decoder"):
                omni_server.install_in_stage(scheduler, asr_builder)
            scheduler.model_config.is_encoder_decoder = False

            scheduler.tp_size = 2
            with self.assertRaisesRegex(RuntimeError, "tp_size=2"):
                omni_server.install_in_stage(scheduler, asr_builder)
            scheduler.tp_size = 1

            asr_builder.tokenizer = None
            with self.assertRaisesRegex(RuntimeError, "no model runner or tokenizer"):
                omni_server.install_in_stage(scheduler, asr_builder)

    def test_spec_capture_route_end_to_end_policies_and_errors(self):
        calls = []
        next_responses = []

        async def remote_loader(url: str):
            req = httpx.Request("GET", url)
            if "/missing.wav" in url:
                resp = httpx.Response(404, request=req)
                raise ValueError("HTTP 404") from httpx.HTTPStatusError(
                    "404", request=req, response=resp
                )
            if "/unavailable.wav" in url:
                resp = httpx.Response(503, request=req)
                raise ValueError("HTTP 503") from httpx.HTTPStatusError(
                    "503", request=req, response=resp
                )
            if "/timeout.wav" in url:
                raise ValueError("timeout") from httpx.ReadTimeout(
                    "timed out", request=req
                )
            return b"WAV!", "audio/wav"

        class _Client:
            async def completion(self, generate, *, request_id, audio_format):
                calls.append(generate)
                payload = next_responses.pop(0)
                if isinstance(payload, Exception):
                    raise payload
                return SimpleNamespace(text=json.dumps(payload))

        with (
            tempfile.TemporaryDirectory() as allowed_dir,
            tempfile.TemporaryDirectory() as outside_dir,
        ):
            clip = Path(allowed_dir) / "clip.wav"
            clip.write_bytes(b"1234")
            long_clip = Path(allowed_dir) / "long.wav"
            long_clip.write_bytes(b"1" * 40)
            empty_clip = Path(allowed_dir) / "empty.wav"
            empty_clip.write_bytes(b"")
            outside_clip = Path(outside_dir) / "secret.wav"
            outside_clip.write_bytes(b"1234")

            with _stub_sglang_omni(remote_loader=remote_loader):
                app = FastAPI()
                app.state.model_name = "Qwen/Qwen3-ASR-1.7B"
                app.state.audio_chunking = SimpleNamespace(
                    allow_audio_chunking=True, max_audio_clip_s=30.0
                )
                omni_server.add_capture_route(
                    app,
                    _Client(),
                    admin_api_key="top-secret",
                    allowed_local_media_path=allowed_dir,
                )
                http = TestClient(app)
                headers = {"Authorization": "Bearer top-secret"}
                spec_payload = {"sample_id": "s1", "reply_mask": _REQUIREMENTS}

                # 1. Admin auth is enforced when configured.
                r = http.post(
                    "/spec_capture",
                    json={"audio": str(clip), "spec_capture": spec_payload},
                )
                self.assertEqual(r.status_code, 401)

                # 2. Malformed body -> 422 (protocol failure, never 500 or 400 silent skip).
                r = http.post(
                    "/spec_capture", json={"audio": str(clip)}, headers=headers
                )
                self.assertEqual(r.status_code, 422)

                # 3. Two-pass greedy transcription + prefill capture.
                calls.clear()
                next_responses[:] = [
                    {"reply_ids": [20, 21, EOS], "finish_reason": "stop"},
                    {"sample_id": "s1", "num_tokens": 7, "valid_anchor_count": 2},
                ]
                r = http.post(
                    "/spec_capture",
                    json={"audio": clip.as_uri(), "spec_capture": spec_payload},
                    headers=headers,
                )
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.json()["num_tokens"], 7)
                self.assertEqual(len(calls), 2)
                self.assertEqual(calls[0].extra_params["spec_capture"], {})
                self.assertEqual(
                    calls[1].extra_params["spec_capture"],
                    {**spec_payload, "reply_ids": [20, 21, EOS]},
                )

                # 4. Pass-1 truncation (finish_reason == "length") skips before Pass 2.
                calls.clear()
                next_responses[:] = [
                    {"reply_ids": [20] * 10, "finish_reason": "length"}
                ]
                r = http.post(
                    "/spec_capture",
                    json={"audio": str(clip), "spec_capture": spec_payload},
                    headers=headers,
                )
                self.assertEqual(r.status_code, 200)
                self.assertRegex(r.json()["skipped"], "^too long: ")
                self.assertEqual(len(calls), 1)

                # 5. Clips exceeding max_audio_clip_s skip before calling stage.
                calls.clear()
                r = http.post(
                    "/spec_capture",
                    json={"audio": str(long_clip), "spec_capture": spec_payload},
                    headers=headers,
                )
                self.assertEqual(r.status_code, 200)
                self.assertRegex(r.json()["skipped"], "^too long: ")
                self.assertEqual(calls, [])

                # 6. Path outside allowed_local_media_path -> 403 (policy error, not 400).
                r = http.post(
                    "/spec_capture",
                    json={"audio": str(outside_clip), "spec_capture": spec_payload},
                    headers=headers,
                )
                self.assertEqual(r.status_code, 403)

                # 7. Missing or empty file -> 400 (bad sample -> skipped by client).
                for bad_ref in (str(Path(allowed_dir) / "nope.wav"), str(empty_clip)):
                    r = http.post(
                        "/spec_capture",
                        json={"audio": bad_ref, "spec_capture": spec_payload},
                        headers=headers,
                    )
                    self.assertEqual(r.status_code, 400)

                # 8. Remote HTTP 404 -> 400, whereas remote 503 or timeout -> 502.
                r404 = http.post(
                    "/spec_capture",
                    json={
                        "audio": "https://cdn.example/missing.wav?sig=1",
                        "spec_capture": spec_payload,
                    },
                    headers=headers,
                )
                self.assertEqual(r404.status_code, 400)
                for transient in ("unavailable.wav", "timeout.wav"):
                    r502 = http.post(
                        "/spec_capture",
                        json={
                            "audio": f"https://cdn.example/{transient}",
                            "spec_capture": spec_payload,
                        },
                        headers=headers,
                    )
                    self.assertEqual(r502.status_code, 502)

                # 9. file:// without allowed_local_media_path is rejected with 403.
                app_unrestricted = FastAPI()
                app_unrestricted.state.model_name = "Qwen/Qwen3-ASR-1.7B"
                app_unrestricted.state.audio_chunking = app.state.audio_chunking
                omni_server.add_capture_route(app_unrestricted, _Client())
                r_file = TestClient(app_unrestricted).post(
                    "/spec_capture",
                    json={"audio": clip.as_uri(), "spec_capture": spec_payload},
                )
                self.assertEqual(r_file.status_code, 403)

    def test_main_parses_wrapper_flags_strictly_before_serve(self):
        from unittest import mock

        forwarded = []
        cli_mod = types.ModuleType("sglang_omni.cli")
        cli_mod.app = lambda: forwarded.append(list(sys.argv))
        with (
            mock.patch.object(omni_server, "install_hooks"),
            mock.patch.dict(sys.modules, {"sglang_omni.cli": cli_mod}),
            mock.patch.dict(os.environ, {}, clear=False),
            mock.patch.object(sys, "argv", ["omni_server"]),
        ):
            omni_server.main(
                [
                    "--layer-ids",
                    "2,8,14",
                    "--method",
                    "DSPARK",
                    "serve",
                    "--model-path",
                    "Qwen/Qwen3-ASR-1.7B",
                    "--meth-passthrough",
                    "1",
                    "--help",
                ]
            )
            self.assertEqual(os.environ[omni_server.LAYER_IDS_ENV], "2,8,14")
            self.assertEqual(os.environ[omni_server.METHOD_ENV], "DSPARK")
            self.assertEqual(
                forwarded,
                [
                    [
                        "sgl-omni",
                        "serve",
                        "--model-path",
                        "Qwen/Qwen3-ASR-1.7B",
                        "--meth-passthrough",
                        "1",
                        "--help",
                    ]
                ],
            )
            for abbreviated in (
                ["--layer", "2,8", "serve"],
                ["--layer-ids", "2,8", "--meth", "DSPARK", "serve"],
            ):
                with self.subTest(abbreviated=abbreviated):
                    with self.assertRaises(SystemExit):
                        omni_server.main(abbreviated)


if __name__ == "__main__":
    unittest.main()
