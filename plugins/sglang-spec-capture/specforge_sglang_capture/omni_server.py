# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Serve an SGLang-Omni speech recognition model with spec capture enabled::

    python -m specforge_sglang_capture.omni_server --layer-ids 1,8,15 \\
        serve --model-path Qwen/Qwen3-ASR-1.7B --port 30000

Everything after the capture options goes to ``sgl-omni`` unchanged. The server
keeps its normal API (running eager without a draft, prefix cache, CUDA graphs,
or ``torch.compile``) and adds ``POST /spec_capture``, which captures one audio
clip and its reply. The pipeline's own request builder makes the prompt, so a
draft trains on the exact prompt that SGLang-Omni serves.

SGLang-Omni wraps SGLang's scheduler and model runner but not the worker that
publishes observer output, and it never polls deferred responses.
:func:`install_in_stage` adds those two steps and reuses the rest of the plugin.

SGLang-Omni starts its stages with ``spawn``, which imports this module again in
each stage process. Keep it a plain module: ``spawn`` skips ``__main__.py``.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import socket
import sys
import threading
import time
import uuid
from array import array
from collections.abc import Mapping
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse
from urllib.request import url2pathname

import torch
from specforge_sglang_capture.expansion import (
    ExpandMaskError,
    IneligibleSampleError,
    build_passthrough,
)

LAYER_IDS_ENV = "SPECFORGE_OMNI_CAPTURE_LAYER_IDS"
METHOD_ENV = "SPECFORGE_OMNI_CAPTURE_METHOD"
#: Key of the capture object in an Omni request's parameters.
REQUEST_KEY = "spec_capture"
_SKIPPED_KEY = "_spec_capture_skipped"

_BUILDER = "sglang_omni.scheduling.engine_factory.SGLangGenerationEngineBuilder.build"
_SERVER_ARGS = (
    "sglang_omni.scheduling.sglang_backend.server_args_builder.build_sglang_server_args"
)
_ENGINE_OVERRIDES = "sglang_omni.config.schema.EngineArgs.overrides"
_CREATE_APP = "sglang_omni.serve.openai_api.create_app"

_hooks_installed = False


def _parse_layer_ids(raw: str) -> List[int]:
    parts = [part.strip() for part in raw.split(",")]
    if not raw.strip() or any(not part for part in parts):
        raise ValueError(
            f"--layer-ids must be a comma-separated list of non-negative integers, got {raw!r}"
        )
    layer_ids = [int(part) for part in parts]
    if any(layer_id < 0 for layer_id in layer_ids):
        raise ValueError(f"--layer-ids must be non-negative, got {layer_ids}")
    return layer_ids


def _validate_token_ids(
    token_ids: Sequence[int], vocab_size: int, *, where: str
) -> List[int]:
    checked: List[int] = []
    for token_id in token_ids:
        if (
            isinstance(token_id, bool)
            or not isinstance(token_id, int)
            or not 0 <= token_id < vocab_size
        ):
            raise ValueError(
                f"{where} token {token_id!r} is outside the vocabulary [0, {vocab_size})"
            )
        checked.append(int(token_id))
    return checked


# -- stage process -----------------------------------------------------------


def _capture_server_args() -> Dict[str, Any]:
    return {
        "enable_return_aux_hidden_states": True,
        # names the capture convention; no draft is loaded
        "speculative_algorithm": os.environ[METHOD_ENV],
        "return_aux_hidden_state_layer_ids": _parse_layer_ids(
            os.environ[LAYER_IDS_ENV]
        ),
        "return_hidden_states_mode": "full",
        # a prefix hit would leave the reused rows out of the capture
        "disable_radix_cache": True,
        "disable_cuda_graph": True,
        "cuda_graph_backend_prefill": "disabled",
        "enable_torch_compile": False,
    }


def restore_vocabulary_ids(req, vocab_size: int) -> List[int]:
    """Return the prompt with media token IDs where the stage put cache hashes."""
    input_ids = [int(i) for i in req.origin_input_ids]
    media = req.multimodal_inputs
    if media is None or not media.mm_items:
        raise ValueError(
            "spec capture requires at least one audio item in multimodal_inputs"
        )
    (audio_token_id,) = _validate_token_ids(
        [media.audio_token_id], vocab_size, where="audio placeholder"
    )
    for item in media.mm_items:
        if item.modality.name != "AUDIO":
            raise ValueError(f"spec capture supports audio only, got {item.modality}")
        if not item.offsets:
            raise ValueError("audio item reported no placeholder offsets in the prompt")
        for start, end in item.offsets:
            start, end = int(start), int(end)
            if not 0 <= start <= end < len(input_ids):
                raise ValueError(
                    f"audio interval [{start}, {end}] is outside {len(input_ids)} prompt tokens"
                )
            input_ids[start : end + 1] = [audio_token_id] * (end + 1 - start)
    return _validate_token_ids(input_ids, vocab_size, where="prompt")


def _extend_prompt_with_reply(req, prompt_ids: List[int], reply_ids: List[int]) -> None:
    media = req.multimodal_inputs
    if media is not None and media.mrope_positions is not None:
        mrope = media.mrope_positions
        if mrope.ndim != 2 or mrope.shape[1] != len(prompt_ids):
            raise ValueError(
                f"mrope_positions shape {tuple(mrope.shape)} does not match "
                f"{len(prompt_ids)} prompt tokens"
            )
        start = len(prompt_ids)
        positions = torch.arange(
            start,
            start + len(reply_ids),
            dtype=mrope.dtype,
            device=mrope.device,
        )
        positions = positions + int(media.mrope_position_delta)
        media.mrope_positions = torch.cat(
            [mrope, positions.unsqueeze(0).expand(mrope.shape[0], -1)], dim=1
        )
    req.origin_input_ids = array("q", [*map(int, req.origin_input_ids), *reply_ids])
    req.origin_input_ids_unpadded = array("q", prompt_ids + reply_ids)
    req.sampling_params.max_new_tokens = 0
    req.sampling_params.min_new_tokens = 0


def append_reply(req, reply_ids: Sequence[int], vocab_size: int) -> None:
    """Extend a built prompt with its reply, for one prefill without decoding."""
    prompt_ids = restore_vocabulary_ids(req, vocab_size)
    checked_reply = _validate_token_ids(reply_ids, vocab_size, where="reply")
    _extend_prompt_with_reply(req, prompt_ids, checked_reply)


def _resolve_end_token_id(req, tokenizer, vocab_size: int) -> int:
    stop_ids = req.sampling_params.stop_token_ids
    eos_id = tokenizer.eos_token_id
    if stop_ids:
        if eos_id in stop_ids:
            end_id = eos_id
        elif len(stop_ids) == 1:
            (end_id,) = stop_ids
        else:
            raise ValueError(
                f"stage stop_token_ids {sorted(stop_ids)} do not match "
                f"tokenizer.eos_token_id={eos_id!r}"
            )
    else:
        end_id = eos_id
    return _validate_token_ids([end_id], vocab_size, where="end")[0]


class StageCapture:
    """The capture steps that SGLang-Omni's scheduler and model runner lack."""

    def __init__(
        self,
        scheduler,
        runtime,
        tokenizer,
        *,
        deferred_admission_cls: Tuple[type, ...] = (),
    ) -> None:
        self.scheduler = scheduler
        self.runtime = runtime
        self.tokenizer = tokenizer
        self._deferred_admission_cls = deferred_admission_cls
        self._tokenizer_lock = threading.Lock()
        self._build_request = scheduler.request_builder
        self._adapt_result = scheduler.result_adapter
        self._forward = scheduler.model_runner.prepare_and_forward
        self._finalize = scheduler.model_runner.finalize
        self._make_batch_result = scheduler.make_batch_result
        self._stream_output = scheduler.output_streamer.stream_output
        self._recv_requests = scheduler.recv_requests
        self._sleep_during_idle = scheduler.sleep_during_idle
        self._model_info = scheduler.admin_model_info

    def install(self) -> None:
        scheduler, runner = self.scheduler, self.scheduler.model_runner
        scheduler.request_builder = self.build_request
        scheduler.result_adapter = self.adapt_result
        runner.prepare_and_forward = self.forward
        runner.finalize = self.finalize
        scheduler.make_batch_result = self.make_batch_result
        scheduler.output_streamer.stream_output = self.stream_output
        scheduler.recv_requests = self.recv_requests
        scheduler.sleep_during_idle = self.sleep_during_idle
        scheduler.admin_model_info = self.model_info

    # request and result

    def build_request(self, payload):
        built = self._build_request(payload)
        params = payload.request.params
        capture = params.get(REQUEST_KEY) if params is not None else None
        if capture is None or "sample_id" not in capture:
            return built
        # the encoder may still be running: a DeferredAdmission holds the request
        data = built.value if isinstance(built, self._deferred_admission_cls) else built
        vocab_size = self.scheduler.model_config.vocab_size
        capture = dict(capture)
        raw_reply_ids = capture.pop("reply_ids", None)
        if raw_reply_ids is None:
            reply_text = capture.pop("reply", None)
            if not isinstance(reply_text, str):
                raise ValueError("spec_capture requires 'reply' (str) or 'reply_ids'")
            with self._tokenizer_lock:
                tokenized = list(
                    self.tokenizer(reply_text, add_special_tokens=False).input_ids
                )
            end_id = _resolve_end_token_id(data.req, self.tokenizer, vocab_size)
            reply_ids = _validate_token_ids(
                [*tokenized, end_id], vocab_size, where="reply"
            )
        else:
            if not isinstance(raw_reply_ids, (list, tuple)):
                raise ValueError(
                    "spec_capture 'reply_ids' must be a sequence of token IDs"
                )
            reply_ids = _validate_token_ids(raw_reply_ids, vocab_size, where="reply")

        reply_mask = capture.pop("reply_mask", None)
        if not isinstance(reply_mask, Mapping):
            raise ExpandMaskError("reply_mask must be an object")

        # some stages set req.vocab_size without the special tokens
        prompt_ids = restore_vocabulary_ids(data.req, vocab_size)
        input_ids = prompt_ids + reply_ids
        loss_mask = [0] * len(prompt_ids) + [1] * len(reply_ids)
        try:
            passthrough, prompt_counts = build_passthrough(
                input_ids, loss_mask, **reply_mask
            )
        except IneligibleSampleError as exc:
            # Do not append an ineligible/over-length reply; finish after prompt prefill.
            data.req.sampling_params.max_new_tokens = 0
            data.req.sampling_params.min_new_tokens = 0
            data.max_new_tokens = 0
            data.req.sampling_params.custom_params = {
                _SKIPPED_KEY: {
                    "sample_id": str(capture["sample_id"]),
                    "skipped": str(exc),
                }
            }
            return built

        _extend_prompt_with_reply(data.req, prompt_ids, reply_ids)
        data.max_new_tokens = 0
        capture.update(passthrough=passthrough, prompt_counts=prompt_counts)
        data.req.sampling_params.custom_params = {REQUEST_KEY: capture}
        return built

    def adapt_result(self, data):
        payload = data.stage_payload
        params = payload.request.params
        capture = params.get(REQUEST_KEY) if params is not None else None
        if capture is None:
            return self._adapt_result(data)
        if "sample_id" in capture:
            custom = data.req.sampling_params.custom_params
            result = (
                custom.pop(_SKIPPED_KEY, None) if isinstance(custom, dict) else None
            )
            if result is None:
                result = self.runtime.results.pop(data.req.rid, None)
            if result is None:
                result = {
                    "sample_id": str(capture["sample_id"]),
                    "error": "the stage finished without a capture result",
                }
        else:
            result = {
                "reply_ids": [int(i) for i in data.output_ids],
                "finish_reason": data.finish_reason,
            }
        # text is the one result field that every Omni client path keeps
        return dataclasses.replace(
            payload,
            data={
                "text": json.dumps(result),
                "modality": "text",
                "finish_reason": "stop",
            },
        )

    # forward

    def forward(self, forward_batch, schedule_batch, requests, is_prefill, **kwargs):
        result = self._forward(
            forward_batch, schedule_batch, requests, is_prefill, **kwargs
        )
        result.forward_auxiliary_output = self.runtime.observer.after_forward(
            schedule_batch,
            forward_batch,
            result.logits_output,
            can_run_graph=bool(result.can_run_cuda_graph),
        )
        if result.forward_auxiliary_output is not None:
            # still on the forward's stream
            result.copy_auxiliary_output_to_cpu()
            if torch.cuda.is_available():
                result.copy_done = torch.cuda.Event()
                result.copy_done.record()
        return result

    def finalize(self, batch_result, *args, **kwargs):
        output = self._finalize(batch_result, *args, **kwargs)
        output.captured = batch_result
        return output

    def make_batch_result(self, model_runner_output):
        """Carry the capture into the fresh result that SGLang processes."""
        result = self._make_batch_result(model_runner_output)
        captured = model_runner_output.captured
        if captured.auxiliary_host_output is not None:
            result.auxiliary_host_output = captured.auxiliary_host_output
            result.copy_done = captured.copy_done
        return result

    # deferred responses

    def stream_output(self, reqs, *args, **kwargs):
        reqs = [req for req in reqs if not req.defer_output]
        return self._stream_output(reqs, *args, **kwargs)

    def recv_requests(self):
        self.scheduler.deferred_responses.stream_released()
        return self._recv_requests()

    def sleep_during_idle(self) -> None:
        if self.scheduler.deferred_responses.has_pending():
            time.sleep(0)  # let the sink's thread finish
        else:
            self._sleep_during_idle()

    def model_info(self):
        response = self._model_info()
        response["data"].update(
            spec_capture_backend="plugin",
            spec_capture_method=self.runtime.capture_method,
            spec_capture_aux_layer_ids=self.runtime.sink.aux_layer_ids,
            spec_capture_reply_mask=True,
        )
        return response


def install_in_stage(scheduler, builder, *args, **kwargs):
    """Hook on the engine builder: enable capture on the scheduler it built."""
    from sglang_omni.scheduling.engine_factory import AsrEngineBuilder
    from sglang_omni.scheduling.types import DeferredAdmission
    from specforge_sglang_capture.capture import install

    if not isinstance(builder, AsrEngineBuilder):
        raise RuntimeError(
            f"spec capture supports speech recognition stages (AsrEngineBuilder) "
            f"only, got {type(builder).__name__} ({builder.model_name})"
        )
    if scheduler.model_config.is_encoder_decoder:
        raise RuntimeError(
            f"spec capture does not support encoder-decoder pipeline "
            f"{builder.model_name}"
        )
    if scheduler.tp_size != 1:
        raise RuntimeError(
            f"spec capture does not support tp_size={scheduler.tp_size} on "
            f"SGLang-Omni stage {builder.model_name}"
        )
    tokenizer = getattr(builder, "tokenizer", None)
    if scheduler.model_runner is None or tokenizer is None:
        raise RuntimeError(
            f"spec capture does not support the {builder.model_name} pipeline: its "
            "engine builder exposes no model runner or tokenizer"
        )
    StageCapture(
        scheduler,
        install(scheduler),
        tokenizer,
        deferred_admission_cls=(DeferredAdmission,),
    ).install()
    return scheduler


# -- API process -------------------------------------------------------------


def _parse_capture_body(
    body: Any,
) -> Tuple[str, Dict[str, Any], Optional[str], Optional[str], Optional[str]]:
    if not isinstance(body, Mapping):
        raise ValueError("request body must be a JSON object")
    audio_ref = body.get("audio")
    if not isinstance(audio_ref, str) or not audio_ref.strip():
        raise ValueError("request field 'audio' must be a non-empty string")
    raw_capture = body.get(REQUEST_KEY)
    if not isinstance(raw_capture, Mapping):
        raise ValueError(f"request field {REQUEST_KEY!r} must be an object")
    sample_id = raw_capture.get("sample_id")
    if not isinstance(sample_id, str) or not sample_id:
        raise ValueError(f"{REQUEST_KEY}.sample_id must be a non-empty string")
    if not isinstance(raw_capture.get("reply_mask"), Mapping):
        raise ValueError(f"{REQUEST_KEY}.reply_mask must be an object")

    optional_strings: List[Optional[str]] = []
    for key in ("language", "prompt", "reply"):
        value = body.get(key)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"request field {key!r} must be a string or null")
        optional_strings.append(value)

    language, prompt, reply = optional_strings
    return audio_ref, dict(raw_capture), language, prompt, reply


def _audio_read_status_code(exc: Exception, media_policy_error_cls: type) -> int:
    """Map an audio read error to 400 for bad sample refs, 403 for policy, 502/500 for infra."""
    import httpx

    if isinstance(exc, media_policy_error_cls):
        return 403
    if isinstance(exc, (FileNotFoundError, IsADirectoryError, NotADirectoryError)):
        return 400
    if isinstance(exc, OSError):
        return 500
    if isinstance(exc, ValueError):
        cause = exc.__cause__
        if isinstance(cause, httpx.HTTPStatusError):
            return 400 if 400 <= cause.response.status_code < 500 else 502
        if isinstance(cause, (httpx.HTTPError, socket.gaierror)):
            return 502
        return 400
    return 500


async def _read_audio(ref: str, connector) -> bytes:
    from sglang_omni.preprocessing.resource_connector import (
        MediaPolicyError,
        resolve_local_file,
    )
    from sglang_omni.utils.audio import audio_request_timeout

    if ref.startswith(("http://", "https://")):
        audio, _ = await connector.load_http_bytes_async(
            ref, timeout=audio_request_timeout(), max_bytes=None
        )
    elif ref.startswith("file://"):
        if connector.allowed_local_media_path is None:
            raise MediaPolicyError(
                "Local file:// loading requires --allowed-local-media-path."
            )
        parsed = urlparse(ref)
        if parsed.netloc and parsed.netloc != "localhost":
            raise ValueError(f"File URL netloc is not supported: {parsed.netloc}")
        filepath = resolve_local_file(
            url2pathname(parsed.path),
            allowed_local_media_path=connector.allowed_local_media_path,
        )
        audio = await asyncio.to_thread(filepath.read_bytes)
    elif "://" in ref or ref.startswith("data:"):
        scheme = ref.split(":", 1)[0]
        raise ValueError(f"Unsupported audio URL scheme: {scheme}")
    else:
        filepath = resolve_local_file(
            ref, allowed_local_media_path=connector.allowed_local_media_path
        )
        audio = await asyncio.to_thread(filepath.read_bytes)

    if not audio:
        raise ValueError("Audio file is empty")
    return audio


def add_capture_route(app, client, *args, **kwargs):
    """Hook on SGLang-Omni's ``create_app``: add ``POST /spec_capture``."""
    from fastapi import Depends, HTTPException
    from sglang_omni.http.admin_auth import (
        make_admin_auth_dependency,
        resolve_admin_api_key,
    )
    from sglang_omni.preprocessing.resource_connector import (
        MediaPolicyError,
        MultiModalResourceConnector,
    )
    from sglang_omni.serve import speech_to_text
    from sglang_omni.serve.openai_errors import generation_error_status_code
    from sglang_omni.serve.transcriptions import probe_upload_duration_s

    auth = make_admin_auth_dependency(
        resolve_admin_api_key(kwargs.get("admin_api_key"))
    )
    connector = MultiModalResourceConnector(
        allowed_local_media_path=kwargs.get("allowed_local_media_path"),
        allowed_media_domains=kwargs.get("allowed_media_domains"),
    )

    @app.post("/spec_capture", dependencies=[Depends(auth)])
    async def spec_capture(body: Dict[str, Any]) -> Dict[str, Any]:
        try:
            audio_ref, capture, language, prompt, reply_text = _parse_capture_body(body)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

        try:
            audio = await _read_audio(audio_ref, connector)
        except Exception as exc:
            status = _audio_read_status_code(exc, MediaPolicyError)
            raise HTTPException(status, f"cannot read {audio_ref}: {exc}") from exc

        chunking = app.state.audio_chunking
        duration_s = await probe_upload_duration_s(audio, chunking)
        if chunking.allow_audio_chunking and duration_s > chunking.max_audio_clip_s:
            return {
                "sample_id": capture["sample_id"],
                "skipped": (
                    f"too long: the clip lasts {duration_s:.1f} s, and the server "
                    f"splits audio longer than {chunking.max_audio_clip_s:g} s"
                ),
            }

        async def run(capture_params: Dict[str, Any]) -> Dict[str, Any]:
            generate = speech_to_text.build_speech_to_text_generate_request(
                audio_bytes=audio,
                filename=os.path.basename(urlparse(audio_ref).path) or "audio",
                content_type=None,
                model=app.state.model_name,
                language=language,
                prompt=prompt,
                temperature=0.0,
            )
            generate.extra_params[REQUEST_KEY] = capture_params
            result = await client.completion(
                generate, request_id=f"capture-{uuid.uuid4()}", audio_format="wav"
            )
            return json.loads(result.text)

        try:
            if reply_text is None:
                transcribed = await run({})
                if transcribed.get("finish_reason") == "length":
                    return {
                        "sample_id": capture["sample_id"],
                        "skipped": (
                            "too long: greedy transcription reached max_new_tokens "
                            "without finishing"
                        ),
                    }
                reply_payload: Dict[str, Any] = {"reply_ids": transcribed["reply_ids"]}
            else:
                reply_payload = {"reply": reply_text}
            return await run({**capture, **reply_payload})
        except Exception as exc:  # a stage failure arrives as a plain RuntimeError
            raise HTTPException(generation_error_status_code(exc), str(exc)) from exc

    return app


# -- entry point -------------------------------------------------------------


def _import_target_module(target: str) -> bool:
    """Import the module owning ``target``; return False if that module path is missing."""
    import importlib
    import importlib.util

    parts = target.split(".")
    if len(parts) < 2 or importlib.util.find_spec(parts[0]) is None:
        return False
    mod = importlib.import_module(parts[0])
    for idx in range(1, len(parts) - 1):
        if not hasattr(mod, "__path__"):
            return hasattr(mod, parts[idx])
        child_name = ".".join(parts[: idx + 1])
        if importlib.util.find_spec(child_name) is None:
            return hasattr(mod, parts[idx])
        mod = importlib.import_module(child_name)
    return hasattr(mod, parts[-1])


def install_hooks() -> None:
    """Patch SGLang-Omni in this process. Raises when a target no longer exists."""
    global _hooks_installed
    if _hooks_installed:
        return

    import sglang_omni.cli  # noqa: F401
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    def add_server_args(*args, **kwargs):
        return args, {**kwargs, **_capture_server_args()}

    def drop_draft(overrides, *args, **kwargs):
        # many pipelines serve with a draft by default
        return {k: v for k, v in overrides.items() if not k.startswith("speculative_")}

    hooks: Dict[str, tuple[Callable, HookType]] = {
        _ENGINE_OVERRIDES: (drop_draft, HookType.AFTER),
        _SERVER_ARGS: (add_server_args, HookType.BEFORE),
        _BUILDER: (install_in_stage, HookType.AFTER),
        _CREATE_APP: (add_capture_route, HookType.AFTER),
    }
    missing_modules = []
    for target, (hook, hook_type) in hooks.items():
        if not _import_target_module(target):
            missing_modules.append(target)
            continue
        HookRegistry.register(target, hook, hook_type)
    HookRegistry.apply_hooks()
    # apply_hooks only logs a target that it could not patch
    missing = sorted((set(hooks) - HookRegistry._patched) | set(missing_modules))
    if missing:
        raise RuntimeError(
            f"this SGLang-Omni version has no {missing}; spec capture cannot start"
        )
    _hooks_installed = True


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m specforge_sglang_capture.omni_server",
        description="Serve an SGLang-Omni model with spec capture enabled.",
        epilog="Remaining arguments go to sgl-omni, starting with 'serve'.",
        allow_abbrev=False,
    )
    parser.add_argument("--layer-ids", required=True, help="for example 1,8,15")
    parser.add_argument("--method", default="DFLASH", choices=("DFLASH", "DSPARK"))
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "serve" in raw_argv:
        split_at = raw_argv.index("serve")
        args = parser.parse_args(raw_argv[:split_at])
        omni_argv = raw_argv[split_at:]
    else:
        args, omni_argv = parser.parse_known_args(raw_argv)
    _parse_layer_ids(args.layer_ids)
    # stage processes read these after spawn
    os.environ[LAYER_IDS_ENV] = args.layer_ids
    os.environ[METHOD_ENV] = args.method

    install_hooks()
    from sglang_omni.cli import app

    sys.argv = ["sgl-omni", *omni_argv]
    app()


if __name__ == "__mp_main__":
    install_hooks()
elif __name__ == "__main__":
    main()
