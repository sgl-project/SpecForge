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
keeps its normal API and adds ``POST /spec_capture``, which captures one audio
clip and its reply. The pipeline's own request builder makes the prompt, so a
draft trains on exactly the prompt that SGLang-Omni serves.

SGLang-Omni wraps SGLang's scheduler and model runner but not the worker that
publishes observer output, and it never polls deferred responses.
:func:`install_in_stage` adds those two steps and reuses the rest of the plugin.

SGLang-Omni starts its stages with ``spawn``, which imports this module again in
each stage process. Keep it a plain module: ``spawn`` skips ``__main__.py``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
import uuid
from array import array
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch
from specforge_sglang_capture.expansion import IneligibleSampleError, build_passthrough

LAYER_IDS_ENV = "SPECFORGE_OMNI_CAPTURE_LAYER_IDS"
METHOD_ENV = "SPECFORGE_OMNI_CAPTURE_METHOD"
#: Key of the capture object in an Omni request's parameters.
REQUEST_KEY = "spec_capture"

_BUILDER = "sglang_omni.scheduling.engine_factory.SGLangGenerationEngineBuilder.build"
_SERVER_ARGS = (
    "sglang_omni.scheduling.sglang_backend.server_args_builder.build_sglang_server_args"
)
_ENGINE_OVERRIDES = "sglang_omni.config.schema.EngineArgs.overrides"
_CREATE_APP = "sglang_omni.serve.openai_api.create_app"


# -- stage process -----------------------------------------------------------


def _capture_server_args() -> Dict[str, Any]:
    return {
        "enable_return_aux_hidden_states": True,
        # names the capture convention; no draft is loaded
        "speculative_algorithm": os.environ[METHOD_ENV],
        "return_aux_hidden_state_layer_ids": [
            int(i) for i in os.environ[LAYER_IDS_ENV].split(",")
        ],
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
    for item in media.mm_items if media is not None else ():
        if item.modality.name != "AUDIO":
            raise ValueError(f"spec capture supports audio only, got {item.modality}")
        for start, end in item.offsets:
            input_ids[start : end + 1] = [media.audio_token_id] * (end + 1 - start)
    invalid = [i for i in input_ids if not 0 <= i < vocab_size]
    if invalid:
        raise ValueError(f"prompt token {invalid[0]} is outside the vocabulary")
    return input_ids


def append_reply(req, reply_ids: Sequence[int], vocab_size: int) -> None:
    """Extend a built prompt with its reply, for one prefill without decoding."""
    prompt_ids = restore_vocabulary_ids(req, vocab_size)
    media = req.multimodal_inputs
    if media is not None and media.mrope_positions is not None:
        start = len(prompt_ids)
        positions = torch.arange(start, start + len(reply_ids), dtype=torch.long)
        positions = positions + int(media.mrope_position_delta)
        media.mrope_positions = torch.cat(
            [media.mrope_positions, positions.expand(3, -1)], dim=1
        )
    reply_ids = list(reply_ids)
    req.origin_input_ids = array("q", [*map(int, req.origin_input_ids), *reply_ids])
    req.origin_input_ids_unpadded = array("q", prompt_ids + reply_ids)
    req.sampling_params.max_new_tokens = 0
    req.sampling_params.min_new_tokens = 0


class StageCapture:
    """The capture steps that SGLang-Omni's scheduler and model runner lack."""

    def __init__(self, scheduler, runtime, tokenizer) -> None:
        self.scheduler = scheduler
        self.runtime = runtime
        self.tokenizer = tokenizer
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
        capture = (payload.request.params or {}).get(REQUEST_KEY)
        if capture is None or "sample_id" not in capture:
            return built
        # the encoder may still be running: a deferred admission holds the request
        data = getattr(built, "value", built)
        capture = dict(capture)
        reply_ids = capture.pop("reply_ids", None)
        if reply_ids is None:
            reply_ids = self.tokenizer(
                capture.pop("reply"), add_special_tokens=False
            ).input_ids
            reply_ids = [*reply_ids, self.tokenizer.eos_token_id]
        # some stages set req.vocab_size without the special tokens
        append_reply(data.req, reply_ids, self.scheduler.model_config.vocab_size)
        data.max_new_tokens = 0
        input_ids = list(data.req.origin_input_ids_unpadded)
        loss_mask = [0] * (len(input_ids) - len(reply_ids)) + [1] * len(reply_ids)
        try:
            passthrough, prompt_counts = build_passthrough(
                input_ids, loss_mask, **capture.pop("reply_mask")
            )
        except IneligibleSampleError as exc:
            # the request still runs, without capture, to return this result
            self.runtime.results[data.req.rid] = {
                "sample_id": str(capture["sample_id"]),
                "skipped": str(exc),
            }
            return built
        capture.update(passthrough=passthrough, prompt_counts=prompt_counts)
        data.req.sampling_params.custom_params = {REQUEST_KEY: capture}
        return built

    def adapt_result(self, data):
        payload = data.stage_payload
        capture = (payload.request.params or {}).get(REQUEST_KEY)
        if capture is None:
            return self._adapt_result(data)
        if "sample_id" in capture:
            result = self.runtime.results.pop(data.req.rid, None) or {
                "sample_id": str(capture["sample_id"]),
                "error": "the stage finished without a capture result",
            }
        else:
            result = {"reply_ids": [int(i) for i in data.output_ids]}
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
    from specforge_sglang_capture.capture import install

    tokenizer = getattr(builder, "tokenizer", None)
    if scheduler.model_runner is None or tokenizer is None:
        raise RuntimeError(
            f"spec capture does not support the {builder.model_name} pipeline: its "
            "engine builder exposes no model runner or tokenizer"
        )
    StageCapture(scheduler, install(scheduler), tokenizer).install()
    return scheduler


# -- API process -------------------------------------------------------------


def add_capture_route(app, client, *args, **kwargs):
    """Hook on SGLang-Omni's ``create_app``: add ``POST /spec_capture``."""
    from fastapi import HTTPException
    from sglang_omni.serve import speech_to_text
    from sglang_omni.serve.openai_errors import generation_error_status_code
    from sglang_omni.serve.transcriptions import probe_upload_duration_s

    @app.post("/spec_capture")
    async def spec_capture(body: Dict[str, Any]) -> Dict[str, Any]:
        capture = body[REQUEST_KEY]
        try:
            audio = await _read_audio(body["audio"])
        except Exception as exc:
            raise HTTPException(400, f"cannot read {body['audio']}: {exc}") from exc

        chunking = app.state.audio_chunking
        duration_s = await probe_upload_duration_s(audio, chunking)
        if chunking.allow_audio_chunking and duration_s > chunking.max_audio_clip_s:
            return {
                "sample_id": str(capture["sample_id"]),
                "skipped": (
                    f"too long: the clip lasts {duration_s:.1f} s, and the server "
                    f"splits audio longer than {chunking.max_audio_clip_s:g} s"
                ),
            }

        async def run(capture_params: Dict[str, Any]) -> Dict[str, Any]:
            generate = speech_to_text.build_speech_to_text_generate_request(
                audio_bytes=audio,
                filename=os.path.basename(body["audio"]),
                content_type=None,
                model=app.state.model_name,
                language=body.get("language"),
                prompt=body.get("prompt"),
                temperature=0.0,
            )
            generate.extra_params[REQUEST_KEY] = capture_params
            result = await client.completion(
                generate, request_id=f"capture-{uuid.uuid4()}", audio_format="wav"
            )
            return json.loads(result.text)

        try:
            if body.get("reply") is None:
                reply = await run({})
            else:
                reply = {"reply": body["reply"]}
            return await run({**capture, **reply})
        except Exception as exc:  # a stage failure arrives as a plain RuntimeError
            raise HTTPException(generation_error_status_code(exc), str(exc)) from exc

    return app


async def _read_audio(ref: str) -> bytes:
    import asyncio
    from pathlib import Path
    from urllib.parse import unquote, urlparse

    from sglang_omni.preprocessing.resource_connector import (
        get_global_resource_connector,
    )
    from sglang_omni.utils.audio import audio_request_timeout

    connector = get_global_resource_connector()
    if ref.startswith(("http://", "https://")):
        audio, _ = await connector.load_http_bytes_async(
            ref, timeout=audio_request_timeout(), max_bytes=None
        )
        return audio
    path = unquote(urlparse(ref).path) if ref.startswith("file://") else ref
    return await asyncio.to_thread(Path(connector.local_media_path(path)).read_bytes)


# -- entry point -------------------------------------------------------------


def install_hooks() -> None:
    """Patch SGLang-Omni in this process. Raises when a target no longer exists."""
    import sglang_omni.cli  # noqa: F401  # import every module that binds a target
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
    for target, (hook, hook_type) in hooks.items():
        HookRegistry.register(target, hook, hook_type)
    HookRegistry.apply_hooks()
    # apply_hooks only logs a target that it could not patch
    missing = sorted(set(hooks) - HookRegistry._patched)
    if missing:
        raise RuntimeError(
            f"this SGLang-Omni version has no {missing}; spec capture cannot start"
        )


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m specforge_sglang_capture.omni_server",
        description="Serve an SGLang-Omni model with spec capture enabled.",
        epilog="Remaining arguments go to sgl-omni, starting with 'serve'.",
    )
    parser.add_argument("--layer-ids", required=True, help="for example 1,8,15")
    parser.add_argument("--method", default="DFLASH", choices=("DFLASH", "DSPARK"))
    args, omni_argv = parser.parse_known_args(argv)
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
