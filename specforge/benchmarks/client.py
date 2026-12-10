# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Prompt rendering and the SGLang ``/generate`` client.

Prompts are rendered client-side with the target tokenizer's chat template so
that the raw ``/generate`` endpoint can be used; it is the one that returns
speculative-decoding telemetry (``spec_verify_ct``, ``spec_accept_length``).

The server tokenizes ``/generate`` text with the tokenizer's default special
tokens, so a template that already writes the BOS token (Llama 3, Gemma) would
reach the model with two of them. The renderer drops that leading BOS so the
server's own BOS is the only one, as in training and in chat completions.
"""

from __future__ import annotations

import importlib
import inspect
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional


class PromptRenderer:
    """Turn chat messages into prompt text with the model's chat template."""

    def __init__(
        self,
        model: str,
        trust_remote_code: bool = False,
        enable_thinking: bool = False,
    ):
        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(
            model, trust_remote_code=trust_remote_code
        )
        self._enable_thinking = enable_thinking
        self._server_bos = _server_added_bos(self._tokenizer)
        self._id_response_parser = _resolve_id_response_parser(self._tokenizer)

    def render(self, messages: List[Dict[str, Any]]) -> str:
        prompt = self._apply_chat_template(messages)
        if self._server_bos is not None:
            return prompt.removeprefix(self._server_bos)
        return prompt

    def assistant_message(
        self, prompt: str, generation: "Generation"
    ) -> Dict[str, Any]:
        """Build the assistant history entry for the next turn of a live conversation.

        When the tokenizer ships an output-ID response parser (such as Qwen4's
        ``parse_assistant_response_ids``) and ``/generate`` returned raw
        ``output_ids``, parse the IDs directly so ``reasoning_content`` and
        ``content`` stay separated instead of being flattened into ``content``.
        """
        if generation.output_ids is None or self._id_response_parser is None:
            return {"role": "assistant", "content": generation.text}
        return _parse_assistant_message_from_ids(
            tokenizer=self._tokenizer,
            parse_fn=self._id_response_parser,
            prompt=prompt,
            output_ids=generation.output_ids,
            fallback_text=generation.text,
        )

    def _apply_chat_template(self, messages: List[Dict[str, Any]]) -> str:
        kwargs: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": self._enable_thinking,
        }
        try:
            return self._tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError as exc:
            if "enable_thinking" not in str(exc):
                raise
            # Templates without a thinking switch reject the extra kwarg.
            kwargs.pop("enable_thinking")
            return self._tokenizer.apply_chat_template(messages, **kwargs)


def _server_added_bos(tokenizer: Any) -> Optional[str]:
    """The BOS text the server prepends when it tokenizes ``/generate`` text.

    ``None`` when the tokenizer has no BOS token or does not add it by default
    (Qwen, for example), so nothing is stripped from the rendered prompt.
    """
    bos_token = tokenizer.bos_token
    bos_token_id = tokenizer.bos_token_id
    if not bos_token or bos_token_id is None:
        return None
    input_ids = tokenizer.encode("a")
    return bos_token if input_ids and input_ids[0] == bos_token_id else None


def _resolve_id_response_parser(
    tokenizer: Any,
) -> Optional[Callable[..., Dict[str, Any]]]:
    """Return ``parse_assistant_response_ids`` when the tokenizer ships one."""
    class_fn = getattr(type(tokenizer), "parse_assistant_response_ids", None)
    if callable(class_fn):
        return getattr(tokenizer, "parse_assistant_response_ids")
    instance_fn = getattr(tokenizer, "__dict__", {}).get("parse_assistant_response_ids")
    if callable(instance_fn):
        return instance_fn

    mod_name = getattr(type(tokenizer), "__module__", None)
    if not isinstance(mod_name, str) or not mod_name:
        return None
    mod = sys.modules.get(mod_name)
    if mod is not None:
        in_mod = getattr(mod, "parse_assistant_response_ids", None)
        if callable(in_mod):
            return in_mod
        encoder_cls = getattr(mod, "Qwen4ChatEncoder", None)
        if encoder_cls is not None:
            enc_mod = sys.modules.get(getattr(encoder_cls, "__module__", ""))
            if enc_mod is not None:
                in_enc = getattr(enc_mod, "parse_assistant_response_ids", None)
                if callable(in_enc):
                    return in_enc
    if "." in mod_name:
        package = mod_name.rsplit(".", 1)[0]
        try:
            enc_mod = importlib.import_module(f"{package}.encoding_qwen4")
        except ImportError:
            enc_mod = None
        if enc_mod is not None:
            in_enc = getattr(enc_mod, "parse_assistant_response_ids", None)
            if callable(in_enc):
                return in_enc
    return None


def _single_control_token_id(tokenizer: Any, tag: str) -> Optional[int]:
    tokenize_segment = getattr(tokenizer, "tokenize_segment", None)
    if callable(tokenize_segment):
        try:
            ids = tokenize_segment(tag, allow_special=True)
        except Exception:
            return None
        return int(ids[0]) if isinstance(ids, list) and len(ids) == 1 else None
    convert = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(convert):
        token_id = convert(tag)
        unk_id = getattr(tokenizer, "unk_token_id", None)
        if isinstance(token_id, int) and token_id >= 0 and token_id != unk_id:
            return token_id
    return None


def _call_id_response_parser(
    parse_fn: Callable[..., Dict[str, Any]],
    body_ids: List[int],
    tokenizer: Any,
) -> Dict[str, Any]:
    params = [
        param
        for param in inspect.signature(parse_fn).parameters.values()
        if param.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    if len(params) == 1:
        return parse_fn(body_ids)
    return parse_fn(body_ids, tokenizer)


def _assistant_message_from_parsed(parsed: Dict[str, Any]) -> Dict[str, Any]:
    message: Dict[str, Any] = {
        "role": "assistant",
        "content": parsed.get("content") or "",
    }
    reasoning = parsed.get("reasoning_content")
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    tool_calls = parsed.get("tool_calls")
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


def _recover_truncated_assistant_message(
    tokenizer: Any,
    body_ids: List[int],
    think_open_id: Optional[int],
    think_close_id: Optional[int],
    im_end_id: Optional[int],
    fallback_text: str,
) -> Dict[str, Any]:
    trimmed = list(body_ids)
    if im_end_id is not None and im_end_id in trimmed:
        trimmed = trimmed[: trimmed.index(im_end_id)]
    if think_open_id is not None and trimmed and trimmed[0] == think_open_id:
        if think_close_id is not None and think_close_id in trimmed[1:]:
            close_idx = trimmed.index(think_close_id, 1)
            return {
                "role": "assistant",
                "reasoning_content": tokenizer.decode(trimmed[1:close_idx]),
                "content": tokenizer.decode(trimmed[close_idx + 1 :]),
            }
        # Truncated before the closing think control token: keep all generated
        # tokens in reasoning_content rather than flattening them into content.
        return {
            "role": "assistant",
            "reasoning_content": tokenizer.decode(trimmed[1:]),
            "content": "",
        }
    return {"role": "assistant", "content": fallback_text}


def _parse_assistant_message_from_ids(
    tokenizer: Any,
    parse_fn: Callable[..., Dict[str, Any]],
    prompt: str,
    output_ids: List[int],
    fallback_text: str,
) -> Dict[str, Any]:
    fn_globals = getattr(parse_fn, "__globals__", None) or {}
    think_open_tag = fn_globals.get("THINK_O", "<think>")
    think_close_tag = fn_globals.get("THINK_C", "</think>")
    im_end_tag = fn_globals.get("IM_END", "<|im_end|>")

    think_open_id = _single_control_token_id(tokenizer, think_open_tag)
    prefilled_think = think_open_id is not None and prompt.endswith(think_open_tag)
    if prefilled_think and (not output_ids or output_ids[0] != think_open_id):
        body_ids = [think_open_id, *output_ids]
    else:
        body_ids = list(output_ids)

    try:
        parsed = _call_id_response_parser(parse_fn, body_ids, tokenizer)
    except ValueError:
        return _recover_truncated_assistant_message(
            tokenizer=tokenizer,
            body_ids=body_ids,
            think_open_id=think_open_id,
            think_close_id=_single_control_token_id(tokenizer, think_close_tag),
            im_end_id=_single_control_token_id(tokenizer, im_end_tag),
            fallback_text=fallback_text,
        )
    return _assistant_message_from_parsed(parsed)


@dataclass(frozen=True)
class Generation:
    """One ``/generate`` response reduced to what the runner needs."""

    text: str
    completion_tokens: int
    #: Number of draft verification rounds; ``None`` without speculation.
    spec_verify_count: Optional[int] = None
    #: Server-reported mean accepted tokens per verify; ``None`` without speculation.
    spec_accept_length: Optional[float] = None
    #: Raw generated token IDs returned by ``/generate`` when available.
    output_ids: Optional[List[int]] = None

    @classmethod
    def from_response(cls, payload: Dict[str, Any]) -> "Generation":
        meta = payload.get("meta_info") or {}
        verify = meta.get("spec_verify_ct")
        accept = meta.get("spec_accept_length")
        raw_output_ids = payload.get("output_ids")
        output_ids = (
            [int(token_id) for token_id in raw_output_ids]
            if isinstance(raw_output_ids, list)
            else None
        )
        return cls(
            text=payload.get("text", ""),
            completion_tokens=int(meta.get("completion_tokens", 0)),
            spec_verify_count=int(verify) if verify is not None else None,
            spec_accept_length=float(accept) if accept is not None else None,
            output_ids=output_ids,
        )


class SGLangClient:
    """Thin HTTP client for the endpoints the benchmark uses."""

    def __init__(self, base_url: str, timeout_seconds: float = 3600.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def is_ready(self) -> bool:
        import requests

        try:
            response = requests.get(f"{self.base_url}/health", timeout=5)
        except requests.RequestException:
            return False
        return response.ok

    def flush_cache(self) -> bool:
        """Drop the prefix cache; returns False (and keeps going) on failure."""
        import requests

        try:
            response = requests.get(
                f"{self.base_url}/flush_cache", timeout=min(self.timeout_seconds, 60)
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            print(f"Warning: /flush_cache failed ({exc}); continuing.")
            return False
        return True

    def generate(
        self,
        prompt: str,
        sampling_params: Dict[str, Any],
        image_path: Optional[str] = None,
    ) -> Generation:
        import requests

        body: Dict[str, Any] = {"text": prompt, "sampling_params": sampling_params}
        if image_path is not None:
            body["image_data"] = image_path
        response = requests.post(
            f"{self.base_url}/generate", json=body, timeout=self.timeout_seconds
        )
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, list):
            payload = payload[0]
        return Generation.from_response(payload)


__all__ = ["Generation", "PromptRenderer", "SGLangClient"]
