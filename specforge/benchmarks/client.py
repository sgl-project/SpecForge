# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Prompt rendering and the SGLang ``/generate`` and chat completion clients.

Prompts are rendered client-side with the target tokenizer's chat template so
that the raw ``/generate`` endpoint can be used; it returns speculative-decoding
telemetry (``spec_verify_ct``, ``spec_accept_length``) in ``meta_info``.

Live multi-turn conversations use ``/v1/chat/completions`` instead. The server
renders the template and, when launched with ``--reasoning-parser``, returns the
reply's reasoning and final answer as separate fields, so the next turn's
history matches what the model's own chat template expects.

The server tokenizes ``/generate`` text with the tokenizer's default special
tokens, so a template that already writes the BOS token (Llama 3, Gemma) would
reach the model with two of them. The renderer drops that leading BOS so the
server's own BOS is the only one, as in training and in chat completions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional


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

    def render(self, messages: List[Dict[str, Any]]) -> str:
        prompt = self._apply_chat_template(messages)
        if self._server_bos is not None:
            return prompt.removeprefix(self._server_bos)
        return prompt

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


@dataclass(frozen=True)
class Generation:
    """One ``/generate`` or chat completion response reduced to what the runner needs."""

    text: str
    completion_tokens: int
    #: Number of draft verification rounds; ``None`` without speculation.
    spec_verify_count: Optional[int] = None
    #: Server-reported mean accepted tokens per verify; ``None`` without speculation.
    spec_accept_length: Optional[float] = None
    #: Parsed reasoning of a chat reply; ``None`` from ``/generate`` or without a parser.
    reasoning: Optional[str] = None

    def assistant_message(self) -> Dict[str, Any]:
        """The reply as a chat history message, keeping reasoning in its own field."""
        message: Dict[str, Any] = {"role": "assistant", "content": self.text}
        if self.reasoning is not None:
            message["reasoning_content"] = self.reasoning
        return message

    @classmethod
    def from_chat_response(cls, payload: Dict[str, Any]) -> "Generation":
        message = payload["choices"][0]["message"]
        sglext = payload.get("sglext") or {}
        details = sglext.get("spec_tokens_details") or {}
        # SGLang reports 0 for a metric the request did not produce. A request
        # with at least one verify step reports a positive count and length, so
        # 0 here means the field was absent, as a missing key does for /generate.
        verify = details.get("spec_verify_ct") or None
        accept = details.get("spec_accept_length") or None
        usage = payload.get("usage") or {}
        return cls(
            text=message.get("content") or "",
            completion_tokens=int(usage.get("completion_tokens", 0)),
            spec_verify_count=int(verify) if verify is not None else None,
            spec_accept_length=float(accept) if accept is not None else None,
            reasoning=message.get("reasoning_content"),
        )

    @classmethod
    def from_response(cls, payload: Dict[str, Any]) -> "Generation":
        meta = payload.get("meta_info") or {}
        # Match from_chat_response: 0/0.0 means the request had no verification
        # steps (e.g. non-speculative baseline or single-token prefill-only reply).
        verify = meta.get("spec_verify_ct")
        accept = meta.get("spec_accept_length")
        verify_int = int(verify) if verify is not None else None
        accept_float = float(accept) if accept is not None else None
        return cls(
            text=payload.get("text", ""),
            completion_tokens=int(meta.get("completion_tokens", 0)),
            spec_verify_count=verify_int if verify_int and verify_int > 0 else None,
            spec_accept_length=(
                accept_float if accept_float and accept_float > 0 else None
            ),
        )


class SGLangClient:
    """Thin HTTP client for the endpoints the benchmark uses."""

    def __init__(self, base_url: str, timeout_seconds: float = 3600.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._supports_enable_thinking = True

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

    def chat(
        self,
        messages: List[Dict[str, Any]],
        sampling_params: Dict[str, Any],
        enable_thinking: bool = False,
    ) -> Generation:
        import requests

        body: Dict[str, Any] = {
            "messages": messages,
            "return_spec_tokens_details": True,
            # The chat endpoint fills unset sampling fields from the model's
            # generation_config; /generate leaves these two neutral. Pinning
            # them keeps both endpoints sampling the same distribution.
            "min_p": 0.0,
            "repetition_penalty": 1.0,
        }
        if self._supports_enable_thinking:
            body["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
        for name, value in sampling_params.items():
            body[_CHAT_SAMPLING_FIELDS.get(name, name)] = value
        url = f"{self.base_url}/v1/chat/completions"
        response = requests.post(url, json=body, timeout=self.timeout_seconds)
        if (
            response.status_code == 400
            and "chat_template_kwargs" in body
            and "unexpected keyword argument 'enable_thinking'" in response.text
        ):
            # Custom tokenizers without a thinking switch reject the extra kwarg,
            # matching PromptRenderer._apply_chat_template on the /generate path.
            self._supports_enable_thinking = False
            body.pop("chat_template_kwargs")
            response = requests.post(url, json=body, timeout=self.timeout_seconds)
        response.raise_for_status()
        return Generation.from_chat_response(response.json())


#: ``/generate`` sampling parameter names that the chat endpoint spells differently.
_CHAT_SAMPLING_FIELDS = {"max_new_tokens": "max_completion_tokens"}


__all__ = ["Generation", "PromptRenderer", "SGLangClient"]
