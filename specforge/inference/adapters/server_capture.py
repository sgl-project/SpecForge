# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Server-side spec-capture rollout source (zero-copy Mooncake transport).

An external SGLang capture server runs the prefill and writes captured
features straight into Mooncake in :class:`MooncakeFeatureStore`'s key layout.
The server runs the ``specforge-sglang-capture`` plugin
(``server_capture="plugin"``: the spec rides ``sampling_params.custom_params``).
``server_capture="auto"`` reads the backend from the server's ``/server_info``
before the first capture request.
Tensors never pass through this process — the ``/generate`` response's
``meta_info["spec_capture"]`` carries only key/shape/dtype, from which
:meth:`SGLangServerCaptureAdapter.produce_refs` builds committed-ready
``SampleRef``s.

The server knows only generic artifacts (``aux`` = capture layers
concatenated, ``last_hidden`` = post-norm final hidden) plus passthrough
tensors.  The application composition root injects an algorithm-owned
:class:`ServerCaptureSchema`; this transport never resolves an algorithm name.

A task whose payload has media ``slots`` is sent as rendered text in a request
of its own. The server expands the media and writes the final ``input_ids`` and
``loss_mask`` itself.
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Tuple, Union

from specforge.inference.capture import (
    CaptureConfig,
    CaptureMismatchError,
    verify_capture_specs,
)
from specforge.runtime.contracts import SCHEMA_VERSION, FeatureSpec, PromptTask

logger = logging.getLogger(__name__)

#: The supported capture integration.
SERVER_CAPTURE_BACKENDS = ("plugin",)
_SERVER_INFO_TIMEOUT_S = 30.0
_CAPTURE_HINTS = {
    "plugin": "the specforge-sglang-capture plugin with SPECFORGE_SPEC_CAPTURE=1",
}


#: SGLang ``/generate`` field that carries each media kind.
_REQUEST_FIELD_BY_KIND = {
    "audio": "audio_data",
    "image": "image_data",
    "video": "video_data",
}


def detect_server_capture(server_info: Mapping[str, Any], *, server_url: str) -> str:
    """The capture backend a running server advertises in ``/server_info``.

    The enabled plugin marks each scheduler with ``spec_capture_backend``.
    """
    states = server_info.get("internal_states") or []
    if any(
        isinstance(state, Mapping) and state.get("spec_capture_backend") == "plugin"
        for state in states
    ):
        return "plugin"
    raise RuntimeError(
        f"{server_url} advertises no spec capture in /server_info: launch it with "
        "specforge-sglang-capture plugin and SPECFORGE_SPEC_CAPTURE=1; or set "
        "deployment.disaggregated.server_capture (or DISAGG_SERVER_CAPTURE) to "
        "plugin"
    )


def _get_server_info(url: str, timeout: float) -> Mapping[str, Any]:
    import requests

    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return response.json()


def assert_same_media_processing(
    server_urls: List[str],
    *,
    server_info_fn: Callable[[str, float], Mapping[str, Any]] = _get_server_info,
) -> None:
    """Fail unless every server samples frames and resizes media the same way.

    ``mm_process_config`` decides how many tokens an input becomes, so servers
    that differ would train one draft on two versions of the same prompt.
    """
    config_by_url = {
        url: server_info_fn(f"{url}/server_info", _SERVER_INFO_TIMEOUT_S).get(
            "mm_process_config"
        )
        or {}
        for url in server_urls
    }
    if len({json.dumps(c, sort_keys=True) for c in config_by_url.values()}) > 1:
        raise ValueError(
            "capture servers must share --mm-process-config for data.media_kinds, "
            f"got {config_by_url}"
        )


@dataclass(frozen=True)
class ServerCaptureSchema:
    """Maps a strategy's feature names onto the server's capture artifacts.

    ``aux_feature`` / ``last_hidden_feature`` name the features fed by the two
    engine artifacts (None = not wanted). ``passthrough`` is
    ``(feature_name, payload_key, trailing_shape)`` for client tensors stored
    verbatim (``trailing_shape`` is appended after ``(1, L)``).
    ``attention_mask_feature`` is synthesized all-ones (PromptTasks are unpadded).
    """

    aux_feature: Optional[str]
    last_hidden_feature: Optional[str]
    passthrough: Tuple[Tuple[str, str, Tuple[int, ...]], ...]
    attention_mask_feature: Optional[str] = None
    mtp_hidden_feature: Optional[str] = None


@dataclass(frozen=True)
class ServerCaptureFailure:
    """Per-task failure from the server transport (worker fails just this task)."""

    task_id: str
    reason: str
    retryable: bool = True


@dataclass(frozen=True)
class ServerCaptureSkipped:
    """A prompt no retry can make usable. Nothing was written for it.

    ``reason`` starts with a category and a colon; the producer counts by it.
    """

    task_id: str
    reason: str


@dataclass(frozen=True)
class MediaCaptureOptions:
    """What the server needs to align and check a prompt with media.

    ``expansion_rules`` maps each accepted media kind to its rule. The rest are
    the run's sample requirements, applied to the expanded prompt.
    """

    expansion_rules: Mapping[str, Mapping[str, Any]]
    max_length: int
    min_loss_tokens: int
    min_anchor: int
    anchor_span: int


class _SessionPost:
    """Default ``post_fn``: one keep-alive ``requests.Session`` per thread.

    ``requests.post`` opens and closes a connection for every ``/generate``.
    A ``Session`` is not documented as thread-safe and the producer drives one
    adapter from ``producer_concurrency`` threads, so each thread keeps its
    own. Transport errors still raise (no automatic resend), leaving retries
    to the lease-level policy of :meth:`SGLangServerCaptureAdapter.produce_refs`.
    """

    def __init__(self) -> None:
        self._local = threading.local()

    def _session(self):
        session = getattr(self._local, "session", None)
        if session is None:
            import requests

            session = requests.Session()
            self._local.session = session
        return session

    def __call__(self, url: str, json_body: Dict[str, Any], timeout: float):
        resp = self._session().post(url, json=json_body, timeout=timeout)
        resp.raise_for_status()
        return resp.json()


def _flatten_list_wrappers(value: Any) -> List[Any]:
    """Flatten list-only response wrappers while leaving row objects intact."""
    if not isinstance(value, list):
        return [value]
    flattened: List[Any] = []
    for item in value:
        flattened.extend(_flatten_list_wrappers(item))
    return flattened


def _capture_result_for_task(
    value: Any, *, task_id: str, expected_sample_id: str
) -> Optional[Dict[str, Any]]:
    """Select this task's capture from scalar or batch-wrapped results."""
    candidates = [item for item in _flatten_list_wrappers(value) if item is not None]
    if not candidates:
        return None
    if not all(isinstance(item, dict) for item in candidates):
        types = sorted({type(item).__name__ for item in candidates})
        raise RuntimeError(
            "spec-capture server returned non-object capture results for task "
            f"{task_id}: {types}"
        )
    if len(candidates) == 1:
        return candidates[0]
    matches = [
        item for item in candidates if str(item.get("sample_id")) == expected_sample_id
    ]
    if len(matches) != 1:
        raise RuntimeError(
            "spec-capture server returned an ambiguous batch result for task "
            f"{task_id}: expected sample_id={expected_sample_id!r}, "
            f"matches={len(matches)}, candidates={len(candidates)}"
        )
    return matches[0]


class SGLangServerCaptureAdapter:
    """RefSource over a live spec-capture SGLang server.

    Implements ``produce_refs``: the returned ``SampleRef``s point at tensors
    the SERVER already wrote to the Mooncake store, so the RolloutWorker
    commits them without any local put. The refs are verified against the
    :class:`CaptureConfig` from their FeatureSpecs alone — same loud
    extraction-boundary guarantee, no tensor fetch.

    ``store`` must be the run's :class:`MooncakeFeatureStore` (its ``store_id``
    namespaces the keys and ``adopt()`` registers each ref so a later
    ``abort()``/``gc()`` on the producer side can free server-written objects).
    ``post_fn`` is injectable for tests; the default reuses one HTTP
    connection per calling thread. ``server_info_fn(url, timeout)`` fetches
    ``/server_info`` when ``server_capture="auto"``.
    """

    def __init__(
        self,
        base_url: str,
        store,
        *,
        run_id: str,
        algorithm: str,
        schema: ServerCaptureSchema,
        request_input_adapter=None,
        timeout_s: float = 300.0,
        post_fn: Optional[Callable[..., Any]] = None,
        target_model_version: str = "unknown",
        server_capture: str = "plugin",
        server_info_fn: Optional[Callable[[str, float], Mapping[str, Any]]] = None,
        prefix_cache: bool | Literal["auto"] = False,
        prefix_auto_plan: Any = None,
        prefix_cache_verified: bool = False,
        mtp_verified: bool = False,
        target_hidden_source: Optional[str] = None,
        aux_hidden_source_verified: bool = False,
        media: Optional[MediaCaptureOptions] = None,
    ) -> None:
        if server_capture not in ("auto", *SERVER_CAPTURE_BACKENDS):
            raise ValueError(
                "server_capture must be one of "
                f"{('auto', *SERVER_CAPTURE_BACKENDS)}, got {server_capture!r}"
            )
        required_store_api = (
            "adopt",
            "discard_external_attempts",
            "store_id",
            "track_external_attempt",
        )
        missing_store_api = [
            name for name in required_store_api if not hasattr(store, name)
        ]
        if missing_store_api:
            raise TypeError(
                "SGLangServerCaptureAdapter needs a MooncakeFeatureStore-like "
                f"store; missing {missing_store_api}"
            )
        self.base_url = base_url.rstrip("/")
        self.store = store
        self.run_id = run_id
        if not isinstance(schema, ServerCaptureSchema):
            raise TypeError("schema must be an injected ServerCaptureSchema")
        if not algorithm:
            raise ValueError("algorithm must be non-empty")
        self.schema = schema
        self.strategy = algorithm
        if request_input_adapter is not None and not callable(
            getattr(request_input_adapter, "build_request_inputs", None)
        ):
            raise TypeError(
                "request_input_adapter must expose build_request_inputs(tasks)"
            )
        self.request_input_adapter = request_input_adapter
        self.timeout_s = timeout_s
        self.post_fn = post_fn or _SessionPost()
        self.target_model_version = target_model_version
        #: ``auto`` until the first request reads the server's backend.
        self.server_capture = server_capture
        self.server_info_fn = server_info_fn or _get_server_info
        self._mtp_verified = (
            bool(mtp_verified) or self.schema.mtp_hidden_feature is None
        )
        self.target_hidden_source = target_hidden_source
        self._aux_hidden_source_verified = (
            bool(aux_hidden_source_verified) or target_hidden_source is None
        )
        if media is not None and schema.mtp_hidden_feature is not None:
            raise ValueError("mtp_hidden capture does not support media prompts")
        self.media = media
        self._media_verified = media is None
        if (
            prefix_cache is not False
            and prefix_cache is not True
            and prefix_cache != "auto"
        ):
            raise ValueError(
                "prefix_cache must be False, True, or 'auto', " f"got {prefix_cache!r}"
            )
        if prefix_cache is True:
            if self.request_input_adapter is not None:
                raise ValueError(
                    "prefix_cache=True requires standard text capture without "
                    "a custom request_input_adapter"
                )
            if self.schema.mtp_hidden_feature is not None:
                raise ValueError(
                    "prefix_cache=True is incompatible with mtp_hidden capture"
                )
        elif prefix_cache == "auto":
            if (
                self.request_input_adapter is not None
                or self.schema.mtp_hidden_feature is not None
            ):
                prefix_cache = False
                prefix_auto_plan = None
            elif prefix_auto_plan is None:
                raise ValueError("prefix_cache='auto' requires prefix_auto_plan")
        self._prefix_cache_mode = prefix_cache
        self._prefix_auto_plan = prefix_auto_plan
        self._prefix_verified = prefix_cache is False or (
            prefix_cache is True and bool(prefix_cache_verified)
        )
        self._server_capture_lock = threading.Lock()
        self._prefix_namespace = (
            uuid.uuid4().hex
            if prefix_cache is True and bool(prefix_cache_verified)
            else None
        )
        self._healthy = True

    def _resolve_server_capture(self) -> str:
        with self._server_capture_lock:
            needs_backend = self.server_capture == "auto"
            needs_mtp = not self._mtp_verified
            needs_hidden_source = not self._aux_hidden_source_verified
            needs_prefix = not self._prefix_verified
            needs_media = not self._media_verified
            if (
                needs_backend
                or needs_mtp
                or needs_hidden_source
                or needs_prefix
                or needs_media
            ):
                try:
                    info = self.server_info_fn(
                        f"{self.base_url}/server_info", _SERVER_INFO_TIMEOUT_S
                    )
                except Exception as exc:
                    # Raised before any write: the lease is retried, as for a
                    # failed /generate. A later request detects again.
                    raise RuntimeError(
                        f"cannot read {self.base_url}/server_info to detect its "
                        f"spec-capture backend: {exc}"
                    ) from exc
                resolved = (
                    detect_server_capture(info, server_url=self.base_url)
                    if needs_backend
                    else self.server_capture
                )
                states = info.get("internal_states") or []
                if needs_mtp:
                    if not any(
                        isinstance(state, Mapping)
                        and state.get("spec_capture_mtp_hidden") is True
                        for state in states
                    ):
                        raise RuntimeError(
                            f"{self.base_url} does not advertise mtp_hidden capture "
                            "in /server_info; launch the capture server with "
                            "--enable-return-mtp-hidden-states and --disable-radix-cache"
                        )
                if needs_hidden_source:
                    if not any(
                        isinstance(state, Mapping)
                        and state.get("spec_capture_aux_hidden_source")
                        == self.target_hidden_source
                        for state in states
                    ):
                        raise RuntimeError(
                            f"{self.base_url} does not advertise "
                            "spec_capture_aux_hidden_source="
                            f"{self.target_hidden_source!r} in /server_info; "
                            "launch the capture server with "
                            "--return-aux-hidden-state-source to match the draft config"
                        )
                if needs_media:
                    if not states or not all(
                        isinstance(state, Mapping)
                        and state.get("spec_capture_expand_mask") is True
                        for state in states
                    ):
                        raise RuntimeError(
                            f"{self.base_url} does not advertise "
                            "spec_capture_expand_mask in /server_info; install the "
                            "current capture plugin to capture prompts with media"
                        )
                    if info.get("skip_tokenizer_init"):
                        raise RuntimeError(
                            f"{self.base_url} runs with --skip-tokenizer-init; "
                            "relaunch it without the flag to capture prompts with "
                            "media"
                        )
                if needs_prefix:
                    from specforge.inference.prefix_cache import (
                        resolve_auto_prefix_cache,
                        server_prefix_geometry,
                    )

                    if self._prefix_cache_mode is True:
                        page_size, _, _ = server_prefix_geometry(info)
                        if page_size <= 0:
                            raise RuntimeError(
                                f"{self.base_url} does not advertise prefix-cache "
                                "capacity in /server_info; launch the capture server "
                                "with SGLANG_SPEC_CAPTURE_PREFIX_CACHE_BYTES>0 on a "
                                "compatible unchunked UnifiedRadixCache target"
                            )
                        self._prefix_namespace = uuid.uuid4().hex
                    else:
                        enabled = resolve_auto_prefix_cache(
                            self.base_url, info, self._prefix_auto_plan
                        )
                        self._prefix_namespace = uuid.uuid4().hex if enabled else None
                        self._prefix_auto_plan = None
                self.server_capture = resolved
                self._mtp_verified = True
                self._aux_hidden_source_verified = True
                self._prefix_verified = True
                self._media_verified = True
                if needs_backend:
                    logger.info(
                        "%s runs spec capture via the %s",
                        self.base_url,
                        self.server_capture,
                    )
            return self.server_capture

    # -- request construction -------------------------------------------------
    def _sample_id(self, task: PromptTask) -> str:
        return f"{self.run_id}:{task.task_id}"

    def _request_inputs(self, tasks: List[PromptTask]) -> Dict[str, Any]:
        """Build only model-input fields, keeping transport keys runtime-owned."""

        if self.request_input_adapter is None:
            return {"input_ids": [list(task.payload["input_ids"]) for task in tasks]}
        request_inputs = self.request_input_adapter.build_request_inputs(tasks)
        if not isinstance(request_inputs, Mapping):
            raise TypeError(
                "ServerInputAdapter.build_request_inputs must return a mapping"
            )
        reserved = {"extra_key", "sampling_params", "spec_capture"}
        conflicts = sorted(reserved & set(request_inputs))
        if conflicts:
            raise ValueError(
                "ServerInputAdapter cannot set runtime-owned request fields: "
                f"{conflicts}"
            )
        if not request_inputs:
            raise ValueError(
                "ServerInputAdapter.build_request_inputs returned no model inputs"
            )
        return dict(request_inputs)

    def _server_sizes_sample(self, task: PromptTask) -> bool:
        """Whether only the server knows this sample's length and loss mask."""
        return bool(task.payload.get("slots"))

    def _capture_identity(self, task: PromptTask) -> Dict[str, Any]:
        """The capture fields that do not depend on how the prompt is sent."""
        features: Dict[str, str] = {}
        if self.schema.aux_feature is not None:
            features["aux"] = self.schema.aux_feature
        if self.schema.last_hidden_feature is not None:
            features["last_hidden"] = self.schema.last_hidden_feature
        if self.schema.mtp_hidden_feature is not None:
            features["mtp_hidden"] = self.schema.mtp_hidden_feature
        # A task id is unique within a run, and retries happen only before
        # its ref is committed.  Keep the generation stable so a response
        # lost after the server write cannot strand gN when the retry writes
        # gN+1.  The server plugin replaces these deterministic keys on a
        # retry (``replace``), bounding the attempt to one namespace.
        return {
            "store_id": self.store.store_id,
            "sample_id": self._sample_id(task),
            "gen": 1,
            "replace": int(task.attempt) > 0,
            "features": features,
        }

    def _spec_capture_payload(self, task: PromptTask) -> Dict[str, Any]:
        capture_payload = self._capture_identity(task)
        if self._server_sizes_sample(task):
            return {**capture_payload, "expand_mask": self._expand_mask(task)}
        input_ids = list(task.payload["input_ids"])
        length = len(input_ids)
        passthrough: List[Dict[str, Any]] = []
        for feature_name, payload_key, trailing in self.schema.passthrough:
            if payload_key == "input_ids":
                data = input_ids
            else:
                if payload_key not in task.payload:
                    raise ValueError(
                        f"task {task.task_id}: required capture payload "
                        f"{payload_key!r} is missing"
                    )
                data = list(task.payload[payload_key])
            if len(data) != length:
                raise ValueError(
                    f"task {task.task_id}: payload {payload_key!r} length "
                    f"{len(data)} != input_ids length {length}"
                )
            passthrough.append(
                {
                    "name": feature_name,
                    "data": data,
                    "shape": [1, length, *trailing],
                    "dtype": "int64",
                }
            )
        if self.schema.attention_mask_feature is not None:
            passthrough.append(
                {
                    "name": self.schema.attention_mask_feature,
                    "data": [1] * length,
                    "shape": [1, length],
                    "dtype": "int64",
                }
            )
        return {**capture_payload, "passthrough": passthrough}

    def _expand_mask(self, task: PromptTask) -> Dict[str, Any]:
        """The unexpanded prompt, and how the server may expand its media."""
        media = self.media
        if media is None:
            raise ValueError(
                f"task {task.task_id} has media, but this adapter was built without "
                "MediaCaptureOptions"
            )
        return {
            "unexpanded_input_ids": list(task.payload["input_ids"]),
            "unexpanded_loss_mask": list(task.payload["loss_mask"]),
            "slots": [
                {
                    "kind": slot["kind"],
                    "span": list(slot["span"]),
                    "rule": media.expansion_rules[slot["kind"]],
                }
                for slot in task.payload["slots"]
            ],
            **self._sample_requirements(media),
        }

    def _sample_requirements(self, media: MediaCaptureOptions) -> Dict[str, Any]:
        """What the server checks and names once it knows the sample's length."""
        features = {}
        for feature_name, payload_key, trailing in self.schema.passthrough:
            if payload_key not in ("input_ids", "loss_mask") or trailing:
                raise ValueError(
                    f"feature {feature_name!r} cannot be expanded to a prompt with "
                    "media"
                )
            features[payload_key] = feature_name
        if self.schema.attention_mask_feature is not None:
            features["attention_mask"] = self.schema.attention_mask_feature
        return {
            "max_length": media.max_length,
            "min_loss_tokens": media.min_loss_tokens,
            "min_anchor": media.min_anchor,
            "anchor_span": media.anchor_span,
            "features": features,
        }

    # -- ref construction ------------------------------------------------------
    def _ref_from_result(
        self, task: PromptTask, result: Dict[str, Any], capture: CaptureConfig
    ):
        from specforge.runtime.contracts import SampleRef

        sample_id = str(result["sample_id"])
        gen = int(result["gen"])
        feats: Dict[str, Dict[str, Any]] = result["features"]
        specs: Dict[str, FeatureSpec] = {}
        nbytes = 0
        for name, meta in feats.items():
            shape = tuple(int(d) for d in meta["shape"])
            dtype = str(meta["dtype"])
            extra: Dict[str, Any] = {}
            if name == self.schema.last_hidden_feature:
                extra["target_repr"] = capture.target_repr
                if capture.vocab_map_version:
                    extra["target_meta"] = {
                        "vocab_map_version": capture.vocab_map_version
                    }
            specs[name] = FeatureSpec(name=name, shape=shape, dtype=dtype, **extra)
            nbytes += _spec_nbytes(shape, dtype)
        if self._server_sizes_sample(task):
            num_tokens = int(result["num_tokens"])
            valid_anchor_count = int(result["valid_anchor_count"])
        else:
            num_tokens = int(task.metadata.get("num_tokens", 0)) or len(
                task.payload["input_ids"]
            )
            loss_mask = task.payload.get("loss_mask", [])
            valid_anchor_count = sum(
                left > 0.5 and right > 0.5
                for left, right in zip(loss_mask, loss_mask[1:])
            )
        ref = SampleRef(
            sample_id=sample_id,
            run_id=self.run_id,
            source_task_id=task.task_id,
            feature_store_uri=f"mooncake://{result['store_id']}/{sample_id}",
            feature_keys={n: f"{sample_id}/{n}" for n in specs},
            feature_specs=specs,
            strategy=self.strategy,
            schema_version=SCHEMA_VERSION,
            target_model_version=self.target_model_version,
            tokenizer_version=str(task.metadata.get("tokenizer_version", "unknown")),
            num_tokens=num_tokens,
            estimated_bytes=nbytes,
            metadata={
                "run_id": self.run_id,
                "source_task_id": task.task_id,
                "strategy": self.strategy,
                "target_repr": capture.target_repr,
                "vocab_map_version": capture.vocab_map_version,
                "transport": "sglang_server_capture",
                "server": self.base_url,  # which server captured it (provenance)
                "generation": gen,  # the zero-copy get() locator
                "valid_anchor_count": valid_anchor_count,
            },
        )
        if "arena" in result:
            # Arena objects stay on the capture server; currently only online
            # NVLink capture uses the arena.
            from specforge.runtime.data_plane.mooncake_arena import REF_METADATA_KEY

            ref.metadata[REF_METADATA_KEY] = {
                "session": str(result["arena"]["session"]),
                "control": str(result["arena"]["control"]),
                "addresses": {
                    name: int(meta["address"]) for name, meta in feats.items()
                },
            }
        return ref

    # -- the RefSource entry point ----------------------------------------------
    def _post_capture(self, body, count):
        rows = _flatten_list_wrappers(
            self.post_fn(
                f"{self.base_url}/generate", json_body=body, timeout=self.timeout_s
            )
        )
        if len(rows) != count:
            raise RuntimeError(
                f"spec-capture server returned {len(rows)} rows for {count} tasks"
            )
        return rows

    @staticmethod
    def _capture_sampling_params(payload):
        # custom_params values are JSON scalars: one encoded spec per request.
        return {
            "temperature": 0.0,
            "max_new_tokens": 0,
            "custom_params": {
                "spec_capture": json.dumps(payload, separators=(",", ":"))
            },
        }

    def _retry_prefix_misses(self, tasks, body, payloads, rows):
        misses = []
        for i, (task, payload, row) in enumerate(
            zip(tasks, payloads, rows, strict=True)
        ):
            if not payload.get("reuse_prefix") or not isinstance(row, dict):
                continue
            result = _capture_result_for_task(
                (row.get("meta_info") or {}).get("spec_capture"),
                task_id=task.task_id,
                expected_sample_id=payload["sample_id"],
            )
            if result and result.get("error_code") == "prefix_cache_miss":
                if str(result.get("sample_id")) != payload["sample_id"]:
                    raise RuntimeError(
                        f"prefix cache miss returned for the wrong task: {task.task_id}"
                    )
                misses.append(i)
        if misses:
            retry_body = {
                "input_ids": [body["input_ids"][i] for i in misses],
                "extra_key": [uuid.uuid4().hex for _ in misses],
                "sampling_params": [
                    self._capture_sampling_params(dict(payloads[i], reuse_prefix=False))
                    for i in misses
                ],
            }
            for i, row in zip(
                misses, self._post_capture(retry_body, len(misses)), strict=True
            ):
                rows[i] = row

    def _capture_text(
        self, tasks: List[PromptTask], capture_payloads: List[Dict[str, Any]]
    ) -> List[Any]:
        """Send token-id prompts as one batch; return one response row per task."""
        body = self._request_inputs(tasks)
        # A fresh cache namespace forces a full prefill on every attempt while
        # leaving SGLang free to use the radix data structure required by hybrid
        # targets. Retries need a new key because the prior attempt may have
        # populated its namespace before the response was lost.
        body["extra_key"] = [uuid.uuid4().hex for _ in tasks]
        if self._prefix_namespace and self.request_input_adapter is None:
            for i, (task, payload) in enumerate(
                zip(tasks, capture_payloads, strict=True)
            ):
                if not task.attempt:
                    body["extra_key"][i] = self._prefix_namespace
                    payload["reuse_prefix"] = True
        body["sampling_params"] = [
            self._capture_sampling_params(payload) for payload in capture_payloads
        ]
        rows = self._post_capture(body, len(tasks))
        if self._prefix_namespace is not None:
            self._retry_prefix_misses(tasks, body, capture_payloads, rows)
        return rows

    def _capture_media(
        self, task: PromptTask, capture_payload: Dict[str, Any]
    ) -> Union[Any, ServerCaptureFailure, ServerCaptureSkipped]:
        """Send one prompt with media; return its response row.

        SGLang loads media and checks the context length before the capture
        plugin runs, and fails the whole request if either goes wrong. A batch
        would lose valid prompts along with a bad one.
        """
        body: Dict[str, Any] = {
            "text": task.payload["text"],
            "extra_key": uuid.uuid4().hex,
            "sampling_params": self._capture_sampling_params(capture_payload),
        }
        for slot in task.payload["slots"]:
            field = _REQUEST_FIELD_BY_KIND[slot["kind"]]
            body.setdefault(field, []).append(slot["ref"])
        return self._capture_one(task, lambda: self._post_capture(body, 1)[0])

    def _capture_one(
        self, task: PromptTask, send: Callable[[], Any]
    ) -> Union[Any, ServerCaptureFailure, ServerCaptureSkipped]:
        """Return ``send()``, or what its HTTP error means for this prompt alone."""
        try:
            return send()
        except Exception as exc:
            response = getattr(exc, "response", None)
            if response is None:
                # The server is unreachable, so this is not about one prompt.
                raise
            reason = f"HTTP {response.status_code}: {response.text[:500]}"
            if response.status_code == 400:
                # Unreadable media, or a prompt that expands past the context.
                return ServerCaptureSkipped(
                    task_id=task.task_id, reason=f"rejected by the server: {reason}"
                )
            return ServerCaptureFailure(
                task_id=task.task_id, reason=f"server_capture: {reason}"
            )

    def _capture_rows(
        self, tasks: List[PromptTask], capture_payloads: List[Dict[str, Any]]
    ) -> List[Union[Any, ServerCaptureFailure, ServerCaptureSkipped]]:
        media = [i for i, task in enumerate(tasks) if task.payload.get("slots")]
        if not media:
            return self._capture_text(tasks, capture_payloads)
        text = [i for i, task in enumerate(tasks) if not task.payload.get("slots")]
        rows: List[Any] = [None] * len(tasks)
        with ThreadPoolExecutor(max_workers=len(media) + 1) as executor:
            media_rows = [
                executor.submit(self._capture_media, tasks[i], capture_payloads[i])
                for i in media
            ]
            if text:
                text_rows = self._capture_text(
                    [tasks[i] for i in text], [capture_payloads[i] for i in text]
                )
                for i, row in zip(text, text_rows, strict=True):
                    rows[i] = row
            for i, future in zip(media, media_rows, strict=True):
                rows[i] = future.result()
        return rows

    def produce_refs(
        self, tasks: List[PromptTask], *, capture: CaptureConfig
    ) -> List[
        Union["SampleRef", ServerCaptureFailure, ServerCaptureSkipped]  # noqa: F821
    ]:
        """Capture ``tasks`` -> one committed-ready ref per task.

        Order-aligned with ``tasks``; a per-task server error becomes a
        :class:`ServerCaptureFailure` (the worker fails just that lease), and a
        sample the run cannot use a :class:`ServerCaptureSkipped`. A task that
        preparation already marked with a ``skip_reason`` is not sent. Any
        transport-level error raises — the worker fails the whole lease batch
        as retryable.
        """
        usable = [task for task in tasks if "skip_reason" not in task.payload]
        if len(usable) < len(tasks):
            results = iter(self.produce_refs(usable, capture=capture) if usable else ())
            return [
                (
                    ServerCaptureSkipped(task.task_id, task.payload["skip_reason"])
                    if "skip_reason" in task.payload
                    else next(results)
                )
                for task in tasks
            ]
        server_capture = self._resolve_server_capture()
        capture_payloads = [self._spec_capture_payload(t) for t in tasks]
        for payload in capture_payloads:
            feature_names = list(payload["features"].values())
            requirements = payload.get("expand_mask") or payload.get("reply_mask")
            if requirements:
                feature_names.extend(requirements["features"].values())
            else:
                feature_names.extend(item["name"] for item in payload["passthrough"])
            self.store.track_external_attempt(
                payload["sample_id"],
                generation=int(payload["gen"]),
                feature_names=feature_names,
                server_url=self.base_url,
            )
        rows = self._capture_rows(tasks, capture_payloads)
        capture_hint = _CAPTURE_HINTS[server_capture]
        out: List[Union[Any, ServerCaptureFailure, ServerCaptureSkipped]] = []
        successful_refs = []
        for task, row in zip(tasks, rows):
            if isinstance(row, (ServerCaptureFailure, ServerCaptureSkipped)):
                out.append(row)
                continue
            if not isinstance(row, dict):
                raise RuntimeError(
                    "spec-capture server returned a non-object row for task "
                    f"{task.task_id}: {type(row).__name__}"
                )
            meta = row.get("meta_info") or {}
            # meta_info["spec_capture"] is the per-request result dict (or an
            # {"error": ...} marker) from the server's dedicated output field.
            result = _capture_result_for_task(
                meta.get("spec_capture"),
                task_id=task.task_id,
                expected_sample_id=self._sample_id(task),
            )
            if not result:
                out.append(
                    ServerCaptureFailure(
                        task_id=task.task_id,
                        reason=(
                            "server_capture: response carries no spec_capture "
                            f"result — is the server running {capture_hint}?"
                        ),
                        retryable=False,
                    )
                )
                continue
            if result.get("error"):
                out.append(
                    ServerCaptureFailure(
                        task_id=task.task_id,
                        reason=f"server_capture:{result['error']}",
                        retryable=bool(result.get("retryable", True)),
                    )
                )
                continue
            if result.get("skipped"):
                out.append(
                    ServerCaptureSkipped(
                        task_id=task.task_id, reason=str(result["skipped"])
                    )
                )
                continue
            expected_identity = {
                "sample_id": self._sample_id(task),
                "store_id": str(self.store.store_id),
                "gen": 1,
            }
            actual_identity = {
                "sample_id": str(result.get("sample_id")),
                "store_id": str(result.get("store_id")),
                "gen": int(result.get("gen", -1)),
            }
            if actual_identity != expected_identity:
                raise RuntimeError(
                    "spec-capture server returned the wrong object identity for "
                    f"task {task.task_id}: {actual_identity} != "
                    f"{expected_identity}"
                )
            ref = self._ref_from_result(task, result, capture)
            # A capture shorter than the prompt is corrupt: it means cache
            # isolation or another full-prefill invariant failed despite the
            # request's fresh namespace.
            expected_len = (
                ref.num_tokens
                if self._server_sizes_sample(task)
                else len(task.payload["input_ids"])
            )
            short = {
                name: spec.shape
                for name, spec in ref.feature_specs.items()
                if len(spec.shape) >= 2 and spec.shape[1] != expected_len
            }
            if short:
                self.store.adopt(ref)
                self.store.abort(ref.sample_id, reason="seq-len-mismatch")
                out.append(
                    ServerCaptureFailure(
                        task_id=task.task_id,
                        reason=(
                            f"server_capture: captured seq len != prompt len "
                            f"{expected_len} for {short}; the capture request "
                            "did not execute a complete prefill"
                        ),
                        retryable=False,
                    )
                )
                continue
            try:
                recorded_aux_layer_ids = result.get("aux_layer_ids")
                if (
                    capture.aux_hidden_state_layer_ids
                    and recorded_aux_layer_ids is None
                ):
                    raise CaptureMismatchError(
                        f"[{ref.sample_id}] capture omitted aux-layer ids; "
                        "cannot verify requested layers "
                        f"{capture.aux_hidden_state_layer_ids}"
                    )
                verify_capture_specs(
                    ref.feature_specs,
                    capture,
                    sample_id=ref.sample_id,
                    recorded_aux_layer_ids=(
                        tuple(recorded_aux_layer_ids)
                        if recorded_aux_layer_ids is not None
                        else None
                    ),
                    recorded_hidden_source=result.get("aux_hidden_source"),
                    aux_feature_name=self.schema.aux_feature or "hidden_state",
                    target_feature_name=self.schema.last_hidden_feature or "target",
                    mtp_feature_name=self.schema.mtp_hidden_feature,
                )
            except CaptureMismatchError as exc:
                # Loud boundary failure; free the server-written keys so a
                # mismatched sample is never consumable.
                self.store.adopt(ref)
                self.store.abort(ref.sample_id, reason=f"contract:{exc}")
                out.append(
                    ServerCaptureFailure(
                        task_id=task.task_id, reason=str(exc), retryable=False
                    )
                )
                continue
            # Do not transfer a successful row out of provisional ownership
            # until every row in the response has passed structural and
            # identity validation.  A later malformed row raises for the whole
            # lease batch; adopting this prefix now would make it invisible to
            # terminal provisional cleanup even though no refs are returned.
            successful_refs.append(ref)
            out.append(ref)
        for ref in successful_refs:
            self.store.adopt(ref)
        return out

    def health(self) -> Dict[str, Any]:
        return {
            "healthy": self._healthy,
            "backend": "sglang_server_capture",
            "base_url": self.base_url,
            "strategy": self.strategy,
        }


_DTYPE_BYTES = {
    "float64": 8,
    "int64": 8,
    "float32": 4,
    "int32": 4,
    "float16": 2,
    "bfloat16": 2,
    "int16": 2,
    "int8": 1,
    "uint8": 1,
    "bool": 1,
}


def _spec_nbytes(shape: Tuple[int, ...], dtype: str) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n * _DTYPE_BYTES.get(dtype, 2)


__all__ = [
    "SERVER_CAPTURE_BACKENDS",
    "MediaCaptureOptions",
    "ServerCaptureSchema",
    "ServerCaptureFailure",
    "ServerCaptureSkipped",
    "SGLangServerCaptureAdapter",
    "assert_same_media_processing",
    "detect_server_capture",
]
