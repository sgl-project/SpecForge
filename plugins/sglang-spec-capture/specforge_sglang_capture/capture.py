# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Server-side spec capture on SGLang's forward-observer extension points.

A capture request carries its spec as a JSON string in
``sampling_params.custom_params["spec_capture"]``::

    {"store_id", "sample_id", "gen", "replace",
     "features": {"aux": <name>, "last_hidden": <name>},
     "passthrough": [{"name", "data", "shape", "dtype"}]}

A request with media sends ``expand_mask`` instead of ``passthrough``, because
only SGLang knows the expanded prompt. ``expansion.py`` defines its fields.

Per scheduler process, on the attention-TP writer rank:

1. ``CaptureObserver`` (an SGLang ``ForwardObserver``) picks the prefill rows of
   capture requests out of the forward's hidden states: the aux-layer
   concatenation in ``hidden_states`` and the unscaled post-norm
   ``last_hidden_states``.
2. ``CaptureDeviceOutput.copy_to_host`` copies them to pinned host memory with
   the generation result, or keeps device tensors for device publication (RDMA,
   or the NVLink arena under ``MOONCAKE_PROTOCOL=nvlink`` or ``nvlink_intra``).
3. ``CaptureHostOutput.consume`` publishes single-forward prefills directly and
   assembles contiguous chunked-prefill slices per request until the full prompt
   is captured, then passes each finished request's completion to
   ``Scheduler.defer_response``.
4. SGLang holds the request until ``CaptureCompletion`` is ready, then reads
   its result on the scheduler thread before streaming. The streamer subclass
   returns the result in ``meta_info["spec_capture"]``.

The module imports SGLang lazily so its logic is testable without a server.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import weakref
from collections import deque
from concurrent.futures import Future
from concurrent.futures import wait as wait_futures
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Deque,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
)

import torch

if TYPE_CHECKING:
    from specforge_sglang_capture.prefix_cache import HiddenPrefixCache

from specforge_sglang_capture.expansion import (
    ExpandMaskError,
    IneligibleSampleError,
    expand_prompt,
)
from specforge_sglang_capture.sink import (
    ARTIFACT_AUX,
    ARTIFACT_LAST_HIDDEN,
    ARTIFACT_MTP_HIDDEN,
    Sample,
    SpecCaptureSink,
    arena_bytes,
    gpu_put_enabled,
    nvlink_enabled,
)

logger = logging.getLogger(__name__)

#: ``custom_params`` key of the request spec and ``meta_info`` key of the result.
SPEC_CAPTURE_KEY = "spec_capture"
#: Bound on scheduler batches whose rows the sink still holds.
MAX_PENDING_BATCHES_ENV = "SGLANG_SPEC_CAPTURE_MAX_PENDING_BATCHES"
PREFIX_CACHE_BYTES_ENV = "SGLANG_SPEC_CAPTURE_PREFIX_CACHE_BYTES"
PREFIX_CACHE_MISS = "capture prefix hidden states are unavailable"

_UNPARSED = object()
_ARTIFACT_ATTRS = (
    ("aux", ARTIFACT_AUX),
    ("last_hidden", ARTIFACT_LAST_HIDDEN),
    ("mtp_hidden", ARTIFACT_MTP_HIDDEN),
)


def _is_aborted(req) -> bool:
    reason = getattr(req, "finished_reason", None)
    return reason is not None and type(reason).__name__ == "FINISH_ABORT"


@dataclasses.dataclass(frozen=True)
class CaptureItem:
    """One capture request's rows in a forward's hidden states."""

    rid: str
    spec: Dict[str, Any]
    start: int
    length: int
    error: Optional[str] = None
    prefix_len: int = 0
    prompt_len: Optional[int] = None

    def __post_init__(self) -> None:
        if self.prompt_len is None:
            object.__setattr__(self, "prompt_len", self.length)


@dataclasses.dataclass
class _PartialCapture:
    """In-flight chunked-prefill buffers assembled across extend forwards."""

    written: int = 0
    aux: Optional[torch.Tensor] = None
    last_hidden: Optional[torch.Tensor] = None
    mtp_hidden: Optional[torch.Tensor] = None
    spec: Optional[Dict[str, Any]] = None
    result: Optional[Dict[str, Any]] = None
    finalizer: Optional[weakref.finalize] = None

    def clear_buffers(self) -> None:
        self.aux = None
        self.last_hidden = None
        self.mtp_hidden = None

    def close(self) -> None:
        self.clear_buffers()
        if self.finalizer is not None:
            self.finalizer.detach()
            self.finalizer = None


def request_spec(req) -> Optional[Dict[str, Any]]:
    """Return the capture spec a request carries (parsed once), or ``None``."""
    spec = getattr(req, "_spec_capture_spec", _UNPARSED)
    if spec is not _UNPARSED:
        return spec
    params = getattr(req.sampling_params, "custom_params", None)
    raw = params.get(SPEC_CAPTURE_KEY) if isinstance(params, dict) else None
    if raw is None:
        spec = None
    else:
        try:
            spec = json.loads(raw) if isinstance(raw, str) else raw
            if not isinstance(spec, dict):
                raise ValueError(f"expected a JSON object, got {type(spec).__name__}")
        except ValueError as exc:
            spec = {"_parse_error": f"invalid spec_capture: {exc}"}
    req._spec_capture_spec = spec
    return spec


def error_result(spec: Dict[str, Any], error: str) -> Dict[str, Any]:
    result = {"sample_id": str(spec.get("sample_id")), "error": error}
    if error == PREFIX_CACHE_MISS:
        result["error_code"] = "prefix_cache_miss"
    return result


def resolve_expand_mask(req, spec: Dict[str, Any]) -> Dict[str, Any]:
    """Return ``spec`` with the expanded prompt's ``passthrough`` and ``prompt_counts``.

    Reads the request, so it must run on the scheduler thread before SGLang
    releases ``multimodal_inputs``.
    """
    if "expand_mask" not in spec:
        return spec
    if spec.get("passthrough"):
        raise ExpandMaskError("send either passthrough or expand_mask, not both")
    if ARTIFACT_MTP_HIDDEN in (spec.get("features") or {}):
        raise ExpandMaskError("mtp_hidden capture does not support media prompts")
    if req.multimodal_inputs is None or not req.multimodal_inputs.mm_items:
        raise ExpandMaskError("SGLang processed no media for this request")
    # origin_input_ids holds cache hashes in place of media tokens
    expanded_input_ids = req.origin_input_ids_unpadded
    if len(expanded_input_ids) != len(req.origin_input_ids):
        raise ExpandMaskError(
            f"SGLang prefilled {len(req.origin_input_ids)} tokens but kept "
            f"{len(expanded_input_ids)} vocabulary IDs; this model is not supported"
        )
    passthrough, prompt_counts = expand_prompt(
        spec["expand_mask"],
        expanded_input_ids=expanded_input_ids,
        mm_items=req.multimodal_inputs.mm_items,
    )
    resolved = {k: v for k, v in spec.items() if k != "expand_mask"}
    resolved["passthrough"] = passthrough
    resolved["prompt_counts"] = prompt_counts
    return resolved


def _resolve_capture_spec(
    req, spec: Dict[str, Any]
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Resolve ``expand_mask`` if present; return ``(spec, failure_result)``."""
    try:
        return resolve_expand_mask(req, spec), None
    except ExpandMaskError as exc:
        return None, {
            **error_result(spec, f"expand_mask: {exc}"),
            "retryable": False,
        }
    except IneligibleSampleError as exc:
        return None, {
            "sample_id": str(spec.get("sample_id")),
            "skipped": str(exc),
        }


def prefix_cache_bytes_from_env() -> int:
    value = int(os.environ.get(PREFIX_CACHE_BYTES_ENV, "0"))
    if value < 0:
        raise ValueError(f"{PREFIX_CACHE_BYTES_ENV} must be nonnegative")
    return value


def prefix_eligible(req, spec):
    features = spec.get("features") or {}
    return (
        spec.get("reuse_prefix") is True
        and ARTIFACT_AUX in features
        and ARTIFACT_MTP_HIDDEN not in features
        and req.extra_key
        and req.sampling_params.max_new_tokens == 0
        and req.input_embeds is None
        and req.multimodal_inputs is None
        and req.lora_id is None
        and req.positional_embed_overrides is None
        and req.session is None
    )


def collect_capture_items(
    reqs: Sequence[Any],
    extend_lens: Sequence[int],
    prefix_lens: Sequence[int],
) -> Tuple[List[CaptureItem], int]:
    """Locate capture requests' rows; return the items and the total row count.

    A capture may complete in one full prefill or across multiple contiguous
    chunks starting at prefix_len == 0. Unchunked text captures can also
    reconstruct a prefix from the hidden-state cache.
    """
    items: List[CaptureItem] = []
    offset = 0
    for req, length, prefix_len in zip(reqs, extend_lens, prefix_lens, strict=True):
        spec = request_spec(req)
        if spec is not None:
            error = spec.get("_parse_error")
            prompt_len = len(req.origin_input_ids)
            if error is None and (prefix_len < 0 or length <= 0):
                error = (
                    f"invalid prefill chunk range: prefix_len={prefix_len}, "
                    f"length={length} for {prompt_len} prompt tokens"
                )
            elif error is None and prefix_len + length > prompt_len:
                error = (
                    f"prefill chunk [{prefix_len}:{prefix_len + length}] exceeds "
                    f"{prompt_len} prompt tokens"
                )
            items.append(
                CaptureItem(
                    req.rid,
                    spec,
                    offset,
                    length,
                    error,
                    prefix_len=prefix_len,
                    prompt_len=prompt_len,
                )
            )
        offset += length
    return items, offset


def _missing_artifacts(spec: Dict[str, Any], available: Dict[str, bool]) -> List[str]:
    features = spec.get("features") or {}
    return [artifact for artifact in features if not available.get(artifact, False)]


class CaptureObserver:
    """ForwardObserver selecting capture requests' rows of each prefill."""

    def __init__(self, runtime: CaptureRuntime) -> None:
        self.runtime = runtime

    def after_forward(self, batch, forward_batch, logits_output, *, can_run_graph):
        cache = self.runtime.prefix_cache
        if not forward_batch.forward_mode.is_extend() or (
            not self.runtime.is_writer and cache is None
        ):
            return None
        items, num_rows = collect_capture_items(
            batch.reqs,
            forward_batch.extend_seq_lens_cpu,
            forward_batch.extend_prefix_lens_cpu,
        )
        if not items:
            return None

        aux = logits_output.hidden_states
        last_hidden = logits_output.last_hidden_states
        mtp_hidden = getattr(logits_output, "mtp_hidden_states", None)
        batch_error = None
        if logits_output.hidden_states_token_indices is not None:
            batch_error = "the forward kept a subset of hidden-state rows"
        else:
            for tensor in (aux, last_hidden, mtp_hidden):
                if tensor is not None and tensor.shape[0] != num_rows:
                    batch_error = (
                        f"the forward captured {tensor.shape[0]} hidden-state "
                        f"rows for {num_rows} tokens"
                    )
        available = {
            ARTIFACT_AUX: aux is not None,
            ARTIFACT_LAST_HIDDEN: last_hidden is not None,
            ARTIFACT_MTP_HIDDEN: mtp_hidden is not None,
        }
        checked = []
        for item in items:
            if item.error is None:
                state = getattr(forward_batch, "_specopd_tree_state", None) or {}
                applied = state.get("applied", {})
                digests = getattr(forward_batch, "_specopd_tree_digests", {})
                if "specopd_tree" in item.spec and not applied.get(item.rid):
                    item = dataclasses.replace(
                        item, error="SpecOPD tree attention was not applied"
                    )
                elif "specopd_tree" in item.spec and (
                    applied[item.rid] != digests.get(item.rid)
                ):
                    item = dataclasses.replace(
                        item, error="SpecOPD tree identity mismatch"
                    )
                elif batch_error is not None:
                    item = dataclasses.replace(item, error=batch_error)
                elif missing := _missing_artifacts(item.spec, available):
                    item = dataclasses.replace(
                        item,
                        error=(
                            f"the server did not capture {missing}; launch with "
                            "--enable-return-aux-hidden-states and "
                            "--return-hidden-states-mode full; mtp_hidden additionally "
                            "requires --enable-return-mtp-hidden-states and "
                            "--disable-radix-cache"
                        ),
                    )
            if item.error is None and "specopd_tree" in item.spec:
                item.spec["_specopd_tree_applied"] = applied[item.rid]
            checked.append(item)
        if cache is not None and aux is not None:
            req_by_id = {req.rid: req for req in batch.reqs}
            for item in checked:
                req = req_by_id[item.rid]
                if item.error is None and prefix_eligible(req, item.spec):
                    features = item.spec.get("features") or {}
                    wants_last = ARTIFACT_LAST_HIDDEN in features
                    if wants_last and last_hidden is None:
                        continue
                    span = slice(item.start, item.start + item.length)
                    wanted = (
                        (ARTIFACT_AUX, ARTIFACT_LAST_HIDDEN)
                        if wants_last
                        else (ARTIFACT_AUX,)
                    )
                    staged = (
                        (aux[span], last_hidden[span]) if wants_last else (aux[span],)
                    )
                    cache.stage(
                        req,
                        item.prefix_len,
                        item.prefix_len + item.length,
                        staged,
                        artifacts=wanted,
                        copy=can_run_graph,
                    )
        if not self.runtime.is_writer:
            return None
        has_mtp_request = any(
            item.error is None
            and ARTIFACT_MTP_HIDDEN in (item.spec.get("features") or {})
            for item in checked
        )
        effective_mtp = mtp_hidden if has_mtp_request else None
        if cache is not None and any(
            item.prefix_len and item.error is None and item.spec.get("reuse_prefix")
            for item in checked
        ):
            return self._restore_prefixes(
                batch.reqs,
                checked,
                aux,
                last_hidden,
                effective_mtp,
                copy=can_run_graph,
            )
        return CaptureDeviceOutput.from_rows(
            self.runtime,
            checked,
            aux,
            last_hidden,
            effective_mtp,
            copy=can_run_graph,
        )

    def _restore_prefixes(
        self, reqs, items, aux, last_hidden, mtp_hidden=None, *, copy
    ):
        cache = self.runtime.prefix_cache
        req_by_id = {req.rid: req for req in reqs}
        can_restore = cache is not None and aux is not None
        need_last = last_hidden is not None and any(
            ARTIFACT_LAST_HIDDEN in (it.spec.get("features") or {})
            for it in items
            if it.error is None
        )
        need_mtp = mtp_hidden is not None
        aux_parts = []
        last_parts = []
        mtp_parts = []
        rebased = []
        hits = False
        cursor = 0
        for i, item in enumerate(items):
            if item.error is not None:
                rebased.append(item)
                continue
            features = item.spec.get("features") or {}
            wants_last = ARTIFACT_LAST_HIDDEN in features
            wanted = (
                (ARTIFACT_AUX, ARTIFACT_LAST_HIDDEN) if wants_last else (ARTIFACT_AUX,)
            )
            restore = item.prefix_len and item.spec.get("reuse_prefix") is True
            if restore:
                prefix = (
                    cache.read(req_by_id[item.rid], item.prefix_len, artifacts=wanted)
                    if can_restore and (not wants_last or last_hidden is not None)
                    else None
                )
                if prefix is None:
                    item = dataclasses.replace(item, error=PREFIX_CACHE_MISS)
                    items[i] = item
                    rebased.append(item)
                    continue
                aux_parts.append(prefix[ARTIFACT_AUX])
                if need_last:
                    last_parts.append(
                        prefix[ARTIFACT_LAST_HIDDEN]
                        if ARTIFACT_LAST_HIDDEN in prefix
                        else last_hidden.new_empty(
                            (item.prefix_len, last_hidden.shape[1])
                        )
                    )
                if need_mtp:
                    mtp_parts.append(
                        mtp_hidden.new_empty((item.prefix_len, mtp_hidden.shape[1]))
                    )
                hits = True
            if can_restore:
                span = slice(item.start, item.start + item.length)
                aux_parts.append(aux[span])
                if need_last:
                    last_parts.append(last_hidden[span])
                if need_mtp:
                    mtp_parts.append(mtp_hidden[span])
            if restore:
                item = dataclasses.replace(
                    item, prefix_len=0, length=item.prefix_len + item.length
                )
            rebased.append(dataclasses.replace(item, start=cursor))
            cursor += item.length
        if not hits:
            return CaptureDeviceOutput.from_rows(
                self.runtime, items, aux, last_hidden, mtp_hidden, copy=copy
            )

        keep_last = need_last and any(
            ARTIFACT_LAST_HIDDEN in (it.spec.get("features") or {})
            for it in rebased
            if it.error is None
        )
        # The concatenations allocate fresh storage, including for graph outputs.
        return CaptureDeviceOutput(
            self.runtime,
            rebased,
            torch.cat(aux_parts),
            torch.cat(last_parts) if keep_last else None,
            torch.cat(mtp_parts) if need_mtp else None,
        )


def _select_rows(
    items: List[CaptureItem],
    tensors: Sequence[Optional[torch.Tensor]],
    *,
    copy: bool,
) -> Tuple[List[CaptureItem], List[Optional[torch.Tensor]]]:
    """Keep only the rows of capturable items, re-based onto the kept rows.

    ``copy`` forces new storage, since graph outputs are overwritten by later
    replays; gathering already allocates it.
    """
    spans = [(item.start, item.length) for item in items if item.error is None]
    present = [t for t in tensors if t is not None]
    if not spans or not present:
        return items, [None for _ in tensors]
    if _covers_all_rows(spans, present[0].shape[0]):
        return items, [t.clone() if copy and t is not None else t for t in tensors]
    index = torch.cat(
        [torch.arange(start, start + n, device=present[0].device) for start, n in spans]
    )
    kept = [t.index_select(0, index) if t is not None else None for t in tensors]
    rebased, cursor = [], 0
    for item in items:
        if item.error is None:
            rebased.append(dataclasses.replace(item, start=cursor))
            cursor += item.length
        else:
            rebased.append(item)
    return rebased, kept


def _covers_all_rows(spans: List[Tuple[int, int]], num_rows: int) -> bool:
    expected = 0
    for start, n in spans:
        if start != expected:
            return False
        expected = start + n
    return expected == num_rows


class CaptureDeviceOutput:
    """DeviceAuxiliaryOutput holding a forward's capture rows on the device."""

    def __init__(self, runtime, items, aux, last_hidden, mtp_hidden=None):
        self.runtime = runtime
        self.items = items
        self.aux = aux
        self.last_hidden = last_hidden
        self.mtp_hidden = mtp_hidden

    @classmethod
    def from_rows(cls, runtime, items, aux, last_hidden, mtp_hidden=None, *, copy):
        items, (aux, last_hidden, mtp_hidden) = _select_rows(
            items, (aux, last_hidden, mtp_hidden), copy=copy
        )
        return cls(runtime, items, aux, last_hidden, mtp_hidden)

    def copy_to_host(self, copy_tensor):
        if self.runtime.gpu_put:
            # Device publication: the sink waits for everything enqueued so far.
            ready = torch.cuda.Event()
            ready.record()
            return CaptureHostOutput(
                self.runtime,
                self.items,
                self.aux,
                self.last_hidden,
                self.mtp_hidden,
                ready_event=ready,
            )
        return CaptureHostOutput(
            self.runtime,
            self.items,
            copy_tensor(self.aux) if self.aux is not None else None,
            copy_tensor(self.last_hidden) if self.last_hidden is not None else None,
            copy_tensor(self.mtp_hidden) if self.mtp_hidden is not None else None,
        )


class _ChunkCopier:
    """Copy chunk slices into assembly buffers with CUDA stream ordering."""

    def __init__(self, ready_event: Optional[torch.cuda.Event]) -> None:
        self._ready_event = ready_event
        self._waited: set = set()
        self._copied: set = set()

    def copy(self, dst: torch.Tensor, start: int, end: int, src: torch.Tensor) -> None:
        if not src.is_cuda:
            dst[start:end].copy_(src)
            return
        stream = torch.cuda.current_stream(src.device)
        if self._ready_event is not None and src.device not in self._waited:
            stream.wait_event(self._ready_event)
            self._waited.add(src.device)
        dst[start:end].copy_(src)
        # src was allocated on SGLang's forward_stream; keep storage alive until copy completes.
        src.record_stream(stream)
        self._copied.add(src.device)

    def ready_event(self) -> Optional[torch.cuda.Event]:
        if not self._copied:
            return self._ready_event
        if len(self._copied) != 1:
            raise RuntimeError(
                "capture batch spanned multiple CUDA devices: "
                f"{sorted(map(str, self._copied))}"
            )
        (device,) = self._copied
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(device))
        return event


class CaptureHostOutput:
    """HostAuxiliaryOutput: assemble chunked prefills, publish finished captures."""

    def __init__(
        self, runtime, items, aux, last_hidden, mtp_hidden=None, *, ready_event=None
    ):
        self.runtime = runtime
        self.items = items
        self.aux = aux
        self.last_hidden = last_hidden
        self.mtp_hidden = mtp_hidden
        self.ready_event = ready_event

    def _rows(self, tensor, item):
        if tensor is None:
            return None
        return tensor[item.start : item.start + item.length]

    def _attach_finalizer(self, req, rid: str, partial: _PartialCapture) -> None:
        # the only cleanup when the request is aborted between two chunks
        partial.finalizer = weakref.finalize(
            req, self.runtime._drop_partial, rid, partial
        )

    def _fail_partial(
        self,
        req,
        rid: str,
        partial: Optional[_PartialCapture],
        result: Dict[str, Any],
        *,
        is_final: bool,
    ) -> Tuple[Optional[Sample], Optional[Dict[str, Any]]]:
        if is_final:
            self.runtime._clear_partial(rid)
            return None, result
        # Middle chunks are not streamed by SGLang; hold the result until the final chunk.
        if partial is None:
            partial = _PartialCapture(result=result)
            self._attach_finalizer(req, rid, partial)
            self.runtime._partials[rid] = partial
        else:
            partial.clear_buffers()
            partial.result = result
        return None, None

    def _consume_chunk(
        self, req, item: CaptureItem, copier: _ChunkCopier
    ) -> Tuple[Optional[Sample], Optional[Dict[str, Any]]]:
        """Accumulate one chunk of a multi-chunk prefill.

        Returns ``(sample, result)``: ``(None, None)`` while waiting for more
        chunks, ``(sample, None)`` once the full prompt is assembled and
        finished, or ``(None, result)`` when ready to report an error or skip.
        """
        rid, prompt_len = item.rid, item.prompt_len
        end = item.prefix_len + item.length
        is_final = end >= prompt_len or req.finished()

        if item.prefix_len == 0:
            self.runtime._clear_partial(rid)
            partial = None
        else:
            partial = self.runtime._partials.get(rid)

        if partial is not None and partial.result is not None:
            failure = partial.result
            if is_final and not req.finished() and "skipped" in failure:
                failure = error_result(
                    item.spec,
                    "spec capture requests must finish at prefill (max_new_tokens=0)",
                )
            return self._fail_partial(req, rid, partial, failure, is_final=is_final)

        error = item.error
        if error is None and item.prefix_len > 0 and partial is None:
            error = (
                f"{item.prefix_len} prompt tokens were served from the prefix "
                "cache; spec capture needs a full prefill"
            )
        elif (
            error is None and partial is not None and item.prefix_len != partial.written
        ):
            error = (
                f"chunked prefill discontinuity: got prefix_len={item.prefix_len}, "
                f"expected {partial.written} of {prompt_len} prompt tokens"
            )
        elif error is None and req.finished() and end < prompt_len:
            error = (
                f"the prefill finished after {end} of {prompt_len} prompt "
                "tokens; spec capture needs a full prefill"
            )
        if error is not None:
            return self._fail_partial(
                req, rid, partial, error_result(item.spec, error), is_final=is_final
            )

        if partial is None:
            resolved_spec, failure = _resolve_capture_spec(req, item.spec)
            if failure is not None:
                if is_final and not req.finished() and "skipped" in failure:
                    failure = error_result(
                        item.spec,
                        "spec capture requests must finish at prefill (max_new_tokens=0)",
                    )
                return self._fail_partial(req, rid, None, failure, is_final=is_final)
            partial = _PartialCapture(spec=resolved_spec)
            self._attach_finalizer(req, rid, partial)
            self.runtime._partials[rid] = partial

        spec = partial.spec
        features = spec.get("features") or {}
        for attr, artifact in _ARTIFACT_ATTRS:
            if features.get(artifact) is None:
                continue
            chunk = self._rows(getattr(self, attr), item)
            if chunk is None:
                err = f"missing {artifact!r} tensor on chunk [{item.prefix_len}:{end}]"
                return self._fail_partial(
                    req, rid, partial, error_result(spec, err), is_final=is_final
                )
            buf = getattr(partial, attr)
            if buf is None:
                buf = torch.empty(
                    (prompt_len, *chunk.shape[1:]),
                    dtype=chunk.dtype,
                    device=chunk.device,
                )
                setattr(partial, attr, buf)
            elif (
                tuple(buf.shape[1:]) != tuple(chunk.shape[1:])
                or buf.dtype != chunk.dtype
            ):
                err = (
                    f"chunked prefill shape/dtype mismatch for {artifact!r}: "
                    f"expected {tuple(buf.shape[1:])}/{buf.dtype}, "
                    f"got {tuple(chunk.shape[1:])}/{chunk.dtype}"
                )
                return self._fail_partial(
                    req, rid, partial, error_result(spec, err), is_final=is_final
                )
            copier.copy(buf, item.prefix_len, end, chunk)

        partial.written = end
        if end < prompt_len:
            return None, None

        self.runtime._partials.pop(rid, None)
        if not req.finished():
            partial.close()
            return None, error_result(
                spec, "spec capture requests must finish at prefill (max_new_tokens=0)"
            )
        sample: Sample = (
            spec,
            partial.aux,
            partial.last_hidden,
            partial.mtp_hidden,
        )
        partial.close()
        return sample, None

    def consume(self, batch, commits) -> None:
        reqs = {req.rid: req for req in batch.reqs}
        samples: List[Sample] = []
        held = []
        copier = _ChunkCopier(self.ready_event)
        for item in self.items:
            req = reqs.get(item.rid)
            if req is None:
                continue
            if _is_aborted(req):
                # Mid-chunk aborts are retired outside stream_output; never leave results behind.
                self.runtime._clear_partial(item.rid)
                continue
            if item.prefix_len == 0 and item.length == item.prompt_len:
                self.runtime._clear_partial(item.rid)
                error = item.error
                if error is None and not req.finished():
                    error = (
                        "spec capture requests must finish at prefill "
                        "(max_new_tokens=0)"
                    )
                if error is not None:
                    # Not held: the error result streams with this batch.
                    self.runtime.results[req.rid] = error_result(item.spec, error)
                    continue
                resolved_spec, failure = _resolve_capture_spec(req, item.spec)
                if failure is not None:
                    self.runtime.results[req.rid] = failure
                    continue
                samples.append(
                    (
                        resolved_spec,
                        self._rows(self.aux, item),
                        self._rows(self.last_hidden, item),
                        self._rows(self.mtp_hidden, item),
                    )
                )
                held.append(req)
                continue

            sample, failure = self._consume_chunk(req, item, copier)
            if failure is not None:
                self.runtime.results[req.rid] = failure
            elif sample is not None:
                samples.append(sample)
                held.append(req)

        if not samples:
            return
        future = self.runtime.pending.submit(samples, ready_event=copier.ready_event())
        for index, (req, sample) in enumerate(zip(held, samples, strict=True)):
            spec = sample[0]
            self.runtime.defer_response(
                req,
                CaptureCompletion(
                    future,
                    index,
                    len(samples),
                    req.rid,
                    spec,
                    self.runtime.results,
                    self.runtime.sink.discard_sample,
                ),
            )


@dataclasses.dataclass
class CaptureCompletion:
    """One response's metadata, backed by a shared batch publication future.

    SGLang calls these methods on the scheduler thread. Cancelling one request
    leaves the shared write running for its siblings and suppresses its metadata.
    Cleanup is queued on the sink's writer, after publication, even if the
    client has already tried to remove keys that did not exist yet.
    """

    future: Future
    index: int
    batch_size: int
    rid: str
    spec: Dict[str, Any]
    results: Dict[str, Dict[str, Any]]
    discard_sample: Callable[[Dict[str, Any]], Future]
    _cancelled: bool = False
    _resolved: bool = False

    def done(self) -> bool:
        return self._cancelled or self.future.done()

    def result(self) -> None:
        if self._cancelled or self._resolved:
            return
        try:
            results = self.future.result()
            if len(results) != self.batch_size:
                raise RuntimeError(
                    f"spec-capture sink returned {len(results)} results for "
                    f"{self.batch_size} requests"
                )
            # set only when the server sized the prompt itself
            result = {**results[self.index], **self.spec.get("prompt_counts", {})}
            if self.spec.get("_specopd_tree_applied"):
                result = {
                    **result,
                    "specopd_tree_digest": self.spec["_specopd_tree_applied"],
                }
        except Exception as exc:
            logger.error("spec-capture failed for %s: %s", self.rid, exc)
            result = error_result(self.spec, str(exc))
        self.results[self.rid] = result
        self._resolved = True

    def cancel(self) -> bool:
        if self._resolved:
            return False
        if self._cancelled:
            return True
        self.discard_sample(self.spec)
        self._cancelled = True
        return True


class PendingCaptures:
    """Bound in-flight publication batches without retaining SGLang requests."""

    def __init__(self, runtime: CaptureRuntime, max_pending_batches: int) -> None:
        if max_pending_batches < 1:
            raise ValueError(f"{MAX_PENDING_BATCHES_ENV} must be >= 1")
        self.runtime = runtime
        self.max_pending_batches = max_pending_batches
        self._futures: Deque[Future] = deque()

    def submit(self, samples: List[Sample], *, ready_event=None) -> Future:
        while self._futures and self._futures[0].done():
            self._futures.popleft()
        future = self.runtime.sink.submit_samples(samples, ready_event=ready_event)
        self._futures.append(future)
        if len(self._futures) > self.max_pending_batches:
            wait_futures([self._futures.popleft()])
        return future


def capture_streamer_class(base: type) -> type:
    """Subclass ``base`` (a SchedulerOutputStreamer) to return capture results."""
    base_builds = getattr(base, "has_additional_customized_info", False)

    class SpecCaptureOutputStreamer(base):
        has_additional_customized_info = True
        # The runtime's per-request results, set once the runtime is installed.
        spec_capture_results: Optional[Dict[str, Dict[str, Any]]] = None

        def should_build_additional_customized_info(self) -> bool:
            if self.spec_capture_results:
                return True
            return base_builds and super().should_build_additional_customized_info()

        def build_additional_customized_info(self, reqs) -> Dict[str, list]:
            info = super().build_additional_customized_info(reqs) if base_builds else {}
            results = self.spec_capture_results
            if results:
                info[SPEC_CAPTURE_KEY] = [
                    [results.pop(req.rid)] if req.rid in results else [] for req in reqs
                ]
            return info

    SpecCaptureOutputStreamer.__name__ = f"SpecCapture{base.__name__}"
    SpecCaptureOutputStreamer.__qualname__ = SpecCaptureOutputStreamer.__name__
    return SpecCaptureOutputStreamer


class CaptureRuntime:
    """Per-scheduler capture state shared by the observer, outputs and streamer."""

    def __init__(
        self,
        *,
        sink: SpecCaptureSink,
        is_writer: bool,
        gpu_put: bool,
        max_pending_batches: int,
        defer_response: Callable[[Any, CaptureCompletion], None],
        prefix_cache: HiddenPrefixCache | None = None,
        prefix_capacity_tokens: int = 0,
    ) -> None:
        self.sink = sink
        self.is_writer = is_writer
        self.gpu_put = gpu_put
        self.defer_response = defer_response
        self.prefix_cache = prefix_cache
        self.prefix_capacity_tokens = prefix_capacity_tokens
        # rid -> result dict, read by the streamer when the request streams.
        self.results: Dict[str, Dict[str, Any]] = {}
        # rid -> in-flight chunked-prefill buffers; cleaned up on finish or GC.
        self._partials: Dict[str, _PartialCapture] = {}
        self.pending = PendingCaptures(self, max_pending_batches)
        self.mtp_hidden_enabled = False
        self.observer = CaptureObserver(self)

    def _clear_partial(self, rid: str) -> None:
        stale = self._partials.pop(rid, None)
        if stale is not None:
            stale.close()

    def _drop_partial(self, rid: str, expected: _PartialCapture) -> None:
        if self._partials.get(rid) is expected:
            self._partials.pop(rid, None)
        expected.close()


def _model_device(model_runner) -> Optional[torch.device]:
    """The model runner's actual device, or ``None`` when it does not say."""
    raw = getattr(model_runner, "device", None)
    if raw is None:
        return None
    device = torch.device(raw) if isinstance(raw, str) else raw
    if device.index is not None:
        return device
    # Some runners keep the device type and the logical card apart (the NPU
    # fork: device="npu", gpu_id=1). Fill the index from the runner so the
    # sink worker binds the right card instead of defaulting to index 0.
    gpu_id = getattr(model_runner, "gpu_id", None)
    if isinstance(gpu_id, int) and not isinstance(gpu_id, bool) and gpu_id >= 0:
        return torch.device(device.type, gpu_id)
    return device


def _configure_prefix_cache(tree, model_runner, features, budget, is_writer):
    if not budget:
        return None, 0
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.runtime_context import get_parallel

    from specforge_sglang_capture.prefix_cache import HiddenPrefixCache

    if (
        type(tree) is not UnifiedRadixCache
        or tree.disable
        or tree.cache_controller is not None
        or tree.linker is not None
        or tree.logical_page_size != tree.page_size
        or tree.supports_mamba()
        or tree.tree_core.is_eagle
        or tree.uocr_doc_reuse is not None
        or get_parallel().pp_size != 1
    ):
        logger.info("SpecForge prefix reuse is unavailable on this radix cache")
        return None, 0

    layers = features.return_aux_hidden_state_layer_ids
    if not layers:
        return None, 0
    bytes_per_token = (
        model_runner.model_config.hidden_size
        * (len(layers) + 1)
        * model_runner.dtype.itemsize
    )
    hidden = HiddenPrefixCache(
        budget,
        tree.page_size,
        is_writer=is_writer,
        max_tokens=model_runner.max_total_num_tokens,
    )
    pages = hidden.capacity(tree.page_size * bytes_per_token)
    if not pages:
        return None, 0

    tree._spec_capture_hidden = hidden
    return hidden, pages * tree.page_size


def install(scheduler) -> CaptureRuntime:
    """Validate the server configuration and wire capture into ``scheduler``."""
    from sglang.srt.disaggregation.mode import DisaggregationMode
    from sglang.srt.runtime_context import get_exec, get_parallel, get_schedule

    if scheduler.disaggregation_mode != DisaggregationMode.NULL:
        raise RuntimeError("SPECFORGE_SPEC_CAPTURE does not support PD disaggregation")
    model_runner = scheduler.tp_worker.model_runner
    features = get_exec().features
    if not (
        hasattr(type(model_runner), "forward_observer")
        and hasattr(scheduler, "defer_response")
        and hasattr(features, "aux_hidden_state_capture")
    ):
        raise RuntimeError(
            "SPECFORGE_SPEC_CAPTURE needs an SGLang build with forward observers, "
            "deferred outputs and --enable-return-aux-hidden-states"
        )
    # aux_hidden_state_capture is the resolved capture method: SGLang fills it
    # from --enable-return-aux-hidden-states and --speculative-algorithm.
    if features.aux_hidden_state_capture is None:
        raise RuntimeError(
            "SPECFORGE_SPEC_CAPTURE needs --enable-return-aux-hidden-states with "
            "--speculative-algorithm naming the capture convention"
        )
    if features.return_hidden_states_mode != "full":
        raise RuntimeError(
            "SPECFORGE_SPEC_CAPTURE needs --return-hidden-states-mode full so every "
            "prefill captures all hidden-state rows"
        )
    chunked_prefill_size = get_schedule().chunked_prefill_size
    # Resolve publication against the model's actual device at startup: an
    # unsupported combination (GPU_PUT=1 or nvlink on non-CUDA) fails here,
    # not inside the first capture's sink thread or after an arena_bytes error.
    device = _model_device(model_runner)
    gpu_put = gpu_put_enabled(device)
    nvlink = nvlink_enabled()
    if nvlink:
        # The sink allocates the arena on the first capture; reject a missing
        # size now rather than failing every capture batch.
        arena_bytes()

    prefix_cache_bytes = prefix_cache_bytes_from_env()
    is_writer = get_parallel().attn_tp_rank == 0
    mtp_hidden_enabled = bool(
        getattr(features, "enable_return_mtp_hidden_states", False)
    )
    aux_hidden_source = getattr(features, "return_aux_hidden_state_source", None)
    # Chunked prefill and MTP capture use their own full-prompt assembly path.
    prefix_cache, prefix_capacity = None, 0
    if (
        prefix_cache_bytes
        and not mtp_hidden_enabled
        and (chunked_prefill_size is None or chunked_prefill_size <= 0)
    ):
        prefix_cache, prefix_capacity = _configure_prefix_cache(
            scheduler.tree_cache, model_runner, features, prefix_cache_bytes, is_writer
        )
    runtime = CaptureRuntime(
        sink=SpecCaptureSink(
            features.return_aux_hidden_state_layer_ids,
            aux_hidden_source=aux_hidden_source,
            device=device,
            gpu_put=gpu_put,
        ),
        is_writer=is_writer,
        gpu_put=gpu_put,
        max_pending_batches=int(os.environ.get(MAX_PENDING_BATCHES_ENV, "2")),
        defer_response=scheduler.defer_response,
        prefix_cache=prefix_cache,
        prefix_capacity_tokens=prefix_capacity,
    )
    method = features.aux_hidden_state_capture
    runtime.capture_method = str(getattr(method, "name", method)).lower()
    runtime.mtp_hidden_enabled = mtp_hidden_enabled
    model_runner.forward_observer = runtime.observer
    scheduler.output_streamer.spec_capture_results = runtime.results
    scheduler._specforge_capture_runtime = runtime
    publication = "device" if runtime.gpu_put else "host"
    if nvlink:
        publication = os.environ["MOONCAKE_PROTOCOL"]
    logger.info(
        "SpecForge spec capture enabled (%s publication, writer=%s, chunked_prefill_size=%s)",
        publication,
        runtime.is_writer,
        chunked_prefill_size,
    )
    if (
        chunked_prefill_size is not None
        and chunked_prefill_size > 0
        and runtime.gpu_put
    ):
        logger.warning(
            "SpecForge spec capture is using %s publication with chunked prefill "
            "(chunked_prefill_size=%s); assembled prompt tensors stay in GPU HBM "
            "across chunks (set SGLANG_SPEC_CAPTURE_GPU_PUT=0 on RDMA to stage "
            "in host RAM)",
            publication,
            chunked_prefill_size,
        )
    return runtime
