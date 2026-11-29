"""Teacher capture leases and publications owned by the scheduler thread."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import threading
import time
from collections import deque
from collections.abc import Iterable
from concurrent.futures import Future
from math import prod
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import torch
from specforge_sglang_capture.capture import CaptureItem, CaptureRuntime, request_spec
from specforge_sglang_capture.sink import STR_DTYPE, gpu_put_enabled

from .cache import PrefixFeatureCache
from .config import HSConfig
from .controller import CaptureController
from .protocol import (
    CaptureCancelledError,
    CaptureContractError,
    CapturedSpan,
    CapturePlan,
    ExecutionIdentity,
    FeatureSchema,
    FeatureSpec,
    MaterializedSample,
    OutputReservation,
    PrefixLease,
)

if TYPE_CHECKING:
    from sglang.srt.managers.prefix_admission import PrefixAdmissionProposal
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
    from sglang.srt.managers.scheduler import Scheduler


@dataclasses.dataclass
class _Candidate:
    execution: ExecutionIdentity
    tokens: tuple[int, ...]
    lease: PrefixLease | None = None
    reservation: OutputReservation | None = None
    last_plan: dict | None = None

    @property
    def attempt_id(self) -> str:
        return self.execution.attempt_id


@dataclasses.dataclass
class _Publication:
    plan: CapturePlan
    spec: dict
    diagnostics: dict
    materialize: Future[MaterializedSample]
    consumed: bool = False
    cancelled: bool = False
    sample: MaterializedSample | None = None
    sink: Future | None = None
    index: int = 0
    batch_size: int = 0
    discard: Future | None = None
    result: dict | None = None

    @property
    def execution(self) -> ExecutionIdentity:
        return self.plan.execution


class HSCompletion:
    def __init__(self, runtime: HSCaptureRuntime, job: _Publication) -> None:
        self.runtime, self.job = runtime, job

    def done(self) -> bool:
        return self.job.cancelled or self.job.result is not None

    def result(self) -> None:
        self.runtime._deliver(self.job)

    def cancel(self) -> bool:
        try:
            self.runtime._cancel(self.job, "deferred-response-cancelled")
        except Exception as exc:
            self.runtime.record_capture_error(exc)
        return True


class HSCaptureRuntime:
    control_namespace = "specforge_hs"

    def __init__(
        self,
        scheduler: Scheduler,
        capture: CaptureRuntime,
        config: HSConfig,
        *,
        manifest: dict | None = None,
        schema: FeatureSchema | None = None,
        tp_size: int | None = None,
        tp_rank: int = 0,
    ) -> None:
        self.s, self.capture, self.config = scheduler, capture, config
        self.writer, self.enabled = capture.is_writer, config.cache
        self.owner_thread = threading.get_ident()
        self.tp_size, self.tp_rank = tp_size, tp_rank
        if self.tp_size is None:
            from sglang.srt.runtime_context import get_parallel

            parallel = get_parallel()
            # Native capture elects the attention-TP writer from this same
            # resolved topology; keep its TP rank as execution diagnostics.
            self.tp_size, self.tp_rank = parallel.tp_size, parallel.tp_rank
        self.epoch = self._writer_broadcast("startup.epoch", lambda: uuid4().hex)

        def identify():
            identity, self.schema = manifest, schema
            if manifest is None or schema is None:
                identity, self.schema = self._model_identity()
            self.schema_wire = [
                {**dataclasses.asdict(feature), "layer_ids": list(feature.layer_ids)}
                for feature in self.schema.features
            ]
            identity = {
                **identity,
                "load_epoch": self.epoch,
                "schema": self.schema_wire,
                "chunk_tokens": config.chunk_tokens,
            }
            self.signature = hashlib.sha256(
                json.dumps(
                    identity, sort_keys=True, separators=(",", ":"), default=str
                ).encode()
            ).hexdigest()
            self.namespace = "spec-feature-v1:" + self.signature
            return self.signature, config

        signature = self._local_phase("startup.identity", identify)
        if any(peer != signature for peer in self.gather(signature)):
            raise CaptureContractError("TP HS startup.signature differs")
        self.cache = self.controller = None

        def create_core():
            if self.writer:
                self.capture.sink.enable_hard_pin()
                self.cache = PrefixFeatureCache(
                    self.schema,
                    config.chunk_tokens,
                    config.cache_bytes if self.enabled else 0,
                )
                self.controller = CaptureController(
                    self.cache,
                    self.schema,
                    config.pinned_bytes,
                    config.output_bytes,
                    config.device_bytes,
                    max_workers=config.max_workers,
                )

        try:
            self._local_phase("startup.core", create_core)
        except Exception:
            if self.controller is not None:
                self.controller.shutdown(wait=True)
            raise
        self.candidates: dict[str, _Candidate] = {}
        self.jobs: dict[ExecutionIdentity, _Publication] = {}
        self.history = deque(maxlen=256)
        self._closed = False
        self.fatal_error: Exception | None = None

    def _assert_owner(self) -> None:
        if threading.get_ident() != self.owner_thread:
            raise RuntimeError("HS state may only be changed on the scheduler thread")

    def _local_phase(self, phase, call):
        """Vote startup failures before any subsequent collective."""
        value, error = None, None
        try:
            value = call()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        votes = self.gather((phase, error))
        if any(label != phase or error for label, error in votes):
            raise CaptureContractError(f"TP HS {phase} failed: {votes!r}")
        return value

    def _writer_broadcast(self, phase, build):
        value = self._local_phase(phase, lambda: build() if self.writer else None)
        return value if self.tp_size == 1 else self.s.prefix_admission_broadcast(value)

    def gather(self, value):
        return [value] if self.tp_size == 1 else self.s.prefix_admission_gather(value)

    def _model_identity(self) -> tuple[dict[str, Any], FeatureSchema]:
        from sglang.srt.arg_groups.model_override_base import resolved_view
        from sglang.srt.runtime_context import get_exec, get_parallel, get_schedule

        args = resolved_view(self.s.server_args)
        parallel = get_parallel()
        schedule = get_schedule()
        features = get_exec().features
        forbidden = {
            "chunked_prefill": schedule.chunked_prefill_size != -1,
            "PP": parallel.pp_size != 1,
            "DP": parallel.dp_size != 1,
            "attention_DP": parallel.attn_dp_size != 1,
            "CP": parallel.attn_cp_size != 1 or parallel.dcp_size != 1,
            "HiCache": bool(args.enable_hierarchical_cache),
            "LoRA": bool(args.enable_lora),
            "sessions": bool(args.enable_session_radix_cache)
            or bool(getattr(args, "enable_streaming_session", False)),
            "offload": any(
                bool(getattr(args, name, False))
                for name in (
                    "hicache_storage_backend",
                    "enable_lmcache",
                    "enable_flexkv",
                    "disaggregation_decode_enable_offload_kvcache",
                )
            ),
            "GPU_publication": gpu_put_enabled(),
            "priority_preemption": bool(self.s.enable_priority_preemption),
            "prefill_delayer": bool(self.s.prefill_delayer)
            or bool(getattr(self.s, "min_free_slots_delayer", None)),
            "DLLM": self.s.dllm_config is not None,
            "speculative_decode": not self.s.spec_algorithm.is_none(),
            "radix_disabled": self.enabled and bool(args.disable_radix_cache),
            "memory_saver": bool(args.enable_memory_saver),
            "deferred_weights": bool(
                getattr(args, "wait_for_weights_before_ready", False)
            ),
        }
        if bad := [name for name, present in forbidden.items() if present]:
            raise CaptureContractError(
                "HS capture unsupported configuration: " + ", ".join(bad)
            )
        if self.enabled:
            from sglang.srt.managers.prefix_admission import (
                validate_capture_checkpoint_support,
            )

            checkpoint = validate_capture_checkpoint_support(self.s)
        else:
            checkpoint = {"reuse": False}
        if self.config.chunk_tokens % self.s.page_size:
            raise CaptureContractError(
                "HS chunk tokens must be a multiple of the KV page size"
            )
        layers = tuple(features.return_aux_hidden_state_layer_ids or ())
        if not layers:
            raise CaptureContractError("HS capture needs ordered auxiliary layer IDs")
        text = self.s.model_config.hf_text_config
        width = int(text.hidden_size)
        dtype = str(self.s.model_config.dtype).removeprefix("torch.")
        schema = FeatureSchema(
            (
                FeatureSpec("aux", width * len(layers), dtype, layers),
                FeatureSpec("last_hidden", width, dtype, ()),
            )
        )
        manifest = {
            "model": os.path.realpath(args.model_path),
            "revision": args.revision,
            "config": text.to_dict(),
            "dtype": dtype,
            "quantization": args.quantization,
            "load_format": str(args.load_format),
            "weights": "immutable-for-load-epoch",
            "tp_size": parallel.tp_size,
            "deterministic_inference": bool(args.enable_deterministic_inference),
            "kv_dtype": args.kv_cache_dtype,
            "bf16_gemm_backend": args.bf16_gemm_backend,
            "attention_backend": args.attention_backend,
            "prefill_attention_backend": args.prefill_attention_backend,
            "linear_attention_backend": getattr(args, "linear_attn_backend", None),
            "checkpoint_semantics": checkpoint,
            "capture_method": str(features.aux_hidden_state_capture),
            "aux_semantics": "raw_ordered_capture",
            "last_hidden_semantics": "post_norm",
            "layout": "contiguous_token_width",
            "positions": "standard_text_causal",
        }
        return manifest, schema

    def capability(self) -> dict[str, Any]:
        return {
            "protocol_version": 1,
            "server_epoch": self.epoch,
            "published_ownership": "attempt-v1",
            "capture_namespace": self.namespace,
            "capture_signature": self.signature,
            "schema": self.schema_wire,
            "cache_enabled": self.enabled,
            "transport": "host",
            "no_oversize_fallback": True,
            "limits": {
                name: getattr(self.config, name)
                for name in (
                    "chunk_tokens",
                    "cache_bytes",
                    "pinned_bytes",
                    "output_bytes",
                    "device_bytes",
                    "max_workers",
                )
            },
        }

    def _check_spec(self, req: Req, spec: dict) -> None:
        for name, expected in (
            ("protocol_version", 1),
            ("server_epoch", self.epoch),
            ("capture_namespace", self.namespace),
            ("capture_signature", self.signature),
            ("object_key_layout", "attempt-v1"),
        ):
            if spec.get(name) != expected:
                raise CaptureContractError("capture " + name + " mismatch")
        for name in ("attempt_id", "store_id", "sample_id"):
            if not isinstance(spec.get(name), str) or not spec[name]:
                raise CaptureContractError("capture " + name + " must be nonempty")
        if type(spec.get("gen")) is not int or spec["gen"] != 1:
            raise CaptureContractError("HS capture requires generation 1")
        if req.sampling_params.max_new_tokens != 0:
            raise CaptureContractError("HS capture requires max_new_tokens=0")
        if any(
            getattr(req, name, None) is not None
            for name in (
                "multimodal_inputs",
                "session",
                "lora_id",
                "positional_embed_overrides",
                "cache_salt",
                "session_id",
                "input_embeds",
            )
        ):
            raise CaptureContractError("HS capture supports standard causal text only")
        if set(spec.get("features", {})) != {"aux", "last_hidden"}:
            raise CaptureContractError("HS capture requires aux and last_hidden")
        names = [
            *spec["features"].values(),
            *(item["name"] for item in spec.get("passthrough", [])),
        ]
        if any(not isinstance(name, str) or not name for name in names) or len(
            set(names)
        ) != len(names):
            raise CaptureContractError(
                "capture output names must be distinct and nonempty"
            )

    def control(self, scheduler: Scheduler, body: dict) -> dict[str, Any]:
        self._assert_owner()
        if not isinstance(body, dict) or body.get("protocol_version") != 1:
            raise ValueError("unsupported capture protocol")
        action = body.get("action")
        if action == "capability":
            return self.capability()
        if action != "stats":
            raise ValueError("unknown capture control action")
        if body.get("server_epoch") != self.epoch:
            raise ValueError("capture server epoch changed")
        self.poll()
        return {
            **self.capability(),
            "active_attempts": len(self.candidates) + len(self.jobs),
            "pending_deliveries": len(self.jobs),
            "active_readers": 0,
            "plans": list(self.history),
            "cache": self.cache.stats() if self.cache is not None else {},
            "controller": (
                self.controller.stats() if self.controller is not None else {}
            ),
        }

    def prepare(self, scheduler: Scheduler, req: Req) -> PrefixAdmissionProposal | None:
        self._assert_owner()
        self._raise_fatal()
        spec = request_spec(req)
        if not spec or "protocol_version" not in spec:
            return None
        from sglang.srt.managers.prefix_admission import PrefixAdmissionProposal

        try:
            self._check_spec(req, spec)
            if self._closed or req.rid in self.candidates or not req.origin_input_ids:
                raise CaptureContractError("invalid HS admission candidate")
            execution = ExecutionIdentity(
                self.epoch,
                req.rid,
                spec["attempt_id"],
                getattr(req, "_specforge_hs_epoch", 0),
            )
            candidate = _Candidate(execution, tuple(req.origin_input_ids))
            self.candidates[req.rid] = candidate
            req._specforge_hs_execution = execution
            req.extra_key = (
                self.namespace if self.enabled else "spec-attempt:" + spec["attempt_id"]
            )
            cap = 0
            if self.writer:
                allow_reuse = self.enabled and not getattr(
                    req, "_specforge_hs_force_full", False
                )
                candidate.lease = self.cache.lookup_and_pin(
                    self.namespace,
                    candidate.tokens,
                    len(candidate.tokens) - 1 if allow_reuse else 0,
                )
                cap = candidate.lease.coverage_end
            return PrefixAdmissionProposal(
                cap, dataclasses.astuple(execution), candidate
            )
        except Exception as exc:
            self.record_capture_error(exc)
            raise

    def after_match(self, scheduler, req, proposal, lawful_prefix_len: int) -> None:
        candidate = self.candidates[req.rid]
        if self.writer:
            try:
                candidate.lease = self.cache.shrink_lease(
                    candidate.lease, lawful_prefix_len
                )
            except Exception as exc:
                self.record_capture_error(exc)
                raise

    def reserve(self, scheduler, req, proposal, lawful_prefix_len: int) -> bool:
        if not self.writer:
            return True
        candidate = self.candidates[req.rid]
        try:
            if any(
                job.execution.attempt_id == candidate.attempt_id
                for job in self.jobs.values()
            ):
                return False
            passthrough = 0
            for item in request_spec(req).get("passthrough", []):
                dtype = STR_DTYPE.get(item.get("dtype", "int64"))
                shape = item.get("shape")
                if (
                    dtype is None
                    or not isinstance(shape, list)
                    or shape[:2] != [1, len(candidate.tokens)]
                    or any(type(dim) is not int or dim < 0 for dim in shape)
                ):
                    raise CaptureContractError(
                        "passthrough shape or dtype does not match the prompt"
                    )
                passthrough += prod(shape) * torch.empty((), dtype=dtype).element_size()
            candidate.reservation = self.controller.try_reserve_output(
                candidate.execution,
                len(candidate.tokens),
                lawful_prefix_len,
                passthrough,
            )
            return candidate.reservation is not None
        except Exception as exc:
            self.record_capture_error(exc)
            raise

    def commit(self, scheduler, req, proposal, lawful_prefix_len: int) -> None:
        candidate = self.candidates[req.rid]
        N = len(candidate.tokens)
        if self.writer:
            req._specforge_hs_plan = self.controller.freeze_plan(
                candidate.execution,
                self.namespace,
                candidate.tokens,
                N,
                lawful_prefix_len,
                candidate.lease,
                candidate.reservation,
            )
        candidate.last_plan = {
            "N": N,
            "L": lawful_prefix_len,
            "H": proposal.max_prefix_len,
            "span": [lawful_prefix_len, N],
            "execution_epoch": candidate.execution.execution_epoch,
            "rank": self.tp_rank,
        }
        req._specforge_hs_attempt = candidate
        self.history.append({"attempt_id": candidate.attempt_id, **candidate.last_plan})
        if not self.writer:
            self.candidates.pop(req.rid)

    def _release_candidate(self, rid: str) -> None:
        candidate = self.candidates.pop(rid, None)
        if candidate is None or not self.writer:
            return
        if candidate.reservation is not None:
            self.controller.release_output(candidate.reservation)
        if candidate.lease is not None:
            self.cache.release_lease(candidate.lease)

    def rollback(self, scheduler, req, proposal, reason: str) -> None:
        execution = getattr(req, "_specforge_hs_execution", None)
        if execution is not None and (
            proposal is None or proposal.identity == dataclasses.astuple(execution)
        ):
            self._release_candidate(req.rid)
            self._advance_execution(req, execution)

    def lifecycle(self, scheduler, req, event: str, identity) -> None:
        self._assert_owner()
        if event == "shutdown":
            self.shutdown()
        elif event == "weight_update":
            raise RuntimeError("HS capture forbids weight updates within a load epoch")
        elif event in ("retract", "retry", "cancel") and req is not None:
            execution = getattr(req, "_specforge_hs_execution", None)
            if execution is None or identity not in (
                None,
                execution,
                dataclasses.astuple(execution),
            ):
                return
            self._release_candidate(req.rid)
            if (job := self.jobs.get(execution)) is not None:
                self._cancel(job, event)
            self._advance_execution(req, execution)
            if event in ("retract", "retry"):
                req._specforge_hs_force_full = True

    def _advance_execution(self, req, execution: ExecutionIdentity) -> None:
        req._specforge_hs_epoch = execution.execution_epoch + 1
        req._specforge_hs_plan = None
        req._specforge_hs_execution = None
        req._specforge_hs_attempt = None

    def _cancel(self, job: _Publication, reason: str) -> None:
        if not job.cancelled and job.execution in self.jobs:
            self.controller.invalidate(job.execution, reason)
            job.cancelled = True

    def _raise_fatal(self) -> None:
        if self.fatal_error is not None:
            raise RuntimeError(
                f"HS capture failed: {self.fatal_error}"
            ) from self.fatal_error

    def snapshot(self, req: Req, item: CaptureItem, aux, last_hidden) -> _Publication:
        self._assert_owner()
        plan = req._specforge_hs_plan
        candidate = self.candidates[req.rid]
        if plan.execution != candidate.execution or plan.execution in self.jobs:
            raise RuntimeError("capture plan execution is stale or already submitted")
        features = {
            name: tensor[item.start : item.start + item.length]
            .detach()
            .clone(memory_format=torch.contiguous_format)
            for name, tensor in (("aux", aux), ("last_hidden", last_hidden))
        }
        ready = None
        if features["aux"].is_cuda:
            ready = torch.cuda.Event()
            ready.record()
        materialize = self.controller.submit(
            plan, CapturedSpan(plan.execution, plan.L, plan.N, features, ready)
        )
        job = _Publication(plan, item.spec, candidate.last_plan, materialize)
        self.jobs[plan.execution] = job
        self.candidates.pop(req.rid)
        return job

    def consume(self, jobs: Iterable[_Publication], batch: ScheduleBatch) -> None:
        self._assert_owner()
        reqs = {req.rid: req for req in batch.reqs}
        for job in jobs:
            req = reqs.get(job.execution.request_id)
            try:
                if (
                    req is None
                    or job.cancelled
                    or getattr(req, "_specforge_hs_execution", None) != job.execution
                ):
                    self._cancel(job, "capture request disappeared before consume")
                    continue
                if not req.finished():
                    raise RuntimeError("capture requests must finish at prefill")
                self.capture.defer_response(req, HSCompletion(self, job))
                job.consumed = True
            except Exception as exc:
                self.record_capture_error(exc)
        self.poll()

    def record_capture_error(self, error: Exception) -> None:
        # The traceback also keeps any in-use buffers alive until process exit.
        if self.fatal_error is None:
            self.fatal_error = error

    def poll(self, scheduler: Scheduler | None = None) -> None:
        self._assert_owner()
        if self.writer and self.fatal_error is None:
            try:
                self._progress_publications()
            except Exception as exc:
                self.record_capture_error(exc)
        if scheduler is not None:
            self._raise_fatal()

    def has_pending_work(self) -> bool:
        return bool(self.jobs or self.fatal_error)

    def _progress_publications(self) -> None:
        ready, samples = [], []
        for job in tuple(self.jobs.values()):
            if job.discard is not None:
                if job.discard.done():
                    job.discard.result()
                    self.jobs.pop(job.execution)
                continue
            if job.sink is not None:
                if (job.result is None or job.cancelled) and job.sink.done():
                    self._finish_write(job)
                continue
            if not job.materialize.done():
                continue
            try:
                job.sample = job.materialize.result()
            except CaptureCancelledError:
                if not job.cancelled:
                    raise
                self.jobs.pop(job.execution)
                continue
            if job.cancelled:
                self._release_sample(job)
                self.jobs.pop(job.execution)
            elif job.consumed:
                features = job.sample.features
                aux, last_hidden = features["aux"], features["last_hidden"]
                if not aux.shape[0] == last_hidden.shape[0] == job.plan.N:
                    raise RuntimeError("capture cannot publish an incomplete prompt")
                ready.append(job)
                samples.append((job.spec, aux, last_hidden))
        if ready:
            future = self.capture.sink.submit_samples(samples)
            for index, job in enumerate(ready):
                job.sink = future
                job.index = index
                job.batch_size = len(ready)

    @staticmethod
    def _release_sample(job: _Publication) -> None:
        job.sample.release()
        job.sample = None

    def _finish_write(self, job: _Publication) -> None:
        results = job.sink.result()
        if len(results) != job.batch_size:
            raise RuntimeError("capture sink batch result count mismatch")
        result = results[job.index]
        if any(
            result.get(name) != job.spec[name]
            for name in ("store_id", "sample_id", "gen")
        ):
            raise RuntimeError("capture sink batch result identity mismatch")
        if job.cancelled:
            self._release_sample(job)
            job.discard = self.capture.sink.discard_sample(job.spec)
        else:
            job.result = {
                **result,
                **job.diagnostics,
                "protocol_version": 1,
                "attempt_id": job.execution.attempt_id,
                "server_epoch": self.epoch,
                "capture_namespace": self.namespace,
                "capture_signature": self.signature,
                "object_key_layout": "attempt-v1",
                "reused_tokens": job.plan.L,
            }

    def _deliver(self, job: _Publication) -> None:
        self._assert_owner()
        self._raise_fatal()
        if job.cancelled or self.jobs.get(job.execution) is not job:
            return
        try:
            self._release_sample(job)
            self.capture.results[job.execution.request_id] = job.result
            self.jobs.pop(job.execution)
        except Exception as exc:
            self.record_capture_error(exc)
            raise

    def shutdown(self) -> None:
        self._assert_owner()
        if self._closed:
            return
        self._closed = True
        if self.fatal_error is None:
            for rid in tuple(self.candidates):
                self._release_candidate(rid)
            for job in self.jobs.values():
                self._cancel(job, "server-shutdown")
            while self.jobs and self.fatal_error is None:
                self.poll()
                if self.jobs:
                    time.sleep(0.001)
        if self.controller is not None:
            self.controller.shutdown(wait=self.fatal_error is None)
        self.capture.sink.close(wait=self.fatal_error is None)
        self._raise_fatal()
