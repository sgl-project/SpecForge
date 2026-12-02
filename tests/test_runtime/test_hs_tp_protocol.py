"""Threaded CPU contracts for actual HS callbacks and SG's outer phase.

The rendezvous enforces collective operation order and exchanges real Python
payloads between two scheduler-owner threads. Run this contract in the Python
environment with the SGLang companion installed.
"""

import copy
import dataclasses
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

try:
    from sglang.srt.managers.prefix_admission import PrefixAdmissionCoordinator
except ModuleNotFoundError as exc:
    if exc.name != "sglang.srt.managers.prefix_admission":
        raise
    raise unittest.SkipTest("requires SGLang with prefix admission") from exc
from specforge_sglang_capture.capture import CaptureRuntime
from specforge_sglang_capture.hs.config import HSConfig
from specforge_sglang_capture.hs.protocol import FeatureSchema, FeatureSpec
from specforge_sglang_capture.hs.runtime import HSCaptureRuntime


class _Rendezvous:
    def __init__(self):
        self.condition = threading.Condition()
        self.steps, self.trace = {}, [[], []]
        self.failed = None

    def call(self, rank, step, operation, value):
        with self.condition:
            if self.failed:
                raise RuntimeError(self.failed)
            self.trace[rank].append(
                (
                    operation,
                    (
                        value[0]
                        if operation == "gather"
                        and isinstance(value, tuple)
                        and len(value) == 2
                        else None
                    ),
                )
            )
            slot = self.steps.setdefault(step, {"operation": operation, "values": {}})
            if slot["operation"] != operation or rank in slot["values"]:
                self.failed = f"collective order mismatch at step {step}: {slot['operation']} / {operation}"
                self.condition.notify_all()
                raise RuntimeError(self.failed)
            slot["values"][rank] = value
            if len(slot["values"]) == 2:
                slot["result"] = (
                    [slot["values"][r] for r in (0, 1)]
                    if operation == "gather"
                    else slot["values"][0]
                )
                self.condition.notify_all()
            deadline = time.monotonic() + 5
            while "result" not in slot and not self.failed:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self.failed = (
                        f"rank {rank} timed out at collective {step} ({operation})"
                    )
                    self.condition.notify_all()
                    break
                self.condition.wait(remaining)
            if self.failed:
                raise RuntimeError(self.failed)
            return copy.deepcopy(slot["result"])


class _Sink:
    aux_layer_ids = [1, 3]

    def enable_hard_pin(self):
        pass

    def close(self, wait=True):
        pass


def _raise(message):
    raise RuntimeError(message)


def _schema():
    return FeatureSchema(
        (
            FeatureSpec("aux", 2, "float32", (1, 3)),
            FeatureSpec("last_hidden", 2, "float32", ()),
        )
    )


class ThreadedTPProtocolTests(unittest.TestCase):
    def pair(self, operation, *, initialize=None):
        rendezvous = _Rendezvous()
        results, errors = [None, None], [None, None]

        def run(rank):
            step = 0

            def collective(operation, value):
                nonlocal step
                current, step = step, step + 1
                return rendezvous.call(rank, current, operation, value)

            scheduler = SimpleNamespace(
                prefix_admission_broadcast=lambda value: collective("broadcast", value),
                prefix_admission_gather=lambda value: collective("gather", value),
                abort_request=lambda req: None,
            )
            coordinator = PrefixAdmissionCoordinator.__new__(PrefixAdmissionCoordinator)
            coordinator.scheduler = scheduler
            coordinator.gather = scheduler.prefix_admission_gather
            coordinator.broadcast = scheduler.prefix_admission_broadcast

            runtime = None
            try:
                native = CaptureRuntime(
                    sink=_Sink(),
                    is_writer=rank == 0,
                    gpu_put=False,
                    max_pending_batches=2,
                    defer_response=lambda *args: None,
                )
                config = HSConfig(
                    capture=True,
                    cache=True,
                    chunk_tokens=4,
                    cache_bytes=256,
                    pinned_bytes=256,
                    output_bytes=512,
                    device_bytes=256,
                )
                kwargs = {"manifest": {"model": "threaded-cpu"}, "schema": _schema()}
                if initialize is not None:
                    config, kwargs = initialize(rank, config, kwargs)
                runtime = HSCaptureRuntime(
                    scheduler, native, config, tp_size=2, tp_rank=rank, **kwargs
                )
                scheduler.prefix_admission_observer = runtime
                coordinator.lifecycle_errors = []
                results[rank] = operation(rank, runtime, coordinator)
            except BaseException as exc:
                errors[rank] = exc
            finally:
                if runtime is not None:
                    try:
                        # Cleanup is local even when a protocol failure has made
                        # further collectives forbidden. Do not call control.
                        if runtime.controller is not None:
                            runtime.controller.shutdown(wait=True)
                    except Exception as exc:
                        if errors[rank] is None:
                            errors[rank] = exc

        threads = [
            threading.Thread(target=run, args=(rank,), daemon=True) for rank in (0, 1)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(15)
        self.assertFalse(
            any(thread.is_alive() for thread in threads),
            "scheduler CPU contract thread hung",
        )
        self.assertIsNone(rendezvous.failed)
        self.assertEqual(
            [item[0] for item in rendezvous.trace[0]],
            [item[0] for item in rendezvous.trace[1]],
        )
        self.assertEqual(len(rendezvous.trace[0]), len(rendezvous.trace[1]))
        self.assertFalse(torch.cuda.is_initialized())
        return results, errors

    def test_startup_epoch_model_identity_and_core_failures_terminate_both_ranks(self):
        for fault in ("epoch", "model", "identity", "core", "hard-pin"):
            with self.subTest(fault=fault):
                original = HSCaptureRuntime._writer_broadcast

                def broadcast(runtime, phase, build):
                    return original(
                        runtime,
                        phase,
                        lambda: (
                            _raise("writer epoch failure")
                            if fault == "epoch" and phase == "startup.epoch"
                            else build()
                        ),
                    )

                def initialize(rank, config, kwargs):
                    if fault == "model":
                        kwargs = {"manifest": None, "schema": None}
                    elif fault == "identity" and rank == 1:
                        kwargs["schema"] = None
                        # Keep the identity-build failure after model resolution.
                        kwargs["schema"] = SimpleNamespace(features=(object(),))
                    elif fault == "core" and rank == 0:
                        config = dataclasses.replace(config, max_workers=0)
                    return config, kwargs

                def model(runtime):
                    if not runtime.writer:
                        _raise("peer backend capability failure")
                    return {"model": "threaded-cpu"}, _schema()

                def enable_hard_pin(sink):
                    if fault == "hard-pin":
                        _raise("Mooncake hard-pin unavailable")

                with (
                    mock.patch.object(_Sink, "enable_hard_pin", enable_hard_pin),
                    mock.patch.object(HSCaptureRuntime, "_writer_broadcast", broadcast),
                    mock.patch.object(HSCaptureRuntime, "_model_identity", model),
                ):
                    values, errors = self.pair(
                        lambda rank, runtime, phase: self.fail(
                            "failed startup returned a runtime"
                        ),
                        initialize=initialize,
                    )
                self.assertEqual(values, [None, None])
                self.assertTrue(all(error is not None for error in errors))

    def test_native_admission_phases_and_rollback_keep_tp_in_sync(self):
        def operation(rank, runtime, coordinator):
            spec = {
                "protocol_version": 1,
                "server_epoch": runtime.epoch,
                "capture_namespace": runtime.namespace,
                "capture_signature": runtime.signature,
                "object_key_layout": "attempt-v1",
                "attempt_id": "attempt",
                "store_id": "store",
                "sample_id": "sample",
                "gen": 1,
                "features": {"aux": "aux", "last_hidden": "last"},
            }
            req = SimpleNamespace(
                rid="request",
                origin_input_ids=list(range(8)),
                sampling_params=SimpleNamespace(
                    custom_params={"spec_capture": spec}, max_new_tokens=0
                ),
            )

            def call(name, *args):
                result, errors = coordinator.phase(
                    lambda: getattr(runtime, name)(runtime.s, req, *args)
                )
                coordinator.check(errors, name)
                return result

            proposal = call("prepare")
            identities = coordinator.gather(proposal.identity)
            self.assertEqual(identities[0], identities[1])
            self.assertEqual(len(proposal.identity), 4)
            for _ in range(2):
                call("after_match", proposal, 0)
                self.assertTrue(all(coordinator.gather(call("reserve", proposal, 0))))
                call("commit", proposal, 0)
                self.assertEqual(req._specforge_hs_attempt.last_plan["rank"], rank)
                call("rollback", proposal, "test rollback")
                previous = proposal.identity[3]
                proposal = call("prepare")
                self.assertEqual(proposal.identity[3], previous + 1)
            call("rollback", proposal, "test cleanup")
            coordinator.poll()
            return runtime.epoch, runtime.signature

        results, errors = self.pair(operation)
        self.assertEqual(errors, [None, None])
        self.assertEqual(results[0], results[1])

    def test_writer_local_capture_failure_reaches_both_ranks_at_poll(self):
        def operation(rank, runtime, coordinator):
            if rank == 0:
                runtime.record_capture_error(RuntimeError("writer CUDA failure"))
                runtime.poll()
                self.assertTrue(runtime.has_pending_work())
            coordinator.poll()

        results, errors = self.pair(operation)
        self.assertEqual(results, [None, None])
        for error in errors:
            self.assertIsInstance(error, RuntimeError)
            self.assertIn("writer CUDA failure", str(error))

    def test_startup_signature_divergence_fails_both_ranks(self):
        def initialize(rank, config, kwargs):
            return config, {**kwargs, "manifest": {"model": f"rank-{rank}"}}

        results, errors = self.pair(lambda *args: None, initialize=initialize)
        self.assertEqual(results, [None, None])
        for error in errors:
            self.assertIn("startup.signature differs", str(error))
