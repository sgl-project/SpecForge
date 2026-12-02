"""CPU native-output contracts; real DMA/model/TP validation remains separate."""

import ctypes
import dataclasses
import json
import os
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from specforge_sglang_capture import capture, sink
from specforge_sglang_capture.hs.config import HSConfig
from specforge_sglang_capture.hs.protocol import FeatureSchema, FeatureSpec
from specforge_sglang_capture.hs.runtime import HSCaptureRuntime


@dataclasses.dataclass
class _Proposal:
    max_prefix_len: int
    identity: tuple
    opaque: object = None


class _Store:
    def __init__(self, gate=None, status=0):
        self.values, self.registered = {}, set()
        self.gate, self.status = gate, status
        self.entered = threading.Event()

    def register_buffer(self, ptr, size):
        self.registered.add(ptr)
        return 0

    def unregister_buffer(self, ptr):
        self.registered.remove(ptr)
        return 0

    def batch_put_from(self, keys, pointers, sizes, config):
        self.entered.set()
        if self.gate is not None and not self.gate.wait(5):
            raise TimeoutError("test writer gate did not open")
        for key, ptr, size in zip(keys, pointers, sizes):
            self.values[key] = ctypes.string_at(ptr, size)
        return [self.status] * len(keys)

    def remove(self, key, *, force=False):
        self.values.pop(key, None)
        return 0


def _schema():
    return FeatureSchema(
        (
            FeatureSpec("aux", 2, "float32", (1, 3)),
            FeatureSpec("last_hidden", 2, "float32", ()),
        )
    )


class HSConfigTests(unittest.TestCase):
    def test_disabled_capture_ignores_stale_budgets(self):
        with mock.patch.dict(
            os.environ, {"SPECFORGE_HS_OUTPUT_BYTES": "invalid"}, clear=True
        ):
            self.assertEqual(HSConfig.from_env(), HSConfig())
            os.environ["SPECFORGE_HS_CACHE"] = "1"
            with self.assertRaisesRegex(ValueError, "requires SPECFORGE_HS_CAPTURE"):
                HSConfig.from_env()
            os.environ["SPECFORGE_HS_CAPTURE"] = "1"
            with self.assertRaises(ValueError):
                HSConfig.from_env()


class HSPluginTests(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(
            os.environ, {"SGLANG_SPEC_CAPTURE_GPU_PUT": "0", "MOONCAKE_PROTOCOL": "tcp"}
        )
        self.env.start()
        self.protocol_module = mock.patch.dict(
            sys.modules,
            {
                "sglang.srt.managers.prefix_admission": SimpleNamespace(
                    PrefixAdmissionProposal=_Proposal
                )
            },
        )
        self.protocol_module.start()
        self.runtimes = []

    def tearDown(self):
        for runtime in self.runtimes:
            runtime.shutdown()
        self.protocol_module.stop()
        self.env.stop()

    def runtime(self, *, store=None, cache=True, parallel=None):
        writer = sink.SpecCaptureSink([1, 3])
        writer._store, writer._put_config = store or _Store(), object()
        deferred = []
        native = capture.CaptureRuntime(
            sink=writer,
            is_writer=True,
            gpu_put=False,
            max_pending_batches=2,
            defer_response=lambda req, completion: deferred.append((req, completion)),
        )
        scheduler = SimpleNamespace(abort_request=lambda req: None)
        config = HSConfig(
            capture=True,
            cache=cache,
            chunk_tokens=4,
            cache_bytes=4096,
            pinned_bytes=4096,
            output_bytes=8192,
            device_bytes=4096,
        )
        kwargs = dict(
            manifest={"model": "cpu-fixture", "weights": "load-epoch"}, schema=_schema()
        )
        if parallel is None:
            hs = HSCaptureRuntime(scheduler, native, config, tp_size=1, **kwargs)
        else:
            getter = mock.Mock(return_value=parallel)
            with mock.patch.dict(
                sys.modules,
                {"sglang.srt.runtime_context": SimpleNamespace(get_parallel=getter)},
            ):
                hs = HSCaptureRuntime(scheduler, native, config, **kwargs)
            getter.assert_called_once_with()
        native.hs = hs
        hs.deferred = deferred
        self.runtimes.append(hs)
        return hs

    def request(self, hs, sample="s", *, tokens=tuple(range(8)), mask=1):
        spec = {
            "store_id": "store",
            "sample_id": sample,
            "gen": 1,
            "features": {"aux": "hidden_states", "last_hidden": "target"},
            "passthrough": [
                {
                    "name": "loss_mask",
                    "data": [[mask] * len(tokens)],
                    "shape": [1, len(tokens)],
                    "dtype": "int64",
                }
            ],
        }
        spec.update(
            protocol_version=1,
            server_epoch=hs.epoch,
            attempt_id="attempt-" + sample,
            object_key_layout="attempt-v1",
            capture_namespace=hs.namespace,
            capture_signature=hs.signature,
        )
        return SimpleNamespace(
            rid="req-" + sample,
            origin_input_ids=list(tokens),
            sampling_params=SimpleNamespace(
                custom_params={"spec_capture": json.dumps(spec)}, max_new_tokens=0
            ),
            finished=lambda: True,
        )

    def admit(self, hs, req, lawful=None):
        proposal = hs.prepare(hs.s, req)
        L = proposal.max_prefix_len if lawful is None else lawful
        hs.after_match(hs.s, req, proposal, L)
        self.assertTrue(hs.reserve(hs.s, req, proposal, L))
        hs.commit(hs.s, req, proposal, L)
        return proposal, L

    def forward(self, hs, reqs, lengths, *, wait_materialize=False):
        aux, last, prefixes = [], [], []
        for req, length in zip(reqs, lengths):
            L = req._specforge_hs_plan.L
            rows = torch.arange(L * 2, (L + length) * 2, dtype=torch.float32).view(
                length, 2
            )
            aux.append(rows)
            last.append(rows + 1000)
            prefixes.append(L)
        batch = SimpleNamespace(reqs=reqs)
        forward = SimpleNamespace(
            extend_seq_lens_cpu=lengths,
            extend_prefix_lens_cpu=prefixes,
            forward_mode=SimpleNamespace(is_extend=lambda: True),
        )
        logits = SimpleNamespace(
            hidden_states=torch.cat(aux),
            last_hidden_states=torch.cat(last),
            hidden_states_token_indices=None,
        )
        output = hs.capture.observer.after_forward(
            batch, forward, logits, can_run_graph=True
        )
        with mock.patch.object(
            torch.Tensor, "to", side_effect=AssertionError("native D2H is duplicated")
        ):
            host = output.copy_to_host(
                lambda tensor: self.fail("HS must not call native copy_tensor")
            )
        if wait_materialize:
            self.spin(hs, lambda: all(job.materialize.done() for job in output.hs_jobs))
        host.consume(batch, [None] * len(reqs))
        return output

    def spin(self, hs, condition):
        deadline = time.monotonic() + 5
        while not condition():
            hs.poll(hs.s)
            if time.monotonic() > deadline:
                self.fail("HS pipeline did not make progress")
            time.sleep(0.001)
        hs.poll(hs.s)

    def test_native_complete_n_rows_from_nonaligned_prefix_and_loss_mask_independent_identity(
        self,
    ):
        hs = self.runtime(parallel=SimpleNamespace(tp_size=1, tp_rank=0))
        first = self.request(hs, "cold")
        self.admit(hs, first)
        self.forward(hs, [first], [8])
        self.spin(hs, lambda: hs.deferred[0][1].done())
        hs.deferred[0][1].result()
        cold = hs.capture.results[first.rid]
        self.assertEqual(cold["rank"], hs.tp_rank)
        second = self.request(hs, "warm", mask=0)
        proposal, L = self.admit(hs, second, lawful=3)
        self.assertEqual(proposal.max_prefix_len, 4)
        self.assertEqual(L, 3)
        self.forward(hs, [second], [5])
        self.spin(hs, lambda: hs.deferred[1][1].done())
        hs.deferred[1][1].result()
        warm = hs.capture.results[second.rid]
        self.assertEqual((warm["N"], warm["L"], warm["span"]), (8, 3, [3, 8]))
        values = hs.capture.sink._store.values
        for name in ("hidden_states", "target"):
            self.assertEqual(
                values[cold["features"][name]["key"]],
                values[warm["features"][name]["key"]],
            )
        evicted = self.request(hs, "evicted")
        proposal, _ = self.admit(hs, evicted, lawful=0)
        self.assertEqual(proposal.max_prefix_len, 4)
        self.forward(hs, [evicted], [8])
        self.spin(hs, lambda: hs.deferred[2][1].done())
        hs.deferred[2][1].result()
        cold_again = hs.capture.results[evicted.rid]
        self.assertEqual(
            (cold_again["H"], cold_again["L"], cold_again["span"]), (4, 0, [0, 8])
        )
        self.assertEqual(hs.controller.stats()["output_bytes"], 0)
        self.assertGreater(hs.cache.stats()["cache_owned_bytes"], 0)

    def test_cancel_waits_for_shared_sink_and_cannot_delete_sibling_attempt(self):
        gate = threading.Event()
        store = _Store(gate)
        hs = self.runtime(store=store)
        reqs = [self.request(hs, name) for name in ("cancel", "sibling")]
        for req in reqs:
            self.admit(hs, req)
        output = self.forward(hs, reqs, [8, 8], wait_materialize=True)
        first, sibling = output.hs_jobs
        hs.poll(hs.s)
        self.assertIs(first.sink, sibling.sink)
        self.assertIsNotNone(first.sink)
        self.assertEqual((first.batch_size, sibling.batch_size), (2, 2))
        try:
            self.spin(hs, store.entered.is_set)
            self.assertFalse(hs.deferred[0][1].done())
            self.assertFalse(hs.deferred[1][1].done())
            self.assertTrue(store.registered)
            held = first.sample
            hs.lifecycle(hs.s, reqs[0], "retract", first.execution)
            hs.deferred[0][1].cancel()
            retry = hs.prepare(hs.s, reqs[0])
            self.assertEqual(retry.max_prefix_len, 0)
            self.assertEqual(retry.identity[3], first.execution.execution_epoch + 1)
            hs.after_match(hs.s, reqs[0], retry, 0)
            self.assertFalse(hs.reserve(hs.s, reqs[0], retry, 0))
            hs.rollback(hs.s, reqs[0], retry, "old publication still active")
            self.assertTrue(hs.deferred[0][1].done())
            self.assertIs(first.sample, held)
            self.assertFalse(first.sink.done())
            self.assertGreater(hs.controller.stats()["output_bytes"], 0)
        finally:
            gate.set()
        first.sink.result(timeout=3)
        self.assertFalse(store.registered)
        self.assertFalse(hs.deferred[1][1].done())
        self.assertGreater(hs.controller.stats()["output_bytes"], 0)
        self.spin(hs, lambda: hs.deferred[1][1].done())
        hs.deferred[1][1].result()
        result = hs.capture.results[reqs[1].rid]
        self.assertTrue(
            all(meta["key"] in store.values for meta in result["features"].values())
        )
        self.spin(hs, lambda: not hs.jobs)
        cancelled = capture.request_spec(reqs[0])
        self.assertFalse(any(cancelled["attempt_id"] in key for key in store.values))
        self.assertEqual(hs.controller.stats()["output_bytes"], 0)
        self.admit(hs, reqs[0])
        hs.lifecycle(hs.s, reqs[0], "cancel", reqs[0]._specforge_hs_execution)

    def test_cache_off_preserves_attempt_keys_full_rows_and_zero_reuse(self):
        hs = self.runtime(cache=False)
        for sample in ("a", "b"):
            req = self.request(hs, sample)
            proposal, _ = self.admit(hs, req)
            self.assertEqual(proposal.max_prefix_len, 0)
            self.forward(hs, [req], [8])
            self.spin(hs, lambda: hs.deferred[-1][1].done())
            hs.deferred[-1][1].result()
            self.assertEqual(hs.capture.results[req.rid]["span"], [0, 8])
            self.assertEqual(hs.capture.results[req.rid]["rank"], hs.tp_rank)
        self.assertFalse(hs.capability()["cache_enabled"])
        self.assertEqual(hs.cache.stats()["cache_owned_bytes"], 0)

    def test_rollback_before_and_after_freeze_releases_only_its_candidate(self):
        hs = self.runtime()
        req = self.request(hs)
        sibling = self.request(hs, "sibling")
        sibling_proposal, _ = self.admit(hs, sibling)
        sibling_charge = hs.controller.stats()["output_bytes"]
        sibling_leases = hs.cache.stats()["active_leases"]
        proposal = hs.prepare(hs.s, req)
        hs.after_match(hs.s, req, proposal, 0)
        self.assertTrue(hs.reserve(hs.s, req, proposal, 0))
        hs.rollback(hs.s, req, proposal, "native-batch-allocation-failed")
        self.assertEqual(hs.controller.stats()["output_bytes"], sibling_charge)
        self.assertEqual(hs.cache.stats()["active_leases"], sibling_leases)
        next_proposal, _ = self.admit(hs, req)
        self.assertGreater(next_proposal.identity[3], proposal.identity[3])
        hs.rollback(hs.s, req, next_proposal, "peer-commit-failed")
        self.assertEqual(hs.controller.stats()["output_bytes"], sibling_charge)
        self.assertEqual(hs.cache.stats()["active_leases"], sibling_leases)
        hs.rollback(hs.s, sibling, sibling_proposal, "sibling cleanup")
