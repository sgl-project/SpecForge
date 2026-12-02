import unittest
from unittest import mock

import torch

from specforge.runtime.data_plane.mooncake_store import MooncakeFeatureStore
from tests.test_runtime.capture_fixtures import TransferServer
from tests.test_runtime.test_server_capture import (
    _eagle3_contract,
    _FakeMooncakeStore,
    _task,
)


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.backend = _FakeMooncakeStore()
        self.server = TransferServer(self.backend)
        self.producer = MooncakeFeatureStore(store=self.backend, store_id="run0")
        self.adapter = self.server.adapter(self.producer)

    def test_cached_capability_and_zero_consumer_rpc(self):
        contract = _eagle3_contract()
        tasks = [_task(0, 5), _task(1, 7), _task(2, 9)]
        tasks[0].metadata["num_tokens"] = 99
        refs = self.adapter.produce_refs(tasks[:2], capture=contract)
        refs += self.adapter.produce_refs(tasks[2:], capture=contract)
        self.assertEqual([r.num_tokens for r in refs], [5, 7, 9])
        self.assertEqual(self.server.calls, ["capability", "generate", "generate"])
        consumer = MooncakeFeatureStore(store=self.backend, store_id="run0")
        with mock.patch(
            "requests.Session.request", side_effect=AssertionError("unexpected HTTP")
        ):
            for ref in refs:
                self.assertEqual(ref.feature_keys, ref.metadata["physical_keys"])
                tensors, handle = consumer.get(ref)
                expected = self.server.stub.expected[ref.sample_id]
                for name in ref.feature_keys:
                    torch.testing.assert_close(
                        tensors[name], expected[name], rtol=0, atol=0
                    )
                consumer.release(handle)
            consumer.drain_pending_removals(retry_interval_s=0)
        self.assertFalse(self.backend._d)

    def test_independent_attempts_have_disjoint_keys(self):
        (first,) = self.adapter.produce_refs([_task(0, 5)], capture=_eagle3_contract())
        other_store = MooncakeFeatureStore(store=self.backend, store_id="run0")
        (second,) = self.server.adapter(other_store).produce_refs(
            [_task(0, 5)], capture=_eagle3_contract()
        )
        self.assertTrue(
            set(first.feature_keys.values()).isdisjoint(second.feature_keys.values())
        )
        self.producer.abort_ref(first)
        self.assertEqual(set(self.backend._d), set(second.feature_keys.values()))
        other_store.abort_ref(second)
        self.assertFalse(self.backend._d)
