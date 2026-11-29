"""Late online refs keep their exact objects until the consumer has drained."""

import tempfile
import unittest
from pathlib import Path

from specforge.runtime.contracts import FeatureSpec, SampleRef
from specforge.runtime.data_plane.mooncake_store import MooncakeFeatureStore
from specforge.runtime.data_plane.streaming_ref_channel import StreamingRefChannel
from specforge.training.disaggregated import _cleanup_online_published_refs
from tests.test_runtime.test_server_capture import _FakeMooncakeStore


class TerminalCleanupTests(unittest.TestCase):
    def test_completed_channel_removes_only_the_published_attempt(self):
        backend = _FakeMooncakeStore()
        store = MooncakeFeatureStore(store_id="run", store=backend)
        keys = {"hidden": "run/late/g1/attempt/epoch/first/hidden"}
        other_key = "run/late/g1/attempt/epoch/second/hidden"
        backend._d.update({keys["hidden"]: b"first", other_key: b"second"})
        ref = SampleRef(
            "late",
            "run",
            "task",
            "mooncake://run/late",
            keys,
            {"hidden": FeatureSpec("hidden", (1, 1), "uint8")},
            "dflash",
            num_tokens=1,
            estimated_bytes=1,
            metadata={"generation": 1, "physical_keys": keys},
        )
        with tempfile.TemporaryDirectory() as directory:
            channel = StreamingRefChannel(str(Path(directory) / "refs"))
            store.adopt(ref)
            channel.publish(ref)
            store.forget_published(ref)
            self.assertEqual(store.health()["resident_bytes"], 0)
            self.assertIn(keys["hidden"], backend._d)
            channel.close()
            channel.mark_consumer_done()
            _cleanup_online_published_refs(store, channel)
            _cleanup_online_published_refs(store, channel)
        self.assertEqual(backend._d, {other_key: b"second"})
        store.close()
