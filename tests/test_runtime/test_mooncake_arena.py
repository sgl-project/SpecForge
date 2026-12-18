"""Arena placement: captures read from capture-server arenas (no GPU).

Currently only online NVLink capture (MOONCAKE_PROTOCOL=nvlink) uses the
arena. A stub capture server returns the sink's arena result rows (object
addresses plus the control endpoint) and a fake TransferEngine reads those
addresses, so the real client stack runs end to end: adapter -> ref metadata ->
``MooncakeFeatureStore`` -> ``ArenaObjectClient`` reads and frees.
"""

import copy
import ctypes
import json
import socketserver
import threading
import time
import unittest
from dataclasses import replace
from unittest import mock

import torch

from specforge.config import Config
from specforge.inference.adapters.server_capture import SGLangServerCaptureAdapter
from specforge.runtime.data_plane.mooncake_arena import (
    REF_METADATA_KEY,
    ArenaObjectClient,
)
from specforge.runtime.data_plane.mooncake_store import (
    MOONCAKE_OBJECT_NOT_FOUND,
    MooncakeFeatureStore,
)
from specforge.training.disaggregated import _mooncake_store
from tests.test_runtime.test_server_capture import (
    _capture_schema,
    _eagle3_contract,
    _StubCaptureServer,
    _task,
)

SESSION = "capture-host:15459"


class _ServerArena:
    """The capture server's objects, keyed like the sink; frees arrive as JSON lines."""

    def __init__(self):
        self.objects = {}
        self.freed = []
        arena = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                for line in self.rfile:
                    keys = json.loads(line)
                    arena.freed.extend(keys)
                    for key in keys:
                        arena.objects.pop(key, None)

        self._server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.control = f"127.0.0.1:{self._server.server_address[1]}"

    def close(self):
        self._server.shutdown()
        self._server.server_close()

    def wait_freed(self, key, timeout=5.0):
        deadline = time.monotonic() + timeout
        while key not in self.freed and time.monotonic() < deadline:
            time.sleep(0.01)
        return key in self.freed

    def put_from(self, key, ptr, size, config=None):
        buffer = torch.empty(max(size, 1), dtype=torch.uint8)
        ctypes.memmove(buffer.data_ptr(), ptr, size)
        self.objects[key] = buffer
        return 0


class _ArenaCaptureServer(_StubCaptureServer):
    """Adds what the sink returns when it publishes into its arena."""

    def __call__(self, url, json_body, timeout):
        rows = super().__call__(url, json_body, timeout)
        for row in rows:
            # The stub wraps each result like the real server; unwrap it.
            (result,) = row["meta_info"]["spec_capture"]
            prefix = f"{result['store_id']}/{result['sample_id']}/g{result['gen']}"
            result["arena"] = {"session": SESSION, "control": self.backend.control}
            for name, meta in result["features"].items():
                meta["address"] = self.backend.objects[f"{prefix}/{name}"].data_ptr()
        return rows


class _FakeTransferEngine:
    def __init__(self):
        self.sessions = []

    def transfer_sync_read(self, session, ptr, address, nbytes):
        self.sessions.append(session)
        ctypes.memmove(ptr, address, nbytes)
        return 0


class ArenaObjectClientTest(unittest.TestCase):
    def setUp(self):
        self.arena = _ServerArena()
        self.addCleanup(self.arena.close)
        self.server = _ArenaCaptureServer(self.arena)
        self.client = ArenaObjectClient(local_hostname="127.0.0.1")
        self.addCleanup(self._close_client, self.client)
        self.controls = {"http://server:30000": self.arena.control}
        self.info_requests = []

        def server_info(url, **kwargs):
            self.info_requests.append(url)
            control = self.controls[url.removesuffix("/server_info")]
            response = mock.Mock()
            response.json.return_value = {
                "internal_states": [{"spec_capture_control": control}]
            }
            return response

        info_patcher = mock.patch("requests.get", side_effect=server_info)
        self.get_info = info_patcher.start()
        self.addCleanup(info_patcher.stop)
        self.engine = _FakeTransferEngine()
        patcher = mock.patch.object(
            ArenaObjectClient, "_transfer_engine", return_value=self.engine
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.store = MooncakeFeatureStore(store=self.client, store_id="run0")
        self.adapter = SGLangServerCaptureAdapter(
            "http://server:30000",
            self.store,
            run_id="run0",
            algorithm="eagle3",
            schema=_capture_schema("eagle3"),
            post_fn=self.server,
        )

    @staticmethod
    def _close_client(client):
        for connection in client._connections.values():
            connection.close()

    def _lose_response(self, task):
        def post_then_lose(*args, **kwargs):
            self.server(*args, **kwargs)
            raise TimeoutError("response lost after publication")

        with mock.patch.object(self.adapter, "post_fn", side_effect=post_then_lose):
            with self.assertRaises(TimeoutError):
                self.adapter.produce_refs([task], capture=_eagle3_contract())
        prefix = f"run0/{self.adapter._sample_id(task)}/g1/"
        keys = [key for key in self.arena.objects if key.startswith(prefix)]
        self.assertTrue(keys)
        return keys

    def _refs(self, *lengths):
        tasks = [_task(i, length) for i, length in enumerate(lengths)]
        return self.adapter.produce_refs(tasks, capture=_eagle3_contract())

    def test_reads_server_objects_and_frees_them_when_consumed(self):
        refs = self._refs(6, 9)
        for ref in refs:
            locator = ref.metadata[REF_METADATA_KEY]
            self.assertEqual(locator["session"], SESSION)
            self.assertEqual(set(locator["addresses"]), set(ref.feature_specs))
            out, handle = self.store.get(ref)
            for name, expected in self.server.expected[ref.sample_id].items():
                self.assertTrue(torch.equal(out[name], expected), name)
            self.store.release(handle)
            for name in ref.feature_specs:
                key = f"run0/{ref.sample_id}/g1/{name}"
                self.assertTrue(self.arena.wait_freed(key), key)
        self.assertEqual(set(self.engine.sessions), {SESSION})
        self.assertEqual(self.arena.objects, {})

    def test_unlocated_keys_are_freed_on_every_known_server(self):
        self._refs(4)
        self.assertEqual(self.client.remove("run0/lost/g1/hidden_state"), 0)
        self.assertTrue(self.arena.wait_freed("run0/lost/g1/hidden_state"))
        self.assertEqual(self.client.is_exist("run0/lost/g1/hidden_state"), 0)
        self.assertEqual(
            self.client.get_into("run0/lost/g1/hidden_state", 0, 8),
            MOONCAKE_OBJECT_NOT_FOUND,
        )

    def test_failed_free_stays_pending_until_a_retry_succeeds(self):
        (ref,) = self._refs(5)
        with mock.patch.object(
            ArenaObjectClient, "_send_free", side_effect=ConnectionResetError
        ):
            self.store.abort(ref.sample_id, reason="optimizer-boundary-durable-ack")
        self.assertEqual(self.store.health()["release_pending"], 1)
        self.assertTrue(self.arena.objects)
        report = self.store.retry_sample_removals([ref.sample_id])
        self.assertEqual(report["remaining_ids"], [])
        for name in ref.feature_specs:
            self.assertTrue(self.arena.wait_freed(f"run0/{ref.sample_id}/g1/{name}"))
        self.assertEqual(self.arena.objects, {})

    def test_server_writes_are_never_put_from_trainer_roles(self):
        with self.assertRaisesRegex(RuntimeError, "written by the capture server"):
            self.client.put_from("key", 0, 1)

    def test_first_lost_response_can_be_freed_without_a_ref(self):
        keys = self._lose_response(_task(0, 5))
        self.assertEqual(self.info_requests, ["http://server:30000/server_info"])
        self.assertEqual(self.store.discard_external_attempts(), 1)
        for key in keys:
            self.assertTrue(self.arena.wait_freed(key), key)
        self.assertEqual(self.arena.objects, {})
        self.assertEqual(self.store.health()["release_pending"], 0)

    def test_unlocated_failed_free_remains_pending_and_is_retried(self):
        task = _task(0, 5)
        keys = self._lose_response(task)
        with mock.patch.object(
            self.client, "_send_free", side_effect=ConnectionResetError
        ):
            self.store.discard_external_attempts()
            self.assertEqual(self.store.health()["release_pending"], 1)
            self.assertTrue(all(self.client.is_exist(key) for key in keys))
            # The final drain must not turn an unlocated key into confirmed absence.
            with self.assertRaises(RuntimeError):
                self.store.drain_pending_removals(max_attempts=1)
        report = self.store.retry_sample_removals([self.adapter._sample_id(task)])
        self.assertEqual(report["remaining_ids"], [])
        for key in keys:
            self.assertTrue(self.arena.wait_freed(key), key)
        self.assertEqual(self.arena.objects, {})

    def test_cross_server_retry_carries_all_attempts_to_the_trainer(self):
        task = _task(0, 5)
        keys = self._lose_response(task)
        other = _ServerArena()
        self.addCleanup(other.close)
        self.controls["http://other:30000"] = other.control
        adapter_b = SGLangServerCaptureAdapter(
            "http://other:30000",
            self.store,
            run_id="run0",
            algorithm="eagle3",
            schema=self.adapter.schema,
            post_fn=_ArenaCaptureServer(other),
        )
        (ref,) = adapter_b.produce_refs(
            [replace(task, attempt=1)], capture=_eagle3_contract()
        )
        self.assertEqual(
            set(ref.metadata[REF_METADATA_KEY]["controls"]),
            {self.arena.control, other.control},
        )
        # A separate trainer process has no producer-local attempt dictionary.
        trainer = ArenaObjectClient(local_hostname="trainer")
        self.addCleanup(self._close_client, trainer)
        trainer_store = MooncakeFeatureStore(store=trainer, store_id="run0")
        trainer_store.adopt(copy.deepcopy(ref))
        trainer_store.abort(ref.sample_id, reason="optimizer-boundary-durable-ack")
        for key in keys:
            self.assertTrue(self.arena.wait_freed(key), key)
            self.assertTrue(other.wait_freed(key), key)
        self.assertEqual(self.arena.objects, {})
        self.assertEqual(other.objects, {})

    def test_partial_free_retries_all_possible_locations(self):
        key = "run0/lost/g1/hidden_state"
        self.client._controls.update({"a:1", "b:2"})
        with mock.patch.object(
            self.client, "_send_free", side_effect=[None, ConnectionResetError]
        ):
            self.assertEqual(self.client.remove(key), -1)
        self.assertEqual(self.client.is_exist(key), 1)
        with mock.patch.object(self.client, "_send_free") as send:
            self.assertEqual(self.client.remove(key), 0)
            self.assertEqual(
                send.call_args_list, [mock.call("a:1", [key]), mock.call("b:2", [key])]
            )
        self.assertEqual(self.client.is_exist(key), 0)

    def test_unknown_destination_is_not_successfully_removed(self):
        self.assertEqual(self.client.remove("unknown"), -1)
        self.assertEqual(self.client.is_exist("unknown"), 1)

    def test_discovery_failure_prevents_capture_writes(self):
        response = mock.Mock()
        response.json.return_value = {"internal_states": [{}]}
        self.get_info.side_effect = None
        self.get_info.return_value = response
        with mock.patch.object(self.adapter, "post_fn") as post:
            with self.assertRaisesRegex(RuntimeError, "spec_capture_control"):
                self._refs(4)
            post.assert_not_called()
        self.assertEqual(self.arena.objects, {})
        self.assertEqual(self.store.discard_external_attempts(), 0)

    def test_control_discovery_is_cached_between_capture_batches(self):
        self._refs(4)
        self.adapter.produce_refs([_task(1, 5)], capture=_eagle3_contract())
        self.assertEqual(self.info_requests, ["http://server:30000/server_info"])

    def test_close_closes_and_clears_control_connections(self):
        (ref,) = self._refs(4)
        self.store.abort(ref.sample_id, reason="done")
        connections = list(self.client._connections.values())
        self.assertEqual(len(connections), 1)
        self.assertNotEqual(connections[0].fileno(), -1)

        self.assertEqual(self.client.close(), 0)
        self.assertEqual(self.client._connections, {})
        self.assertEqual(connections[0].fileno(), -1)
        # Idempotent second close
        self.assertEqual(self.client.close(), 0)

    def test_remove_after_close_does_not_reopen_control_socket(self):
        (ref,) = self._refs(4)
        self.assertEqual(self.client.close(), 0)
        key = f"run0/{ref.sample_id}/g1/hidden_state"
        self.assertEqual(self.client.remove(key), -1)
        self.assertEqual(self.client._connections, {})

    def test_aborted_nvlink_read_defers_arena_free_and_leaves_no_stale_routes(self):
        (ref,) = self._refs(5)
        feature_name = next(iter(ref.feature_specs))
        in_read = threading.Event()
        release_read = threading.Event()

        def blocking_read(session, ptr, address, nbytes):
            in_read.set()
            release_read.wait(timeout=5.0)
            ctypes.memmove(ptr, address, nbytes)
            return 0

        errors = []

        def reader():
            try:
                self.store.get(ref, names=[feature_name])
            except BaseException as exc:
                errors.append(exc)

        with mock.patch.object(
            self.engine, "transfer_sync_read", side_effect=blocking_read
        ):
            thread = threading.Thread(target=reader, daemon=True)
            thread.start()
            self.assertTrue(in_read.wait(timeout=2.0))
            self.store.abort(ref.sample_id, reason="aborted-during-read")
            # Physical free is deferred while the read is still using the arena span.
            key = f"run0/{ref.sample_id}/g1/{feature_name}"
            self.assertIn(key, self.arena.objects)
            release_read.set()
            thread.join(timeout=2.0)

        self.assertFalse(thread.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], KeyError)
        # Once the read exits, deferred reclamation frees the server arena and routing entries.
        for name in ref.feature_specs:
            self.assertTrue(self.arena.wait_freed(f"run0/{ref.sample_id}/g1/{name}"))
        self.assertEqual(self.arena.objects, {})
        self.assertEqual(self.client._objects, {})
        self.assertEqual(self.client._object_controls, {})

        # A subsequent get() after abort must not repopulate arena routing entries.
        with self.assertRaises(KeyError):
            self.store.get(ref)
        self.assertEqual(self.client._objects, {})
        self.assertEqual(self.client._object_controls, {})

    def test_retire_local_clears_follower_routing_without_freeing_server_arena(self):
        (ref,) = self._refs(6)
        leader_client = ArenaObjectClient(local_hostname="127.0.0.1")
        follower_client = ArenaObjectClient(local_hostname="127.0.0.1")
        self.addCleanup(self._close_client, leader_client)
        self.addCleanup(self._close_client, follower_client)
        leader_store = MooncakeFeatureStore(
            store=leader_client, store_id="run0", retain_on_release=True
        )
        follower_store = MooncakeFeatureStore(
            store=follower_client, store_id="run0", retain_on_release=True
        )

        for store in (leader_store, follower_store):
            out, handle = store.get(ref)
            for name, expected in self.server.expected[ref.sample_id].items():
                self.assertTrue(torch.equal(out[name], expected), name)
            store.release(handle)

        self.assertTrue(follower_client._objects)
        self.assertTrue(follower_client._object_controls)
        self.assertEqual(follower_store.health()["resident_samples"], 1)

        follower_store.retire_local(
            ref.sample_id, reason="optimizer-boundary-durable-ack"
        )
        self.assertEqual(follower_store.health()["resident_samples"], 0)
        self.assertEqual(follower_client._objects, {})
        self.assertEqual(follower_client._object_controls, {})
        self.assertEqual(self.arena.freed, [])
        self.assertTrue(self.arena.objects)

        with self.assertRaises(KeyError):
            follower_store.get(ref)
        self.assertEqual(follower_client._objects, {})
        self.assertEqual(follower_client._object_controls, {})

        leader_store.abort(ref.sample_id, reason="optimizer-boundary-durable-ack")
        for name in ref.feature_specs:
            self.assertTrue(self.arena.wait_freed(f"run0/{ref.sample_id}/g1/{name}"))
        self.assertEqual(self.arena.objects, {})
        self.assertEqual(leader_client._objects, {})
        self.assertEqual(leader_client._object_controls, {})


class ArenaStoreFactoryTest(unittest.TestCase):
    def _cfg(self, receive_buffers):
        return Config.model_validate(
            {
                "draft": "specforge/config/draft/presets/llama3-8B-eagle3.yaml",
                "model": {"target_model_path": "target"},
                "data": {"prompts_path": "prompts.jsonl"},
                "deployment": {
                    "mode": "disaggregated",
                    "disaggregated": {
                        "control_dir": "/control",
                        "backend": "mooncake",
                        "server_urls": ["http://capture:30000"],
                        "receive_buffers": receive_buffers,
                    },
                },
            }
        )

    def test_nvlink_uses_device_receives_and_needs_no_store_endpoints(self):
        env = {"MOONCAKE_PROTOCOL": "nvlink", "MOONCAKE_LOCAL_HOSTNAME": "10.0.0.2"}
        with mock.patch.dict("os.environ", env, clear=True):
            store = _mooncake_store(self._cfg("cuda"))
            self.assertIsInstance(store._store, ArenaObjectClient)
            self.assertEqual(store.receive_buffers, "cuda")
            self.assertTrue(store._close_store)
            with mock.patch.object(store._store, "close", return_value=0) as close_mock:
                store.close()
                close_mock.assert_called_once_with()
            with self.assertRaisesRegex(ValueError, "receive_buffers=cuda"):
                _mooncake_store(self._cfg("pinned"))


if __name__ == "__main__":
    unittest.main()
