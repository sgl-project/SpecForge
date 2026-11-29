"""Plugin sink buffer registration, publication and arena lifecycle."""

from __future__ import annotations

import ctypes
import socket
import sys
import threading
import time
import types
import unittest
from contextlib import nullcontext
from unittest import mock

import torch
from specforge_sglang_capture import sink


class _BufferStore:
    def __init__(self, *, device=False, register_status=0):
        self.device = device
        self.register_status = register_status
        self.registrations = []
        self.unregistered = []
        self.values = {}

    def register_buffer(self, ptr, size):
        self.registrations.append((ptr, size))
        return self.register_status

    def unregister_buffer(self, ptr):
        self.unregistered.append(ptr)
        return 0

    def batch_put_from(self, keys, pointers, sizes, config):
        for key, ptr, size in zip(keys, pointers, sizes):
            if self.device:
                pointer = types.SimpleNamespace(
                    __cuda_array_interface__={
                        "shape": (size,),
                        "typestr": "|u1",
                        "data": (ptr, False),
                        "version": 3,
                    }
                )
                self.values[key] = (
                    torch.as_tensor(pointer, device="cuda").cpu().numpy().tobytes()
                )
            else:
                self.values[key] = ctypes.string_at(ptr, size)
        return [0] * len(keys)


class SpecCaptureSinkTest(unittest.TestCase):
    def setUp(self):
        self.module = sink
        self.sink = self.module.SpecCaptureSink()
        self.addCleanup(self.sink._executor.shutdown)
        self.env = mock.patch.dict(
            "os.environ",
            {"SGLANG_SPEC_CAPTURE_GPU_PUT": "0", "MOONCAKE_PROTOCOL": "rdma"},
        )
        self.env.start()
        self.addCleanup(self.env.stop)

    def _request(self, sample_id):
        return types.SimpleNamespace(
            spec_capture={
                "store_id": "test",
                "sample_id": sample_id,
                "features": {"aux": "hidden_states"},
            },
        )

    def test_batch_views_register_their_shared_storage_once(self):
        backing = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        store = self.sink._store = _BufferStore()
        self.sink.submit_samples(
            [
                (self._request("a").spec_capture, backing[:2], None),
                (self._request("b").spec_capture, backing[2:], None),
            ]
        ).result(timeout=5)
        self.assertEqual(
            store.registrations, [(backing.data_ptr(), backing.numel() * 4)]
        )
        self.assertEqual(store.unregistered, [backing.data_ptr()])
        self.assertEqual(
            store.values["test/a/g1/hidden_states"], backing[:2].numpy().tobytes()
        )
        self.assertEqual(
            store.values["test/b/g1/hidden_states"], backing[2:].numpy().tobytes()
        )

    def test_attempt_keys_are_returned_and_cancelled_independently(self):
        store = self.sink._store = _BufferStore()

        def remove(key, *, force):
            del store.values[key]
            return 0

        store.remove = remove
        attempts = [
            dict(
                self._request("shared").spec_capture,
                object_key_layout="attempt-v1",
                server_epoch="epoch",
                attempt_id=attempt,
            )
            for attempt in ("first", "second")
        ]
        tensor = torch.ones(2, 4)
        results = self.sink.submit_samples(
            [(spec, tensor, None) for spec in attempts]
        ).result(timeout=5)
        keys = [result["features"]["hidden_states"]["key"] for result in results]
        self.assertEqual(
            keys,
            [
                "test/shared/g1/attempt/epoch/first/hidden_states",
                "test/shared/g1/attempt/epoch/second/hidden_states",
            ],
        )
        self.sink.discard_sample(attempts[0]).result(timeout=5)
        self.assertEqual(set(store.values), {keys[1]})

    def test_hs_startup_rejects_mooncake_without_hard_pin(self):
        store_module = types.SimpleNamespace(ReplicateConfig=types.SimpleNamespace)
        with mock.patch.dict(sys.modules, {"mooncake.store": store_module}):
            with self.assertRaisesRegex(RuntimeError, "requires Mooncake hard-pin"):
                self.sink.enable_hard_pin()
        self.assertIsNone(self.sink._store)

    def test_hs_native_failure_stops_writer_without_unregistering_sources(self):
        store = self.sink._store = _BufferStore()
        self.sink.require_hard_pin = True
        spec = self._request("a").spec_capture
        sample = [(spec, torch.ones(2, 4), None)]
        with mock.patch.object(store, "batch_put_from", return_value=[-800]):
            future = self.sink.submit_samples(sample)
            with self.assertRaisesRegex(RuntimeError, "-800"):
                future.result(timeout=5)
        self.assertTrue(store.registrations)
        self.assertFalse(store.unregistered)
        with self.assertRaisesRegex(RuntimeError, "writer failed"):
            self.sink.submit_samples(sample)

    def test_external_gpu_put_rejects_tcp(self):
        with mock.patch.dict(
            "os.environ",
            {"SGLANG_SPEC_CAPTURE_GPU_PUT": "1", "MOONCAKE_PROTOCOL": "tcp"},
        ):
            with self.assertRaisesRegex(ValueError, "requires MOONCAKE_PROTOCOL=rdma"):
                self.module.gpu_put_enabled()

    def test_default_publication_requires_cuda_and_rdma(self):
        for protocol in ("tcp", "rdma"):
            for cuda_version in (None, "13.0"):
                for available in (False, True):
                    with self.subTest(
                        protocol=protocol, cuda=cuda_version, available=available
                    ):
                        with (
                            mock.patch.dict(
                                "os.environ",
                                {"MOONCAKE_PROTOCOL": protocol},
                                clear=True,
                            ),
                            mock.patch.object(torch.version, "cuda", cuda_version),
                            mock.patch.object(
                                torch.cuda, "is_available", return_value=available
                            ),
                        ):
                            self.assertEqual(
                                self.module.gpu_put_enabled(),
                                protocol == "rdma"
                                and cuda_version is not None
                                and available,
                            )

    def test_explicit_host_publication_overrides_the_rdma_default(self):
        with (
            mock.patch.object(torch.version, "cuda", "13.0"),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
        ):
            self.assertFalse(self.module.gpu_put_enabled())

    def test_arena_size_is_required(self):
        with mock.patch.dict("os.environ", {"MOONCAKE_PROTOCOL": "nvlink"}, clear=True):
            with self.assertRaisesRegex(ValueError, "SGLANG_SPEC_CAPTURE_ARENA_BYTES"):
                self.module.NvlinkArena(torch.device("cpu"))

    def test_control_is_discoverable_before_any_gpu_allocation(self):
        with mock.patch.dict("os.environ", {"MOONCAKE_PROTOCOL": "nvlink"}, clear=True):
            with mock.patch.object(self.module, "NvlinkArena") as arena:
                control = self.sink.control_endpoint()
                self.addCleanup(self.sink._control_listener.close)
                self.assertEqual(self.sink.control_endpoint(), control)
                self.assertGreater(int(control.rsplit(":", 1)[1]), 0)
                self.assertIsNone(self.sink._nvlink)
                arena.assert_not_called()

    def test_nvlink_always_publishes_device_memory(self):
        with mock.patch.dict("os.environ", {"MOONCAKE_PROTOCOL": "nvlink"}, clear=True):
            self.assertTrue(self.module.gpu_put_enabled())
            with mock.patch.dict("os.environ", {"SGLANG_SPEC_CAPTURE_GPU_PUT": "0"}):
                with self.assertRaisesRegex(ValueError, "conflicts"):
                    self.module.gpu_put_enabled()

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_nvlink_publishes_addresses_into_the_arena(self):
        backing = torch.zeros(1 << 20, dtype=torch.uint8, device="cuda")
        engine = types.SimpleNamespace(
            initialize=lambda *args: 0,
            get_rpc_port=lambda: 15459,
            allocate_managed_buffer=lambda size: backing.data_ptr(),
        )
        mooncake = types.ModuleType("mooncake.engine")
        mooncake.TransferEngine = lambda: engine
        env = {
            "MOONCAKE_PROTOCOL": "nvlink",
            "MOONCAKE_LOCAL_HOSTNAME": "127.0.0.1",
            "SGLANG_SPEC_CAPTURE_ARENA_BYTES": str(backing.numel()),
        }
        spec = dict(self._request("nv").spec_capture)
        spec["features"] = {"aux": "hidden_states", "last_hidden": "target"}
        spec["passthrough"] = [
            {"name": "input_ids", "data": [3, 1, 2], "shape": [1, 3], "dtype": "int64"}
        ]
        aux = torch.randn(3, 8, device="cuda", dtype=torch.bfloat16)
        last = torch.randn(3, 4, device="cuda")
        with (
            mock.patch.dict("os.environ", env, clear=True),
            mock.patch.dict(sys.modules, {"mooncake.engine": mooncake}),
        ):
            control = self.sink.control_endpoint()
            listener = self.sink._control_listener
            (result,) = self.sink.put_samples([(spec, aux, last)])
        self.assertEqual(result["arena"]["control"], control)
        self.assertIs(self.sink._nvlink._listener, listener)
        self.assertEqual(result["arena"]["session"], "127.0.0.1:15459")
        expected = {
            "hidden_states": aux.unsqueeze(0),
            "target": last.unsqueeze(0),
            "input_ids": torch.tensor([[3, 1, 2]], device="cuda"),
        }
        for name, tensor in expected.items():
            offset = result["features"][name]["address"] - backing.data_ptr()
            nbytes = tensor.numel() * tensor.element_size()
            self.assertTrue(
                torch.equal(
                    backing[offset : offset + nbytes],
                    tensor.reshape(-1).view(torch.uint8),
                ),
                name,
            )
        arena = self.sink._nvlink
        self.addCleanup(_close_arena, arena)
        host, port = result["arena"]["control"].rsplit(":", 1)
        with socket.create_connection((host, int(port)), timeout=5) as client:
            client.sendall(b'["test/nv/g1/target", "missing"]\n')
            self.assertEqual(_receive_frees(arena, 1), 1)
        self.assertEqual(arena.health()["objects"], 2)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_gpu_registration_failure_prevents_publication(self):
        store = self.sink._store = _BufferStore(device=True, register_status=-600)
        with mock.patch.dict("os.environ", {"SGLANG_SPEC_CAPTURE_GPU_PUT": "1"}):
            with self.assertRaisesRegex(RuntimeError, "registration failed"):
                self.sink.put_samples(
                    [
                        (
                            self._request("gpu").spec_capture,
                            torch.ones(2, 4, device="cuda"),
                            None,
                        )
                    ]
                )
        self.assertEqual(store.values, {})
        self.assertEqual(store.unregistered, [])


def _receive_frees(arena, expected, timeout=5.0):
    """Drain the arena's control connections until ``expected`` frees land."""
    freed, deadline = 0, time.monotonic() + timeout
    while freed < expected and time.monotonic() < deadline:
        freed += arena.receive_frees(timeout=0.1)
    return freed


def _close_arena(arena):
    for peer in arena._peers:
        peer.close()
    arena._listener.close()


class NvlinkArenaTest(unittest.TestCase):
    """Allocation and the free protocol, without CUDA or Mooncake."""

    def setUp(self):
        self.module = sink
        self.arena = object.__new__(self.module.NvlinkArena)
        self.arena.capacity = 4096
        self.arena._spans = [(0, 4096)]
        self.arena._objects = {}
        self.arena._listener = socket.create_server(("127.0.0.1", 0))
        self.arena._listener.setblocking(False)
        self.arena._peers = {}
        self.addCleanup(_close_arena, self.arena)
        self.control = self.arena._listener.getsockname()

    def _allocate(self, key, nbytes):
        return self.arena._allocate(
            key, nbytes, deadline=time.monotonic() + self.arena._WAIT_S
        )

    def test_freed_space_is_reused_and_coalesced(self):
        sizes = (("a", 100), ("b", 1000), ("c", 1))
        offsets = [self._allocate(key, n) for key, n in sizes]
        self.assertEqual(offsets, [0, 512, 1536])
        with self.assertRaisesRegex(RuntimeError, "already exists"):
            self._allocate("a", 1)
        self.assertEqual(self.arena.free(["a", "c", "missing"]), 2)
        self.assertEqual(self._allocate("d", 512), 0)
        self.assertEqual(self.arena.free(["b", "d"]), 2)
        self.assertEqual(self.arena._spans, [(0, 4096)])

    def test_a_full_arena_waits_for_frees_then_fails(self):
        self._allocate("all", 4096)

        def free_later():
            with socket.create_connection(self.control, timeout=5) as client:
                time.sleep(0.1)
                client.sendall(b'["all"]\n')

        threading.Thread(target=free_later, daemon=True).start()
        self.assertEqual(self._allocate("next", 4096), 0)
        self.arena._WAIT_S = 0.05
        with self.assertRaisesRegex(MemoryError, "no room"):
            self._allocate("more", 1)

    def test_frees_arrive_as_json_lines_across_reads(self):
        for key in ("k1", "k2", "k3"):
            self._allocate(key, 10)
        with socket.create_connection(self.control, timeout=5) as client:
            client.sendall(b'["k1", "unknown"]\n["k')
            self.assertEqual(_receive_frees(self.arena, 1), 1)
            client.sendall(b'2"]\n')
            self.assertEqual(_receive_frees(self.arena, 1), 1)
        self.assertEqual(set(self.arena._objects), {"k3"})
        self.arena.receive_frees(timeout=0.1)  # the closed connection is dropped
        self.assertEqual(self.arena._peers, {})

    def test_invalid_free_messages_do_not_drop_following_valid_messages(self):
        self._allocate("keep", 512)
        invalid = (
            b"not-json",
            b"\xff",
            b"null",
            b'"keep"',
            b"{}",
            b'["keep", 1]',
            b'["keep", []]',
        )
        with socket.create_connection(self.control, timeout=5) as client:
            for line in invalid:
                with self.subTest(line=line):
                    self._allocate("release", 512)
                    client.sendall(line + b'\n["release"]\n')
                    with self.assertLogs(self.module.logger, level="WARNING"):
                        self.assertEqual(_receive_frees(self.arena, 1), 1)
                    self.assertEqual(set(self.arena._objects), {"keep"})

    def test_publish_shares_one_deadline_and_rolls_back_on_timeout(self):
        self._allocate("old-a", 2048)
        self._allocate("old-b", 2048)
        self.arena._base = 0
        self.arena._bytes = torch.zeros(4096, dtype=torch.uint8)
        self.arena._stream = mock.Mock()
        now = [0.0]
        releases = [(20.0, "old-a"), (40.0, "old-b")]
        waits = []

        def receive_frees(timeout=0.0):
            if not timeout:
                return 0
            waits.append(timeout)
            release_at, key = releases[0]
            if release_at <= now[0] + timeout:
                now[0] = release_at
                releases.pop(0)
                return self.arena.free([key])
            now[0] += timeout
            return 0

        with (
            mock.patch.object(
                self.module.time, "monotonic", side_effect=lambda: now[0]
            ),
            mock.patch.object(self.arena, "receive_frees", side_effect=receive_frees),
            mock.patch.object(torch.cuda, "stream", return_value=nullcontext()),
        ):
            with self.assertRaisesRegex(MemoryError, "batch deadline"):
                self.arena.publish(
                    ["new-a", "new-b"],
                    [torch.ones(2048, dtype=torch.uint8) for _ in range(2)],
                    [],
                )
        self.assertEqual(now[0], 30.0)
        self.assertEqual(waits, [30.0, 10.0])
        self.assertEqual(self.arena._objects, {"old-b": (2048, 2048)})
        self.assertEqual(self.arena._spans, [(0, 2048)])
        self.arena._stream.synchronize.assert_called_once_with()
