"""vLLM extract_hidden_states files -> offline records, without a GPU server."""

import fcntl
import gzip
import json
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import torch
from safetensors.torch import save_file

from scripts.prepare_hidden_states import (
    HiddenStatesGenerator,
    build_capture_client,
    parse_args,
    resolve_offline_capture_plan,
)
from specforge.algorithms.common.providers import OfflineCaptureLayout
from specforge.offline_capture import (
    VllmOfflineCaptureClient,
    validate_vllm_capture_support,
    vllm_server_args,
)
from specforge.offline_capture.vllm_client import vllm_aux_layer_ids
from tests.test_algorithms.fixtures import builtin_algorithm_registry

REPO_ROOT = Path(__file__).resolve().parents[2]
LAYERS = [1, 3]
HIDDEN = 4


def _layout(strategy):
    return (
        builtin_algorithm_registry()
        .resolve(strategy)
        .providers.offline_for("text")
        .capture_layout
    )


def _hidden(ids):
    # Distinct values per (token, layer, channel) to check the flattening order.
    n = len(ids) * len(LAYERS) * HIDDEN
    return torch.arange(n, dtype=torch.float32).reshape(len(ids), len(LAYERS), HIDDEN)


class FakeVllmServer:
    """Writes connector-format files like ExampleHiddenStatesConnector."""

    def __init__(self, directory):
        self.directory = directory
        self.requests = []
        self.request_urls = []
        self._lock = threading.Lock()
        self.fail_on = None
        self.token_offset = 0
        self.layers = len(LAYERS)
        self.max_model_len = 4096

    def models(self, url, timeout):
        return {
            "data": [
                {
                    "id": f"served-{url}",
                    "root": "target",
                    "max_model_len": self.max_model_len,
                }
            ]
        }

    def post(self, url, body, timeout):
        with self._lock:
            self.requests.append(body)
            self.request_urls.append(url)
            req_id = len(self.requests)
        ids = body["prompt"]
        if self.fail_on is not None and ids == self.fail_on:
            raise TimeoutError("lost response")
        path = os.path.join(self.directory, f"req-{req_id}.safetensors")
        hidden = _hidden(ids)[:, : self.layers].contiguous()
        tokens = torch.tensor(ids, dtype=torch.long) + self.token_offset
        lock_file = open(path + ".lock", "w")
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            save_file({"hidden_states": hidden, "token_ids": tokens}, path)
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)
            lock_file.close()
        return {"kv_transfer_params": {"hidden_states_path": path}}

    def files(self):
        return sorted(os.listdir(self.directory))


class VllmOfflineCaptureTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.server = FakeVllmServer(self.tmp.name)

    def client(self, strategy="dflash", urls=("http://vllm",), **overrides):
        self.layout = overrides.pop("layout", _layout(strategy))
        kwargs = dict(
            target_model_path="target",
            capture_layers=LAYERS,
            layout=self.layout,
            target_hidden_size=HIDDEN,
            models_fn=self.server.models,
            post_fn=self.server.post,
        )
        kwargs.update(overrides)
        client = VllmOfflineCaptureClient(list(urls), **kwargs)
        self.addCleanup(client.close)
        return client

    @staticmethod
    def rows():
        return [
            {
                "input_ids": [1, 2, 3, 0],
                "attention_mask": [1, 1, 1, 0],
                "loss_mask": [0, 1, 1, 0],
            },
            {"input_ids": [4, 5], "attention_mask": [1, 1], "loss_mask": [1, 1]},
        ]

    def test_layer_ids_follow_the_sglang_convention_and_require_strict_order(self):
        self.assertEqual(vllm_aux_layer_ids([1, 9, 17]), [2, 10, 18])
        flags = vllm_server_args([1, 9], "/dev/shm/hs")
        speculative = json.loads(flags[flags.index("--speculative-config") + 1])
        transfer = json.loads(flags[flags.index("--kv-transfer-config") + 1])
        self.assertEqual(speculative["method"], "extract_hidden_states")
        self.assertEqual(
            speculative["draft_model_config"]["hf_config"][
                "eagle_aux_hidden_state_layer_ids"
            ],
            [2, 10],
        )
        self.assertEqual(transfer["kv_connector"], "ExampleHiddenStatesConnector")
        self.assertEqual(
            transfer["kv_connector_extra_config"]["shared_storage_path"], "/dev/shm/hs"
        )
        self.assertNotIn("--served-model-name", flags)
        named = vllm_server_args([1], "/dev/shm/hs", served_model_name="Qwen/Qwen3-4B")
        self.assertEqual(named[:2], ["--served-model-name", "Qwen/Qwen3-4B"])
        for invalid in ([], [-1], [3, 1], [2, 2]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                vllm_aux_layer_ids(invalid)
            with self.subTest(client_invalid=invalid), self.assertRaises(ValueError):
                self.client(capture_layers=invalid)

    def test_algorithms_round_trip_and_resume(self):
        for strategy in ("dflash", "domino"):
            for compress in (False, True):
                with (
                    self.subTest(strategy=strategy, compress=compress),
                    tempfile.TemporaryDirectory() as directory,
                ):
                    client = self.client(strategy)
                    with HiddenStatesGenerator(
                        client, self.layout, compress=compress, io_queue_size=1
                    ) as generator:
                        generator.generate([self.rows()], directory, start_idx=7)
                        calls = len(self.server.requests)
                        generator.generate([self.rows()], directory, start_idx=7)
                        self.assertEqual(len(self.server.requests), calls)
                    self.assertEqual(
                        {tuple(r["prompt"]) for r in self.server.requests[-2:]},
                        {(1, 2, 3), (4, 5)},
                    )
                    self.assertTrue(
                        all(r["max_tokens"] == 1 for r in self.server.requests)
                    )
                    self.assertEqual(
                        self.server.requests[-1]["model"], "served-http://vllm"
                    )
                    files = sorted(Path(directory).rglob("data_*"))
                    self.assertEqual(len(files), 2)
                    for path, ids in zip(files, ([1, 2, 3], [4, 5])):
                        with (
                            gzip.open(path, "rb") if compress else path.open("rb")
                        ) as source:
                            record = torch.load(source, weights_only=True)
                        self.assertEqual(set(record), set(self.layout.output_names))
                        self.assertEqual(record["input_ids"].tolist(), ids)
                        aux = record[self.layout.aux_feature]
                        self.assertEqual(aux.shape, (1, len(ids), len(LAYERS) * HIDDEN))
                        # Layers are concatenated in capture order per token.
                        expected = _hidden(ids).reshape(1, len(ids), -1)
                        self.assertTrue(torch.equal(aux, expected))
                    # Connector files and locks are deleted after reading.
                    self.assertEqual(self.server.files(), [])

    def test_multi_server_urls_share_rows_within_each_batch(self):
        urls = ("http://vllm-0", "http://vllm-1")
        client = self.client(urls=urls)
        with client.capture_rows([[1, 2], [3, 4], [5, 6]], sample_ids=[0, 1, 2]) as out:
            self.assertEqual(len(out), 3)
        self.assertEqual(
            sorted(self.server.request_urls),
            ["http://vllm-0", "http://vllm-0", "http://vllm-1"],
        )
        # Next batch rotates starting at server 1 so load stays balanced.
        self.server.request_urls.clear()
        with client.capture_rows([[7, 8]], sample_ids=[3]):
            pass
        self.assertEqual(self.server.request_urls, ["http://vllm-1"])
        self.assertEqual(self.server.files(), [])

    def test_unsupported_layouts_and_hidden_sources_are_rejected(self):
        for strategy in ("eagle3", "dspark"):
            with self.subTest(strategy=strategy):
                with self.assertRaisesRegex(ValueError, "SGLang capture plugin"):
                    self.client(strategy)

        dmtp_layout = OfflineCaptureLayout(
            capture_method="dflash",
            aux_feature="hidden_states",
            last_hidden_feature=None,
            passthrough=(("input_ids", "input_ids"), ("loss_mask", "loss_mask")),
            mtp_hidden_feature="mtp_hidden_states",
        )
        with self.assertRaisesRegex(ValueError, "mtp_hidden_feature"):
            self.client(layout=dmtp_layout)

        for source in ("layer_output_mean", "post_next_hc_mix"):
            with self.subTest(target_hidden_source=source):
                with self.assertRaisesRegex(ValueError, "target_hidden_source"):
                    self.client(target_hidden_source=source)

    def test_prepare_hidden_states_cli_builds_and_validates_vllm_client(self):
        base_argv = [
            "prepare_hidden_states.py",
            "--capture-backend",
            "vllm",
            "--server-urls",
            "http://vllm-0",
            "--target-model-path",
            "target",
            "--data-path",
            "data.jsonl",
        ]
        dflash_preset = str(
            REPO_ROOT / "specforge/config/draft/presets/qwen3-8b-dflash.yaml"
        )
        with mock.patch("sys.argv", base_argv + ["--draft", dflash_preset]):
            args = parse_args()
        self.assertEqual(args.capture_backend, "vllm")
        target_cfg = {
            "num_hidden_layers": 40,
            "hidden_size": 4096,
            "vocab_size": 151936,
        }
        plan = resolve_offline_capture_plan(args, target_cfg)
        self.assertEqual(
            validate_vllm_capture_support(
                plan.layout, capture_layers=plan.capture_layers
            ),
            plan.capture_layers,
        )
        with mock.patch(
            "scripts.prepare_hidden_states.VllmOfflineCaptureClient"
        ) as vllm_cls:
            build_capture_client(args, target_cfg, plan)
        vllm_cls.assert_called_once()
        self.assertIsNone(vllm_cls.call_args.kwargs["target_hidden_source"])
        self.assertEqual(vllm_cls.call_args.kwargs["max_input_length"], 2048)

        # Qwen4 DMTP preset requires both mtp_hidden_feature and post_next_hc_mix.
        dmtp_preset = str(
            REPO_ROOT / "specforge/config/draft/presets/qwen4-35b-a3b-dmtp.yaml"
        )
        with mock.patch("sys.argv", base_argv + ["--draft", dmtp_preset]):
            dmtp_args = parse_args()
        dmtp_target = {
            "num_hidden_layers": 40,
            "hidden_size": 2048,
            "vocab_size": 248320,
        }
        dmtp_plan = resolve_offline_capture_plan(dmtp_args, dmtp_target)
        with self.assertRaisesRegex(ValueError, "SGLang capture plugin"):
            build_capture_client(dmtp_args, dmtp_target, dmtp_plan)

    def test_server_must_serve_the_target(self):
        with self.assertRaisesRegex(ValueError, "--served-model-name other"):
            self.client(target_model_path="other")

    def test_wrong_layer_count_names_the_launch_flags(self):
        client = self.client()
        self.server.layers = 1
        with self.assertRaisesRegex(RuntimeError, r"layer_ids=\[2, 4\]"):
            with client.capture_rows([[1, 2]], sample_ids=[0]):
                pass
        self.assertEqual(self.server.files(), [])

    def test_token_mismatch_fails(self):
        client = self.client()
        self.server.token_offset = 1
        with self.assertRaisesRegex(RuntimeError, "differ"):
            with client.capture_rows([[1, 2]], sample_ids=[0]):
                pass
        self.assertEqual(self.server.files(), [])

    def test_failed_request_waits_for_inflight_writer_lock_before_cleanup(self):
        lock_acquired = threading.Event()
        allow_finish = threading.Event()
        writers = []

        def delayed_post(url, body, timeout):
            ids = body["prompt"]
            if ids == [4, 5]:
                lock_acquired.wait(timeout=5.0)
                allow_finish.set()
                raise TimeoutError("lost response")
            path = os.path.join(self.tmp.name, "inflight.safetensors")
            lock_fd = open(path + ".lock", "w")
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            lock_acquired.set()

            def finish_write():
                try:
                    allow_finish.wait(timeout=5.0)
                    time.sleep(0.03)
                    save_file(
                        {
                            "hidden_states": _hidden(ids),
                            "token_ids": torch.tensor(ids, dtype=torch.long),
                        },
                        path,
                    )
                finally:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                    lock_fd.close()

            writer = threading.Thread(target=finish_write)
            writer.start()
            writers.append(writer)
            return {"kv_transfer_params": {"hidden_states_path": path}}

        client = self.client(post_fn=delayed_post)
        with self.assertRaisesRegex(RuntimeError, "1 of 2 rows"):
            with client.capture_rows([[1, 2, 3], [4, 5]], sample_ids=[0, 1]):
                pass
        for writer in writers:
            writer.join(timeout=5.0)
        self.assertEqual(self.server.files(), [])

    def test_max_model_len_must_exceed_max_input_length_and_prompt_length(self):
        self.server.max_model_len = 2048
        with self.assertRaisesRegex(ValueError, "--max-model-len at least 2050"):
            self.client(max_input_length=2048)

        self.server.max_model_len = 3
        client = self.client()
        with self.assertRaisesRegex(RuntimeError, "max_model_len=3"):
            with client.capture_rows([[1, 2, 3]], sample_ids=[0]):
                pass

    def test_unreadable_connector_file_explains_shared_mount_and_lock(self):
        def missing_file_post(url, body, timeout):
            missing = os.path.join(self.tmp.name, "unmounted", "req.safetensors")
            return {"kv_transfer_params": {"hidden_states_path": missing}}

        client = self.client(post_fn=missing_file_post)
        with self.assertRaisesRegex(
            RuntimeError, "shared_storage_path.*use_synchronization_lock=True"
        ):
            with client.capture_rows([[1, 2]], sample_ids=[0]):
                pass

    def test_base_exception_interrupt_cleans_completed_and_inflight_files(self):
        first_done = threading.Event()
        third_started = threading.Event()
        release_third = threading.Event()
        third_finished = threading.Event()

        def interruptible_post(url, body, timeout):
            ids = body["prompt"]
            if ids == [1, 2]:
                result = self.server.post(url, body, timeout)
                first_done.set()
                return result
            if ids == [3, 4]:
                first_done.wait(timeout=5.0)
                third_started.wait(timeout=5.0)
                release_third.set()
                raise KeyboardInterrupt("simulated Ctrl+C")
            if ids == [5, 6]:
                third_started.set()
                release_third.wait(timeout=5.0)
                time.sleep(0.02)
                result = self.server.post(url, body, timeout)
                third_finished.set()
                return result
            return self.server.post(url, body, timeout)

        # max_concurrency=2: row 0 completes, row 1 raises KeyboardInterrupt inside
        # future.result() while row 2 is in-flight and row 3 is still queued.
        client = self.client(max_concurrency=2, post_fn=interruptible_post)
        with self.assertRaises(KeyboardInterrupt):
            with client.capture_rows(
                [[1, 2], [3, 4], [5, 6], [7, 8]], sample_ids=[0, 1, 2, 3]
            ):
                pass
        self.assertTrue(third_finished.is_set())
        self.assertEqual(self.server.files(), [])

    def test_missing_path_explains_the_server_setup(self):
        client = self.client(post_fn=lambda *_: {"choices": []})
        with self.assertRaisesRegex(RuntimeError, "extract_hidden_states"):
            with client.capture_rows([[1]], sample_ids=[0]):
                pass


if __name__ == "__main__":
    unittest.main(verbosity=2)
