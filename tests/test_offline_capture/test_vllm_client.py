"""vLLM extract_hidden_states files -> offline records, without a GPU server."""

import gzip
import json
import os
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from scripts.prepare_hidden_states import HiddenStatesGenerator
from specforge.offline_capture import VllmOfflineCaptureClient, vllm_server_args
from specforge.offline_capture.vllm_client import vllm_aux_layer_ids
from tests.test_algorithms.fixtures import builtin_algorithm_registry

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
        self.fail_on = None
        self.token_offset = 0
        self.layers = len(LAYERS)

    def models(self, url, timeout):
        return {"data": [{"id": "served", "root": "target"}]}

    def post(self, url, body, timeout):
        self.requests.append(body)
        ids = body["prompt"]
        if self.fail_on is not None and ids == self.fail_on:
            raise TimeoutError("lost response")
        path = os.path.join(self.directory, f"req-{len(self.requests)}.safetensors")
        hidden = _hidden(ids)[:, : self.layers].contiguous()
        tokens = torch.tensor(ids, dtype=torch.long) + self.token_offset
        save_file({"hidden_states": hidden, "token_ids": tokens}, path)
        Path(path + ".lock").touch()
        return {"kv_transfer_params": {"hidden_states_path": path}}

    def files(self):
        return sorted(os.listdir(self.directory))


class VllmOfflineCaptureTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.server = FakeVllmServer(self.tmp.name)

    def client(self, strategy="dflash", **overrides):
        self.layout = _layout(strategy)
        kwargs = dict(
            target_model_path="target",
            capture_layers=LAYERS,
            layout=self.layout,
            target_hidden_size=HIDDEN,
            models_fn=self.server.models,
            post_fn=self.server.post,
        )
        kwargs.update(overrides)
        client = VllmOfflineCaptureClient(["http://vllm/"], **kwargs)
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

    def test_layer_ids_follow_the_sglang_convention(self):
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
        with self.assertRaises(ValueError):
            vllm_aux_layer_ids([-1])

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
                        [r["prompt"] for r in self.server.requests[-2:]],
                        [[1, 2, 3], [4, 5]],
                    )
                    self.assertTrue(
                        all(r["max_tokens"] == 1 for r in self.server.requests)
                    )
                    self.assertEqual(self.server.requests[-1]["model"], "served")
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

    def test_algorithms_needing_final_hidden_states_are_rejected(self):
        for strategy in ("eagle3", "dspark"):
            with self.subTest(strategy=strategy):
                with self.assertRaisesRegex(ValueError, "SGLang capture plugin"):
                    self.client(strategy)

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

    def test_failed_request_cleans_up_the_rest_of_the_batch(self):
        client = self.client()
        self.server.fail_on = [4, 5]
        with self.assertRaisesRegex(RuntimeError, "1 of 2 rows"):
            with client.capture_rows([[1, 2, 3], [4, 5]], sample_ids=[0, 1]):
                pass
        self.assertEqual(self.server.files(), [])

    def test_missing_path_explains_the_server_setup(self):
        client = self.client(post_fn=lambda *_: {"choices": []})
        with self.assertRaisesRegex(RuntimeError, "extract_hidden_states"):
            with client.capture_rows([[1]], sample_ids=[0]):
                pass


if __name__ == "__main__":
    unittest.main(verbosity=2)
