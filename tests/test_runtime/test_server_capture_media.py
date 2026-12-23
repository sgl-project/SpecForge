# coding=utf-8
"""Capturing prompts with media through ``MediaServerCaptureAdapter``.

The stub server expands images the way SGLang does and aligns them with the
capture plugin's own code, so a change to either side's format fails here.
"""

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace

sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(__file__),
        os.pardir,
        os.pardir,
        "plugins",
        "sglang-spec-capture",
    ),
)

from specforge_sglang_capture import capture as plugin  # noqa: E402

from specforge.inference.adapters.media_capture import (  # noqa: E402
    MediaCaptureOptions,
    MediaServerCaptureAdapter,
    assert_same_media_processing,
)
from specforge.inference.adapters.server_capture import (  # noqa: E402
    ServerCaptureFailure,
    ServerCaptureSchema,
    ServerCaptureSkipped,
)
from specforge.inference.rollout_worker import RolloutWorker  # noqa: E402
from specforge.launch import build_disagg_online_producer  # noqa: E402
from specforge.runtime.contracts import PromptTask, SampleRef  # noqa: E402
from specforge.runtime.control_plane.controller import DataFlowController  # noqa: E402
from specforge.runtime.control_plane.metadata_store import (  # noqa: E402
    NoOpMetadataStore,
)
from specforge.runtime.data_plane.mooncake_store import (  # noqa: E402
    MooncakeFeatureStore,
)
from specforge.runtime.data_plane.streaming_ref_channel import (  # noqa: E402
    StreamingRefChannel,
)
from tests.test_algorithms.fixtures import builtin_algorithm_registry  # noqa: E402
from tests.test_runtime.test_server_capture import (  # noqa: E402
    AUX_LAYERS,
    HIDDEN,
    _dflash_contract,
    _FakeMooncakeStore,
    _StubCaptureServer,
)

IMAGE = 900
_SCHEMA = ServerCaptureSchema(
    aux_feature="hidden_states",
    last_hidden_feature=None,
    passthrough=(("input_ids", "input_ids", ()), ("loss_mask", "loss_mask", ())),
)
_MEDIA = MediaCaptureOptions(
    expansion_rules={
        "image": {
            "placeholder_ids": [IMAGE],
            "prefix": [],
            "between": None,
            "suffix": [],
        }
    },
    max_length=12,
    min_loss_tokens=1,
    min_anchor=0,
    anchor_span=2,
)
_SERVER_INFO = {
    "skip_tokenizer_init": False,
    "internal_states": [
        {"spec_capture_backend": "plugin", "spec_capture_expand_mask": True}
    ],
}


class _HTTPError(Exception):
    """Shaped like ``requests.HTTPError``."""

    def __init__(self, status_code, text):
        super().__init__(f"{status_code}")
        self.response = SimpleNamespace(status_code=status_code, text=text)


class _MediaServer(_StubCaptureServer):
    """``image_tokens_by_ref`` sets each image's expanded length, or its error."""

    def __init__(self, backend, image_tokens_by_ref):
        super().__init__(backend)
        self.image_tokens_by_ref = image_tokens_by_ref
        self.bodies = []
        self._lock = threading.Lock()

    def __call__(self, url, json_body, timeout):
        with self._lock:
            self.bodies.append(json_body)
        if "input_ids" in json_body:
            return super().__call__(url, json_body, timeout)
        expanded, offsets = [], []
        refs = iter(json_body["image_data"])
        for token in json.loads(json_body["text"]):
            if token != IMAGE:
                expanded.append(token)
                continue
            count = self.image_tokens_by_ref[next(refs)]
            if isinstance(count, Exception):
                raise count
            offsets.append((len(expanded), len(expanded) + count - 1))
            expanded.extend([IMAGE] * count)
        req = SimpleNamespace(
            sampling_params=SimpleNamespace(**json_body["sampling_params"]),
            origin_input_ids=expanded,
            origin_input_ids_unpadded=expanded,
            multimodal_inputs=SimpleNamespace(
                mm_items=[SimpleNamespace(offsets=[pair]) for pair in offsets]
            ),
        )
        spec = plugin.request_spec(req)
        try:
            spec = plugin.resolve_expand_mask(req, spec)
        except plugin.ExpandMaskError as exc:
            result = {**plugin.error_result(spec, str(exc)), "retryable": False}
            return {"meta_info": {"spec_capture": [result]}}
        except plugin.IneligibleSampleError as exc:
            result = {"sample_id": spec["sample_id"], "skipped": str(exc)}
            return {"meta_info": {"spec_capture": [result]}}
        with self._lock:
            [row] = super().__call__(
                url,
                {
                    "input_ids": [expanded],
                    "sampling_params": [
                        {
                            "max_new_tokens": 0,
                            "temperature": 0.0,
                            "custom_params": {"spec_capture": json.dumps(spec)},
                        }
                    ],
                },
                timeout,
            )
        row["meta_info"]["spec_capture"][0].update(spec["prompt_counts"])
        return row


def _media_task(task_id, *refs):
    input_ids = [1, *[IMAGE] * len(refs), 50, 51]
    return PromptTask(
        task_id=task_id,
        run_id="run0",
        source_id="unit",
        payload={
            "input_ids": input_ids,
            "loss_mask": [0] * (len(refs) + 1) + [1, 1],
            "text": json.dumps(input_ids),
            "slots": [
                {"kind": "image", "ref": ref, "span": [i, i + 1]}
                for i, ref in enumerate(refs, start=1)
            ],
        },
        max_length=12,
    )


def _text_task(task_id):
    return PromptTask(
        task_id=task_id,
        run_id="run0",
        source_id="unit",
        payload={"input_ids": [1, 2, 3], "loss_mask": [0, 1, 1]},
        max_length=12,
    )


def _make_adapter(image_tokens_by_ref, *, server_info=_SERVER_INFO, **overrides):
    backend = _FakeMooncakeStore()
    server = _MediaServer(backend, image_tokens_by_ref)
    store = MooncakeFeatureStore(store=backend, store_id="run0")
    adapter = MediaServerCaptureAdapter(
        "http://server:30000",
        store,
        run_id="run0",
        algorithm="dflash",
        **{
            "schema": _SCHEMA,
            "post_fn": server,
            "server_info_fn": lambda url, timeout: server_info,
            "media": _MEDIA,
            **overrides,
        },
    )
    return adapter, server, store


class TestMediaCapture(unittest.TestCase):
    def test_media_ref_describes_the_expanded_prompt(self):
        adapter, _, store = _make_adapter({"/a.png": 3, "/b.png": 2})
        [ref] = adapter.produce_refs(
            [_media_task("m", "/a.png", "/b.png")], capture=_dflash_contract()
        )
        self.assertIsInstance(ref, SampleRef)
        self.assertEqual(ref.num_tokens, 8)
        self.assertEqual(ref.metadata["valid_anchor_count"], 1)
        tensors, handle = store.get(ref, device="cpu")
        self.addCleanup(store.release, handle, reason="test")
        self.assertEqual(tensors["input_ids"].tolist(), [[1, *[IMAGE] * 5, 50, 51]])
        self.assertEqual(tensors["loss_mask"].tolist(), [[0] * 6 + [1, 1]])
        self.assertEqual(tensors["hidden_states"].shape[1], 8)

    def test_text_stays_batched_and_each_media_row_is_its_own_request(self):
        adapter, server, _ = _make_adapter({"/a.png": 3, "/b.png": 2})
        tasks = [
            _text_task("t0"),
            _media_task("m0", "/a.png"),
            _text_task("t1"),
            _media_task("m1", "/b.png", "/a.png"),
        ]
        refs = adapter.produce_refs(tasks, capture=_dflash_contract())
        self.assertEqual([ref.source_task_id for ref in refs], ["t0", "m0", "t1", "m1"])
        self.assertEqual([ref.num_tokens for ref in refs], [3, 6, 3, 8])
        text = [body for body in server.bodies if "input_ids" in body]
        media = [body for body in server.bodies if "text" in body]
        self.assertEqual([len(body["input_ids"]) for body in text], [2])
        self.assertCountEqual(
            [body["image_data"] for body in media],
            [["/a.png"], ["/b.png", "/a.png"]],
        )

    def test_a_bad_media_row_does_not_affect_the_rest_of_the_lease(self):
        adapter, _, _ = _make_adapter(
            {
                "/ok.png": 2,
                "/missing.png": _HTTPError(400, "cannot load"),
                "/crash.png": _HTTPError(500, "boom"),
                "/huge.png": 50,
            }
        )
        missing, text, ok, crash, huge = adapter.produce_refs(
            [
                _media_task("missing", "/missing.png"),
                _text_task("t"),
                _media_task("ok", "/ok.png"),
                _media_task("crash", "/crash.png"),
                _media_task("huge", "/huge.png"),
            ],
            capture=_dflash_contract(),
        )
        self.assertIsInstance(text, SampleRef)
        self.assertIsInstance(ok, SampleRef)
        self.assertEqual(
            missing,
            ServerCaptureSkipped(
                "missing", "rejected by the server: HTTP 400: cannot load"
            ),
        )
        self.assertIsInstance(crash, ServerCaptureFailure)
        self.assertTrue(crash.retryable)
        self.assertEqual(
            huge,
            ServerCaptureSkipped(
                "huge", "too long: expanded length 53 exceeds max_length 12"
            ),
        )

    def test_prompts_skipped_by_preparation_are_not_sent(self):
        adapter, server, _ = _make_adapter({"/a.png": 2})
        skipped = PromptTask(
            task_id="skipped",
            run_id="run0",
            source_id="unit",
            payload={"skip_reason": "placeholders do not match"},
            max_length=12,
        )
        results = adapter.produce_refs(
            [_media_task("m", "/a.png"), skipped, _text_task("t")],
            capture=_dflash_contract(),
        )
        self.assertEqual(
            results[1], ServerCaptureSkipped("skipped", "placeholders do not match")
        )
        self.assertEqual(
            [results[0].source_task_id, results[2].source_task_id], ["m", "t"]
        )
        self.assertEqual(len(server.bodies), 2)

    def test_an_unreachable_server_fails_the_whole_lease(self):
        """Otherwise a dead server would use up every prompt's attempts."""
        adapter, _, _ = _make_adapter({"/a.png": ConnectionError("refused")})
        with self.assertRaisesRegex(ConnectionError, "refused"):
            adapter.produce_refs(
                [_text_task("t"), _media_task("m", "/a.png")],
                capture=_dflash_contract(),
            )

    def test_every_feature_is_tracked_before_the_request(self):
        """A lost response must not leave the server-written IDs and mask behind."""
        tracked = []
        adapter, _, store = _make_adapter({"/a.png": ConnectionError("lost")})
        store.track_external_attempt = lambda sample_id, **kw: tracked.extend(
            kw["feature_names"]
        )
        with self.assertRaises(ConnectionError):
            adapter.produce_refs(
                [_media_task("m", "/a.png")], capture=_dflash_contract()
            )
        self.assertEqual(tracked, ["hidden_states", "input_ids", "loss_mask"])

    def test_servers_that_cannot_take_media_are_rejected_before_capture(self):
        old_plugin = {
            **_SERVER_INFO,
            "internal_states": [{"spec_capture_backend": "plugin"}],
        }
        no_tokenizer = {**_SERVER_INFO, "skip_tokenizer_init": True}
        for info, message in (
            (old_plugin, "spec_capture_expand_mask"),
            (no_tokenizer, "--skip-tokenizer-init"),
        ):
            with self.subTest(message):
                adapter, server, _ = _make_adapter({}, server_info=info)
                with self.assertRaisesRegex(RuntimeError, message):
                    adapter.produce_refs([_text_task("t")], capture=_dflash_contract())
                self.assertEqual(server.bodies, [])

    def test_servers_that_process_media_differently_are_rejected(self):
        """One draft would train on two expansions of the same prompt."""
        info_by_url = {
            "http://a/server_info": {"mm_process_config": {}},
            "http://b/server_info": {},
            "http://c/server_info": {"mm_process_config": {"video": {"fps": 1}}},
        }

        def get_info(url, timeout):
            return info_by_url[url]

        assert_same_media_processing(["http://a", "http://b"], server_info_fn=get_info)
        with self.assertRaisesRegex(ValueError, "--mm-process-config.*'fps': 1"):
            assert_same_media_processing(
                ["http://a", "http://c"], server_info_fn=get_info
            )

    def test_mtp_hidden_is_rejected_with_media(self):
        schema = ServerCaptureSchema(
            aux_feature="hidden_states",
            last_hidden_feature=None,
            passthrough=(),
            mtp_hidden_feature="mtp_hidden_states",
        )
        with self.assertRaisesRegex(ValueError, "mtp_hidden"):
            _make_adapter({}, schema=schema)


class TestSkippedPrompts(unittest.TestCase):
    def test_skips_are_retired_without_a_retry_and_counted_apart(self):
        adapter, _, _ = _make_adapter({"/a.png": 2, "/huge.png": 50})
        controller = DataFlowController(
            "run0", metadata_store=NoOpMetadataStore(), enable_sample_queue=False
        )
        controller.ingest_prompts(
            [
                {"task_id": task.task_id, "payload": task.payload}
                for task in (
                    _media_task("ok", "/a.png"),
                    _media_task("big", "/huge.png"),
                )
            ]
        )
        worker = RolloutWorker(controller, adapter, _dflash_contract())
        worker.start()
        self.assertEqual(
            [ref.source_task_id for ref in worker.run_once(max_tasks=2)], ["ok"]
        )
        status = controller.status()
        self.assertEqual(status["prompts_skipped"], 1)
        self.assertEqual(status["prompts_failed"], 0)
        self.assertEqual(status["prompts_pending"] + status["prompts_leased"], 0)
        self.assertIn("exceeds max_length", status["last_skip_reason"])

    def _drive(self, refs):
        adapter, _, store = _make_adapter(
            {
                "/a.png": 2,
                "/huge.png": 50,
                "/missing.png": _HTTPError(400, "no such file"),
            }
        )
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        channel = StreamingRefChannel(os.path.join(directory.name, "refs.jsonl"))
        channel.publish_consumer_quantum(1)
        _, drive = build_disagg_online_producer(
            algorithm=builtin_algorithm_registry().resolve("dflash"),
            feature_source=adapter,
            prompts=[
                {"task_id": f"p{i}", "payload": _media_task("", ref).payload}
                for i, ref in enumerate(refs)
            ],
            feature_store=store,
            channel=channel,
            run_id="run0",
            target_hidden_size=HIDDEN,
            aux_hidden_state_layer_ids=AUX_LAYERS,
            sleep=lambda _seconds: time.sleep(0.001),
        )
        return drive()

    def test_a_run_that_skips_most_prompts_stops(self):
        """A small max_length would otherwise drop all long media unnoticed."""
        with self.assertRaisesRegex(
            RuntimeError, r"were skipped.*\{'too long': \d+\}.*exceeds max_length"
        ):
            self._drive(["/huge.png"] * 60 + ["/a.png"] * 20)

    def test_a_run_whose_media_is_unreadable_stops(self):
        """A wrong media directory must not train on the text rows alone."""
        with self.assertRaisesRegex(RuntimeError, "were skipped.*no such file"):
            self._drive(["/missing.png"] * 60 + ["/a.png"] * 20)

    def test_a_few_skips_do_not_stop_a_run(self):
        self.assertEqual(self._drive(["/huge.png"] * 20 + ["/a.png"] * 60), 60)


if __name__ == "__main__":
    unittest.main()
