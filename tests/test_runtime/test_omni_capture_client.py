"""Speech rows and the client of an SGLang-Omni capture server.

The stand-in server masks and checks samples with the plugin's own code.
"""

import json
import os
import sys
import tempfile
import threading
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

from specforge_sglang_capture.expansion import (  # noqa: E402
    IneligibleSampleError,
    build_passthrough,
)

from specforge.data.speech import read_speech_prompts  # noqa: E402
from specforge.inference.adapters.media_capture import MediaCaptureOptions  # noqa: E402
from specforge.inference.adapters.omni_capture import (  # noqa: E402
    OmniServerCaptureAdapter,
)
from specforge.inference.adapters.server_capture import (  # noqa: E402
    ServerCaptureFailure,
    ServerCaptureSchema,
    ServerCaptureSkipped,
)
from specforge.runtime.contracts import PromptTask, SampleRef  # noqa: E402
from specforge.runtime.data_plane.mooncake_store import (  # noqa: E402
    MooncakeFeatureStore,
)
from tests.test_runtime.test_server_capture import (  # noqa: E402
    _dflash_contract,
    _FakeMooncakeStore,
    _StubCaptureServer,
)

AUDIO = 900
_MODEL_INFO = {"stages": [{"stage": "asr", "data": {"spec_capture_reply_mask": True}}]}


class _HTTPError(Exception):
    def __init__(self, status_code, text):
        super().__init__(str(status_code))
        self.response = SimpleNamespace(status_code=status_code, text=text)


class _OmniServer(_StubCaptureServer):
    """``reply_ids_by_audio`` holds each clip's transcript, or its error."""

    def __init__(self, backend, reply_ids_by_audio):
        super().__init__(backend)
        self.reply_ids_by_audio = reply_ids_by_audio
        self.bodies = []
        self._lock = threading.Lock()

    def __call__(self, url, json_body, timeout):
        assert url.endswith("/spec_capture"), url
        with self._lock:
            self.bodies.append(json_body)
        reply_ids = self.reply_ids_by_audio[json_body["audio"]]
        if isinstance(reply_ids, Exception):
            raise reply_ids
        spec = dict(json_body["spec_capture"])
        input_ids = [1, AUDIO, AUDIO, AUDIO, 7, *reply_ids]
        loss_mask = [0] * 5 + [1] * len(reply_ids)
        try:
            spec["passthrough"], counts = build_passthrough(
                input_ids, loss_mask, **spec.pop("reply_mask")
            )
        except IneligibleSampleError as exc:
            return {"sample_id": spec["sample_id"], "skipped": str(exc)}
        with self._lock:
            [row] = super().__call__(
                "http://omni:30000/generate",
                {
                    "input_ids": [input_ids],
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
        return {**row["meta_info"]["spec_capture"][0], **counts}


def _task(task_id, audio, **options):
    return PromptTask(
        task_id=task_id,
        run_id="run0",
        source_id="unit",
        payload={"audio": audio, **options},
        max_length=12,
    )


def _make_adapter(reply_ids_by_audio, *, model_info=_MODEL_INFO):
    backend = _FakeMooncakeStore()
    server = _OmniServer(backend, reply_ids_by_audio)
    store = MooncakeFeatureStore(store=backend, store_id="run0")
    adapter = OmniServerCaptureAdapter(
        "http://omni:30000",
        store,
        run_id="run0",
        algorithm="dflash",
        schema=ServerCaptureSchema(
            aux_feature="hidden_states",
            last_hidden_feature=None,
            passthrough=(
                ("input_ids", "input_ids", ()),
                ("loss_mask", "loss_mask", ()),
            ),
        ),
        post_fn=server,
        server_info_fn=lambda url, timeout: model_info,
        media=MediaCaptureOptions({}, 12, 2, 0, 2),
    )
    return adapter, server, store


class TestOmniCapture(unittest.TestCase):
    def test_the_server_decides_the_prompt_length_and_mask(self):
        adapter, server, store = _make_adapter({"/a.wav": [50, 51, 2]})
        [ref] = adapter.produce_refs(
            [_task("a", "/a.wav", language="English")], capture=_dflash_contract()
        )
        self.assertIsInstance(ref, SampleRef)
        self.assertEqual((ref.num_tokens, ref.metadata["valid_anchor_count"]), (8, 2))
        tensors, _ = store.get(ref, device="cpu")
        self.assertEqual(
            tensors["input_ids"][0].tolist(), [1, AUDIO, AUDIO, AUDIO, 7, 50, 51, 2]
        )
        self.assertEqual(tensors["loss_mask"][0].tolist(), [0] * 5 + [1] * 3)
        self.assertEqual(server.bodies[0]["language"], "English")
        self.assertNotIn("reply", server.bodies[0])

    def test_one_bad_clip_does_not_affect_the_others(self):
        adapter, _, _ = _make_adapter(
            {
                "/ok.wav": [50, 51, 2],
                "/silent.wav": [2],
                "/long.wav": [50] * 9,
                "/missing.wav": _HTTPError(400, "cannot read"),
                "/crash.wav": _HTTPError(500, "boom"),
            }
        )
        names = ("missing", "ok", "silent", "crash", "long")
        missing, ok, silent, crash, long = adapter.produce_refs(
            [_task(name, f"/{name}.wav") for name in names], capture=_dflash_contract()
        )
        self.assertIsInstance(ok, SampleRef)
        self.assertIsInstance(crash, ServerCaptureFailure)
        self.assertTrue(crash.retryable)
        for result, category in (
            (missing, "rejected by the server"),
            (silent, "too little supervision"),
            (long, "too long"),
        ):
            with self.subTest(category):
                self.assertIsInstance(result, ServerCaptureSkipped)
                self.assertEqual(result.reason.split(":")[0], category)

    def test_a_server_without_the_capture_stage_is_rejected(self):
        adapter, server, _ = _make_adapter({}, model_info={"stages": [{"data": {}}]})
        with self.assertRaisesRegex(RuntimeError, "specforge_sglang_capture.omni"):
            adapter.produce_refs([_task("a", "/a.wav")], capture=_dflash_contract())
        self.assertEqual(server.bodies, [])


class TestSpeechRows(unittest.TestCase):
    def _read(self, *rows, reply_source="target", **options):
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl") as f:
            f.write("".join(json.dumps(row) + "\n" for row in rows))
            f.flush()
            prompts = read_speech_prompts(f.name, reply_source=reply_source, **options)
        return [prompt["payload"] for prompt in prompts]

    def test_transcripts_are_used_only_on_request(self):
        """Training on them by default would not match what the target says."""
        row = {"audio": "/a.wav", "text": "hi", "language": "English", "seconds": 3}
        payload = {"audio": "/a.wav", "language": "English"}
        self.assertEqual(self._read(row), [payload])
        self.assertEqual(
            self._read(row, reply_source="dataset"), [{**payload, "reply": "hi"}]
        )

    def test_rows_the_server_would_misread_are_rejected(self):
        for row, message in (
            ({"text": "hi"}, "absolute path"),
            ({"audio": "a.wav"}, "absolute path"),
            ({"audio": {"bytes": "UklGRg=="}}, "absolute path"),
            ({"audio": "/a.wav", "audio_start": 1.5}, "audio_start"),
            ({"audio": "/a.wav", "prompt": ["SpecForge"]}, "prompt must be a string"),
        ):
            with self.subTest(row=row):
                with self.assertRaisesRegex(ValueError, message):
                    self._read(row)

    def test_dataset_replies_must_be_unambiguous(self):
        for row in (
            {"audio": "/a.wav"},
            {"audio": "/a.wav", "text": "a", "transcript": "b"},
        ):
            with self.subTest(row=row):
                with self.assertRaisesRegex(ValueError, "exactly one string"):
                    self._read(row, reply_source="dataset")


if __name__ == "__main__":
    unittest.main()
