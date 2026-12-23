"""Spec capture in an SGLang-Omni stage, driven with stand-ins for its scheduler."""

import json
import os
import sys
import unittest
from dataclasses import dataclass, field
from types import SimpleNamespace

import torch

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

from specforge_sglang_capture import capture, omni_server  # noqa: E402

AUDIO = 90
EOS = 2
VOCAB = 100
_REQUIREMENTS = {
    "max_length": 32,
    "min_loss_tokens": 2,
    "min_anchor": 0,
    "anchor_span": 2,
    "features": {"input_ids": "input_ids", "loss_mask": "loss_mask"},
}


@dataclass
class _Payload:
    request: SimpleNamespace
    data: object = None


def _request(prompt=(1, AUDIO, AUDIO, 7), *, delta=0):
    """A built request: cache hashes stand at the audio positions."""
    audio = [i for i, token in enumerate(prompt) if token == AUDIO]
    length = len(prompt)
    return SimpleNamespace(
        rid="r",
        origin_input_ids=[10**9 if token == AUDIO else token for token in prompt],
        origin_input_ids_unpadded=None,
        vocab_size=AUDIO,  # Fun-ASR leaves its special tokens out of this bound
        sampling_params=SimpleNamespace(max_new_tokens=128, min_new_tokens=0),
        multimodal_inputs=SimpleNamespace(
            mm_items=[
                SimpleNamespace(
                    modality=SimpleNamespace(name="AUDIO"),
                    offsets=[(audio[0], audio[-1])],
                )
            ],
            audio_token_id=AUDIO,
            mrope_positions=torch.arange(length).expand(3, -1),
            mrope_position_delta=torch.tensor([[delta]]),
        ),
    )


@dataclass
class _Scheduler:
    """The parts of OmniScheduler that StageCapture wraps."""

    built: object
    log: list = field(default_factory=list)

    def __post_init__(self):
        self.model_config = SimpleNamespace(vocab_size=VOCAB)
        self.model_runner = SimpleNamespace(prepare_and_forward=None, finalize=None)
        self.request_builder = lambda payload: self.built
        self.result_adapter = lambda data: "transcript"
        self.make_batch_result = lambda output: SimpleNamespace(
            auxiliary_host_output=None, copy_done=None
        )
        self.output_streamer = SimpleNamespace(
            stream_output=lambda reqs, *args: self.log.append([r.rid for r in reqs])
        )
        self.recv_requests = lambda: self.log.append("recv") or []
        self.sleep_during_idle = lambda: self.log.append("sleep")
        self.admin_model_info = None
        self.pending = False
        self.deferred_responses = SimpleNamespace(
            stream_released=lambda: self.log.append("released"),
            has_pending=lambda: self.pending,
        )


def _tokenizer(text, add_special_tokens):
    assert not add_special_tokens
    return SimpleNamespace(input_ids=[ord(c) - 60 for c in text])


_tokenizer.eos_token_id = EOS


def _stage(req, params):
    data = SimpleNamespace(
        req=req,
        max_new_tokens=128,
        output_ids=[20, 21, EOS],
        stage_payload=_Payload(SimpleNamespace(params=params)),
    )
    scheduler = _Scheduler(data)
    runtime = SimpleNamespace(results={}, observer=None)
    omni_server.StageCapture(scheduler, runtime, _tokenizer).install()
    return scheduler, runtime, data


class TestCaptureRequests(unittest.TestCase):
    def _build(self, reply, **request):
        """Return the built request, its capture spec and any early result."""
        params = {
            "spec_capture": {"sample_id": "s", "reply_mask": _REQUIREMENTS, **reply}
        }
        req = _request(**request)
        scheduler, runtime, data = _stage(req, params)
        scheduler.request_builder(data.stage_payload)
        return req, capture.request_spec(req), runtime.results.get("r")

    def test_the_reply_follows_the_prompt_in_one_prefill(self):
        req, spec, _ = self._build({"reply_ids": [20, 21, EOS]})
        self.assertEqual(list(req.origin_input_ids), [1, 10**9, 10**9, 7, 20, 21, EOS])
        self.assertEqual(req.sampling_params.max_new_tokens, 0)
        input_ids, loss_mask = (item["data"] for item in spec["passthrough"])
        self.assertEqual(input_ids, [1, AUDIO, AUDIO, 7, 20, 21, EOS])
        self.assertEqual(loss_mask, [0, 0, 0, 0, 1, 1, 1])
        self.assertEqual(
            spec["prompt_counts"], {"num_tokens": 7, "valid_anchor_count": 2}
        )

    def test_reply_text_gets_the_end_token_the_target_would_generate(self):
        req, _, _ = self._build({"reply": "PQ"})
        self.assertEqual(list(req.origin_input_ids[4:]), [20, 21, EOS])

    def test_positions_continue_after_the_prompt(self):
        """SGLang reads these for every prefilled token and computes no default."""
        req, _, _ = self._build({"reply_ids": [20, EOS]}, delta=-1)
        positions = req.multimodal_inputs.mrope_positions
        self.assertEqual(positions.tolist(), [[0, 1, 2, 3, 3, 4]] * 3)

    def test_a_reply_too_short_to_train_on_is_skipped(self):
        """A silent clip with a forced language leaves only the end token."""
        _, spec, result = self._build({"reply_ids": [EOS]})
        self.assertIsNone(spec)
        self.assertRegex(result["skipped"], "^too little supervision: ")

    def test_unknown_hashes_do_not_reach_the_stored_ids(self):
        req = _request()
        req.multimodal_inputs.mm_items = []
        with self.assertRaisesRegex(ValueError, "outside the vocabulary"):
            omni_server.append_reply(req, [20], VOCAB)

    def test_ordinary_requests_are_untouched(self):
        req = _request()
        scheduler, _, data = _stage(req, {})
        self.assertIs(scheduler.request_builder(data.stage_payload), data)
        self.assertEqual(len(req.origin_input_ids), 4)
        self.assertEqual(scheduler.result_adapter(data), "transcript")


class TestResults(unittest.TestCase):
    def _result(self, capture_params, results):
        scheduler, runtime, data = _stage(_request(), {"spec_capture": capture_params})
        runtime.results.update(results)
        return json.loads(scheduler.result_adapter(data).data["text"])

    def test_a_reply_request_returns_the_generated_ids(self):
        self.assertEqual(self._result({}, {}), {"reply_ids": [20, 21, EOS]})

    def test_a_capture_returns_its_result_or_a_named_error(self):
        params = {"sample_id": "s"}
        self.assertEqual(
            self._result(params, {"r": {"sample_id": "s", "num_tokens": 7}}),
            {"sample_id": "s", "num_tokens": 7},
        )
        self.assertIn("without a capture result", self._result(params, {})["error"])


class TestScheduling(unittest.TestCase):
    def test_held_responses_are_not_sent_and_are_polled(self):
        """SGLang-Omni neither filters nor polls them; both would lose captures."""
        scheduler, _, _ = _stage(_request(), {})
        scheduler.output_streamer.stream_output(
            [
                SimpleNamespace(rid="held", defer_output=True),
                SimpleNamespace(rid="ready", defer_output=False),
            ]
        )
        scheduler.recv_requests()
        scheduler.sleep_during_idle()
        scheduler.pending = True
        scheduler.sleep_during_idle()
        self.assertEqual(scheduler.log, [["ready"], "released", "recv", "sleep"])

    def test_the_capture_reaches_the_result_sglang_processes(self):
        scheduler, runtime, _ = _stage(_request(), {})
        captured = SimpleNamespace(auxiliary_host_output="rows", copy_done="event")
        result = scheduler.make_batch_result(SimpleNamespace(captured=captured))
        self.assertEqual(
            (result.auxiliary_host_output, result.copy_done), ("rows", "event")
        )


if __name__ == "__main__":
    unittest.main()
