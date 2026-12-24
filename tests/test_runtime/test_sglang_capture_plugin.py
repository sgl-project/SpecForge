# coding=utf-8
"""Unit tests for the ``specforge-sglang-capture`` SGLang plugin.

The plugin's logic is driven with stand-ins for SGLang's batch, forward batch,
logits output and scheduler, so these run on any installed SGLang version.
The graph replay regression additionally requires CUDA.
``test_sglang_capture_plugin_integration.py`` drives the same plugin through
SGLang's real result-processing and streaming code when the installed SGLang
has the forward-observer extension points.
"""

import json
import os
import sys
import types
import unittest
import weakref
from concurrent.futures import Future
from dataclasses import dataclass
from types import SimpleNamespace
from unittest import mock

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

import specforge_sglang_capture  # noqa: E402
from specforge_sglang_capture import capture, prefix_cache  # noqa: E402


def _spec(sample_id, features=("aux", "last_hidden")):
    names = {"aux": "hidden_states", "last_hidden": "target"}
    return {
        "store_id": "store",
        "sample_id": sample_id,
        "gen": 1,
        "replace": False,
        "features": {artifact: names[artifact] for artifact in features},
        "passthrough": [],
    }


class _Req(SimpleNamespace):
    """Weak-referenceable like SGLang's ``Req``; a bare SimpleNamespace is not."""


def _req(rid, prompt_len, spec=None, *, finished=True):
    custom_params = None if spec is None else {"spec_capture": json.dumps(spec)}
    return _Req(
        rid=rid,
        origin_input_ids=list(range(prompt_len)),
        sampling_params=SimpleNamespace(custom_params=custom_params, max_new_tokens=0),
        finished=lambda: finished,
        extra_key="capture-run",
        input_embeds=None,
        multimodal_inputs=None,
        lora_id=None,
        positional_embed_overrides=None,
        session=None,
    )


def _forward_batch(extend_lens, prefix_lens=None, *, extend=True):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(is_extend=lambda: extend),
        extend_seq_lens_cpu=list(extend_lens),
        extend_prefix_lens_cpu=list(prefix_lens or [0] * len(extend_lens)),
    )


def _logits_output(num_rows, *, aux_width=6, hidden=2, last=True, indices=None):
    aux = torch.arange(num_rows * aux_width, dtype=torch.float32).view(
        num_rows, aux_width
    )
    return SimpleNamespace(
        hidden_states=aux,
        last_hidden_states=(-aux[:, :hidden]).clone() if last else None,
        hidden_states_token_indices=indices,
    )


class FakeSink:
    def __init__(self):
        self.submissions = []
        self.ready_events = []
        self.discard_sample = mock.Mock()

    def submit_samples(self, samples, *, ready_event=None):
        future = Future()
        self.submissions.append((samples, future))
        self.ready_events.append(ready_event)
        return future


def _runtime(
    *,
    is_writer=True,
    gpu_put=False,
    max_pending=2,
    prefix_cache_bytes=0,
    prefix_page_size=1,
):
    return capture.CaptureRuntime(
        sink=FakeSink(),
        is_writer=is_writer,
        gpu_put=gpu_put,
        max_pending_batches=max_pending,
        defer_response=mock.Mock(),
        prefix_cache=(
            prefix_cache.HiddenPrefixCache(
                prefix_cache_bytes, prefix_page_size, is_writer=is_writer
            )
            if prefix_cache_bytes
            else None
        ),
    )


def _host_copy(tensor):
    return tensor.clone()


class TestRequestSpec(unittest.TestCase):
    def test_parses_and_caches_the_json_spec(self):
        req = _req("r", 3, _spec("s"))
        spec = capture.request_spec(req)
        self.assertEqual(spec["sample_id"], "s")
        req.sampling_params.custom_params = None
        self.assertIs(capture.request_spec(req), spec)

    def test_requests_without_a_spec_are_not_captured(self):
        self.assertIsNone(capture.request_spec(_req("r", 3)))

    def test_malformed_spec_becomes_an_error_item(self):
        req = _req("r", 3)
        req.sampling_params.custom_params = {"spec_capture": "{not json"}
        items, _ = capture.collect_capture_items([req], [3], [0])
        self.assertIn("invalid spec_capture", items[0].error)


class TestCollectItems(unittest.TestCase):
    def test_offsets_follow_every_request_in_the_batch(self):
        reqs = [_req("a", 3, _spec("a")), _req("plain", 2), _req("b", 4, _spec("b"))]
        items, num_rows = capture.collect_capture_items(reqs, [3, 2, 4], [0, 0, 0])
        self.assertEqual(num_rows, 9)
        self.assertEqual(
            [(i.rid, i.start, i.length) for i in items],
            [
                ("a", 0, 3),
                ("b", 5, 4),
            ],
        )
        self.assertTrue(all(item.error is None for item in items))

    def test_collect_records_chunk_bounds_and_rejects_invalid_ranges(self):
        reqs = [
            _req("chunk", 8, _spec("k"), finished=False),
            _req("overflow", 4, _spec("o")),
            _req("empty", 4, _spec("e")),
        ]
        items, num_rows = capture.collect_capture_items(reqs, [4, 3, 0], [0, 2, 0])
        self.assertEqual(num_rows, 7)
        self.assertIsNone(items[0].error)
        self.assertEqual((items[0].prefix_len, items[0].prompt_len), (0, 8))
        self.assertIn("exceeds 4 prompt tokens", items[1].error)
        self.assertIn("invalid prefill chunk range", items[2].error)


class TestObserver(unittest.TestCase):
    def test_prefix_hit_recovers_all_rows_and_isolated_miss_returns_no_tensors(self):
        runtime = _runtime(prefix_cache_bytes=4096, prefix_page_size=2)
        first = _req("first", 4, dict(_spec("first"), reuse_prefix=True))
        original = _logits_output(4)
        runtime.observer.after_forward(
            SimpleNamespace(reqs=[first]),
            _forward_batch([4]),
            original,
            can_run_graph=False,
        )
        cache = runtime.prefix_cache
        self.assertFalse(cache.slots)
        cache.insert([10], first._spec_capture_pending_hidden)
        followup = _req("followup", 4, dict(_spec("followup"), reuse_prefix=True))
        followup._spec_capture_kv_page_heads = [10]
        other = _req("other", 4, dict(_spec("other"), reuse_prefix=True))
        other.extra_key = "other-run"
        other._spec_capture_kv_page_heads = [20]
        cold = _req("cold", 3, _spec("cold"))
        suffix = _logits_output(7)
        expected_aux = torch.cat(
            (
                original.hidden_states[:2],
                suffix.hidden_states[:2],
                suffix.hidden_states[4:],
            )
        )
        expected_last = torch.cat(
            (
                original.last_hidden_states[:2],
                suffix.last_hidden_states[:2],
                suffix.last_hidden_states[4:],
            )
        )
        device = runtime.observer.after_forward(
            SimpleNamespace(reqs=[followup, other, cold]),
            _forward_batch([2, 2, 3], [2, 2, 0]),
            suffix,
            can_run_graph=True,
        )
        # A subsequent graph replay can overwrite the suffix buffers.
        suffix.hidden_states.zero_()
        suffix.last_hidden_states.zero_()
        torch.testing.assert_close(device.aux, expected_aux)
        torch.testing.assert_close(device.last_hidden, expected_last)
        self.assertEqual(device.items[0].length, 4)
        self.assertEqual(device.items[0].prefix_len, 0)
        self.assertEqual(device.items[2].start, 4)
        device.copy_to_host(_host_copy).consume(
            SimpleNamespace(reqs=[followup, other, cold]), None
        )
        samples, _ = runtime.sink.submissions[0]
        self.assertEqual(
            [sample[0]["sample_id"] for sample in samples], ["followup", "cold"]
        )
        torch.testing.assert_close(samples[0][1], expected_aux[:4])
        torch.testing.assert_close(samples[0][2], expected_last[:4])
        self.assertEqual(runtime.results["other"]["error_code"], "prefix_cache_miss")
        cache.release(torch.tensor([10, 11]))
        self.assertFalse(cache.slots)
        self.assertIsNone(cache.read(followup, 2))

    def test_aux_only_prefix_hit_allocates_only_aux_and_rejects_last_hidden(self):
        runtime = _runtime(prefix_cache_bytes=4096, prefix_page_size=2)
        first = _req(
            "first_aux",
            4,
            dict(_spec("first_aux", features=("aux",)), reuse_prefix=True),
        )
        original = _logits_output(4, last=False)
        runtime.observer.after_forward(
            SimpleNamespace(reqs=[first]),
            _forward_batch([4]),
            original,
            can_run_graph=False,
        )
        cache = runtime.prefix_cache
        cache.insert([10], first._spec_capture_pending_hidden)
        self.assertEqual(cache.artifacts, ("aux",))
        self.assertEqual(len(cache.buffers), 1)

        followup_aux = _req(
            "followup_aux",
            4,
            dict(_spec("followup_aux", features=("aux",)), reuse_prefix=True),
        )
        followup_aux._spec_capture_kv_page_heads = [10]
        followup_both = _req(
            "followup_both",
            4,
            dict(_spec("followup_both"), reuse_prefix=True),
        )
        followup_both._spec_capture_kv_page_heads = [10]
        suffix = _logits_output(4)
        device = runtime.observer.after_forward(
            SimpleNamespace(reqs=[followup_aux, followup_both]),
            _forward_batch([2, 2], [2, 2]),
            suffix,
            can_run_graph=False,
        )
        self.assertIsNone(device.items[0].error)
        self.assertEqual(device.items[1].error, capture.PREFIX_CACHE_MISS)
        expected_aux = torch.cat((original.hidden_states[:2], suffix.hidden_states[:2]))
        torch.testing.assert_close(device.aux, expected_aux)
        self.assertIsNone(device.last_hidden)

    def test_prefix_miss_keeps_following_cold_rows(self):
        runtime = _runtime(prefix_cache_bytes=4096, prefix_page_size=2)
        miss = _req("miss", 4, dict(_spec("miss"), reuse_prefix=True))
        cold = _req("cold", 3, _spec("cold"))
        out = _logits_output(5)
        device = runtime.observer.after_forward(
            SimpleNamespace(reqs=[miss, cold]),
            _forward_batch([2, 3], [2, 0]),
            out,
            can_run_graph=False,
        )
        self.assertEqual(device.items[0].error, capture.PREFIX_CACHE_MISS)
        self.assertEqual(device.items[1].start, 0)
        torch.testing.assert_close(device.aux, out.hidden_states[2:])
        torch.testing.assert_close(device.last_hidden, out.last_hidden_states[2:])

    def test_full_capture_at_one_page_needs_no_hidden_admission(self):
        runtime = _runtime(prefix_cache_bytes=4096, prefix_page_size=4)
        req = _req("short", 4, dict(_spec("short"), reuse_prefix=True))
        out = _logits_output(4)
        device = runtime.observer.after_forward(
            SimpleNamespace(reqs=[req]), _forward_batch([4]), out, can_run_graph=False
        )
        self.assertIs(device.aux, out.hidden_states)
        self.assertIs(device.last_hidden, out.last_hidden_states)
        self.assertFalse(runtime.prefix_cache.slots)
        self.assertFalse(hasattr(req, "_spec_capture_pending_hidden"))

    def test_non_writer_ranks_and_decode_batches_capture_nothing(self):
        batch = SimpleNamespace(reqs=[_req("a", 2, _spec("a"))])
        out = _logits_output(2)
        observer = _runtime(is_writer=False).observer
        self.assertIsNone(
            observer.after_forward(batch, _forward_batch([2]), out, can_run_graph=False)
        )
        observer = _runtime().observer
        self.assertIsNone(
            observer.after_forward(
                batch, _forward_batch([1], extend=False), out, can_run_graph=False
            )
        )

    def test_batches_without_capture_requests_produce_no_output(self):
        batch = SimpleNamespace(reqs=[_req("plain", 2)])
        output = _runtime().observer.after_forward(
            batch, _forward_batch([2]), _logits_output(2), can_run_graph=False
        )
        self.assertIsNone(output)

    def test_capture_only_batch_keeps_whole_tensors(self):
        batch = SimpleNamespace(
            reqs=[_req("a", 2, _spec("a")), _req("b", 3, _spec("b"))]
        )
        out = _logits_output(5)
        device = _runtime().observer.after_forward(
            batch, _forward_batch([2, 3]), out, can_run_graph=False
        )
        self.assertIs(device.aux, out.hidden_states)
        self.assertIs(device.last_hidden, out.last_hidden_states)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_graph_outputs_survive_replay_and_host_copy(self):
        batch = SimpleNamespace(reqs=[_req("a", 2, _spec("a"))])
        out = _logits_output(2)
        out.hidden_states = out.hidden_states.cuda()
        out.last_hidden_states = out.last_hidden_states.cuda()
        aux_input = torch.full_like(out.hidden_states, 7)
        last_input = torch.full_like(out.last_hidden_states, 11)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out.hidden_states.copy_(aux_input)
            out.last_hidden_states.copy_(last_input)
        graph.replay()
        device = _runtime().observer.after_forward(
            batch, _forward_batch([2]), out, can_run_graph=True
        )
        aux_input.fill_(19)
        last_input.fill_(23)
        graph.replay()

        def copy_to_host(tensor):
            host = torch.empty_like(tensor, device="cpu", pin_memory=True)
            return host.copy_(tensor, non_blocking=True)

        host = device.copy_to_host(copy_to_host)
        torch.cuda.synchronize()
        torch.testing.assert_close(out.hidden_states, aux_input)
        torch.testing.assert_close(out.last_hidden_states, last_input)
        torch.testing.assert_close(host.aux, torch.full((2, 6), 7.0))
        torch.testing.assert_close(host.last_hidden, torch.full((2, 2), 11.0))

    def test_mixed_batch_gathers_capture_rows_and_rebases_items(self):
        reqs = [_req("plain", 2), _req("a", 3, _spec("a")), _req("b", 1, _spec("b"))]
        out = _logits_output(6)
        device = _runtime().observer.after_forward(
            SimpleNamespace(reqs=reqs),
            _forward_batch([2, 3, 1]),
            out,
            can_run_graph=False,
        )
        torch.testing.assert_close(device.aux, out.hidden_states[2:6])
        self.assertEqual([(i.rid, i.start) for i in device.items], [("a", 0), ("b", 3)])

    def test_missing_last_hidden_fails_only_requests_that_ask_for_it(self):
        reqs = [
            _req("both", 2, _spec("both")),
            _req("aux", 2, _spec("aux", features=("aux",))),
        ]
        device = _runtime().observer.after_forward(
            SimpleNamespace(reqs=reqs),
            _forward_batch([2, 2]),
            _logits_output(4, last=False),
            can_run_graph=False,
        )
        both, aux_only = device.items
        self.assertIn("last_hidden", both.error)
        self.assertIsNone(aux_only.error)

    def test_partial_row_outputs_fail_every_capture_request(self):
        device = _runtime().observer.after_forward(
            SimpleNamespace(reqs=[_req("a", 2, _spec("a"))]),
            _forward_batch([2]),
            _logits_output(2, indices=torch.tensor([1])),
            can_run_graph=False,
        )
        self.assertIn("subset", device.items[0].error)


class TestConsume(unittest.TestCase):
    def _consume(self, runtime, reqs, extend_lens, out):
        batch = SimpleNamespace(reqs=reqs)
        device = runtime.observer.after_forward(
            batch, _forward_batch(extend_lens), out, can_run_graph=False
        )
        host = device.copy_to_host(_host_copy)
        host.consume(batch, commits=None)
        return host

    def test_finished_requests_are_published_and_held(self):
        runtime = _runtime()
        reqs = [_req("a", 2, _spec("a")), _req("b", 3, _spec("b"))]
        out = _logits_output(5)
        self._consume(runtime, reqs, [2, 3], out)

        [(samples, future)] = runtime.sink.submissions
        self.assertEqual([spec["sample_id"] for spec, _, _, _ in samples], ["a", "b"])
        torch.testing.assert_close(samples[1][1], out.hidden_states[2:5])
        torch.testing.assert_close(samples[1][2], out.last_hidden_states[2:5])
        calls = runtime.defer_response.call_args_list
        self.assertEqual([call.args[0] for call in calls], reqs)
        self.assertTrue(all(call.args[1].future is future for call in calls))
        self.assertEqual(runtime.results, {})

    def test_errors_stream_immediately_with_an_error_result(self):
        runtime = _runtime()
        req = _req("a", 2, _spec("a"), finished=False)
        self._consume(runtime, [req], [2], _logits_output(2))

        self.assertEqual(runtime.sink.submissions, [])
        runtime.defer_response.assert_not_called()
        self.assertIn("max_new_tokens=0", runtime.results["a"]["error"])
        self.assertEqual(runtime.results["a"]["sample_id"], "a")


class TestExpandMask(unittest.TestCase):
    """Media requests: the plugin supplies the IDs and mask of the expanded prompt."""

    IMAGE = 900

    def _media_req(self, rid, num_image_tokens=3, *, finished=True, **spec_overrides):
        expanded = [1, *[self.IMAGE] * num_image_tokens, 50, 51]
        spec = {
            **_spec(rid),
            "expand_mask": {
                "unexpanded_input_ids": [1, self.IMAGE, 50, 51],
                "unexpanded_loss_mask": [0, 0, 1, 1],
                "slots": [
                    {
                        "kind": "image",
                        "span": [1, 2],
                        "rule": {
                            "placeholder_ids": [self.IMAGE],
                            "prefix": [],
                            "between": None,
                            "suffix": [],
                        },
                    }
                ],
                "max_length": 8,
                "min_loss_tokens": 1,
                "min_anchor": 0,
                "anchor_span": 2,
                "features": {"input_ids": "input_ids", "loss_mask": "loss_mask"},
            },
            **spec_overrides,
        }
        req = _req(rid, len(expanded), spec, finished=finished)
        # SGLang replaces media tokens with cache hashes far outside the vocabulary.
        req.origin_input_ids = [
            10**9 if token == self.IMAGE else token for token in expanded
        ]
        req.origin_input_ids_unpadded = expanded
        req.multimodal_inputs = SimpleNamespace(
            mm_items=[SimpleNamespace(offsets=[(1, num_image_tokens)])]
        )
        return req

    def _run(self, runtime, reqs, *, extend_lens=None, prefix_lens=None):
        extend_lens = extend_lens or [len(req.origin_input_ids) for req in reqs]
        batch = SimpleNamespace(reqs=reqs)
        out = _logits_output(sum(extend_lens))
        device = runtime.observer.after_forward(
            batch, _forward_batch(extend_lens, prefix_lens), out, can_run_graph=False
        )
        device.copy_to_host(_host_copy).consume(batch, commits=None)

    def test_expanded_ids_and_mask_are_published_with_their_counts(self):
        runtime = _runtime()
        self._run(runtime, [self._media_req("a")])

        [(samples, future)] = runtime.sink.submissions
        spec = samples[0][0]
        self.assertEqual(
            {item["name"]: item["data"] for item in spec["passthrough"]},
            {
                "input_ids": [1, self.IMAGE, self.IMAGE, self.IMAGE, 50, 51],
                "loss_mask": [0, 0, 0, 0, 1, 1],
            },
        )
        completion = runtime.defer_response.call_args.args[1]
        future.set_result([{"sample_id": "a", "features": {}}])
        completion.result()
        self.assertEqual(
            runtime.results["a"],
            {
                "sample_id": "a",
                "features": {},
                "num_tokens": 6,
                "valid_anchor_count": 1,
            },
        )

    def test_cancelling_reclaims_the_expanded_ids_and_mask(self):
        runtime = _runtime()
        self._run(runtime, [self._media_req("a")])
        runtime.defer_response.call_args.args[1].cancel()
        discarded = runtime.sink.discard_sample.call_args.args[0]
        self.assertEqual(
            [item["name"] for item in discarded["passthrough"]],
            ["input_ids", "loss_mask"],
        )

    def test_failed_and_skipped_rows_leave_siblings_untouched(self):
        runtime = _runtime()
        mismatched = self._media_req("mismatched")
        mismatched.origin_input_ids_unpadded[-1] = 7
        too_long = self._media_req("too_long", num_image_tokens=6)
        text = _req("text", 2, _spec("text"))
        self._run(runtime, [mismatched, too_long, text, self._media_req("ok")])

        [(samples, _)] = runtime.sink.submissions
        self.assertEqual([s[0]["sample_id"] for s in samples], ["text", "ok"])
        self.assertIn("text differs", runtime.results["mismatched"]["error"])
        self.assertIs(runtime.results["mismatched"]["retryable"], False)
        self.assertEqual(
            runtime.results["too_long"],
            {
                "sample_id": "too_long",
                "skipped": "too long: expanded length 9 exceeds max_length 8",
            },
        )

    def test_unsupported_requests_fail_without_a_retry(self):
        no_media = self._media_req("no_media")
        no_media.multimodal_inputs = None
        empty_media = self._media_req("empty_media")
        empty_media.multimodal_inputs = SimpleNamespace(mm_items=[])
        # e.g. LLaVA expands only the padded copy
        unexpanded = self._media_req("unexpanded")
        unexpanded.origin_input_ids_unpadded = [1, self.IMAGE, 50, 51]
        both = self._media_req("both", passthrough=[{"name": "input_ids"}])
        cases = {
            "no_media": (no_media, "processed no media"),
            "empty_media": (empty_media, "processed no media"),
            "unexpanded": (unexpanded, "this model is not supported"),
            "both": (both, "not both"),
        }
        for rid, (req, message) in cases.items():
            with self.subTest(rid):
                runtime = _runtime()
                self._run(runtime, [req])
                self.assertEqual(runtime.sink.submissions, [])
                self.assertIn(message, runtime.results[rid]["error"])
                self.assertIs(runtime.results[rid]["retryable"], False)

    def test_mtp_hidden_is_rejected_for_media(self):
        """Native MTP states depend on the embeddings of the whole prefix."""
        req = self._media_req("a")
        spec = capture.request_spec(req)
        spec["features"]["mtp_hidden"] = "mtp_hidden_states"
        with self.assertRaisesRegex(capture.ExpandMaskError, "mtp_hidden"):
            capture.resolve_expand_mask(req, spec)

    def test_chunked_prefill_aligns_once_the_prompt_is_complete(self):
        runtime = _runtime()
        req = self._media_req("a", finished=False)
        self._run(runtime, [req], extend_lens=[4], prefix_lens=[0])
        self.assertEqual(runtime.sink.submissions, [])
        req.finished = lambda: True
        self._run(runtime, [req], extend_lens=[2], prefix_lens=[4])

        [(samples, _)] = runtime.sink.submissions
        spec, aux, *_ = samples[0]
        self.assertEqual(aux.shape[0], 6)
        self.assertEqual(spec["passthrough"][1]["data"], [0, 0, 0, 0, 1, 1])

    def test_chunked_prefill_rejects_or_skips_on_first_chunk_without_buffers(self):
        too_long = self._media_req("too_long", num_image_tokens=6, finished=False)
        mismatched = self._media_req("mismatched", finished=False)
        mismatched.origin_input_ids_unpadded[-1] = 7

        runtime = _runtime()
        self._run(
            runtime, [too_long, mismatched], extend_lens=[4, 3], prefix_lens=[0, 0]
        )
        for rid in ("too_long", "mismatched"):
            self.assertIsNone(runtime._partials[rid].aux)
            self.assertIsNone(runtime._partials[rid].last_hidden)
            self.assertNotIn(rid, runtime.results)

        too_long.finished = lambda: True
        mismatched.finished = lambda: True
        self._run(
            runtime, [too_long, mismatched], extend_lens=[5, 3], prefix_lens=[4, 3]
        )
        self.assertEqual(runtime.sink.submissions, [])
        self.assertEqual(runtime._partials, {})
        self.assertEqual(
            runtime.results["too_long"],
            {
                "sample_id": "too_long",
                "skipped": "too long: expanded length 9 exceeds max_length 8",
            },
        )
        self.assertIn("text differs", runtime.results["mismatched"]["error"])
        self.assertIs(runtime.results["mismatched"]["retryable"], False)


class TestCaptureCompletion(unittest.TestCase):
    def _batch(self):
        runtime = _runtime()
        future = runtime.pending.submit(
            [(_spec(rid), None, None, None) for rid in "ab"]
        )
        completions = [
            capture.CaptureCompletion(
                future,
                i,
                2,
                rid,
                _spec(rid),
                runtime.results,
                runtime.sink.discard_sample,
            )
            for i, rid in enumerate("ab")
        ]
        return runtime, future, completions

    def test_metadata_is_applied_only_when_the_scheduler_reads_the_result(self):
        runtime, future, completions = self._batch()
        self.assertTrue(all(not item.done() for item in completions))
        future.set_result([{"sample_id": "a"}, {"sample_id": "b"}])
        self.assertEqual(runtime.results, {})
        for completion in completions:
            self.assertTrue(completion.done())
            self.assertIsNone(completion.result())
        self.assertEqual(
            runtime.results, {"a": {"sample_id": "a"}, "b": {"sample_id": "b"}}
        )
        self.assertFalse(completions[0].cancel())
        runtime.sink.discard_sample.assert_not_called()

    def test_failed_or_malformed_batches_produce_each_requests_error(self):
        for failure in (RuntimeError("put failed"), []):
            with self.subTest(failure=failure):
                runtime, future, completions = self._batch()
                if isinstance(failure, Exception):
                    future.set_exception(failure)
                else:
                    future.set_result(failure)
                for completion in completions:
                    completion.result()
                for rid in "ab":
                    self.assertEqual(runtime.results[rid]["sample_id"], rid)
                    self.assertIn("error", runtime.results[rid])

    def test_cancellation_suppresses_metadata_without_cancelling_siblings(self):
        runtime, future, (first, second) = self._batch()
        self.assertTrue(first.cancel())
        self.assertTrue(first.cancel())
        runtime.sink.discard_sample.assert_called_once_with(_spec("a"))
        self.assertTrue(first.done())
        self.assertFalse(future.cancelled())
        future.set_result([{"sample_id": "a"}, {"sample_id": "b"}])
        first.result()
        second.result()
        self.assertEqual(runtime.results, {"b": {"sample_id": "b"}})

    def test_cancel_after_publication_before_metadata_is_read(self):
        runtime, future, (first, second) = self._batch()
        future.set_result([{"sample_id": "a"}, {"sample_id": "b"}])
        self.assertTrue(first.cancel())
        first.result()
        second.result()
        runtime.sink.discard_sample.assert_called_once_with(_spec("a"))
        self.assertEqual(runtime.results, {"b": {"sample_id": "b"}})


class TestPendingCaptures(unittest.TestCase):
    def test_backpressure_waits_for_the_oldest_batch(self):
        runtime = _runtime(max_pending=1)
        first_future = runtime.pending.submit([(_spec("a"), None, None, None)])
        waited = []
        with mock.patch.object(
            capture, "wait_futures", side_effect=lambda fs: waited.extend(fs)
        ):
            runtime.pending.submit([(_spec("b"), None, None, None)])
        self.assertEqual(waited, [first_future])

    def test_completed_batches_are_released_before_the_next_submission(self):
        runtime = _runtime(max_pending=1)
        future = runtime.pending.submit([(_spec("a"), None, None, None)])
        future.set_result([{"sample_id": "a"}])
        previous = weakref.ref(future)
        runtime.sink.submissions.clear()
        del future
        with mock.patch.object(capture, "wait_futures") as wait:
            runtime.pending.submit([(_spec("b"), None, None, None)])
        wait.assert_not_called()
        self.assertIsNone(previous())


class FakeStreamer:
    has_additional_customized_info = False

    def should_build_additional_customized_info(self):
        return True

    def build_additional_customized_info(self, reqs):
        return {}


class FakeBuildingStreamer(FakeStreamer):
    has_additional_customized_info = True

    def build_additional_customized_info(self, reqs):
        return {"other": [["x"] for _ in reqs]}


class TestStreamer(unittest.TestCase):
    def test_streamer_returns_each_result_once(self):
        streamer = capture.capture_streamer_class(FakeStreamer)()
        self.assertTrue(streamer.has_additional_customized_info)
        self.assertFalse(streamer.should_build_additional_customized_info())

        streamer.spec_capture_results = {"a": {"sample_id": "a"}}
        reqs = [SimpleNamespace(rid="a"), SimpleNamespace(rid="plain")]
        self.assertTrue(streamer.should_build_additional_customized_info())
        self.assertEqual(
            streamer.build_additional_customized_info(reqs),
            {"spec_capture": [[{"sample_id": "a"}], []]},
        )
        self.assertFalse(streamer.should_build_additional_customized_info())

    def test_streamer_keeps_fields_of_the_class_it_extends(self):
        streamer = capture.capture_streamer_class(FakeBuildingStreamer)()
        streamer.spec_capture_results = {"a": {"sample_id": "a"}}
        info = streamer.build_additional_customized_info([SimpleNamespace(rid="a")])
        self.assertEqual(
            info, {"other": [["x"]], "spec_capture": [[{"sample_id": "a"}]]}
        )


@dataclass
class _MatchParams:
    key: tuple
    req: object


class TestRadixPrefixCache(unittest.TestCase):
    def test_radix_match_shortens_an_uncovered_kv_hit_before_forward(self):
        hidden = prefix_cache.HiddenPrefixCache(4096, 2, is_writer=False)
        hidden.slots = {10: 0}
        tree = SimpleNamespace(
            _spec_capture_hidden=hidden,
            path_device_indices=lambda node: torch.tensor([10, 11, 20, 21][:node]),
        )
        req = _req("match", 5, dict(_spec("match"), reuse_prefix=True))

        def native_match(tree, params):
            length = len(params.key)
            return SimpleNamespace(device_prefix_len=length, last_device_node=length)

        params = _MatchParams((1, 2, 3, 4), req)
        result = prefix_cache.match_prefix(native_match, tree, params)
        self.assertEqual(result.device_prefix_len, 2)
        self.assertEqual(req._spec_capture_kv_page_heads, [10])
        hidden.release(torch.tensor([10, 11]))
        self.assertEqual(
            prefix_cache.match_prefix(native_match, tree, params).device_prefix_len, 0
        )

    def test_hidden_budget_requests_kv_eviction_before_publishing_more_pages(self):
        hidden = prefix_cache.HiddenPrefixCache(128, 2, is_writer=False)
        old_req = _req("old", 5, dict(_spec("old"), reuse_prefix=True))
        logits = _logits_output(5)
        tensors = (logits.hidden_states, logits.last_hidden_states)
        hidden.stage(old_req, 0, 5, tensors, copy=False)
        hidden.insert([10, 20], old_req._spec_capture_pending_hidden)
        req = _req("new", 7, dict(_spec("new"), reuse_prefix=True))
        req.kv = SimpleNamespace(cache_protected_len=0, req_pool_idx=0)
        logits = _logits_output(7)
        hidden.stage(
            req, 0, 7, (logits.hidden_states, logits.last_hidden_states), copy=False
        )
        evicted = []

        def evict(params, *, satisfied):
            evicted.append(params.num_tokens)
            # The first victim is a KV-only page, and another request pins page 20.
            hidden.release(torch.tensor([90, 91]))
            self.assertFalse(satisfied())
            hidden.release(torch.tensor([10, 11]))
            self.assertFalse(satisfied())

        tree = SimpleNamespace(
            _spec_capture_hidden=hidden,
            evict_until=evict,
            full_evictable_size=lambda: 4,
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.tensor([[30, 31, 40, 41, 50, 51, 60]])
            ),
        )

        def publish(tree, req, *, up_to):
            self.assertEqual(up_to, 2)
            req.kv.cache_protected_len = up_to

        base_cache = types.ModuleType("sglang.srt.mem_cache.base_prefix_cache")
        base_cache.EvictParams = SimpleNamespace
        with mock.patch.dict(sys.modules, {base_cache.__name__: base_cache}):
            prefix_cache.checkpoint(publish, tree, req, up_to=7)
        self.assertEqual(evicted, [4])
        self.assertEqual(set(hidden.slots), {20, 30})
        self.assertIsNone(req._spec_capture_pending_hidden)


class _UnifiedRadixCache:
    page_size = logical_page_size = 256
    cache_controller = linker = uocr_doc_reuse = None
    disable = False
    tree_core = SimpleNamespace(is_eagle=False)

    def supports_mamba(self):
        return False


def _fake_sglang_modules(features, *, chunked_prefill_size=-1, attn_tp_rank=0):
    disaggregation = types.ModuleType("sglang.srt.disaggregation.mode")
    disaggregation.DisaggregationMode = SimpleNamespace(NULL="null")
    runtime_context = types.ModuleType("sglang.srt.runtime_context")
    runtime_context.get_exec = lambda: SimpleNamespace(features=features)
    runtime_context.get_parallel = lambda: SimpleNamespace(
        attn_tp_rank=attn_tp_rank, pp_size=1
    )
    runtime_context.get_schedule = lambda: SimpleNamespace(
        chunked_prefill_size=chunked_prefill_size
    )
    radix = types.ModuleType("sglang.srt.mem_cache.unified_radix_cache")
    radix.UnifiedRadixCache = _UnifiedRadixCache
    return {
        radix.__name__: radix,
        "sglang.srt.disaggregation.mode": disaggregation,
        "sglang.srt.runtime_context": runtime_context,
    }


class _ModelRunner:
    forward_observer = None
    model_config = SimpleNamespace(hidden_size=8)
    max_total_num_tokens = 4096
    dtype = torch.bfloat16


def _scheduler():
    scheduler = SimpleNamespace(
        tp_worker=SimpleNamespace(model_runner=_ModelRunner()),
        output_streamer=SimpleNamespace(),
        defer_response=mock.Mock(),
        disaggregation_mode="null",
        tree_cache=_UnifiedRadixCache(),
    )
    return scheduler


def _fake_npu_device_parse():
    """Parse ``npu`` device strings into stand-ins on hosts without torch_npu.

    ``torch.device("npu")`` only resolves when the torch_npu backend is
    registered; these tests exercise the plugin's generic device logic, so
    the parse itself is mocked locally and never touches other tests.
    """
    real_device = torch.device

    def parse(*args):
        if args and isinstance(args[0], str) and args[0].startswith("npu"):
            text = args[0]
            index = args[1] if len(args) > 1 else None
            if ":" in text:
                _, _, suffix = text.partition(":")
                index = int(suffix)
            return SimpleNamespace(type="npu", index=index)
        return real_device(*args)

    return mock.patch.object(capture.torch, "device", side_effect=parse)


class TestModelDevice(unittest.TestCase):
    def test_missing_device_yields_none_and_invalid_device_raises(self):
        self.assertIsNone(capture._model_device(SimpleNamespace()))
        with self.assertRaises(RuntimeError):
            capture._model_device(SimpleNamespace(device="not-a-device"))

    def test_explicit_index_wins_over_gpu_id(self):
        runner = SimpleNamespace(device=torch.device("cuda", 2), gpu_id=1)
        self.assertEqual(capture._model_device(runner), torch.device("cuda", 2))

    def test_missing_index_is_filled_from_gpu_id(self):
        # Generic logic on a device type every torch build knows.
        runner = SimpleNamespace(device="meta", gpu_id=1)
        self.assertEqual(capture._model_device(runner), torch.device("meta", 1))

    def test_split_npu_device_and_gpu_id(self):
        # The NPU fork's real interface: device="npu", gpu_id=<logical card>.
        with _fake_npu_device_parse():
            device = capture._model_device(SimpleNamespace(device="npu", gpu_id=1))
        self.assertEqual((device.type, device.index), ("npu", 1))

    @unittest.skipUnless(hasattr(torch, "npu"), "requires torch_npu")
    def test_real_npu_device_parse(self):
        runner = SimpleNamespace(device="npu", gpu_id=1)
        self.assertEqual(capture._model_device(runner), torch.device("npu", 1))


class TestInstall(unittest.TestCase):
    FEATURES = dict(
        enable_return_aux_hidden_states=True,
        aux_hidden_state_capture="dflash",
        return_aux_hidden_state_layer_ids=[1, 3],
        return_hidden_states_mode="full",
    )

    def _install(self, scheduler=None, env=None, **overrides):
        fields = {**self.FEATURES, **overrides}
        chunked = fields.pop("chunked_prefill_size", -1)
        modules = _fake_sglang_modules(
            SimpleNamespace(**fields), chunked_prefill_size=chunked
        )
        scheduler = scheduler or _scheduler()
        with (
            mock.patch.dict(sys.modules, modules),
            mock.patch.dict(os.environ, env or {"MOONCAKE_PROTOCOL": "tcp"}),
        ):
            return scheduler, capture.install(scheduler)

    def test_advertises_only_usable_radix_capacity(self):
        env = {"MOONCAKE_PROTOCOL": "tcp"}
        env["SGLANG_SPEC_CAPTURE_PREFIX_CACHE_BYTES"] = str(2 * 256 * 3 * 8 * 2)
        scheduler, runtime = self._install(env=env)
        self.assertEqual(runtime.prefix_cache.page_size, 256)
        self.assertIs(runtime.prefix_cache, scheduler.tree_cache._spec_capture_hidden)
        result = SimpleNamespace(internal_state={})
        specforge_sglang_capture._capture_internal_state(result, scheduler)
        self.assertEqual(result.internal_state["spec_capture_prefix_page_size"], 256)
        self.assertEqual(
            result.internal_state["spec_capture_prefix_capacity_tokens"], 512
        )

        env["SGLANG_SPEC_CAPTURE_PREFIX_CACHE_BYTES"] = "4096"
        scheduler, runtime = self._install(env=env)
        self.assertIsNone(runtime.prefix_cache)
        result = SimpleNamespace(internal_state={})
        specforge_sglang_capture._capture_internal_state(result, scheduler)
        self.assertNotIn("spec_capture_prefix_page_size", result.internal_state)

    def test_wires_observer_completions_and_results(self):
        scheduler, runtime = self._install()
        self.assertIs(
            scheduler.tp_worker.model_runner.forward_observer, runtime.observer
        )
        self.assertIs(runtime.defer_response, scheduler.defer_response)
        self.assertIs(scheduler.output_streamer.spec_capture_results, runtime.results)
        self.assertIs(scheduler._specforge_capture_runtime, runtime)
        self.assertEqual(runtime.sink.aux_layer_ids, [1, 3])
        self.assertTrue(runtime.is_writer)
        self.assertFalse(runtime.gpu_put)

    def test_captured_post_norm_hidden_reconstructs_target_logits(self):
        hidden = torch.tensor([[1.0, 2.0], [-3.0, 4.0]])
        head_weight = torch.tensor([[1.0, -2.0], [3.0, 0.5], [-1.0, 4.0]])
        for multiplier in (None, 1.0, 24.0):
            for can_run_graph in (False, True):
                with self.subTest(multiplier=multiplier, can_run_graph=can_run_graph):
                    scheduler = _scheduler()
                    scheduler.tp_worker.model_runner.model_config = SimpleNamespace(
                        hf_text_config=SimpleNamespace(
                            logits_mup_width_multiplier=multiplier
                        ),
                        hf_config=SimpleNamespace(),
                    )
                    _, runtime = self._install(scheduler)
                    out = _logits_output(2)
                    out.last_hidden_states = hidden.clone()
                    device = runtime.observer.after_forward(
                        SimpleNamespace(reqs=[_req("a", 2, _spec("a"))]),
                        _forward_batch([2]),
                        out,
                        can_run_graph=can_run_graph,
                    )
                    # SGLang returns unscaled post-norm states; SpecForge folds
                    # the target's logits scaling into the frozen head weights.
                    scale = multiplier or 1.0
                    target_logits = (hidden / scale) @ head_weight.T
                    folded_head_weight = head_weight / scale
                    reconstructed_logits = device.last_hidden @ folded_head_weight.T
                    torch.testing.assert_close(reconstructed_logits, target_logits)
                    torch.testing.assert_close(device.last_hidden, hidden)
                    torch.testing.assert_close(device.aux, out.hidden_states)

    def test_rejects_servers_missing_required_flags(self):
        for overrides, match in (
            (dict(aux_hidden_state_capture=None), "--enable-return-aux-hidden-states"),
            (dict(return_hidden_states_mode=None), "--return-hidden-states-mode full"),
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(RuntimeError, match):
                    self._install(**overrides)

    def test_accepts_chunked_prefill_at_install(self):
        env = {
            "MOONCAKE_PROTOCOL": "tcp",
            "SGLANG_SPEC_CAPTURE_PREFIX_CACHE_BYTES": str(2 * 256 * 3 * 8 * 2),
        }
        with self.assertLogs(capture.logger, level="INFO") as logs:
            scheduler, runtime = self._install(env=env, chunked_prefill_size=8192)
        self.addCleanup(runtime.sink._executor.shutdown)
        self.assertIn("chunked_prefill_size=8192", logs.output[-1])
        self.assertIsNone(runtime.prefix_cache)
        result = SimpleNamespace(internal_state={})
        specforge_sglang_capture._capture_internal_state(result, scheduler)
        self.assertNotIn("spec_capture_prefix_page_size", result.internal_state)

    def test_mtp_hidden_capture_does_not_advertise_prefix_reuse(self):
        env = {
            "MOONCAKE_PROTOCOL": "tcp",
            "SGLANG_SPEC_CAPTURE_PREFIX_CACHE_BYTES": str(2 * 256 * 3 * 8 * 2),
        }
        scheduler, runtime = self._install(
            env=env, enable_return_mtp_hidden_states=True
        )
        self.addCleanup(runtime.sink._executor.shutdown)
        self.assertIsNone(runtime.prefix_cache)
        result = SimpleNamespace(internal_state={})
        specforge_sglang_capture._capture_internal_state(result, scheduler)
        self.assertTrue(result.internal_state["spec_capture_mtp_hidden"])
        self.assertNotIn("spec_capture_prefix_capacity_tokens", result.internal_state)

    def test_rejects_pd_disaggregation_at_install(self):
        for mode in ("prefill", "decode"):
            with self.subTest(mode=mode):
                scheduler = _scheduler()
                scheduler.disaggregation_mode = mode
                with self.assertRaisesRegex(RuntimeError, "PD disaggregation"):
                    self._install(scheduler)

    def test_npu_server_selects_host_publication(self):
        scheduler = _scheduler()
        scheduler.tp_worker.model_runner.device = "npu:1"
        env = {"MOONCAKE_PROTOCOL": "rdma", "ASCEND_RT_VISIBLE_DEVICES": "0,1"}
        with _fake_npu_device_parse():
            _, runtime = self._install(scheduler, env=env)
        self.addCleanup(runtime.sink._executor.shutdown)
        self.assertFalse(runtime.gpu_put)
        self.assertFalse(runtime.sink.gpu_put)
        self.assertEqual(
            (runtime.sink.device.type, runtime.sink.device.index), ("npu", 1)
        )

    def test_npu_split_device_and_gpu_id_binds_the_right_card(self):
        # Regression: the NPU fork reports device="npu" and gpu_id separately;
        # the sink must not fall back to card 0.
        scheduler = _scheduler()
        scheduler.tp_worker.model_runner.device = "npu"
        scheduler.tp_worker.model_runner.gpu_id = 1
        with _fake_npu_device_parse():
            _, runtime = self._install(scheduler)
        self.addCleanup(runtime.sink._executor.shutdown)
        self.assertEqual(
            (runtime.sink.device.type, runtime.sink.device.index), ("npu", 1)
        )

    def test_npu_rejects_device_publication_at_install(self):
        scheduler = _scheduler()
        scheduler.tp_worker.model_runner.device = "npu:0"
        env = {"MOONCAKE_PROTOCOL": "rdma", "SGLANG_SPEC_CAPTURE_GPU_PUT": "1"}
        with _fake_npu_device_parse():
            with self.assertRaisesRegex(ValueError, "SGLANG_SPEC_CAPTURE_GPU_PUT"):
                self._install(scheduler, env=env)

    def test_npu_rejects_nvlink_at_install(self):
        scheduler = _scheduler()
        scheduler.tp_worker.model_runner.device = "npu:0"
        with _fake_npu_device_parse():
            with self.assertRaisesRegex(ValueError, "nvlink"):
                self._install(scheduler, env={"MOONCAKE_PROTOCOL": "nvlink"})

    def test_cuda_server_keeps_device_publication(self):
        scheduler = _scheduler()
        scheduler.tp_worker.model_runner.device = "cuda:0"
        env = {"MOONCAKE_PROTOCOL": "rdma", "SGLANG_SPEC_CAPTURE_GPU_PUT": "1"}
        with (
            mock.patch.object(torch.version, "cuda", "12.4"),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
        ):
            _, runtime = self._install(scheduler, env=env)
        self.addCleanup(runtime.sink._executor.shutdown)
        self.assertTrue(runtime.gpu_put)
        self.assertTrue(runtime.sink.gpu_put)

    def test_rocm_auto_mode_stays_on_host_publication(self):
        # ROCm also reports device.type "cuda", but torch.version.cuda is
        # None; auto RDMA mode must keep its historical host publication.
        scheduler = _scheduler()
        scheduler.tp_worker.model_runner.device = "cuda:0"
        with (
            mock.patch.object(torch.version, "cuda", None),
            mock.patch.object(torch.cuda, "is_available", return_value=True),
        ):
            _, runtime = self._install(scheduler, env={"MOONCAKE_PROTOCOL": "rdma"})
        self.addCleanup(runtime.sink._executor.shutdown)
        self.assertFalse(runtime.gpu_put)

    def test_rejects_sglang_builds_without_the_extension_points(self):
        for missing in ("forward_observer", "defer_response"):
            with self.subTest(missing=missing):
                scheduler = _scheduler()
                if missing == "forward_observer":
                    scheduler.tp_worker.model_runner = SimpleNamespace()
                else:
                    del scheduler.defer_response
                with self.assertRaisesRegex(RuntimeError, "forward observers"):
                    self._install(scheduler)

    def test_nvlink_publishes_device_tensors_into_a_lazy_arena(self):
        env = {
            "MOONCAKE_PROTOCOL": "nvlink",
            "SGLANG_SPEC_CAPTURE_ARENA_BYTES": str(1 << 30),
        }
        with self.assertLogs(capture.logger, "INFO") as logs:
            _, runtime = self._install(env=env)
        self.assertTrue(runtime.gpu_put)
        self.assertIn("nvlink publication", logs.output[-1])
        self.assertIsNone(runtime.sink._nvlink)  # allocated on the first capture

    def test_nvlink_rejects_a_missing_arena_size_and_host_publication(self):
        nvlink = {"MOONCAKE_PROTOCOL": "nvlink"}
        with mock.patch.dict(os.environ):
            os.environ.pop("SGLANG_SPEC_CAPTURE_ARENA_BYTES", None)
            with self.assertRaisesRegex(ValueError, "SGLANG_SPEC_CAPTURE_ARENA_BYTES"):
                self._install(env=nvlink)
        nvlink["SGLANG_SPEC_CAPTURE_ARENA_BYTES"] = str(1 << 30)
        with self.assertRaisesRegex(ValueError, "conflicts"):
            self._install(env={**nvlink, "SGLANG_SPEC_CAPTURE_GPU_PUT": "0"})

    def test_internal_state_advertises_control_before_gpu_allocation(self):
        env = {
            "MOONCAKE_PROTOCOL": "nvlink",
            "MOONCAKE_LOCAL_HOSTNAME": "127.0.0.1",
            "SGLANG_SPEC_CAPTURE_ARENA_BYTES": "4096",
        }
        scheduler, runtime = self._install(env=env)
        self.addCleanup(runtime.sink._executor.shutdown)
        result = SimpleNamespace(internal_state={"existing": "value"})
        with mock.patch.dict(os.environ, env, clear=True):
            returned = specforge_sglang_capture._capture_internal_state(
                result, scheduler
            )
            self.addCleanup(runtime.sink._control_listener.close)
            self.assertIs(returned, result)
            self.assertEqual(result.internal_state["existing"], "value")
            self.assertEqual(
                result.internal_state["spec_capture_control"],
                runtime.sink.control_endpoint(),
            )
        self.assertIsNone(runtime.sink._nvlink)

    def test_internal_state_omits_control_for_store_protocols_and_nonwriters(self):
        for protocol, writer in (("tcp", True), ("rdma", True), ("nvlink", False)):
            with self.subTest(protocol=protocol, writer=writer):
                scheduler, runtime = self._install()
                self.addCleanup(runtime.sink._executor.shutdown)
                runtime.is_writer = writer
                result = SimpleNamespace(internal_state={"existing": "value"})
                with mock.patch.dict(os.environ, {"MOONCAKE_PROTOCOL": protocol}):
                    specforge_sglang_capture._capture_internal_state(result, scheduler)
                self.assertEqual(
                    result.internal_state,
                    {
                        "existing": "value",
                        "spec_capture_backend": "plugin",
                        "spec_capture_method": "dflash",
                        "spec_capture_aux_layer_ids": [1, 3],
                        "spec_capture_expand_mask": True,
                    },
                )
                self.assertIsNone(runtime.sink._control_listener)

    def test_internal_state_marks_only_installed_capture(self):
        # server_capture: auto reads this marker from /server_info.
        result = SimpleNamespace(internal_state={"existing": "value"})
        specforge_sglang_capture._capture_internal_state(result, SimpleNamespace())
        self.assertEqual(result.internal_state, {"existing": "value"})


class TestRegister(unittest.TestCase):
    def _fake_hook_registry(self):
        registered = []
        module = types.ModuleType("sglang.srt.plugins.hook_registry")
        module.HookType = SimpleNamespace(
            AFTER="after", BEFORE="before", AROUND="around"
        )
        module.HookRegistry = SimpleNamespace(
            register=lambda target, hook, hook_type: registered.append(
                (target, hook_type)
            )
        )
        return registered, {"sglang.srt.plugins.hook_registry": module}

    def test_disabled_plugin_registers_nothing(self):
        registered, modules = self._fake_hook_registry()
        with (
            mock.patch.dict(sys.modules, modules),
            mock.patch.dict(os.environ, {"SPECFORGE_SPEC_CAPTURE": "0"}),
        ):
            specforge_sglang_capture.register()
        self.assertEqual(registered, [])

    def test_enabled_plugin_hooks_only_scheduler_when_prefix_budget_unset_or_zero(self):
        scheduler_hooks = [
            (
                "sglang.srt.managers.scheduler.Scheduler.get_output_streamer_class",
                "after",
            ),
            ("sglang.srt.managers.scheduler.Scheduler.__init__", "after"),
            (
                "sglang.srt.managers.scheduler.Scheduler.get_internal_state",
                "after",
            ),
        ]
        for extra_env in ({}, {"SGLANG_SPEC_CAPTURE_PREFIX_CACHE_BYTES": "0"}):
            with self.subTest(extra_env=extra_env):
                registered, modules = self._fake_hook_registry()
                env = {"SPECFORGE_SPEC_CAPTURE": "1", **extra_env}
                with (
                    mock.patch.dict(sys.modules, modules),
                    mock.patch.dict(os.environ, env, clear=True),
                ):
                    specforge_sglang_capture.register()
                self.assertEqual(registered, scheduler_hooks)

    def test_enabled_plugin_hooks_radix_cache_with_public_reset_when_budget_positive(
        self,
    ):
        registered, modules = self._fake_hook_registry()
        env = {
            "SPECFORGE_SPEC_CAPTURE": "1",
            "SGLANG_SPEC_CAPTURE_PREFIX_CACHE_BYTES": "4096",
        }
        with (
            mock.patch.dict(sys.modules, modules),
            mock.patch.dict(os.environ, env, clear=True),
        ):
            specforge_sglang_capture.register()
        self.assertEqual(
            registered,
            [
                (
                    "sglang.srt.managers.scheduler.Scheduler.get_output_streamer_class",
                    "after",
                ),
                ("sglang.srt.managers.scheduler.Scheduler.__init__", "after"),
                (
                    "sglang.srt.managers.scheduler.Scheduler.get_internal_state",
                    "after",
                ),
                (f"{prefix_cache._UNIFIED_RADIX_CACHE}.match_prefix", "around"),
                (f"{prefix_cache._UNIFIED_RADIX_CACHE}.checkpoint_into_tree", "around"),
                (f"{prefix_cache._UNIFIED_RADIX_CACHE}._apply_cache_action", "before"),
                (f"{prefix_cache._UNIFIED_RADIX_CACHE}.reset", "before"),
                (f"{prefix_cache._UNIFIED_RADIX_CACHE}.on_release", "before"),
            ],
        )


class TestChunkedPrefill(unittest.TestCase):
    def _run_step(
        self, runtime, reqs, extend_lens, prefix_lens, logits, *, can_run_graph=False
    ):
        batch = SimpleNamespace(reqs=reqs)
        device = runtime.observer.after_forward(
            batch,
            _forward_batch(extend_lens, prefix_lens),
            logits,
            can_run_graph=can_run_graph,
        )
        if device is not None:
            device.copy_to_host(_host_copy).consume(batch, [])

    @staticmethod
    def _logits(aux, last, mtp=None):
        return SimpleNamespace(
            hidden_states=aux,
            last_hidden_states=last,
            mtp_hidden_states=mtp,
            hidden_states_token_indices=None,
        )

    def test_assembles_interleaved_chunked_and_single_shot_prefills(self):
        runtime = _runtime()
        spec_c = _spec("c")
        spec_c["features"]["mtp_hidden"] = "mtp_hidden_states"
        req_c = _req("c", 6, spec_c, finished=False)
        c_aux, c_last, c_mtp = torch.randn(6, 6), torch.randn(6, 2), torch.randn(6, 4)

        self._run_step(
            runtime,
            [req_c],
            [4],
            [0],
            self._logits(c_aux[:4].clone(), c_last[:4].clone(), c_mtp[:4].clone()),
        )
        self.assertEqual(runtime.sink.submissions, [])

        req_plain = _req("plain", 2, finished=True)
        req_single = _req("single", 3, _spec("single"), finished=True)
        req_aux = _req("aux", 5, _spec("aux", features=("aux",)), finished=False)
        req_c.finished = lambda: True

        s_aux, s_last = torch.randn(3, 6), torch.randn(3, 2)
        b_aux, b_last = torch.randn(5, 6), torch.randn(5, 2)
        self._run_step(
            runtime,
            [req_plain, req_single, req_aux, req_c],
            [2, 3, 3, 2],
            [0, 0, 0, 4],
            self._logits(
                torch.cat([torch.zeros(2, 6), s_aux, b_aux[:3], c_aux[4:]], dim=0),
                torch.cat([torch.zeros(2, 2), s_last, b_last[:3], c_last[4:]], dim=0),
                torch.cat([torch.zeros(8, 4), c_mtp[4:]], dim=0),
            ),
        )
        samples, _ = runtime.sink.submissions[0]
        self.assertEqual([s[0]["sample_id"] for s in samples], ["single", "c"])
        torch.testing.assert_close(samples[0][1], s_aux)
        torch.testing.assert_close(samples[0][2], s_last)
        torch.testing.assert_close(samples[1][1], c_aux)
        torch.testing.assert_close(samples[1][2], c_last)
        torch.testing.assert_close(samples[1][3], c_mtp)
        # Only requested artifacts allocate buffers in _PartialCapture.
        self.assertIsNone(runtime._partials["aux"].last_hidden)
        self.assertIsNone(runtime._partials["aux"].mtp_hidden)

        req_aux.finished = lambda: True
        self._run_step(
            runtime, [req_aux], [2], [3], self._logits(b_aux[3:], b_last[3:])
        )
        aux_samples, _ = runtime.sink.submissions[1]
        torch.testing.assert_close(aux_samples[0][1], b_aux)
        self.assertIsNone(aux_samples[0][2])
        self.assertEqual(runtime._partials, {})

    def test_invalid_chunk_sequences_report_errors_and_clear_partials(self):
        cases = (
            (
                "prefix_cache",
                8,
                [(2, 3, False, True), (5, 3, True, True)],
                "prefix cache",
            ),
            (
                "discontinuity",
                10,
                [(0, 4, False, True), (6, 4, True, True)],
                "discontinuity",
            ),
            (
                "early_missing",
                8,
                [(0, 4, False, False), (4, 4, True, True)],
                "last_hidden",
            ),
            ("premature_finish", 8, [(0, 4, True, True)], "finished after 4 of 8"),
            (
                "unfinished_final",
                8,
                [(0, 4, False, True), (4, 4, False, True)],
                "max_new_tokens=0",
            ),
            ("overflow", 4, [(2, 3, False, True)], "exceeds 4 prompt tokens"),
            (
                "negative_prefix",
                4,
                [(-1, 4, True, True)],
                "invalid prefill chunk range",
            ),
        )
        for name, prompt_len, steps, match in cases:
            with self.subTest(case=name):
                runtime = _runtime()
                req = _req(name, prompt_len, _spec(name), finished=False)
                for idx, (prefix, length, finished, has_last) in enumerate(steps):
                    req.finished = lambda done=finished: done
                    self._run_step(
                        runtime,
                        [req],
                        [length],
                        [prefix],
                        _logits_output(length, last=has_last),
                    )
                    if idx < len(steps) - 1:
                        self.assertNotIn(name, runtime.results)
                self.assertIn(match, runtime.results[name]["error"])
                self.assertEqual(runtime.sink.submissions, [])
                self.assertEqual(runtime._partials, {})

        runtime = _runtime()
        bad_json = _req("bad_json", 4, finished=True)
        bad_json.sampling_params.custom_params = {"spec_capture": "{bad"}
        self._run_step(runtime, [bad_json], [2], [2], _logits_output(2))
        self.assertIn("invalid spec_capture", runtime.results["bad_json"]["error"])
        self.assertEqual(runtime._partials, {})

    def test_retraction_restart_and_abort_cleanup(self):
        import gc

        class FINISH_ABORT:
            pass

        # Retraction restart from prefix_len=0 replaces stale partial.
        runtime = _runtime()
        req = _req("retract", 6, _spec("r"), finished=False)
        self._run_step(runtime, [req], [3], [0], _logits_output(3))
        fresh_aux, fresh_last = torch.ones(6, 6) * 7.0, torch.ones(6, 2) * -3.0
        self._run_step(
            runtime, [req], [3], [0], self._logits(fresh_aux[:3], fresh_last[:3])
        )
        req.finished = lambda: True
        self._run_step(
            runtime, [req], [3], [3], self._logits(fresh_aux[3:], fresh_last[3:])
        )
        torch.testing.assert_close(runtime.sink.submissions[0][0][0][1], fresh_aux)

        # Overlap mid-chunk FINISH_ABORT clears _partials without leaking runtime.results.
        runtime = _runtime()
        mid = _req("mid_abort", 8, _spec("m"), finished=False)
        self._run_step(runtime, [mid], [4], [0], _logits_output(4))
        mid.finished_reason = FINISH_ABORT()
        mid.finished = lambda: True
        self._run_step(runtime, [mid], [4], [4], _logits_output(4))
        self.assertEqual(runtime._partials, {})
        self.assertEqual(runtime.results, {})
        self.assertEqual(runtime.sink.submissions, [])

        # Request GC'd between chunks releases partial buffers via weakref.finalize.
        dropped = _req("gc_abort", 8, _spec("g"), finished=False)
        self._run_step(runtime, [dropped], [4], [0], _logits_output(4))
        buf_ref = weakref.ref(runtime._partials["gc_abort"].aux)
        del dropped
        gc.collect()
        self.assertNotIn("gc_abort", runtime._partials)
        self.assertIsNone(buf_ref())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for gpu_put test")
    def test_gpu_put_chunked_prefill_assembles_across_streams(self):
        runtime = _runtime(gpu_put=True)
        req = _req("gpu_r", 6, _spec("g"), finished=False)
        full_aux, full_last = torch.randn(6, 6, device="cuda"), torch.randn(
            6, 2, device="cuda"
        )
        forward_stream, schedule_stream = torch.cuda.Stream(), torch.cuda.Stream()

        for start, length, is_last in ((0, 4, False), (4, 2, True)):
            req.finished = lambda done=is_last: done
            batch = SimpleNamespace(reqs=[req])
            with torch.cuda.stream(forward_stream):
                logits = self._logits(
                    full_aux[start : start + length].clone(),
                    full_last[start : start + length].clone(),
                )
                device = runtime.observer.after_forward(
                    batch,
                    _forward_batch([length], [start]),
                    logits,
                    can_run_graph=False,
                )
                host = device.copy_to_host(_host_copy)
            with torch.cuda.stream(schedule_stream):
                host.consume(batch, [])

        runtime.sink.ready_events[0].synchronize()
        samples, _ = runtime.sink.submissions[0]
        self.assertTrue(samples[0][1].is_cuda and samples[0][2].is_cuda)
        torch.testing.assert_close(samples[0][1], full_aux)
        torch.testing.assert_close(samples[0][2], full_last)


if __name__ == "__main__":
    unittest.main()
