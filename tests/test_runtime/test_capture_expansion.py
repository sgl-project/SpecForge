# coding=utf-8
"""Aligning a client loss mask to the prompt SGLang expanded for its media.

A wrong alignment trains on the wrong tokens without failing, so these tests
cover what each expansion rule accepts and everything it must reject.
"""

import itertools
import os
import sys
import unittest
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

from specforge_sglang_capture.expansion import (  # noqa: E402
    ExpandMaskError,
    IneligibleSampleError,
    count_valid_anchors,
    expand_prompt,
    read_media_runs,
)

from specforge.algorithms.common.batch_shapes import eligible_anchors  # noqa: E402
from specforge.data.loss_mask import has_valid_anchor  # noqa: E402

IMAGE, VIDEO, AUDIO = 900, 901, 902
OPEN, CLOSE = 800, 801  # <|vision_start|>, <|vision_end|>
AUDIO_OPEN, AUDIO_CLOSE = 802, 803
TIME = [700, 701, 702]  # tokens a timestamp is made of


def _one_run(placeholder_id):
    return {
        "placeholder_ids": [placeholder_id],
        "prefix": [],
        "between": None,
        "suffix": [],
    }


RULES = {
    "image": _one_run(IMAGE),
    "audio": _one_run(AUDIO),
    # Qwen3-VL: each frame group is preceded by its timestamp
    "video": {
        "placeholder_ids": [VIDEO],
        "prefix": [TIME, OPEN],
        "between": [CLOSE, TIME, OPEN],
        "suffix": [CLOSE],
    },
    # Qwen3-Omni: the audio track is interleaved with the frames
    "video_with_audio": {
        "placeholder_ids": [VIDEO, AUDIO],
        "prefix": [AUDIO_OPEN],
        "between": [],
        "suffix": [AUDIO_CLOSE],
    },
}
VIDEO_REGION = [700, 701, OPEN, VIDEO, VIDEO, CLOSE, 702, OPEN, VIDEO, VIDEO, CLOSE]
TRACK_REGION = [AUDIO_OPEN, VIDEO, VIDEO, AUDIO, VIDEO, AUDIO_CLOSE]


def _payload(unexpanded, loss_mask, slots, **overrides):
    """``slots`` is ``[(kind, position)]``."""
    return {
        "unexpanded_input_ids": unexpanded,
        "unexpanded_loss_mask": loss_mask,
        "slots": [
            {"kind": kind, "span": [at, at + 1], "rule": RULES[kind]}
            for kind, at in slots
        ],
        "max_length": 1000,
        "min_loss_tokens": 1,
        "min_anchor": 0,
        "anchor_span": 2,
        "features": {"input_ids": "input_ids", "loss_mask": "loss_mask"},
        **overrides,
    }


def _mm_items(expanded):
    """Media intervals as SGLang reports them: inclusive, grouped by placeholder."""
    offsets = {}
    position = 0
    for token, run in itertools.groupby(expanded):
        length = len(list(run))
        if token in (IMAGE, VIDEO, AUDIO):
            offsets.setdefault(token, []).append((position, position + length - 1))
        position += length
    return [SimpleNamespace(offsets=runs) for runs in offsets.values()]


def _expand(payload, expanded, mm_items=None):
    passthrough, prompt_counts = expand_prompt(
        payload,
        expanded_input_ids=expanded,
        mm_items=_mm_items(expanded) if mm_items is None else mm_items,
    )
    return {tensor["name"]: tensor["data"] for tensor in passthrough}, prompt_counts


class TestAlignment(unittest.TestCase):
    # user text, media, user text, then a supervised three-token reply
    REPLY = [50, 51, 52]

    def _assert_aligned(self, unexpanded, slots, expanded):
        prompt, reply = unexpanded, self.REPLY
        tensors, prompt_counts = _expand(
            _payload(prompt + reply, [0] * len(prompt) + [1] * 3, slots),
            expanded + reply,
        )
        self.assertEqual(tensors["input_ids"], expanded + reply)
        self.assertEqual(tensors["loss_mask"], [0] * len(expanded) + [1] * 3)
        self.assertEqual(
            prompt_counts, {"num_tokens": len(expanded) + 3, "valid_anchor_count": 2}
        )

    def test_each_kind_expands_to_one_unsupervised_region(self):
        cases = {
            "image": (IMAGE, [IMAGE] * 4),
            "audio": (AUDIO, [AUDIO] * 7),
            "video": (VIDEO, VIDEO_REGION),
            "video_with_audio": (VIDEO, TRACK_REGION),
        }
        for kind, (placeholder, region) in cases.items():
            with self.subTest(kind=kind):
                self._assert_aligned(
                    [1, OPEN, placeholder, CLOSE, 2],
                    [(kind, 2)],
                    [1, OPEN, *region, CLOSE, 2],
                )

    def test_adjacent_and_mixed_slots_keep_their_own_regions(self):
        # Two videos meet at CLOSE CLOSE OPEN, which one video never contains.
        self._assert_aligned(
            [OPEN, VIDEO, CLOSE, OPEN, VIDEO, CLOSE, OPEN, IMAGE, CLOSE, 5, AUDIO, 6],
            [("video", 1), ("video", 4), ("image", 7), ("audio", 10)],
            [OPEN, *VIDEO_REGION, CLOSE, OPEN, *VIDEO_REGION, CLOSE]
            + [OPEN, IMAGE, IMAGE, CLOSE, 5, AUDIO, 6],
        )

    def test_audio_track_and_separate_clip_are_two_slots(self):
        self._assert_aligned(
            [OPEN, VIDEO, CLOSE, AUDIO_OPEN, AUDIO, AUDIO_CLOSE],
            [("video_with_audio", 1), ("audio", 4)],
            [OPEN, *TRACK_REGION, CLOSE, AUDIO_OPEN, AUDIO, AUDIO, AUDIO_CLOSE],
        )

    def test_user_text_that_looks_like_a_timestamp_stays_outside_the_region(self):
        self._assert_aligned(
            [700, 701, OPEN, VIDEO, CLOSE, 702, 700],
            [("video", 3)],
            [700, 701, OPEN, *VIDEO_REGION, CLOSE, 702, 700],
        )

    def test_supervision_before_a_slot_is_kept(self):
        """Multi-turn rows supervise replies on both sides of later media."""
        tensors, _ = _expand(
            _payload(
                [1, 60, 61, IMAGE, 2, 62, 63], [0, 1, 1, 0, 0, 1, 1], [("image", 3)]
            ),
            [1, 60, 61, IMAGE, IMAGE, IMAGE, 2, 62, 63],
        )
        self.assertEqual(tensors["loss_mask"], [0, 1, 1, 0, 0, 0, 0, 1, 1])

    def test_attention_mask_is_written_only_when_named(self):
        names = {
            "input_ids": "ids",
            "loss_mask": "mask",
            "attention_mask": "attention",
        }
        tensors, _ = _expand(
            _payload([IMAGE, 50, 51], [0, 1, 1], [("image", 0)], features=names),
            [IMAGE, IMAGE, 50, 51],
        )
        self.assertEqual(
            tensors,
            {
                "ids": [IMAGE, IMAGE, 50, 51],
                "mask": [0, 0, 1, 1],
                "attention": [1, 1, 1, 1],
            },
        )


class TestMismatch(unittest.TestCase):
    PROMPT = [1, OPEN, VIDEO, CLOSE, 50, 51]
    MASK = [0, 0, 0, 0, 1, 1]
    EXPANDED = [1, OPEN, *VIDEO_REGION, CLOSE, 50, 51]

    def _assert_rejected(self, pattern, expanded, *, kind="video", mm_items=None):
        payload = _payload(self.PROMPT, self.MASK, [(kind, 2)])
        with self.assertRaisesRegex(ExpandMaskError, pattern):
            _expand(payload, expanded, mm_items)

    def test_changed_text_is_rejected_wherever_it_is(self):
        for index in (0, 1, len(self.EXPANDED) - 2, len(self.EXPANDED) - 1):
            with self.subTest(index=index):
                expanded = list(self.EXPANDED)
                expanded[index] = 3
                self._assert_rejected(
                    f"text differs at expanded position {index}", expanded
                )

    def test_truncated_or_extended_prompts_are_rejected(self):
        self._assert_rejected("the end of the prompt", self.EXPANDED[:-1])
        self._assert_rejected("the request accounts for", self.EXPANDED + [9])

    def test_foreign_text_between_frames_is_rejected(self):
        expanded = list(self.EXPANDED)
        expanded[expanded.index(702)] = 77
        self._assert_rejected("text differs", expanded)

    def test_frame_without_placeholder_tokens_is_rejected(self):
        start = self.EXPANDED.index(702) + 2
        self._assert_rejected(
            "text differs", self.EXPANDED[:start] + self.EXPANDED[start + 2 :]
        )

    def test_audio_track_the_server_ignored_is_rejected(self):
        """SGLang can accept ``use_audio_in_video`` and expand only the frames."""
        silent = [1, OPEN, AUDIO_OPEN, VIDEO, VIDEO, AUDIO_CLOSE, CLOSE, 50, 51]
        self._assert_rejected(
            f"no placeholder IDs \\[{AUDIO}\\]", silent, kind="video_with_audio"
        )

    def test_media_bound_to_the_wrong_kind_is_rejected(self):
        expanded = [1, OPEN, VIDEO, VIDEO, CLOSE, 50, 51]
        self._assert_rejected("not filled with one of its", expanded, kind="image")

    def test_other_tokens_inside_a_media_interval_are_rejected(self):
        """Masking a whole interval would hide text the rule never declared."""
        expanded = [1, OPEN, IMAGE, 77, IMAGE, CLOSE, 50, 51]
        self._assert_rejected(
            "not filled with one of its",
            expanded,
            kind="image",
            mm_items=[SimpleNamespace(offsets=[(2, 4)])],
        )

    def test_media_outside_every_slot_is_rejected(self):
        payload = _payload([IMAGE, 5, IMAGE, 50, 51], [0, 0, 0, 1, 1], [("image", 0)])
        with self.assertRaisesRegex(ExpandMaskError, "2 media intervals"):
            _expand(payload, [IMAGE, IMAGE, 5, IMAGE, 50, 51])

    def test_intervals_are_inclusive_and_must_not_overlap(self):
        items = [SimpleNamespace(offsets=[(4, 6)]), SimpleNamespace(offsets=[(0, 1)])]
        self.assertEqual(list(read_media_runs(items).items()), [(0, 2), (4, 7)])
        for offsets in ([(0, 3), (3, 5)], [(4, 2)], None):
            with self.subTest(offsets=offsets):
                with self.assertRaises(ExpandMaskError):
                    read_media_runs([SimpleNamespace(offsets=offsets)])


class TestPayloadValidation(unittest.TestCase):
    def test_malformed_payloads_raise_only_expand_mask_error(self):
        """Any other exception would stop SGLang's scheduler for every request."""
        valid = _payload([IMAGE, 50, 51], [0, 1, 1], [("image", 0)])
        slot = valid["slots"][0]
        malformed = {
            "not an object": [],
            "unknown field": {**valid, "extra": 1},
            "missing field": {k: v for k, v in valid.items() if k != "slots"},
            "no slots": {**valid, "slots": []},
            "mask length": {**valid, "unexpanded_loss_mask": [0, 1]},
            "ids type": {**valid, "unexpanded_input_ids": None},
            "mask type": {**valid, "unexpanded_loss_mask": ["a", 1, 1]},
            "max_length type": {**valid, "max_length": None},
            "anchor_span": {**valid, "anchor_span": 0},
            "features type": {**valid, "features": ["input_ids"]},
            "features names": {**valid, "features": {"input_ids": "input_ids"}},
            "span": {**valid, "slots": [{**slot, "span": [0]}]},
            "span order": {**valid, "slots": [slot, slot]},
            "supervised slot": {**valid, "unexpanded_loss_mask": [1, 1, 1]},
            "rule": {**valid, "slots": [{**slot, "rule": {"prefix": []}}]},
            "rule ids": {
                **valid,
                "slots": [{**slot, "rule": {**slot["rule"], "placeholder_ids": []}}],
            },
            "rule pattern": {
                **valid,
                "slots": [{**slot, "rule": {**slot["rule"], "suffix": [None]}}],
            },
        }
        for name, payload in malformed.items():
            with self.subTest(name):
                with self.assertRaises(ExpandMaskError):
                    _expand(payload, [IMAGE, 50, 51])


class TestEligibility(unittest.TestCase):
    def _assert_skipped(self, pattern, loss_mask=(0, 1, 1), **overrides):
        payload = _payload(
            [IMAGE, 50, 51], list(loss_mask), [("image", 0)], **overrides
        )
        with self.assertRaisesRegex(IneligibleSampleError, pattern):
            _expand(payload, [IMAGE] * 6 + [50, 51])

    def test_unusable_samples_are_skipped_not_failed(self):
        self._assert_skipped("expanded length 8 exceeds max_length 7", max_length=7)
        self._assert_skipped("2 supervised tokens, fewer than 3", min_loss_tokens=3)
        self._assert_skipped("no anchor", loss_mask=(0, 0, 1))

    def test_anchor_count_follows_the_training_rule(self):
        """The plugin cannot import SpecForge, so it carries its own copy."""
        for min_anchor, anchor_span in ((0, 2), (1, 2), (1, 3), (4, 2)):
            for loss_mask in itertools.product((0, 1), repeat=7):
                count = count_valid_anchors(
                    loss_mask, min_anchor=min_anchor, anchor_span=anchor_span
                )
                eligible = eligible_anchors(
                    torch.tensor([loss_mask], dtype=torch.bool),
                    min_anchor=min_anchor,
                    anchor_span=anchor_span,
                )
                self.assertEqual(count, int(eligible.sum()), loss_mask)
                self.assertEqual(
                    count > 0,
                    has_valid_anchor(
                        loss_mask, min_anchor=min_anchor, anchor_span=anchor_span
                    ),
                    loss_mask,
                )


if __name__ == "__main__":
    unittest.main()
