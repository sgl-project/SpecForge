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
    build_passthrough,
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

    def test_overlapping_pattern_sets_and_suffix_backtrack_cleanly(self):
        # Set contains OPEN (delimiter right after the set) and suffix set contains 50 (start of reply).
        overlap_rule = {
            "placeholder_ids": [VIDEO],
            "prefix": [[*TIME, OPEN], OPEN],
            "between": [CLOSE, [*TIME, OPEN], OPEN],
            "suffix": [CLOSE, [50, 700]],
        }
        payload = _payload(
            [1, VIDEO, 50, 51, 52],
            [0, 0, 1, 1, 1],
            [("video", 1)],
        )
        payload["slots"][0]["rule"] = overlap_rule
        expanded = [
            1,
            700,
            OPEN,
            OPEN,
            VIDEO,
            VIDEO,
            CLOSE,
            701,
            OPEN,
            VIDEO,
            CLOSE,
            50,
            50,
            51,
            52,
        ]
        tensors, counts = _expand(payload, expanded)
        self.assertEqual(tensors["loss_mask"], [0] * 12 + [1, 1, 1])
        self.assertEqual(counts, {"num_tokens": 15, "valid_anchor_count": 2})

    def test_adjacent_bare_and_wrapperless_multi_run_slots_align(self):
        # SGLang merges contiguous bare placeholders of adjacent slots into one offset interval.
        self._assert_aligned(
            [1, IMAGE, IMAGE, IMAGE, 2],
            [("image", 1), ("image", 2), ("image", 3)],
            [1, *[IMAGE] * 6, 2],
        )
        # Cosmos3-Edge style: outer vision markers are inside the 3-token slot span, so
        # adjacent videos meet at CLOSE + timestamp + OPEN, identical to rule.between.
        cosmos_payload = {
            "unexpanded_input_ids": [
                1,
                OPEN,
                VIDEO,
                CLOSE,
                OPEN,
                VIDEO,
                CLOSE,
                *self.REPLY,
            ],
            "unexpanded_loss_mask": [0] * 7 + [1, 1, 1],
            "slots": [
                {"kind": "video", "span": [1, 4], "rule": RULES["video"]},
                {"kind": "video", "span": [4, 7], "rule": RULES["video"]},
            ],
            "max_length": 1000,
            "min_loss_tokens": 1,
            "min_anchor": 0,
            "anchor_span": 2,
            "features": {"input_ids": "input_ids", "loss_mask": "loss_mask"},
        }
        expanded_cosmos = [1, *VIDEO_REGION, *VIDEO_REGION, *self.REPLY]
        tensors, _ = _expand(cosmos_payload, expanded_cosmos)
        self.assertEqual(
            tensors["loss_mask"], [0] * (1 + 2 * len(VIDEO_REGION)) + [1, 1, 1]
        )

        # User text made of timestamp tokens between two wrapperless video slots stays outside both regions.
        between_text_payload = {
            **cosmos_payload,
            "unexpanded_input_ids": [
                OPEN,
                VIDEO,
                CLOSE,
                700,
                701,
                OPEN,
                VIDEO,
                CLOSE,
                *self.REPLY,
            ],
            "unexpanded_loss_mask": [0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1],
            "slots": [
                {"kind": "video", "span": [0, 3], "rule": RULES["video"]},
                {"kind": "video", "span": [5, 8], "rule": RULES["video"]},
            ],
        }
        expanded_between = [*VIDEO_REGION, 700, 701, *VIDEO_REGION, *self.REPLY]
        tensors, _ = _expand(between_text_payload, expanded_between)
        self.assertEqual(
            tensors["loss_mask"],
            [0] * len(VIDEO_REGION) + [1, 1] + [0] * len(VIDEO_REGION) + [1, 1, 1],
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
        leading = _payload([IMAGE, 5, IMAGE, 50, 51], [0, 0, 0, 1, 1], [("image", 2)])
        with self.assertRaisesRegex(ExpandMaskError, "2 media intervals"):
            _expand(leading, [IMAGE, 5, IMAGE, IMAGE, 50, 51])

    def test_fewer_expanded_tokens_than_adjacent_bare_slots_is_rejected(self):
        payload = _payload(
            [IMAGE, IMAGE, 50, 51], [0, 0, 1, 1], [("image", 0), ("image", 1)]
        )
        with self.assertRaisesRegex(ExpandMaskError, "does not start"):
            _expand(payload, [IMAGE, 50, 51])
        bare_track = {
            "placeholder_ids": [VIDEO, AUDIO],
            "prefix": [],
            "between": [],
            "suffix": [],
        }
        two_tracks = {
            **_payload(
                [VIDEO, VIDEO, 50, 51], [0, 0, 1, 1], [("video", 0), ("video", 1)]
            ),
            "slots": [
                {"kind": "video_with_audio", "span": [0, 1], "rule": bare_track},
                {"kind": "video_with_audio", "span": [1, 2], "rule": bare_track},
            ],
        }
        tensors, _ = _expand(two_tracks, [VIDEO, AUDIO, VIDEO, AUDIO, 50, 51])
        self.assertEqual(tensors["loss_mask"], [0, 0, 0, 0, 1, 1])
        with self.assertRaisesRegex(
            ExpandMaskError, f"no placeholder IDs \\[{AUDIO}\\]"
        ):
            _expand(two_tracks, [VIDEO, AUDIO, VIDEO, VIDEO, 50, 51])

    def test_intervals_are_inclusive_and_must_not_overlap(self):
        items = [SimpleNamespace(offsets=[(4, 6)]), SimpleNamespace(offsets=[(0, 1)])]
        self.assertEqual(list(read_media_runs(items).items()), [(0, 2), (4, 7)])
        for offsets in ([(0, 3), (3, 5)], [(4, 2)], None):
            with self.subTest(offsets=offsets):
                with self.assertRaises(ExpandMaskError):
                    read_media_runs([SimpleNamespace(offsets=offsets)])

    def test_multi_slot_and_repeated_set_mismatches_stay_linear(self):
        frames = []
        for _ in range(120):
            frames.extend([700, 701, OPEN, VIDEO, VIDEO, CLOSE])
        tail_payload = {
            **_payload([VIDEO, 50, 51], [0, 1, 1], [("video", 0)]),
            "unexpanded_input_ids": [VIDEO] * 8 + [50, 51],
            "unexpanded_loss_mask": [0] * 8 + [1, 1],
            "slots": [
                {"kind": "video", "span": [i, i + 1], "rule": RULES["video"]}
                for i in range(8)
            ],
        }
        with self.assertRaisesRegex(ExpandMaskError, "text differs"):
            _expand(tail_payload, [*frames, 50, 99])

        empty_tail = {
            **tail_payload,
            "unexpanded_input_ids": [1, 50, 51] + [VIDEO] * 8,
            "unexpanded_loss_mask": [0, 1, 1] + [0] * 8,
            "slots": [
                {"kind": "video", "span": [3 + i, 4 + i], "rule": RULES["video"]}
                for i in range(8)
            ],
        }
        with self.assertRaisesRegex(ExpandMaskError, "the request accounts for"):
            _expand(empty_tail, [1, 50, 51, *frames, 99])

        repeated_sets = {
            **_payload([IMAGE, 50, 51], [0, 1, 1], [("image", 0)]),
            "slots": [
                {
                    "kind": "image",
                    "span": [0, 1],
                    "rule": {
                        "placeholder_ids": [IMAGE],
                        "prefix": [],
                        "between": None,
                        "suffix": [[700, 701]] * 4,
                    },
                }
            ],
            "max_length": 2000,
        }
        with self.assertRaisesRegex(ExpandMaskError, "text differs"):
            _expand(repeated_sets, [IMAGE, *([700] * 800), 99, 51])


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
            "rule ids mixed str and int": {
                **valid,
                "slots": [
                    {**slot, "rule": {**slot["rule"], "placeholder_ids": ["900", 901]}}
                ],
            },
            "rule ids bool": {
                **valid,
                "slots": [
                    {**slot, "rule": {**slot["rule"], "placeholder_ids": [True]}}
                ],
            },
            "rule pattern empty set": {
                **valid,
                "slots": [{**slot, "rule": {**slot["rule"], "prefix": [[]]}}],
            },
            "rule pattern set with str": {
                **valid,
                "slots": [{**slot, "rule": {**slot["rule"], "prefix": [["700"]]}}],
            },
            "rule pattern string": {
                **valid,
                "slots": [{**slot, "rule": {**slot["rule"], "prefix": "12"}}],
            },
            "mask non-binary": {**valid, "unexpanded_loss_mask": [0, -1, 2]},
            "mask bool": {**valid, "unexpanded_loss_mask": [False, True, True]},
            "ids int64 overflow": {**valid, "unexpanded_input_ids": [1 << 63, 50, 51]},
            "max_length zero": {**valid, "max_length": 0},
            "min_loss_tokens negative": {**valid, "min_loss_tokens": -1},
            "min_anchor negative": {**valid, "min_anchor": -1},
            "kind empty": {**valid, "slots": [{**slot, "kind": ""}]},
            "span string": {**valid, "slots": [{**slot, "span": "01"}]},
            "feature value None": {
                **valid,
                "features": {"input_ids": None, "loss_mask": "loss_mask"},
            },
        }
        for name, payload in malformed.items():
            with self.subTest(name):
                with self.assertRaises(ExpandMaskError):
                    _expand(payload, [IMAGE, 50, 51])

    def test_build_passthrough_validates_direct_caller_inputs(self):
        valid_kwargs = {
            "input_ids": [1, 50, 51],
            "loss_mask": [0, 1, 1],
            "max_length": 8,
            "min_loss_tokens": 1,
            "min_anchor": 0,
            "anchor_span": 2,
            "features": {
                "input_ids": "ids",
                "loss_mask": "mask",
                "attention_mask": "attn",
            },
        }
        passthrough, counts = build_passthrough(**valid_kwargs)
        self.assertEqual(
            {item["name"]: item["data"] for item in passthrough},
            {"ids": [1, 50, 51], "mask": [0, 1, 1], "attn": [1, 1, 1]},
        )
        self.assertEqual(counts, {"num_tokens": 3, "valid_anchor_count": 1})

        malformed = {
            "mask length": {**valid_kwargs, "loss_mask": [0, 1]},
            "mask non-binary": {**valid_kwargs, "loss_mask": [0, 2, 1]},
            "mask bool": {**valid_kwargs, "loss_mask": [False, True, True]},
            "ids bool": {**valid_kwargs, "input_ids": [True, 50, 51]},
            "ids int64 overflow": {**valid_kwargs, "input_ids": [1 << 63, 50, 51]},
            "max_length zero": {**valid_kwargs, "max_length": 0},
            "min_loss_tokens negative": {**valid_kwargs, "min_loss_tokens": -1},
            "min_anchor negative": {**valid_kwargs, "min_anchor": -1},
            "anchor_span zero": {**valid_kwargs, "anchor_span": 0},
            "missing required feature": {
                **valid_kwargs,
                "features": {"input_ids": "ids"},
            },
            "unknown feature": {
                **valid_kwargs,
                "features": {
                    "input_ids": "ids",
                    "loss_mask": "mask",
                    "extra": "extra",
                },
            },
            "empty feature value": {
                **valid_kwargs,
                "features": {"input_ids": "", "loss_mask": "mask"},
            },
        }
        for name, kwargs in malformed.items():
            with self.subTest(name):
                with self.assertRaises(ExpandMaskError):
                    build_passthrough(**kwargs)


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
