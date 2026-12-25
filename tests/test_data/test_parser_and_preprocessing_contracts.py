"""Tests for parser fallback, preprocessing kwargs, vocab mapping, and 1D loss masks."""

import contextlib
import json
import re
import tempfile
import types
import unittest
import warnings
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
from datasets import Dataset, Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Split
from transformers import PreTrainedTokenizerFast

from specforge.data.loss_mask import has_consecutive_supervised_tokens
from specforge.data.parse import (
    GeneralParser,
    HarmonyParser,
    ThinkingParser,
    require_right_truncation,
)
from specforge.data.preprocessing import (
    build_eagle3_dataset,
    generate_vocab_mapping_file,
    get_or_build_vocab_mapping_from_counts,
    get_reserved_token_ids,
    preprocess_conversations,
    process_token_dict_to_mappings,
)
from specforge.data.prompt_builder import prepare_prompt_tasks
from specforge.data.template import TEMPLATE_REGISTRY, ChatTemplate
from tests.test_data.test_parser_normalization import DummyTokenizer

_PLAIN = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]


def _offline_hf_tokenizer(chat_template=None):
    vocab = {"<unk>": 0, "<bos>": 1, **{chr(c): c - 30 for c in range(32, 127)}}
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Split(pattern="", behavior="isolated")
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        bos_token="<bos>",
        pad_token="<unk>",
        chat_template=chat_template,
    )


def _template(parser_type="general"):
    return ChatTemplate(
        assistant_header="<assistant>",
        user_header="<user>",
        system_prompt=None,
        end_of_turn_token="</eot>",
        parser_type=parser_type,
    )


def _decode_supervised(tokenizer, input_ids, loss_mask):
    return "".join(
        tokenizer.decode([tid])
        for tid, keep in zip(input_ids.tolist(), loss_mask.tolist())
        if keep
    )


@contextlib.contextmanager
def _assert_warns(test_case, pattern):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield
    test_case.assertTrue(
        any(re.search(pattern, str(w.message)) for w in caught),
        f"no warning matching {pattern!r} in {[str(w.message) for w in caught]}",
    )


class GeneralParserFallbackTest(unittest.TestCase):
    def test_template_errors_raise_instead_of_falling_back(self):
        class _FailingDuck(DummyTokenizer):
            def __init__(self, exc):
                super().__init__()
                self._exc = exc

            def apply_chat_template(self, messages, **kwargs):
                raise self._exc

        class _FailingWithTemplate(_FailingDuck):
            chat_template = "{{ messages }}"

        for cls in (_FailingWithTemplate, _FailingDuck):
            for exc in (ValueError("jinja syntax"), TypeError("bad kwarg")):
                with self.subTest(cls=cls.__name__, exc=type(exc)):
                    with self.assertRaises(type(exc)):
                        GeneralParser(cls(exc), _template()).parse(_PLAIN, 256)

        broken_hf = _offline_hf_tokenizer("{{ (messages | length) + 'bad' }}")
        with self.assertRaises(TypeError):
            GeneralParser(broken_hf, _template()).parse(_PLAIN, 256)

    def test_custom_hf_renderers_bypass_fallback(self):
        class _FailingApplyHF(PreTrainedTokenizerFast):
            def apply_chat_template(self, messages, **kwargs):
                raise ValueError("custom renderer failure")

        failing = _offline_hf_tokenizer()
        failing.__class__ = _FailingApplyHF
        with self.assertRaisesRegex(ValueError, "custom renderer failure"):
            GeneralParser(failing, _template()).parse(_PLAIN, 256)

        for bind_method in (False, True):
            with self.subTest(bind_method=bind_method):
                tok = _offline_hf_tokenizer()

                def _custom(self_or_msgs, *args, **kwargs):
                    msgs = args[0] if bind_method else self_or_msgs
                    return "".join(
                        f"<{m['role']}>CUSTOM:{m['content']}</eot>" for m in msgs
                    )

                tok.apply_chat_template = (
                    types.MethodType(_custom, tok) if bind_method else _custom
                )
                ids, mask = GeneralParser(tok, _template()).parse(_PLAIN, 256)
                self.assertEqual(_decode_supervised(tok, ids, mask), "CUSTOM:ok</eot>")

        class _CustomResolverHF(PreTrainedTokenizerFast):
            def get_chat_template(self, chat_template=None, tools=None):
                return "{% for m in messages %}<{{ m['role'] }}>RESOLVED:{{ m['content'] }}</eot>{% endfor %}"

        resolver = _offline_hf_tokenizer()
        resolver.__class__ = _CustomResolverHF
        ids, mask = GeneralParser(resolver, _template()).parse(_PLAIN, 256)
        self.assertEqual(_decode_supervised(resolver, ids, mask), "RESOLVED:ok</eot>")

    def test_fallback_renders_plain_chat_and_rejects_unsupported_features(self):
        tok = _offline_hf_tokenizer()
        general = GeneralParser(tok, _template())
        thinking = ThinkingParser(tok, _template(parser_type="thinking"))

        with _assert_warns(self, "fallback rendering"):
            ids, mask = general.parse(_PLAIN, 256)
        self.assertEqual(_decode_supervised(tok, ids, mask), "ok</eot>")

        tool_def = [{"type": "function", "function": {"name": "w"}}]
        tc = [
            {"id": "c1", "type": "function", "function": {"name": "w", "arguments": {}}}
        ]
        unsupported = (
            ("tools", _PLAIN, tool_def),
            (
                "tool_calls",
                [_PLAIN[0], {"role": "assistant", "content": "", "tool_calls": tc}],
                None,
            ),
            ("tool_role", [*_PLAIN, {"role": "tool", "content": "sunny"}], None),
            (
                "reasoning",
                [
                    _PLAIN[0],
                    {"role": "assistant", "content": "4", "reasoning_content": "add"},
                ],
                None,
            ),
            (
                "system_tools",
                [{"role": "system", "content": "s", "tools": tool_def}, *_PLAIN],
                None,
            ),
        )
        for label, conv, tools in unsupported:
            for name, parser in (("general", general), ("thinking", thinking)):
                with self.subTest(case=label, parser=name), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    with self.assertRaises(ValueError):
                        parser.parse(conv, 256, tool=tools)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ids, mask = general.parse(
                [
                    _PLAIN[0],
                    {
                        "role": "assistant",
                        "content": "ok",
                        "reasoning_content": "",
                        "tools": [],
                    },
                ],
                256,
            )
        self.assertEqual(_decode_supervised(tok, ids, mask), "ok</eot>")

        with _assert_warns(self, "Skipping conversation"):
            self.assertIsNone(general.parse([], 256))


class PreprocessingTest(unittest.TestCase):
    def _build(
        self,
        dataset,
        tokenizer,
        *,
        template_name="test-general",
        max_length=128,
        **kwargs,
    ):
        with patch.dict(TEMPLATE_REGISTRY.templates):
            if template_name not in TEMPLATE_REGISTRY.templates:
                TEMPLATE_REGISTRY.register(template_name, _template())
            return build_eagle3_dataset(
                dataset=dataset,
                tokenizer=tokenizer,
                chat_template=template_name,
                max_length=max_length,
                num_proc=None,
                **kwargs,
            )

    def test_preprocess_conversations_tools_and_kwargs_validation(self):
        convs = [_PLAIN, _PLAIN, _PLAIN]
        results = preprocess_conversations(DummyTokenizer(), convs, _template(), 128)
        self.assertEqual(
            [len(results[k]) for k in ("input_ids", "loss_mask", "attention_mask")],
            [3, 3, 3],
        )
        with self.assertRaisesRegex(ValueError, "tools"):
            preprocess_conversations(
                DummyTokenizer(), convs[:2], _template(), 128, tools=[[]]
            )
        with self.assertRaisesRegex(ValueError, "enable_thinking"):
            preprocess_conversations(
                DummyTokenizer(), convs[:2], _template(), 128, enable_thinking=[True]
            )

    def test_media_parts_are_rejected_and_text_parts_are_not(self):
        # Match Qwen-VL / Qwen3.5 templates: key membership ('image' in item) runs
        # before 'text' in item, so unstripped Arrow None keys would render <img/>.
        vl_jinja = (
            "{% for m in messages %}"
            "<|im_start|>{{ m.role }}\n"
            "{% if m.content is string %}{{ m.content }}"
            "{% else %}"
            "{% for c in m.content %}"
            "{% if c.type == 'image' or 'image' in c or 'image_url' in c %}<img/>"
            "{% elif c.type == 'video' or 'video' in c %}<vid/>"
            "{% elif 'text' in c %}{{ c.text }}"
            "{% endif %}"
            "{% endfor %}"
            "{% endif %}"
            "<|im_end|>\n"
            "{% endfor %}"
        )
        tok = _offline_hf_tokenizer(chat_template=vl_jinja)
        qwen_template = TEMPLATE_REGISTRY.get("qwen")
        reply = {"role": "assistant", "content": [{"type": "text", "text": "ok"}]}

        def decode_chars(ids):
            return "".join(tok.decode([tid]) for tid in ids.tolist())

        def rows(part):
            return [[{"role": "user", "content": [part]}, reply]]

        # Arrow gives a text part every key that some other row uses.
        text = {"type": "text", "text": "hi", "image": None, "image_url": None}
        results = preprocess_conversations(tok, rows(text), qwen_template, 128)
        self.assertIn("image", text)
        self.assertEqual(len(results["input_ids"]), 1)
        self.assertEqual(
            decode_chars(results["input_ids"][0][0]),
            "<|im_start|>system<unk>You are a helpful assistant.<|im_end|><unk>"
            "<|im_start|>user<unk>hi<|im_end|><unk><|im_start|>assistant<unk>ok<|im_end|><unk>",
        )
        self.assertEqual(
            _decode_supervised(
                tok, results["input_ids"][0][0], results["loss_mask"][0][0]
            ),
            "ok<|im_end|><unk>",
        )

        with self.assertRaisesRegex(ValueError, "message 0 contains 'image' content"):
            preprocess_conversations(
                tok,
                rows({"type": "image", "text": None}),
                qwen_template,
                128,
            )

        # End-to-end PyArrow schema test: filtering out media rows leaves 'image': None
        # in the Arrow struct schema of surviving text rows.
        mixed_ds = Dataset.from_list(
            [
                {
                    "conversations": [
                        {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                        reply,
                    ]
                },
                {
                    "conversations": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": "a.png"},
                                {"type": "text", "text": "bad"},
                            ],
                        },
                        reply,
                    ]
                },
            ]
        )
        with self.assertRaises(Exception) as ctx:
            build_eagle3_dataset(
                mixed_ds, tok, chat_template="qwen", max_length=128, num_proc=1
            )
        self.assertIn("contains 'image' content", str(ctx.exception))

        filtered_ds = mixed_ds.select([0])
        self.assertIn("image", filtered_ds[0]["conversations"][0]["content"][0])
        self.assertIsNone(filtered_ds[0]["conversations"][0]["content"][0]["image"])
        built = build_eagle3_dataset(
            filtered_ds, tok, chat_template="qwen", max_length=128, num_proc=1
        )
        self.assertEqual(len(built), 1)
        rendered_arrow = decode_chars(built[0]["input_ids"][0])
        self.assertIn("user<unk>hi<|im_end|>", rendered_arrow)
        self.assertNotIn("<img/>", rendered_arrow)

    def test_build_eagle3_dataset_drops_extra_columns_and_forwards_known_kwargs(self):
        tok = DummyTokenizer()
        ds = Dataset.from_list(
            [
                {
                    "id": "0",
                    "conversations": _PLAIN,
                    "metadata": {"k": "v"},
                    "tokenize": True,
                    "enable_thinking": True,
                    "reasoning_effort": "low",
                }
            ]
        )
        self.assertEqual(len(self._build(ds, tok)), 1)
        self.assertEqual(
            tok.template_kwargs, {"enable_thinking": True, "reasoning_effort": "low"}
        )

    def test_build_eagle3_dataset_forwards_deepseek_v4_and_muse_columns(self):
        class _UnicodeTokenizer(DummyTokenizer):
            def _ids(self, text, max_length=None):
                return torch.tensor(
                    [ord(c) for c in text][:max_length], dtype=torch.long
                )

        tok = _UnicodeTokenizer()
        with_ctx = self._build(
            Dataset.from_list(
                [{"conversations": _PLAIN, "context": _PLAIN, "unused": "x"}]
            ),
            tok,
            template_name="deepseek-v4",
            max_length=512,
        )
        no_ctx = self._build(
            Dataset.from_list([{"conversations": _PLAIN, "unused": "x"}]),
            tok,
            template_name="deepseek-v4",
            max_length=512,
        )
        self.assertNotIn(
            "<｜begin▁of▁sentence｜>",
            "".join(chr(i) for i in with_ctx[0]["input_ids"][0].tolist()),
        )
        self.assertTrue(
            "".join(chr(i) for i in no_ctx[0]["input_ids"][0].tolist()).startswith(
                "<｜begin▁of▁sentence｜>"
            )
        )

        muse_jinja = (
            Path(__file__).parent / "fixtures" / "muse_spark_chat_template.jinja"
        ).read_text(encoding="utf-8")
        muse_tok = _offline_hf_tokenizer(muse_jinja)
        muse_ds = Dataset.from_list(
            [
                {
                    "conversations": _PLAIN,
                    "current_date": "2020-01-01",
                    "cutoff_date": "2019-12-31",
                    "unused": "x",
                }
            ]
        )
        processed = self._build(
            muse_ds, muse_tok, template_name="muse", max_length=4096
        )
        decoded = "".join(
            muse_tok.decode([tid]) for tid in processed[0]["input_ids"][0].tolist()
        )
        self.assertIn("Current date: 2020-01-01.", decoded)
        self.assertIn("Knowledge cutoff: 2019-12-31.", decoded)

    def test_build_eagle3_dataset_does_not_decode_unused_lazy_image_column(self):
        ds = Dataset.from_list(
            [
                {
                    "conversations": _PLAIN,
                    "image": {"path": "/nonexistent/missing.png", "bytes": None},
                }
            ]
        ).cast_column("image", Image())
        with self.assertRaises((FileNotFoundError, ImportError)):
            _ = ds[0]["image"]
        self.assertEqual(len(self._build(ds, DummyTokenizer())), 1)

    def test_left_truncation_rejected_before_reusing_cached_dataset(self):
        dataset = Dataset.from_list([{"conversations": _PLAIN}])
        tokenizer = _offline_hf_tokenizer()
        with tempfile.TemporaryDirectory() as cache_dir:
            self._build(dataset, tokenizer, cache_dir=cache_dir, cache_key="same")
            self.assertEqual(
                len(
                    self._build(
                        dataset,
                        DummyTokenizer(),
                        cache_dir=cache_dir,
                        cache_key="same",
                    )
                ),
                1,
            )
            tokenizer.truncation_side = "left"
            for key in ("same", "new"):
                with (
                    self.subTest(key=key),
                    self.assertRaisesRegex(
                        ValueError, "truncation_side='right', got 'left'"
                    ),
                ):
                    self._build(dataset, tokenizer, cache_dir=cache_dir, cache_key=key)

    def test_direct_parsers_and_preprocess_reject_non_right_truncation(self):
        for omitted in (DummyTokenizer(), types.SimpleNamespace(truncation_side=None)):
            with self.subTest(omitted=omitted):
                require_right_truncation(omitted)

        with self.assertRaisesRegex(ValueError, "truncation_side='right', got ''"):
            require_right_truncation(types.SimpleNamespace(truncation_side=""))

        left_tok = _offline_hf_tokenizer()
        left_tok.truncation_side = "left"
        for label, call in (
            ("general", lambda: GeneralParser(left_tok, _template())),
            (
                "thinking",
                lambda: ThinkingParser(left_tok, _template(parser_type="thinking")),
            ),
            (
                "harmony",
                lambda: HarmonyParser(
                    left_tok, _template(parser_type="openai-harmony")
                ),
            ),
            (
                "preprocess_conversations",
                lambda: preprocess_conversations(left_tok, [_PLAIN], _template(), 128),
            ),
        ):
            with (
                self.subTest(entry=label),
                self.assertRaisesRegex(
                    ValueError, "truncation_side='right', got 'left'"
                ),
            ):
                call()

    def test_set_loss_span_truncation_boundary_and_ignore_tokens(self):
        jinja = "{% for m in messages %}<{{ m['role'] }}>{{ m['content'] }}</eot>{% endfor %}"
        tok = _offline_hf_tokenizer(jinja)
        template = ChatTemplate(
            assistant_header="<assistant>",
            user_header="<user>",
            system_prompt=None,
            end_of_turn_token="</eot>",
            ignore_token=["[IGN]"],
        )
        parser = GeneralParser(tok, template)
        conversation = [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "ab[IGN]cd[IGN]ef"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "gh[IGN]ij"},
        ]
        # Rendered prefix (36 chars == 36 tokens):
        # "<user>q1</eot><assistant>ab[IGN]cd[I"
        #  0..14         14..25     25..36
        # Covers: full [IGN] inside window (27..32), [IGN] straddling max_length
        # (34..39 -> 34..36), and trailing assistant/[IGN] spans past max_length.
        ids_36, mask_36 = parser.parse(conversation, max_length=36)
        self.assertEqual(len(ids_36), 36)
        self.assertEqual(len(mask_36), 36)
        self.assertEqual(_decode_supervised(tok, ids_36, mask_36), "abcd")

        # Truncating mid-supervised run ("<user>q1</eot><assistant>ab[IGN]c", 33 tokens).
        ids_33, mask_33 = parser.parse(conversation, max_length=33)
        self.assertEqual(len(ids_33), 33)
        self.assertEqual(_decode_supervised(tok, ids_33, mask_33), "abc")

    def test_build_eagle3_dataset_partial_cache_args_warn_instead_of_crashing(self):
        ds = Dataset.from_list([{"conversations": _PLAIN}])
        with tempfile.TemporaryDirectory() as tmp_dir:
            for cache_dir, cache_key in ((tmp_dir, None), (None, "only-key")):
                with self.subTest(cache_dir=cache_dir, cache_key=cache_key):
                    with _assert_warns(
                        self, "cache_dir and cache_key must be provided together"
                    ):
                        processed = self._build(
                            ds,
                            DummyTokenizer(),
                            cache_dir=cache_dir,
                            cache_key=cache_key,
                        )
                    self.assertEqual(len(processed), 1)

    def test_loss_mask_filter_receives_1d_sequence_on_raw_and_pretokenized_paths(self):
        observed = []

        def supervised_last(mask):
            observed.append(mask)
            self.assertTrue(not mask or isinstance(mask[0], int))
            return bool(mask) and bool(mask[-1]) and sum(mask) >= 2

        ds = Dataset.from_list(
            [{"conversations": _PLAIN}, {"conversations": [_PLAIN[0]]}]
        )
        self.assertEqual(
            len(self._build(ds, DummyTokenizer(), loss_mask_filter=supervised_last)), 1
        )
        self.assertEqual(len(observed), 2)

        observed.clear()
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "prompts.jsonl"
            path.write_text(
                json.dumps({"input_ids": [1, 2, 3], "loss_mask": [0, 1, 1]})
                + "\n"
                + json.dumps({"input_ids": [4, 5, 6], "loss_mask": [0, 0, 0]}),
                encoding="utf-8",
            )
            prompts = prepare_prompt_tasks(
                str(path),
                None,
                chat_template=None,
                max_length=16,
                is_preformatted=False,
                train_only_last_turn=False,
                cache_dir=None,
                cache_key=None,
                num_proc=None,
                min_loss_tokens=0,
                loss_mask_filter=supervised_last,
            )
        self.assertEqual(len(prompts), 1)
        self.assertEqual(observed, [[0, 1, 1], [0, 0, 0]])

    def test_has_consecutive_supervised_tokens_shapes(self):
        self.assertTrue(has_consecutive_supervised_tokens([0, 1, 1]))
        self.assertFalse(has_consecutive_supervised_tokens([1, 0, 1]))
        self.assertTrue(has_consecutive_supervised_tokens([[0, 1, 1]]))
        self.assertTrue(has_consecutive_supervised_tokens(torch.tensor([[0, 1, 1]])))
        self.assertFalse(has_consecutive_supervised_tokens(torch.tensor([1, 0, 1])))
        for bad in ([[0, 1], [1, 1]], torch.tensor([[0, 1], [1, 1]]), [[[1, 1]]]):
            with self.assertRaises(ValueError):
                has_consecutive_supervised_tokens(bad)


class VocabMappingTest(unittest.TestCase):
    def test_validates_vocab_sizes_token_ids_and_counts(self):
        bad_cases = (
            (Counter({0: 1}), 10, 5),
            (Counter({0: 1}), 0, 5),
            (Counter({0: 1}), 2, 0),
            (Counter({-1: 5, 1: 2}), 2, 10),
            (Counter({10: 5, 1: 2}), 2, 10),
            ({3: -1}, 1, 4),
            ({0: True}, 1, 4),
            ({1: 1.5}, 1, 4),
            ({2: "4"}, 1, 4),
            ({True: 1}, 1, 4),
        )
        for counts, draft_size, target_size in bad_cases:
            with self.subTest(
                counts=counts, draft_size=draft_size, target_size=target_size
            ):
                with self.assertRaises(ValueError):
                    process_token_dict_to_mappings(counts, draft_size, target_size)

    def test_mapping_bijection_ranking_and_caller_immutability(self):
        target_vocab_size, draft_vocab_size = 4096, 1024
        counts = Counter(
            {target_vocab_size - 1 - i: i + 1 for i in range(draft_vocab_size - 1)}
        )
        original = dict(counts)
        d2t, t2d = process_token_dict_to_mappings(
            counts, draft_vocab_size, target_vocab_size
        )
        self.assertEqual(dict(counts), original)
        self.assertEqual((d2t.shape, d2t.dtype), ((draft_vocab_size,), torch.long))
        self.assertEqual((t2d.shape, t2d.dtype), ((target_vocab_size,), torch.bool))
        selected = torch.nonzero(t2d, as_tuple=False).squeeze(-1)
        self.assertTrue(
            torch.equal(
                torch.arange(draft_vocab_size, dtype=torch.long) + d2t, selected
            )
        )
        self.assertEqual(selected.tolist(), sorted([0, *original.keys()]))

        d2t_ranked, t2d_ranked = process_token_dict_to_mappings(
            Counter({1: 5, 3: 50, 5: 1, 7: 20}), 2, 10
        )
        self.assertEqual(
            torch.nonzero(t2d_ranked, as_tuple=False).squeeze(-1).tolist(), [3, 7]
        )
        self.assertEqual(
            (torch.arange(2, dtype=torch.long) + d2t_ranked).tolist(), [3, 7]
        )

    def test_reserved_tokens_are_pinned_before_frequency_ranking(self):
        counts = Counter({5: 100, 6: 90, 7: 80, 2: 1, 9: 2})
        d2t, t2d = process_token_dict_to_mappings(
            counts,
            3,
            10,
            reserved_token_ids=[9, 1],
        )
        selected = torch.nonzero(t2d, as_tuple=False).squeeze(-1).tolist()
        self.assertEqual(selected, [1, 5, 9])
        self.assertEqual((torch.arange(3, dtype=torch.long) + d2t).tolist(), selected)

        for bad in ([10], [-1], [True], [1, 2, 3, 4]):
            with self.subTest(reserved=bad):
                with self.assertRaises(ValueError):
                    process_token_dict_to_mappings(
                        counts,
                        3,
                        10,
                        reserved_token_ids=bad,
                    )

    def test_get_reserved_token_ids_keeps_special_and_template_tokens(self):
        tokenizer = _offline_hf_tokenizer(
            chat_template="{{ '<tool_call>' }} {{ '<think>' }}"
        )
        tokenizer.add_tokens(["<tool_call>", "<think>", "<fim_prefix>"])
        tokenizer.add_special_tokens({"additional_special_tokens": ["<|eom_id|>"]})
        target_vocab_size = len(tokenizer) + 4
        reserved = get_reserved_token_ids(tokenizer, target_vocab_size)
        decoded = {tokenizer.decode([token_id]) for token_id in reserved}
        self.assertIn("<tool_call>", decoded)
        self.assertIn("<think>", decoded)
        self.assertIn("<|eom_id|>", decoded)
        self.assertNotIn("<fim_prefix>", decoded)

    def test_cached_mapping_refreshes_when_reserved_tokens_are_missing(self):
        dataset = {
            "input_ids": [torch.tensor([0, 0, 0, 1, 2, 2, 2, 3])],
            "loss_mask": [torch.tensor([1, 1, 1, 1, 1, 1, 1, 1])],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = generate_vocab_mapping_file(
                dataset,
                target_vocab_size=8,
                draft_vocab_size=3,
                cache_dir=directory,
                cache_key="reserved",
            )
            stale = torch.load(path, weights_only=True)
            self.assertFalse(bool(stale["t2d"][7]))

            refreshed_path = generate_vocab_mapping_file(
                dataset,
                target_vocab_size=8,
                draft_vocab_size=3,
                cache_dir=directory,
                cache_key="reserved",
                reserved_token_ids=[7],
            )
            refreshed = torch.load(refreshed_path, weights_only=True)
            self.assertTrue(bool(refreshed["t2d"][7]))

            d2t, t2d = get_or_build_vocab_mapping_from_counts(
                Counter({0: 5, 2: 4, 3: 3}),
                target_vocab_size=8,
                draft_vocab_size=3,
                cache_dir=directory,
                cache_key="reserved",
                reserved_token_ids=[7],
            )
            self.assertTrue(bool(t2d[7]))
            self.assertEqual(
                (torch.arange(3, dtype=torch.long) + d2t).tolist(),
                torch.nonzero(t2d, as_tuple=False).squeeze(-1).tolist(),
            )

    def test_generate_vocab_mapping_file_validates_up_front_and_writes_atomically(self):
        class _FailIfReadDataset:
            def __len__(self):
                raise AssertionError("cache hit should not iterate dataset")

            def __getitem__(self, _key):
                raise AssertionError("cache hit should not read dataset")

        dataset = {
            "input_ids": [torch.tensor([0, 0, 0, 1, 1, 2, 2, 3])],
            "loss_mask": [torch.tensor([1, 1, 1, 1, 1, 1, 1, 1])],
        }
        with tempfile.TemporaryDirectory() as directory:
            cached_path = generate_vocab_mapping_file(
                dataset,
                target_vocab_size=8,
                draft_vocab_size=3,
                cache_dir=directory,
                cache_key="shared",
            )
            self.assertEqual(Path(cached_path).name, "shared.pt")
            mapping = torch.load(cached_path, weights_only=True)
            self.assertEqual(mapping["d2t"].shape, (3,))
            self.assertEqual(mapping["t2d"].shape, (8,))

            # Cache hit skips dataset iteration.
            reused_path = generate_vocab_mapping_file(
                _FailIfReadDataset(),
                target_vocab_size=8,
                draft_vocab_size=3,
                cache_dir=directory,
                cache_key="shared",
            )
            self.assertEqual(reused_path, cached_path)

            # Invalid vocab sizes must reject before returning an existing cache hit.
            for bad_target, bad_draft in ((4, 8), (8, 0), (0, 0), (8, True)):
                with self.subTest(target=bad_target, draft=bad_draft):
                    with self.assertRaises(ValueError):
                        generate_vocab_mapping_file(
                            _FailIfReadDataset(),
                            target_vocab_size=bad_target,
                            draft_vocab_size=bad_draft,
                            cache_dir=directory,
                            cache_key="shared",
                        )

            # Failed torch.save after writing a partial temp file leaves nothing behind.
            written_tmp = []

            def partial_save(_obj, path):
                tmp_file = Path(path)
                tmp_file.write_bytes(b"partial")
                written_tmp.append(tmp_file)
                raise OSError("disk full")

            with patch(
                "specforge.data.preprocessing.torch.save",
                side_effect=partial_save,
            ):
                with self.assertRaisesRegex(OSError, "disk full"):
                    generate_vocab_mapping_file(
                        dataset,
                        target_vocab_size=8,
                        draft_vocab_size=3,
                        cache_dir=directory,
                        cache_key="fail_save",
                    )
            self.assertEqual(len(written_tmp), 1)
            self.assertFalse(written_tmp[0].exists())
            self.assertEqual(list(Path(directory).glob("*fail_save*")), [])


if __name__ == "__main__":
    unittest.main()
