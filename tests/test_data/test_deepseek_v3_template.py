"""DeepSeek-V3 chat template tool-call rendering and loss-mask contract."""

import copy
import unittest
from pathlib import Path

from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from specforge.data.parse import GeneralParser
from specforge.data.preprocessing import build_parser, preprocess_conversations
from specforge.data.template import TEMPLATE_REGISTRY, ChatTemplate

_CHAT_TEMPLATE = (
    Path(__file__).parent / "fixtures" / "deepseek_v3_chat_template.jinja"
).read_text(encoding="utf-8")

_BOS = "<｜begin▁of▁sentence｜>"
_EOS = "<｜end▁of▁sentence｜>"
_USER = "<｜User｜>"
_ASSISTANT = "<｜Assistant｜>"
_TOOL_CALLS_BEGIN = "<｜tool▁calls▁begin｜>"
_TOOL_CALL_BEGIN = "<｜tool▁call▁begin｜>"
_TOOL_CALL_END = "<｜tool▁call▁end｜>"
_TOOL_CALLS_END = "<｜tool▁calls▁end｜>"
_TOOL_OUTPUTS_BEGIN = "<｜tool▁outputs▁begin｜>"
_TOOL_OUTPUT_BEGIN = "<｜tool▁output▁begin｜>"
_TOOL_OUTPUT_END = "<｜tool▁output▁end｜>"
_TOOL_OUTPUTS_END = "<｜tool▁outputs▁end｜>"
_TOOL_SEP = "<｜tool▁sep｜>"

_SPECIAL_TOKENS = (
    _BOS,
    _EOS,
    _USER,
    _ASSISTANT,
    _TOOL_CALLS_BEGIN,
    _TOOL_CALL_BEGIN,
    _TOOL_CALL_END,
    _TOOL_CALLS_END,
    _TOOL_OUTPUTS_BEGIN,
    _TOOL_OUTPUT_BEGIN,
    _TOOL_OUTPUT_END,
    _TOOL_OUTPUTS_END,
    _TOOL_SEP,
)

_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        },
    }
]


def _build_deepseek_v3_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {tok: idx for idx, tok in enumerate(_SPECIAL_TOKENS)}
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    for offset, ch in enumerate(alphabet, start=len(vocab)):
        vocab[ch] = offset

    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.add_tokens([AddedToken(tok, special=False) for tok in _SPECIAL_TOKENS])
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token=_BOS,
        eos_token=_EOS,
        pad_token=_EOS,
        unk_token=_EOS,
        chat_template=_CHAT_TEMPLATE,
    )


def _loss_spans(tokenizer, input_ids, loss_mask):
    spans, current = [], []
    for token_id, keep in zip(input_ids.tolist(), loss_mask.tolist()):
        if keep:
            current.append(token_id)
        elif current:
            spans.append(tokenizer.decode(current, skip_special_tokens=False))
            current = []
    if current:
        spans.append(tokenizer.decode(current, skip_special_tokens=False))
    return spans


def _single_tool_conversation():
    return [
        {"role": "user", "content": "What is the weather in Paris?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "type": "function",
                    "id": "call_1",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "Paris"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "18 degrees and raining",
            "tool_call_id": "call_1",
        },
        {"role": "assistant", "content": "It is raining and 18 degrees."},
    ]


class TestDeepSeekV3Template(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = _build_deepseek_v3_tokenizer()
        cls.template = TEMPLATE_REGISTRY.get("deepseek-v3")

    def _parse(self, conversation, *, tools=None, train_only_last_turn=False):
        parser = build_parser(self.tokenizer, "deepseek-v3")
        return parser.parse(
            copy.deepcopy(conversation),
            max_length=4096,
            train_only_last_turn=train_only_last_turn,
            tool=copy.deepcopy(tools) if tools is not None else None,
        )

    def test_single_tool_call_preserves_call_and_supervises_answer_only(self):
        conv = _single_tool_conversation()
        expected_rendered = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": self.template.system_prompt},
                *copy.deepcopy(conv),
            ],
            tools=_TOOLS,
            tokenize=False,
        )
        ids, mask = self._parse(conv, tools=_TOOLS)
        decoded = self.tokenizer.decode(ids.tolist(), skip_special_tokens=False)

        self.assertEqual(decoded, expected_rendered)
        self.assertIn("get_weather", decoded)
        self.assertIn('{"city": "Paris"}', decoded)

        expected_call = (
            f"{_TOOL_CALLS_BEGIN}{_TOOL_CALL_BEGIN}function{_TOOL_SEP}get_weather\n"
            '```json\n{"city": "Paris"}\n```'
            f"{_TOOL_CALL_END}"
        )
        expected_answer = f"It is raining and 18 degrees.{_EOS}"
        self.assertEqual(
            _loss_spans(self.tokenizer, ids, mask),
            [expected_call, expected_answer],
        )

    def test_dict_arguments_and_missing_content_preserve_unicode(self):
        conv = [
            {"role": "user", "content": "Weather in Beijing?"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "call_1",
                        "function": {
                            "name": "get_weather",
                            "arguments": {"city": "北京"},
                        },
                    }
                ],
            },
            {"role": "tool", "content": "Sunny", "tool_call_id": "call_1"},
            {"role": "assistant", "content": "It is sunny in Beijing."},
        ]
        ids, mask = self._parse(conv, tools=_TOOLS)
        decoded = self.tokenizer.decode(ids.tolist(), skip_special_tokens=False)
        self.assertIn('{"city": "北京"}', decoded)
        self.assertEqual(
            _loss_spans(self.tokenizer, ids, mask),
            [
                f"{_TOOL_CALLS_BEGIN}{_TOOL_CALL_BEGIN}function{_TOOL_SEP}get_weather\n"
                '```json\n{"city": "北京"}\n```'
                f"{_TOOL_CALL_END}",
                f"It is sunny in Beijing.{_EOS}",
            ],
        )

    def test_multi_tool_call_masks_all_tool_outputs(self):
        conv = [
            {"role": "user", "content": "Compare Paris and London weather."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "call_1",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Paris"}',
                        },
                    },
                    {
                        "type": "function",
                        "id": "call_2",
                        "function": {
                            "name": "get_weather",
                            "arguments": {"city": "London"},
                        },
                    },
                ],
            },
            {"role": "tool", "content": "Paris: 18C", "tool_call_id": "call_1"},
            {"role": "tool", "content": "London: 14C", "tool_call_id": "call_2"},
            {"role": "assistant", "content": "Paris is warmer."},
        ]
        ids, mask = self._parse(conv, tools=_TOOLS)
        expected_call = (
            f"{_TOOL_CALLS_BEGIN}{_TOOL_CALL_BEGIN}function{_TOOL_SEP}get_weather\n"
            '```json\n{"city": "Paris"}\n```'
            f"{_TOOL_CALL_END}\n"
            f"{_TOOL_CALL_BEGIN}function{_TOOL_SEP}get_weather\n"
            '```json\n{"city": "London"}\n```'
            f"{_TOOL_CALL_END}{_TOOL_CALLS_END}{_EOS}"
        )
        self.assertEqual(
            _loss_spans(self.tokenizer, ids, mask),
            [expected_call, f"Paris is warmer.{_EOS}"],
        )

    def test_train_only_last_turn_selects_answer_after_tool_outputs(self):
        ids, mask = self._parse(
            _single_tool_conversation(), tools=_TOOLS, train_only_last_turn=True
        )
        self.assertEqual(
            _loss_spans(self.tokenizer, ids, mask),
            [f"It is raining and 18 degrees.{_EOS}"],
        )

    def test_trailing_tool_output_does_not_leak_supervision(self):
        conv = _single_tool_conversation()[:-1]
        ids, mask = self._parse(conv, tools=_TOOLS)
        expected_call = (
            f"{_TOOL_CALLS_BEGIN}{_TOOL_CALL_BEGIN}function{_TOOL_SEP}get_weather\n"
            '```json\n{"city": "Paris"}\n```'
            f"{_TOOL_CALL_END}"
        )
        self.assertEqual(_loss_spans(self.tokenizer, ids, mask), [expected_call])

        _, last_mask = self._parse(conv, tools=_TOOLS, train_only_last_turn=True)
        self.assertFalse(last_mask.any())

    def test_literal_tool_output_delimiters_respect_role_boundaries(self):
        conv = [
            {"role": "user", "content": "Check tool."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "call_1",
                        "function": {
                            "name": "get_weather",
                            "arguments": {"city": f"Paris{_TOOL_OUTPUTS_BEGIN}fake"},
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": f"raw {_TOOL_OUTPUTS_END}injected",
                "tool_call_id": "call_1",
            },
            {
                "role": "assistant",
                "content": f"Done {_TOOL_OUTPUTS_BEGIN}literal.",
            },
        ]
        ids, mask = self._parse(conv, tools=_TOOLS)
        spans = _loss_spans(self.tokenizer, ids, mask)
        self.assertEqual(
            spans,
            [
                f"{_TOOL_CALLS_BEGIN}{_TOOL_CALL_BEGIN}function{_TOOL_SEP}get_weather\n"
                f'```json\n{{"city": "Paris{_TOOL_OUTPUTS_BEGIN}fake"}}\n```'
                f"{_TOOL_CALL_END}",
                f"Done {_TOOL_OUTPUTS_BEGIN}literal.{_EOS}",
            ],
        )

    def test_standard_multi_turn_and_preprocessing_routing(self):
        conv = [
            {"role": "user", "content": "Who are you?"},
            {"role": "assistant", "content": "My name is Qwen2."},
            {"role": "user", "content": "How old are you?"},
            {"role": "assistant", "content": "11 years old."},
        ]
        res = preprocess_conversations(
            self.tokenizer, [conv], self.template, max_length=4096
        )
        self.assertEqual(
            _loss_spans(self.tokenizer, res["input_ids"][0][0], res["loss_mask"][0][0]),
            [f"My name is Qwen2.{_EOS}", f"11 years old.{_EOS}"],
        )

    def test_content_none_without_tool_calls_and_explicit_content_with_tool_calls(self):
        parser = build_parser(self.tokenizer, "deepseek-v3")
        self.assertEqual(
            parser._normalize_message({"role": "assistant", "content": None}),
            {"role": "assistant", "content": ""},
        )
        self.assertEqual(
            parser._normalize_message(
                {
                    "role": "assistant",
                    "content": "Calling tool.",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": "{}"},
                        }
                    ],
                }
            )["content"],
            "Calling tool.",
        )

    def test_general_parser_keeps_empty_string_normalization(self):
        general = GeneralParser(
            self.tokenizer,
            ChatTemplate(
                assistant_header=_ASSISTANT,
                user_header=_USER,
                system_prompt=None,
                end_of_turn_token=_EOS,
            ),
        )
        self.assertEqual(
            general._normalize_message(
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": "{}"},
                        }
                    ],
                }
            )["content"],
            "",
        )


if __name__ == "__main__":
    unittest.main()
