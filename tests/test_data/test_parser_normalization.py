import unittest

from tokenizers import AddedToken, Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Split
from transformers import PreTrainedTokenizerFast

from specforge.data.parse import (
    DeepSeekV4Parser,
    GeneralParser,
    HarmonyParser,
    Qwen4Parser,
    ThinkingParser,
)
from specforge.data.preprocessing import preprocess_conversations
from specforge.data.template import ChatTemplate


class DummyTokenizer:
    pad_token_id = 0
    unk_token_id = 0
    bos_token = None

    def __init__(self):
        self.messages = None
        self.template_kwargs = None

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=False,
        tools=None,
        **kwargs,
    ):
        self.messages = messages
        self.template_kwargs = kwargs
        return "".join(
            f"<{message['role']}>{message['content']}</eot>" for message in messages
        )

    def __call__(
        self,
        text,
        max_length,
        truncation,
        return_tensors,
        add_special_tokens,
    ):
        class Encoding:
            pass

        encoding = Encoding()
        encoding.input_ids = self._ids(text, max_length)[None, :]
        return encoding

    def encode(self, text, add_special_tokens=False, truncation=True, max_length=None):
        return self._ids(text, max_length).tolist()

    def _ids(self, text, max_length=None):
        import torch

        values = [ord(char) % 251 for char in text]
        if max_length is not None:
            values = values[:max_length]
        return torch.tensor(values, dtype=torch.long)


class TestParserNormalization(unittest.TestCase):
    @staticmethod
    def _make_jinja_tokenizer(with_template: bool = True) -> PreTrainedTokenizerFast:
        chars = ["<unk>", "\n", *map(chr, range(32, 127))]
        backend = Tokenizer(
            WordLevel({c: i for i, c in enumerate(chars)}, unk_token="<unk>")
        )
        backend.pre_tokenizer = Split(pattern="", behavior="isolated")
        backend.add_special_tokens(
            [AddedToken("<|im_start|>"), AddedToken("<|im_end|>")]
        )
        jinja = (
            "{% for m in messages %}"
            "{{- '<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n' }}"
            "{% endfor %}"
            if with_template
            else None
        )
        return PreTrainedTokenizerFast(
            tokenizer_object=backend,
            unk_token="<unk>",
            pad_token="<unk>",
            chat_template=jinja,
        )

    def test_general_parser_drops_leading_non_user_and_normalizes_empty_content(self):
        template = ChatTemplate(
            assistant_header="<|im_start|>assistant\n",
            user_header="<|im_start|>user\n",
            system_prompt=None,
            end_of_turn_token="<|im_end|>\n",
        )
        for with_template in (True, False):
            for empty_content in (None, []):
                with self.subTest(
                    with_template=with_template, empty_content=empty_content
                ):
                    tokenizer = self._make_jinja_tokenizer(with_template=with_template)
                    parser = GeneralParser(tokenizer, template)
                    with self.assertWarns(Warning):
                        ids, mask = parser.parse(
                            [
                                {"role": "assistant", "content": "orphan"},
                                {"role": "user", "content": "hi"},
                                {"role": "assistant", "content": empty_content},
                                {"role": "user", "content": "next"},
                                {"role": "assistant", "content": "ok"},
                            ],
                            max_length=512,
                        )
                    supervised = "".join(
                        tokenizer.convert_ids_to_tokens(
                            [t for t, m in zip(ids.tolist(), mask.tolist()) if m]
                        )
                    )
                    self.assertEqual(supervised, "<|im_end|>\nok<|im_end|>\n")

    def test_parsers_enforce_allowed_roles_and_reject_sharegpt_keys(self):
        template = ChatTemplate(
            assistant_header="<assistant>",
            user_header="<user>",
            system_prompt=None,
            end_of_turn_token="</eot>",
        )
        openai_parsers = (
            GeneralParser(DummyTokenizer(), template),
            ThinkingParser(DummyTokenizer(), template),
            Qwen4Parser(DummyTokenizer(), template),
        )
        common_invalid = (
            ({"from": "human", "value": "question"}, "scripts/prepare_data.py"),
            ({"role": "user", "value": "question"}, "scripts/prepare_data.py"),
            ({"from": "human", "content": "question"}, "scripts/prepare_data.py"),
            ({"content": "missing role"}, "non-empty 'role'"),
            ({"role": "", "content": "empty role"}, "non-empty 'role'"),
            (
                {"role": "human", "content": "question"},
                "unsupported message role 'human'",
            ),
            ({"role": "gpt", "content": "answer"}, "unsupported message role 'gpt'"),
            (
                {"role": "chatgpt", "content": "answer"},
                "unsupported message role 'chatgpt'",
            ),
            (
                {"role": "model", "content": "answer"},
                "unsupported message role 'model'",
            ),
            (
                {"role": "function_call", "content": "{}"},
                "unsupported message role 'function_call'",
            ),
        )
        for parser in openai_parsers:
            for bad_message, pattern in common_invalid:
                with self.subTest(parser=type(parser).__name__, message=bad_message):
                    with self.assertRaisesRegex(ValueError, pattern):
                        parser.parse([bad_message], max_length=512)

        dsv4 = DeepSeekV4Parser(DummyTokenizer(), template)
        self.assertIn("latest_reminder", dsv4.allowed_roles)
        self.assertEqual(
            dsv4._normalize_message({"role": "latest_reminder", "content": "note"})[
                "role"
            ],
            "latest_reminder",
        )
        with self.assertRaisesRegex(ValueError, "unsupported message role 'chatgpt'"):
            dsv4.parse([{"role": "chatgpt", "content": "hi"}], max_length=512)

        harmony = HarmonyParser(self._make_jinja_tokenizer(), template)
        for unsupported in ("assistant", "developer", "tool", "human", "gpt"):
            with self.subTest(harmony_unsupported=unsupported):
                with self.assertRaisesRegex(
                    ValueError, f"unsupported message role {unsupported!r}"
                ):
                    harmony.parse(
                        [{"role": unsupported, "content": "hi"}], max_length=512
                    )

    def test_general_parser_skips_conversation_without_user_turn(self):
        # HF tokenizers raise IndexError from apply_chat_template([]).
        class HFLikeTokenizer(DummyTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                messages[0]
                return super().apply_chat_template(messages, **kwargs)

        template = ChatTemplate(
            assistant_header="<assistant>",
            user_header="<user>",
            system_prompt=None,
            end_of_turn_token="</eot>",
        )
        no_user_turn = [
            {"role": "assistant", "content": "hi"},
            {"role": "tool", "content": "hello"},
        ]
        valid = [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"},
        ]

        parser = GeneralParser(HFLikeTokenizer(), template)
        with self.assertWarnsRegex(Warning, "no 'user' turn"):
            self.assertIsNone(parser.parse(no_user_turn, max_length=512))

        results = preprocess_conversations(
            HFLikeTokenizer(),
            [no_user_turn, valid],
            template,
            max_length=512,
            tools=[[], []],
        )
        self.assertEqual(len(results["input_ids"]), 1)
        self.assertEqual(
            results["input_ids"][0][0].tolist(),
            parser.parse(valid, max_length=512)[0].tolist(),
        )

    def test_general_parser_reraises_index_error_for_non_empty_messages(self):
        class BrokenTokenizer(DummyTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                raise IndexError("template bug")

        parser = GeneralParser(
            BrokenTokenizer(),
            ChatTemplate(
                assistant_header="<assistant>",
                user_header="<user>",
                system_prompt=None,
                end_of_turn_token="</eot>",
            ),
        )
        with self.assertRaisesRegex(IndexError, "template bug"):
            parser.parse(
                [
                    {"role": "user", "content": "question"},
                    {"role": "assistant", "content": "answer"},
                ],
                max_length=512,
            )

    def test_thinking_mode_defaults_to_tokenizer_behavior(self):
        self.assertIsNone(ChatTemplate().enable_thinking)

    def test_thinking_mode_forwarding_and_template_precedence(self):
        for mode in (None, False, True):
            for caller_kwargs in (
                {},
                {"enable_thinking": False},
                {"enable_thinking": True},
            ):
                with self.subTest(mode=mode, caller_kwargs=caller_kwargs):
                    tokenizer = DummyTokenizer()
                    parser = ThinkingParser(
                        tokenizer,
                        ChatTemplate(
                            assistant_header="<assistant>",
                            end_of_turn_token="</eot>",
                            parser_type="thinking",
                            enable_thinking=mode,
                        ),
                    )
                    parser.parse(
                        [
                            {"role": "user", "content": "question"},
                            {"role": "assistant", "content": "answer"},
                        ],
                        max_length=512,
                        **caller_kwargs,
                    )
                    if mode is None and not caller_kwargs:
                        self.assertNotIn("enable_thinking", tokenizer.template_kwargs)
                    else:
                        expected = (
                            caller_kwargs["enable_thinking"] if mode is None else mode
                        )
                        self.assertIs(
                            tokenizer.template_kwargs["enable_thinking"], expected
                        )

    def test_thinking_parser_sanitize_keeps_tool_identity_and_drops_extras(self):
        # Tool-result rendering needs `name`/`tool_call_id` to survive
        # sanitization; chat templates place the tool name inside the block.
        parser = ThinkingParser(
            DummyTokenizer(),
            ChatTemplate(
                assistant_header="<assistant>",
                user_header="<user>",
                system_prompt=None,
                end_of_turn_token="</eot>",
                parser_type="thinking",
            ),
        )
        cleaned = parser._sanitize_message(
            {
                "role": "tool",
                "content": "sunny",
                "name": "weather",
                "tool_call_id": "call-7",
                "private": "discard",
            }
        )
        self.assertEqual(cleaned["name"], "weather")
        self.assertEqual(cleaned["tool_call_id"], "call-7")
        self.assertNotIn("private", cleaned)

    def test_general_parser_requires_end_of_turn_token(self):
        with self.assertRaisesRegex(ValueError, "end_of_turn_token"):
            GeneralParser(
                DummyTokenizer(),
                ChatTemplate(
                    assistant_header="<assistant>",
                    user_header="<user>",
                    system_prompt=None,
                    end_of_turn_token=None,
                ),
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
