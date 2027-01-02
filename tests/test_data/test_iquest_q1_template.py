"""IQuest-Q1 chat template registration and loss-mask contract."""

import unittest
from pathlib import Path

from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from specforge.data.parse import GeneralParser
from specforge.data.preprocessing import preprocess_conversations
from specforge.data.template import TEMPLATE_REGISTRY, ChatTemplate

# Pinned verbatim copy of IQuestLab/IQuest-Q1's chat_template.jinja so tests
# exercise Transformers' real Jinja + fast-tokenizer pipeline offline.
_CHAT_TEMPLATE = (
    Path(__file__).parent / "fixtures" / "iquest_q1_chat_template.jinja"
).read_text(encoding="utf-8")

# Exact 0..39 added-token table from IQuestLab/IQuest-Q1/tokenizer_config.json;
# IDs 40..511 are '<|reserved_14|>'..'<|reserved_485|>' (special=True).
_BASE_ADDED_TOKENS = (
    ("<|iquest_end|>", True),
    ("<|im_start|>", True),
    ("<|im_end|>", True),
    ("<|object_ref_start|>", True),
    ("<|object_ref_end|>", True),
    ("<|box_start|>", True),
    ("<|box_end|>", True),
    ("<|quad_start|>", True),
    ("<|quad_end|>", True),
    ("<|vision_start|>", True),
    ("<|vision_end|>", True),
    ("<|vision_pad|>", True),
    ("<|image_pad|>", True),
    ("<|video_pad|>", True),
    ("<tool_call>", False),
    ("</tool_call>", False),
    ("<|fim_prefix|>", True),
    ("<|fim_middle|>", False),
    ("<|fim_suffix|>", False),
    ("<|fim_pad|>", False),
    ("<|repo_name|>", False),
    ("<|file_sep|>", False),
    ("<tool_response>", False),
    ("</tool_response>", False),
    ("<think>", False),
    ("</think>", False),
    ("<|iquest_system|>", True),
    ("<|iquest_user|>", True),
    ("<|iquest_assistant|>", True),
    ("<|iquest_tool|>", True),
    ("<|endoftext|>", True),
    ("<tools>", False),
    ("</tools>", False),
    ("<arg_key>", False),
    ("</arg_key>", False),
    ("<arg_value>", False),
    ("</arg_value>", False),
    ("<iquest_tool_call>", False),
    ("</iquest_tool_call>", False),
    ("<|iquest_developer|>", True),
)


def _build_iquest_q1_tokenizer() -> PreTrainedTokenizerFast:
    """Build an offline byte-level BPE tokenizer matching IQuest-Q1's token IDs 0..511."""
    added_specs = list(_BASE_ADDED_TOKENS) + [
        (f"<|reserved_{idx - 26}|>", True) for idx in range(40, 512)
    ]
    vocab = {content: idx for idx, (content, _) in enumerate(added_specs)}
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    for offset, ch in enumerate(alphabet, start=len(vocab)):
        vocab[ch] = offset

    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.add_tokens(
        [
            AddedToken(
                content,
                special=is_special,
                lstrip=False,
                rstrip=False,
                normalized=False,
                single_word=False,
            )
            for content, is_special in added_specs
        ]
    )

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token=None,
        eos_token="<|iquest_end|>",
        pad_token="<|iquest_end|>",
        unk_token=None,
        mask_token=None,
        clean_up_tokenization_spaces=False,
    )
    tokenizer.chat_template = _CHAT_TEMPLATE
    return tokenizer


def _loss_spans(tokenizer, input_ids, loss_mask):
    """Decode the contiguous runs of tokens the loss mask selects."""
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


class TestIQuestQ1TemplateRegistration(unittest.TestCase):
    def test_non_thinking_header_covers_empty_think_block(self):
        t = TEMPLATE_REGISTRY.get("iquest-q1")
        self.assertIsNotNone(t)
        self.assertEqual(t.assistant_header, "<|iquest_assistant|><think></think>")
        self.assertEqual(t.user_header, "<|iquest_user|>")
        self.assertIsNone(t.system_prompt)
        self.assertEqual(t.end_of_turn_token, "<|iquest_end|>")
        self.assertEqual(t.parser_type, "thinking")
        self.assertEqual(t.assistant_pattern_type, "think_prefix")
        self.assertFalse(t.enable_thinking)

    def test_thinking_header_stops_at_opening_think_tag(self):
        t = TEMPLATE_REGISTRY.get("iquest-q1-thinking")
        self.assertIsNotNone(t)
        self.assertEqual(t.assistant_header, "<|iquest_assistant|><think>")
        self.assertEqual(t.user_header, "<|iquest_user|>")
        self.assertIsNone(t.system_prompt)
        self.assertEqual(t.end_of_turn_token, "<|iquest_end|>")
        self.assertEqual(t.parser_type, "thinking")
        self.assertEqual(t.assistant_pattern_type, "think_prefix")
        self.assertTrue(t.enable_thinking)

    def test_think_prefix_requires_think_tag_header_and_chat_template(self):
        for header in (
            None,
            "<|iquest_assistant|>",
            "<think>",
            "<think></think>",
            "\n<think>",
        ):
            with self.subTest(header=header):
                bad_header = ChatTemplate(
                    assistant_header=header,
                    user_header="<|iquest_user|>",
                    end_of_turn_token="<|iquest_end|>",
                    parser_type="thinking",
                    assistant_pattern_type="think_prefix",
                )
                with self.assertRaisesRegex(ValueError, "think_prefix"):
                    GeneralParser(_build_iquest_q1_tokenizer(), bad_header)

        tok_without_template = _build_iquest_q1_tokenizer()
        tok_without_template.chat_template = None
        for name in ("iquest-q1", "iquest-q1-thinking"):
            with self.subTest(template=name):
                with self.assertRaisesRegex(ValueError, "think_prefix"):
                    preprocess_conversations(
                        tokenizer=tok_without_template,
                        conversations=[
                            [
                                {"role": "user", "content": "Hi"},
                                {"role": "assistant", "content": "Hello"},
                            ]
                        ],
                        chat_template=TEMPLATE_REGISTRY.get(name),
                        max_length=256,
                    )

    def test_unknown_assistant_pattern_type_is_rejected(self):
        bad = ChatTemplate(
            assistant_header="<|iquest_assistant|><think>",
            user_header="<|iquest_user|>",
            end_of_turn_token="<|iquest_end|>",
            assistant_pattern_type="invalid_pattern",
        )
        with self.assertRaisesRegex(ValueError, "Unsupported assistant_pattern_type"):
            GeneralParser(_build_iquest_q1_tokenizer(), bad)


class TestIQuestQ1LossMask(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = _build_iquest_q1_tokenizer()

    def _spans(
        self,
        template_name,
        conversation,
        tools=None,
        train_only_last_turn=False,
        **kwargs,
    ):
        extra = {key: [value] for key, value in kwargs.items()}
        results = preprocess_conversations(
            tokenizer=self.tokenizer,
            conversations=[conversation],
            chat_template=TEMPLATE_REGISTRY.get(template_name),
            max_length=2048,
            train_only_last_turn=train_only_last_turn,
            tools=[tools] if tools is not None else None,
            **extra,
        )
        return _loss_spans(
            self.tokenizer,
            results["input_ids"][0].squeeze(),
            results["loss_mask"][0].squeeze(),
        )

    def test_generation_prompt_matches_registered_assistant_headers(self):
        prompt = [{"role": "user", "content": "Hi"}]
        gen_off = self.tokenizer.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        gen_on = self.tokenizer.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        self.assertTrue(
            gen_off.endswith(TEMPLATE_REGISTRY.get("iquest-q1").assistant_header)
        )
        self.assertTrue(
            gen_on.endswith(
                TEMPLATE_REGISTRY.get("iquest-q1-thinking").assistant_header
            )
        )

    def test_dflash2_mask_token_id_uses_reserved_special_token(self):
        # IQuest-Q1 ships with mask_token=None; the DFlash2 preset uses id 511
        # (<|reserved_485|>), an unused reserved special token.
        self.assertIsNone(self.tokenizer.mask_token)
        self.assertIsNone(self.tokenizer.mask_token_id)
        self.assertEqual(self.tokenizer.convert_ids_to_tokens(511), "<|reserved_485|>")
        self.assertEqual(self.tokenizer.convert_tokens_to_ids("<|reserved_485|>"), 511)

    def test_non_thinking_supervises_answers_only(self):
        conversation = [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "It is 4."},
            {"role": "user", "content": "And 3+3?"},
            {"role": "assistant", "content": "That is 6."},
        ]
        self.assertEqual(
            self._spans("iquest-q1", conversation),
            ["It is 4.<|iquest_end|>", "That is 6.<|iquest_end|>"],
        )

    def test_thinking_supervises_inline_reasoning_and_answer(self):
        conversation = [
            {"role": "user", "content": "What is 2+2?"},
            {
                "role": "assistant",
                "content": "<think>add two and two</think>It is 4.",
            },
        ]
        self.assertEqual(
            self._spans("iquest-q1-thinking", conversation),
            ["add two and two</think>It is 4.<|iquest_end|>"],
        )

    def test_thinking_supervises_structured_reasoning_content(self):
        conversation = [
            {"role": "user", "content": "What is 2+2?"},
            {
                "role": "assistant",
                "reasoning_content": "add two and two",
                "content": "It is 4.",
            },
        ]
        self.assertEqual(
            self._spans("iquest-q1-thinking", conversation),
            ["add two and two</think>It is 4.<|iquest_end|>"],
        )

    def test_thinking_multi_turn_supervises_all_active_turns_by_default(self):
        conversation = [
            {"role": "user", "content": "What is 2+2?"},
            {
                "role": "assistant",
                "reasoning_content": "add two and two",
                "content": "It is 4.",
            },
            {"role": "user", "content": "And 3+3?"},
            {
                "role": "assistant",
                "reasoning_content": "add three and three",
                "content": "That is 6.",
            },
        ]
        self.assertEqual(
            self._spans("iquest-q1-thinking", conversation),
            [
                "add two and two</think>It is 4.<|iquest_end|>",
                "add three and three</think>That is 6.<|iquest_end|>",
            ],
        )

    def test_thinking_clear_thinking_skips_cleared_history_turns(self):
        # When clear_thinking=True strips reasoning from earlier assistant turns,
        # the template renders '<|iquest_assistant|><think></think>It is 4.<|iquest_end|>'.
        # That history turn must stay context-only rather than supervising '</think>'.
        conversation = [
            {"role": "user", "content": "What is 2+2?"},
            {
                "role": "assistant",
                "reasoning_content": "add two and two",
                "content": "It is 4.",
            },
            {"role": "user", "content": "And 3+3?"},
            {
                "role": "assistant",
                "reasoning_content": "add three and three",
                "content": "That is 6.",
            },
        ]
        self.assertEqual(
            self._spans("iquest-q1-thinking", conversation, clear_thinking=True),
            ["add three and three</think>That is 6.<|iquest_end|>"],
        )

    def test_thinking_template_on_non_thinking_data_masks_turn(self):
        conversation = [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "It is 4."},
        ]
        self.assertEqual(self._spans("iquest-q1-thinking", conversation), [])

    def test_blank_reasoning_content_preserves_inline_think_parsing(self):
        # Some dumps carry a placeholder field alongside inline reasoning.
        conversation = [
            {"role": "user", "content": "What is 2+2?"},
            {
                "role": "assistant",
                "content": "<think>add two and two</think>It is 4.",
            },
        ]
        for placeholder in (None, "", " \n "):
            conversation[-1]["reasoning_content"] = placeholder
            with self.subTest(placeholder=placeholder, thinking=True):
                self.assertEqual(
                    self._spans("iquest-q1-thinking", conversation),
                    ["add two and two</think>It is 4.<|iquest_end|>"],
                )
            with self.subTest(placeholder=placeholder, thinking=False):
                self.assertEqual(self._spans("iquest-q1", conversation), [])

    def test_blank_reasoning_without_inline_think_is_answer_only(self):
        for assistant_msg in (
            {"role": "assistant", "reasoning_content": "  ", "content": "4"},
            {"role": "assistant", "content": "<think> \n </think>4"},
        ):
            with self.subTest(assistant_msg=assistant_msg):
                conversation = [
                    {"role": "user", "content": "What is 2+2?"},
                    assistant_msg,
                ]
                self.assertEqual(self._spans("iquest-q1-thinking", conversation), [])
                res = preprocess_conversations(
                    tokenizer=self.tokenizer,
                    conversations=[conversation],
                    chat_template=TEMPLATE_REGISTRY.get("iquest-q1"),
                    max_length=256,
                )
                rendered = self.tokenizer.decode(
                    res["input_ids"][0].squeeze(), skip_special_tokens=False
                )
                self.assertIn(
                    "<|iquest_assistant|><think></think>4<|iquest_end|>", rendered
                )
                self.assertEqual(
                    _loss_spans(
                        self.tokenizer,
                        res["input_ids"][0].squeeze(),
                        res["loss_mask"][0].squeeze(),
                    ),
                    ["4<|iquest_end|>"],
                )

        preformatted = (
            "<|iquest_user|>What is 2+2?<|iquest_end|>"
            "<|iquest_assistant|><think>\n</think>4<|iquest_end|>"
        )
        for name, expected in (
            ("iquest-q1", ["4<|iquest_end|>"]),
            ("iquest-q1-thinking", []),
        ):
            res = preprocess_conversations(
                tokenizer=self.tokenizer,
                conversations=[preformatted],
                chat_template=TEMPLATE_REGISTRY.get(name),
                max_length=256,
                is_preformatted=True,
            )
            self.assertEqual(
                _loss_spans(
                    self.tokenizer,
                    res["input_ids"][0].squeeze(),
                    res["loss_mask"][0].squeeze(),
                ),
                expected,
            )

    def test_tool_calling_masks_system_user_and_tool_turns(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"}
                        },
                        "required": ["city"],
                    },
                },
            }
        ]
        conversation = [
            {"role": "user", "content": "Weather in Tokyo?"},
            {
                "role": "assistant",
                "reasoning_content": "call weather tool",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": {"city": "Tokyo"},
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 22C"},
            {
                "role": "assistant",
                "reasoning_content": "report result",
                "content": "It is sunny and 22C in Tokyo.",
            },
        ]
        spans = self._spans("iquest-q1-thinking", conversation, tools=tools)
        self.assertEqual(len(spans), 2)
        self.assertEqual(
            spans[0],
            "call weather tool</think><iquest_tool_call>get_weather"
            "<arg_key>city</arg_key><arg_value>Tokyo</arg_value>"
            "</iquest_tool_call><|iquest_end|>",
        )
        self.assertEqual(
            spans[1],
            "report result</think>It is sunny and 22C in Tokyo.<|iquest_end|>",
        )

    def test_non_thinking_template_on_thinking_data_masks_turn(self):
        conversation = [
            {"role": "user", "content": "What is 2+2?"},
            {
                "role": "assistant",
                "content": "<think>add two and two</think>It is 4.",
            },
        ]
        self.assertEqual(self._spans("iquest-q1", conversation), [])

    def test_train_only_last_turn_never_falls_back_to_an_earlier_mode(self):
        user = {"role": "user", "content": "Question"}
        plain = {"role": "assistant", "content": "Plain"}
        thinking = {
            "role": "assistant",
            "reasoning_content": "why",
            "content": "Answer",
        }
        for template, first, last, expected in (
            ("iquest-q1", plain, thinking, "Plain<|iquest_end|>"),
            ("iquest-q1-thinking", thinking, plain, "why</think>Answer<|iquest_end|>"),
        ):
            with self.subTest(template=template):
                conversation = [user, first, user, last]
                self.assertEqual(self._spans(template, conversation), [expected])
                self.assertEqual(
                    self._spans(template, conversation, train_only_last_turn=True),
                    [],
                )
                self.assertEqual(
                    self._spans(
                        template, [user, last, user, first], train_only_last_turn=True
                    ),
                    [expected],
                )

    def test_train_only_last_turn_masks_earlier_assistant_turns(self):
        non_thinking = [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "It is 4."},
            {"role": "user", "content": "And 3+3?"},
            {"role": "assistant", "content": "That is 6."},
        ]
        self.assertEqual(
            self._spans("iquest-q1", non_thinking, train_only_last_turn=True),
            ["That is 6.<|iquest_end|>"],
        )

        thinking = [
            {"role": "user", "content": "What is 2+2?"},
            {
                "role": "assistant",
                "reasoning_content": "add two and two",
                "content": "It is 4.",
            },
            {"role": "user", "content": "And 3+3?"},
            {
                "role": "assistant",
                "reasoning_content": "add three and three",
                "content": "That is 6.",
            },
        ]
        self.assertEqual(
            self._spans("iquest-q1-thinking", thinking, train_only_last_turn=True),
            ["add three and three</think>That is 6.<|iquest_end|>"],
        )


if __name__ == "__main__":
    unittest.main()
