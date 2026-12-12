"""IQuest-Q1 chat template registration and loss-mask contract."""

import unittest

from transformers import AutoTokenizer

from specforge.data.preprocessing import preprocess_conversations
from specforge.data.template import TEMPLATE_REGISTRY

MODEL_PATH = "IQuestLab/IQuest-Q1"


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
        self.assertFalse(t.enable_thinking)

    def test_thinking_header_stops_at_opening_think_tag(self):
        t = TEMPLATE_REGISTRY.get("iquest-q1-thinking")
        self.assertIsNotNone(t)
        self.assertEqual(t.assistant_header, "<|iquest_assistant|><think>")
        self.assertEqual(t.user_header, "<|iquest_user|>")
        self.assertIsNone(t.system_prompt)
        self.assertEqual(t.end_of_turn_token, "<|iquest_end|>")
        self.assertEqual(t.parser_type, "thinking")
        self.assertTrue(t.enable_thinking)


class TestIQuestQ1LossMask(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    def _spans(
        self, template_name, conversation, tools=None, train_only_last_turn=False
    ):
        results = preprocess_conversations(
            tokenizer=self.tokenizer,
            conversations=[conversation],
            chat_template=TEMPLATE_REGISTRY.get(template_name),
            max_length=1024,
            train_only_last_turn=train_only_last_turn,
            tools=[tools] if tools is not None else None,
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
