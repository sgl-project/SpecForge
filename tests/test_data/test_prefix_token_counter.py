"""PrefixTokenCounter must give the same token count as re-encoding the prefix."""

import copy
import logging
import re
import unittest

import torch
from tokenizers import (
    AddedToken,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
    trainers,
)
from transformers import PreTrainedTokenizerFast

from specforge.data.parse import PrefixTokenCounter, _tokenize_and_mask_text

SPECIALS = ["<|user|>", "<|assistant|>", "<think>", "</think>", "<|eot|>"]
CORPUS = [
    "hello world, this is a small corpus for a byte level bpe tokenizer.",
    "def f(x):\n    return x * 2  # comment\n\n",
    "thinking about tokens and offsets, unicode: héllo wörld 你好 🙂",
]
CONVERSATION = (
    "<|user|>hello world, 你好 🙂\n\ndef f(x):<|assistant|>\n<think>thinking about "
    "tokens</think>  return x * 2<|eot|>\n<|user|>  héllo wörld\n<|assistant|><think>"
    "offsets</think>this is a small corpus <tool> x <|eot|>\n\n"
)
CONVERSATIONS = {
    "chat": CONVERSATION,
    # Plain text before the first added token.
    "text_first": "system prompt\n\n  héllo " + CONVERSATION,
    # Added tokens next to each other and around stripped whitespace.
    "adjacent": "<|user|><|assistant|><think></think><|eot|>  <tool>  <tool><|eot|> "
    "<tool>\n<|user|>x <tool><|assistant|>",
    # No added token in the text; "j" is <unk> for the metaspace tokenizer, an
    # added-token id that did not come from an added token.
    "no_added": "just plain text, no added tokens at all\n\n",
}


def byte_level_tokenizer(
    *, add_prefix_space: bool = False, trim_offsets: bool = False
) -> PreTrainedTokenizerFast:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=add_prefix_space)
    if trim_offsets:
        tok.post_processor = processors.ByteLevel(trim_offsets=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(CORPUS * 20, trainer=trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok)
    # A non-special added token that strips the whitespace around it.
    fast.add_tokens([AddedToken("<tool>", lstrip=True, rstrip=True)])
    return fast


def metaspace_tokenizer() -> PreTrainedTokenizerFast:
    # SentencePiece-style: a prefix space is added to the first section only.
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Metaspace(prepend_scheme="first")
    tok.decoder = decoders.Metaspace(prepend_scheme="first")
    trainer = trainers.BpeTrainer(vocab_size=300, special_tokens=["<unk>"] + SPECIALS)
    tok.train_from_iterator(CORPUS * 20, trainer=trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>")
    fast.add_tokens([AddedToken("<tool>", lstrip=True, rstrip=True)])
    return fast


def sentencepiece_prepend_tokenizer() -> PreTrainedTokenizerFast:
    # Legacy HF SentencePiece conversion: Prepend("▁") runs in the normalizer,
    # before `normalized=True` added tokens are split out.
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.normalizer = normalizers.Sequence(
        [normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")]
    )
    tok.pre_tokenizer = pre_tokenizers.Split("▁", behavior="merged_with_next")
    trainer = trainers.BpeTrainer(vocab_size=300, special_tokens=["<unk>"] + SPECIALS)
    tok.train_from_iterator(
        [line.replace(" ", " ▁") for line in CORPUS] * 20, trainer=trainer
    )
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>")
    fast.add_tokens([AddedToken("<tool>", lstrip=True, rstrip=True)])
    return fast


def rstrip_role_tokenizer() -> PreTrainedTokenizerFast:
    # Phi-3 style: role headers and end-of-turn markers have rstrip=True.
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=300,
        special_tokens=[],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(CORPUS * 20, trainer=trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok)
    fast.add_special_tokens(
        {
            "additional_special_tokens": [
                AddedToken("<|user|>", rstrip=True, special=True),
                AddedToken("<|assistant|>", rstrip=True, special=True),
                AddedToken("<|eot|>", rstrip=True, special=True),
            ]
        }
    )
    return fast


def naive_tokenize_and_mask(
    tokenizer,
    conversation: str,
    assistant_pattern: str,
    *,
    max_length: int,
    train_only_last_turn: bool,
    ignore_tokens,
):
    encode_kwargs = dict(
        max_length=max_length, truncation=True, add_special_tokens=False
    )
    input_ids = tokenizer(conversation, return_tensors="pt", **encode_kwargs).input_ids[
        0
    ]
    loss_mask = torch.zeros(len(input_ids), dtype=torch.long)

    def set_span(start_char: int, end_char: int, value: int) -> None:
        start = len(tokenizer.encode(conversation[:start_char], **encode_kwargs))
        if start < len(input_ids):
            end = len(tokenizer.encode(conversation[:end_char], **encode_kwargs))
            loss_mask[start:end] = value

    matches = list(re.finditer(assistant_pattern, conversation, re.DOTALL))
    if train_only_last_turn and matches:
        matches = [matches[-1]]
    for match in matches:
        set_span(match.start(1), match.end(1), 1)
    for token in ignore_tokens:
        start = 0
        while True:
            idx = conversation.find(token, start)
            if idx == -1:
                break
            start = idx + len(token)
            set_span(idx, start, 0)
    return input_ids, loss_mask


class PrefixTokenCounterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizers = {
            "byte_level": byte_level_tokenizer(),
            "byte_level_trim_offsets": byte_level_tokenizer(
                add_prefix_space=True, trim_offsets=True
            ),
            "metaspace": metaspace_tokenizer(),
            "sentencepiece_prepend": sentencepiece_prepend_tokenizer(),
        }

    @staticmethod
    def kwargs(max_length):
        return (
            dict(max_length=max_length, truncation=True, add_special_tokens=False)
            if max_length is not None
            else dict(truncation=False, add_special_tokens=False)
        )

    def check_all_positions(self, max_length):
        kwargs = self.kwargs(max_length)
        for name, tokenizer in self.tokenizers.items():
            for conv_name, conversation in CONVERSATIONS.items():
                counter = PrefixTokenCounter(
                    tokenizer, conversation, max_length=max_length
                )
                self.assertIsNotNone(counter.ids)
                expected_ids = tokenizer(
                    conversation, return_tensors="pt", **kwargs
                ).input_ids[0]
                self.assertTrue(counter.input_ids.equal(expected_ids))
                for char in range(len(conversation) + 1):
                    with self.subTest(
                        tokenizer=name,
                        conversation=conv_name,
                        char=char,
                        max_length=max_length,
                    ):
                        expected = len(tokenizer.encode(conversation[:char], **kwargs))
                        self.assertEqual(counter(char), expected)

    def test_every_position_matches_prefix_encode(self):
        self.check_all_positions(max_length=4096)

    def test_truncated_sequence(self):
        self.check_all_positions(max_length=17)

    def test_added_token_edges_need_no_encode(self):
        tokenizer = self.tokenizers["byte_level"]
        counter = PrefixTokenCounter(tokenizer, CONVERSATION, max_length=4096)
        calls = []

        class NoEncode:
            def encode(self, *args, **kwargs):
                calls.append(args)
                return []

        counter.tokenizer = NoEncode()
        for token in SPECIALS:
            start = CONVERSATION.find(token)
            counter(start)
            counter(start + len(token))
        self.assertEqual(calls, [])

    def test_rstrip_role_headers_remain_fast_anchors(self):
        tokenizer = rstrip_role_tokenizer()
        conv = (
            "<|user|>\nhello world<|eot|>\n"
            "<|assistant|>\ndef f(x):\n    return x * 2<|eot|>\n"
        )
        kwargs = self.kwargs(4096)
        counter = PrefixTokenCounter(tokenizer, conv, max_length=4096)
        self.assertEqual(len(counter.added), 4)
        for char in range(len(conv) + 1):
            self.assertEqual(
                counter(char), len(tokenizer.encode(conv[:char], **kwargs))
            )

        calls = []

        class NoEncode:
            def encode(self, *args, **kwargs):
                calls.append(args)
                return []

        counter.tokenizer = NoEncode()
        header = "<|assistant|>\n"
        span_start = conv.index(header) + len(header)
        span_end = conv.rindex("<|eot|>\n") + len("<|eot|>\n")
        self.assertGreater(counter(span_start), 0)
        self.assertEqual(counter(span_end), len(counter.input_ids))
        self.assertEqual(calls, [])

    def test_truncated_long_tail_short_circuits_without_reencoding(self):
        tokenizer = self.tokenizers["byte_level"]
        long_conv = CONVERSATION * 20
        max_length = 25
        counter = PrefixTokenCounter(tokenizer, long_conv, max_length=max_length)
        self.assertEqual(len(counter.input_ids), max_length)
        self.assertIsNotNone(counter.cutoff_char)

        calls = []

        class NoEncode:
            def encode(self, *args, **kwargs):
                calls.append(args)
                return []

        counter.tokenizer = NoEncode()
        start = counter.cutoff_char
        checked = 0
        while True:
            idx = long_conv.find("<|assistant|>", start)
            if idx == -1:
                break
            self.assertEqual(counter(idx), max_length)
            self.assertEqual(counter(idx + len("<|assistant|>")), max_length)
            start = idx + len("<|assistant|>")
            checked += 1
        self.assertGreater(checked, 30)
        self.assertEqual(counter(len(long_conv)), max_length)
        self.assertEqual(calls, [])

    def test_tokenize_and_mask_text_matches_naive_prefix_encode_end_to_end(self):
        long_conv = CONVERSATION * 4
        pattern = (
            re.escape("<|assistant|>") + r"([\s\S]*?(?:" + re.escape("<|eot|>") + "|$))"
        )
        ignore = ("<think>", "</think>")
        for name, tokenizer in self.tokenizers.items():
            for max_length in (4096, 55, 19):
                for last_only in (False, True):
                    with self.subTest(
                        tokenizer=name, max_length=max_length, last_only=last_only
                    ):
                        got_ids, got_mask = _tokenize_and_mask_text(
                            tokenizer,
                            long_conv,
                            pattern,
                            max_length=max_length,
                            train_only_last_turn=last_only,
                            ignore_tokens=ignore,
                        )
                        exp_ids, exp_mask = naive_tokenize_and_mask(
                            tokenizer,
                            long_conv,
                            pattern,
                            max_length=max_length,
                            train_only_last_turn=last_only,
                            ignore_tokens=ignore,
                        )
                        self.assertTrue(got_ids.equal(exp_ids))
                        self.assertTrue(got_mask.equal(exp_mask))

    def test_tokenizer_without_added_tokens_falls_back_to_prefix_encode(self):
        class Slow:
            is_fast = False

            def __init__(self, fast):
                self.fast = fast

            def __call__(self, *args, **kwargs):
                return self.fast(*args, **kwargs)

            def encode(self, *args, **kwargs):
                return self.fast.encode(*args, **kwargs)

        tokenizer = self.tokenizers["byte_level"]
        kwargs = self.kwargs(4096)
        counter = PrefixTokenCounter(Slow(tokenizer), CONVERSATION, max_length=4096)
        self.assertIsNone(counter.ids)
        for char in (0, 5, 40, len(CONVERSATION)):
            expected = len(tokenizer.encode(CONVERSATION[:char], **kwargs))
            self.assertEqual(counter(char), expected)

    def test_untruncated_mode_and_contract_validation(self):
        tokenizer = copy.deepcopy(self.tokenizers["byte_level"])
        self.check_all_positions(max_length=None)

        with self.assertRaisesRegex(ValueError, "positive"):
            PrefixTokenCounter(tokenizer, CONVERSATION, max_length=0)
        with self.assertRaisesRegex(ValueError, "positive"):
            PrefixTokenCounter(tokenizer, CONVERSATION, max_length=-5)

        tokenizer.truncation_side = "left"
        with self.assertRaisesRegex(ValueError, "truncation_side='right'"):
            PrefixTokenCounter(tokenizer, CONVERSATION, max_length=16)

    def test_no_overlength_warning_when_conversation_exceeds_model_max_length(self):
        tokenizer = copy.deepcopy(self.tokenizers["byte_level"])
        tokenizer.model_max_length = 16
        tokenizer.deprecation_warnings.clear()

        records = []

        class CaptureHandler(logging.Handler):
            def emit(self, record):
                records.append(record.getMessage())

        hf_logger = logging.getLogger("transformers")
        handler = CaptureHandler()
        prev_level = hf_logger.level
        hf_logger.addHandler(handler)
        hf_logger.setLevel(logging.WARNING)
        try:
            pattern = (
                re.escape("<|assistant|>")
                + r"([\s\S]*?(?:"
                + re.escape("<|eot|>")
                + "|$))"
            )
            ids, mask = _tokenize_and_mask_text(
                tokenizer,
                CONVERSATION * 4,
                pattern,
                max_length=16,
                ignore_tokens=("<think>", "</think>"),
            )
        finally:
            hf_logger.removeHandler(handler)
            hf_logger.setLevel(prev_level)

        self.assertEqual(len(ids), 16)
        self.assertEqual(len(mask), 16)
        self.assertEqual(
            [msg for msg in records if "maximum sequence length" in msg], []
        )


if __name__ == "__main__":
    unittest.main()
