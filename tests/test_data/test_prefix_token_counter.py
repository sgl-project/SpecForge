"""PrefixTokenCounter must give the same token count as re-encoding the prefix."""

import unittest

from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from specforge.data.parse import PrefixTokenCounter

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


def byte_level_tokenizer() -> PreTrainedTokenizerFast:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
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


class PrefixTokenCounterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizers = {
            "byte_level": byte_level_tokenizer(),
            "metaspace": metaspace_tokenizer(),
        }

    @staticmethod
    def kwargs(max_length):
        return dict(max_length=max_length, truncation=True, add_special_tokens=False)

    def check_all_positions(self, max_length):
        kwargs = self.kwargs(max_length)
        for name, tokenizer in self.tokenizers.items():
            for conv_name, conversation in CONVERSATIONS.items():
                counter = PrefixTokenCounter(tokenizer, conversation, kwargs)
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
        counter = PrefixTokenCounter(tokenizer, CONVERSATION, self.kwargs(4096))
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
        counter = PrefixTokenCounter(Slow(tokenizer), CONVERSATION, kwargs)
        self.assertIsNone(counter.ids)
        for char in (0, 5, 40, len(CONVERSATION)):
            expected = len(tokenizer.encode(CONVERSATION[:char], **kwargs))
            self.assertEqual(counter(char), expected)


if __name__ == "__main__":
    unittest.main()
