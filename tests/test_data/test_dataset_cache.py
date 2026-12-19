"""Tests for bounded-I/O data file fingerprinting and dataset cache keys."""

import builtins
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from specforge.data.cache import (
    data_file_fingerprint,
    tokenized_dataset_cache_key,
    tokenizer_chat_template_hash,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class DataFileFingerprintTest(unittest.TestCase):
    def test_import_stays_stdlib_only(self):
        code = (
            "import sys, specforge.data.cache; "
            "loaded = {m for m in ('torch', 'transformers', 'datasets') if m in sys.modules}; "
            "assert not loaded, loaded"
        )
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
        subprocess.run(
            [sys.executable, "-c", code], cwd=str(REPO_ROOT), env=env, check=True
        )

    def test_small_file_detects_same_size_same_mtime_rewrite(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "train.jsonl"
            path.write_text(json.dumps({"a": "Paris"}) + "\n", encoding="utf-8")
            fixed_ns = 1_700_000_000_123_456_789
            os.utime(path, ns=(fixed_ns, fixed_ns))
            first = data_file_fingerprint(path)

            # Identical byte length and pinned mtime_ns: content bytes still distinguish.
            path.write_text(json.dumps({"a": "Tokyo"}) + "\n", encoding="utf-8")
            os.utime(path, ns=(fixed_ns, fixed_ns))
            second = data_file_fingerprint(path)

            self.assertNotEqual(first, second)
            self.assertEqual(second, data_file_fingerprint(path))

    def test_large_file_uses_bounded_window_reads_and_tracks_changes(self):
        window = 64
        payload = bytearray(b"A" * 1024)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "large.jsonl"
            path.write_bytes(payload)

            real_open = builtins.open
            bytes_read = 0

            def counting_open(file, mode="r", *args, **kwargs):
                handle = real_open(file, mode, *args, **kwargs)
                if "b" not in mode or Path(file) != path:
                    return handle

                class CountingReader:
                    def __init__(self, inner):
                        self._inner = inner

                    def read(self, size=-1):
                        nonlocal bytes_read
                        chunk = self._inner.read(size)
                        bytes_read += len(chunk)
                        return chunk

                    def seek(self, offset, whence=os.SEEK_SET):
                        return self._inner.seek(offset, whence)

                    def __enter__(self):
                        self._inner.__enter__()
                        return self

                    def __exit__(self, *exc):
                        return self._inner.__exit__(*exc)

                return CountingReader(handle)

            with mock.patch("builtins.open", side_effect=counting_open):
                baseline = data_file_fingerprint(path, window_bytes=window)

            self.assertEqual(bytes_read, 3 * window)

            # Head, middle, tail mutations (even with pinned mtime) and unsampled
            # interior mutations (updating mtime) must all change the digest.
            fixed_ns = os.stat(path).st_mtime_ns
            for offset in (0, (len(payload) - window) // 2 + 5, len(payload) - 1):
                mutated = bytearray(payload)
                mutated[offset] = ord("Z")
                path.write_bytes(mutated)
                os.utime(path, ns=(fixed_ns, fixed_ns))
                self.assertNotEqual(
                    baseline, data_file_fingerprint(path, window_bytes=window)
                )

            unsampled = bytearray(payload)
            unsampled[200] = ord("Q")
            path.write_bytes(unsampled)
            os.utime(path, ns=(fixed_ns + 1_000, fixed_ns + 1_000))
            self.assertNotEqual(
                baseline, data_file_fingerprint(path, window_bytes=window)
            )

    def test_follows_symlinks_and_rejects_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as root:
            v1 = Path(root) / "v1.jsonl"
            v2 = Path(root) / "v2.jsonl"
            link = Path(root) / "current.jsonl"
            v1.write_text(json.dumps({"v": 1}) + "\n", encoding="utf-8")
            v2.write_text(json.dumps({"v": 22}) + "\n", encoding="utf-8")
            link.symlink_to(v1)
            first = data_file_fingerprint(link)
            link.unlink()
            link.symlink_to(v2)
            second = data_file_fingerprint(link)
            self.assertNotEqual(first, second)

            with self.assertRaises(FileNotFoundError):
                data_file_fingerprint(Path(root) / "missing.jsonl")
            with self.assertRaisesRegex(ValueError, "regular file"):
                data_file_fingerprint(root)
            for bad_window in (0, -4, True):
                with self.assertRaisesRegex(ValueError, "window_bytes"):
                    data_file_fingerprint(v1, window_bytes=bad_window)


class TokenizedCacheKeyAndGeneratorTest(unittest.TestCase):
    def test_cache_key_tracks_all_tokenization_inputs(self):
        tok_a = SimpleNamespace(
            chat_template="{% for m in messages %}{{ m }}{% endfor %}"
        )
        tok_b = SimpleNamespace(chat_template="different")
        base_kwargs = dict(
            data_path="train.jsonl",
            file_fingerprint="fp-1",
            target_model_path="org/model",
            chat_template="qwen",
            tokenizer=tok_a,
            max_length=2048,
            is_preformatted=False,
            train_only_last_turn=False,
            preselected_samples=None,
            shuffle_seed=42,
        )
        baseline = tokenized_dataset_cache_key(**base_kwargs)
        self.assertEqual(baseline, tokenized_dataset_cache_key(**base_kwargs))

        mutations = [
            {"file_fingerprint": "fp-2"},
            {"tokenizer": tok_b},
            {"tokenizer": None},
            {"chat_template": "llama3"},
            {"max_length": 4096},
            {"is_preformatted": True},
            {"train_only_last_turn": True},
            {"preselected_samples": 100},
            {"shuffle_seed": 7},
            {"shuffle_seed": None},
            {"extra": {"strategy": "dflash"}},
        ]
        for update in mutations:
            with self.subTest(update=update):
                self.assertNotEqual(
                    baseline,
                    tokenized_dataset_cache_key(**{**base_kwargs, **update}),
                )

        # Mapping chat_templates hash canonically regardless of insertion order.
        map_tok_1 = SimpleNamespace(chat_template={"a": "1", "b": "2"})
        map_tok_2 = SimpleNamespace(chat_template={"b": "2", "a": "1"})
        self.assertEqual(
            tokenizer_chat_template_hash(map_tok_1),
            tokenizer_chat_template_hash(map_tok_2),
        )

    def test_build_eagle3_dataset_from_jsonl_reloads_when_fingerprint_changes(self):
        from tokenizers import AddedToken, Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import WhitespaceSplit
        from transformers import PreTrainedTokenizerFast

        from specforge.data.preprocessing import build_eagle3_dataset_from_jsonl

        vocab = {
            "<unk>": 0,
            "<|im_start|>": 1,
            "<|im_end|>": 2,
            "system": 3,
            "user": 4,
            "assistant": 5,
            "Capital?": 6,
            "Paris": 7,
            "Berlin": 8,
            "\n": 9,
        }
        tok_obj = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
        tok_obj.pre_tokenizer = WhitespaceSplit()
        tok_obj.add_special_tokens(
            [AddedToken("<|im_start|>"), AddedToken("<|im_end|>")]
        )
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=tok_obj,
            unk_token="<unk>",
            eos_token="<|im_end|>",
            pad_token="<|im_end|>",
        )
        tokenizer.chat_template = (
            "{% for m in messages %}<|im_start|>{{ m['role'] }}\n"
            "{{ m['content'] }}<|im_end|>\n{% endfor %}"
        )

        with tempfile.TemporaryDirectory() as root:
            data_path = Path(root) / "conversations.jsonl"
            cache_dir = Path(root) / "processed_cache"

            def write_city(city: str) -> str:
                row = {
                    "id": "0",
                    "conversations": [
                        {"role": "user", "content": "Capital?"},
                        {"role": "assistant", "content": city},
                    ],
                }
                data_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
                return tokenized_dataset_cache_key(
                    data_path=data_path,
                    file_fingerprint=data_file_fingerprint(data_path),
                    target_model_path="test/model",
                    chat_template="qwen",
                    tokenizer=tokenizer,
                    max_length=64,
                )

            key_first = write_city("Paris")
            ds_first = build_eagle3_dataset_from_jsonl(
                data_path,
                tokenizer=tokenizer,
                chat_template="qwen",
                max_length=64,
                num_proc=1,
                cache_dir=cache_dir,
                cache_key=key_first,
            )
            self.assertIn(vocab["Paris"], ds_first[0]["input_ids"].flatten().tolist())
            self.assertNotIn(
                vocab["Berlin"], ds_first[0]["input_ids"].flatten().tolist()
            )

            key_second = write_city("Berlin")
            self.assertNotEqual(key_first, key_second)
            ds_second = build_eagle3_dataset_from_jsonl(
                data_path,
                tokenizer=tokenizer,
                chat_template="qwen",
                max_length=64,
                num_proc=1,
                cache_dir=cache_dir,
                cache_key=key_second,
            )
            self.assertIn(vocab["Berlin"], ds_second[0]["input_ids"].flatten().tolist())
            self.assertNotIn(
                vocab["Paris"], ds_second[0]["input_ids"].flatten().tolist()
            )

    def test_build_eagle3_dataset_fingerprint_is_deterministic_across_hash_seeds(self):
        import subprocess
        import sys

        repo_root = str(Path(__file__).resolve().parents[2])
        script = r"""
import json
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast
from specforge.data.preprocessing import _accepted_dataset_columns, build_eagle3_dataset
from specforge.data.template import TEMPLATE_REGISTRY

vocab = {
    "<unk>": 0, "<|im_start|>": 1, "<|im_end|>": 2,
    "system": 3, "user": 4, "assistant": 5, "hello": 6, "world": 7, "\n": 8,
}
tokenizer = PreTrainedTokenizerFast(
    tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")),
    unk_token="<unk>",
    eos_token="<|im_end|>",
    pad_token="<|im_end|>",
)
tokenizer.chat_template = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n"
    "{{ m['content'] }}<|im_end|>\n{% endfor %}"
)
raw = Dataset.from_list([
    {
        "conversations": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "world"},
        ]
    }
])
processed = build_eagle3_dataset(
    dataset=raw,
    tokenizer=tokenizer,
    chat_template="qwen",
    max_length=64,
    num_proc=1,
    minimum_valid_tokens=1,
)
cols = {
    name: _accepted_dataset_columns(TEMPLATE_REGISTRY.get(name))
    for name in ("qwen", "deepseek-v4", "qwen4")
}
print(json.dumps({"fingerprint": processed._fingerprint, "cols": cols}, sort_keys=True))
"""
        outputs = []
        for seed in ("1", "2", "999"):
            env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": repo_root}
            out = subprocess.check_output(
                [sys.executable, "-c", script], env=env, text=True
            ).strip()
            outputs.append(json.loads(out.splitlines()[-1]))

        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[0], outputs[2])
        for cols in outputs[0]["cols"].values():
            self.assertEqual(cols, sorted(cols))
            self.assertGreater(len(cols), 1)

    def test_jsonl_cache_reused_across_pythonhashseed_with_partial_loss_mask_filter(
        self,
    ):
        import subprocess
        import sys

        repo_root = str(Path(__file__).resolve().parents[2])
        script = r"""
import functools
import json
import sys
from pathlib import Path
from unittest import mock

from specforge.data.cache import data_file_fingerprint, tokenized_dataset_cache_key
from specforge.data.loss_mask import has_valid_anchor
from specforge.data.preprocessing import build_eagle3_dataset_from_jsonl
from tests.test_data.test_jsonl_sharding import _make_word_tokenizer

mode = sys.argv[1]
root = Path(sys.argv[2])
data_path = root / "rank_shared.jsonl"
cache_dir = root / "processed_dataset"
tokenizer = _make_word_tokenizer()

if mode == "build":
    rows = [
        {
            "conversations": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "world ok done"},
            ]
        },
        {
            "conversations": [
                {"role": "user", "content": "run"},
                {"role": "assistant", "content": "bash edit done"},
            ]
        },
        {
            "conversations": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "no"},
            ]
        },
    ] * 30
    with open(data_path, "w", encoding="utf-8") as stream:
        for idx, row in enumerate(rows):
            stream.write(json.dumps({**row, "pad": f"{idx}-" + ("x" * 1200)}) + "\n")

loss_filter = functools.partial(has_valid_anchor, min_anchor=1, anchor_span=3)
cache_key = tokenized_dataset_cache_key(
    data_path=data_path,
    file_fingerprint=data_file_fingerprint(data_path),
    target_model_path="test/model",
    chat_template="qwen",
    tokenizer=tokenizer,
    max_length=32,
    extra={"strategy": "dflash"},
)

ctx = (
    mock.patch(
        "specforge.data.preprocessing.iter_json_shard_records",
        side_effect=AssertionError("peer rank missed rank-0 cache across PYTHONHASHSEED"),
    )
    if mode == "reuse"
    else mock.MagicMock()
)
with ctx:
    ds = build_eagle3_dataset_from_jsonl(
        data_path,
        tokenizer=tokenizer,
        chat_template="qwen",
        max_length=32,
        shuffle_seed=42,
        num_proc=2,
        cache_dir=cache_dir,
        cache_key=cache_key,
        loss_mask_filter=loss_filter,
    )
print(json.dumps([row["input_ids"].flatten().tolist() for row in ds]))
"""
        with tempfile.TemporaryDirectory() as root:
            env_rank0 = {**os.environ, "PYTHONHASHSEED": "111", "PYTHONPATH": repo_root}
            out_rank0 = subprocess.check_output(
                [sys.executable, "-c", script, "build", root],
                env=env_rank0,
                text=True,
            ).strip()
            rows_rank0 = json.loads(out_rank0.splitlines()[-1])
            self.assertEqual(len(rows_rank0), 60)

            env_rank1 = {**os.environ, "PYTHONHASHSEED": "999", "PYTHONPATH": repo_root}
            out_rank1 = subprocess.check_output(
                [sys.executable, "-c", script, "reuse", root],
                env=env_rank1,
                text=True,
            ).strip()
            rows_rank1 = json.loads(out_rank1.splitlines()[-1])
            self.assertEqual(rows_rank0, rows_rank1)


if __name__ == "__main__":
    unittest.main()
