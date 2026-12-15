"""Tests for byte-range line-aligned JSONL sharding and one-stage tokenization."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import datasets
from tokenizers import AddedToken, Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from specforge.data.cache import data_file_fingerprint, tokenized_dataset_cache_key
from specforge.data.jsonl import iter_json_shard_records, plan_json_shards
from specforge.data.preprocessing import (
    build_eagle3_dataset,
    build_eagle3_dataset_from_jsonl,
)
from specforge.data.prompt_builder import prepare_prompt_tasks

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_word_tokenizer() -> PreTrainedTokenizerFast:
    words = [
        "<unk>",
        "<|im_start|>",
        "<|im_end|>",
        "system",
        "user",
        "assistant",
        "tool",
        "hello",
        "world",
        "run",
        "bash",
        "edit",
        "ok",
        "done",
        "\n",
    ]
    vocab = {word: idx for idx, word in enumerate(words)}
    tok_obj = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = WhitespaceSplit()
    tok_obj.add_special_tokens([AddedToken("<|im_start|>"), AddedToken("<|im_end|>")])
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        unk_token="<unk>",
        eos_token="<|im_end|>",
        pad_token="<|im_end|>",
    )
    tokenizer.chat_template = (
        "{% if tools %}<|im_start|>system\n"
        "{% for t in tools %}{{ t['function']['name'] }}\n{% endfor %}<|im_end|>\n{% endif %}"
        "{% for m in messages %}<|im_start|>{{ m['role'] }}\n"
        "{{ m.get('content', '') }}<|im_end|>\n{% endfor %}"
    )
    return tokenizer


class JsonlByteShardingTest(unittest.TestCase):
    def test_import_stays_stdlib_only(self):
        code = (
            "import sys, specforge.data.jsonl; "
            "loaded = {m for m in ('torch', 'transformers', 'datasets') if m in sys.modules}; "
            "assert not loaded, loaded"
        )
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
        subprocess.run(
            [sys.executable, "-c", code], cwd=str(REPO_ROOT), env=env, check=True
        )

    def test_fine_grained_byte_boundaries_preserve_exact_record_bijection(self):
        records = [
            {"id": 0, "text": "UTF-8 BOM start"},
            {"id": 1, "text": "中文多字节字符边界测试：北京天气晴朗"},
            {"id": 2, "text": "embedded\nnewlines\r\nand\\slashes"},
            {"id": 3, "text": "short"},
            {"id": 4, "text": "giant-" + ("多核切片" * 60)},
            {"id": 5, "text": "after-giant-line"},
        ]
        line_endings = ["\n", "\r\n", "\n", "\r\n", "\n", "\n"]

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "mixed.jsonl"
            raw_chunks = [b"\xef\xbb\xbf"]
            for rec, ending in zip(records, line_endings):
                raw_chunks.append(
                    (json.dumps(rec, ensure_ascii=False) + ending).encode("utf-8")
                )
                raw_chunks.append(b"   \r\n")
            payload = b"".join(raw_chunks)
            path.write_bytes(payload)

            # Sweep shard granularities from 1 byte to 37 bytes so split points land
            # on \n, immediately after \n, between \r and \n, inside UTF-8 BOM,
            # inside 3-byte Chinese UTF-8 sequences, and inside the giant line
            # (creating multiple empty shards).
            for min_bytes in (1, 2, 3, 5, 7, 13, 29, 37):
                with self.subTest(min_bytes=min_bytes):
                    shards = plan_json_shards(
                        path,
                        min_shard_bytes=min_bytes,
                        target_shard_bytes=min_bytes,
                        base_virtual_shards=max(1, len(payload) // min_bytes),
                    )
                    reconstructed = [
                        rec
                        for shard in shards
                        for rec in iter_json_shard_records(shard)
                    ]
                    self.assertEqual(reconstructed, records)

    def test_empty_whitespace_and_json_array_files(self):
        with tempfile.TemporaryDirectory() as root:
            empty_path = Path(root) / "empty.jsonl"
            empty_path.write_bytes(b"")
            self.assertEqual(plan_json_shards(empty_path), [])

            ws_path = Path(root) / "ws.jsonl"
            ws_path.write_bytes(b"\xef\xbb\xbf  \n\r\n\t ")
            self.assertEqual(plan_json_shards(ws_path), [])

            arr_path = Path(root) / "arr.json"
            items = [{"id": 1}, {"id": 2}, {"id": 3}]
            arr_path.write_bytes(
                b"\xef\xbb\xbf\n" + json.dumps(items, indent=2).encode("utf-8")
            )
            shards = plan_json_shards(arr_path, max_records=2)
            self.assertEqual(len(shards), 1)
            self.assertEqual(
                list(iter_json_shard_records(shards[0])), [{"id": 1}, {"id": 2}]
            )

            for bad_cap in (0, -3, True):
                with self.assertRaisesRegex(ValueError, "max_records"):
                    plan_json_shards(arr_path, max_records=bad_cap)


class OneStageShardedTokenizationTest(unittest.TestCase):
    def test_ingests_heterogeneous_tools_across_10mb_boundary_that_crashes_pyarrow(
        self,
    ):
        tokenizer = _make_word_tokenizer()
        plain_row = (
            json.dumps(
                {
                    "conversations": [
                        {"role": "user", "content": "hello"},
                        {"role": "assistant", "content": "world ok"},
                    ],
                    "metadata_pad": "x" * 3600,
                }
            )
            + "\n"
        )
        tool_row_bash = (
            json.dumps(
                {
                    "conversations": [
                        {"role": "user", "content": "run"},
                        {
                            "role": "assistant",
                            "content": "ok",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "bash",
                                        "arguments": {"cmd": "ls", "timeout": 5},
                                    },
                                }
                            ],
                        },
                    ],
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "bash",
                                "parameters": {
                                    "type": "object",
                                    "properties": {
                                        "cmd": {"type": "string"},
                                        "timeout": {"type": "integer"},
                                    },
                                },
                            },
                        }
                    ],
                }
            )
            + "\n"
        )
        tool_row_edit = (
            json.dumps(
                {
                    "conversations": [
                        {"role": "user", "content": "edit"},
                        {"role": "assistant", "content": "done"},
                    ],
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "edit",
                                "parameters": {
                                    "type": "object",
                                    "properties": {
                                        "file_path": {"type": "string"},
                                        "replace_all": {"type": "boolean"},
                                    },
                                },
                            },
                        }
                    ],
                    "extra_unstructured_meta": {"nested": [1, "two"]},
                }
            )
            + "\n"
        )

        # Exceed PyArrow's default 10 MiB block_size before introducing new tool schemas.
        num_plain = (11 * 1024 * 1024) // len(plain_row) + 10
        with tempfile.TemporaryDirectory() as root:
            data_path = Path(root) / "hetero_agent.jsonl"
            with open(data_path, "w", encoding="utf-8") as stream:
                for _ in range(num_plain):
                    stream.write(plain_row)
                for _ in range(25):
                    stream.write(tool_row_bash)
                    stream.write(tool_row_edit)

            # Confirm raw PyArrow load_dataset("json") fails on this exact file.
            with self.assertRaises(datasets.exceptions.DatasetGenerationError):
                datasets.load_dataset(
                    "json",
                    data_files=str(data_path),
                    split="train",
                    cache_dir=str(Path(root) / "raw_hf_cache"),
                )

            expected_total = num_plain + 50

            # Offline entry point succeeds across multiple worker processes.
            ds = build_eagle3_dataset_from_jsonl(
                data_path,
                tokenizer=tokenizer,
                chat_template="qwen",
                max_length=64,
                num_proc=4,
                shuffle_seed=None,
            )
            self.assertEqual(len(ds), expected_total)
            self.assertEqual(ds[0]["input_ids"].ndim, 2)
            self.assertEqual(ds[0]["input_ids"].shape[0], 1)

            # Last 50 rows carry tool schemas ("bash" / "edit") rendered into system tokens.
            bash_id = tokenizer.get_vocab()["bash"]
            edit_id = tokenizer.get_vocab()["edit"]
            self.assertIn(bash_id, ds[num_plain]["input_ids"].flatten().tolist())
            self.assertIn(edit_id, ds[num_plain + 1]["input_ids"].flatten().tolist())

            # Online prompt_builder entry point also succeeds on the same file.
            prompts = prepare_prompt_tasks(
                data_path,
                tokenizer=tokenizer,
                chat_template="qwen",
                max_length=64,
                is_preformatted=False,
                train_only_last_turn=False,
                cache_dir=None,
                cache_key=None,
                num_proc=4,
                min_loss_tokens=1,
            )
            self.assertEqual(len(prompts), expected_total)

    def test_matches_in_memory_build_eagle3_dataset_and_reuses_cache_across_num_proc(
        self,
    ):
        tokenizer = _make_word_tokenizer()
        rows = [
            {
                "conversations": [
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "world ok"},
                ]
            },
            {
                "conversations": [
                    {"role": "user", "content": "run"},
                    {"role": "assistant", "content": "done"},
                ]
            },
        ] * 40

        with tempfile.TemporaryDirectory() as root:
            data_path = Path(root) / "sample.jsonl"
            cache_dir = Path(root) / "tok_cache"
            # Pad file past 128 KiB so multiple virtual shards are exercised.
            with open(data_path, "w", encoding="utf-8") as stream:
                for idx, row in enumerate(rows):
                    stream.write(
                        json.dumps({**row, "pad": f"{idx}-" + ("x" * 1800)}) + "\n"
                    )

            in_mem = datasets.Dataset.from_list(rows)
            ref = build_eagle3_dataset(
                in_mem,
                tokenizer=tokenizer,
                chat_template="qwen",
                max_length=32,
                shuffle_seed=None,
                num_proc=1,
            )

            cache_key = tokenized_dataset_cache_key(
                data_path=data_path,
                file_fingerprint=data_file_fingerprint(data_path),
                target_model_path="test/model",
                chat_template="qwen",
                tokenizer=tokenizer,
                max_length=32,
                shuffle_seed=0,
            )
            built = build_eagle3_dataset_from_jsonl(
                data_path,
                tokenizer=tokenizer,
                chat_template="qwen",
                max_length=32,
                shuffle_seed=None,
                num_proc=4,
                cache_dir=cache_dir,
                cache_key=cache_key,
            )
            self.assertEqual(len(built), len(ref))
            for i in range(len(ref)):
                self.assertEqual(
                    built[i]["input_ids"].tolist(), ref[i]["input_ids"].tolist()
                )
                self.assertEqual(
                    built[i]["loss_mask"].tolist(), ref[i]["loss_mask"].tolist()
                )

            # Warm reload with a DIFFERENT num_proc must hit the disk cache without
            # re-reading or re-tokenizing any shard.
            with mock.patch(
                "specforge.data.preprocessing.iter_json_shard_records",
                side_effect=AssertionError("expected warm cache hit"),
            ):
                warm = build_eagle3_dataset_from_jsonl(
                    data_path,
                    tokenizer=tokenizer,
                    chat_template="qwen",
                    max_length=32,
                    shuffle_seed=None,
                    num_proc=1,
                    cache_dir=cache_dir,
                    cache_key=cache_key,
                )
            self.assertEqual(len(warm), len(built))

    def test_forwards_template_extra_columns_when_only_some_shards_set_them(self):
        from tests.test_data.test_parser_and_preprocessing_contracts import (
            _offline_hf_tokenizer,
        )

        muse_jinja = (
            Path(__file__).parent / "fixtures" / "muse_spark_chat_template.jinja"
        ).read_text(encoding="utf-8")
        muse_tok = _offline_hf_tokenizer(muse_jinja)

        plain_conv = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ]
        with tempfile.TemporaryDirectory() as root:
            data_path = Path(root) / "muse_mixed.jsonl"
            with open(data_path, "w", encoding="utf-8") as stream:
                # Shard 0 rows omit optional Muse columns.
                for i in range(40):
                    stream.write(
                        json.dumps({"conversations": plain_conv, "pad": "a" * 2000})
                        + "\n"
                    )
                # Later shard rows include Muse current_date / cutoff_date columns.
                stream.write(
                    json.dumps(
                        {
                            "conversations": plain_conv,
                            "current_date": "2020-01-01",
                            "cutoff_date": "2019-12-31",
                        }
                    )
                    + "\n"
                )

            ds = build_eagle3_dataset_from_jsonl(
                data_path,
                tokenizer=muse_tok,
                chat_template="muse",
                max_length=4096,
                shuffle_seed=None,
                num_proc=2,
            )
            self.assertEqual(len(ds), 41)
            last_decoded = "".join(
                muse_tok.decode([tid]) for tid in ds[40]["input_ids"][0].tolist()
            )
            self.assertIn("Current date: 2020-01-01.", last_decoded)
            self.assertIn("Knowledge cutoff: 2019-12-31.", last_decoded)


if __name__ == "__main__":
    unittest.main()
