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
from specforge.data.jsonl import (
    iter_json_records,
    iter_json_shard_records,
    peek_first_json_record,
    plan_json_shards,
)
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
            for param in (
                "min_shard_bytes",
                "target_shard_bytes",
                "base_virtual_shards",
            ):
                for bad_val in (0, -1, True):
                    with self.assertRaisesRegex(ValueError, param):
                        plan_json_shards(arr_path, **{param: bad_val})

            # Non-ASCII Unicode whitespace-only lines must be skipped identically by
            # _capped_jsonl_end_offset and iter_json_shard_records.
            unicode_ws_path = Path(root) / "unicode_ws.jsonl"
            unicode_ws_path.write_text(
                "\u3000\n"
                + json.dumps({"id": 7})
                + "\n"
                + json.dumps({"id": 8})
                + "\n",
                encoding="utf-8",
            )
            capped_shards = plan_json_shards(unicode_ws_path, max_records=1)
            self.assertEqual(
                [rec for s in capped_shards for rec in iter_json_shard_records(s)],
                [{"id": 7}],
            )

            # Bounded JSON-array peeking & capping must not read corrupt tail past max_records.
            capped_arr = Path(root) / "capped_arr.json"
            capped_arr.write_bytes(
                b'\xef\xbb\xbf[\n  {"id": 1},\n  ' + (b"x" * 131072) + b"BROKEN"
            )
            self.assertEqual(peek_first_json_record(capped_arr), {"id": 1})
            self.assertEqual(
                list(iter_json_records(capped_arr, max_records=1)),
                [(f"{capped_arr}:1", {"id": 1})],
            )
            with self.assertRaisesRegex(ValueError, "invalid JSON array"):
                list(iter_json_records(capped_arr))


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

    def test_spawn_multiprocessing_tokenizes_and_reuses_cache_across_num_proc(self):
        script = """
import json
import tempfile
from pathlib import Path
from unittest import mock
import multiprocess

multiprocess.set_start_method("spawn", force=True)

from specforge.data.cache import data_file_fingerprint, tokenized_dataset_cache_key
from specforge.data.preprocessing import (
    _uses_fork_multiprocessing,
    build_eagle3_dataset_from_jsonl,
)
from tests.test_data.test_jsonl_sharding import _make_word_tokenizer

assert not _uses_fork_multiprocessing()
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
    data_path = Path(root) / "spawn_sample.jsonl"
    cache_dir = Path(root) / "spawn_cache"
    with open(data_path, "w", encoding="utf-8") as stream:
        for idx, row in enumerate(rows):
            stream.write(json.dumps({**row, "pad": f"{idx}-" + ("x" * 1800)}) + "\\n")

    import dill

    cache_key = tokenized_dataset_cache_key(
        data_path=data_path,
        file_fingerprint=data_file_fingerprint(data_path),
        target_model_path="test/model",
        chat_template="qwen",
        tokenizer=tokenizer,
        max_length=32,
    )
    cold = build_eagle3_dataset_from_jsonl(
        data_path,
        tokenizer=tokenizer,
        chat_template="qwen",
        max_length=32,
        shuffle_seed=None,
        num_proc=2,
        cache_dir=cache_dir,
        cache_key=cache_key,
    )
    assert len(cold) == len(rows)

    with (
        mock.patch(
            "specforge.data.preprocessing.iter_json_shard_records",
            side_effect=AssertionError("expected warm cache hit under spawn"),
        ),
        mock.patch.object(
            dill,
            "dump",
            side_effect=AssertionError("dill.dump must not run on warm spawn cache hit"),
        ),
    ):
        warm = build_eagle3_dataset_from_jsonl(
            data_path,
            tokenizer=tokenizer,
            chat_template="qwen",
            max_length=32,
            shuffle_seed=None,
            num_proc=2,
            cache_dir=cache_dir,
            cache_key=cache_key,
        )
    assert len(warm) == len(cold)
    for i in range(len(cold)):
        assert warm[i]["input_ids"].tolist() == cold[i]["input_ids"].tolist()
        assert warm[i]["loss_mask"].tolist() == cold[i]["loss_mask"].tolist()
"""
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
        subprocess.run(
            [sys.executable, "-c", script], cwd=str(REPO_ROOT), env=env, check=True
        )

    def test_preformatted_jsonl_matches_in_memory_and_validates_text_column(self):
        tokenizer = _make_word_tokenizer()
        valid_texts = [
            "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\nworld ok<|im_end|>\n",
            "<|im_start|>user\nrun<|im_end|>\n<|im_start|>assistant\nbash done<|im_end|>\n",
        ] * 35

        with tempfile.TemporaryDirectory() as root:
            data_path = Path(root) / "preformatted.jsonl"
            with open(data_path, "w", encoding="utf-8") as stream:
                # Include an empty text record to verify empty-source skipping parity.
                stream.write(json.dumps({"text": "", "pad": "x" * 2000}) + "\n")
                for idx, text in enumerate(valid_texts):
                    stream.write(
                        json.dumps({"text": text, "pad": f"{idx}-" + ("x" * 2000)})
                        + "\n"
                    )

            in_mem = datasets.Dataset.from_list(
                [{"text": ""}] + [{"text": t} for t in valid_texts]
            )
            ref = build_eagle3_dataset(
                in_mem,
                tokenizer=tokenizer,
                chat_template="qwen",
                max_length=64,
                is_preformatted=True,
                shuffle_seed=None,
                num_proc=1,
            )
            built = build_eagle3_dataset_from_jsonl(
                data_path,
                tokenizer=tokenizer,
                chat_template="qwen",
                max_length=64,
                is_preformatted=True,
                shuffle_seed=None,
                num_proc=2,
            )
            self.assertEqual(len(built), len(valid_texts))
            self.assertEqual(len(built), len(ref))
            for i in range(len(ref)):
                self.assertEqual(
                    built[i]["input_ids"].tolist(), ref[i]["input_ids"].tolist()
                )
                self.assertEqual(
                    built[i]["loss_mask"].tolist(), ref[i]["loss_mask"].tolist()
                )

            missing_text_path = Path(root) / "missing_text.jsonl"
            missing_text_path.write_text(
                json.dumps({"conversations": []}) + "\n", encoding="utf-8"
            )
            with self.assertRaises(datasets.exceptions.DatasetGenerationError) as ctx:
                build_eagle3_dataset_from_jsonl(
                    missing_text_path,
                    tokenizer=tokenizer,
                    chat_template="qwen",
                    max_length=64,
                    is_preformatted=True,
                    num_proc=1,
                )
            self.assertIsInstance(ctx.exception.__cause__, ValueError)
            self.assertIn("Expected 'text' column", str(ctx.exception.__cause__))

    def test_multiprocess_fused_filters_and_fail_fast_malformed_tools(self):
        from specforge.data.loss_mask import has_consecutive_supervised_tokens

        tokenizer = _make_word_tokenizer()
        short_row = {
            "conversations": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "ok"},
            ]
        }
        long_row = {
            "conversations": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "world run bash edit done"},
            ]
        }
        mixed_rows = [short_row, long_row] * 40

        with tempfile.TemporaryDirectory() as root:
            data_path = Path(root) / "filtered.jsonl"
            cache_dir = Path(root) / "filtered_cache"
            with open(data_path, "w", encoding="utf-8") as stream:
                for idx, row in enumerate(mixed_rows):
                    stream.write(
                        json.dumps({**row, "pad": f"{idx}-" + ("x" * 1800)}) + "\n"
                    )

            in_mem = datasets.Dataset.from_list(mixed_rows)
            ref = build_eagle3_dataset(
                in_mem,
                tokenizer=tokenizer,
                chat_template="qwen",
                max_length=64,
                shuffle_seed=None,
                num_proc=1,
                minimum_valid_tokens=5,
                loss_mask_filter=has_consecutive_supervised_tokens,
            )
            cache_key = tokenized_dataset_cache_key(
                data_path=data_path,
                file_fingerprint=data_file_fingerprint(data_path),
                target_model_path="test/model",
                chat_template="qwen",
                tokenizer=tokenizer,
                max_length=64,
                shuffle_seed=0,
            )
            built = build_eagle3_dataset_from_jsonl(
                data_path,
                tokenizer=tokenizer,
                chat_template="qwen",
                max_length=64,
                shuffle_seed=None,
                num_proc=3,
                cache_dir=cache_dir,
                cache_key=cache_key,
                minimum_valid_tokens=5,
                loss_mask_filter=has_consecutive_supervised_tokens,
            )
            self.assertEqual(len(built), 40)
            self.assertEqual(len(built), len(ref))
            for i in range(len(ref)):
                self.assertEqual(
                    built[i]["input_ids"].tolist(), ref[i]["input_ids"].tolist()
                )
                self.assertEqual(
                    built[i]["loss_mask"].tolist(), ref[i]["loss_mask"].tolist()
                )

            with mock.patch(
                "specforge.data.preprocessing.iter_json_shard_records",
                side_effect=AssertionError(
                    "expected warm cache hit for filtered dataset"
                ),
            ):
                warm = build_eagle3_dataset_from_jsonl(
                    data_path,
                    tokenizer=tokenizer,
                    chat_template="qwen",
                    max_length=64,
                    shuffle_seed=None,
                    num_proc=2,
                    cache_dir=cache_dir,
                    cache_key=cache_key,
                    minimum_valid_tokens=5,
                    loss_mask_filter=has_consecutive_supervised_tokens,
                )
            self.assertEqual(len(warm), 40)

            # Malformed tools fields must fail fast with ValueError instead of
            # silently degrading to tools=[].
            bad_tools_cases = [
                {"type": "function", "function": {"name": "bash"}},
                "{invalid json",
                json.dumps({"not": "a list"}),
                123,
            ]
            for idx, bad_tools in enumerate(bad_tools_cases):
                with self.subTest(bad_tools=bad_tools):
                    bad_path = Path(root) / f"bad_tools_{idx}.jsonl"
                    bad_path.write_text(
                        json.dumps({**long_row, "tools": bad_tools}) + "\n",
                        encoding="utf-8",
                    )
                    with self.assertRaises(
                        datasets.exceptions.DatasetGenerationError
                    ) as ctx:
                        build_eagle3_dataset_from_jsonl(
                            bad_path,
                            tokenizer=tokenizer,
                            chat_template="qwen",
                            max_length=64,
                            num_proc=1,
                        )
                    self.assertIsInstance(ctx.exception.__cause__, ValueError)

    def test_online_and_offline_preparation_reject_media(self):
        """The template would keep a placeholder and drop the media silently."""
        tokenizer = _make_word_tokenizer()
        reply = {"role": "assistant", "content": "ok done"}
        text = {"type": "text", "text": "hello"}
        media_messages = {
            "typed": {"role": "user", "content": [{"type": "image"}, text]},
            "openai": {
                "role": "user",
                "content": [text, {"type": "image_url", "image_url": {"url": "a.png"}}],
            },
            "untyped": {"role": "user", "content": [{"video": "a.mp4"}, text]},
            "audio": {"role": "user", "content": [{"type": "audio"}, text]},
        }
        with tempfile.TemporaryDirectory() as root:
            for name, message in media_messages.items():
                path = Path(root) / f"{name}.jsonl"
                path.write_text(
                    json.dumps({"conversations": [message, reply]}) + "\n",
                    encoding="utf-8",
                )
                preparations = {
                    "online": lambda: prepare_prompt_tasks(
                        path,
                        tokenizer,
                        chat_template="qwen",
                        max_length=64,
                        is_preformatted=False,
                        train_only_last_turn=False,
                        cache_dir=None,
                        cache_key=None,
                        num_proc=1,
                    ),
                    "offline": lambda: build_eagle3_dataset_from_jsonl(
                        path,
                        tokenizer=tokenizer,
                        chat_template="qwen",
                        max_length=64,
                        num_proc=1,
                    ),
                }
                for mode, prepare in preparations.items():
                    with self.subTest(name=name, mode=mode):
                        with self.assertRaises(
                            datasets.exceptions.DatasetGenerationError
                        ) as ctx:
                            prepare()
                        self.assertIn("text-only", str(ctx.exception.__cause__))

    def test_sharegpt_messages_fail_until_converted_by_prepare_data(self):
        from scripts import prepare_data

        tokenizer = _make_word_tokenizer()
        sharegpt_row = {
            "conversations": [
                {"from": "system", "value": "hello"},
                {"from": "human", "value": "hello"},
                {"from": "gpt", "value": "ok done"},
            ]
        }
        openai_row = {
            "conversations": [
                {"role": "system", "content": "hello"},
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "ok done"},
            ]
        }
        with tempfile.TemporaryDirectory() as root:
            raw_path = Path(root) / "sharegpt.jsonl"
            expected_path = Path(root) / "openai.jsonl"
            out_dir = Path(root) / "converted"
            raw_path.write_text(json.dumps(sharegpt_row) + "\n", encoding="utf-8")
            expected_path.write_text(json.dumps(openai_row) + "\n", encoding="utf-8")

            def run_both(target: Path):
                online = prepare_prompt_tasks(
                    target,
                    tokenizer,
                    chat_template="qwen",
                    max_length=64,
                    is_preformatted=False,
                    train_only_last_turn=False,
                    cache_dir=None,
                    cache_key=None,
                    num_proc=1,
                )
                offline = build_eagle3_dataset_from_jsonl(
                    target,
                    tokenizer=tokenizer,
                    chat_template="qwen",
                    max_length=64,
                    num_proc=1,
                )
                return list(online), offline

            with self.assertRaises(datasets.exceptions.DatasetGenerationError) as ctx:
                run_both(raw_path)
            self.assertIsInstance(ctx.exception.__cause__, ValueError)
            self.assertIn("scripts/prepare_data.py", str(ctx.exception.__cause__))

            prepare_data.main(
                [
                    "--dataset",
                    "sharegpt",
                    "--data-path",
                    str(raw_path),
                    "--output-path",
                    str(out_dir),
                ]
            )
            converted_online, converted_offline = run_both(
                out_dir / "sharegpt_train.jsonl"
            )
            expected_online, expected_offline = run_both(expected_path)
            self.assertEqual(converted_online, expected_online)
            self.assertEqual(
                converted_offline[0]["input_ids"].tolist(),
                expected_offline[0]["input_ids"].tolist(),
            )

    def test_uncached_equal_length_rewrite_never_returns_stale_tokens_or_leaks_hf_cache(
        self,
    ):
        from datasets import config as datasets_config

        tokenizer = _make_word_tokenizer()
        vocab = tokenizer.get_vocab()
        with tempfile.TemporaryDirectory() as root:
            isolated_hf_cache = Path(root) / "isolated_hf_cache"
            isolated_hf_cache.mkdir()
            data_path = Path(root) / "uncached.jsonl"

            def write_word(word: str) -> int:
                payload = (
                    json.dumps(
                        {
                            "conversations": [
                                {"role": "user", "content": "hi"},
                                {"role": "assistant", "content": word},
                            ]
                        }
                    )
                    + "\n"
                ).encode("utf-8")
                data_path.write_bytes(payload)
                return len(payload)

            with (
                mock.patch.dict(
                    os.environ, {"HF_DATASETS_CACHE": str(isolated_hf_cache)}
                ),
                mock.patch.object(
                    datasets_config, "HF_DATASETS_CACHE", isolated_hf_cache
                ),
            ):
                size_first = write_word("world")
                first = build_eagle3_dataset_from_jsonl(
                    data_path,
                    tokenizer=tokenizer,
                    chat_template="qwen",
                    max_length=32,
                    shuffle_seed=None,
                    num_proc=1,
                    cache_dir=None,
                    cache_key=None,
                )
                self.assertEqual(first.cache_files, [])
                first_ids = first[0]["input_ids"].flatten().tolist()
                self.assertIn(vocab["world"], first_ids)
                self.assertNotIn(vocab["hello"], first_ids)

                # Rewrite in place with identical byte length ("world" -> "hello", 5 bytes)
                # while reusing the exact same tokenizer instance.
                size_second = write_word("hello")
                self.assertEqual(size_first, size_second)
                second = build_eagle3_dataset_from_jsonl(
                    data_path,
                    tokenizer=tokenizer,
                    chat_template="qwen",
                    max_length=32,
                    shuffle_seed=None,
                    num_proc=1,
                    cache_dir=None,
                    cache_key=None,
                )
                self.assertEqual(second.cache_files, [])
                second_ids = second[0]["input_ids"].flatten().tolist()
                self.assertIn(vocab["hello"], second_ids)
                self.assertNotIn(vocab["world"], second_ids)
                self.assertEqual(list(isolated_hf_cache.iterdir()), [])

    def test_post_filter_shuffle_seed_determinism_cache_reuse_and_thread_safety(self):
        from concurrent.futures import ThreadPoolExecutor

        tokenizer = _make_word_tokenizer()
        rows = [
            {
                "conversations": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "ok"},
                ]
            },
            {
                "conversations": [
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "world ok done"},
                ]
            },
            {
                "conversations": [
                    {"role": "user", "content": "run"},
                    {"role": "assistant", "content": "done"},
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
            {
                "conversations": [
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "bash world done"},
                ]
            },
        ]
        with tempfile.TemporaryDirectory() as root:
            data_path = Path(root) / "six_rows.jsonl"
            cache_dir = Path(root) / "cache"
            with open(data_path, "w", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps(row) + "\n")

            in_mem = build_eagle3_dataset(
                dataset=datasets.Dataset.from_list(rows),
                tokenizer=tokenizer,
                chat_template="qwen",
                max_length=32,
                shuffle_seed=42,
                num_proc=1,
                minimum_valid_tokens=3,
            )
            cache_key = tokenized_dataset_cache_key(
                data_path=data_path,
                file_fingerprint=data_file_fingerprint(data_path),
                target_model_path="test/model",
                chat_template="qwen",
                tokenizer=tokenizer,
                max_length=32,
            )
            seed_42 = build_eagle3_dataset_from_jsonl(
                data_path,
                tokenizer=tokenizer,
                chat_template="qwen",
                max_length=32,
                shuffle_seed=42,
                num_proc=2,
                cache_dir=cache_dir,
                cache_key=cache_key,
                minimum_valid_tokens=3,
            )
            self.assertEqual(len(seed_42), 3)
            self.assertEqual(
                [r["input_ids"].flatten().tolist() for r in seed_42],
                [r["input_ids"].flatten().tolist() for r in in_mem],
            )
            self.assertEqual(
                [r["loss_mask"].flatten().tolist() for r in seed_42],
                [r["loss_mask"].flatten().tolist() for r in in_mem],
            )

            # Changing shuffle_seed must reuse the unshuffled tokenization cache
            # without re-reading JSON shards, and concurrent callers sharing the
            # same cache_key/slot_key must remain thread-safe.
            with mock.patch(
                "specforge.data.preprocessing.iter_json_shard_records",
                side_effect=AssertionError(
                    "expected unshuffled cache hit across seeds"
                ),
            ):
                seed_7 = build_eagle3_dataset_from_jsonl(
                    data_path,
                    tokenizer=tokenizer,
                    chat_template="qwen",
                    max_length=32,
                    shuffle_seed=7,
                    num_proc=2,
                    cache_dir=cache_dir,
                    cache_key=cache_key,
                    minimum_valid_tokens=3,
                )
                with ThreadPoolExecutor(max_workers=4) as pool:
                    concurrent = list(
                        pool.map(
                            lambda _: [
                                r["input_ids"].flatten().tolist()
                                for r in build_eagle3_dataset_from_jsonl(
                                    data_path,
                                    tokenizer=tokenizer,
                                    chat_template="qwen",
                                    max_length=32,
                                    shuffle_seed=42,
                                    num_proc=2,
                                    cache_dir=cache_dir,
                                    cache_key=cache_key,
                                    minimum_valid_tokens=3,
                                )
                            ],
                            range(4),
                        )
                    )

            expected_42 = [r["input_ids"].flatten().tolist() for r in seed_42]
            for res in concurrent:
                self.assertEqual(res, expected_42)
            self.assertEqual(
                sorted(r["input_ids"].flatten().tolist() for r in seed_7),
                sorted(expected_42),
            )

            with self.assertRaisesRegex(ValueError, "not found in TEMPLATE_REGISTRY"):
                build_eagle3_dataset_from_jsonl(
                    data_path,
                    tokenizer=tokenizer,
                    chat_template="nonexistent-template-xyz",
                    max_length=32,
                    num_proc=1,
                )


if __name__ == "__main__":
    unittest.main()
