import json
import os
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from specforge.data.loss_mask import has_consecutive_supervised_tokens
from specforge.data.prompt_builder import prepare_prompt_tasks


class _FakeDataset:
    def __init__(self, rows):
        self.rows = list(rows)
        self.getitem_calls = 0

    def __iter__(self):
        return iter(self.rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        self.getitem_calls += 1
        return self.rows[index]


def _write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")


class TestPreparePromptTasks(unittest.TestCase):
    def test_json_array_is_accepted(self):
        records = [
            {"input_ids": [1, 2], "loss_mask": [0, 1]},
            {"input_ids": [3, 4], "loss_mask": [1, 1]},
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "prompts.json")
            with open(path, "w", encoding="utf-8") as stream:
                json.dump(records, stream, indent=2)
            prompts = prepare_prompt_tasks(
                path,
                tokenizer=None,
                chat_template=None,
                max_length=8,
                is_preformatted=False,
                train_only_last_turn=False,
                cache_dir=None,
                cache_key=None,
                num_proc=1,
            )

        self.assertEqual(len(prompts), 2)
        self.assertEqual(prompts[1]["payload"]["input_ids"], [3, 4])

    def test_pre_tokenized_path_caps_before_filtering(self):
        records = [
            {"input_ids": [[1, 2, 3, 4]], "loss_mask": [[0, 1, 1, 1]]},
            {"input_ids": [5, 6], "loss_mask": [0, 0]},
            {"input_ids": [7, 8], "loss_mask": [1, 1]},
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "prompts.jsonl")
            _write_jsonl(path, records)

            prompts = prepare_prompt_tasks(
                path,
                tokenizer=object(),
                chat_template=None,
                max_length=3,
                is_preformatted=False,
                train_only_last_turn=False,
                cache_dir=None,
                cache_key=None,
                num_proc=1,
                min_loss_tokens=2,
                max_prompts=2,
            )

        self.assertEqual(
            prompts,
            [
                {"payload": {"input_ids": [1, 2, 3], "loss_mask": [0, 1, 1]}},
            ],
        )

    def test_algorithm_loss_mask_filter_applies_after_truncation(self):
        records = [
            {"input_ids": [1, 2, 3, 4, 5], "loss_mask": [1, 0, 0, 1, 1]},
            {"input_ids": [4, 5, 6, 7], "loss_mask": [0, 0, 1, 1]},
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "prompts.jsonl")
            _write_jsonl(path, records)

            prompts = prepare_prompt_tasks(
                path,
                tokenizer=None,
                chat_template=None,
                max_length=4,
                is_preformatted=False,
                train_only_last_turn=False,
                cache_dir=None,
                cache_key=None,
                num_proc=1,
                min_loss_tokens=2,
                max_prompts=2,
                loss_mask_filter=has_consecutive_supervised_tokens,
            )

        self.assertEqual(
            prompts,
            [{"payload": {"input_ids": [4, 5, 6, 7], "loss_mask": [0, 0, 1, 1]}}],
        )

    def test_raw_conversations_use_lazy_dataset_preprocessing(self):
        raw_rows = [
            {"conversations": [{"role": "user", "content": "one"}]},
            {"conversations": [{"role": "user", "content": "two"}]},
        ]
        processed_dataset = _FakeDataset(
            [
                {
                    "input_ids": [[10, 11, 12]],
                    "loss_mask": [[0, 1, 1]],
                    "attention_mask": [[1, 1, 1]],
                }
            ]
        )
        build_calls = []

        def fake_build_eagle3_dataset_from_jsonl(data_path, **kwargs):
            build_calls.append((data_path, kwargs))
            return processed_dataset

        fake_datasets = types.ModuleType("datasets")
        fake_preprocessing = types.ModuleType("specforge.data.preprocessing")
        fake_preprocessing.build_eagle3_dataset_from_jsonl = (
            fake_build_eagle3_dataset_from_jsonl
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "raw.jsonl")
            _write_jsonl(path, raw_rows)
            with patch.dict(
                sys.modules,
                {
                    "datasets": fake_datasets,
                    "specforge.data.preprocessing": fake_preprocessing,
                },
            ):
                prompts = prepare_prompt_tasks(
                    path,
                    tokenizer="tokenizer",
                    chat_template="text-template",
                    max_length=128,
                    is_preformatted=False,
                    train_only_last_turn=True,
                    cache_dir=tmp_dir,
                    cache_key="cache-key",
                    num_proc=3,
                    min_loss_tokens=2,
                    max_prompts=1,
                )

        self.assertEqual(processed_dataset.getitem_calls, 0)
        materialized_prompts = list(prompts)
        self.assertEqual(processed_dataset.getitem_calls, 1)
        self.assertEqual(
            materialized_prompts,
            [
                {
                    "payload": {
                        "input_ids": [10, 11, 12],
                        "loss_mask": [0, 1, 1],
                    }
                }
            ],
        )
        self.assertEqual(len(build_calls), 1)
        called_path, called_kwargs = build_calls[0]
        self.assertEqual(called_path, path)
        self.assertEqual(called_kwargs["max_records"], 1)
        self.assertEqual(called_kwargs["tokenizer"], "tokenizer")
        self.assertEqual(called_kwargs["chat_template"], "text-template")
        self.assertEqual(called_kwargs["minimum_valid_tokens"], 2)
        self.assertTrue(called_kwargs["train_only_last_turn"])

    def test_raw_conversations_forward_loss_mask_filter(self):
        raw_rows = [
            {"conversations": [{"role": "user", "content": "one"}]},
            {"conversations": [{"role": "user", "content": "two"}]},
        ]
        processed_dataset = _FakeDataset(
            [
                {
                    "input_ids": [[10, 11, 12]],
                    "loss_mask": [[0, 1, 1]],
                    "attention_mask": [[1, 1, 1]],
                }
            ]
        )
        build_calls = []

        def fake_build_eagle3_dataset_from_jsonl(data_path, **kwargs):
            build_calls.append((data_path, kwargs))
            return processed_dataset

        fake_datasets = types.ModuleType("datasets")
        fake_preprocessing = types.ModuleType("specforge.data.preprocessing")
        fake_preprocessing.build_eagle3_dataset_from_jsonl = (
            fake_build_eagle3_dataset_from_jsonl
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "raw.jsonl")
            _write_jsonl(path, raw_rows)
            with patch.dict(
                sys.modules,
                {
                    "datasets": fake_datasets,
                    "specforge.data.preprocessing": fake_preprocessing,
                },
            ):
                prompts = prepare_prompt_tasks(
                    path,
                    tokenizer="tokenizer",
                    chat_template="text-template",
                    max_length=128,
                    is_preformatted=False,
                    train_only_last_turn=True,
                    cache_dir=tmp_dir,
                    cache_key="cache-key",
                    num_proc=3,
                    min_loss_tokens=2,
                    max_prompts=1,
                    loss_mask_filter=has_consecutive_supervised_tokens,
                )

        self.assertEqual(len(build_calls), 1)
        _, called_kwargs = build_calls[0]
        self.assertIs(
            called_kwargs["loss_mask_filter"], has_consecutive_supervised_tokens
        )
        self.assertEqual(called_kwargs["max_records"], 1)
        self.assertEqual(len(prompts), 1)

    def test_input_cap_is_consistent_across_formats_and_filters(self):
        token_rows = [
            {"input_ids": [10, 11, 12], "loss_mask": [0, 0, 0]},
            {"input_ids": [20, 21, 22], "loss_mask": [1, 0, 1]},
            {"input_ids": [30, 31, 32], "loss_mask": [0, 1, 1]},
        ]
        raw_rows = [
            {"conversations": [{"role": "user", "content": str(index)}]}
            for index in range(len(token_rows))
        ]
        fake_datasets = types.ModuleType("datasets")
        fake_preprocessing = types.ModuleType("specforge.data.preprocessing")

        def fake_build_eagle3_dataset_from_jsonl(data_path, **kwargs):
            with open(data_path, encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream if line.strip()]
            if kwargs["max_records"] is not None:
                rows = rows[: kwargs["max_records"]]
            accepted = []
            for row in rows:
                index = int(row["conversations"][0]["content"])
                tokens = token_rows[index]
                mask = tokens["loss_mask"]
                if sum(mask) < kwargs["minimum_valid_tokens"]:
                    continue
                predicate = kwargs["loss_mask_filter"]
                if predicate is None or predicate(mask):
                    accepted.append(tokens)
            return _FakeDataset(accepted)

        fake_preprocessing.build_eagle3_dataset_from_jsonl = (
            fake_build_eagle3_dataset_from_jsonl
        )
        cases = [
            (None, None, [1, 2]),
            (None, 0, [1, 2]),
            (None, 1, []),
            (None, 2, [1]),
            (None, 3, [1, 2]),
            (None, 5, [1, 2]),
            (has_consecutive_supervised_tokens, None, [2]),
            (has_consecutive_supervised_tokens, 0, [2]),
            (has_consecutive_supervised_tokens, 1, []),
            (has_consecutive_supervised_tokens, 2, []),
            (has_consecutive_supervised_tokens, 3, [2]),
            (has_consecutive_supervised_tokens, 5, [2]),
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            for raw in (False, True):
                path = os.path.join(tmp_dir, "prompts.jsonl")
                _write_jsonl(path, raw_rows if raw else token_rows)
                for predicate, limit, expected_indices in cases:
                    with self.subTest(raw=raw, predicate=predicate, limit=limit):
                        with patch.dict(
                            sys.modules,
                            {
                                "datasets": fake_datasets,
                                "specforge.data.preprocessing": fake_preprocessing,
                            },
                        ):
                            prompts = prepare_prompt_tasks(
                                path,
                                tokenizer=None,
                                chat_template="qwen",
                                max_length=3,
                                is_preformatted=False,
                                train_only_last_turn=False,
                                cache_dir=None,
                                cache_key=None,
                                num_proc=1,
                                min_loss_tokens=2,
                                max_prompts=limit,
                                loss_mask_filter=predicate,
                            )
                            self.assertEqual(
                                list(prompts),
                                [
                                    {"payload": token_rows[index]}
                                    for index in expected_indices
                                ],
                            )

    def test_pre_tokenized_cap_stops_before_reading_later_records(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "prompts.jsonl")
            _write_jsonl(path, [{"input_ids": [1, 2], "loss_mask": [0, 0]}])
            with open(path, "a", encoding="utf-8") as stream:
                stream.write("invalid JSON beyond the input cap\n")
            prompts = prepare_prompt_tasks(
                path,
                tokenizer=None,
                chat_template=None,
                max_length=2,
                is_preformatted=False,
                train_only_last_turn=False,
                cache_dir=None,
                cache_key=None,
                num_proc=1,
                max_prompts=1,
            )
        self.assertEqual(prompts, [])

    def test_raw_cap_stops_before_reading_corrupt_tail_end_to_end(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import PreTrainedTokenizerFast

        vocab = {
            "<unk>": 0,
            "<|im_start|>": 1,
            "<|im_end|>": 2,
            "system": 3,
            "user": 4,
            "assistant": 5,
            "hi": 6,
            "hello": 7,
            "world": 8,
            "\n": 9,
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

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "raw.jsonl")
            _write_jsonl(
                path,
                [
                    {
                        "conversations": [
                            {"role": "user", "content": "hi"},
                            {"role": "assistant", "content": "hello world"},
                        ]
                    }
                ],
            )
            with open(path, "a", encoding="utf-8") as stream:
                stream.write("{broken JSON beyond max_prompts cap\n")

            prompts = prepare_prompt_tasks(
                path,
                tokenizer=tokenizer,
                chat_template="qwen",
                max_length=32,
                is_preformatted=False,
                train_only_last_turn=False,
                cache_dir=None,
                cache_key=None,
                num_proc=2,
                min_loss_tokens=1,
                max_prompts=1,
            )
            items = list(prompts)
            self.assertEqual(len(items), 1)
            self.assertGreaterEqual(sum(items[0]["payload"]["loss_mask"]), 1)

    def test_rejects_incomplete_or_mismatched_token_records(self):
        cases = [
            ({"input_ids": [1, 2]}, None, "missing loss_mask"),
            (
                {"input_ids": [1, 2], "loss_mask": [1]},
                None,
                "mismatched input_ids/loss_mask lengths",
            ),
            (
                {"input_ids": [-1, 2], "loss_mask": [0, 1]},
                None,
                "must be non-negative, got -1",
            ),
            (
                {"input_ids": [16, 2], "loss_mask": [0, 1]},
                16,
                r"must be in \[0, 16\), got 16",
            ),
        ]
        for record, vocab_size, expected_message in cases:
            with self.subTest(record=record, vocab_size=vocab_size):
                with tempfile.TemporaryDirectory() as tmp_dir:
                    path = os.path.join(tmp_dir, "invalid.jsonl")
                    _write_jsonl(path, [record])
                    with self.assertRaisesRegex(ValueError, expected_message):
                        prepare_prompt_tasks(
                            path,
                            tokenizer=None,
                            chat_template=None,
                            max_length=8,
                            is_preformatted=False,
                            train_only_last_turn=False,
                            cache_dir=None,
                            cache_key=None,
                            num_proc=1,
                            vocab_size=vocab_size,
                        )

    def test_rejects_partial_cache_configuration(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "prompts.jsonl")
            _write_jsonl(path, [{"input_ids": [1], "loss_mask": [1]}])
            with self.assertRaisesRegex(
                ValueError, "cache_dir and cache_key must be provided together"
            ):
                prepare_prompt_tasks(
                    path,
                    tokenizer=None,
                    chat_template=None,
                    max_length=8,
                    is_preformatted=False,
                    train_only_last_turn=False,
                    cache_dir=tmp_dir,
                    cache_key=None,
                    num_proc=1,
                )

    def test_utf8_bom_and_bounded_json_array_warm_cache_startup(self):
        from specforge.data.cache import (
            data_file_fingerprint,
            tokenized_dataset_cache_key,
        )
        from tests.test_data.test_jsonl_sharding import _make_word_tokenizer

        tokenizer = _make_word_tokenizer()
        with tempfile.TemporaryDirectory() as tmp_dir:
            # 1. Pre-tokenized UTF-8 BOM JSONL
            bom_pre = os.path.join(tmp_dir, "bom_pre.jsonl")
            with open(bom_pre, "wb") as stream:
                stream.write(
                    b"\xef\xbb\xbf"
                    + json.dumps({"input_ids": [1, 2], "loss_mask": [0, 1]}).encode(
                        "utf-8"
                    )
                    + b"\n"
                )
            pre_tasks = prepare_prompt_tasks(
                bom_pre,
                tokenizer=None,
                chat_template=None,
                max_length=8,
                is_preformatted=False,
                train_only_last_turn=False,
                cache_dir=None,
                cache_key=None,
                num_proc=1,
            )
            self.assertEqual(len(pre_tasks), 1)

            # 2. Multi-chunk UTF-8 BOM top-level JSON array of raw conversations:
            # warm cache hit must peek only the first chunk without full-file json.load.
            bom_arr = os.path.join(tmp_dir, "bom_raw_array.json")
            cache_dir = os.path.join(tmp_dir, "cache")
            raw_items = [
                {
                    "conversations": [
                        {"role": "user", "content": "hello"},
                        {"role": "assistant", "content": "world ok"},
                    ],
                    "pad": "x" * 2048,
                }
                for _ in range(160)
            ]
            with open(bom_arr, "wb") as stream:
                stream.write(
                    b"\xef\xbb\xbf" + json.dumps(raw_items, indent=2).encode("utf-8")
                )
            file_size = os.path.getsize(bom_arr)
            self.assertGreater(file_size, 256 * 1024)

            cache_key = tokenized_dataset_cache_key(
                data_path=bom_arr,
                file_fingerprint=data_file_fingerprint(bom_arr),
                target_model_path="test/model",
                chat_template="qwen",
                tokenizer=tokenizer,
                max_length=32,
            )
            cold = prepare_prompt_tasks(
                bom_arr,
                tokenizer=tokenizer,
                chat_template="qwen",
                max_length=32,
                is_preformatted=False,
                train_only_last_turn=False,
                cache_dir=cache_dir,
                cache_key=cache_key,
                num_proc=1,
            )
            self.assertEqual(len(cold), 160)

            bytes_read = 0
            real_open = open

            class CountingReader:
                def __init__(self, wrapped):
                    self._wrapped = wrapped

                def read(self, size=-1):
                    nonlocal bytes_read
                    data = self._wrapped.read(size)
                    bytes_read += len(data)
                    return data

                def __getattr__(self, name):
                    return getattr(self._wrapped, name)

                def __enter__(self):
                    self._wrapped.__enter__()
                    return self

                def __exit__(self, *exc):
                    return self._wrapped.__exit__(*exc)

            def tracking_open(file, *args, **kwargs):
                handle = real_open(file, *args, **kwargs)
                if os.fspath(file) == bom_arr:
                    return CountingReader(handle)
                return handle

            real_json_load = json.load

            def guarded_json_load(fp, *args, **kwargs):
                if getattr(fp, "name", None) == bom_arr:
                    raise AssertionError("warm startup must not json.load data file")
                return real_json_load(fp, *args, **kwargs)

            with (
                patch("builtins.open", side_effect=tracking_open),
                patch("json.load", side_effect=guarded_json_load),
            ):
                warm = prepare_prompt_tasks(
                    bom_arr,
                    tokenizer=tokenizer,
                    chat_template="qwen",
                    max_length=32,
                    is_preformatted=False,
                    train_only_last_turn=False,
                    cache_dir=cache_dir,
                    cache_key=cache_key,
                    num_proc=1,
                )
            self.assertEqual(len(warm), 160)
            # Two 4 KiB header probes + one 64 KiB streaming chunk << full >350 KiB file.
            self.assertLessEqual(bytes_read, 80 * 1024)
            self.assertLess(bytes_read, file_size // 3)


if __name__ == "__main__":
    unittest.main()
