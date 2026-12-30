import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import prepare_data


class TestPrepareData(unittest.TestCase):
    def test_parser_exposes_all_supported_presets(self):
        parser = prepare_data.build_parser()
        dataset_action = next(
            action for action in parser._actions if action.dest == "dataset"
        )

        self.assertEqual(prepare_data.SUPPORTED_DATASETS, tuple(dataset_action.choices))
        self.assertTrue(
            {
                "ultrachat",
                "sharegpt",
                "opc",
                "gsm8k",
                "hendrycks_math",
                "codealpaca-20k",
                "camel",
            }.issubset(dataset_action.choices)
        )
        self.assertTrue(
            prepare_data.UNSUPPORTED_VLM_DATASETS.isdisjoint(dataset_action.choices)
        )

    def test_parser_help_renders_literal_eval_split_percentage(self):
        help_text = prepare_data.build_parser().format_help()

        self.assertIn("Write a deterministic 5% evaluation split.", help_text)

    def test_vlm_presets_are_explicitly_unsupported(self):
        for dataset_name in prepare_data.UNSUPPORTED_VLM_DATASETS:
            with (
                self.subTest(dataset=dataset_name),
                self.assertRaisesRegex(ValueError, "VLM.*not supported"),
            ):
                prepare_data.load_dataset_preset(dataset_name)

    def test_parser_restores_eval_split_and_opc_subset(self):
        args = prepare_data.parse_args(
            [
                "--dataset",
                "opc",
                "--opc-subset",
                "all",
                "--split-eval",
            ]
        )

        self.assertEqual("all", args.opc_subset)
        self.assertTrue(args.split_eval)

    def test_custom_data_path_is_limited_to_sharegpt_json(self):
        for suffix in (".json", ".jsonl"):
            with self.subTest(suffix=suffix):
                args = prepare_data.parse_args(
                    [
                        "--dataset",
                        "sharegpt",
                        "--data-path",
                        f"custom{suffix}",
                    ]
                )
                self.assertEqual(Path(f"custom{suffix}"), args.data_path)

        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            prepare_data.parse_args(
                ["--dataset", "ultrachat", "--data-path", "custom.jsonl"]
            )
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            prepare_data.parse_args(
                ["--dataset", "sharegpt", "--data-path", "custom.csv"]
            )

    def test_custom_json_and_jsonl_stream_bom_and_preserve_fields(self):
        raw_rows = [
            {
                "tools": [{"type": "function", "function": {"name": "lookup"}}],
                "reasoning_effort": "high",
                "conversations": [
                    {"from": "system", "value": "Be concise."},
                    {"from": "human", "value": "Check weather."},
                    {
                        "from": "gpt",
                        "value": [],
                        "reasoning_content": "Calling lookup.",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "lookup", "arguments": "{}"},
                            }
                        ],
                    },
                    {
                        "from": "tool",
                        "value": '{"temp": 22}',
                        "tool_call_id": "c1",
                        "name": "lookup",
                    },
                    {"from": "gpt", "value": "22C."},
                ],
            },
            {
                "id": "row-2",
                "conversations": [
                    {
                        "from": "human",
                        "value": [{"type": "text", "text": "structured"}],
                    },
                    {"from": "chatgpt", "value": "ok"},
                ],
            },
        ]
        layouts = (
            ("array.json", json.dumps(raw_rows), "utf-8"),
            ("bom_array.json", json.dumps(raw_rows), "utf-8-sig"),
            ("lines.json", "".join(json.dumps(r) + "\n" for r in raw_rows), "utf-8"),
            ("lines.jsonl", "".join(json.dumps(r) + "\n" for r in raw_rows), "utf-8"),
            (
                "bom_lines.jsonl",
                "".join(json.dumps(r) + "\n" for r in raw_rows),
                "utf-8-sig",
            ),
            ("array.jsonl", json.dumps(raw_rows), "utf-8"),
        )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for filename, text, encoding in layouts:
                with self.subTest(filename=filename):
                    src_path = root / filename
                    out_dir = root / f"out_{filename.replace('.', '_')}"
                    src_path.write_bytes(text.encode(encoding))
                    prepare_data.main(
                        [
                            "--dataset",
                            "sharegpt",
                            "--data-path",
                            str(src_path),
                            "--output-path",
                            str(out_dir),
                            "--split-eval",
                        ]
                    )
                    converted = [
                        json.loads(line)
                        for name in ("sharegpt_train.jsonl", "sharegpt_test.jsonl")
                        for line in (out_dir / name)
                        .read_text(encoding="utf-8")
                        .splitlines()
                    ]
                    self.assertEqual(len(converted), 2)
                    first, second = sorted(converted, key=lambda r: r["id"] == "row-2")
                    self.assertTrue(first["id"])
                    self.assertEqual(first["reasoning_effort"], "high")
                    self.assertEqual(first["tools"][0]["function"]["name"], "lookup")
                    self.assertEqual(
                        [m["role"] for m in first["conversations"]],
                        ["system", "user", "assistant", "tool", "assistant"],
                    )
                    self.assertEqual(first["conversations"][2]["content"], "")
                    self.assertEqual(
                        first["conversations"][2]["reasoning_content"],
                        "Calling lookup.",
                    )
                    self.assertEqual(first["conversations"][3]["tool_call_id"], "c1")
                    self.assertEqual(
                        second["conversations"][0]["content"],
                        [{"type": "text", "text": "structured"}],
                    )
                    self.assertEqual(second["conversations"][1]["role"], "assistant")

            # Streaming --sample-size stops after N records without reading trailing lines.
            capped_src = root / "capped.jsonl"
            capped_out = root / "out_capped"
            capped_src.write_text(
                json.dumps(raw_rows[1]) + "\nNOT VALID JSON BEYOND SAMPLE CAP\n",
                encoding="utf-8",
            )
            prepare_data.main(
                [
                    "--dataset",
                    "sharegpt",
                    "--data-path",
                    str(capped_src),
                    "--output-path",
                    str(capped_out),
                    "--sample-size",
                    "1",
                ]
            )
            capped_rows = [
                json.loads(line)
                for line in (capped_out / "sharegpt_train.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual([r["id"] for r in capped_rows], ["row-2"])

            # Direct script execution works even without PYTHONPATH / editable install.
            cli_out = root / "out_cli"
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    str(Path(prepare_data.__file__).resolve()),
                    "--dataset",
                    "sharegpt",
                    "--data-path",
                    str(capped_src),
                    "--output-path",
                    str(cli_out),
                    "--sample-size",
                    "1",
                ],
                check=True,
            )
            self.assertTrue((cli_out / "sharegpt_train.jsonl").exists())

            # load_dataset_from_path returns a re-iterable stream without mutating sys.path when installed.
            before_sys_path = list(sys.path)
            stream = prepare_data.load_dataset_from_path(capped_src, max_records=1)
            self.assertEqual([r["id"] for r in stream], ["row-2"])
            self.assertEqual([r["id"] for r in stream], ["row-2"])
            self.assertEqual(sys.path, before_sys_path)

        for unsupported in ("mystery", "function_call", "observation", None):
            with self.subTest(unsupported=unsupported):
                msg = (
                    {"value": "hi"}
                    if unsupported is None
                    else {"from": unsupported, "value": "hi"}
                )
                with self.assertRaisesRegex(
                    ValueError, f"Unsupported ShareGPT role {unsupported!r}"
                ):
                    prepare_data.process_sharegpt_row(
                        {"conversations": [msg]}, preserve_extra=True
                    )

        semi_converted, _ = prepare_data.process_sharegpt_row(
            {
                "id": "semi-1",
                "conversations": [
                    {"role": "human", "content": "hi"},
                    {"role": "gpt", "content": "hello"},
                    {"role": "latest_reminder", "content": "note"},
                ],
            },
            preserve_extra=True,
        )
        self.assertEqual(
            [m["role"] for m in semi_converted["conversations"]],
            ["user", "assistant", "latest_reminder"],
        )
        for bad_openai_role in ("function_call", "observation"):
            with self.subTest(bad_openai_role=bad_openai_role):
                with self.assertRaisesRegex(
                    ValueError, f"Unsupported ShareGPT role {bad_openai_role!r}"
                ):
                    prepare_data.process_sharegpt_row(
                        {"conversations": [{"role": bad_openai_role, "content": "{}"}]},
                        preserve_extra=True,
                    )

        for mixed in (
            {"from": "human", "content": "hello"},
            {"role": "user", "value": "hello"},
            {"from": "human", "role": "user", "value": "hello"},
        ):
            with self.subTest(mixed=mixed):
                for preserve_extra in (False, True):
                    with self.assertRaisesRegex(ValueError, "cannot mix ShareGPT"):
                        prepare_data.process_sharegpt_row(
                            {"id": "1", "conversations": [mixed]},
                            preserve_extra=preserve_extra,
                        )

    def test_sharegpt_conversion_normalizes_roles(self):
        row, skipped_count = prepare_data.process_sharegpt_row(
            {
                "id": 7,
                "conversations": [
                    {"from": "system", "value": "ignored"},
                    {"from": "human", "value": "question"},
                    {"from": "gpt", "value": "answer"},
                ],
            }
        )

        self.assertEqual(1, skipped_count)
        self.assertEqual(
            {
                "id": "7",
                "conversations": [
                    {"role": "user", "content": "question"},
                    {"role": "assistant", "content": "answer"},
                ],
            },
            row,
        )

    def test_math_and_code_presets_produce_conversation_rows(self):
        math_row, skipped = prepare_data.process_gsm8k_row(
            {"question": "1 + 1?", "answer": "2"}
        )
        code_row, code_skipped = prepare_data.process_codealpaca_row(
            {"instruction": "return one", "input": "", "output": "return 1"}
        )

        self.assertEqual(0, skipped)
        self.assertEqual(0, code_skipped)
        self.assertEqual("1 + 1?", math_row["conversations"][0]["content"])
        self.assertEqual("2", math_row["conversations"][1]["content"])
        self.assertEqual("return one", code_row["conversations"][0]["content"])
        self.assertEqual("return 1", code_row["conversations"][1]["content"])

    def test_codealpaca_conversion_keeps_the_non_empty_input(self):
        empty_input_row, _ = prepare_data.process_codealpaca_row(
            {
                "instruction": "Count the characters.",
                "input": "",
                "output": "12",
            }
        )
        filled_input_row, _ = prepare_data.process_codealpaca_row(
            {
                "instruction": "Count the characters.",
                "input": 'text = "Hello World!"',
                "output": "12",
            }
        )
        repeated_row, _ = prepare_data.process_codealpaca_row(
            {
                "instruction": "Count the characters.",
                "input": 'text = "Hello World!"',
                "output": "12",
            }
        )

        self.assertEqual(
            "Count the characters.",
            empty_input_row["conversations"][0]["content"],
        )
        self.assertEqual(
            'Count the characters.\n\ntext = "Hello World!"',
            filled_input_row["conversations"][0]["content"],
        )
        self.assertNotEqual(empty_input_row["id"], filled_input_row["id"])
        self.assertEqual(filled_input_row["id"], repeated_row["id"])

    def test_gsm8k_preset_dispatches_to_its_hosted_dataset(self):
        sentinel_dataset = object()
        with patch.object(
            prepare_data,
            "_train_split",
            return_value=sentinel_dataset,
        ) as load_train:
            dataset, processor = prepare_data.load_dataset_preset("gsm8k")

        self.assertIs(sentinel_dataset, dataset)
        self.assertIs(prepare_data.process_gsm8k_row, processor)
        load_train.assert_called_once_with("openai/gsm8k", "main")

    def test_conversion_writes_only_the_training_jsonl(self):
        with TemporaryDirectory() as temporary_directory:
            output_directory = Path(temporary_directory)
            output_path = prepare_data.process_and_save_dataset(
                [
                    {
                        "prompt_id": "prompt-1",
                        "messages": [
                            {"role": "user", "content": "question"},
                            {"role": "assistant", "content": "answer"},
                        ],
                    }
                ],
                output_directory,
                prepare_data.process_ultrachat_row,
                "ultrachat",
            )

            self.assertEqual(output_directory / "ultrachat_train.jsonl", output_path)
            self.assertEqual([output_path], list(output_directory.iterdir()))
            self.assertEqual(
                {
                    "id": "prompt-1",
                    "conversations": [
                        {"role": "user", "content": "question"},
                        {"role": "assistant", "content": "answer"},
                    ],
                },
                json.loads(output_path.read_text()),
            )

    def test_conversion_can_write_the_restored_eval_split(self):
        with TemporaryDirectory() as temporary_directory:
            output_directory = Path(temporary_directory)
            prepare_data.process_and_save_dataset(
                [
                    {
                        "prompt_id": "train",
                        "messages": [
                            {"role": "user", "content": "question"},
                            {"role": "assistant", "content": "answer"},
                        ],
                    }
                ],
                output_directory,
                prepare_data.process_ultrachat_row,
                "ultrachat",
                eval_dataset=[
                    {
                        "prompt_id": "eval",
                        "messages": [
                            {"role": "user", "content": "eval question"},
                            {"role": "assistant", "content": "eval answer"},
                        ],
                    }
                ],
            )

            self.assertTrue((output_directory / "ultrachat_train.jsonl").exists())
            self.assertTrue((output_directory / "ultrachat_test.jsonl").exists())

    def _ultrachat_row(self, prompt_id, role="assistant"):
        return {
            "prompt_id": prompt_id,
            "messages": [
                {"role": "user", "content": f"{prompt_id} question"},
                {"role": role, "content": f"{prompt_id} answer"},
            ],
        }

    def test_failed_conversion_is_not_reused_by_the_next_run(self):
        with TemporaryDirectory() as temporary_directory:
            output_directory = Path(temporary_directory)
            with self.assertRaisesRegex(ValueError, "Unsupported UltraChat role"):
                prepare_data.process_and_save_dataset(
                    [
                        self._ultrachat_row("first"),
                        self._ultrachat_row("bad", role="system"),
                    ],
                    output_directory,
                    prepare_data.process_ultrachat_row,
                    "ultrachat",
                )
            self.assertEqual([], list(output_directory.iterdir()))

            output_path = prepare_data.process_and_save_dataset(
                [self._ultrachat_row("first"), self._ultrachat_row("second")],
                output_directory,
                prepare_data.process_ultrachat_row,
                "ultrachat",
            )

            self.assertEqual(
                ["first", "second"],
                [
                    json.loads(line)["id"]
                    for line in output_path.read_text().splitlines()
                ],
            )
            self.assertEqual([output_path], list(output_directory.iterdir()))

    def test_split_eval_rewrites_a_train_only_output(self):
        with TemporaryDirectory() as temporary_directory:
            output_directory = Path(temporary_directory)
            rows = [self._ultrachat_row("train"), self._ultrachat_row("eval")]
            prepare_data.process_and_save_dataset(
                rows,
                output_directory,
                prepare_data.process_ultrachat_row,
                "ultrachat",
            )

            prepare_data.process_and_save_dataset(
                rows[:1],
                output_directory,
                prepare_data.process_ultrachat_row,
                "ultrachat",
                eval_dataset=rows[1:],
            )

            def ids(name):
                path = output_directory / name
                return [
                    json.loads(line)["id"] for line in path.read_text().splitlines()
                ]

            self.assertEqual(["train"], ids("ultrachat_train.jsonl"))
            self.assertEqual(["eval"], ids("ultrachat_test.jsonl"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
