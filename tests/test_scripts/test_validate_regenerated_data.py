import io
import json
import os
import sqlite3
import subprocess
import sys
import threading
import warnings
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from scripts.regenerate_train_data import (
    OpenAIClientPool,
    OrderedCheckpointWriter,
    RegenOutcome,
    ServerPool,
    build_query_kwargs,
    call_sglang,
    compute_dataset_fingerprint,
)
from scripts.regenerate_train_data import main as regenerate_main
from scripts.regenerate_train_data import (
    parse_arguments,
    resolve_output_paths,
    set_skipped,
    validate_regen_input,
)
from scripts.validate_regenerated_data import validate_dataset, validate_row


def make_row(row_id="row-1", content="answer"):
    return {
        "id": row_id,
        "status": "success",
        "conversations": [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": content},
        ],
    }


class TestValidateRegeneratedData(TestCase):
    def test_checkpoint_reuses_staged_rows_and_refills_free_server(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "input.jsonl"
            output = root / "input_regenerated.jsonl"
            staged = root / "input_regenerated_checkpoint.sqlite3"
            rows = [make_row(str(i)) for i in range(14)]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows))
            output.write_text(json.dumps(rows[0]) + "\n")
            with closing(sqlite3.connect(staged)) as db, db:
                db.execute(
                    "CREATE TABLE pending (idx INTEGER PRIMARY KEY, result TEXT NOT NULL)"
                )
                db.execute("INSERT INTO pending VALUES (3, ?)", (json.dumps(rows[3]),))
            released = threading.Event()
            calls = {}

            def fake_call(args, address, data, max_tokens=None):
                if max_tokens is not None:
                    return {"status": "success"}
                calls[data["id"]] = address
                if data["id"] == "1":
                    self.assertTrue(released.wait(timeout=5))
                if data["id"] == "13":
                    with sqlite3.connect(staged) as reader:
                        self.assertIsNotNone(
                            reader.execute(
                                "SELECT 1 FROM pending WHERE idx=12"
                            ).fetchone()
                        )
                    released.set()
                return data

            argv = [
                "regenerate_train_data.py",
                "--model",
                "test",
                "--server-address",
                "one",
                "two",
                "--concurrency",
                "1",
                "--input-file-path",
                str(source),
                "--output-file-path",
                str(output),
                "--resume",
            ]
            with (
                patch("sys.argv", argv),
                patch("scripts.regenerate_train_data.call_sglang", fake_call),
            ):
                regenerate_main()
            self.assertNotIn("0", calls)
            self.assertNotIn("3", calls)
            self.assertNotEqual(calls["1"], calls["13"])
            self.assertEqual(
                [json.loads(line) for line in output.read_text().splitlines()], rows
            )
            with closing(sqlite3.connect(staged)) as check_db:
                self.assertEqual(
                    check_db.execute("SELECT * FROM pending").fetchall(), []
                )

    def test_valid_non_reasoning_dataset_allows_duplicate_ids_with_warning(self):
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "data.jsonl"
            path.write_text(
                "".join(json.dumps(make_row("same")) + "\n" for _ in range(2)),
                encoding="utf-8",
            )

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                summary = validate_dataset(
                    path,
                    expect_non_reasoning=True,
                    strict_think_markers=True,
                )

            self.assertEqual(summary.rows, 2)
            self.assertEqual(summary.assistant_messages, 2)
            self.assertEqual(summary.duplicate_rows, 1)
            self.assertEqual(len(caught), 1)
            self.assertIn("duplicates are allowed", str(caught[0].message))

    def test_rejects_incomplete_training_conversation(self):
        row = make_row()
        row["conversations"].append({"role": "user", "content": "follow-up"})

        with self.assertRaisesRegex(ValueError, "must end with an assistant"):
            validate_row(
                row,
                expect_non_reasoning=True,
                strict_think_markers=True,
            )

    def test_rejects_nonempty_reasoning_content(self):
        row = make_row()
        row["conversations"][-1]["reasoning_content"] = "hidden reasoning"

        with self.assertRaisesRegex(ValueError, "reasoning_content"):
            validate_row(
                row,
                expect_non_reasoning=True,
                strict_think_markers=False,
            )

    def test_reasoning_mode_requires_reasoning_content(self):
        row = make_row()

        with self.assertRaisesRegex(ValueError, "empty reasoning_content"):
            validate_row(
                row,
                expect_non_reasoning=False,
                expect_reasoning=True,
                strict_think_markers=True,
            )

        row["conversations"][-1]["reasoning_content"] = "structured reasoning"
        self.assertEqual(
            validate_row(
                row,
                expect_non_reasoning=False,
                expect_reasoning=True,
                strict_think_markers=True,
            ),
            1,
        )

    def test_strict_mode_rejects_thinking_markers_in_reasoning(self):
        row = make_row()
        row["conversations"][-1]["reasoning_content"] = "<think>hidden</think>"

        with self.assertRaisesRegex(ValueError, "reasoning_content"):
            validate_row(
                row,
                expect_non_reasoning=False,
                expect_reasoning=True,
                strict_think_markers=True,
            )

    def test_strict_mode_rejects_thinking_markers(self):
        row = make_row(content="<THINK>hidden</THINK> visible")

        with self.assertRaisesRegex(ValueError, "thinking marker"):
            validate_row(
                row,
                expect_non_reasoning=True,
                strict_think_markers=True,
            )

    def test_rejects_non_success_rows(self):
        row = make_row()
        row["status"] = "error"

        with self.assertRaisesRegex(ValueError, "status must be 'success'"):
            validate_row(
                row,
                expect_non_reasoning=False,
                strict_think_markers=False,
            )


class TestRegenerationGuards(TestCase):
    def test_missing_openai_client_has_actionable_error(self):
        with (
            patch("scripts.regenerate_train_data.OpenAI", None),
            self.assertRaisesRegex(ModuleNotFoundError, "specforge\\[data\\]"),
        ):
            call_sglang(
                SimpleNamespace(),
                "localhost:30000",
                {"conversations": [{"role": "user", "content": "question"}]},
            )

    def test_input_precheck_rejects_bad_role_order_and_content(self):
        bad_order = {
            "conversations": [
                {"role": "user", "content": "one"},
                {"role": "user", "content": "two"},
            ]
        }
        empty_content = {"conversations": [{"role": "user", "content": "  "}]}

        self.assertIn("role order", validate_regen_input(bad_order))
        self.assertIn("non-empty string", validate_regen_input(empty_content))

    def test_penalty_flags_reach_their_own_sampling_parameters(self):
        base_argv = [
            "regenerate_train_data.py",
            "--model",
            "Qwen/Qwen3-8B",
            "--input-file-path",
            "in.jsonl",
            "--output-file-path",
            "out.jsonl",
        ]
        messages = [{"role": "user", "content": "question"}]

        with patch.object(sys, "argv", [*base_argv, "--repetition-penalty", "1.05"]):
            kwargs = build_query_kwargs(parse_arguments(), messages)
        # repetition_penalty is multiplicative (1.0 = none); presence_penalty
        # is additive (0.0 = none), so 1.05 must not become a presence penalty.
        self.assertNotIn("presence_penalty", kwargs)
        self.assertEqual(kwargs["extra_body"]["repetition_penalty"], 1.05)

        with patch.object(sys, "argv", [*base_argv, "--presence-penalty", "0.5"]):
            kwargs = build_query_kwargs(parse_arguments(), messages)
        self.assertEqual(kwargs["presence_penalty"], 0.5)
        self.assertNotIn("extra_body", kwargs)

    def test_rejects_nonpositive_repetition_penalty(self):
        argv = [
            "regenerate_train_data.py",
            "--model",
            "Qwen/Qwen3-8B",
            "--input-file-path",
            "in.jsonl",
            "--output-file-path",
            "out.jsonl",
            "--repetition-penalty",
            "0",
        ]
        with (
            patch.object(sys, "argv", argv),
            self.assertRaisesRegex(ValueError, "Repetition penalty"),
        ):
            regenerate_main()

    def test_non_object_input_can_be_recorded_as_skipped(self):
        skipped = set_skipped([], "Expected a JSON object")

        self.assertEqual(skipped["status"], "skipped")
        self.assertEqual(skipped["data"], [])

    def test_disable_reasoning_skips_residual_think_output(self):
        args = SimpleNamespace(
            model="Qwen/Qwen3-8B",
            max_tokens=32,
            temperature=0,
            top_p=None,
            repetition_penalty=None,
            presence_penalty=None,
            top_k=None,
            reasoning="disable",
            is_gpt_oss=False,
        )
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="<think>hidden</think>answer")
                )
            ]
        )
        calls = []

        def create(**kwargs):
            calls.append(kwargs)
            return response

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )

        with patch("scripts.regenerate_train_data.OpenAI", return_value=client):
            result = call_sglang(
                args,
                "localhost:30000",
                {"conversations": [{"role": "user", "content": "question"}]},
            )

        self.assertEqual(result["status"], "skipped")
        self.assertIn("thinking marker", result["error"])
        self.assertEqual(
            calls[0]["extra_body"]["chat_template_kwargs"],
            {"enable_thinking": False, "thinking": False},
        )

    def test_save_reasoning_sets_contract_and_strips_history_reasoning(self):
        args = SimpleNamespace(
            model="Qwen/Qwen3.6-27B",
            max_tokens=32,
            temperature=0,
            top_p=None,
            repetition_penalty=None,
            presence_penalty=None,
            top_k=None,
            reasoning="save",
            is_gpt_oss=False,
        )
        calls = []
        responses = iter(
            [
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content="first answer",
                                reasoning_content="first reasoning",
                            )
                        )
                    ]
                ),
                SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content="second answer",
                                reasoning_content="second reasoning",
                            )
                        )
                    ]
                ),
            ]
        )

        def create(**kwargs):
            calls.append(kwargs)
            return next(responses)

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        data = {
            "conversations": [
                {"role": "user", "content": "first question"},
                {"role": "assistant", "content": "old first answer"},
                {"role": "user", "content": "second question"},
            ]
        }

        with patch("scripts.regenerate_train_data.OpenAI", return_value=client):
            result = call_sglang(args, "localhost:30000", data)

        self.assertEqual(result["status"], "success")
        self.assertEqual(
            calls[0]["extra_body"]["chat_template_kwargs"],
            {"enable_thinking": True, "thinking": True},
        )
        history_assistant = calls[1]["messages"][1]
        self.assertEqual(history_assistant["content"], "first answer")
        self.assertNotIn("reasoning_content", history_assistant)
        self.assertEqual(
            result["conversations"][-1]["reasoning_content"], "second reasoning"
        )

    def test_save_reasoning_rejects_missing_reasoning(self):
        args = SimpleNamespace(
            model="Qwen/Qwen3.6-27B",
            max_tokens=32,
            temperature=0,
            top_p=None,
            repetition_penalty=None,
            presence_penalty=None,
            top_k=None,
            reasoning="save",
            is_gpt_oss=False,
        )
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))]
        )
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=lambda **kwargs: response)
            )
        )

        with patch("scripts.regenerate_train_data.OpenAI", return_value=client):
            result = call_sglang(
                args,
                "localhost:30000",
                {"conversations": [{"role": "user", "content": "question"}]},
            )

        self.assertEqual(result["status"], "error")
        self.assertIn("reasoning_content", result["error"])

    def test_num_samples_limits_submitted_jobs_under_concurrency(self):
        with TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "input.jsonl"
            output_path = Path(tmpdir) / "input_regenerated.jsonl"
            rows = [[]] + [
                {
                    "id": str(index),
                    "conversations": [{"role": "user", "content": f"question {index}"}],
                }
                for index in range(4)
            ]
            input_path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            submitted = 0

            def fake_call(args, server_address, data, max_tokens=None):
                nonlocal submitted
                if max_tokens is not None:
                    return {"status": "success", "conversations": []}
                submitted += 1
                return {
                    **data,
                    "status": "success",
                    "conversations": [
                        *data["conversations"],
                        {"role": "assistant", "content": "answer"},
                    ],
                }

            argv = [
                "regenerate_train_data.py",
                "--model",
                "Qwen/Qwen3-8B",
                "--server-address",
                "localhost:30000",
                "--input-file-path",
                str(input_path),
                "--output-file-path",
                str(output_path),
                "--num-samples",
                "2",
                "--concurrency",
                "8",
            ]
            with (
                patch("sys.argv", argv),
                patch("scripts.regenerate_train_data.call_sglang", fake_call),
            ):
                regenerate_main()

            skipped_path = output_path.with_name(output_path.stem + "_skipped.jsonl")
            self.assertEqual(submitted, 2)
            self.assertEqual(len(output_path.read_text().splitlines()), 2)
            self.assertEqual(len(skipped_path.read_text().splitlines()), 1)

    def test_resume_after_interruption_keeps_every_row_once(self):
        class Preempted(Exception):
            pass

        class InterruptingProgress:
            interrupt_after = None

            def __init__(self, *args, **kwargs):
                self.updates = 0

            def close(self):
                pass

            def update(self, n=1):
                self.updates += n
                if self.interrupt_after and self.updates >= self.interrupt_after:
                    raise Preempted()

        with TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "input.jsonl"
            output_path = Path(tmpdir) / "input_regenerated.jsonl"
            rows = [
                {
                    "id": str(index),
                    "conversations": (
                        []
                        if index == 2
                        else [{"role": "user", "content": f"question {index}"}]
                    ),
                }
                for index in range(6)
            ]
            input_path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            # The first row is a long generation that is still running when
            # the job stops; later rows finish first.
            first_row_released = threading.Event()

            def fake_call(args, server_address, data, max_tokens=None):
                if max_tokens is not None:
                    return {"status": "success", "conversations": []}
                if data["id"] == "0":
                    first_row_released.wait(timeout=30)
                return {
                    **data,
                    "status": "success",
                    "conversations": [
                        *data["conversations"],
                        {"role": "assistant", "content": f"answer {data['id']}"},
                    ],
                }

            argv = [
                "regenerate_train_data.py",
                "--model",
                "Qwen/Qwen3-8B",
                "--server-address",
                "localhost:30000",
                "--input-file-path",
                str(input_path),
                "--output-file-path",
                str(output_path),
                "--concurrency",
                "2",
            ]
            with (
                patch("scripts.regenerate_train_data.call_sglang", fake_call),
                patch("scripts.regenerate_train_data.tqdm", InterruptingProgress),
            ):
                InterruptingProgress.interrupt_after = 5
                try:
                    with patch("sys.argv", argv), self.assertRaises(Preempted):
                        regenerate_main()
                finally:
                    first_row_released.set()

                skipped_path = output_path.with_name(
                    output_path.stem + "_skipped.jsonl"
                )
                # Invalid row 2 must not be written ahead of in-flight row 0.
                self.assertEqual(skipped_path.read_text().splitlines(), [])

                InterruptingProgress.interrupt_after = None
                with patch("sys.argv", [*argv, "--resume"]):
                    regenerate_main()

            written_ids = [
                json.loads(line)["id"] for line in output_path.read_text().splitlines()
            ]
            skipped_ids = [
                json.loads(line)["id"] for line in skipped_path.read_text().splitlines()
            ]
            self.assertEqual(written_ids, ["0", "1", "3", "4", "5"])
            self.assertEqual(skipped_ids, ["2"])

    def _run_regeneration(self, input_path, output_path, extra_args=()):
        def fake_call(args, server_address, data, max_tokens=None):
            if max_tokens is not None:
                return {"status": "success", "conversations": []}
            if data["id"] == "rejected":
                return set_skipped(data, "Residual thinking marker")
            if data["id"] == "error":
                return {**data, "status": "error", "error": "server error"}
            return {
                **data,
                "status": "success",
                "conversations": [
                    *data["conversations"],
                    {"role": "assistant", "content": f"answer {data['id']}"},
                ],
            }

        argv = [
            "regenerate_train_data.py",
            "--model",
            "Qwen/Qwen3-8B",
            "--server-address",
            "localhost:30000",
            "--input-file-path",
            str(input_path),
            "--output-file-path",
            str(output_path),
            "--concurrency",
            "1",
            *extra_args,
        ]
        with (
            patch("sys.argv", argv),
            patch("scripts.regenerate_train_data.call_sglang", fake_call),
        ):
            regenerate_main()

    @staticmethod
    def _write_rows(path, ids):
        rows = [
            {
                "id": row_id,
                "conversations": (
                    []
                    if row_id == "skip"
                    else [{"role": "user", "content": f"question {row_id}"}]
                ),
            }
            for row_id in ids
        ]
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )

    @staticmethod
    def _ids(path):
        return [json.loads(line)["id"] for line in path.read_text().splitlines()]

    def test_resume_counts_rejected_responses_but_not_invalid_inputs(self):
        with TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "input.jsonl"
            output = Path(tmpdir) / "output.jsonl"
            paths = resolve_output_paths(source, output)
            self._write_rows(source, ["skip", "rejected", "error", "extra"])
            self._run_regeneration(source, output, ["--num-samples", "1"])
            self.assertEqual(self._ids(paths.skipped), ["skip", "rejected"])

            for _ in range(2):
                self._run_regeneration(
                    source, output, ["--resume", "--num-samples", "2"]
                )
                self.assertEqual(self._ids(paths.error), ["error"])
                self.assertEqual(self._ids(output), [])

    def test_resume_counts_staged_rejection_once_after_flush(self):
        with TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "input.jsonl"
            output = Path(tmpdir) / "output.jsonl"
            paths = resolve_output_paths(source, output)
            self._write_rows(source, ["first", "cached", "extra"])
            cached = json.loads(source.read_text().splitlines()[1])
            rejected = RegenOutcome.from_record(set_skipped(cached, "Thinking marker"))
            with (
                self.assertRaises(InterruptedError),
                OrderedCheckpointWriter.open(
                    paths, resume=False, skip_lines=0
                ) as writer,
            ):
                writer.record_completed([(1, rejected)], submitted_end=2)
                raise InterruptedError()

            for _ in range(2):
                self._run_regeneration(
                    source, output, ["--resume", "--num-samples", "2"]
                )
                self.assertEqual(self._ids(paths.skipped), ["cached"])
                self.assertEqual(self._ids(output), ["first"])

    def test_completed_resume_checks_source_before_returning(self):
        for args in ([], ["--num-samples", "1"]):
            with self.subTest(args=args), TemporaryDirectory() as tmpdir:
                source = Path(tmpdir) / "input.jsonl"
                output = Path(tmpdir) / "output.jsonl"
                paths = resolve_output_paths(source, output)
                self._write_rows(source, ["original", "second"])
                self._run_regeneration(source, output, args)
                before = {path: path.read_bytes() for path in paths}

                with patch("scripts.regenerate_train_data._probe_servers") as probe:
                    self._run_regeneration(source, output, [*args, "--resume"])
                    self._write_rows(source, ["modified", "second"])
                    with self.assertRaisesRegex(ValueError, "changed across --resume"):
                        self._run_regeneration(source, output, [*args, "--resume"])
                    probe.assert_not_called()
                self.assertEqual({path: path.read_bytes() for path in paths}, before)

    def test_completed_resume_without_fingerprint_preserves_legacy_files(self):
        with TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "input.jsonl"
            output = Path(tmpdir) / "output.jsonl"
            paths = resolve_output_paths(source, output)
            self._write_rows(source, ["first"])
            output.write_text(json.dumps(make_row("first")) + "\n")
            self._run_regeneration(source, output, ["--resume"])
            self.assertFalse(paths.checkpoint.exists())

            with closing(sqlite3.connect(paths.checkpoint)) as db:
                db.execute(
                    "CREATE TABLE pending (idx INTEGER PRIMARY KEY, result TEXT)"
                )
            before = paths.checkpoint.read_bytes()
            self._run_regeneration(source, output, ["--resume"])
            self.assertEqual(paths.checkpoint.read_bytes(), before)
            self.assertEqual(self._ids(output), ["first"])

    def test_creates_nested_output_directory(self):
        with TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "train.v1.jsonl"
            self._write_rows(source, ["0"])
            directory = Path(tmpdir) / "runs" / "new"
            self._run_regeneration(source, directory / "result.v2.jsonl")
            self.assertEqual(self._ids(directory / "result.v2.jsonl"), ["0"])
            self.assertTrue((directory / "result.v2_checkpoint.sqlite3").exists())

    def test_rejects_output_without_jsonl_suffix(self):
        with TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "input.jsonl"
            self._write_rows(input_path, ["0"])
            for name in ("regen.json", "qwen3.6-27b-regen", ".jsonl"):
                with self.assertRaisesRegex(ValueError, "must end with '.jsonl'"):
                    self._run_regeneration(input_path, Path(tmpdir) / name)

    def test_jsonl_in_a_directory_name_keeps_logs_next_to_the_output(self):
        with TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "input.jsonl"
            run_dir = Path(tmpdir) / "sharegpt.jsonl.runs"
            run_dir.mkdir()
            output_path = run_dir / "regen.jsonl"
            self._write_rows(input_path, ["0", "skip", "error"])

            self._run_regeneration(input_path, output_path)

            self.assertEqual(self._ids(output_path), ["0"])
            self.assertEqual(self._ids(run_dir / "regen_error.jsonl"), ["error"])
            self.assertEqual(self._ids(run_dir / "regen_skipped.jsonl"), ["skip"])

    def test_refuses_to_write_over_the_input_file(self):
        with TemporaryDirectory() as tmpdir:
            input_path = Path(tmpdir) / "data_error.jsonl"
            self._write_rows(input_path, ["0", "1"])
            original = input_path.read_text(encoding="utf-8")

            alias = Path(tmpdir) / "data_error_regenerated.jsonl"
            alias.symlink_to(input_path)
            for colliding_output in (
                input_path,
                Path(tmpdir) / "." / "data_error.jsonl",
                Path(tmpdir) / "data.jsonl",
                alias,
            ):
                with self.assertRaisesRegex(ValueError, "same file as source"):
                    self._run_regeneration(input_path, colliding_output)

            # Conflict rejection must not prematurely create parent directories.
            bad_nested = Path(tmpdir) / "should_not_exist" / "bad.txt"
            with self.assertRaisesRegex(ValueError, "must end with '.jsonl'"):
                resolve_output_paths(input_path, bad_nested)
            self.assertFalse(bad_nested.parent.exists())
            self.assertEqual(input_path.read_text(encoding="utf-8"), original)

    def test_reports_both_conflicting_outputs(self):
        with TemporaryDirectory() as tmpdir:
            directory = Path(tmpdir)
            source = directory / "train.jsonl"
            self._write_rows(source, ["0"])
            (directory / "result.v2_skipped.jsonl").symlink_to(
                directory / "result.v2_error.jsonl"
            )
            with self.assertRaisesRegex(
                ValueError, "same file as another output"
            ) as error:
                self._run_regeneration(source, directory / "result.v2.jsonl")
            self.assertIn("skipped.jsonl", str(error.exception))
            self.assertIn("error.jsonl", str(error.exception))


class TestQwenRegenerationRecipe(TestCase):
    def _make_fake_python(self, directory: Path) -> Path:
        fake_python = directory / "fake_python"
        fake_python.write_text(
            f"""#!{sys.executable}
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
if args and args[0].endswith("regenerate_train_data.py"):
    def value(flag):
        return args[args.index(flag) + 1]

    input_path = Path(value("--input-file-path"))
    output_path = Path(value("--output-file-path"))
    rows = [json.loads(line) for line in input_path.read_text().splitlines() if line]
    error_rows = int(os.environ.get("FAKE_ERROR_ROWS", "0"))
    drop_rows = int(os.environ.get("FAKE_DROP_ROWS", "0"))
    reasoning = value("--reasoning")
    success_end = len(rows) - drop_rows if drop_rows else len(rows)
    successes = rows[error_rows:success_end]
    output_path.write_text("".join(
        json.dumps({{
            **row,
            "status": "success",
            "conversations": [
                *row["conversations"],
                {{
                    "role": "assistant",
                    "content": "answer",
                    **({{"reasoning_content": "reasoning"}} if reasoning == "save" else {{}}),
                }},
            ],
        }}) + "\\n" for row in successes
    ))
    output_path.with_name(output_path.stem + "_error.jsonl").write_text(
        "".join(json.dumps({{"status": "error"}}) + "\\n" for _ in rows[:error_rows])
    )
    output_path.with_name(output_path.stem + "_skipped.jsonl").write_text("")
    Path(os.environ["CAPTURE_ARGS"]).write_text(json.dumps(args))
    raise SystemExit(0)

os.execv(sys.executable, [sys.executable, *args])
""",
            encoding="utf-8",
        )
        fake_python.chmod(0o755)
        return fake_python

    def _run_recipe(
        self,
        tmpdir: str,
        *,
        error_rows: int = 0,
        drop_rows: int = 0,
        trailing_newline: bool = True,
        model_profile: str = "qwen3.6-27b",
    ):
        directory = Path(tmpdir)
        input_path = directory / "input.jsonl"
        output_path = directory / "input_regenerated.jsonl"
        capture_path = directory / "args.json"
        input_text = "".join(
            json.dumps(
                {
                    "id": str(index),
                    "conversations": [{"role": "user", "content": f"question {index}"}],
                }
            )
            + "\n"
            for index in range(2)
        )
        input_path.write_text(
            input_text if trailing_newline else input_text.rstrip("\n"),
            encoding="utf-8",
        )
        env = {
            **os.environ,
            "MODEL_PROFILE": model_profile,
            "PYTHON": str(self._make_fake_python(directory)),
            "INPUT_FILE": str(input_path),
            "OUTPUT_FILE": str(output_path),
            "CAPTURE_ARGS": str(capture_path),
            "FAKE_ERROR_ROWS": str(error_rows),
            "FAKE_DROP_ROWS": str(drop_rows),
        }
        result = subprocess.run(
            [
                "bash",
                "examples/data_regeneration/run_qwen_sharegpt_regeneration.sh",
            ],
            cwd=Path(__file__).resolve().parents[2],
            env=env,
            capture_output=True,
            text=True,
        )
        return result, json.loads(capture_path.read_text(encoding="utf-8"))

    def test_qwen36_profile_uses_reasoning_contract(self):
        with TemporaryDirectory() as tmpdir:
            result, args = self._run_recipe(tmpdir)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            args[args.index("--model") + 1],
            "Qwen/Qwen3.6-27B",
        )
        self.assertEqual(args[args.index("--reasoning") + 1], "save")
        self.assertEqual(args[args.index("--max-tokens") + 1], "32768")

    def test_qwen3_8b_profile_uses_non_reasoning_contract(self):
        with TemporaryDirectory() as tmpdir:
            result, args = self._run_recipe(tmpdir, model_profile="qwen3-8b")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(args[args.index("--model") + 1], "Qwen/Qwen3-8B")
        self.assertEqual(args[args.index("--reasoning") + 1], "disable")
        self.assertEqual(args[args.index("--max-tokens") + 1], "4096")

    def test_recipe_allows_accounted_error_rows(self):
        with TemporaryDirectory() as tmpdir:
            result, _ = self._run_recipe(tmpdir, error_rows=1)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("success fraction: 50.00%", result.stdout)

    def test_recipe_counts_input_without_trailing_newline(self):
        with TemporaryDirectory() as tmpdir:
            result, _ = self._run_recipe(tmpdir, trailing_newline=False)

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("input rows: 2", result.stdout)

    def test_recipe_fails_when_rows_are_unaccounted_for(self):
        with TemporaryDirectory() as tmpdir:
            result, _ = self._run_recipe(tmpdir, drop_rows=1)

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("did not account for every input row", result.stderr)


class TestDecoupledRegenerationComponents(TestCase):
    def test_server_pool_rotates_ties_and_routes_to_least_loaded_endpoint(self):
        hold_s0 = threading.Event()
        s0_started = threading.Event()

        def worker(address, row):
            if address == "s0" and row["id"] == "slow":
                s0_started.set()
                self.assertTrue(hold_s0.wait(timeout=5))
            return RegenOutcome.from_record(
                {
                    "id": row["id"],
                    "server": address,
                    "status": "success",
                    "conversations": [],
                }
            )

        with ServerPool.open(
            ["s0", "s1", "s0"], per_server_concurrency=2, worker=worker
        ) as pool:
            self.assertEqual(pool.addresses, ("s0", "s1"))
            self.assertEqual(pool.submit(0, {"id": "slow"}), "s0")
            self.assertTrue(s0_started.wait(timeout=5))
            self.assertEqual(pool.submit(1, {"id": "fast-1"}), "s1")
            done = []
            while not done:
                done = pool.collect_done(block=True)
            self.assertEqual(done[0][0], 1)
            self.assertEqual(pool.in_flight_count("s0"), 1)
            self.assertEqual(pool.in_flight_count("s1"), 0)
            self.assertEqual(pool.submit(2, {"id": "fast-2"}), "s1")
            hold_s0.set()
            remaining = []
            while pool.has_in_flight():
                remaining.extend(pool.collect_done(block=True))
            self.assertEqual({idx for idx, _ in remaining}, {0, 2})

    def test_ordered_writer_streams_in_order_without_staging_and_recovers_gaps(self):
        out_buf, err_buf, skip_buf = io.StringIO(), io.StringIO(), io.StringIO()
        progress_steps = []
        with closing(sqlite3.connect(":memory:")) as db:
            writer = OrderedCheckpointWriter(
                db=db,
                output_handle=out_buf,
                error_handle=err_buf,
                skipped_handle=skip_buf,
                resume=False,
                skip_lines=0,
                source_fingerprint="fp-v1",
                on_progress=progress_steps.append,
            )
            writer.record_completed(
                [(0, RegenOutcome.from_record(make_row("0")))], submitted_end=1
            )
            writer.record_completed(
                [(1, RegenOutcome.from_record(make_row("1")))], submitted_end=2
            )
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM pending").fetchone()[0], 0
            )
            self.assertEqual(len(out_buf.getvalue().splitlines()), 2)

            writer.record_completed(
                [(3, RegenOutcome.from_record(make_row("3")))], submitted_end=4
            )
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM pending").fetchone()[0], 1
            )
            self.assertEqual(len(out_buf.getvalue().splitlines()), 2)

            writer.record_completed(
                [(2, RegenOutcome.from_record(make_row("2")))], submitted_end=4
            )
            writer.finalize()
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM pending").fetchone()[0], 0
            )
            self.assertEqual(
                [json.loads(line)["id"] for line in out_buf.getvalue().splitlines()],
                ["0", "1", "2", "3"],
            )
            self.assertEqual(sum(progress_steps), 4)

    def test_mid_checkpoint_resume_deduplicates_flushed_rows_and_checks_fingerprint(
        self,
    ):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "input.jsonl"
            rows = [make_row(str(i)) for i in range(4)]
            source.write_text("".join(json.dumps(r) + "\n" for r in rows))
            fp = compute_dataset_fingerprint(source)
            paths = resolve_output_paths(source, root / "train.jsonl")

            paths.output.write_text(
                json.dumps(rows[0]) + "\n" + json.dumps(rows[1]) + "\n"
            )
            with closing(sqlite3.connect(paths.checkpoint)) as db, db:
                db.execute(
                    "CREATE TABLE pending (idx INTEGER PRIMARY KEY, result TEXT NOT NULL)"
                )
                db.execute(
                    "CREATE TABLE checkpoint_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
                )
                db.execute(
                    "INSERT INTO checkpoint_meta VALUES ('source_fingerprint', ?)",
                    (fp,),
                )
                db.execute("INSERT INTO pending VALUES (1, ?)", (json.dumps(rows[1]),))
                db.execute("INSERT INTO pending VALUES (2, ?)", (json.dumps(rows[2]),))

            with self.assertRaisesRegex(ValueError, "changed across --resume"):
                with OrderedCheckpointWriter.open(
                    paths,
                    resume=True,
                    skip_lines=2,
                    source_fingerprint="different-fingerprint",
                ):
                    pass

            with OrderedCheckpointWriter.open(
                paths, resume=True, skip_lines=2, source_fingerprint=fp
            ) as writer:
                self.assertFalse(writer.is_cached(1))
                self.assertTrue(writer.is_cached(2))
                writer.mark_reused(2)
                writer.record_completed(
                    [(3, RegenOutcome.from_record(rows[3]))], submitted_end=4
                )

            self.assertEqual(
                [
                    json.loads(line)["id"]
                    for line in paths.output.read_text().splitlines()
                ],
                ["0", "1", "2", "3"],
            )

    def test_finalize_vacuums_sqlite_file_after_draining_large_stall(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "in.jsonl"
            source.write_text("{}\n")
            paths = resolve_output_paths(source, root / "out.jsonl")
            big_text = "token " * 1024

            with OrderedCheckpointWriter.open(
                paths, resume=False, skip_lines=0
            ) as writer:
                writer.advance_submitted(150)
                for idx in range(1, 150):
                    writer.record_completed(
                        [(idx, RegenOutcome.from_record(make_row(str(idx), big_text)))]
                    )
                stalled_bytes = paths.checkpoint.stat().st_size
                self.assertGreater(stalled_bytes, 500 * 1024)
                writer.record_completed(
                    [(0, RegenOutcome.from_record(make_row("0", big_text)))]
                )

            final_bytes = paths.checkpoint.stat().st_size
            self.assertLess(final_bytes, stalled_bytes // 10)

    def test_num_samples_with_resume_preserves_exact_target_count(self):
        class Preempted(Exception):
            pass

        class InterruptAfterThree:
            enabled = True

            def __init__(self, *args, **kwargs):
                self.count = 0

            def update(self, n=1):
                self.count += n
                if self.enabled and self.count >= 3:
                    raise Preempted()

            def close(self):
                pass

        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "input.jsonl"
            output = root / "regen.jsonl"
            rows = []
            for idx in range(8):
                rows.append(
                    {"id": str(idx), "conversations": []}
                    if idx == 2
                    else {
                        "id": str(idx),
                        "conversations": [{"role": "user", "content": f"q{idx}"}],
                    }
                )
            source.write_text("".join(json.dumps(r) + "\n" for r in rows))
            release_row1 = threading.Event()
            row0_done = threading.Event()

            def fake_call(args, address, data, max_tokens=None):
                if max_tokens is not None:
                    return {"status": "success", "conversations": []}
                if data["id"] == "1":
                    self.assertTrue(row0_done.wait(timeout=5))
                    release_row1.wait(timeout=5)
                res = make_row(data["id"])
                if data["id"] == "0":
                    row0_done.set()
                return res

            base_argv = [
                "regenerate_train_data.py",
                "--model",
                "Qwen/Qwen3-8B",
                "--server-address",
                "localhost:30000",
                "--input-file-path",
                str(source),
                "--output-file-path",
                str(output),
                "--concurrency",
                "2",
                "--num-samples",
                "4",
            ]
            with (
                patch("scripts.regenerate_train_data.call_sglang", fake_call),
                patch("scripts.regenerate_train_data.tqdm", InterruptAfterThree),
            ):
                try:
                    with patch("sys.argv", base_argv), self.assertRaises(Preempted):
                        regenerate_main()
                finally:
                    release_row1.set()

                self.assertEqual(
                    [json.loads(l)["id"] for l in output.read_text().splitlines()],
                    ["0"],
                )

                InterruptAfterThree.enabled = False
                with patch("sys.argv", [*base_argv, "--resume"]):
                    regenerate_main()

                self.assertEqual(
                    [json.loads(l)["id"] for l in output.read_text().splitlines()],
                    ["0", "1", "3", "4"],
                )

                with patch("sys.argv", [*base_argv, "--resume"]):
                    regenerate_main()
                self.assertEqual(
                    [json.loads(l)["id"] for l in output.read_text().splitlines()],
                    ["0", "1", "3", "4"],
                )

    def test_client_pool_reuses_one_client_per_endpoint_and_handles_empty_choices(self):
        created = []
        closed = []

        def fake_openai(base_url, api_key):
            created.append(base_url)
            return SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        create=lambda **kw: SimpleNamespace(choices=[])
                    )
                ),
                close=lambda: closed.append(base_url),
            )

        args = SimpleNamespace(
            model="Qwen/Qwen3-8B",
            max_tokens=16,
            temperature=0.0,
            top_p=None,
            top_k=None,
            repetition_penalty=None,
            presence_penalty=None,
            reasoning="none",
            is_gpt_oss=False,
        )
        row = {"id": "0", "conversations": [{"role": "user", "content": "hi"}]}
        with patch("scripts.regenerate_train_data.OpenAI", side_effect=fake_openai):
            with OpenAIClientPool.activate():
                r1 = call_sglang(args, "host-a:30000", row)
                r2 = call_sglang(args, "host-a:30000", row)
                r3 = call_sglang(args, "host-b:30000", row)

        self.assertEqual(r1["status"], "error")
        self.assertIn("no completion choices", r1["error"])
        self.assertEqual(r2["status"], "error")
        self.assertEqual(r3["status"], "error")
        self.assertNotIn("status", row)
        self.assertEqual(created, ["http://host-a:30000/v1", "http://host-b:30000/v1"])
        self.assertEqual(closed, ["http://host-a:30000/v1", "http://host-b:30000/v1"])
