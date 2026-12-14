import json
import os
import tempfile
import unittest
from unittest import mock

from specforge.benchmarks.tasks import (
    TASKS,
    BenchmarkTask,
    Sample,
    TaskRegistry,
    answers,
    humaneval,
    mbpp,
)
from specforge.benchmarks.tasks.aime import AIMETask
from specforge.benchmarks.tasks.ceval import CEvalTask
from specforge.benchmarks.tasks.financeqa import FinanceQATask
from specforge.benchmarks.tasks.gpqa import GPQATask
from specforge.benchmarks.tasks.gsm8k import GSM8KTask
from specforge.benchmarks.tasks.jsonl import JsonlTask
from specforge.benchmarks.tasks.mmlu import MMLUTask
from specforge.benchmarks.tasks.mmstar import MMStarTask, count_options
from specforge.benchmarks.tasks.mtbench import MTBenchTask


class AnswerHelpersTest(unittest.TestCase):
    def test_boxed_handles_nested_braces_and_takes_the_last_box(self):
        text = r"first \boxed{1} then \boxed{\frac{a}{b}}"
        self.assertEqual(answers.extract_boxed(text), r"\frac{a}{b}")
        self.assertEqual(answers.extract_boxed(r"\boxed 42 end"), "42")
        self.assertIsNone(answers.extract_boxed("no box"))

    def test_final_number_prefers_boxed_and_strips_separators(self):
        self.assertEqual(answers.extract_final_number(r"1 2 \boxed{1,234}"), "1234")
        self.assertEqual(answers.extract_final_number("so 3 then 4.5"), "4.5")
        self.assertIsNone(answers.extract_final_number("none"))

    def test_numbers_equal_tolerates_formatting(self):
        self.assertTrue(answers.numbers_equal("1,000", "1000"))
        self.assertTrue(answers.numbers_equal("2.0", "2"))
        self.assertFalse(answers.numbers_equal("2", "3"))
        self.assertFalse(answers.numbers_equal(None, "3"))

    def test_math_answers_equal_normalizes_latex(self):
        self.assertTrue(answers.math_answers_equal(r"\dfrac{1}{2}", r"\frac{1}{2}"))
        for prediction, label in [
            (r"\text{cm}", "cm"),
            (r"\frac{448}{15,625}", r"\frac{448}{15625}"),
            (r"\dfrac{448}{15,625}", r"\frac{448}{15625}"),
            ("10080", r"10,\!080"),
            ("11111111100", r"11,\! 111,\! 111,\! 100"),
            ("4,210_{5}", "4210_{5}"),
        ]:
            with self.subTest(prediction=prediction, label=label):
                self.assertTrue(answers.math_answers_equal(prediction, label))
        for prediction, label in [
            ("x", "y"),
            ("-21", "-2,1"),
            ("(63,1,-1)", "(6,31,-1)"),
            (r"(2,12) \cup (12102)", r"(2,12) \cup (12,102)"),
        ]:
            with self.subTest(prediction=prediction, label=label):
                self.assertFalse(answers.math_answers_equal(prediction, label))

    def test_math_answers_equal_drops_dollar_and_degree_markers(self):
        # MATH-500 labels write money as \$36 and angles as 90^\circ, while a
        # model often boxes the bare value or a differently escaped marker.
        for prediction, label in [
            ("36", r"\$36"),
            ("$36", r"\$36"),
            ("18.9", r"\$18.90"),
            ("18.90", r"\$18.90"),
            (r"\$18.90", r"\$18.90"),
            ("32348", r"\$32,\!348"),
            ("32,348", r"\$32,\!348"),
            ("90", r"90^\circ"),
            ("90.0", r"90^\circ"),
            (r"90^{\circ}", r"90^\circ"),
            (r"1,080^\circ", "1080"),
        ]:
            with self.subTest(prediction=prediction, label=label):
                self.assertTrue(answers.math_answers_equal(prediction, label))
        for prediction, label in [
            ("37", r"\$36"),
            ("18.95", r"\$18.90"),
            ("91", r"90^\circ"),
            (r"f \circ g", "fg"),
        ]:
            with self.subTest(prediction=prediction, label=label):
                self.assertFalse(answers.math_answers_equal(prediction, label))

    def test_math_answers_equal_braces_shorthand_and_drops_units(self):
        # MATH-500 labels write \frac43, \frac9{19} and 11\sqrt2 for the braced
        # forms models box, and some carry a unit as \text{ cents} or \mbox{ cm}^2.
        for prediction, label in [
            (r"\frac{4}{3}", r"\frac43"),
            (r"\dfrac{5}{9}", r"\frac 59"),
            (r"\frac{9}{19}", r"\frac9{19}"),
            (r"11\sqrt{2}", r"11\sqrt2"),
            (r"\frac{\sqrt{3}}{2}", r"\frac{\sqrt3}2"),
            (r"\frac{\pi}{2}", r"\frac\pi2"),
            (r"\sqrt[3]{2}", r"\sqrt[3]2"),
            (r"\frac{270}{7}", r"\frac{270}7\text{ degrees}"),
            ("5.4", r"5.4 \text{ cents}"),
            ("15", r"15\mbox{ cm}^2"),
            (r"864 \text{ square inches}", r"864 \mbox{ inches}^2"),
            ("east", r"\text{east}"),
        ]:
            with self.subTest(prediction=prediction, label=label):
                self.assertTrue(answers.math_answers_equal(prediction, label))
        for prediction, label in [
            (r"\frac{4}{3}", r"\frac34"),
            (r"\frac{1}{23}", r"\frac123"),
            (r"\sqrt{23}", r"\sqrt23"),
            ("5.5", r"5.4 \text{ cents}"),
            ("16", r"15\mbox{ cm}^2"),
        ]:
            with self.subTest(prediction=prediction, label=label):
                self.assertFalse(answers.math_answers_equal(prediction, label))

    def test_choice_prefers_explicit_markers(self):
        self.assertEqual(answers.extract_choice("A and B... Answer: C"), "C")
        self.assertEqual(answers.extract_choice("Option B fails.\n**Answer:** C"), "C")
        self.assertEqual(answers.extract_choice("Option B fails.\n**Answer**: C"), "C")
        self.assertEqual(
            answers.extract_choice("Option D fails.\nThe answer is: C"), "C"
        )
        self.assertEqual(
            answers.extract_choice(
                "This is a classic question. The correct answer is **C**."
            ),
            "C",
        )
        self.assertEqual(
            answers.extract_choice("This is a classic question. I pick (C)."), "C"
        )
        self.assertEqual(answers.extract_choice(r"So \boxed{C}."), "C")
        self.assertEqual(answers.extract_choice("答案：D"), "D")
        self.assertEqual(answers.extract_choice("I pick (B)."), "B")
        self.assertEqual(answers.extract_choice("Answer: E", "ABCDE"), "E")
        self.assertIsNone(answers.extract_choice("no idea"))

    def test_python_code_extraction(self):
        fenced = "text\n```python\ndef f():\n    return 1\n```\nmore"
        self.assertEqual(answers.extract_python_code(fenced), "def f():\n    return 1")
        bare = "Here:\ndef g(x):\n    return x\nDone."
        self.assertEqual(answers.extract_python_code(bare), "def g(x):\n    return x")
        self.assertIsNone(answers.extract_python_code("   "))
        body = "    total = 0\n    for x in xs:\n        total += x\n    return total\n"
        dedented = "total = 0\nfor x in xs:\n    total += x\nreturn total"
        self.assertEqual(answers.extract_python_code(f"```python\n{body}```"), dedented)
        self.assertEqual(answers.extract_python_code(body), dedented)

    def test_strip_reasoning_keeps_only_the_final_answer(self):
        strip = answers.strip_reasoning
        self.assertEqual(strip("plain 4"), "plain 4")
        self.assertEqual(strip("<think>\na\n</think>\n\nfinal"), "final")
        # a prompt-opened block leaves only the closing tag in the reply
        self.assertEqual(strip("a</think>b</think>\nfinal", "<think>\n"), "final")
        self.assertEqual(strip("<think>\ncut off at 4"), "")
        self.assertEqual(strip("cut off at 4", "user | <think>\n"), "")
        # a closed block earlier in the prompt (history, or thinking disabled)
        self.assertEqual(strip("4", "<think>\n\n</think>\n\n"), "4")

    def test_code_is_taken_from_the_answer_not_the_reasoning(self):
        label = {
            "prompt": 'def add(a, b):\n    """Add."""\n',
            "test": "def check(f):\n    assert f(1, 2) == 3\n",
            "entry_point": "add",
        }
        output = (
            "<think>\nfirst try:\n```python\ndef add(a, b):\n    return a - b\n```\n"
            "that is wrong\n</think>\n\n"
            "```python\ndef add(a, b):\n    return a + b\n```"
        )
        task = humaneval.HumanEvalTask()
        self.assertTrue(task.score(answers.strip_reasoning(output), label))

    def test_run_python_tests_reports_pass_fail_timeout_and_early_exit(self):
        self.assertTrue(answers.run_python_tests("assert 1 + 1 == 2\n"))
        self.assertFalse(answers.run_python_tests("assert 1 + 1 == 3\n"))
        self.assertFalse(
            answers.run_python_tests("import sys\nsys.exit(0)\nassert False\n")
        )
        self.assertFalse(
            answers.run_python_tests("while True:\n    pass\n", timeout_seconds=0.5)
        )

    def test_run_python_tests_does_not_read_program_output(self):
        """Program output of any size or encoding must not reach the benchmark."""
        self.assertTrue(
            answers.run_python_tests(
                "import sys\nsys.stdout.buffer.write(b'\\xff\\xfe')\nprint('x' * 100000)\n"
            )
        )
        with mock.patch.object(
            answers.subprocess, "run", wraps=answers.subprocess.run
        ) as run:
            answers.run_python_tests("print('chatty')\n")
        self.assertIs(run.call_args.kwargs["stdout"], answers.subprocess.DEVNULL)


class CodeTaskScoringTest(unittest.TestCase):
    def test_humaneval_scores_body_only_and_full_function_outputs(self):
        task = humaneval.HumanEvalTask()
        label = {
            "prompt": "from typing import List\n\ndef add(a: List[int]) -> int:\n",
            "test": "def check(candidate):\n    assert candidate([2, 3]) == 5\n",
            "entry_point": "add",
        }
        self.assertTrue(task.score("    return sum(a)", label))
        multi_line_body = (
            "    total = 0\n    for x in a:\n        total += x\n    return total\n"
        )
        self.assertTrue(task.score(f"```python\n{multi_line_body}```", label))
        self.assertTrue(task.score(multi_line_body, label))
        # Full function output without repeating prompt imports still passes.
        self.assertTrue(
            task.score(
                "```python\ndef add(a: List[int]) -> int:\n    return sum(a)\n```",
                label,
            )
        )
        self.assertFalse(
            task.score("def add(a: List[int]) -> int:\n    return 0", label)
        )
        # A __future__ import in the output stays ahead of the prompt's imports.
        self.assertTrue(
            task.score(
                "```python\nfrom __future__ import annotations\n\n"
                "def add(a: List[int]) -> int:\n    return sum(a)\n```",
                label,
            )
        )
        # Wrong solution ending with unittest.main() must not pass before check() runs.
        self.assertFalse(
            task.score(
                "```python\nimport unittest\n"
                "def add(a: List[int]) -> int:\n    return 0\n"
                "class T(unittest.TestCase):\n    def test_ok(self):\n        self.assertEqual(add([]), 0)\n"
                "if __name__ == '__main__':\n    unittest.main()\n```",
                label,
            )
        )

    def test_mbpp_runs_setup_then_asserts(self):
        task = mbpp.MBPPTask()
        label = {"setup": "import math", "tests": ["assert sq(3) == 9"]}
        self.assertTrue(task.score("def sq(x):\n    return x * x", label))
        self.assertFalse(task.score("def sq(x):\n    return x", label))
        self.assertFalse(task.score("", label))


class DatasetTaskTest(unittest.TestCase):
    def test_gsm8k_extracts_reference_answers_and_limits_rows(self):
        rows = [
            {"question": "Q1", "answer": "steps #### 1,200"},
            {"question": "Q2", "answer": "steps #### 7"},
        ]
        with mock.patch("datasets.load_dataset", return_value=rows):
            samples = GSM8KTask(num_samples=1).samples()
        self.assertEqual(len(samples), 1)
        self.assertTrue(samples[0].turns[0].startswith("Q1"))
        self.assertIn("boxed", samples[0].turns[0])
        self.assertEqual(samples[0].label, "1200")
        self.assertTrue(GSM8KTask().score(r"so \boxed{1200}", "1200"))

    def test_mtbench_keeps_both_turns_and_is_unscored(self):
        rows = [{"prompt": ["first", "second"]}]
        with mock.patch("datasets.load_dataset", return_value=rows):
            samples = MTBenchTask().samples()
        self.assertEqual(samples, [Sample(turns=["first", "second"])])
        self.assertFalse(MTBenchTask().scored)
        self.assertTrue(GSM8KTask().scored)

    def test_mmstar_loads_multimodal_messages_and_cleans_up(self):
        class _FakeImage:
            def convert(self, mode):
                return self

            def save(self, path, fmt):
                with open(path, "wb") as handle:
                    handle.write(b"fake-jpeg")

        question = "What?\nOptions:\nA. x\nB. y\nC. z\nD. w\nE. v"
        self.assertEqual(count_options(question), 5)
        self.assertEqual(count_options("no options"), 0)

        rows = [{"image": _FakeImage(), "question": question, "answer": "e"}]
        with mock.patch("datasets.load_dataset", return_value=rows):
            with MMStarTask(num_samples=1) as task:
                samples = task.samples()
                self.assertEqual(len(samples), 1)
                sample = samples[0]
                self.assertEqual(
                    sample.request_messages,
                    [
                        [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image"},
                                    {"type": "text", "text": question},
                                ],
                            }
                        ]
                    ],
                )
                self.assertEqual(sample.label, {"answer": "E", "choices": "ABCDE"})
                self.assertTrue(os.path.isfile(sample.image))
                self.assertTrue(task.score("Answer: E", sample.label))
                saved_path = sample.image
        self.assertFalse(os.path.exists(saved_path))

    def test_dataset_row_loading_and_label_mapping(self):
        gpqa_rows = [
            {
                "Question": "Physics Q?",
                "Correct Answer": "right",
                "Incorrect Answer 1": "w1",
                "Incorrect Answer 2": "w2",
                "Incorrect Answer 3": "w3",
            }
        ]
        with mock.patch("datasets.load_dataset", return_value=gpqa_rows):
            gpqa_samples = GPQATask(seed=0).samples()
        self.assertEqual(len(gpqa_samples), 1)
        self.assertIn(f"{gpqa_samples[0].label}) right", gpqa_samples[0].turns[0])
        self.assertTrue(
            GPQATask().score(f"Answer: {gpqa_samples[0].label}", gpqa_samples[0].label)
        )

        mmlu_rows = [
            {"question": "Q?", "choices": ["c0", "c1", "c2", "c3"], "answer": 2}
        ]
        with mock.patch("datasets.load_dataset", return_value=mmlu_rows) as load_mock:
            mmlu_samples = MMLUTask(subset=["abstract_algebra"]).samples()
        load_mock.assert_called_once_with("cais/mmlu", "abstract_algebra", split="test")
        self.assertEqual(mmlu_samples[0].label, "C")
        self.assertTrue(MMLUTask().score("Answer: C", mmlu_samples[0].label))

        ceval_rows = [
            {
                "question": "题?",
                "A": "甲",
                "B": "乙",
                "C": "丙",
                "D": "丁",
                "answer": "b",
            }
        ]
        with mock.patch("datasets.load_dataset", return_value=ceval_rows) as load_mock:
            ceval_samples = CEvalTask(subset=["accountant"]).samples()
        load_mock.assert_called_once_with(
            "ceval/ceval-exam", "accountant", split="test"
        )
        self.assertEqual(ceval_samples[0].label, "B")
        self.assertTrue(CEvalTask().score("答案：B", ceval_samples[0].label))

        aime_rows = [{"Problem": "Find x.", "Answer": 42}]
        with mock.patch("datasets.load_dataset", return_value=aime_rows):
            aime_samples = AIMETask().samples()
        self.assertEqual(aime_samples[0].label, "42")
        self.assertTrue(AIMETask().score(r"\boxed{42}", aime_samples[0].label))

        fin_rows = [
            {"question": "Rev?", "context": "2024: $10M"},
            {"question": "Plain?"},
        ]
        with mock.patch("datasets.load_dataset", return_value=fin_rows):
            fin_samples = FinanceQATask().samples()
        self.assertIn("2024: $10M", fin_samples[0].turns[0])
        self.assertEqual(fin_samples[1].turns, ["Plain?"])
        self.assertFalse(FinanceQATask().scored)

    def test_jsonl_drops_null_tool_calls(self):
        """A plain assistant turn exported with ``"tool_calls": null`` must load."""
        row = {
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello", "tool_calls": None},
                {"role": "user", "content": "more"},
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "null_tc.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            (sample,) = JsonlTask(path=path).samples()
        self.assertEqual(len(sample.request_messages), 2)
        self.assertEqual(
            sample.request_messages[1][1], {"role": "assistant", "content": "hello"}
        )

    def test_jsonl_supports_single_turn_and_multi_turn_conversations(self):
        rows = [
            {"prompt": "hello"},
            {"system": "be terse", "turns": ["q1", "q2"]},
            {
                "conversations": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "u1"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {
                                    "name": "ping",
                                    "arguments": '{"host": "localhost"}',
                                },
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "c1", "content": "ok"},
                    {"role": "assistant", "content": "done"},
                ]
            },
            {
                "conversations": [
                    {"from": "system", "value": "sg-sys"},
                    {"from": "human", "value": "h1"},
                    {"from": "gpt", "value": "g1"},
                    {"from": "human", "value": "h2"},
                ]
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "data.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row) + "\n")

            samples = JsonlTask(path=path).samples()
            self.assertEqual(len(samples), 4)
            self.assertEqual(samples[0], Sample(turns=["hello"]))
            self.assertEqual(
                samples[1], Sample(turns=["q1", "q2"], system_prompt="be terse")
            )
            # Recorded OpenAI/tool conversation splits before each assistant turn.
            self.assertEqual(len(samples[2].request_messages), 2)
            self.assertEqual(
                [m["role"] for m in samples[2].request_messages[0]],
                ["system", "user"],
            )
            self.assertEqual(
                [m["role"] for m in samples[2].request_messages[1]],
                ["system", "user", "assistant", "tool"],
            )
            self.assertEqual(
                samples[2].request_messages[1][2]["tool_calls"][0]["function"][
                    "arguments"
                ],
                {"host": "localhost"},
            )
            # ShareGPT with trailing human turn produces two recorded prefixes.
            self.assertEqual(len(samples[3].request_messages), 2)
            self.assertEqual(
                samples[3].request_messages[1][-1], {"role": "user", "content": "h2"}
            )

            # Live mode extracts user turns and system prompt instead of recorded replies.
            live = JsonlTask(
                path=path, num_samples=4, options={"history_mode": "live"}
            ).samples()
            self.assertEqual(live[3].system_prompt, "sg-sys")
            self.assertEqual(live[3].turns, ["h1", "h2"])
            self.assertIsNone(live[3].request_messages)

            # ShareGPT function_call maps to assistant and is preserved before observation.
            fc_path = os.path.join(tmpdir, "fc.jsonl")
            with open(fc_path, "w", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "conversations": [
                                {"from": "human", "value": "weather?"},
                                {"from": "function_call", "value": '{"name":"get_w"}'},
                                {"from": "observation", "value": "sunny"},
                                {"from": "gpt", "value": "It is sunny."},
                            ]
                        }
                    )
                    + "\n"
                )
            fc_samples = JsonlTask(path=fc_path).samples()
            self.assertEqual(len(fc_samples[0].request_messages), 2)
            self.assertEqual(
                [m["role"] for m in fc_samples[0].request_messages[1]],
                ["user", "assistant", "tool"],
            )

            # Unknown roles and malformed JSON include file path and line number.
            bad_role_path = os.path.join(tmpdir, "bad_role.jsonl")
            with open(bad_role_path, "w", encoding="utf-8") as handle:
                handle.write(
                    json.dumps({"conversations": [{"from": "mystery", "value": "hi"}]})
                    + "\n"
                )
            with self.assertRaisesRegex(ValueError, "unknown ShareGPT role"):
                JsonlTask(path=bad_role_path).samples()

            bad_json_path = os.path.join(tmpdir, "bad.jsonl")
            with open(bad_json_path, "w", encoding="utf-8") as handle:
                handle.write('{"prompt": "ok"}\n{not json\n')
            with self.assertRaisesRegex(ValueError, r"bad\.jsonl:2: invalid JSON"):
                JsonlTask(path=bad_json_path).samples()

            # Malformed tool_calls and function.arguments fail fast with file:line.
            bad_tc_path = os.path.join(tmpdir, "bad_tc.jsonl")
            with open(bad_tc_path, "w", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "conversations": [
                                {"role": "user", "content": "hi"},
                                {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "type": "function",
                                            "function": {
                                                "name": "ping",
                                                "arguments": "{bad json",
                                            },
                                        }
                                    ],
                                },
                            ]
                        }
                    )
                    + "\n"
                )
            with self.assertRaisesRegex(
                ValueError,
                r"bad_tc\.jsonl:1: invalid JSON in tool_calls\.function\.arguments",
            ):
                JsonlTask(path=bad_tc_path).samples()

            bad_tc_type_path = os.path.join(tmpdir, "bad_tc_type.jsonl")
            with open(bad_tc_type_path, "w", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "conversations": [
                                {"role": "user", "content": "hi"},
                                {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": "oops",
                                },
                            ]
                        }
                    )
                    + "\n"
                )
            with self.assertRaisesRegex(
                ValueError, r"bad_tc_type\.jsonl:1: 'tool_calls' must be a list"
            ):
                JsonlTask(path=bad_tc_type_path).samples()

            # Custom field option.
            custom_path = os.path.join(tmpdir, "custom.jsonl")
            with open(custom_path, "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"my_input": "abc"}) + "\n")
            custom = JsonlTask(
                path=custom_path, options={"field": "my_input"}
            ).samples()
            self.assertEqual(custom, [Sample(turns=["abc"])])

        with self.assertRaisesRegex(ValueError, "requires 'path'"):
            JsonlTask()
        with self.assertRaisesRegex(ValueError, "history_mode"):
            JsonlTask(path="/tmp/x.jsonl", options={"history_mode": "bad"})
        with self.assertRaisesRegex(ValueError, "does not support options: bogus"):
            JsonlTask(path="/tmp/x.jsonl", options={"bogus": 1})
        with self.assertRaisesRegex(ValueError, "option 'field'"):
            JsonlTask(path="/tmp/x.jsonl", options={"field": "  "})


class RegistryTest(unittest.TestCase):
    def test_builtin_tasks_are_registered(self):
        self.assertTrue(
            {
                "gsm8k",
                "math500",
                "humaneval",
                "mbpp",
                "mtbench",
                "ceval",
                "mmlu",
                "jsonl",
            }
            <= set(TASKS.names())
        )

    def test_unknown_task_lists_alternatives(self):
        with self.assertRaisesRegex(KeyError, "unknown task 'nope'; available: aime"):
            TASKS.get("nope")

    def test_duplicate_names_are_rejected(self):
        registry = TaskRegistry()

        @registry.register
        class First(BenchmarkTask):
            name = "dup"

            def load(self):
                return []

        with self.assertRaisesRegex(ValueError, "already registered"):

            @registry.register
            class Second(BenchmarkTask):
                name = "dup"

                def load(self):
                    return []

        registry.register(First)  # re-registering the same class is fine
        self.assertEqual(registry.names(), ["dup"])

    def test_subsets_are_rejected_unless_supported(self):
        with self.assertRaisesRegex(ValueError, "does not support subsets"):
            GSM8KTask(subset=["x"])

    def test_ceval_rejects_unknown_subjects_at_init(self):
        with self.assertRaisesRegex(ValueError, "unknown C-Eval subjects"):
            CEvalTask(subset=["not_a_subject"])

    def test_task_contract_rejects_invalid_arguments_and_supports_context_manager(self):
        with self.assertRaisesRegex(ValueError, "num_samples must be positive"):
            GSM8KTask(num_samples=0)
        with self.assertRaisesRegex(ValueError, "does not accept 'path'"):
            GSM8KTask(path="/tmp/ignored.jsonl")
        with self.assertRaisesRegex(ValueError, "does not support options"):
            GSM8KTask(options={"history_mode": "live"})

        cleaned = []

        class ScopedTask(BenchmarkTask):
            name = "scoped"

            def load(self):
                return []

            def cleanup(self):
                cleaned.append(True)

        with ScopedTask() as task:
            self.assertEqual(task.samples(), [])
        self.assertEqual(cleaned, [True])

    def test_sample_requires_exactly_one_prompt_representation(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            Sample()
        with self.assertRaisesRegex(ValueError, "exactly one"):
            Sample(turns=["hi"], request_messages=[[{"role": "user", "content": "hi"}]])
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            Sample(request_messages=[])
        with self.assertRaisesRegex(ValueError, "not a str"):
            Sample(turns="hello")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "image"):
            Sample(turns=["describe"], image="/tmp/a.jpg")

    def test_registry_rejects_non_task_classes(self):
        registry = TaskRegistry()
        with self.assertRaises(TypeError):
            registry.register(object)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
