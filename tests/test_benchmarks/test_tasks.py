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
from specforge.benchmarks.tasks.ceval import CEvalTask
from specforge.benchmarks.tasks.gsm8k import GSM8KTask
from specforge.benchmarks.tasks.jsonl import JsonlTask
from specforge.benchmarks.tasks.mmstar import count_options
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
        self.assertTrue(answers.math_answers_equal(r"\text{cm}", "cm"))
        self.assertFalse(answers.math_answers_equal("x", "y"))

    def test_choice_prefers_explicit_markers(self):
        self.assertEqual(answers.extract_choice("A and B... Answer: C"), "C")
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

    def test_run_python_tests_reports_pass_fail_and_timeout(self):
        self.assertTrue(answers.run_python_tests("assert 1 + 1 == 2\n"))
        self.assertFalse(answers.run_python_tests("assert 1 + 1 == 3\n"))
        self.assertFalse(
            answers.run_python_tests("while True:\n    pass\n", timeout_seconds=0.5)
        )


class CodeTaskScoringTest(unittest.TestCase):
    def test_humaneval_scores_body_only_and_full_function_outputs(self):
        task = humaneval.HumanEvalTask()
        label = {
            "prompt": "def add(a, b):\n",
            "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n",
            "entry_point": "add",
        }
        self.assertTrue(task.score("    return a + b", label))
        self.assertTrue(
            task.score("```python\ndef add(a, b):\n    return a + b\n```", label)
        )
        self.assertFalse(task.score("def add(a, b):\n    return a - b", label))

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

    def test_mmstar_option_counting(self):
        question = "What?\nOptions: A. x\nB. y\nC. z\nD. w\nE. v"
        self.assertEqual(count_options(question), 5)
        self.assertEqual(count_options("no options"), 0)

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
                        "tool_calls": [{"id": "c1", "type": "function"}],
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

    def test_registry_rejects_non_task_classes(self):
        registry = TaskRegistry()
        with self.assertRaises(TypeError):
            registry.register(object)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
