import json
import os
import tempfile
import unittest
from unittest import mock

from specforge.benchmarks.tasks import TASKS, BenchmarkTask, Sample, TaskRegistry
from specforge.benchmarks.tasks.aime import AIMETask
from specforge.benchmarks.tasks.ceval import CEvalTask
from specforge.benchmarks.tasks.financeqa import FinanceQATask
from specforge.benchmarks.tasks.gpqa import GPQATask
from specforge.benchmarks.tasks.gsm8k import GSM8KTask
from specforge.benchmarks.tasks.humaneval import HumanEvalTask
from specforge.benchmarks.tasks.jsonl import JsonlTask
from specforge.benchmarks.tasks.livecodebench import LiveCodeBenchTask
from specforge.benchmarks.tasks.math500 import Math500Task
from specforge.benchmarks.tasks.mbpp import MBPPTask
from specforge.benchmarks.tasks.mmlu import MMLUTask
from specforge.benchmarks.tasks.mmstar import MMStarTask
from specforge.benchmarks.tasks.mtbench import MTBenchTask
from specforge.benchmarks.tasks.simpleqa import SimpleQATask


class DatasetTaskTest(unittest.TestCase):
    def test_math_tasks_format_reasoning_prompts_and_limit_rows(self):
        gsm_rows = [
            {"question": "Q1", "answer": "steps #### 1,200"},
            {"question": "Q2", "answer": "steps #### 7"},
        ]
        with mock.patch("datasets.load_dataset", return_value=gsm_rows):
            samples = GSM8KTask(num_samples=1).samples()
        self.assertEqual(len(samples), 1)
        self.assertTrue(samples[0].turns[0].startswith("Q1"))
        self.assertIn("boxed", samples[0].turns[0])

        math_rows = [{"problem": "Find x+y.", "answer": "5"}]
        with mock.patch("datasets.load_dataset", return_value=math_rows):
            math_samples = Math500Task().samples()
        self.assertEqual(len(math_samples), 1)
        self.assertTrue(math_samples[0].turns[0].startswith("Find x+y."))
        self.assertIn("boxed", math_samples[0].turns[0])

        aime_rows = [{"Problem": "Find x.", "Answer": 42}]
        with mock.patch("datasets.load_dataset", return_value=aime_rows):
            aime_samples = AIMETask().samples()
        self.assertEqual(AIMETask.max_new_tokens, 32768)
        self.assertTrue(aime_samples[0].turns[0].startswith("Find x."))
        self.assertIn("boxed", aime_samples[0].turns[0])

    def test_code_tasks_format_prompts_with_signatures_and_tests(self):
        he_rows = [
            {
                "prompt": "def add(a: int, b: int) -> int:\n",
                "test": "assert add(1, 2) == 3",
                "entry_point": "add",
            }
        ]
        with mock.patch("datasets.load_dataset", return_value=he_rows):
            he_samples = HumanEvalTask().samples()
        self.assertEqual(len(he_samples), 1)
        self.assertIn(
            "```python\ndef add(a: int, b: int) -> int:", he_samples[0].turns[0]
        )

        mbpp_rows = [
            {
                "prompt": "Write a function to square a number.",
                "test_list": ["assert sq(3) == 9", "assert sq(4) == 16"],
            }
        ]
        with mock.patch("datasets.load_dataset", return_value=mbpp_rows):
            mbpp_samples = MBPPTask().samples()
        self.assertEqual(len(mbpp_samples), 1)
        self.assertIn("Write a function to square a number.", mbpp_samples[0].turns[0])
        self.assertIn("assert sq(3) == 9\nassert sq(4) == 16", mbpp_samples[0].turns[0])

    def test_mtbench_keeps_both_turns(self):
        rows = [{"prompt": ["first", "second"]}]
        with mock.patch("datasets.load_dataset", return_value=rows):
            samples = MTBenchTask().samples()
        self.assertEqual(samples, [Sample(turns=["first", "second"])])

    def test_mmstar_loads_multimodal_messages_and_cleans_up(self):
        class _FakeImage:
            def convert(self, mode):
                return self

            def save(self, path, fmt):
                with open(path, "wb") as handle:
                    handle.write(b"fake-jpeg")

        question = "What?\nOptions:\nA. x\nB. y\nC. z\nD. w\nE. v"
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
                self.assertTrue(os.path.isfile(sample.image))
                saved_path = sample.image
        self.assertFalse(os.path.exists(saved_path))

    def test_dataset_row_loading_and_prompt_formatting(self):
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
            gpqa_a = GPQATask(seed=0).samples()
            gpqa_b = GPQATask(seed=0).samples()
            gpqa_c = GPQATask(seed=1).samples()
        self.assertEqual(gpqa_a, gpqa_b)
        self.assertNotEqual(gpqa_a, gpqa_c)
        self.assertIn("Physics Q?", gpqa_a[0].turns[0])
        self.assertIn(") right", gpqa_a[0].turns[0])

        mmlu_rows = [
            {"question": "Q?", "choices": ["c0", "c1", "c2", "c3"], "answer": 2}
        ]
        with mock.patch("datasets.load_dataset", return_value=mmlu_rows) as load_mock:
            mmlu_samples = MMLUTask(subset=["abstract_algebra"]).samples()
        load_mock.assert_called_once_with("cais/mmlu", "abstract_algebra", split="test")
        self.assertIn("C) c2", mmlu_samples[0].turns[0])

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
        self.assertIn("B. 乙", ceval_samples[0].turns[0])

        fin_rows = [
            {"question": "Rev?", "context": "2024: $10M"},
            {"question": "Plain?"},
        ]
        with mock.patch("datasets.load_dataset", return_value=fin_rows):
            fin_samples = FinanceQATask().samples()
        self.assertIn("2024: $10M", fin_samples[0].turns[0])
        self.assertEqual(fin_samples[1].turns, ["Plain?"])

        with mock.patch(
            "datasets.load_dataset", return_value=[{"problem": "  Who?  "}]
        ):
            self.assertEqual(SimpleQATask().samples(), [Sample(turns=["Who?"])])

        with mock.patch(
            "datasets.load_dataset", return_value=[{"question_content": "  Solve. \n"}]
        ):
            self.assertEqual(LiveCodeBenchTask().samples(), [Sample(turns=["Solve."])])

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
                "aime",
                "ceval",
                "financeqa",
                "gpqa",
                "gsm8k",
                "humaneval",
                "jsonl",
                "livecodebench",
                "math500",
                "mbpp",
                "mmlu",
                "mmstar",
                "mtbench",
                "simpleqa",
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

    def test_sample_rejects_a_positional_label_in_the_image_slot(self):
        prefixes = [[{"role": "user", "content": "Which option?"}]]
        with self.assertRaises(TypeError):
            Sample([], None, prefixes, "A")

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
