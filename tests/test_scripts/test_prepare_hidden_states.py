import gzip
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from scripts.prepare_hidden_states import (
    HiddenStatesGenerator,
    _generate_shared_vocab_mapping,
    _resolve_draft_vocab_size,
    parse_args,
    resolve_offline_capture_plan,
)
from tests.test_algorithms.fixtures import builtin_algorithm_registry

REPO_ROOT = Path(__file__).resolve().parents[2]


class PrepareHiddenStatesCaptureLayersTest(unittest.TestCase):
    def test_cli_requires_explicit_draft(self):
        argv = [
            "prepare_hidden_states.py",
            "--server-urls",
            "http://localhost:30000",
            "--target-model-path",
            "target",
            "--data-path",
            "data.jsonl",
        ]
        with mock.patch("sys.argv", argv), self.assertRaises(SystemExit):
            parse_args()
        preset = "specforge/config/draft/presets/qwen3-4b-dspark.yaml"
        with mock.patch("sys.argv", argv + ["--draft", preset]):
            args = parse_args()
        self.assertEqual(args.draft, preset)
        self.assertEqual((args.chat_template, args.max_length), ("llama3", 2048))
        self.assertFalse(args.is_preformatted)
        self.assertFalse(args.train_only_last_turn)
        self.assertEqual(args.build_dataset_num_proc, 8)
        self.assertFalse(hasattr(args, "strategy"))

    def test_preprocessing_defaults_and_explicit_overrides(self):
        import yaml

        recipe = REPO_ROOT / "examples/configs/offline/colocated/qwen3-8b-dflash.yaml"
        config = yaml.safe_load(recipe.read_text())
        config["data"].update(
            is_preformatted=True, train_only_last_turn=True, build_dataset_num_proc=2
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.yaml"
            path.write_text(yaml.safe_dump(config))
            argv = [
                "prepare_hidden_states.py",
                "-c",
                str(path),
                "--server-urls",
                "http://localhost:30000",
                "--data-path",
                "data.jsonl",
            ]
            with mock.patch("sys.argv", argv):
                args = parse_args()
            self.assertEqual((args.chat_template, args.max_length), ("qwen", 3072))
            self.assertTrue(args.is_preformatted)
            self.assertTrue(args.train_only_last_turn)
            self.assertEqual(args.build_dataset_num_proc, 2)
            overrides = [
                "--chat-template",
                "llama3",
                "--max-length",
                "2048",
                "--no-is-preformatted",
                "--no-train-only-last-turn",
                "--build-dataset-num-proc",
                "1",
            ]
            with mock.patch("sys.argv", argv + overrides):
                args = parse_args()
            self.assertEqual((args.chat_template, args.max_length), ("llama3", 2048))
            self.assertFalse(args.is_preformatted)
            self.assertFalse(args.train_only_last_turn)
            self.assertEqual(args.build_dataset_num_proc, 1)

    def test_strategy_capture_plans_use_draft_owned_layers_and_schemas(self):
        expected = {
            "eagle3": (
                "qwen3-8b-eagle3.yaml",
                (1, 17, 32),
                {
                    "input_ids",
                    "loss_mask",
                    "hidden_states",
                    "target_last_hidden_states",
                },
            ),
            "dflash": (
                "qwen3-8b-dflash.yaml",
                (1, 9, 17, 25, 33),
                {
                    "input_ids",
                    "loss_mask",
                    "hidden_states",
                },
            ),
            "domino": (
                "qwen3-8b-domino.yaml",
                (1, 9, 17, 25, 33),
                {"input_ids", "loss_mask", "hidden_states"},
            ),
            "dspark": (
                "qwen3-4b-dspark.yaml",
                (1, 9, 17, 25, 33),
                {
                    "input_ids",
                    "loss_mask",
                    "hidden_states",
                    "target_last_hidden_states",
                },
            ),
        }
        for strategy, (config_name, layers, feature_names) in expected.items():
            args = SimpleNamespace(
                objective=None,
                objective_options={},
                target_model_path="target",
                draft=str(REPO_ROOT / "specforge/config/draft/presets" / config_name),
                trust_remote_code=False,
                cache_dir=None,
                output_path="offline-features",
                max_length=128,
            )
            target_config = dict(
                num_hidden_layers=40,
                hidden_size=2560 if strategy == "dspark" else 4096,
                vocab_size=151936,
            )
            with self.subTest(strategy=strategy):
                plan = resolve_offline_capture_plan(args, target_config)
                self.assertEqual(strategy, plan.strategy)
                expected_capture_method = {
                    "eagle3": "eagle3",
                    "dspark": "dspark",
                }.get(strategy, "dflash")
                self.assertEqual(expected_capture_method, plan.capture_method)
                self.assertEqual(layers, plan.capture_layers)
                self.assertEqual(feature_names, set(plan.layout.output_names))
                if strategy == "eagle3":
                    self.assertIsNone(plan.loss_mask_filter)
                else:
                    self.assertTrue(plan.loss_mask_filter([0, 1, 1]))
                    self.assertFalse(plan.loss_mask_filter([1, 0, 1]))


class PrepareHiddenStatesSerializationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = builtin_algorithm_registry()

    @staticmethod
    def _generator(*, compress: bool) -> HiddenStatesGenerator:
        generator = HiddenStatesGenerator.__new__(HiddenStatesGenerator)
        generator.compress = compress
        generator.compression_level = 1
        return generator

    @staticmethod
    def _sources():
        return {
            "input_ids": torch.tensor([1, 2, 3]),
            "loss_mask": torch.tensor([1, 1, 0]),
            "aux_hidden_states": torch.arange(120, dtype=torch.float32).reshape(
                1, 3, 5 * 8
            ),
            "last_hidden_states": torch.arange(24, dtype=torch.float32).reshape(
                1, 3, 8
            ),
        }

    def test_saves_each_strategy_schema_compressed_and_uncompressed(self):
        cases = (
            ("eagle3", False),
            ("dflash", True),
            ("domino", False),
            ("dspark", True),
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            for strategy, compress in cases:
                with self.subTest(strategy=strategy, compress=compress):
                    provider = self.registry.resolve(strategy).providers.offline_for(
                        "text"
                    )
                    record = provider.capture_layout.materialize(self._sources())
                    suffix = ".ckpt.gz" if compress else ".ckpt"
                    output_file = output_dir / f"{strategy}{suffix}"

                    generator = self._generator(compress=compress)
                    generator._save_tensor_sync(record, str(output_file))

                    if compress:
                        with gzip.open(output_file, "rb") as stream:
                            restored = torch.load(stream, weights_only=True)
                    else:
                        restored = torch.load(output_file, weights_only=True)
                    self.assertEqual(set(record), set(restored))
                    for feature_name, tensor in record.items():
                        self.assertTrue(
                            torch.equal(tensor, restored[feature_name]),
                            feature_name,
                        )

    def test_nan_in_any_strategy_mapped_tensor_skips_the_record(self):
        provider = self.registry.resolve("dflash").providers.offline_for("text")
        sources = self._sources()
        sources["aux_hidden_states"][0, 0, 0] = torch.nan
        record = provider.capture_layout.materialize(sources)

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_file = Path(temporary_directory) / "nan.ckpt"
            generator = self._generator(compress=False)
            with mock.patch("builtins.print") as print_warning:
                generator._save_tensor_sync(record, str(output_file))

            self.assertFalse(output_file.exists())
            print_warning.assert_called_once()
            warning = str(print_warning.call_args.args[0])
            self.assertIn("hidden_states", warning)
            self.assertIn(str(output_file), warning)


class PrepareHiddenStatesVocabMappingTest(unittest.TestCase):
    def test_prefers_resolved_draft_vocab_size(self):
        config = SimpleNamespace(vocab_size=16, draft_vocab_size=8)
        self.assertEqual(_resolve_draft_vocab_size(config), 8)

    def test_resolves_vocab_size_fallback(self):
        self.assertEqual(_resolve_draft_vocab_size(SimpleNamespace(vocab_size=16)), 16)

    def test_does_not_fallback_when_draft_vocab_size_is_explicitly_none(self):
        config = SimpleNamespace(vocab_size=16, draft_vocab_size=None)
        with self.assertRaisesRegex(ValueError, "positive"):
            _resolve_draft_vocab_size(config)

    def test_rejects_invalid_resolved_vocab_size(self):
        for value in (None, True, 0, -1, "16"):
            with self.subTest(value=value):
                config = SimpleNamespace(draft_vocab_size=value)
                with self.assertRaisesRegex(ValueError, "positive"):
                    _resolve_draft_vocab_size(config)

    def test_global_rank_zero_generates_fixed_mapping_path(self):
        with tempfile.TemporaryDirectory() as directory:
            expected = Path(directory) / "vocab_mapping" / "vocab_mapping.pt"

            def generate(**kwargs):
                path = Path(kwargs["cache_dir"]) / f"{kwargs['cache_key']}.pt"
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "d2t": torch.zeros(4, dtype=torch.long),
                        "t2d": torch.zeros(8, dtype=torch.bool),
                    },
                    path,
                )
                return str(path)

            with (
                mock.patch(
                    "scripts.prepare_hidden_states.generate_vocab_mapping_file",
                    side_effect=generate,
                ) as generate_mock,
                mock.patch(
                    "scripts.prepare_hidden_states.dist.is_initialized",
                    return_value=True,
                ),
                mock.patch(
                    "scripts.prepare_hidden_states.dist.get_rank", return_value=0
                ),
                mock.patch(
                    "scripts.prepare_hidden_states.dist.broadcast_object_list"
                ) as broadcast,
            ):
                actual = _generate_shared_vocab_mapping(
                    object(),
                    output_path=directory,
                    target_vocab_size=8,
                    draft_vocab_size=4,
                )

            self.assertEqual(actual, str(expected))
            self.assertTrue(expected.is_file())
            generate_mock.assert_called_once()
            broadcast.assert_called_once()


class CanonicalCaptureTest(unittest.TestCase):
    def test_run_config_captures_what_its_loss_needs(self):
        """--draft resolves the default loss; -c run.yaml carries training.loss."""
        import yaml

        from specforge.config.draft.codec import encode_config
        from tests.test_config.draft_fixtures import draft_config
        from tests.test_runtime.test_canonical_training import target_directory

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = target_directory(root)
            draft = root / "draft.yaml"
            draft.write_text(yaml.safe_dump(encode_config(draft_config())))
            run = root / "run.yaml"
            run.write_text(
                yaml.safe_dump(
                    {
                        "model": {"target_model_path": str(target)},
                        "draft": str(draft),
                        "data": {"hidden_states_path": str(root / "features")},
                        "training": {
                            "attention_backend": "eager",
                            "loss": {"terms": {"token": {"kind": "kl"}}},
                        },
                    }
                )
            )
            argv = [
                "prepare_hidden_states.py",
                "--server-urls",
                "http://localhost:30000",
                "--data-path",
                "data.jsonl",
            ]
            selections = {
                "draft": ["--draft", str(draft), "--target-model-path", str(target)],
                "config": ["-c", str(run)],
            }
            plans = {}
            for name, selection in selections.items():
                with mock.patch("sys.argv", argv + selection):
                    args = parse_args()
                self.assertEqual(args.target_model_path, str(target))
                plans[name] = resolve_offline_capture_plan(args)
            self.assertIsNone(plans["draft"].layout.last_hidden_feature)
            self.assertEqual(
                plans["config"].layout.last_hidden_feature,
                "target_last_hidden_states",
            )
            other = ["--target-model-path", str(root / "other")]
            with (
                mock.patch("sys.argv", argv + selections["config"] + other),
                mock.patch("sys.stderr"),
                self.assertRaises(SystemExit),
            ):
                parse_args()
            legacy = root / "legacy.yaml"
            legacy.write_text(
                yaml.safe_dump(
                    {
                        "model": {"target_model_path": str(target)},
                        "data": {"hidden_states_path": str(root / "features")},
                    }
                )
            )
            # A run file that names no draft is refused when it is read.
            with (
                mock.patch("sys.argv", argv + ["-c", str(legacy)]),
                self.assertRaisesRegex(ValueError, "requires draft"),
            ):
                resolve_offline_capture_plan(parse_args())

    def test_eagle_yaml_capture_matches_training_inputs(self):
        import yaml

        from specforge.config.draft.codec import encode_config
        from specforge.training.canonical_data import normalize_sample
        from tests.test_modeling.test_canonical_eagle3 import model_config as eagle
        from tests.test_modeling.test_canonical_peagle import model_config as peagle
        from tests.test_runtime.test_canonical_training import target_directory

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = target_directory(root)
            for factory in (eagle, peagle):
                draft = factory(target_width=32)
                path = root / "draft.yaml"
                path.write_text(yaml.safe_dump(encode_config(draft)))
                argv = [
                    "prepare_hidden_states.py",
                    "--draft",
                    str(path),
                    "--target-model-path",
                    str(target),
                    "--server-urls",
                    "http://localhost:30000",
                    "--data-path",
                    "data.jsonl",
                ]
                with mock.patch("sys.argv", argv):
                    args = parse_args()
                plan = resolve_offline_capture_plan(args)
                self.assertEqual(plan.capture_method, "eagle3")
                self.assertEqual(
                    plan.capture_layers,
                    draft.spec_config.target_features.target_layer_ids,
                )
                record = plan.layout.materialize(
                    {
                        "input_ids": torch.tensor([1, 2, 3]),
                        "loss_mask": torch.tensor([1, 1, 0]),
                        "aux_hidden_states": torch.randn(
                            1, 3, len(plan.capture_layers) * 32
                        ),
                        "last_hidden_states": torch.randn(1, 3, 32),
                    }
                )
                self.assertEqual(
                    set(record),
                    {
                        "input_ids",
                        "loss_mask",
                        "hidden_states",
                        "target_last_hidden_states",
                    },
                )
                sample = normalize_sample(record, keys=tuple(record), max_len=3)
                self.assertEqual(sample["target_last_hidden_states"].shape, (1, 3, 32))
                self.assertEqual(sample["input_ids"].tolist(), [[1, 2, 3]])


class PrepareHiddenStatesDatasetCacheTest(unittest.TestCase):
    """Dataset caches in prepare_hidden_states.py must track content, slicing, and rank-0 broadcast."""

    @staticmethod
    def _tokenizer(chat_template=None):
        from tests.test_data.test_parser_and_preprocessing_contracts import (
            _offline_hf_tokenizer,
        )

        tok = _offline_hf_tokenizer()
        if chat_template is not None:
            tok.chat_template = chat_template
        return tok

    def _run_main_capture(
        self,
        root: str,
        data_path: str,
        *,
        num_samples=None,
        loss_mask_filter=None,
        tokenizer=None,
        chat_template="qwen",
        is_preformatted=False,
        train_only_last_turn=False,
        return_masks=False,
    ):
        from contextlib import nullcontext

        import scripts.prepare_hidden_states as script

        tok = self._tokenizer() if tokenizer is None else tokenizer
        args = SimpleNamespace(
            num_io_threads=1,
            output_path=str(Path(root) / "out"),
            cache_dir=str(Path(root) / "cache"),
            target_model_path="target",
            dist_timeout=1,
            capture_backend="sglang",
            data_path=data_path,
            build_dataset_num_proc=1,
            num_samples=num_samples,
            trust_remote_code=False,
            chat_template=chat_template,
            max_length=512,
            train_only_last_turn=train_only_last_turn,
            is_preformatted=is_preformatted,
            batch_size=1,
            num_workers=0,
            io_queue_size=1,
            file_group_size=1,
            compress=False,
            compression_level=1,
        )
        plan = SimpleNamespace(
            draft_config=SimpleNamespace(draft_vocab_size=8, vocab_size=128),
            strategy="dflash" if loss_mask_filter is not None else "eagle3",
            capture_method="dflash" if loss_mask_filter is not None else "eagle3",
            capture_layers=(1,),
            loss_mask_filter=loss_mask_filter,
            minimum_loss_tokens=1,
            layout=None,
        )
        captured = []

        class RecordingGenerator:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def generate(self, data_loader, **kwargs):
                captured.extend(data_loader.dataset)

        with (
            mock.patch.object(script, "parse_args", return_value=args),
            mock.patch(
                "specforge.checkpoint.resolve.read_target_config", return_value={}
            ),
            mock.patch.object(
                script, "resolve_offline_capture_plan", return_value=plan
            ),
            mock.patch("specforge.config.draft.codec.encode_config", return_value={}),
            mock.patch.object(script, "load_tokenizer", return_value=tok),
            mock.patch.object(script, "_generate_shared_vocab_mapping"),
            mock.patch.object(
                script, "build_capture_client", return_value=nullcontext()
            ),
            mock.patch.object(script, "HiddenStatesGenerator", RecordingGenerator),
            mock.patch.dict("os.environ", {"WORLD_SIZE": "1"}),
        ):
            script.main()
        if return_masks:
            return [row["loss_mask"].flatten().tolist() for row in captured]
        return [row["input_ids"].flatten().tolist() for row in captured]

    def test_qwen4_requires_segment_tokenizer_only_for_structured_input(self):
        import json

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "train.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "conversations": [
                            {"role": "user", "content": "Q"},
                            {"role": "assistant", "content": "A"},
                        ],
                        "text": "<|im_start|>assistant\n<think>why</think>A<|im_end|>",
                    }
                )
                + "\n"
            )
            for template in ("qwen4", "qwen4-non-thinking"):
                with self.subTest(template=template):
                    with self.assertRaisesRegex(
                        ValueError, "tokenize_segment.*--trust-remote-code"
                    ):
                        self._run_main_capture(root, str(path), chat_template=template)
                    rows = self._run_main_capture(
                        root, str(path), chat_template=template, is_preformatted=True
                    )
                    self.assertEqual(len(rows), 1)

    def test_last_turn_changes_masks_even_with_a_warm_cache(self):
        import json

        tok = self._tokenizer(
            "{% for m in messages %}<|im_start|>{{ m.role }}\n"
            "{{ m.content }}<|im_end|>\n{% endfor %}"
        )
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "train.jsonl"
            messages = [
                {"role": "user", "content": "Q1"},
                {"role": "assistant", "content": "answer one"},
                {"role": "user", "content": "Q2"},
                {"role": "assistant", "content": "answer two"},
            ]
            path.write_text(json.dumps({"conversations": messages}) + "\n")
            masks = [
                self._run_main_capture(
                    root,
                    str(path),
                    tokenizer=tok,
                    train_only_last_turn=last,
                    return_masks=True,
                )[0]
                for last in (False, True, False)
            ]
            self.assertEqual(masks[0], masks[2])
            self.assertGreater(sum(masks[1]), 0)
            self.assertEqual(sum(masks[0]), 2 * sum(masks[1]))
            final_start = masks[1].index(1)
            self.assertEqual(masks[0][final_start:], masks[1][final_start:])

    def test_skip_truncated_last_answer_before_sample_limit(self):
        import json

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "train.jsonl"
            rows = [
                {
                    "conversations": [
                        {"role": "user", "content": "Q"},
                        {"role": "assistant", "content": "first"},
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": "last"},
                    ]
                }
                for question in ("x" * 600, "short")
            ]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            masks = self._run_main_capture(
                root,
                str(path),
                num_samples=1,
                train_only_last_turn=True,
                return_masks=True,
            )
            self.assertEqual(len(masks), 1)
            self.assertGreater(sum(masks[0]), 0)
            self.assertLess(len(masks[0]), 512)

    def test_rewritten_data_file_is_reloaded_and_retokenized(self):
        import json

        tokenizer = self._tokenizer()

        def has_word(ids, word):
            needle = tokenizer.encode(word, add_special_tokens=False)
            return any(
                ids[i : i + len(needle)] == needle
                for i in range(len(ids) - len(needle) + 1)
            )

        with tempfile.TemporaryDirectory() as root:
            data_path = str(Path(root) / "train.jsonl")
            for answer, stale in (("Paris", "Berlin"), ("Berlin", "Paris")):
                row = {
                    "id": "0",
                    "conversations": [
                        {"role": "user", "content": "Where?"},
                        {"role": "assistant", "content": answer},
                    ],
                }
                Path(data_path).write_text(json.dumps(row) + "\n", encoding="utf-8")
                rows = self._run_main_capture(root, data_path, tokenizer=tokenizer)
                self.assertEqual(len(rows), 1)
                self.assertTrue(has_word(rows[0], answer))
                self.assertFalse(has_word(rows[0], stale))

            self.assertFalse((Path(root) / "cache" / "hf_dataset").exists())
            self.assertTrue((Path(root) / "cache" / "processed_dataset").is_dir())

    def test_preselected_num_samples_cache_does_not_poison_filtered_capture(self):
        import json

        tokenizer = self._tokenizer()
        with tempfile.TemporaryDirectory() as root:
            data_path = str(Path(root) / "two_rows.jsonl")
            rows = [
                {
                    "id": "0",
                    "conversations": [
                        {"role": "user", "content": "Q1"},
                        {"role": "assistant", "content": "Hi"},
                    ],
                },
                {
                    "id": "1",
                    "conversations": [
                        {"role": "user", "content": "Q2"},
                        {
                            "role": "assistant",
                            "content": "A much longer eligible assistant response here",
                        },
                    ],
                },
            ]
            Path(data_path).write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )

            # First run: unfiltered strategy with num_samples=1 pre-slices dataset to 1 row.
            unfiltered = self._run_main_capture(
                root,
                data_path,
                num_samples=1,
                loss_mask_filter=None,
                tokenizer=tokenizer,
            )
            self.assertEqual(len(unfiltered), 1)

            # Second run: filtered strategy requiring > 4 supervised tokens with num_samples=1
            # must tokenize the full 2-row dataset rather than reusing the 1-row cache.
            filtered = self._run_main_capture(
                root,
                data_path,
                num_samples=1,
                loss_mask_filter=lambda mask: sum(int(x) for x in mask) > 4,
                tokenizer=tokenizer,
            )
            self.assertEqual(len(filtered), 1)
            self.assertGreater(len(filtered[0]), len(unfiltered[0]))

    def test_shared_fingerprint_hashes_only_on_rank_zero_and_propagates_errors(self):
        import scripts.prepare_hidden_states as script

        # Rank 0 computes and broadcasts.
        sent = []
        with (
            mock.patch.object(script.dist, "is_initialized", return_value=True),
            mock.patch.object(script, "_rank", return_value=0),
            mock.patch.object(
                script, "data_file_fingerprint", return_value="digest-123"
            ) as fp_mock,
            mock.patch.object(
                script.dist,
                "broadcast_object_list",
                side_effect=lambda obj, src=0: sent.append(obj[0]),
            ),
        ):
            self.assertEqual(
                script._resolve_shared_data_fingerprint("train.jsonl"), "digest-123"
            )
            fp_mock.assert_called_once_with("train.jsonl")
            self.assertEqual(sent, [{"fingerprint": "digest-123"}])

        # Non-zero rank never touches disk and receives rank 0's digest.
        with (
            mock.patch.object(script.dist, "is_initialized", return_value=True),
            mock.patch.object(script, "_rank", return_value=2),
            mock.patch.object(script, "data_file_fingerprint") as fp_mock,
            mock.patch.object(
                script.dist,
                "broadcast_object_list",
                side_effect=lambda obj, src=0: obj.__setitem__(
                    0, {"fingerprint": "digest-123"}
                ),
            ),
        ):
            self.assertEqual(
                script._resolve_shared_data_fingerprint("train.jsonl"), "digest-123"
            )
            fp_mock.assert_not_called()

        # Rank 0 failure propagates cleanly to peers without hanging.
        with (
            mock.patch.object(script.dist, "is_initialized", return_value=True),
            mock.patch.object(script, "_rank", return_value=1),
            mock.patch.object(script, "data_file_fingerprint") as fp_mock,
            mock.patch.object(
                script.dist,
                "broadcast_object_list",
                side_effect=lambda obj, src=0: obj.__setitem__(
                    0, {"error": "FileNotFoundError: missing"}
                ),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "FileNotFoundError: missing"):
                script._resolve_shared_data_fingerprint("missing.jsonl")
            fp_mock.assert_not_called()

    def test_persisted_ckpt_preserves_int64_loss_mask_for_resumed_offline_validation(
        self,
    ):
        import json
        from contextlib import contextmanager

        import scripts.prepare_hidden_states as script
        from specforge.data.preprocessing import build_eagle3_dataset_from_jsonl
        from specforge.runtime.data_plane.feature_dataloader import FeatureDataLoader
        from specforge.runtime.data_plane.feature_store import LocalFeatureStore
        from specforge.runtime.data_plane.offline_reader import OfflineManifestReader
        from specforge.training.canonical_data import build_collator, build_normalizer

        tokenizer = self._tokenizer()
        with tempfile.TemporaryDirectory() as root:
            data_path = Path(root) / "resume.jsonl"
            output_dir = Path(root) / "out"
            rows = [
                {
                    "conversations": [
                        {"role": "user", "content": "Q1"},
                        {"role": "assistant", "content": "Answer one"},
                    ]
                },
                {
                    "conversations": [
                        {"role": "user", "content": "Q2"},
                        {"role": "assistant", "content": "Answer two"},
                    ]
                },
            ]
            data_path.write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )

            ds = build_eagle3_dataset_from_jsonl(
                data_path,
                tokenizer=tokenizer,
                chat_template="qwen",
                max_length=64,
                shuffle_seed=None,
                num_proc=1,
            )
            self.assertEqual(ds.features["loss_mask"].feature.feature.dtype, "int8")
            direct = script._capture_input(
                {
                    "input_ids": torch.tensor([11, 12], dtype=torch.int32),
                    "attention_mask": torch.tensor([1, 1], dtype=torch.int8),
                    "loss_mask": torch.tensor([0, 1], dtype=torch.int8),
                }
            )
            self.assertEqual(direct["input_ids"].dtype, torch.long)
            self.assertEqual(direct["loss_mask"].dtype, torch.long)

            # Simulate an existing pre-PR checkpoint with int64 loss_mask at index 0.
            seq_len_0 = int(ds[0]["input_ids"].numel())
            preexisting = output_dir / "rows_0-2000" / "data_0.ckpt"
            preexisting.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "input_ids": torch.ones(seq_len_0, dtype=torch.long),
                    "loss_mask": torch.ones(seq_len_0, dtype=torch.long),
                    "hidden_state": torch.zeros(1, seq_len_0, 8, dtype=torch.float32),
                    "aux_hidden_state": torch.zeros(
                        1, seq_len_0, 24, dtype=torch.float32
                    ),
                },
                preexisting,
            )

            class FakeCaptureClient:
                @contextmanager
                def capture_rows(self, token_rows, sample_ids=None):
                    yield [
                        {
                            "aux_hidden_states": torch.zeros(
                                1, len(ids), 24, dtype=torch.float32
                            ),
                            "last_hidden_states": torch.zeros(
                                1, len(ids), 8, dtype=torch.float32
                            ),
                        }
                        for ids in token_rows
                    ]

            data_loader = torch.utils.data.DataLoader(
                ds, batch_size=2, shuffle=False, collate_fn=script._collate_rows
            )
            with script.HiddenStatesGenerator(
                FakeCaptureClient(), num_io_threads=1
            ) as gen:
                gen.generate(data_loader, output_path=str(output_dir), start_idx=0)

            resumed_ckpt = output_dir / "rows_0-2000" / "data_1.ckpt"
            self.assertTrue(resumed_ckpt.is_file())
            saved = torch.load(resumed_ckpt, weights_only=True)
            self.assertEqual(saved["input_ids"].dtype, torch.long)
            self.assertEqual(saved["loss_mask"].dtype, torch.long)

            # Strict offline feature validation across mixed pre-PR + post-PR batch.
            reader = OfflineManifestReader(
                str(output_dir), strategy="eagle3", validate_files=True
            )
            refs = reader.read()
            self.assertEqual(len(refs), 2)
            keys = ("input_ids", "loss_mask", "hidden_state", "aux_hidden_state")
            loader = FeatureDataLoader(
                LocalFeatureStore(),
                refs=refs,
                strategy="eagle3",
                batch_size=2,
                per_sample_transform=build_normalizer(64, keys=keys),
                collate_fn=build_collator(keys=keys),
            )
            batches = list(loader)
            self.assertEqual(len(batches), 1)
            self.assertEqual(batches[0].tensors["loss_mask"].dtype, torch.long)

    def test_rejects_non_positive_num_samples(self):
        import scripts.prepare_hidden_states as script

        for bad in ("0", "-3"):
            with (
                mock.patch(
                    "sys.argv",
                    [
                        "prepare_hidden_states.py",
                        "--target-model-path",
                        "target",
                        "--draft",
                        "qwen3-8b-eagle3",
                        "--data-path",
                        "train.jsonl",
                        "--server-urls",
                        "http://127.0.0.1:30000",
                        "--num-samples",
                        bad,
                    ],
                ),
                self.assertRaises(SystemExit),
            ):
                script.parse_args()


if __name__ == "__main__":
    unittest.main()
