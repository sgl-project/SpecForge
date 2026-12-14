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


def _shared_sha256_worker(rank, directory, data_path, expected):
    import torch.distributed as dist

    import scripts.prepare_hidden_states as script

    dist.init_process_group(
        "gloo",
        init_method="file://" + directory + "/rendezvous",
        rank=rank,
        world_size=2,
    )
    try:
        reads = []
        file_sha256 = script._file_sha256

        def counting_sha256(path):
            reads.append(path)
            return file_sha256(path)

        with mock.patch.object(script, "_file_sha256", counting_sha256):
            digest = script._shared_file_sha256(data_path)
        assert digest == expected, (rank, digest, expected)
        assert reads == ([data_path] if rank == 0 else []), (rank, reads)

        # A failed hash on rank 0 must fail every rank instead of hanging.
        missing = str(Path(directory) / "missing.jsonl")
        try:
            script._shared_file_sha256(missing)
        except RuntimeError as exc:
            assert "failed to hash data file" in str(exc), str(exc)
        else:
            raise AssertionError(f"rank {rank} did not raise")
    finally:
        dist.destroy_process_group()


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
        self.assertFalse(hasattr(args, "strategy"))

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
    """Rewriting the data file at the same path must not reuse old rows."""

    @staticmethod
    def _tokenizer():
        from tests.test_data.test_parser_and_preprocessing_contracts import (
            _offline_hf_tokenizer,
        )

        return _offline_hf_tokenizer()

    def _capture_once(self, root, data_path, answer):
        import json
        from contextlib import nullcontext

        from datasets import Dataset

        import scripts.prepare_hidden_states as script

        with open(data_path, "w", encoding="utf-8") as stream:
            row = {
                "id": "0",
                "conversations": [
                    {"role": "user", "content": "Where?"},
                    {"role": "assistant", "content": answer},
                ],
            }
            stream.write(json.dumps(row) + "\n")

        args = SimpleNamespace(
            num_io_threads=1,
            output_path=str(Path(root) / "out"),
            cache_dir=str(Path(root) / "cache"),
            target_model_path="target",
            dist_timeout=1,
            capture_backend="sglang",
            data_path=data_path,
            build_dataset_num_proc=1,
            num_samples=None,
            trust_remote_code=False,
            chat_template="qwen",
            max_length=512,
            is_preformatted=False,
            batch_size=1,
            num_workers=0,
            io_queue_size=1,
            file_group_size=1,
            compress=False,
            compression_level=1,
        )
        plan = SimpleNamespace(
            draft_config=SimpleNamespace(draft_vocab_size=8, vocab_size=128),
            strategy="eagle3",
            capture_method="eagle3",
            capture_layers=(1,),
            loss_mask_filter=None,
            layout=None,
        )
        captured = []

        class Generator:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def generate(self, data_loader, **kwargs):
                captured.extend(data_loader.dataset)

        from_generator = Dataset.from_generator
        hf_cache = str(Path(root) / "hf_dataset")

        def isolated_from_generator(*args, **kwargs):
            kwargs["cache_dir"] = hf_cache  # keep the repository cache untouched
            return from_generator(*args, **kwargs)

        with (
            mock.patch.object(script, "parse_args", return_value=args),
            mock.patch(
                "specforge.checkpoint.resolve.read_target_config", return_value={}
            ),
            mock.patch.object(
                script, "resolve_offline_capture_plan", return_value=plan
            ),
            mock.patch("specforge.config.draft.codec.encode_config", return_value={}),
            mock.patch.object(script, "load_tokenizer", return_value=self._tokenizer()),
            mock.patch.object(script, "_generate_shared_vocab_mapping"),
            mock.patch.object(
                script, "build_capture_client", return_value=nullcontext()
            ),
            mock.patch.object(script, "HiddenStatesGenerator", Generator),
            mock.patch.object(
                script.Dataset, "from_generator", isolated_from_generator
            ),
            mock.patch.dict("os.environ", {"WORLD_SIZE": "1"}),
        ):
            script.main()
        self.assertEqual(len(captured), 1)
        return captured[0]["input_ids"].flatten().tolist()

    def test_rewritten_data_file_is_tokenized_again(self):
        tokenizer = self._tokenizer()

        def contains(ids, text):
            word = tokenizer.encode(text, add_special_tokens=False)
            return any(
                ids[i : i + len(word)] == word for i in range(len(ids) - len(word) + 1)
            )

        with tempfile.TemporaryDirectory() as root:
            data_path = str(Path(root) / "train.jsonl")
            first = self._capture_once(root, data_path, "Paris")
            second = self._capture_once(root, data_path, "Berlin")
        self.assertTrue(contains(first, "Paris"))
        self.assertTrue(contains(second, "Berlin"))
        self.assertFalse(contains(second, "Paris"))


class SharedFileSha256Test(unittest.TestCase):
    def _write(self, directory):
        import hashlib

        data_path = str(Path(directory) / "train.jsonl")
        Path(data_path).write_bytes(b'{"id": "0"}\n')
        return data_path, hashlib.sha256(b'{"id": "0"}\n').hexdigest()

    def test_hashes_locally_without_process_group(self):
        import torch.distributed as dist

        from scripts.prepare_hidden_states import _shared_file_sha256

        self.assertFalse(dist.is_initialized())
        with tempfile.TemporaryDirectory() as directory:
            data_path, expected = self._write(directory)
            self.assertEqual(_shared_file_sha256(data_path), expected)

    def test_rank_zero_hashes_once_and_broadcasts(self):
        with tempfile.TemporaryDirectory() as directory:
            data_path, expected = self._write(directory)
            torch.multiprocessing.spawn(
                _shared_sha256_worker,
                args=(directory, data_path, expected),
                nprocs=2,
                join=True,
            )


class ProcessedDatasetCacheKeyTest(unittest.TestCase):
    @staticmethod
    def _key(content_sha256="a" * 64, template="{{ messages }}"):
        from scripts.prepare_hidden_states import processed_dataset_cache_key

        args = SimpleNamespace(
            data_path="train.jsonl",
            max_length=512,
            chat_template="qwen",
            target_model_path="target",
            num_samples=None,
            is_preformatted=False,
        )
        tokenizer = SimpleNamespace(chat_template=template)
        return processed_dataset_cache_key(
            args, tokenizer=tokenizer, content_sha256=content_sha256
        )

    def test_key_is_stable_for_identical_inputs(self):
        self.assertEqual(self._key(), self._key())

    def test_key_changes_with_data_content(self):
        self.assertNotEqual(self._key(), self._key(content_sha256="b" * 64))

    def test_key_changes_with_tokenizer_chat_template(self):
        self.assertNotEqual(self._key(), self._key(template="{{ other }}"))
        self.assertNotEqual(self._key(), self._key(template=None))


if __name__ == "__main__":
    unittest.main()
