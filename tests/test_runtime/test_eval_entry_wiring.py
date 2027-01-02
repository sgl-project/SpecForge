# coding=utf-8
"""CPU wiring gates for configured eval on the one ``specforge train`` path."""

import os
import types
import unittest
from unittest import mock

from specforge.config import Config
from specforge.config.draft.codec import encode_config
from specforge.distributed import Topology
from specforge.training.assembly import (
    ModelBundle,
    _prepare_prompts,
    build_training_run,
)
from tests.test_algorithms.fixtures import builtin_algorithm_registry
from tests.test_config.draft_fixtures import draft_config
from tests.test_runtime._fixtures import reference_runtime

ALGORITHM = builtin_algorithm_registry().resolve("eagle3")


class TestEvalAssembly(unittest.TestCase):
    def test_prompt_preparation_honors_eval_path_and_cache_key_overrides(self):
        cfg = Config.model_validate(
            {
                "draft": encode_config(draft_config()),
                "model": {
                    "target_model_path": "target",
                },
                "data": {
                    "train_data_path": "/train.jsonl",
                    "cache_key": "train-cache",
                },
                "training": {"max_steps": 1},
                "deployment": {
                    "mode": "disaggregated",
                    "disaggregated": {
                        "control_dir": "/tmp/eval-prompt-control",
                        "backend": "mooncake",
                        "server_urls": ["http://capture.invalid:30000"],
                        "mooncake_metadata_server": (
                            "http://metadata.invalid:35880/metadata"
                        ),
                        "mooncake_master_server_addr": "master.invalid:35551",
                        "mooncake_protocol": "tcp",
                    },
                },
            }
        )
        tokenizer = object()
        with mock.patch(
            "specforge.data.prompt_builder.prepare_prompt_tasks",
            return_value=[{"task_id": "eval"}],
        ) as prepare:
            result = _prepare_prompts(
                cfg,
                tokenizer,
                algorithm=ALGORITHM,
                draft_config=object(),
                path="/eval.jsonl",
                cache_key="eval-cache",
            )

        self.assertEqual(result, [{"task_id": "eval"}])
        self.assertEqual(prepare.call_args.args[:2], ("/eval.jsonl", tokenizer))
        self.assertEqual(prepare.call_args.kwargs["cache_key"], "eval-cache")

    def test_offline_config_wires_eval_into_the_unified_runtime(self):
        cfg = Config.model_validate(
            {
                "draft": encode_config(draft_config()),
                "model": {
                    "target_model_path": "target",
                    "vocab_mapping_path": "mapping.pt",
                },
                "data": {
                    "hidden_states_path": "/train-features",
                    "eval_hidden_states_path": "/eval-features",
                },
                "training": {"eval_interval": 7, "seed": 19},
            }
        )
        bundle = ModelBundle(
            model=object(),
            draft_model=object(),
            draft_config=object(),
            target_head=object(),
            strategy_kwargs={},
        )
        trainer = object()
        topology = Topology()
        with (
            mock.patch(
                "specforge.training.assembly.build_model_bundle",
                return_value=bundle,
            ),
            mock.patch(
                "specforge.launch.build_offline_runtime", return_value=trainer
            ) as build,
        ):
            run = build_training_run(cfg, algorithm=ALGORITHM, topology=topology)

        self.assertIs(run.trainer, trainer)
        self.assertIs(build.call_args.kwargs["topology"], topology)
        self.assertEqual(build.call_args.kwargs["eval_interval"], 7)
        self.assertEqual(build.call_args.kwargs["seed"], 19)
        self.assertEqual(
            build.call_args.kwargs["eval_hidden_states_path"], "/eval-features"
        )


class TestEvalLaunch(unittest.TestCase):
    @staticmethod
    def _offline_algorithm(reader):
        provider = types.SimpleNamespace(build_reader=reader)
        return types.SimpleNamespace(
            name="eagle3",
            providers=types.SimpleNamespace(offline_for=lambda _modality: provider),
        )

    def test_offline_eval_factory_reuses_io_contract_and_keeps_partial_batch(self):
        from specforge.launch import _make_offline_eval_data_factory

        refs = [object(), object(), object()]
        reader_calls = []

        def reader(path, **kwargs):
            reader_calls.append((path, kwargs))
            return types.SimpleNamespace(read=lambda: refs)

        collate = mock.Mock(name="collate")
        transform = mock.Mock(name="transform")
        algorithm = self._offline_algorithm(reader)
        store = object()
        with (
            mock.patch("specforge.launch.LocalFeatureStore", return_value=store),
            mock.patch(
                "specforge.launch._offline_io", return_value=(collate, transform)
            ),
        ):
            factory = _make_offline_eval_data_factory(
                algorithm=algorithm,
                modality="text",
                hidden_states_path="/eval-features",
                run_id="run",
                batch_size=2,
                max_len=128,
                ttt_length=5,
                use_usp_preprocess=False,
                topology=Topology(),
                dataloader_num_workers=3,
            )

        with mock.patch.dict(os.environ):
            os.environ.pop("CLONE_ON_FETCH", None)
            first_wrapper = factory()
            second_wrapper = factory()
        first = first_wrapper.loader
        second = second_wrapper.loader
        self.assertIsNot(first, second)
        self.assertIsNone(first_wrapper.pad_loader)
        self.assertIs(first.store, store)
        self.assertEqual(first._refs, refs)
        self.assertIs(first.collate_fn, collate)
        self.assertIs(first.per_sample_transform, transform)
        self.assertFalse(first.clone_on_fetch)
        self.assertFalse(first.drop_last)
        self.assertEqual(first.num_workers, 3)
        self.assertEqual(
            reader_calls,
            [
                (
                    "/eval-features",
                    {"run_id": "run-eval", "ttt_length": 5, "max_len": 128},
                )
            ],
        )

    def test_eval_shards_count_every_sample_once(self):
        import math

        from specforge.launch import _shard_eval_refs
        from specforge.runtime.contracts import SampleRef

        refs = [
            SampleRef(
                sample_id=f"s{index}",
                run_id="run-eval",
                source_task_id=None,
                feature_store_uri=f"file:///eval/{index}.ckpt",
                feature_keys={},
                feature_specs={},
                strategy="dflash",
            )
            for index in range(5)
        ]
        for dp_size in (1, 2, 3, 4, 8):
            for batch_size in (1, 2):
                with self.subTest(dp_size=dp_size, batch_size=batch_size):
                    shards = [
                        _shard_eval_refs(
                            refs,
                            topology=Topology(
                                rank=rank, world_size=dp_size, dp_rank=rank
                            ),
                            use_usp_preprocess=False,
                            batch_size=batch_size,
                        )
                        for rank in range(dp_size)
                    ]
                    batch_counts = {
                        math.ceil(len(real) / batch_size) + len(pad)
                        for real, pad in shards
                    }
                    # Every rank runs the exact same number of eval batches.
                    self.assertEqual(len(batch_counts), 1)
                    # At most one padding batch is ever needed per rank.
                    self.assertTrue(all(len(pad) in (0, 1) for _real, pad in shards))
                    counted = sorted(
                        ref.sample_id for real, _pad in shards for ref in real
                    )
                    self.assertEqual(counted, [ref.sample_id for ref in refs])
        # Empty eval datasets yield zero real and zero padding refs.
        self.assertEqual(
            _shard_eval_refs(
                [],
                topology=Topology(rank=0, world_size=2, dp_rank=0),
                use_usp_preprocess=False,
                batch_size=2,
            ),
            ([], []),
        )

    def test_eval_padding_loader_tags_pad_batches_and_forwards_close(self):
        import torch

        from specforge.launch import _EvalPaddingLoader
        from specforge.runtime.contracts import TrainBatch
        from specforge.training.contracts import EVAL_PADDING_METADATA_KEY

        real_batch = TrainBatch(
            sample_ids=["s0", "s1"],
            strategy="dflash",
            tensors={"loss_mask": torch.ones(2, 3, dtype=torch.long)},
            metadata={"source": "real"},
        )
        pad_batch = TrainBatch(
            sample_ids=["s0"],
            strategy="dflash",
            tensors={"loss_mask": torch.ones(1, 3, dtype=torch.long)},
            metadata={"source": "pad"},
        )

        class _Closable:
            def __init__(self, items):
                self.items = items
                self.closed = False

            def __iter__(self):
                return iter(self.items)

            def close(self):
                self.closed = True

        real_loader = _Closable([real_batch])
        pad_loader = _Closable([pad_batch])
        loader = _EvalPaddingLoader(real_loader, pad_loader)
        seen_real, seen_pad = list(loader)
        self.assertNotIn(EVAL_PADDING_METADATA_KEY, seen_real.metadata)
        self.assertTrue(seen_pad.metadata[EVAL_PADDING_METADATA_KEY])
        self.assertNotIn(EVAL_PADDING_METADATA_KEY, pad_batch.metadata)
        self.assertEqual(seen_pad.tensors["loss_mask"].tolist(), [[1, 1, 1]])
        loader.close()
        self.assertTrue(real_loader.closed)
        self.assertTrue(pad_loader.closed)

    def test_offline_builder_passes_eval_factory_to_the_one_trainer(self):
        from specforge.launch import build_offline_runtime

        reader = lambda *_args, **_kwargs: types.SimpleNamespace(read=lambda: [])
        collate = mock.Mock(name="collate")
        transform = mock.Mock(name="transform")
        algorithm = self._offline_algorithm(reader)
        eval_factory = mock.Mock(name="eval_factory")
        runtime = reference_runtime()
        trainer = object()
        with (
            mock.patch("specforge.launch.DataFlowController"),
            mock.patch("specforge.launch.LocalFeatureStore"),
            mock.patch(
                "specforge.launch._offline_io", return_value=(collate, transform)
            ),
            mock.patch(
                "specforge.launch._make_offline_eval_data_factory",
                return_value=eval_factory,
            ),
            mock.patch(
                "specforge.launch._assemble_trainer", return_value=trainer
            ) as assemble,
        ):
            result = build_offline_runtime(
                algorithm=algorithm,
                hidden_states_path="/train",
                eval_hidden_states_path="/eval",
                eval_interval=3,
                draft_model=object(),
                target_head=object(),
                optimizer_factory=object(),
                runtime=runtime,
                run_id="run",
                output_dir="/out",
                seed=31,
                topology=Topology(),
            )

        self.assertIs(result, trainer)
        self.assertIs(assemble.call_args.kwargs["runtime"], runtime)
        self.assertEqual(assemble.call_args.kwargs["eval_interval"], 3)
        self.assertIs(assemble.call_args.kwargs["eval_data_factory"], eval_factory)
        self.assertTrue(
            callable(assemble.call_args.kwargs["ref_source"]["refs_for_epoch"])
        )
        self.assertFalse(assemble.call_args.kwargs["ref_source"]["clone_on_fetch"])
        self.assertEqual(
            assemble.call_args.kwargs["checkpoint_extra"]["sampler_seed"], 31
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
