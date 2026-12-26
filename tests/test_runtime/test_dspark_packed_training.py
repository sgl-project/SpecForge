"""Offline DSpark packing through the training composition root, without downloads."""

import gzip
import os
import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import torch.distributed as dist
from accelerate.utils import set_seed

from specforge.application import build_application_run, resolve_run
from specforge.config import load_config
from specforge.config.schema import TrainingConfig
from specforge.distributed import Topology
from specforge.training.checkpoint import CheckpointManager
from tests.test_algorithms.test_varlen import make_run_config
from tests.test_config.draft_fixtures import draft_config
from tests.test_modeling.test_canonical_dspark import model_config, moe_model_config
from tests.test_runtime import test_canonical_end_to_end as e2e


def _distributed_resume(rank, root):
    """Each worker checks its own optimizer/RNG and the shared data cursor."""
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root / 'store'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    topology = Topology(
        rank=rank, world_size=2, world_group=dist.group.WORLD, dp_group=dist.group.WORLD
    )
    test = unittest.TestCase()
    try:
        for directory, steps, resume in (
            ("reference", 4, False),
            ("restart", 1, False),
            ("restart", 4, True),
        ):
            overrides = [
                "training.pack_max_tokens=16",
                "training.accumulation_steps=2",
                "data.dataloader_num_workers=2",
                "training.log_interval=1",
                f"training.max_steps={steps}",
                f"output_dir={root / directory}",
            ]
            if resume:
                overrides.append(f"resume={e2e.checkpoint_dir(root / directory, 1)}")
            cfg = load_config(str(root / "run.yaml"), overrides)
            set_seed(cfg.training.seed)
            app = build_application_run(cfg, topology=topology)
            if directory == "reference":
                batches = list(app.trainer._loader)
                first = batches[0]
                test.assertEqual(len(first.sample_ids), (2, 3)[rank])
                test.assertEqual(first.metadata["ref_batch"].global_samples, 5)
                test.assertTrue(
                    all(b.tensors["input_ids"].numel() <= 16 for b in batches)
                )
                ids = [None, None]
                dist.all_gather_object(ids, [i for b in batches for i in b.sample_ids])
                test.assertTrue(set(ids[0]).isdisjoint(ids[1]))
                test.assertEqual(len(set(ids[0] + ids[1])), 17)
            logs = []
            app.trainer._controller.logger = lambda values, step: logs.append(values)
            test.assertEqual(app.run(), steps)
            if directory == "reference":
                metrics = logs[0]
                test.assertGreater(metrics["dspark/supervised_slots"], 0)
                test.assertNotIn("perf/global_supervised_tokens_per_second", metrics)
                for key, total in (
                    ("samples", 9),
                    (
                        "tokens",
                        sum(b.metadata["ref_batch"].global_tokens for b in batches[:2]),
                    ),
                ):
                    test.assertAlmostEqual(
                        metrics[f"perf/global_{key}_per_second"]
                        * metrics["perf/optimizer_step_time_s"],
                        total,
                        places=4,
                    )
            if steps == 1:
                saved = e2e.training_state(e2e.checkpoint_dir(root / directory, 1))
                test.assertEqual((saved["epoch_batch"], saved["epoch_samples"]), (2, 9))
        e2e.assert_same_state(
            test,
            e2e.training_state(e2e.checkpoint_dir(root / "restart", 4)),
            e2e.training_state(e2e.checkpoint_dir(root / "reference", 4)),
        )
        # Only rank one inspects this record. Both workers must fail before
        # starting the next training collective.
        dist.barrier()
        if rank == 1:
            path = sorted((root / "features").glob("*.ckpt"))[1]
            record = torch.load(path, weights_only=True)
            record["loss_mask"] = record["loss_mask"][:-1]
            torch.save(record, path)
        dist.barrier()
        with test.assertRaisesRegex(ValueError, "identical sequence lengths"):
            build_application_run(cfg, topology=topology)
    finally:
        dist.destroy_process_group()


class TestPackedTraining(unittest.TestCase):
    def test_opt_in_and_configuration_limits(self):
        self.assertIsNone(TrainingConfig().pack_max_tokens)
        for invalid in (0, -1, True, 1.5):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                TrainingConfig(pack_max_tokens=invalid)
        for draft, online, options in (
            (draft_config(), False, {}),
            (model_config(), True, {}),
            (moe_model_config(), False, {}),
            (model_config(), False, {"batch_size": 2}),
            (model_config(), False, {"batching": "varlen"}),
            (model_config(), False, {"attention_backend": "usp", "sp_ulysses_size": 2}),
        ):
            with self.subTest(online=online, options=options, draft=draft.architecture):
                cfg = make_run_config(
                    draft,
                    online=online,
                    training_overrides={"pack_max_tokens": 32, **options},
                )
                with self.assertRaisesRegex(ValueError, "pack_max_tokens"):
                    resolve_run(cfg)

    def test_offline_training_and_resume(self):
        # Nine records with eight real tokens each, two per row, then a singleton.
        # The third update straddles the epoch boundary.
        with TemporaryDirectory() as temp, e2e.process_group(Path(temp)):
            root = Path(temp)
            config = e2e.write_run(root, model_config(bound=True), records=9)
            options = (
                "training.pack_max_tokens=16",
                "training.accumulation_steps=2",
                "training.anchor_sampling=host",
                "training.total_steps=null",
                "training.max_steps=null",
            )
            app = e2e.build(config, *options)
            self.assertEqual(app.trainer._controller.total_steps, 5)
            self.assertEqual(app.run(), 5)
            output = root / "restart"
            # Pin the schedule when stopping early.
            pinned = (*options, f"output_dir={output}", "training.total_steps=5")
            self.assertEqual(e2e.train(config, *pinned, "training.max_steps=3"), 3)
            cut = e2e.checkpoint_dir(output, 3)
            saved = CheckpointManager.read_resume_state(str(cut))
            self.assertEqual(saved["packing"]["rounds"], [5, 5])
            self.assertEqual(
                (saved["epoch"], saved["epoch_batch"], saved["epoch_samples"]),
                (1, 1, 2),
            )
            resume = (*pinned, f"resume={cut}")
            self.assertEqual(e2e.train(config, *resume), 5)
            e2e.assert_same_state(
                self,
                e2e.training_state(e2e.checkpoint_dir(output, 5)),
                e2e.training_state(e2e.checkpoint_dir(root / "reference", 5)),
                atol=e2e.recomputed_tolerance(),
            )
            for override in (
                "training.pack_max_tokens=17",
                "training.pack_max_tokens=null",
            ):
                with self.assertRaisesRegex(
                    ValueError, "packing|offline_sampler_version"
                ):
                    e2e.build(config, *resume, override)
            # A new manifest of the same size cannot silently reuse the plan.
            (root / "features" / "0.ckpt").rename(root / "features" / "other.ckpt")
            with self.assertRaisesRegex(ValueError, "packing"):
                e2e.build(config, *resume)

    def test_default_and_evaluation_keep_the_original_reader(self):
        with TemporaryDirectory() as temp, e2e.process_group(Path(temp)):
            root = Path(temp)
            config = e2e.write_run(root, model_config(bound=True), records=3)
            options = (
                f"data.eval_hidden_states_path={root / 'features'}",
                "training.eval_interval=1",
                "training.max_steps=1",
            )
            for packed in (False, True):
                extra = ("training.pack_max_tokens=32",) if packed else ()
                app = e2e.build(
                    config, *options, *extra, f"output_dir={root / str(packed)}"
                )
                train_batch = next(iter(app.trainer._loader))
                self.assertEqual("sample_lengths" in train_batch.tensors, packed)
                self.assertEqual(len(train_batch.sample_ids), 3 if packed else 1)
                evaluation = list(app.trainer._controller.eval_data_factory())
                self.assertEqual(len(evaluation), 3)
                for batch in evaluation:
                    self.assertNotIn("sample_lengths", batch.tensors)
                    self.assertEqual(batch.tensors["input_ids"].shape, (1, 9))
                self.assertEqual(app.run(), 1)

    def test_truncation_gzip_and_zero_anchor_windows(self):
        with TemporaryDirectory() as temp, e2e.process_group(Path(temp)):
            root = Path(temp)
            config = e2e.write_run(root, model_config(bound=True), records=2)
            features = root / "features"
            first = features / "0.ckpt"
            record = torch.load(first, weights_only=True)
            record["loss_mask"].zero_()
            with gzip.open(features / "0.ckpt.gz", "wb") as stream:
                torch.save(record, stream)
            first.unlink()
            with self.assertRaisesRegex(ValueError, "budget of 7"):
                e2e.build(config, "training.pack_max_tokens=7")
            options = (
                "training.pack_max_tokens=12",
                "data.max_length=6",
                "training.max_steps=1",
            )
            app = e2e.build(config, *options)
            batch = next(iter(app.trainer._loader))
            self.assertEqual(batch.tensors["sample_lengths"].tolist(), [6, 6])
            self.assertEqual(app.run(), 1)
            torch.save(record, features / "1.ckpt")
            with self.assertRaisesRegex(ValueError, "global loss denominator"):
                e2e.train(config, *options)
            torch.save(dict(record, lengths=torch.tensor([3, 6])), features / "1.ckpt")
            with self.assertRaisesRegex(ValueError, "one native document"):
                e2e.build(config, *options)

    @unittest.skipUnless(dist.is_gloo_available(), "requires Gloo")
    def test_two_ranks_resume_with_unequal_local_document_counts(self):
        with (
            TemporaryDirectory() as temp,
            patch.dict(os.environ, SPECFORGE_DEVICE="cpu"),
        ):
            root = Path(temp)
            e2e.write_run(root, model_config(bound=True), records=17, runtime="fsdp")
            for path in sorted((root / "features").glob("*.ckpt"))[::3]:
                record = torch.load(path, weights_only=True)
                record["attention_mask"][4:] = 0
                torch.save(record, path)
            torch.multiprocessing.spawn(_distributed_resume, args=(root,), nprocs=2)
