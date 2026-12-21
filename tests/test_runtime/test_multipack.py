"""Token-budget DSpark plans, data flow, cursor validation and replay."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

from specforge.algorithms.common.providers import (
    MODEL_PROVENANCE_CONTRACT_KEY,
    StepRuntimeConfig,
)
from specforge.application.composition import resolve_run
from specforge.config.schema import TrainingConfig
from specforge.distributed import Topology
from specforge.launch import build_offline_runtime
from specforge.runtime.data_plane import FeatureDataLoader, LocalFeatureStore
from specforge.training.canonical_data import (
    build_collator,
    build_normalizer,
    build_reader,
)
from specforge.training.contracts import OptimizerSpec, SchedulerSpec
from specforge.training.multipack import Document, build_pack_plan, plan_packs
from specforge.training.schedule import multipack_total_steps
from tests.test_algorithms.test_dspark_multipack import runtime
from tests.test_algorithms.test_objectives import dspark_config
from tests.test_algorithms.test_varlen import make_run_config
from tests.test_runtime._fixtures import reference_runtime

SAMPLE_LENGTHS = [4, 9, 5, 2, 4, 3, 7, 10, 15, 7, 8, 4, 3, 3, 6, 5, 12, 11, 8]


def plan(lengths, rank=0, size=2, capacity=16, epochs=2):
    return plan_packs(
        [Document(n, n, n - 1) for n in lengths],
        capacity=capacity,
        replicas=size,
        rank=rank,
        num_epochs=epochs,
        seed=42,
        identity="fixture",
    )


def settings(**options):
    return dict(
        batching="multipack",
        attention_backend="sdpa",
        anchor_sampling="host",
        **options,
    )


class PlanTest(unittest.TestCase):
    def test_rounds_and_tail(self):
        lengths = [16, 5, 3, 4, 8, 15, 2, 10, 3, 5, 14, 6, 2, 9, 4, 3, 12]
        a, b = plan(lengths), plan(lengths, 1)
        self.assertEqual(a.contract, b.contract)
        self.assertEqual(a, plan(lengths))
        self.assertNotEqual(a.epochs[0], a.epochs[1])
        unequal = False
        for epoch, (x, y) in enumerate(zip(a.epochs, b.epochs, strict=True)):
            visited = []
            for left, right in zip(x, y, strict=True):
                both = left.indices + right.indices
                unequal |= len(left.indices) != len(right.indices)
                visited.extend(both)
                self.assertEqual(len(both), left.global_samples)
                self.assertEqual(sum(lengths[i] for i in both), left.global_tokens)
                for pack in (left, right):
                    self.assertLessEqual(sum(lengths[i] for i in pack.indices), 16)
                    if 0 in pack.indices:
                        self.assertEqual(pack.indices, (0,))
            dropped = a.contract["dropped_indices"][epoch]
            self.assertLess(len(dropped), 2)
            self.assertEqual(sorted(visited + dropped), list(range(len(lengths))))
        self.assertTrue(unequal)
        full = plan([65536] * 5, capacity=65536)
        self.assertEqual(full.rounds, (2, 2))
        self.assertEqual(list(map(len, full.contract["dropped_indices"])), [1, 1])

    def test_bad_plans(self):
        for lengths in ([17, 2], [3], [0, 1], [1, 1]):
            with self.assertRaises(ValueError):
                plan(lengths)
        self.assertEqual(multipack_total_steps((3, 5), 2, 100000), 4)
        self.assertEqual(multipack_total_steps((3, 4), 2, 3), 3)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            multipack_total_steps((3, 4), 2, None)
        p = plan([10] * 8)
        p.validate_cursor(0, 2, 4, 1, 2)
        for batch, samples in [(2, 2), (1, 2), (6, 12)]:
            with self.assertRaises(ValueError):
                p.validate_cursor(0, batch, samples, 1, 2)

    def test_cached_lengths_and_invalid_layouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_samples(root)
            refs = build_reader(
                str(root / "features"),
                strategy="dspark",
                keys=("input_ids", "loss_mask"),
            ).read()

            def build(max_len):
                return build_pack_plan(
                    refs,
                    max_len=max_len,
                    cache_dir=root,
                    capacity=16,
                    replicas=1,
                    rank=0,
                    seed=42,
                    num_epochs=1,
                )

            plan = build(32)
            # Every stored record has two padding tokens.
            self.assertEqual(
                sum(p.global_tokens for p in plan.epochs[0]),
                sum(SAMPLE_LENGTHS),
            )
            with patch(
                "specforge.training.multipack._inspect", side_effect=AssertionError
            ):
                self.assertEqual(plan, build(32))
            truncated = build(6)
            self.assertNotEqual(plan.contract["index"], truncated.contract["index"])
            self.assertEqual(
                truncated.contract["truncated_tokens"],
                sum(max(0, n - 6) for n in SAMPLE_LENGTHS),
            )
            path = root / "features/data_000.ckpt"
            sample = torch.load(path, weights_only=True)
            torch.save({**sample, "lengths": torch.tensor([2, 2])}, path)
            with self.assertRaisesRegex(ValueError, "one unpositioned"):
                build(32)
            sample["attention_mask"][0] = False
            torch.save(sample, path)
            with self.assertRaisesRegex(ValueError, "right-padding"):
                build(32)

    def test_seek_reads_only_local_documents(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_samples(root)
            keys = ("input_ids", "loss_mask")
            refs = build_reader(
                str(root / "features"), strategy="dspark", keys=keys
            ).read()
            schedule = plan(SAMPLE_LENGTHS)
            loader = FeatureDataLoader(
                LocalFeatureStore("offline"),
                refs=refs,
                strategy="dspark",
                pack_plan=schedule,
                per_sample_transform=build_normalizer(32, keys=keys),
                collate_fn=build_collator(keys=keys, varlen=True),
            )
            loader.set_epoch(1)
            loader.seek(1)
            group = schedule.epochs[1][1]
            with patch.object(
                loader, "_materialize", wraps=loader._materialize
            ) as read:
                batch = next(iter(loader))
                self.assertEqual(read.call_count, len(group.indices))
            self.assertEqual(
                batch.sample_ids, [refs[i].sample_id for i in group.indices]
            )
            offsets = batch.metadata["sample_offsets"]
            self.assertEqual(offsets[0], 0)
            self.assertEqual(offsets[-1], batch.tensors["input_ids"].numel())
            self.assertEqual(
                [b - a for a, b in zip(offsets, offsets[1:])],
                [SAMPLE_LENGTHS[i] for i in group.indices],
            )
            path = root / f"features/data_{group.indices[0]:03}.ckpt"
            changed = torch.load(path, weights_only=True)
            changed["attention_mask"][-2] = True
            torch.save(changed, path)
            loader.seek(1)
            with self.assertRaisesRegex(ValueError, "lengths changed"):
                next(iter(loader))

    def test_config(self):
        self.assertIsNone(TrainingConfig().pack_max_tokens)
        self.assertEqual(TrainingConfig(**settings()).pack_max_tokens, 65536)
        for kw in [
            dict(batch_size=2),
            dict(attention_backend="eager"),
            dict(anchor_sampling="device"),
        ]:
            with self.assertRaisesRegex(ValueError, "multipack"):
                TrainingConfig(**{**settings(), **kw})
        with self.assertRaisesRegex(ValueError, "multipack"):
            TrainingConfig(pack_max_tokens=16)
        with self.assertRaisesRegex(ValueError, "multipack"):
            resolve_run(
                make_run_config(
                    dspark_config(), online=True, training_overrides=settings()
                )
            )
        resolve_run(make_run_config(dspark_config(), training_overrides=settings()))


def write_samples(root):
    folder = root / "features"
    folder.mkdir()
    for i, n in enumerate(SAMPLE_LENGTHS):
        torch.manual_seed(i)
        torch.save(
            dict(
                input_ids=torch.randint(64, (n + 2,)),
                loss_mask=torch.ones(n + 2),
                attention_mask=torch.arange(n + 2) < n,
                hidden_states=torch.randn(n + 2, 64),
                target_last_hidden_states=torch.randn(n + 2, 32),
            ),
            folder / f"data_{i:03d}.ckpt",
        )


def trainer(root, output, *, rank, size, steps, capacity=16, resume=None):
    model = runtime(cap=5)
    cfg = make_run_config(
        dspark_config(kind="vanilla"),
        training_overrides=settings(pack_max_tokens=capacity),
    )
    algorithm = resolve_run(cfg).algorithm
    return build_offline_runtime(
        algorithm=algorithm,
        hidden_states_path=str(root / "features"),
        draft_model=model,
        target_head=None,
        eval_hidden_states_path=str(root / "features"),
        eval_interval=2,
        log_interval=1,
        logger=lambda *args: None,
        runtime=reference_runtime(sharding_strategy="NO_SHARD"),
        fsdp_sharding="NO_SHARD",
        run_id="multipack",
        output_dir=str(root / output),
        pack_cache_dir=str(root / "cache"),
        pack_max_tokens=capacity,
        max_len=32,
        seed=42,
        accumulation_steps=2,
        num_epochs=3,
        max_steps=steps,
        total_steps=5,
        resume_from=resume,
        optimizer_spec=OptimizerSpec(),
        scheduler_spec=SchedulerSpec(total_steps=5),
        max_grad_norm=1.0,
        topology=Topology(
            rank=rank,
            world_size=size,
            dp_group=dist.group.WORLD,
            world_group=dist.group.WORLD,
        ),
        dataloader_num_workers=1,
        strategy_kwargs=StepRuntimeConfig(
            options={},
            resume_contract={
                MODEL_PROVENANCE_CONTRACT_KEY: (("source_identity_format", "stat-v2"),)
            },
            allowed_missing_checkpoint_keys=frozenset(),
        ),
    )


def check_resume(rank, size, directory):
    root = Path(directory)
    dist.init_process_group(
        "gloo", init_method=(root / "group").as_uri(), rank=rank, world_size=size
    )
    try:
        from specforge.algorithms.objectives import inputs

        original = inputs.host_anchor_inputs
        visits = []

        def record(batch, **options):
            result = original(batch, **options)
            if options["epoch"] == -1:
                assert "sample_lengths" not in batch
            else:
                visits.append(
                    (
                        options["epoch"],
                        options["sample_ids"],
                        result["anchors"].tolist(),
                    )
                )
            return result

        with patch.object(inputs, "host_anchor_inputs", record):
            uninterrupted = trainer(root, "full", rank=rank, size=size, steps=5)
            assert uninterrupted.fit() == 5
            expected = visits.copy()
            visits.clear()
            partial = trainer(root, "partial", rank=rank, size=size, steps=1)
            assert partial.fit() == 1
            saved = str(root / "partial")
            resumed = trainer(
                root, "partial", rank=rank, size=size, steps=5, resume=saved
            )
            assert resumed.fit() == 5
            assert visits == expected
            torch.testing.assert_close(
                uninterrupted.runner.program.state_dict(),
                resumed.runner.program.state_dict(),
                rtol=0,
                atol=0,
            )
            with unittest.TestCase().assertRaisesRegex(ValueError, "multipack"):
                trainer(
                    root,
                    "partial",
                    rank=rank,
                    size=size,
                    steps=5,
                    resume=saved,
                    capacity=17,
                )
    finally:
        dist.destroy_process_group()


class ResumeTest(unittest.TestCase):
    @unittest.skipUnless(dist.is_gloo_available(), "needs Gloo")
    def test_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            write_samples(Path(directory))
            torch.multiprocessing.spawn(
                check_resume, args=(2, directory), nprocs=2, join=True
            )
