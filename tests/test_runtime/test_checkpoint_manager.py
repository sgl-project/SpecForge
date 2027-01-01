# coding=utf-8
"""CheckpointManager gates: atomic/complete-dir scanning, timeline rewind,
run-scoped pointers and best meta, is_better/update_best API, read_resume_state,
plus a 2-process gloo pass over save + per-rank resume. CPU-only.
"""

import inspect
import json
import os
import shutil
import socket
import tempfile
import unittest
from datetime import timedelta
from unittest import mock

import torch

METRIC = "eval/simulated_acc_len"
LOGGER = "specforge.training.checkpoint"


def _mgr(out, run_id="run", **kw):
    from specforge.training.checkpoint import CheckpointManager

    return CheckpointManager(out, run_id, **kw)


def _state(step, **extra):
    return {"draft_state_dict": {"w": torch.zeros(1)}, "global_step": step, **extra}


def _steps(mgr):
    return sorted(step for step, _ in mgr._all_checkpoints())


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestLayoutAndAtomicity(unittest.TestCase):
    def test_incomplete_dir_is_invisible(self):
        from specforge.training.checkpoint import STATE_FILE

        out = tempfile.mkdtemp(prefix="ckpt_atomic_")
        mgr = _mgr(out)
        mgr.save(_state(1), 1)
        mgr.save(_state(2), 2)
        # a truncated save: step dir exists but STATE_FILE never landed
        os.makedirs(os.path.join(out, "run-step5"))
        self.assertEqual(_steps(mgr), [1, 2])
        os.remove(os.path.join(out, "run-latest"))
        self.assertEqual(
            os.path.realpath(mgr.latest_dir()), os.path.realpath(mgr.checkpoint_dir(2))
        )
        leftovers = [
            f for _, _, files in os.walk(out) for f in files if f.endswith(".tmp")
        ]
        self.assertEqual(leftovers, [], "atomic writes must not leave .tmp files")
        self.assertTrue(os.path.isfile(os.path.join(mgr.checkpoint_dir(2), STATE_FILE)))

    def test_latest_requires_symlink_and_shadow_is_repaired(self):
        from specforge.training.checkpoint import STATE_FILE

        out = tempfile.mkdtemp(prefix="ckpt_shadow_")
        mgr = _mgr(out)
        mgr.save(_state(1), 1)
        link = os.path.join(out, "run-latest")
        # materialized shadow: a real dir (with a plausible STATE_FILE) at the
        # link path, e.g. from a copier that dereferenced the symlink
        os.remove(link)
        os.makedirs(link)
        shutil.copy(os.path.join(mgr.checkpoint_dir(1), STATE_FILE), link)
        got = mgr.latest_dir()
        self.assertEqual(os.path.realpath(got), os.path.realpath(mgr.checkpoint_dir(1)))
        self.assertNotEqual(os.path.realpath(got), os.path.realpath(link))

        mgr.save(_state(2), 2)
        self.assertTrue(os.path.islink(link))
        self.assertEqual(
            os.path.realpath(link), os.path.realpath(mgr.checkpoint_dir(2))
        )

        os.remove(link)
        with open(link, "w") as fh:
            fh.write("x")
        self.assertEqual(
            os.path.realpath(mgr.latest_dir()),
            os.path.realpath(mgr.checkpoint_dir(2)),
        )
        mgr.save(_state(3), 3)
        self.assertTrue(os.path.islink(link))
        self.assertEqual(
            os.path.realpath(link), os.path.realpath(mgr.checkpoint_dir(3))
        )


class TestRewind(unittest.TestCase):
    def test_save_rewinds_future_steps_and_clears_best(self):
        out = tempfile.mkdtemp(prefix="ckpt_rewind_")
        mgr = _mgr(out)
        for s in (1, 2, 3):
            mgr.save(_state(s), s)
        mgr.update_best(3, {METRIC: 5.0})
        self.assertEqual(mgr.best_step, 3)

        with self.assertLogs(LOGGER, level="WARNING"):
            mgr.save(_state(2), 2)

        self.assertFalse(os.path.exists(mgr.checkpoint_dir(3)))
        self.assertTrue(os.path.exists(mgr.checkpoint_dir(1)))
        self.assertEqual(_steps(mgr), [1, 2])
        self.assertIsNone(mgr.best_step)
        self.assertIsNone(mgr.best_score)
        self.assertFalse(os.path.exists(os.path.join(out, "run.best_meta.json")))
        self.assertFalse(os.path.lexists(os.path.join(out, "run-best")))
        self.assertEqual(
            os.path.realpath(mgr.latest_dir()), os.path.realpath(mgr.checkpoint_dir(2))
        )
        self.assertIsNone(_mgr(out).best_step)

    def test_rewind_spares_best_below_step(self):
        out = tempfile.mkdtemp(prefix="ckpt_rewind_lo_")
        mgr = _mgr(out)
        mgr.save(_state(1), 1)
        mgr.save(_state(2), 2)
        mgr.update_best(1, {METRIC: 5.0})
        mgr.save(_state(2), 2)  # rewind hits step 2 only; best_step=1 < 2 survives
        self.assertEqual(mgr.best_step, 1)
        self.assertEqual(mgr.best_score, 5.0)
        self.assertTrue(os.path.exists(os.path.join(out, "run.best_meta.json")))


class TestRunScoping(unittest.TestCase):
    def test_two_run_ids_do_not_interact(self):
        out = tempfile.mkdtemp(prefix="ckpt_runs_")
        a = _mgr(out, "alpha", max_checkpoints=2)
        b = _mgr(out, "beta")
        a.save(_state(1), 1)
        a.save(_state(2), 2)
        a.save(_state(3), 3)  # rotation drops alpha-step1 only
        b.save(_state(5), 5)
        a.update_best(3, {METRIC: 5.0})

        self.assertEqual(_steps(a), [2, 3])
        self.assertEqual(_steps(b), [5])
        self.assertEqual(
            os.path.realpath(a.latest_dir()), os.path.realpath(a.checkpoint_dir(3))
        )
        self.assertEqual(
            os.path.realpath(b.latest_dir()), os.path.realpath(b.checkpoint_dir(5))
        )
        self.assertTrue(os.path.exists(os.path.join(out, "alpha.best_meta.json")))
        self.assertFalse(os.path.exists(os.path.join(out, "beta.best_meta.json")))
        self.assertIsNone(_mgr(out, "beta").best_step)
        self.assertEqual(_mgr(out, "alpha").best_step, 3)

        a.save(_state(2), 2)  # alpha rewind must not touch beta's step 5
        self.assertTrue(os.path.exists(b.checkpoint_dir(5)))
        self.assertEqual(_steps(b), [5])

    def test_glob_metachar_run_id(self):
        from specforge.training.checkpoint import STATE_FILE

        out = tempfile.mkdtemp(prefix="ckpt_glob_")
        # decoys that an UNescaped "run[ab]-step*" glob would match
        for decoy in ("runa-step9", "runb-step7"):
            os.makedirs(os.path.join(out, decoy))
            with open(os.path.join(out, decoy, STATE_FILE), "wb") as fh:
                fh.write(b"x")
        mgr = _mgr(out, "run[ab]")
        mgr.save(_state(1), 1)
        self.assertEqual(_steps(mgr), [1])
        os.remove(os.path.join(out, "run[ab]-latest"))
        self.assertEqual(
            os.path.realpath(mgr.latest_dir()), os.path.realpath(mgr.checkpoint_dir(1))
        )
        mgr.save(_state(0), 0)  # rewind deletes run[ab]-step1, not the decoys
        self.assertFalse(os.path.exists(mgr.checkpoint_dir(1)))
        self.assertTrue(os.path.exists(os.path.join(out, "runa-step9")))
        self.assertTrue(os.path.exists(os.path.join(out, "runb-step7")))


class TestBestMeta(unittest.TestCase):
    def _seeded(self):
        out = tempfile.mkdtemp(prefix="ckpt_meta_")
        _mgr(out).save(_state(1), 1)
        return out, os.path.join(out, "run.best_meta.json")

    def _assert_blind(self, out):
        with self.assertLogs(LOGGER, level="WARNING"):
            mgr = _mgr(out)
        self.assertIsNone(mgr.best_step)
        self.assertIsNone(mgr.best_score)

    def test_truncated_json_ignored(self):
        out, meta = self._seeded()
        with open(meta, "w") as fh:
            fh.write('{"run_id": "run", "step"')
        self._assert_blind(out)

    def test_wrong_run_id_ignored(self):
        out, meta = self._seeded()
        with open(meta, "w") as fh:
            json.dump(
                {"run_id": "other", "metric": METRIC, "step": 1, "score": 5.0}, fh
            )
        self._assert_blind(out)

    def test_wrong_metric_ignored(self):
        out, meta = self._seeded()
        with open(meta, "w") as fh:
            json.dump(
                {"run_id": "run", "metric": "eval/other", "step": 1, "score": 5.0}, fh
            )
        self._assert_blind(out)

    def test_missing_step_dir_ignored(self):
        out, meta = self._seeded()
        with open(meta, "w") as fh:
            json.dump({"run_id": "run", "metric": METRIC, "step": 42, "score": 5.0}, fh)
        self._assert_blind(out)

    def test_valid_meta_rehydrates(self):
        out, _ = self._seeded()
        _mgr(out).update_best(1, {METRIC: 5.0})
        mgr = _mgr(out)
        self.assertEqual(mgr.best_step, 1)
        self.assertEqual(mgr.best_score, 5.0)


class TestBestApi(unittest.TestCase):
    def test_is_better_gates_and_min_delta(self):
        out = tempfile.mkdtemp(prefix="ckpt_best_")
        mgr = _mgr(out, best_min_delta=0.5)
        self.assertFalse(mgr.is_better(None))
        self.assertFalse(mgr.is_better({}))
        self.assertFalse(mgr.is_better({"eval/other": 1.0}))
        self.assertTrue(mgr.is_better({METRIC: 1.0}))

        mgr.save(_state(1), 1)
        self.assertIsNone(mgr.update_best(1, {METRIC: 1.0}))
        self.assertFalse(mgr.is_better({METRIC: 1.0}))
        self.assertFalse(mgr.is_better({METRIC: 1.5}))  # not > best + min_delta
        self.assertTrue(mgr.is_better({METRIC: 1.6}))

    def test_update_best_has_no_force_param(self):
        from specforge.training.checkpoint import CheckpointManager

        params = inspect.signature(CheckpointManager.update_best).parameters
        self.assertNotIn("force", params)

    def test_update_best_records_unconditionally(self):
        # caller gates with is_better; update_best itself never refuses
        out = tempfile.mkdtemp(prefix="ckpt_best_uncond_")
        mgr = _mgr(out)
        mgr.save(_state(1), 1)
        mgr.save(_state(2), 2)
        mgr.update_best(1, {METRIC: 5.0})
        mgr.update_best(2, {METRIC: 1.0})
        self.assertEqual(mgr.best_step, 2)
        self.assertEqual(mgr.best_score, 1.0)


class TestReadResumeState(unittest.TestCase):
    def test_resume_pins_latest_before_loading_rank_state(self):
        from specforge.training.checkpoint import STATE_FILE

        for suffix in ("", STATE_FILE):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as out:
                mgr = _mgr(out)

                def publish(step):
                    mgr.save(
                        _state(step),
                        step,
                        rank_state={"optimizer": {"step": step}, "rng": {"seed": step}},
                    )

                publish(1)
                load = torch.load

                def load_then_publish(path, **kwargs):
                    state = load(path, **kwargs)
                    if os.path.basename(path) == STATE_FILE:
                        publish(2)
                    return state

                target = os.path.join(out, "run-latest", suffix)
                with mock.patch.object(torch, "load", load_then_publish):
                    state = mgr.read_resume_state(target)
                self.assertEqual(mgr.load()["global_step"], 2)
                self.assertEqual(state["global_step"], 1)
                self.assertEqual(state["backend"]["optimizer"]["step"], 1)
                self.assertEqual(state["backend"]["rng"]["seed"], 1)

    def test_replicated_optimizer_is_restored_from_shared_state(self):
        from specforge.training.checkpoint import CheckpointManager

        out = tempfile.mkdtemp(prefix="ckpt_replicated_")
        state = _state(
            3,
            world_size=1,
            replicated_optimizer_state={"moment": torch.tensor([7.0])},
        )
        ckpt = _mgr(out).save(
            state,
            3,
            rank_state={"optimizer": None, "rng": {"torch": torch.tensor([1])}},
        )

        loaded = CheckpointManager.read_resume_state(ckpt)

        self.assertEqual(loaded["backend"]["optimizer"]["moment"].item(), 7.0)
        self.assertEqual(loaded["backend"]["rng"]["torch"].item(), 1)

    def test_backend_passthrough_and_path_forms(self):
        from specforge.training.checkpoint import STATE_FILE, CheckpointManager

        out = tempfile.mkdtemp(prefix="ckpt_read_")
        rng = torch.get_rng_state()
        rank_state = {"optimizer": {"lr": 0.5}, "rng": {"torch": rng}, "custom": 7}
        ckpt = _mgr(out).save(_state(3, world_size=1), 3, rank_state=rank_state)

        for target in (ckpt, os.path.join(ckpt, STATE_FILE), f"file://{ckpt}"):
            st = CheckpointManager.read_resume_state(target)
            self.assertEqual(st["global_step"], 3)
            self.assertEqual(st["backend"]["optimizer"], {"lr": 0.5})
            self.assertEqual(st["backend"]["custom"], 7)
            self.assertTrue(torch.equal(st["backend"]["rng"]["torch"], rng))
            self.assertNotIn("optimizer_state_dict", st)
            self.assertNotIn("rng_state", st)

        root_state = CheckpointManager.read_resume_state(out)
        self.assertEqual(root_state["global_step"], 3)

    def test_run_root_without_symlinks_uses_latest_complete_step(self):
        from specforge.training.checkpoint import CheckpointManager

        out = tempfile.mkdtemp(prefix="ckpt_root_")
        mgr = _mgr(out)
        mgr.save(_state(2, world_size=1), 2, rank_state={"optimizer": {}, "rng": {}})
        mgr.save(_state(7, world_size=1), 7, rank_state={"optimizer": {}, "rng": {}})
        os.remove(os.path.join(out, "run-latest"))

        state = CheckpointManager.read_resume_state(out)
        self.assertEqual(state["global_step"], 7)

    def test_ambiguous_multi_run_root_is_rejected(self):
        from specforge.training.checkpoint import CheckpointManager

        out = tempfile.mkdtemp(prefix="ckpt_ambiguous_")
        _mgr(out, "alpha").save(
            _state(2, world_size=1), 2, rank_state={"optimizer": {}, "rng": {}}
        )
        _mgr(out, "beta").save(
            _state(3, world_size=1), 3, rank_state={"optimizer": {}, "rng": {}}
        )
        with self.assertRaisesRegex(ValueError, "multiple complete.*latest"):
            CheckpointManager.read_resume_state(out)

    def test_require_full_state_raises_without_rank_file(self):
        from specforge.training.checkpoint import CheckpointManager

        out = tempfile.mkdtemp(prefix="ckpt_norank_")
        ckpt = _mgr(out).save(_state(5, world_size=1), 5)
        with self.assertRaisesRegex(ValueError, "per-rank state"):
            CheckpointManager.read_resume_state(ckpt)
        st = CheckpointManager.read_resume_state(ckpt, require_full_state=False)
        self.assertEqual(st["backend"], {})
        self.assertEqual(st["global_step"], 5)

    def test_step0_weights_only_is_fine(self):
        from specforge.training.checkpoint import CheckpointManager

        out = tempfile.mkdtemp(prefix="ckpt_step0_")
        ckpt = _mgr(out).save(_state(0, world_size=1), 0)
        st = CheckpointManager.read_resume_state(ckpt)  # require_full_state default
        self.assertEqual(st["backend"], {})

    def test_world_size_mismatch(self):
        from specforge.training.checkpoint import CheckpointManager

        out = tempfile.mkdtemp(prefix="ckpt_ws_")
        ckpt = _mgr(out).save(
            _state(4, world_size=4), 4, rank_state={"optimizer": {}, "rng": {}}
        )
        with self.assertRaisesRegex(ValueError, r"written at world_size=4"):
            CheckpointManager.read_resume_state(ckpt)
        st = CheckpointManager.read_resume_state(ckpt, require_full_state=False)
        self.assertEqual(st["backend"], {})

    def test_resume_fails_world_wide_when_any_rank_cannot_read(self):
        from specforge.training.checkpoint import CheckpointManager

        out = tempfile.mkdtemp(prefix="ckpt_world_read_")
        ckpt = _mgr(out).save(
            _state(4, world_size=2, run_id="run", strategy="dspark"),
            4,
            rank_state={"optimizer": {}, "rng": {}},
        )

        def gather(descriptors, local):
            descriptors[0] = local
            descriptors[1] = {
                **local,
                "error": "FileNotFoundError: rank-local checkpoint missing",
            }

        with (
            mock.patch("torch.distributed.is_initialized", return_value=True),
            mock.patch("torch.distributed.get_world_size", return_value=2),
            mock.patch("torch.distributed.get_rank", return_value=0),
            mock.patch("torch.distributed.all_gather_object", side_effect=gather),
            self.assertRaisesRegex(RuntimeError, "not readable on every rank"),
        ):
            CheckpointManager.read_resume_state(ckpt)

    def test_resume_rejects_different_checkpoint_identity_across_ranks(self):
        from specforge.training.checkpoint import CheckpointManager

        out = tempfile.mkdtemp(prefix="ckpt_world_identity_")
        ckpt = _mgr(out).save(
            _state(4, world_size=2, run_id="run", strategy="dspark"),
            4,
            rank_state={"optimizer": {}, "rng": {}},
        )

        def gather(descriptors, local):
            descriptors[0] = local
            descriptors[1] = {**local, "global_step": 3}

        with (
            mock.patch("torch.distributed.is_initialized", return_value=True),
            mock.patch("torch.distributed.get_world_size", return_value=2),
            mock.patch("torch.distributed.get_rank", return_value=0),
            mock.patch("torch.distributed.all_gather_object", side_effect=gather),
            self.assertRaisesRegex(ValueError, "different training states"),
        ):
            CheckpointManager.read_resume_state(ckpt)

    def test_resume_gathers_non_dict_shared_state_across_ranks(self):
        from specforge.training.checkpoint import STATE_FILE, CheckpointManager

        out = tempfile.mkdtemp(prefix="ckpt_non_dict_")
        ckpt = os.path.join(out, "run-step2")
        os.makedirs(ckpt)
        torch.save(["not", "a", "dict"], os.path.join(ckpt, STATE_FILE))
        gathered = []

        def gather(descriptors, local):
            gathered.append(local)
            descriptors[0] = local
            descriptors[1] = {
                "error": None,
                "checkpoint": "run-step2",
                "run_id": "run",
                "global_step": 2,
                "strategy": "dspark",
            }

        with (
            mock.patch("torch.distributed.is_initialized", return_value=True),
            mock.patch("torch.distributed.get_world_size", return_value=2),
            mock.patch("torch.distributed.get_rank", return_value=0),
            mock.patch("torch.distributed.all_gather_object", side_effect=gather),
            self.assertRaisesRegex(RuntimeError, r"shared state must be a dict"),
        ):
            CheckpointManager.read_resume_state(ckpt)
        self.assertEqual(len(gathered), 1)
        self.assertIn("shared state must be a dict", gathered[0]["error"])

    def test_resume_coordinates_cancellation_and_preserves_signal(self):
        from specforge.training.checkpoint import CheckpointManager

        out = tempfile.mkdtemp(prefix="ckpt_cancel_")
        ckpt = _mgr(out).save(
            _state(4, world_size=2, run_id="run", strategy="dspark"),
            4,
            rank_state={"optimizer": {}, "rng": {}},
        )
        # Phase 2 cancellation on local rank joins gather and preserves KeyboardInterrupt.
        calls = []

        def gather_phase2(items, local):
            calls.append(local)
            if len(calls) == 1:
                items[0] = local
                items[1] = dict(local)
            else:
                items[0] = local
                items[1] = None

        real_load = torch.load
        load_count = {"n": 0}

        def interrupt_on_rank_shard(*args, **kwargs):
            load_count["n"] += 1
            if load_count["n"] == 2:
                raise KeyboardInterrupt("sigterm")
            return real_load(*args, **kwargs)

        with (
            mock.patch("torch.distributed.is_initialized", return_value=True),
            mock.patch("torch.distributed.get_world_size", return_value=2),
            mock.patch("torch.distributed.get_rank", return_value=0),
            mock.patch(
                "torch.distributed.all_gather_object", side_effect=gather_phase2
            ),
            mock.patch("torch.load", side_effect=interrupt_on_rank_shard),
            self.assertRaises(KeyboardInterrupt),
        ):
            CheckpointManager.read_resume_state(ckpt)
        self.assertEqual(len(calls), 2)
        self.assertIn("KeyboardInterrupt", calls[1])

    def test_resume_rejects_missing_optimizer_or_rng_in_full_state_shard(self):
        from specforge.training.checkpoint import CheckpointManager

        for name, shared_extra, rank_state, expected_missing in (
            ("empty_shard", {}, {}, "optimizer, rng"),
            (
                "ddp_fallback_missing_rng",
                {"replicated_optimizer_state": {"step": 1}},
                {"optimizer": None},
                "rng",
            ),
            (
                "missing_optimizer",
                {},
                {"rng": {"torch": torch.tensor([1])}},
                "optimizer",
            ),
        ):
            with self.subTest(case=name):
                out = tempfile.mkdtemp(prefix=f"ckpt_missing_{name}_")
                ckpt = _mgr(out).save(
                    _state(3, world_size=1, **shared_extra),
                    3,
                    rank_state=rank_state,
                )
                with self.assertRaisesRegex(
                    ValueError,
                    rf"missing required full-state field\(s\): {expected_missing}",
                ):
                    CheckpointManager.read_resume_state(ckpt)
                # Weights-only resume still permits partial rank shards.
                loaded = CheckpointManager.read_resume_state(
                    ckpt, require_full_state=False
                )
                self.assertEqual(loaded["global_step"], 3)


def _dist_missing_shard_worker(rank, world, port, ckpt_dir, results_dir):
    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=30),
    )
    from specforge.training.checkpoint import CheckpointManager

    try:
        try:
            CheckpointManager.read_resume_state(ckpt_dir)
            outcome = {"error_type": None, "message": None}
        except Exception as exc:
            outcome = {"error_type": type(exc).__name__, "message": str(exc)}
        with open(os.path.join(results_dir, f"rank{rank}.json"), "w") as fh:
            json.dump(outcome, fh)
    finally:
        dist.destroy_process_group()


def _dist_worker(rank, world, port, out_dir, results_dir):
    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=60),
    )
    from specforge.training.checkpoint import CheckpointManager

    mgr = CheckpointManager(out_dir, "dist")
    ckpt = mgr.save(
        {"global_step": 3, "world_size": world},
        3,
        rank_state={"optimizer": {"rank": rank}, "rng": {"torch": [rank]}},
    )
    verdict = mgr.is_better({METRIC: 2.0})  # collective: every rank must call
    if verdict:
        mgr.update_best(3, {METRIC: 2.0})
    st = CheckpointManager.read_resume_state(ckpt)
    with open(os.path.join(results_dir, f"rank{rank}.json"), "w") as fh:
        json.dump(
            {
                "ckpt": ckpt,
                "files": sorted(os.listdir(ckpt)),
                "backend_rank": st["backend"]["optimizer"]["rank"],
                "backend_rng": st["backend"]["rng"]["torch"],
                "global_step": st["global_step"],
                "verdict": bool(verdict),
                "best_step": mgr.best_step,
            },
            fh,
        )
    dist.destroy_process_group()


def _dist_best_failure_worker(rank, out):
    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=f"file://{out}/init",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        mgr = _mgr(out)
        mgr.save(_state(1), 1)
        mgr.update_best(1, {METRIC: 1.0})
        mgr.save(_state(2), 2)
        if rank == 0:
            os.mkdir(mgr._best_meta_path + ".tmp")
        try:
            mgr.update_best(2, {METRIC: 2.0})
        except RuntimeError as exc:
            assert "rank 0" in str(exc) and "IsADirectoryError" in str(exc)
        else:
            raise AssertionError(f"rank {rank} missed the best metadata failure")
        assert mgr.best_step == 1
        assert mgr.best_score == 1.0
        assert mgr.is_better({METRIC: 2.0})
    finally:
        dist.destroy_process_group()


class TestDistributedSaveAndResume(unittest.TestCase):
    def test_best_metadata_failure_reaches_both_ranks(self):
        import torch.multiprocessing as mp

        with tempfile.TemporaryDirectory() as out:
            mp.spawn(_dist_best_failure_worker, args=(out,), nprocs=2)

    def test_two_rank_save_and_per_rank_resume(self):
        import torch.multiprocessing as mp

        from specforge.training.checkpoint import STATE_FILE

        out = tempfile.mkdtemp(prefix="ckpt_dist_")
        results = tempfile.mkdtemp(prefix="ckpt_dist_res_")
        mp.spawn(
            _dist_worker, args=(2, _free_port(), out, results), nprocs=2, join=True
        )

        loaded = []
        for r in range(2):
            with open(os.path.join(results, f"rank{r}.json")) as fh:
                loaded.append(json.load(fh))
        self.assertEqual(loaded[0]["ckpt"], loaded[1]["ckpt"])
        expected = sorted(
            [STATE_FILE, "training_state_rank0.pt", "training_state_rank1.pt"]
        )
        for r, res in enumerate(loaded):
            self.assertEqual(res["files"], expected)
            self.assertEqual(res["backend_rank"], r)  # each rank got its own shard
            self.assertEqual(res["backend_rng"], [r])
            self.assertEqual(res["global_step"], 3)
            self.assertTrue(res["verdict"])
            self.assertEqual(res["best_step"], 3)

    def test_two_rank_resume_fails_symmetrically_when_one_rank_shard_missing(self):
        import torch.multiprocessing as mp

        out = tempfile.mkdtemp(prefix="ckpt_dist_missing_")
        ckpt = _mgr(out, "dist").save(
            {"global_step": 3, "world_size": 2, "run_id": "dist", "strategy": "eagle3"},
            3,
            rank_state={"optimizer": {"rank": 0}, "rng": {}},
        )
        results = tempfile.mkdtemp(prefix="ckpt_dist_missing_res_")
        mp.spawn(
            _dist_missing_shard_worker,
            args=(2, _free_port(), ckpt, results),
            nprocs=2,
            join=True,
        )
        for rank in range(2):
            with open(os.path.join(results, f"rank{rank}.json")) as fh:
                outcome = json.load(fh)
            self.assertEqual(outcome["error_type"], "RuntimeError", f"rank {rank}")
            self.assertIn("rank 1", outcome["message"], f"rank {rank}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
