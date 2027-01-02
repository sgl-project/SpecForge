# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Domain ``Trainer`` wiring: which runtime seam objects get built, with which
args, and that ``.fit()`` delegates to the controller — checked with fakes in
place of the FSDP/model-heavy pieces (no GPU, no real model)."""

import unittest
from types import SimpleNamespace
from unittest import mock

from specforge.distributed import Topology
from tests.test_runtime._fixtures import reference_runtime


class DomainTrainerWiringTest(unittest.TestCase):
    def _build(
        self,
        ref_source,
        *,
        durable_ack=False,
        fit_step=42,
        checkpointed_step=None,
        fit_context=None,
        fit_error=None,
        loader_close_error=None,
        save_error=None,
        events=None,
        on_fit_success=None,
        on_fit_failure=None,
        on_fit_finally=None,
        topology=Topology(rank=3, world_size=8),
        store="STORE",
        runtime=None,
        dataloader_num_workers=0,
    ):
        import specforge.training.trainer as tr
        from specforge.training.contracts import PartitionHints, ProgramSpec

        spec = ProgramSpec(
            name="eagle3",
            inputs=(),
            partition=PartitionHints(blocks=("Block",)),
        )
        cap = {"program_spec": spec}
        events = [] if events is None else events

        class FakeLoader:
            def __init__(self, store, **kw):
                cap["loader_store"] = store
                cap["loader_kw"] = kw
                cap["loader"] = self

            def close(self):
                cap["loader_closes"] = cap.get("loader_closes", 0) + 1
                if loader_close_error is not None:
                    raise loader_close_error

        class FakeParallel:
            @classmethod
            def from_topology(cls, topology, **kw):
                cap["parallel_topology"] = topology
                cap["parallel_kw"] = kw
                return SimpleNamespace()

        class FakeBackend:
            def __init__(
                self,
                parallel,
                *,
                optimizer_factory=None,
                optimizer_spec=None,
                scheduler_spec=None,
                max_grad_norm=None,
                precision=None,
            ):
                cap["backend_parallel"] = parallel
                cap["optimizer_factory"] = optimizer_factory
                cap["optimizer_spec"] = optimizer_spec
                cap["scheduler_spec"] = scheduler_spec
                cap["max_grad_norm"] = max_grad_norm
                cap["precision"] = precision

            def prepare_model(self, model, *, optimizer_target, frozen_modules, blocks):
                cap["prepare_model"] = (model, optimizer_target, frozen_modules, blocks)
                return "WRAPPED"

            def close(self):
                cap["backend_closes"] = cap.get("backend_closes", 0) + 1

        class FakeRunner:
            def __init__(self, program, backend, spec):
                cap["runner"] = (program, backend, spec)

        class FakeController:
            def __init__(self, runner, **kw):
                cap["ctrl_runner"] = runner
                cap["ctrl_kw"] = kw
                self.global_step = 0
                self.micro_step = 0
                self.last_checkpoint_step = checkpointed_step

            def fit(self, loader):
                cap["fit"] = loader
                events.append("fit")
                if fit_error is not None:
                    raise fit_error
                self.global_step = fit_step
                return fit_step

            def save_checkpoint(self, step):
                events.append("save")
                if save_error is not None:
                    raise save_error
                cap.setdefault("saves", []).append(step)
                self.last_checkpoint_step = step
                return SimpleNamespace(global_step=step)

            def close_profiler(self):
                cap["profiler_closes"] = cap.get("profiler_closes", 0) + 1

        dfc_calls = []

        class FakeDataflowController:
            def register_trainer(self, meta):
                dfc_calls.append(("register", meta))
                return "trainer-0"

            def ack_train_refs(self, tid, ids, *, global_step, optimizer_durable):
                dfc_calls.append(("ack", tid, ids, global_step, optimizer_durable))

        model = SimpleNamespace(draft_model="DRAFT", frozen_modules=("TABLE",))
        dfc = FakeDataflowController()

        runtime = reference_runtime() if runtime is None else runtime
        with mock.patch.multiple(
            tr,
            FeatureDataLoader=FakeLoader,
            ParallelConfig=FakeParallel,
            FSDPTrainingBackend=FakeBackend,
            DataParallelRunner=FakeRunner,
            TrainerController=FakeController,
        ):
            trainer = tr.Trainer(
                algorithm_name="eagle3",
                controller=dfc,
                store=store,
                ref_source=ref_source,
                model=model,
                program_spec=spec,
                optimizer_factory="OPT",
                runtime=runtime,
                run_id="run",
                output_dir="/out",
                batch_size=2,
                accumulation_steps=3,
                num_epochs=1,
                max_steps=None,
                total_steps=None,
                save_interval=0,
                logger=None,
                log_interval=50,
                collate_fn="COLLATE",
                durable_ack=durable_ack,
                fit_context=fit_context,
                on_fit_success=on_fit_success,
                on_fit_failure=on_fit_failure,
                on_fit_finally=on_fit_finally,
                topology=topology,
                dataloader_num_workers=dataloader_num_workers,
            )
        return trainer, cap, dfc_calls, model

    def test_pinned_receive_requests_device_tensors_from_the_loader(self):
        import torch

        from specforge.runtime.data_plane.mooncake_store import MooncakeFeatureStore
        from tests.test_runtime.test_mooncake_store import _FakeMooncakeStore

        store = MooncakeFeatureStore(
            store=_FakeMooncakeStore(), receive_buffers="pinned"
        )
        with mock.patch.object(torch.cuda, "is_available", return_value=True):
            with mock.patch.dict("os.environ", {"LOCAL_RANK": "2"}):
                _, captured, _, _ = self._build({"refs": list(range(6))}, store=store)
        self.assertEqual(captured["loader_kw"]["device"], torch.device("cuda", 2))

    def test_pinned_receive_keeps_loader_on_cpu_under_sequence_parallelism(self):
        import torch

        from specforge.distributed import Topology
        from specforge.runtime.data_plane.mooncake_store import MooncakeFeatureStore
        from tests.test_runtime.test_mooncake_store import _FakeMooncakeStore

        store = MooncakeFeatureStore(
            store=_FakeMooncakeStore(), receive_buffers="pinned"
        )
        sp_topology = Topology(
            rank=1,
            world_size=2,
            local_rank=1,
            tp_size=1,
            sp_ulysses_size=2,
            sp_ring_size=1,
        )
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.dict("os.environ", {"LOCAL_RANK": "1"}),
        ):
            _, captured, _, _ = self._build(
                {"refs": list(range(6))},
                store=store,
                topology=sp_topology,
            )
        self.assertEqual(captured["loader_kw"]["device"], "cpu")

    def test_pinned_receive_keeps_loader_on_explicit_cpu_device(self):
        import torch

        from specforge.runtime.data_plane.mooncake_store import MooncakeFeatureStore
        from tests.test_runtime.test_mooncake_store import _FakeMooncakeStore

        store = MooncakeFeatureStore(
            store=_FakeMooncakeStore(), receive_buffers="pinned"
        )
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.dict(
                "os.environ", {"SPECFORGE_DEVICE": "cpu", "LOCAL_RANK": "0"}
            ),
        ):
            _, captured, _, _ = self._build({"refs": list(range(6))}, store=store)
        self.assertEqual(captured["loader_kw"]["device"], "cpu")

    def test_pin_memory_follows_topology_device_and_runtime_availability(self):
        import torch

        import specforge.utils as sf_utils
        from specforge.distributed import Topology

        live_backend = SimpleNamespace(is_available=lambda: True)
        offline_backend = SimpleNamespace(is_available=lambda: False)

        for device_type in ("cuda", "npu", "xpu", "musa"):
            with self.subTest(device_type=device_type, state="available"):
                topology = Topology(
                    rank=3,
                    world_size=8,
                    local_rank=3,
                    device_type=device_type,
                )
                with mock.patch.object(
                    sf_utils, "_device_module", return_value=live_backend
                ):
                    _, captured, _, _ = self._build(
                        {"refs": list(range(6))},
                        topology=topology,
                        dataloader_num_workers=2,
                    )
                self.assertTrue(captured["loader_kw"]["pin_memory"])
                self.assertEqual(
                    captured["loader_kw"]["pin_memory_device"], (device_type, 3)
                )

                with mock.patch.object(
                    sf_utils, "_device_module", return_value=live_backend
                ):
                    _, captured_sync, _, _ = self._build(
                        {"refs": list(range(6))},
                        topology=topology,
                        dataloader_num_workers=0,
                    )
                self.assertFalse(captured_sync["loader_kw"]["pin_memory"])
                self.assertIsNone(captured_sync["loader_kw"]["pin_memory_device"])

            with self.subTest(device_type=device_type, state="unavailable"):
                topology = Topology(
                    rank=1,
                    world_size=4,
                    local_rank=1,
                    device_type=device_type,
                )
                with mock.patch.object(
                    sf_utils, "_device_module", return_value=offline_backend
                ):
                    _, captured, _, _ = self._build(
                        {"refs": list(range(6))},
                        topology=topology,
                        dataloader_num_workers=2,
                    )
                self.assertFalse(captured["loader_kw"]["pin_memory"])
                self.assertIsNone(captured["loader_kw"]["pin_memory_device"])

                with mock.patch.object(
                    sf_utils,
                    "_device_module",
                    side_effect=RuntimeError("backend missing"),
                ):
                    _, captured_missing, _, _ = self._build(
                        {"refs": list(range(6))},
                        topology=topology,
                        dataloader_num_workers=2,
                    )
                self.assertFalse(captured_missing["loader_kw"]["pin_memory"])
                self.assertIsNone(captured_missing["loader_kw"]["pin_memory_device"])

        # Explicit CPU and TPU topologies remain unpinned even on a CUDA host.
        for unpinned_type in ("cpu", "tpu"):
            with self.subTest(device_type=unpinned_type):
                topology = Topology(device_type=unpinned_type)
                with (
                    mock.patch.object(torch.cuda, "is_available", return_value=True),
                    mock.patch.object(
                        sf_utils, "_device_module", return_value=live_backend
                    ),
                ):
                    _, captured, _, _ = self._build(
                        {"refs": list(range(6))},
                        topology=topology,
                        dataloader_num_workers=2,
                    )
                self.assertFalse(captured["loader_kw"]["pin_memory"])
                self.assertIsNone(captured["loader_kw"]["pin_memory_device"])

    def test_offline_wiring_matches_assemble_trainer(self):
        try:
            import torch  # noqa: F401
        except Exception:
            self.skipTest("torch unavailable")
        refs = list(range(6))
        trainer, cap, dfc_calls, model = self._build({"refs": refs})

        # Fixed offline refs bypass online queue/ledger state; trainer registered.
        self.assertIn(("register", {"role": "trainer", "run_id": "run"}), dfc_calls)

        # loader built over the store with the spec's name + drop_last + ref_source
        self.assertEqual(cap["loader_store"], "STORE")
        self.assertEqual(cap["loader_kw"]["batch_size"], 2)
        self.assertEqual(cap["loader_kw"]["strategy"], "eagle3")
        self.assertIs(cap["loader_kw"]["drop_last"], True)
        self.assertEqual(cap["loader_kw"]["refs"], refs)

        # optimizer built over the inner draft AFTER FSDP wrap; the backend is
        # told what stays replicated and what stays whole
        self.assertEqual(cap["prepare_model"], (model, "DRAFT", ("TABLE",), ("Block",)))
        # the runner executes the wrapped model under the declarations it was given
        program, backend, spec = cap["runner"]
        self.assertEqual(program, "WRAPPED")
        self.assertIs(backend, trainer.backend)
        self.assertIs(spec, cap["program_spec"])

        # the run loop drives that runner and holds neither the program nor the backend
        self.assertIs(cap["ctrl_runner"], trainer.runner)
        self.assertEqual(cap["ctrl_kw"]["strategy_name"], "eagle3")
        self.assertEqual(cap["ctrl_kw"]["accumulation_steps"], 3)
        self.assertEqual(cap["ctrl_kw"]["data_parallel_size"], 8)
        self.assertEqual(cap["ctrl_kw"]["sequence_parallel_size"], 1)
        # the run loop's rank and world size are the topology's
        self.assertEqual((cap["ctrl_kw"]["rank"], cap["ctrl_kw"]["world_size"]), (3, 8))

        self.assertIsNone(cap["ctrl_kw"]["ack_fn"])
        self.assertEqual(cap["parallel_topology"], Topology(rank=3, world_size=8))
        self.assertEqual(
            cap["parallel_kw"],
            {"sharding_strategy": "SHARD_GRAD_OP", "ddp_bucket_cap_mb": None},
        )

        # run identity rides the shared checkpoint payload, validated on resume
        self.assertEqual(
            cap["ctrl_kw"]["checkpoint_extra"],
            {
                "dataset_size": 6,
                "batch_size": 2,
                "accumulation_steps": 3,
                "num_epochs": 1,
                "effective_total_steps": 1,
                "tp_size": 1,
                "sp_ulysses_size": 1,
                "sp_ring_size": 1,
                "runtime": "fsdp",
                "precision": reference_runtime().precision.to_record(),
                "fsdp_sharding": "SHARD_GRAD_OP",
            },
        )
        self.assertEqual(cap["precision"], reference_runtime().precision)

    def test_unknown_runtime_is_refused_before_wrapping(self):
        from dataclasses import replace

        unknown = replace(reference_runtime(), name="unknown_rt")
        with self.assertRaisesRegex(
            ValueError, "unknown training runtime 'unknown_rt'"
        ):
            self._build({"refs": list(range(6))}, runtime=unknown)

    def test_fsdp2_runtime_wires_fsdp2_backend(self):
        import torch

        import specforge.training.backends.fsdp2 as fsdp2_mod
        from specforge.training.contracts import TrainingRuntime

        fsdp2_rt = TrainingRuntime.resolve("fsdp2", model_dtype=torch.bfloat16)
        constructed = {}

        class FakeFSDP2:
            def __init__(self, parallel, **kw):
                constructed["parallel"] = parallel
                constructed["kw"] = kw

            def prepare_model(self, model, *, optimizer_target, frozen_modules, blocks):
                constructed["prepare_model"] = (
                    model,
                    optimizer_target,
                    frozen_modules,
                    blocks,
                )
                return "WRAPPED_FSDP2"

            def close(self):
                constructed["closed"] = True

        with mock.patch.object(fsdp2_mod, "FSDP2TrainingBackend", FakeFSDP2):
            trainer, cap, _, _ = self._build({"refs": list(range(6))}, runtime=fsdp2_rt)
        self.assertIsInstance(trainer.backend, FakeFSDP2)
        self.assertEqual(constructed["kw"]["precision"], fsdp2_rt.precision)
        self.assertEqual(cap["ctrl_kw"]["checkpoint_extra"]["runtime"], "fsdp2")

    def test_throughput_scale_counts_only_data_parallel_ranks(self):
        _, cap, _, _ = self._build(
            {"refs": list(range(6))},
            topology=Topology(world_size=8, tp_size=2, sp_ulysses_size=2),
        )
        # 8 ranks in groups of tp 2 x sp 2 receive 2 different sample streams,
        # each split over 2 sequence-parallel ranks.
        self.assertEqual(cap["ctrl_kw"]["data_parallel_size"], 2)
        self.assertEqual(cap["ctrl_kw"]["sequence_parallel_size"], 2)
        self.assertEqual(
            {
                key: cap["ctrl_kw"]["checkpoint_extra"][key]
                for key in ("tp_size", "sp_ulysses_size", "sp_ring_size")
            },
            {"tp_size": 2, "sp_ulysses_size": 2, "sp_ring_size": 1},
        )

    def test_fixed_refs_reject_partial_accumulation_during_assembly(self):
        try:
            import torch  # noqa: F401
        except Exception:
            self.skipTest("torch unavailable")

        with self.assertRaisesRegex(
            ValueError, "ends with incomplete gradient accumulation"
        ):
            self._build({"refs": list(range(8))})

    def test_fit_delegates_to_controller_over_loader(self):
        try:
            import torch  # noqa: F401
        except Exception:
            self.skipTest("torch unavailable")
        trainer, cap, _, _ = self._build({"refs": list(range(6))})
        out = trainer.fit()
        self.assertEqual(out, 42)
        self.assertIs(cap["fit"], cap["loader"])
        self.assertEqual(cap["saves"], [42])
        self.assertEqual(cap["loader_closes"], 1)
        self.assertEqual(cap["backend_closes"], 1)

        # Re-entering at an already durable step does not write it twice.
        self.assertEqual(trainer.fit(), 42)
        self.assertEqual(cap["saves"], [42])
        self.assertEqual(cap["loader_closes"], 2)
        self.assertEqual(cap["backend_closes"], 2)

    def test_offline_loader_rebuilds_the_ref_plan_on_set_epoch(self):
        try:
            import torch  # noqa: F401
        except Exception:
            self.skipTest("torch unavailable")
        calls = []

        def refs_for_epoch(epoch):
            calls.append(epoch)
            return [f"e{epoch}-{index}" for index in range(6)]

        _, cap, _, _ = self._build(
            {
                "refs": refs_for_epoch(0),
                "refs_for_epoch": refs_for_epoch,
            }
        )
        cap["loader"].set_epoch(3)
        self.assertEqual(calls, [0, 3])
        self.assertEqual(
            cap["loader"]._refs,
            ["e3-0", "e3-1", "e3-2", "e3-3", "e3-4", "e3-5"],
        )
        self.assertEqual(cap["loader"]._seek_batches, 0)

    def test_fit_exits_topology_context_before_final_checkpoint(self):
        try:
            import torch  # noqa: F401
        except Exception:
            self.skipTest("torch unavailable")
        events = []

        class FitContext:
            def __enter__(self):
                events.append("enter")

            def __exit__(self, *_exc):
                events.append("exit")

        trainer, _, _, _ = self._build(
            {"refs": list(range(6))},
            fit_context=FitContext(),
            events=events,
        )
        self.assertEqual(trainer.fit(), 42)
        self.assertEqual(events, ["enter", "fit", "exit", "save"])

    def test_fit_owns_terminal_success_and_cleanup_after_checkpoint(self):
        try:
            import torch  # noqa: F401
        except Exception:
            self.skipTest("torch unavailable")
        events = []
        trainer, _, _, _ = self._build(
            {"refs": list(range(6))},
            events=events,
            on_fit_success=lambda step: events.append(f"success:{step}"),
            on_fit_failure=lambda exc: events.append(f"failure:{exc}"),
            on_fit_finally=lambda: events.append("finally"),
        )
        self.assertEqual(trainer.fit(), 42)
        self.assertEqual(events, ["fit", "save", "success:42", "finally"])

    def test_fit_owns_terminal_failure_and_cleanup(self):
        try:
            import torch  # noqa: F401
        except Exception:
            self.skipTest("torch unavailable")
        events = []
        error = RuntimeError("fit failed")
        trainer, cap, _, _ = self._build(
            {"refs": list(range(6))},
            fit_error=error,
            events=events,
            on_fit_success=lambda step: events.append(f"success:{step}"),
            on_fit_failure=lambda exc: events.append(f"failure:{exc}"),
            on_fit_finally=lambda: events.append("finally"),
        )
        with self.assertRaises(RuntimeError) as raised:
            trainer.fit()
        self.assertIs(raised.exception, error)
        self.assertEqual(events, ["fit", "failure:fit failed", "finally"])
        self.assertEqual(cap["loader_closes"], 1)

    def test_loader_cleanup_failure_does_not_mask_primary_fit_error(self):
        try:
            import torch  # noqa: F401
        except Exception:
            self.skipTest("torch unavailable")
        events = []
        primary = RuntimeError("optimizer failed first")
        cleanup = RuntimeError("prefetch worker stayed blocked")
        trainer, cap, _, _ = self._build(
            {"refs": list(range(6))},
            fit_error=primary,
            loader_close_error=cleanup,
            events=events,
            on_fit_failure=lambda exc: events.append(f"failure:{exc}"),
            on_fit_finally=lambda: events.append("finally"),
        )

        with (
            self.assertLogs("specforge.training.trainer", level="ERROR") as logs,
            self.assertRaises(RuntimeError) as raised,
        ):
            trainer.fit()

        self.assertIs(raised.exception, primary)
        self.assertEqual(cap["loader_closes"], 1)
        self.assertEqual(events, ["fit", "failure:optimizer failed first", "finally"])
        self.assertTrue(
            any("prefetch worker stayed blocked" in note for note in primary.__notes__)
        )
        self.assertIn("prefetch worker stayed blocked", "\n".join(logs.output))

    def test_loader_close_failure_signals_failure_before_final_cleanup(self):
        try:
            import torch  # noqa: F401
        except Exception:
            self.skipTest("torch unavailable")
        events = []
        cleanup = RuntimeError("prefetch close failed")
        trainer, cap, _, _ = self._build(
            {"refs": list(range(6))},
            loader_close_error=cleanup,
            events=events,
            on_fit_success=lambda step: events.append(f"success:{step}"),
            on_fit_failure=lambda exc: events.append(f"failure:{exc}"),
            on_fit_finally=lambda: events.append("finally"),
        )

        with self.assertRaises(RuntimeError) as raised:
            trainer.fit()

        self.assertIs(raised.exception, cleanup)
        self.assertEqual(cap["loader_closes"], 1)
        self.assertEqual(
            events,
            ["fit", "save", "failure:prefetch close failed", "finally"],
        )

    def test_zero_step_skips_final_checkpoint(self):
        try:
            import torch  # noqa: F401
        except Exception:
            self.skipTest("torch unavailable")
        trainer, cap, _, _ = self._build({"refs": list(range(6))}, fit_step=0)
        self.assertEqual(trainer.fit(), 0)
        self.assertNotIn("saves", cap)

    def test_final_checkpoint_failure_propagates(self):
        try:
            import torch  # noqa: F401
        except Exception:
            self.skipTest("torch unavailable")
        error = RuntimeError("checkpoint failed")
        trainer, _, _, _ = self._build({"refs": list(range(6))}, save_error=error)
        with self.assertRaises(RuntimeError) as raised:
            trainer.fit()
        self.assertIs(raised.exception, error)

    def test_streaming_durable_ack_routes_through_controller(self):
        try:
            import torch  # noqa: F401
        except Exception:
            self.skipTest("torch unavailable")
        _, cap, dfc_calls, _ = self._build({"queue": object()}, durable_ack=True)
        ack = cap["ctrl_kw"]["ack_fn"]
        ack(["s1"], 7)
        self.assertIn(("ack", "trainer-0", ["s1"], 7, True), dfc_calls)


if __name__ == "__main__":
    unittest.main()
