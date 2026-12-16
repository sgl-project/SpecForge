# coding=utf-8
"""Static seams keeping the canonical trainer and launcher portable to MUSA."""

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

import specforge.distributed as sf_dist
import specforge.launch_plan as sf_launch
import specforge.utils as sf_utils
from specforge.config.schema import ManagedLocalCaptureServerConfig
from specforge.training.backend import FSDPTrainingBackend, ParallelConfig


class _Mesh:
    def __init__(self, name):
        self.name = name

    def get_group(self, dimension):
        return f"{self.name}:{dimension}"


class MUSADeviceDetectionTest(unittest.TestCase):
    def test_auto_detects_musa_via_lazy_torch_musa_import(self):
        accelerator = mock.Mock()
        accelerator.is_available.return_value = True

        def fake_import(name):
            self.assertEqual(name, "torch_musa")
            setattr(torch, "musa", accelerator)

        try:
            if hasattr(torch, "musa"):
                delattr(torch, "musa")
            with (
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch.object(torch.cuda, "is_available", return_value=False),
                mock.patch(
                    "importlib.util.find_spec", return_value=object()
                ) as find_spec,
                mock.patch(
                    "importlib.import_module", side_effect=fake_import
                ) as import_mod,
            ):
                self.assertEqual(sf_utils.get_device_type(), "musa")
                find_spec.assert_called_once_with("torch_musa")
                import_mod.assert_called_once_with("torch_musa")
        finally:
            if hasattr(torch, "musa"):
                delattr(torch, "musa")

    def test_get_local_device_binds_musa_local_rank(self):
        sentinel = SimpleNamespace(type="musa", index=3)
        fake_torch = SimpleNamespace(device=mock.Mock(return_value=sentinel))
        with (
            mock.patch.dict(
                os.environ,
                {"SPECFORGE_DEVICE": "musa", "LOCAL_RANK": "3"},
                clear=True,
            ),
            mock.patch.object(sf_utils, "torch", fake_torch),
            mock.patch("importlib.util.find_spec", return_value=object()),
            mock.patch("importlib.import_module") as import_mod,
        ):
            device = sf_utils.get_local_device()
            make_dev = fake_torch.device

        self.assertIs(device, sentinel)
        import_mod.assert_called_once_with("torch_musa")
        make_dev.assert_called_once_with("musa", 3)


class MUSADistributedTest(unittest.TestCase):
    def test_backend_mapping_and_lazy_device_module(self):
        self.assertEqual(sf_dist._distributed_backend("musa"), "mccl")

        with mock.patch(
            "importlib.import_module", side_effect=ImportError("no torch_musa")
        ):
            with self.assertRaisesRegex(
                RuntimeError, "SPECFORGE_DEVICE=musa requires a compatible torch_musa"
            ):
                sf_dist._device_module("musa")

        accelerator = mock.Mock()

        def fake_import(name):
            self.assertEqual(name, "torch_musa")
            setattr(torch, "musa", accelerator)

        try:
            with mock.patch("importlib.import_module", side_effect=fake_import):
                self.assertIs(sf_dist._device_module("musa"), accelerator)
        finally:
            if hasattr(torch, "musa"):
                delattr(torch, "musa")

    def test_musa_init_uses_mccl_meshes_and_skips_cuda_yunchang(self):
        accelerator = mock.Mock()
        accelerator.is_available.return_value = True
        accelerator.device_count.return_value = 4
        events = []
        accelerator.set_device.side_effect = lambda rank: events.append(("bind", rank))
        target_mesh = _Mesh("target")
        draft_mesh = _Mesh("draft")
        sp_mesh = _Mesh("sp")
        group_ranks = {
            None: 2,
            "target:tp": 0,
            "target:dp": 2,
            "draft:draft_dp": 1,
            "draft:sp": 0,
            "sp:ring": 0,
            "sp:ulysses": 0,
        }

        with (
            mock.patch.dict(os.environ, {"LOCAL_RANK": "2"}),
            mock.patch.object(sf_dist, "get_device_type", return_value="musa"),
            mock.patch.object(sf_dist, "_device_module", return_value=accelerator),
            mock.patch.object(
                sf_dist.dist,
                "init_process_group",
                side_effect=lambda **kwargs: events.append(("init", kwargs["backend"])),
            ) as init_pg,
            mock.patch.object(sf_dist.dist, "is_initialized", return_value=False),
            mock.patch.object(
                sf_dist.dist,
                "get_rank",
                side_effect=lambda group=None: group_ranks[group],
            ),
            mock.patch.object(sf_dist.dist, "get_world_size", return_value=4),
            mock.patch.object(sf_dist.dist, "group", SimpleNamespace(WORLD="world")),
            mock.patch.object(
                sf_dist.dist.device_mesh,
                "init_device_mesh",
                side_effect=(target_mesh, draft_mesh, sp_mesh),
            ) as init_mesh,
            mock.patch.object(sf_dist, "_load_yunchang_globals") as load_yunchang,
        ):
            topology = sf_dist.init_distributed(
                timeout=5, tp_size=1, sp_ulysses_size=2, sp_ring_size=1
            )

        self.assertEqual(init_pg.call_args.kwargs["backend"], "mccl")
        self.assertEqual(events[:2], [("bind", 2), ("init", "mccl")])
        self.assertEqual(init_mesh.call_args_list[0].args[:2], ("musa", (4, 1)))
        self.assertEqual(init_mesh.call_args_list[1].args[:2], ("musa", (2, 2)))
        self.assertEqual(topology.device_type, "musa")
        load_yunchang.assert_not_called()


class MUSABackendAndLauncherTest(unittest.TestCase):
    def test_ddp_passes_musa_device_ids(self):
        fake_param = SimpleNamespace(
            device=SimpleNamespace(type="musa", index=1),
            requires_grad=True,
            ndim=2,
            numel=lambda: 16,
            dtype=torch.bfloat16,
        )
        fake_model = SimpleNamespace(
            parameters=lambda: iter([fake_param]),
            named_parameters=lambda: iter([("w", fake_param)]),
            buffers=lambda: iter([]),
            modules=lambda: iter([]),
        )
        backend = FSDPTrainingBackend(
            ParallelConfig(world_size=2, sharding_strategy="NO_SHARD")
        )
        with mock.patch("torch.nn.parallel.DistributedDataParallel") as ddp_cls:
            backend.prepare_model(fake_model, wrap=True)

        self.assertEqual(ddp_cls.call_args.kwargs["device_ids"], [1])
        self.assertEqual(ddp_cls.call_args.kwargs["output_device"], 1)

    def test_checkpoint_round_trip_uses_bound_musa_rng(self):
        accelerator = mock.Mock()
        accelerator.is_available.return_value = True
        accelerator.current_device.return_value = 3
        accelerator_state = torch.tensor([7, 8], dtype=torch.uint8)
        accelerator.get_rng_state.return_value = accelerator_state
        cpu_state = torch.tensor([1, 2, 3], dtype=torch.uint8)

        with (
            mock.patch.object(torch, "musa", accelerator, create=True),
            mock.patch("specforge.utils.get_device_type", return_value="musa"),
            mock.patch.object(torch, "get_rng_state", return_value=cpu_state),
        ):
            state = FSDPTrainingBackend._rng_state()

        self.assertEqual(state["device_type"], "musa")
        self.assertIs(state["musa"], accelerator_state)
        self.assertIsNone(state["cuda"])
        self.assertIsNone(state["npu"])
        accelerator.get_rng_state.assert_called_once_with(3)

        accelerator.reset_mock()
        accelerator.is_available.return_value = True
        accelerator.current_device.return_value = 3
        with (
            mock.patch.object(torch, "musa", accelerator, create=True),
            mock.patch.object(torch, "set_rng_state") as set_cpu_rng,
        ):
            FSDPTrainingBackend._set_rng_state(state)

        set_cpu_rng.assert_called_once_with(cpu_state)
        accelerator.set_rng_state.assert_called_once_with(accelerator_state, 3)

    def test_launcher_resolves_and_hides_musa_visible_devices(self):
        with mock.patch.dict(os.environ, {"SPECFORGE_DEVICE": "musa"}, clear=True):
            self.assertEqual(
                sf_launch._device_visibility_env_var(), "MUSA_VISIBLE_DEVICES"
            )
        with mock.patch.dict(os.environ, {"MUSA_VISIBLE_DEVICES": "0,1"}, clear=True):
            self.assertEqual(
                sf_launch._device_visibility_env_var(), "MUSA_VISIBLE_DEVICES"
            )
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch(
                "importlib.util.find_spec",
                side_effect=lambda name: object() if name == "torch_musa" else None,
            ),
        ):
            self.assertEqual(
                sf_launch._device_visibility_env_var(), "MUSA_VISIBLE_DEVICES"
            )
        self.assertEqual(
            sf_launch._hidden_devices_env_value("MUSA_VISIBLE_DEVICES"), ""
        )
        self.assertIsNone(
            sf_launch._hidden_devices_env_value("ASCEND_RT_VISIBLE_DEVICES")
        )
        with self.assertRaisesRegex(ValueError, "MUSA_VISIBLE_DEVICES"):
            ManagedLocalCaptureServerConfig(
                port=30000,
                cuda_visible_devices=["0"],
                env={"MUSA_VISIBLE_DEVICES": "0"},
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
