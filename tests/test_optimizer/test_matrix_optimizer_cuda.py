"""Multi-GPU CUDA/NCCL tests for FSDP2 matrix optimizers (Muon, Moonlight, MuonH)."""

from __future__ import annotations

import unittest

import torch
import torch.distributed as dist

from specforge.training.backend import ParallelConfig
from specforge.training.backends.fsdp2 import FSDP2TrainingBackend
from specforge.training.contracts import PrecisionSpec, SchedulerSpec
from tests.test_optimizer.test_matrix_optimizer import (
    _assign_deterministic_grads,
    _gather_full_params,
    _preset_spec,
    _reference_single_rank_steps,
    _SyntheticDraftModel,
)
from tests.test_runtime.test_fsdp2_cuda import CUDA, NGPU, _spawn_nccl

CI_TIER = "multi_gpu"

_FSDP2_BF16 = PrecisionSpec.resolve(runtime="fsdp2", model_dtype=torch.bfloat16)
_CUDA_SHARDINGS = ("NO_SHARD", "SHARD_GRAD_OP", "FULL_SHARD")
_CUDA_KINDS = ("muon", "moonlight", "muonh")


def _cuda_parity_worker(rank: int, world_size: int, _out_dir: str):
    from tests.test_runtime.test_dflash_host_syncs import _CountSyncs

    reports = {}
    for sharding in _CUDA_SHARDINGS:
        for kind in _CUDA_KINDS:
            torch.manual_seed(77)
            model = _SyntheticDraftModel().to("cuda", torch.bfloat16)
            backend = FSDP2TrainingBackend(
                ParallelConfig(
                    world_size=world_size,
                    sharding_strategy=sharding,
                    fsdp_process_group=dist.group.WORLD,
                ),
                optimizer_spec=_preset_spec(kind, lr=2e-3, weight_decay=0.02),
                scheduler_spec=SchedulerSpec(
                    kind="cosine", total_steps=10, warmup_ratio=0.2
                ),
                max_grad_norm=1e6,
                precision=_FSDP2_BF16,
            )
            try:
                backend.prepare_model(model)
                for step in range(3):
                    _assign_deterministic_grads(model, step)
                    backend.step()
                params = _gather_full_params(model)
                # A warmed-up optimizer step: momentum, the exchanges, AdamW.
                _assign_deterministic_grads(model, 3)
                with _CountSyncs() as syncs:
                    backend.optimizer.step()
                reports[f"{sharding} {kind}"] = {
                    "params": params,
                    "step_syncs": syncs.count,
                    "aux_fused": [
                        group["fused"]
                        for group in backend.optimizer.param_groups
                        if not group["is_matrix"]
                    ],
                }
            finally:
                backend.close()
    return reports


@unittest.skipUnless(CUDA and NGPU >= 2, "requires >=2 CUDA GPUs")
class FSDP2MatrixOptimizerCudaTest(unittest.TestCase):
    def test_two_nccl_ranks_match_one_gpu_without_a_host_sync(self):
        references = {
            kind: _reference_single_rank_steps(kind, num_steps=3, device="cuda")
            for kind in _CUDA_KINDS
        }
        for reports in _spawn_nccl(_cuda_parity_worker, world=2):
            for sharding in _CUDA_SHARDINGS:
                for kind in _CUDA_KINDS:
                    with self.subTest(sharding=sharding, kind=kind):
                        report = reports[f"{sharding} {kind}"]
                        self.assertEqual(report["step_syncs"], 0)
                        self.assertTrue(report["aux_fused"])
                        self.assertTrue(all(report["aux_fused"]))
                        for name, ref_tensor in references[kind].items():
                            got_tensor = report["params"][name]
                            if kind == "muonh" and sharding != "NO_SHARD":
                                # The pullback norm is summed in rank order.
                                self.assertTrue(
                                    torch.allclose(
                                        got_tensor, ref_tensor, atol=1e-6, rtol=1e-6
                                    ),
                                    f"{name}: max_diff="
                                    f"{(got_tensor - ref_tensor).abs().max().item()}",
                                )
                            else:
                                self.assertTrue(
                                    torch.equal(got_tensor, ref_tensor),
                                    f"{name}: max_diff="
                                    f"{(got_tensor - ref_tensor).abs().max().item()}",
                                )


if __name__ == "__main__":
    unittest.main()
