"""Exercise device-agnostic USP sequence/head exchange and backend dispatch."""

from datetime import timedelta
from math import lcm
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from specforge.modeling.draft.layers.attention.backends.usp_kernels import (
    _RING_BACKENDS,
    register_usp_ring_backend,
    resolve_usp_ring_backend,
)
from tests.test_layers.test_ascend_ring import fake_npu_kernels


def _check_ulysses(rank, world_size, store):
    from specforge.modeling.draft.layers.attention.backends.usp_kernels import (
        usp_cached_attention,
    )
    from specforge.modeling.draft.layers.attention.backends.usp_kernels.ascend import (
        ring_cached_attention,
    )

    dist.init_process_group(
        "gloo",
        init_method=store,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        torch.set_num_threads(1)
        mesh_2x1 = dist.device_mesh.init_device_mesh(
            "cpu", (2, 1, 2), mesh_dim_names=("dp", "ring", "ulysses")
        )
        ulysses, ring = mesh_2x1.get_group("ulysses"), mesh_2x1.get_group("ring")
        assert dist.get_process_group_ranks(ulysses) == [
            rank // 2 * 2,
            rank // 2 * 2 + 1,
        ]
        assert dist.get_process_group_ranks(ring) == [rank]

        mesh_2x2 = dist.device_mesh.init_device_mesh(
            "cpu", (1, 2, 2), mesh_dim_names=("dp", "ring", "ulysses")
        )
        u2, r2 = mesh_2x2.get_group("ulysses"), mesh_2x2.get_group("ring")
        assert dist.get_process_group_ranks(u2) == dist.get_process_group_ranks(ulysses)
        assert dist.get_process_group_ranks(r2) == [rank % 2, rank % 2 + 2]

        # Vary both GQA ratio and whether the KV heads need replication.
        for q_heads, kv_heads, u_group, r_group in (
            (4, 1, ulysses, ring),
            (4, 2, ulysses, ring),
            (6, 3, ulysses, ring),
            (4, 4, u2, r2),
        ):
            size = dist.get_world_size(u_group) * dist.get_world_size(r_group)
            torch.manual_seed(100 + rank // size)
            tensors = [
                torch.randn(2, heads, 3 * size, 8, requires_grad=True)
                for heads in (q_heads, kv_heads, kv_heads)
            ]
            owned = slice(rank % size * 3, (rank % size + 1) * 3)
            local = [
                tensor[:, :, owned].detach().requires_grad_() for tensor in tensors
            ]
            q, k, v = tensors
            expected = F.scaled_dot_product_attention(
                q,
                k.repeat_interleave(q_heads // kv_heads, dim=1),
                v.repeat_interleave(q_heads // kv_heads, dim=1),
                is_causal=True,
            )
            weight = torch.randn_like(expected)
            with fake_npu_kernels():
                actual, cache_k, cache_v = usp_cached_attention(
                    *local,
                    (),
                    (),
                    ulysses_group=u_group,
                    ring_group=r_group,
                    ring_backend=ring_cached_attention,
                )
                torch.testing.assert_close(actual, expected[:, :, owned])
                assert (
                    cache_k.shape == cache_v.shape == (2, 6, lcm(2, kv_heads) // 2, 8)
                )

                # Each shard owns only its local loss. The inverse exchanges
                # must deliver every query's gradients to the original KV rank.
                actual.backward(weight[:, :, owned])
            expected.backward(weight)
            for shard, full in zip(local, tensors):
                torch.testing.assert_close(shard.grad, full.grad[:, :, owned])
    finally:
        dist.destroy_process_group()


def _check_cuda_ulysses(rank, world_size, store):
    from specforge.modeling.draft.layers.attention.backends.usp_kernels import (
        usp_cached_attention,
    )

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=store,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        mesh = dist.device_mesh.init_device_mesh(
            "cuda", (1, 1, world_size), mesh_dim_names=("dp", "ring", "ulysses")
        )
        u_group, r_group = mesh.get_group("ulysses"), mesh.get_group("ring")
        torch.manual_seed(42)
        dev = torch.device("cuda", rank)
        q_full = torch.randn(
            2, 4, 16, 64, device=dev, dtype=torch.bfloat16, requires_grad=True
        )
        k_full = torch.randn(
            2, 2, 16, 64, device=dev, dtype=torch.bfloat16, requires_grad=True
        )
        v_full = torch.randn(
            2, 2, 16, 64, device=dev, dtype=torch.bfloat16, requires_grad=True
        )
        owned = slice(rank * 8, (rank + 1) * 8)
        q = q_full[:, :, owned].detach().requires_grad_()
        k = k_full[:, :, owned].detach().requires_grad_()
        v = v_full[:, :, owned].detach().requires_grad_()
        out, _, _ = usp_cached_attention(
            q, k, v, (), (), ulysses_group=u_group, ring_group=r_group
        )
        expected = F.scaled_dot_product_attention(
            q_full,
            k_full.repeat_interleave(2, dim=1),
            v_full.repeat_interleave(2, dim=1),
            is_causal=True,
        )
        torch.testing.assert_close(out, expected[:, :, owned], atol=2e-2, rtol=2e-2)
        grad = torch.randn_like(expected)
        out.backward(grad[:, :, owned])
        expected.backward(grad)
        torch.testing.assert_close(
            q.grad, q_full.grad[:, :, owned], atol=3e-2, rtol=3e-2
        )
        torch.testing.assert_close(
            k.grad, k_full.grad[:, :, owned], atol=3e-2, rtol=3e-2
        )
        torch.testing.assert_close(
            v.grad, v_full.grad[:, :, owned], atol=3e-2, rtol=3e-2
        )
    finally:
        dist.destroy_process_group()


def _has_cuda_flash_attn() -> bool:
    if not (torch.cuda.is_available() and torch.cuda.device_count() >= 2):
        return False
    from specforge.modeling.draft.layers.attention.backends.cached_flash import (
        _std_flash_attn_varlen_func,
    )

    return _std_flash_attn_varlen_func is not None


@skipUnless(dist.is_gloo_available(), "requires Gloo")
class AscendUlyssesTest(TestCase):
    def test_ulysses_attention_and_gradients(self):
        with TemporaryDirectory() as directory:
            mp.spawn(
                _check_ulysses,
                args=(4, Path(directory, "rdzv").as_uri()),
                nprocs=4,
                join=True,
            )

    def test_ring_backend_registry_resolves_builtin_and_custom_devices(self):
        self.assertTrue(callable(resolve_usp_ring_backend("cuda")))
        self.assertTrue(callable(resolve_usp_ring_backend("npu")))
        sentinel = lambda *args: args[0]
        register_usp_ring_backend("custom_xpu", sentinel)
        try:
            self.assertIs(resolve_usp_ring_backend("custom_xpu"), sentinel)
        finally:
            _RING_BACKENDS.pop("custom_xpu", None)
        with self.assertRaisesRegex(ValueError, "no USP cached ring attention backend"):
            resolve_usp_ring_backend("unknown_accel")

    @skipUnless(_has_cuda_flash_attn(), "requires 2 CUDA GPUs and flash-attn")
    def test_cuda_ulysses_flash_attention_and_gradients(self):
        with TemporaryDirectory() as directory:
            mp.spawn(
                _check_cuda_ulysses,
                args=(2, Path(directory, "rdzv").as_uri()),
                nprocs=2,
                join=True,
            )
