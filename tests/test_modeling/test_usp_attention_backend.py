"""Unit, contract, and Gloo distributed parity tests for Ring-decoupled USPAttentionBackend."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from specforge.algorithms.objectives import build_objective_model
from specforge.application.composition import resolve_run
from specforge.config.draft.attention import GQASpec, MLASpec
from specforge.config.draft.norm import RMSNormSpec
from specforge.config.draft.rope import DefaultRoPESpec
from specforge.modeling.draft.layers.attention.backends import (
    AttentionPreparationScope,
    EagerAttentionBackend,
    SequenceAttentionExecutor,
    USPAttentionBackend,
)
from specforge.modeling.draft.layers.attention.gqa import GQAAttention
from specforge.modeling.draft.layers.attention.masks import (
    AttentionLayout,
    ContextBlocks,
    PaddingMask,
)
from specforge.modeling.draft.layers.attention.mla import MLAAttention
from specforge.modeling.draft.models import build_draft_model
from specforge.training.sequence_parallel import SequenceParallel, gather_sharded_rows
from tests.test_config.draft_fixtures import draft_config as dflash_config
from tests.test_modeling.test_canonical_dflash2 import dflash2_config
from tests.test_modeling.test_canonical_domino import model_config as domino_config
from tests.test_modeling.test_canonical_dspark import model_config as dspark_config
from tests.test_modeling.test_canonical_eagle3 import model_config as eagle3_config
from tests.test_runtime.test_canonical_training import run_config, target_directory
from tests.utils import get_available_port


class _FakeGroup:
    def __init__(self, size: int, rank: int = 0):
        self._size = size
        self._rank = rank

    def size(self) -> int:
        return self._size

    def rank(self) -> int:
        return self._rank


class _RecordingRingExecutor(SequenceAttentionExecutor):
    """Mock Ring executor proving USPAttentionBackend cleanly delegates ring_size > 1."""

    def __init__(self):
        self.prepare_calls = []
        self.attend_calls = []

    def prepare(
        self,
        layout,
        *,
        batch_size,
        num_heads,
        is_causal,
        sliding_window,
        ring_group,
        ring_size,
    ):
        self.prepare_calls.append(
            dict(
                batch_size=batch_size,
                num_heads=num_heads,
                ring_size=ring_size,
                qlen=layout.query_positions.shape[1],
                klen=layout.key_positions.shape[1],
            )
        )
        q_ring = layout.query_positions.shape[1] // ring_size
        return "mock_ring_mask", torch.ones((batch_size, q_ring), dtype=torch.bool)

    def attend(
        self,
        query,
        key,
        value,
        *,
        mask,
        scale,
        dropout_p,
        training,
        return_lse,
        ring_group,
        ring_size,
    ):
        self.attend_calls.append(
            dict(
                mask=mask,
                q_shape=tuple(query.shape),
                k_shape=tuple(key.shape),
                v_shape=tuple(value.shape),
                ring_size=ring_size,
            )
        )
        return torch.zeros_like(query[..., : value.shape[-1]]), None


def _gloo_worker(rank: int, world_size: int, port: int, mode: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        sp_group = dist.group.WORLD
        ring_groups = [dist.new_group(ranks=[member]) for member in range(world_size)]
        sp = SequenceParallel(
            ring_group=ring_groups[rank],
            ulysses_group=sp_group,
            sequence_group=sp_group,
        )

        if mode == "gather_rows":
            torch.manual_seed(17)
            full_seq = torch.randn(1, 20, 12)
            chunk = 10
            local_seq = full_seq[:, rank * chunk : (rank + 1) * chunk].contiguous()
            # Rank 0 asks for rows from rank 1 and OOB; rank 1 asks for rows from rank 0
            local_pos = (
                torch.tensor([[[15, 19, 25, 0], [11, 2, 18, -1]]])
                if rank == 0
                else torch.tensor([[[0, 4, 9, 10], [3, 7, 14, 19]]])
            )
            got = gather_sharded_rows(local_seq, local_pos, group=sp_group)
            ref = torch.zeros_like(got)
            for i in range(local_pos.shape[1]):
                for j in range(local_pos.shape[2]):
                    p = int(local_pos[0, i, j])
                    if 0 <= p < full_seq.shape[1]:
                        ref[0, i, j] = full_seq[0, p]
            torch.testing.assert_close(got, ref, atol=0.0, rtol=0.0)
            return

        torch.manual_seed(42)
        batch, ctx_full, num_blocks, block_size, hidden_size = 1, 16, 4, 4, 32
        q_full = num_blocks * block_size
        ctx_local = ctx_full // world_size
        q_local = q_full // world_size

        norm = RMSNormSpec(eps=1e-6, weight_offset=0, has_weight=True)
        rope = DefaultRoPESpec(
            rope_theta=10000.0, partial_rotary_factor=1.0, interleaved=False
        )

        if mode in (
            "gqa_std",
            "gqa_kv_repeat",
            "gqa_head_mask",
            "gqa_tensor_head_mask",
        ):
            num_kv_heads = 1 if mode == "gqa_kv_repeat" else 2
            attn_cfg = GQASpec(
                num_attention_heads=4,
                num_key_value_heads=num_kv_heads,
                head_dim=8,
                attention_bias=False,
                attention_dropout=0.0,
                qk_norm=True,
                qk_norm_scope="head",
                qk_norm_position="before_rope",
                output_gate=False,
                is_causal=False,
                sliding_window=None,
                rope_parameters=None,
                qk_norm_config=None,
            )
            ref_attn = GQAAttention(
                attn_cfg,
                input_size=hidden_size,
                hidden_size=hidden_size,
                norm=norm,
                rope=rope,
                backend=EagerAttentionBackend(),
            )
            usp_attn = GQAAttention(
                attn_cfg,
                input_size=hidden_size,
                hidden_size=hidden_size,
                norm=norm,
                rope=rope,
                backend=USPAttentionBackend(
                    sequence_parallel=sp,
                    local_backend=EagerAttentionBackend(),
                ),
            )
            rotary_dim = 8
        elif mode == "mla":
            attn_cfg = MLASpec(
                num_attention_heads=4,
                q_lora_rank=16,
                kv_lora_rank=12,
                qk_nope_head_dim=8,
                qk_rope_head_dim=4,
                v_head_dim=6,
                attention_bias=False,
                attention_dropout=0.0,
                is_causal=False,
                sliding_window=None,
                rope_parameters=None,
            )
            ref_attn = MLAAttention(
                attn_cfg,
                input_size=hidden_size,
                hidden_size=hidden_size,
                norm=norm,
                rope=rope,
                backend=EagerAttentionBackend(),
            )
            usp_attn = MLAAttention(
                attn_cfg,
                input_size=hidden_size,
                hidden_size=hidden_size,
                norm=norm,
                rope=rope,
                backend=USPAttentionBackend(
                    sequence_parallel=sp,
                    local_backend=EagerAttentionBackend(),
                ),
            )
            rotary_dim = 4
        else:
            raise ValueError(mode)

        usp_attn.load_state_dict(ref_attn.state_dict())

        # Deterministic inputs identical on every rank
        full_hidden = torch.randn(batch, q_full, hidden_size)
        full_ctx = torch.randn(batch, ctx_full, hidden_size)
        full_cos_ctx = torch.randn(batch, ctx_full, rotary_dim)
        full_sin_ctx = torch.randn(batch, ctx_full, rotary_dim)
        full_cos_q = torch.randn(batch, q_full, rotary_dim)
        full_sin_q = torch.randn(batch, q_full, rotary_dim)

        anchors = torch.tensor([[2, 6, 11, 14]], dtype=torch.long)
        keep = torch.tensor([[True, True, True, False]], dtype=torch.bool)
        ctx_valid = torch.tensor([[True] * 14 + [False, False]], dtype=torch.bool)
        q_pos = (anchors[..., None] + torch.arange(block_size)).flatten(1)
        k_pos = torch.cat((torch.arange(ctx_full)[None], q_pos), dim=1)
        layout = AttentionLayout(
            query_positions=q_pos,
            key_positions=k_pos,
            context_blocks=ContextBlocks(
                block_size=block_size,
                context_lengths=anchors,
                context_valid=ctx_valid,
                active_blocks=keep,
            ),
        )
        ref_layout = layout
        if mode in ("gqa_head_mask", "gqa_tensor_head_mask"):
            # Heads 0 and 3 see context. Only the second shard sees slot 0.
            blocks = layout.context_blocks

            def visible(b, h, q, k):
                return (
                    blocks(b, h, q, k)
                    & ((h == 0) | (h == 3) | (k >= ctx_full))
                    & ((h >= 2) | (q % block_size != 0))
                )

            full_mask = blocks.compute_visibility().expand(-1, 4, -1, -1).clone()
            full_mask[:, 1:3, :, :ctx_full] = False
            full_mask[:, :2, ::block_size, :] = False
            ref_layout = AttentionLayout(
                query_positions=q_pos, key_positions=k_pos, visibility=full_mask
            )
            layout = (
                ref_layout
                if mode == "gqa_tensor_head_mask"
                else AttentionLayout(
                    query_positions=q_pos,
                    key_positions=k_pos,
                    visibility=visible,
                    active_queries=blocks.compute_active_queries(),
                )
            )
        grad_out_full = torch.randn(batch, q_full, hidden_size)

        # Reference full-sequence forward & backward
        ref_h = full_hidden.clone().requires_grad_(True)
        ref_c = full_ctx.clone().requires_grad_(True)
        ref_pe = (
            torch.cat((full_cos_ctx, full_cos_q), dim=1),
            torch.cat((full_sin_ctx, full_sin_q), dim=1),
        )
        with AttentionPreparationScope() as scope:
            ref_prep = ref_attn.prepare(ref_layout, scope, batch_size=batch)
        ref_out = ref_attn(
            ref_h,
            attention=ref_prep,
            position_embeddings=ref_pe,
            target_context=ref_c,
        )
        (ref_out * grad_out_full).sum().backward()

        # Ulysses SP forward & backward on rank's slice
        q_slice = slice(rank * q_local, (rank + 1) * q_local)
        c_slice = slice(rank * ctx_local, (rank + 1) * ctx_local)
        usp_h = full_hidden[:, q_slice].clone().detach().requires_grad_(True)
        usp_c = full_ctx[:, c_slice].clone().detach().requires_grad_(True)
        usp_pe = (
            torch.cat((full_cos_ctx[:, c_slice], full_cos_q[:, q_slice]), dim=1),
            torch.cat((full_sin_ctx[:, c_slice], full_sin_q[:, q_slice]), dim=1),
        )
        with AttentionPreparationScope() as scope:
            usp_prep = usp_attn.prepare(layout, scope, batch_size=batch)
        usp_out = usp_attn(
            usp_h,
            attention=usp_prep,
            position_embeddings=usp_pe,
            target_context=usp_c,
        )
        (usp_out * grad_out_full[:, q_slice]).sum().backward()

        # Forward output matches local slice exactly
        torch.testing.assert_close(usp_out, ref_out[:, q_slice], atol=1e-5, rtol=1e-5)
        # Input gradients match local slice exactly
        torch.testing.assert_close(
            usp_h.grad, ref_h.grad[:, q_slice], atol=1e-5, rtol=1e-5
        )
        torch.testing.assert_close(
            usp_c.grad, ref_c.grad[:, c_slice], atol=1e-5, rtol=1e-5
        )
        # Sum of parameter gradients across SP ranks matches reference exactly
        for (name, ref_p), (_, usp_p) in zip(
            ref_attn.named_parameters(), usp_attn.named_parameters()
        ):
            summed = usp_p.grad.clone()
            dist.all_reduce(summed, op=dist.ReduceOp.SUM, group=sp_group)
            torch.testing.assert_close(
                summed, ref_p.grad, atol=1e-5, rtol=1e-5, msg=f"grad mismatch on {name}"
            )
    finally:
        dist.destroy_process_group()


class USPAttentionBackendUnitTest(unittest.TestCase):
    def test_ring_decoupling_rejects_unimplemented_and_accepts_custom_ring_executor(
        self,
    ):
        ring_sp = SequenceParallel(
            ring_group=_FakeGroup(2, rank=0),
            ulysses_group=_FakeGroup(1, rank=0),
            sequence_group=_FakeGroup(2, rank=0),
        )
        with self.assertRaisesRegex(NotImplementedError, "sp_ring_size=2"):
            USPAttentionBackend(ring_sp, local_backend=EagerAttentionBackend())

        mock_ring = _RecordingRingExecutor()
        backend = USPAttentionBackend(
            ring_sp,
            local_backend=EagerAttentionBackend(),
            ring_executor=mock_ring,
        )
        self.assertEqual(backend.ulysses_size, 1)
        self.assertEqual(backend.ring_size, 2)
        self.assertEqual(backend.sequence_parallel_size, 2)

        q_pos = torch.arange(8)[None]
        k_pos = torch.arange(16)[None]
        layout = AttentionLayout(
            query_positions=q_pos,
            key_positions=k_pos,
            visibility=PaddingMask(
                torch.ones(1, 8, dtype=torch.bool),
                torch.ones(1, 16, dtype=torch.bool),
            ),
            active_queries=torch.ones(1, 8, dtype=torch.bool),
        )
        with AttentionPreparationScope() as scope:
            prepared = scope.prepare(
                backend,
                layout,
                batch_size=1,
                num_heads=4,
                is_causal=False,
                sliding_window=None,
            )
        q = torch.randn(1, 4, 4, 8)
        k = torch.randn(1, 2, 8, 8)
        v = torch.randn(1, 2, 8, 8)
        result = prepared.attend(q, k, v, scale=0.25, dropout_p=0.0, training=True)
        self.assertEqual(result.output.shape, (1, 4, 4, 8))
        self.assertEqual(result.active_queries.shape, (1, 4))
        self.assertEqual(len(mock_ring.prepare_calls), 1)
        self.assertEqual(mock_ring.prepare_calls[0]["ring_size"], 2)
        self.assertEqual(len(mock_ring.attend_calls), 1)
        self.assertEqual(mock_ring.attend_calls[0]["ring_size"], 2)

    def test_block_objectives_accept_ulysses_and_reject_ring(self):
        with TemporaryDirectory() as temp:
            target = target_directory(Path(temp))
            for name, cfg_fn in (
                ("dflash", dflash_config),
                ("dflash2", dflash2_config),
                ("dspark", dspark_config),
                ("domino", domino_config),
            ):
                with self.subTest(objective=name):
                    ulysses_cfg = run_config(
                        target,
                        cfg_fn(),
                        training={
                            "attention_backend": "usp",
                            "sp_ulysses_size": 2,
                            "sp_ring_size": 1,
                        },
                    )
                    resolved = resolve_run(ulysses_cfg)
                    self.assertEqual(resolved.config.training.attention_backend, "usp")
                    self.assertEqual(resolved.config.training.sp_ulysses_size, 2)

                    ring_cfg = run_config(
                        target,
                        cfg_fn(),
                        training={
                            "attention_backend": "usp",
                            "sp_ulysses_size": 1,
                            "sp_ring_size": 2,
                        },
                    )
                    with self.assertRaisesRegex(
                        ValueError, "ring sequence parallelism"
                    ):
                        resolve_run(ring_cfg)

            # Eagle3 retains full Ring support.
            eagle_ring_cfg = run_config(
                target,
                eagle3_config(),
                training={
                    "attention_backend": "usp",
                    "sp_ulysses_size": 1,
                    "sp_ring_size": 2,
                    "objective_options": {"ttt_length": 3},
                },
            )
            resolved_eagle = resolve_run(eagle_ring_cfg)
            self.assertEqual(resolved_eagle.config.training.sp_ring_size, 2)

    def test_build_objective_model_rejects_ring_for_block_objective(self):
        model = build_draft_model(dflash_config(), backend="eager")
        ring_sp = SequenceParallel(
            ring_group=_FakeGroup(2),
            ulysses_group=_FakeGroup(1),
            sequence_group=_FakeGroup(2),
        )
        with self.assertRaisesRegex(ValueError, "ring sequence parallelism"):
            build_objective_model(
                model,
                attention_backend="usp",
                sequence_parallel=ring_sp,
            )

    def test_gloo_2rank_gqa_mla_kv_repeat_and_sharded_gather_parity(self):
        for mode in (
            "gather_rows",
            "gqa_std",
            "gqa_kv_repeat",
            "gqa_head_mask",
            "gqa_tensor_head_mask",
            "mla",
        ):
            with self.subTest(mode=mode):
                mp.spawn(
                    _gloo_worker,
                    nprocs=2,
                    args=(2, get_available_port(), mode),
                    join=True,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
