"""Multi-GPU CUDA NCCL parity tests for Ulysses SP on block objectives (DFlash/DFlash2/DSpark/Domino).

Verifies:
1. Exact forward loss and parameter-gradient parity against single-GPU FlexAttention
   across 4-GPU Ulysses SP (``sp_ulysses_size=4, sp_ring_size=1``) for:
   - DFlash (non-divisible sequence length with tail padding)
   - DFlash2 + DMTP (GroupedCausalConv + CandidateSelector + sharded mtp_hidden_states)
   - DSpark with SFT tail-only loss_mask (ranks 0..2 have zero supervised tokens;
     verifies global anchor balancing, sharded teacher gather, MarkovHead, ConfidenceHead,
     and microbatch reduction)
   - Domino (DominoGRUHead + suffix projection)
   - GQA KV-head repeat (num_key_value_heads=2 < sp_ulysses_size=4)
   - MLA attention (MLAAttention with FlexAttention)
2. End-to-end 4-GPU FSDP2 Trainer.fit() parity under DP=2 x Ulysses=2 using native
   PyTorch 3D DeviceMesh topology (no yunchang required).
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from specforge.algorithms.objectives import build_objective_model
from specforge.application.composition import resolve_run
from specforge.config.draft.architecture.block import AnchoredBlockSpec
from specforge.config.draft.architecture.mtp_conditioning import MTPConditioningSpec
from specforge.config.draft.attention import GQASpec, MLASpec
from specforge.config.draft.conv import GroupedCausalConvSpec
from specforge.config.draft.layer import LayerSpec
from specforge.distributed import destroy_distributed, init_distributed
from specforge.modeling.draft.layers.attention.backends import (
    FlexAttentionBackend,
    USPAttentionBackend,
)
from specforge.modeling.draft.models import build_draft_model
from specforge.training.assembly import build_training_run
from specforge.training.canonical_data import shard_sequence
from specforge.training.sequence_parallel import sequence_parallel_groups
from tests.test_config.draft_fixtures import draft_config as dflash_config
from tests.test_modeling.test_canonical_dmtp import model_config as dmtp_config
from tests.test_modeling.test_canonical_domino import model_config as domino_config
from tests.test_modeling.test_canonical_dspark import model_config as dspark_config
from tests.test_runtime.test_canonical_training import run_config
from tests.utils import get_available_port

CUDA = torch.cuda.is_available()
NGPU = torch.cuda.device_count() if CUDA else 0
WORLD_SIZE = 4


def _init_rank(rank: int, world_size: int, port: int, *, ulysses: int, ring: int = 1):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    return init_distributed(
        timeout=5, tp_size=1, sp_ulysses_size=ulysses, sp_ring_size=ring
    )


def _scale_heads_for_sp4(draft, *, kv_heads: int = 4):
    """Ensure num_attention_heads=8, head_dim=16 (FlexAttention friendly) for SP=4."""
    hidden_size = 128
    attn = GQASpec(
        num_attention_heads=8,
        num_key_value_heads=kv_heads,
        head_dim=16,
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
    mlp_configs = {
        k: replace(v, intermediate_size=128) for k, v in draft.mlp_configs.items()
    }
    target_features = replace(
        draft.spec_config.target_features, hidden_size=hidden_size
    )
    spec_kwargs = {"target_features": target_features}
    if getattr(draft.spec_config, "mtp", None) is not None:
        spec_kwargs["mtp"] = replace(draft.spec_config.mtp, hidden_size=hidden_size)
    return replace(
        draft,
        hidden_size=hidden_size,
        target_bindings=(),
        target_logit_transform=None,
        attention_configs={k: attn for k in draft.attention_configs},
        mlp_configs=mlp_configs,
        spec_config=replace(draft.spec_config, **spec_kwargs),
    )


def _scenario_draft_and_batch(scenario: str, device: torch.device):
    torch.manual_seed(100)
    if scenario == "dflash":
        draft = _scale_heads_for_sp4(dflash_config(), kv_heads=4)
        seq_len = 131  # intentionally not divisible by 4!
        loss_mask = torch.ones(1, seq_len, dtype=torch.float32)
        loss_mask[:, :8] = 0.0
        extra = {}
        needs_teacher = False
    elif scenario == "dflash2_dmtp":
        base = _scale_heads_for_sp4(dmtp_config(), kv_heads=4)
        draft = replace(
            base,
            conv_configs={"conv": GroupedCausalConvSpec(kernel_size=2, group_size=16)},
            layer_configs={
                "full_dense": LayerSpec(
                    attention="full", mlp="dense", sublayer_conv="conv"
                )
            },
            spec_config=replace(
                base.spec_config,
                block=AnchoredBlockSpec(block_size=4),
                mtp=MTPConditioningSpec(
                    hidden_size=128,
                    conditioning="residual_lowrank",
                    residual_rank=8,
                    residual_eps=1e-6,
                    drop_anchor=False,
                ),
                selector_rank=8,
                selector_top_k=8,
            ),
        )
        seq_len = 128
        loss_mask = torch.ones(1, seq_len, dtype=torch.float32)
        loss_mask[:, :4] = 0.0
        extra = {"mtp_hidden_states": torch.randn(1, seq_len, 128)}
        needs_teacher = False
    elif scenario == "dspark_sft_tail":
        draft = _scale_heads_for_sp4(
            dspark_config(kind="vanilla", confidence=True, with_markov=True), kv_heads=4
        )
        seq_len = 128
        # SFT prompt+response pattern: first 96 tokens (ranks 0..2) have loss_mask=0!
        loss_mask = torch.zeros(1, seq_len, dtype=torch.float32)
        loss_mask[:, 96:] = 1.0
        extra = {
            "target_last_hidden_states": torch.randn(1, seq_len, draft.hidden_size)
        }
        needs_teacher = True
    elif scenario == "domino":
        draft = _scale_heads_for_sp4(domino_config(), kv_heads=4)
        seq_len = 128
        loss_mask = torch.ones(1, seq_len, dtype=torch.float32)
        loss_mask[:, :6] = 0.0
        extra = {}
        needs_teacher = False
    elif scenario == "dspark_kv_repeat":
        # num_key_value_heads=2 < sp_ulysses_size=4 -> tests KV head repeat x2!
        draft = _scale_heads_for_sp4(
            dspark_config(kind="vanilla", confidence=True, with_markov=True), kv_heads=2
        )
        seq_len = 128
        loss_mask = torch.ones(1, seq_len, dtype=torch.float32)
        loss_mask[:, :8] = 0.0
        extra = {
            "target_last_hidden_states": torch.randn(1, seq_len, draft.hidden_size)
        }
        needs_teacher = True
    elif scenario == "dflash_mla":
        base = _scale_heads_for_sp4(dflash_config(), kv_heads=4)
        mla = MLASpec(
            rope_parameters=None,
            num_attention_heads=8,
            q_lora_rank=32,
            kv_lora_rank=24,
            qk_nope_head_dim=16,
            qk_rope_head_dim=16,
            v_head_dim=32,
            attention_bias=False,
            attention_dropout=0.0,
            is_causal=False,
            sliding_window=None,
        )
        draft = replace(
            base,
            attention_configs={k: mla for k in base.attention_configs},
        )
        seq_len = 128
        loss_mask = torch.ones(1, seq_len, dtype=torch.float32)
        loss_mask[:, :8] = 0.0
        extra = {}
        needs_teacher = False
    else:
        raise ValueError(f"unknown scenario {scenario}")

    input_width = draft.spec_config.target_features.input_width()
    batch = {
        "input_ids": torch.randint(0, draft.vocab_size, (1, seq_len), dtype=torch.long),
        "loss_mask": loss_mask,
        "attention_mask": torch.ones(1, seq_len, dtype=torch.bool),
        "hidden_states": torch.randn(1, seq_len, input_width),
        **extra,
    }
    return draft, batch, needs_teacher


def _parity_worker(rank: int, world_size: int, port: int, scenarios: tuple[str, ...]):
    topology = _init_rank(rank, world_size, port, ulysses=world_size, ring=1)
    try:
        device = torch.device(f"cuda:{topology.local_rank}")
        sp = sequence_parallel_groups(topology)

        for scenario in scenarios:
            draft, full_batch_cpu, needs_teacher = _scenario_draft_and_batch(
                scenario, device
            )
            torch.manual_seed(7)
            torch.cuda.manual_seed_all(7)

            ref_model = build_draft_model(
                draft,
                backend=FlexAttentionBackend(),
                device=device,
                dtype=torch.float32,
            ).train()
            usp_backend = USPAttentionBackend(
                sequence_parallel=sp,
                local_backend=FlexAttentionBackend(),
            )
            usp_model = build_draft_model(
                draft,
                backend=usp_backend,
                device=device,
                dtype=torch.float32,
            ).train()
            usp_model.load_state_dict(ref_model.state_dict())

            teacher_head = None
            if needs_teacher:
                teacher_head = torch.nn.Linear(
                    draft.hidden_size,
                    draft.vocab_size,
                    bias=False,
                    device=device,
                    dtype=torch.float32,
                )
                torch.manual_seed(99)
                torch.nn.init.normal_(teacher_head.weight, std=0.02)

            ref_runtime = build_objective_model(
                ref_model,
                options={"num_anchors": 8},
                target_head=teacher_head,
                attention_backend="flex_attention",
                anchor_sampling="host",
                anchor_seed=123,
            )
            usp_runtime = build_objective_model(
                usp_model,
                options={"num_anchors": 8},
                target_head=teacher_head,
                attention_backend="usp",
                sequence_parallel=sp,
                anchor_sampling="host",
                anchor_seed=123,
            )

            # 1. Full-sequence reference forward + backward
            ref_host = ref_runtime.host_inputs(
                full_batch_cpu, sample_ids=["sample-0"], epoch=0
            )
            ref_batch = {
                k: v.to(device) for k, v in {**full_batch_cpu, **ref_host}.items()
            }
            ref_res = ref_runtime(
                ref_batch, step=0, total_steps=10, collect_detailed_metrics=True
            )
            ref_loss = ref_res.loss
            ref_loss.backward()

            # 2. Ulysses SP forward + backward on rank's non-overlapping shard (overlap=0)
            local_cpu = shard_sequence(
                full_batch_cpu, rank=sp.rank, size=sp.size, overlap=0
            )
            usp_host = usp_runtime.host_inputs(
                local_cpu, sample_ids=["sample-0"], epoch=0
            )
            usp_batch = {k: v.to(device) for k, v in {**local_cpu, **usp_host}.items()}
            usp_res = usp_runtime(
                usp_batch, step=0, total_steps=10, collect_detailed_metrics=True
            )

            # Pool loss exactly as DataParallelRunner does across SP ranks
            if usp_res.terms:
                # microbatch reduction (DSpark): sum_t c_t * num_t / global_den_t
                sp_loss = torch.zeros((), device=device, dtype=torch.float32)
                for coeff, num, den in usp_res.terms:
                    global_den = den.detach().clone()
                    dist.all_reduce(
                        global_den, op=dist.ReduceOp.SUM, group=sp.sequence_group
                    )
                    sp_loss = sp_loss + coeff * num / global_den.where(
                        global_den > 0, 1
                    )
                sp_loss.backward()
                global_loss = sp_loss.detach().clone()
                dist.all_reduce(
                    global_loss, op=dist.ReduceOp.SUM, group=sp.sequence_group
                )
            else:
                # window reduction (DFlash / DFlash2 / Domino): sum(num) / sum(den)
                global_den = usp_res.denominator.detach().clone()
                dist.all_reduce(
                    global_den, op=dist.ReduceOp.SUM, group=sp.sequence_group
                )
                scaled_loss = usp_res.numerator / global_den.where(global_den > 0, 1)
                scaled_loss.backward()
                global_loss = scaled_loss.detach().clone()
                dist.all_reduce(
                    global_loss, op=dist.ReduceOp.SUM, group=sp.sequence_group
                )

            torch.testing.assert_close(
                global_loss,
                ref_loss.detach(),
                atol=2e-4,
                rtol=2e-4,
                msg=f"[{scenario}] rank {rank} loss mismatch: usp={global_loss.item()} ref={ref_loss.item()}",
            )

            # Every trainable parameter gradient summed across SP ranks matches reference!
            for (name, ref_p), (_, usp_p) in zip(
                ref_model.named_parameters(), usp_model.named_parameters()
            ):
                if not ref_p.requires_grad:
                    continue
                if ref_p.grad is None:
                    assert usp_p.grad is None, f"[{scenario}] unexpected grad on {name}"
                    continue
                summed_grad = (
                    torch.zeros_like(ref_p.grad)
                    if usp_p.grad is None
                    else usp_p.grad.clone()
                )
                dist.all_reduce(
                    summed_grad, op=dist.ReduceOp.SUM, group=sp.sequence_group
                )
                torch.testing.assert_close(
                    summed_grad,
                    ref_p.grad,
                    atol=5e-4,
                    rtol=5e-4,
                    msg=f"[{scenario}] rank {rank} grad mismatch on {name}",
                )
    finally:
        destroy_distributed(topology)


def _write_flex_target_directory(root: Path) -> Path:
    from safetensors.torch import save_file
    from transformers import Qwen3Config

    target = root / "target"
    Qwen3Config(
        hidden_size=64,
        vocab_size=64,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=128,
    ).save_pretrained(target)
    save_file(
        {
            "model.embed_tokens.weight": torch.randn(64, 64),
            "lm_head.weight": torch.randn(64, 64),
        },
        target / "model.safetensors",
    )
    return target


def _write_dspark_offline_dataset(features_dir: Path, draft, *, num_samples: int = 4):
    features_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(2026)
    input_width = draft.spec_config.target_features.input_width()
    hidden_size = draft.hidden_size
    lengths = [64, 67, 70, 65]  # mix of even and odd lengths
    for i in range(num_samples):
        seq = lengths[i % len(lengths)]
        mask = torch.ones(seq, dtype=torch.float32)
        mask[:4] = 0.0
        torch.save(
            {
                "input_ids": torch.randint(
                    0, draft.vocab_size, (seq,), dtype=torch.long
                ),
                "loss_mask": mask,
                "hidden_states": torch.randn(1, seq, input_width, dtype=torch.bfloat16),
                "target_last_hidden_states": torch.randn(
                    1, seq, hidden_size, dtype=torch.bfloat16
                ),
            },
            features_dir / f"{i:04d}.ckpt",
        )


def _fsdp2_trainer_worker(rank: int, world_size: int, port: int, workdir: str):
    topology = _init_rank(rank, world_size, port, ulysses=2, ring=1)
    try:
        work = Path(workdir)
        target_dir = work / "target"
        features_dir = work / "features"
        out_dir = work / "output"

        base_dspark = dspark_config(kind="vanilla", confidence=True, with_markov=True)
        # Match _write_flex_target_directory hidden_size=64, head_dim=16 (FlexAttention >=16)
        draft = replace(
            base_dspark,
            hidden_size=64,
            vocab_size=64,
            attention_configs={
                k: GQASpec(
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=16,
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
                for k in base_dspark.attention_configs
            },
            mlp_configs={
                k: replace(v, intermediate_size=128)
                for k, v in base_dspark.mlp_configs.items()
            },
            spec_config=replace(
                base_dspark.spec_config,
                target_features=replace(
                    base_dspark.spec_config.target_features, hidden_size=64
                ),
            ),
        )

        cfg = run_config(
            target_dir,
            draft,
            data={
                "hidden_states_path": str(features_dir),
                "max_length": 128,
                "dataloader_num_workers": 0,
            },
            model={
                "target_model_path": str(target_dir),
                "torch_dtype": "bfloat16",
                "use_liger_kernel": False,
            },
            training={
                "runtime": "fsdp2",
                "attention_backend": "usp",
                "sp_ulysses_size": 2,
                "sp_ring_size": 1,
                "batch_size": 1,
                "accumulation_steps": 1,
                "max_steps": 1,
                "total_steps": 1,
                "log_interval": 1,
                "anchor_sampling": "host",
                "seed": 42,
                "objective_options": {"num_anchors": 8},
            },
            output_dir=str(out_dir),
            run_id="dspark-dp2-sp2-e2e",
        )
        resolved = resolve_run(cfg)
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

        logged = []
        run = build_training_run(
            resolved.config,
            algorithm=resolved.algorithm,
            topology=topology,
        )
        run.trainer._controller.logger = lambda metrics, step: logged.append(
            (step, dict(metrics))
        )
        steps = run.run()
        assert steps == 1, f"rank {rank} expected 1 step, got {steps}"
        assert len(logged) == 1, f"rank {rank} expected 1 logged record, got {logged}"
        metrics = logged[0][1]
        assert math.isfinite(float(metrics["loss"])), f"non-finite loss: {metrics}"
        assert math.isfinite(float(metrics["grad_norm"])), (
            f"non-finite grad_norm: {metrics}"
        )
        assert float(metrics["grad_norm"]) > 0.0, f"zero grad_norm: {metrics}"

        with open(work / f"rank_{rank}.json", "w") as fh:
            json.dump(
                {
                    "rank": rank,
                    "sp_size": topology.sp_size,
                    "draft_dp_size": topology.draft_dp_size,
                    "loss": float(metrics["loss"]),
                    "grad_norm": float(metrics["grad_norm"]),
                },
                fh,
            )
    finally:
        destroy_distributed(topology)


@unittest.skipUnless(
    CUDA and NGPU >= WORLD_SIZE,
    f"requires {WORLD_SIZE} CUDA devices for Ulysses SP distributed parity tests",
)
class BlockUlyssesSPDistributedTest(unittest.TestCase):
    def test_4gpu_ulysses_forward_and_gradient_parity(self):
        scenarios = (
            "dflash",
            "dflash2_dmtp",
            "dspark_sft_tail",
            "domino",
            "dspark_kv_repeat",
            "dflash_mla",
        )
        mp.spawn(
            _parity_worker,
            nprocs=WORLD_SIZE,
            args=(WORLD_SIZE, get_available_port(), scenarios),
            join=True,
        )

    def test_4gpu_dp2_ulysses2_fsdp2_trainer_e2e(self):
        with tempfile.TemporaryDirectory(prefix="dspark_ulysses_fsdp2_") as work:
            work_path = Path(work)
            _write_flex_target_directory(work_path)
            base_dspark = dspark_config(
                kind="vanilla", confidence=True, with_markov=True
            )
            draft = replace(
                base_dspark,
                hidden_size=64,
                vocab_size=64,
                spec_config=replace(
                    base_dspark.spec_config,
                    target_features=replace(
                        base_dspark.spec_config.target_features, hidden_size=64
                    ),
                ),
            )
            _write_dspark_offline_dataset(work_path / "features", draft, num_samples=4)

            mp.spawn(
                _fsdp2_trainer_worker,
                nprocs=WORLD_SIZE,
                args=(WORLD_SIZE, get_available_port(), work),
                join=True,
            )

            losses = []
            for rank in range(WORLD_SIZE):
                data = json.loads((work_path / f"rank_{rank}.json").read_text())
                self.assertEqual(data["sp_size"], 2)
                self.assertEqual(data["draft_dp_size"], 2)
                losses.append(data["loss"])
            # All ranks report the same globally reduced step loss
            for loss in losses[1:]:
                self.assertTrue(
                    math.isclose(loss, losses[0], rel_tol=1e-5, abs_tol=1e-5),
                    f"rank loss mismatch: {losses}",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
