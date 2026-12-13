"""Distributed parity and FSDP2 Trainer e2e tests for Ulysses SP on block objectives.

Covers:
1. CPU/Gloo 4-rank parity (always runs in CI, no GPU required) with EagerAttentionBackend
   across DFlash (CE, device anchors, lk_lambda, MoE balancer), DFlash2+DMTP, DSpark
   (SFT tail + 1-anchor uneven eval), Domino, GQA KV-head repeat, and MLA, verifying
   loss, summed gradients, ``walk_accepted_length``, and no-grad eval parity.
2. 2-GPU CUDA/NCCL + FlexAttention parity (runs on 2-GPU CI runners) including KV-head
   repeat (``kv_heads=1 < sp=2`` -> ``reduce_scatter_tensor``), ``lk_lambda``, DSpark
   eval, and 2-GPU FSDP2 ``Trainer.fit()`` numerical parity against a 1-GPU reference.
3. 4-GPU CUDA/NCCL DP=2 x Ulysses=2 FSDP2 ``Trainer.fit()`` numerical parity against a
   1-GPU ``accumulation_steps=2`` reference when 4+ GPUs are available.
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
    EagerAttentionBackend,
    FlexAttentionBackend,
    USPAttentionBackend,
)
from specforge.modeling.draft.models import build_draft_model
from specforge.training.assembly import build_training_run
from specforge.training.canonical_data import shard_sequence
from specforge.training.sequence_parallel import (
    SequenceParallel,
    sequence_parallel_groups,
)
from tests.test_config.draft_fixtures import draft_config as dflash_config
from tests.test_modeling.test_canonical_dmtp import model_config as dmtp_config
from tests.test_modeling.test_canonical_domino import model_config as domino_config
from tests.test_modeling.test_canonical_dspark import model_config as dspark_config
from tests.test_modeling.test_draft_moe_ffn import expert_spec, moe_spec, router_spec
from tests.test_runtime.test_canonical_training import run_config
from tests.utils import get_available_port

CUDA = torch.cuda.is_available()
NGPU = torch.cuda.device_count() if CUDA else 0

ALL_SCENARIOS = (
    "dflash",
    "dflash_device_anchors",
    "dflash_lk_lambda",
    "dflash2_dmtp",
    "dspark_sft_tail",
    "dspark_single_anchor_eval",
    "domino",
    "dspark_kv_repeat",
    "dflash_mla",
    "dflash_moe_balancer",
    "dflash_moe_aux_loss",
    "dspark_moe_aux_loss",
)


def _init_cuda_rank(
    rank: int, world_size: int, port: int, *, ulysses: int, ring: int = 1
):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    return init_distributed(
        timeout=5, tp_size=1, sp_ulysses_size=ulysses, sp_ring_size=ring
    )


def _init_gloo_sp(rank: int, world_size: int, port: int) -> SequenceParallel:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    sp_group = dist.new_group(list(range(world_size)))
    ring_group = None
    for r in range(world_size):
        g = dist.new_group([r])
        if r == rank:
            ring_group = g
    return SequenceParallel(
        ring_group=ring_group, ulysses_group=sp_group, sequence_group=sp_group
    )


def _scale_heads(draft, *, kv_heads: int = 4, hidden_size: int = 128):
    """Build FlexAttention-friendly heads divisible by both SP=2 and SP=4."""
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
        k: replace(v, intermediate_size=hidden_size)
        for k, v in draft.mlp_configs.items()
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


def _scenario_spec(scenario: str, *, world_size: int):
    """Return (draft, full_batch_cpu, needs_teacher, objective_kwargs, check_eval)."""
    torch.manual_seed(100)
    objective_kwargs: dict = {
        "options": {"num_anchors": 8},
        "anchor_sampling": "host",
        "anchor_seed": 123,
    }
    check_eval = False
    needs_teacher = False
    extra: dict = {}

    if scenario == "dflash":
        draft = _scale_heads(dflash_config(), kv_heads=4)
        seq_len = 131  # intentionally not divisible by 4
        loss_mask = torch.ones(1, seq_len, dtype=torch.float32)
        loss_mask[:, :8] = 0.0
    elif scenario == "dflash_device_anchors":
        draft = _scale_heads(dflash_config(), kv_heads=4)
        seq_len = 128
        loss_mask = torch.ones(1, seq_len, dtype=torch.float32)
        loss_mask[:, :8] = 0.0
        objective_kwargs = {
            "options": {"num_anchors": 7},  # not divisible by 2 or 4
            "anchor_sampling": "device",
        }
    elif scenario == "dflash_lk_lambda":
        draft = _scale_heads(dflash_config(), kv_heads=4)
        seq_len = 128
        loss_mask = torch.ones(1, seq_len, dtype=torch.float32)
        loss_mask[:, :8] = 0.0
        objective_kwargs["loss"] = {"terms": {"token": {"kind": "lk_lambda"}}}
    elif scenario == "dflash2_dmtp":
        base = _scale_heads(dmtp_config(), kv_heads=4)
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
                block=AnchoredBlockSpec(block_size=4, shift_label=False),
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
    elif scenario == "dspark_sft_tail":
        draft = _scale_heads(
            dspark_config(kind="vanilla", confidence=True, with_markov=True), kv_heads=4
        )
        seq_len = 128
        # SFT prompt+response pattern: first 96 tokens have loss_mask=0.
        loss_mask = torch.zeros(1, seq_len, dtype=torch.float32)
        loss_mask[:, 96:] = 1.0
        extra = {
            "target_last_hidden_states": torch.randn(1, seq_len, draft.hidden_size)
        }
        needs_teacher = True
        check_eval = True
    elif scenario == "dspark_single_anchor_eval":
        draft = _scale_heads(
            dspark_config(kind="vanilla", confidence=True, with_markov=True), kv_heads=4
        )
        seq_len = 64
        # Only 1 valid anchor in the entire sequence -> (world_size - 1) empty ranks!
        loss_mask = torch.zeros(1, seq_len, dtype=torch.float32)
        loss_mask[:, 10:15] = 1.0
        extra = {
            "target_last_hidden_states": torch.randn(1, seq_len, draft.hidden_size)
        }
        objective_kwargs["options"] = {"num_anchors": 1}
        needs_teacher = True
        check_eval = True
    elif scenario == "domino":
        draft = _scale_heads(domino_config(), kv_heads=4)
        seq_len = 128
        loss_mask = torch.ones(1, seq_len, dtype=torch.float32)
        loss_mask[:, :6] = 0.0
    elif scenario == "dspark_kv_repeat":
        # kv_heads < world_size exercises KV head repeat + reduce_scatter_tensor.
        kv_heads = 1 if world_size == 2 else 2
        draft = _scale_heads(
            dspark_config(kind="vanilla", confidence=True, with_markov=True),
            kv_heads=kv_heads,
        )
        seq_len = 128
        loss_mask = torch.ones(1, seq_len, dtype=torch.float32)
        loss_mask[:, :8] = 0.0
        extra = {
            "target_last_hidden_states": torch.randn(1, seq_len, draft.hidden_size)
        }
        needs_teacher = True
        check_eval = True
    elif scenario == "dflash_mla":
        base = _scale_heads(dflash_config(), kv_heads=4)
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
            base, attention_configs={k: mla for k in base.attention_configs}
        )
        seq_len = 128
        loss_mask = torch.ones(1, seq_len, dtype=torch.float32)
        loss_mask[:, :8] = 0.0
    elif scenario == "dflash_moe_balancer":
        base = _scale_heads(dflash_config(), kv_heads=4)
        moe = moe_spec(experts=expert_spec(64), router=router_spec(expert_bias=True))
        draft = replace(base, mlp_configs={k: moe for k in base.mlp_configs})
        seq_len = 128
        loss_mask = torch.ones(1, seq_len, dtype=torch.float32)
        loss_mask[:, :8] = 0.0
        objective_kwargs["options"] = {
            "num_anchors": 8,
            "bias_update_rate": 0.01,
        }
    elif scenario == "dflash_moe_aux_loss":
        base = _scale_heads(dflash_config(), kv_heads=4)
        moe = moe_spec(experts=expert_spec(64), router=router_spec(expert_bias=True))
        draft = replace(base, mlp_configs={k: moe for k in base.mlp_configs})
        seq_len = 128
        loss_mask = torch.zeros(1, seq_len, dtype=torch.float32)
        loss_mask[:, 96:] = 1.0
        objective_kwargs["options"] = {
            "num_anchors": 5,  # uneven across ranks
            "bias_update_rate": 0.01,
        }
        objective_kwargs["loss"] = {
            "terms": {"moe_balance": {"coefficient": 0.1}},
        }
        check_eval = True
    elif scenario == "dspark_moe_aux_loss":
        base = _scale_heads(
            dspark_config(kind="vanilla", confidence=True, with_markov=True), kv_heads=4
        )
        moe = moe_spec(experts=expert_spec(64), router=router_spec(expert_bias=True))
        draft = replace(base, mlp_configs={k: moe for k in base.mlp_configs})
        seq_len = 64
        # 1 valid anchor -> (world_size - 1) empty ranks under global_microbatch + aux loss.
        loss_mask = torch.zeros(1, seq_len, dtype=torch.float32)
        loss_mask[:, 10:15] = 1.0
        extra = {
            "target_last_hidden_states": torch.randn(1, seq_len, draft.hidden_size)
        }
        objective_kwargs["options"] = {
            "num_anchors": 1,
            "bias_update_rate": 0.01,
        }
        objective_kwargs["loss"] = {
            "terms": {"moe_balance": {"coefficient": 0.1}},
        }
        needs_teacher = True
        check_eval = True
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
    return draft, batch, needs_teacher, objective_kwargs, check_eval


def _pool_ratio(pair, group):
    num, den = pair[0].detach().clone(), pair[1].detach().clone()
    dist.all_reduce(num, op=dist.ReduceOp.SUM, group=group)
    dist.all_reduce(den, op=dist.ReduceOp.SUM, group=group)
    return num, den


def _parity_worker(
    rank: int,
    world_size: int,
    port: int,
    scenarios: tuple[str, ...],
    use_cuda: bool,
):
    topology = None
    try:
        if use_cuda:
            topology = _init_cuda_rank(rank, world_size, port, ulysses=world_size)
            device = torch.device(f"cuda:{topology.local_rank}")
            sp = sequence_parallel_groups(topology)
            local_backend_cls = FlexAttentionBackend
            ref_backend_name = "flex_attention"
        else:
            sp = _init_gloo_sp(rank, world_size, port)
            device = torch.device("cpu")
            local_backend_cls = EagerAttentionBackend
            ref_backend_name = "eager"

        for scenario in scenarios:
            draft, full_batch_cpu, needs_teacher, obj_kwargs, check_eval = (
                _scenario_spec(scenario, world_size=world_size)
            )
            torch.manual_seed(7)
            if use_cuda:
                torch.cuda.manual_seed_all(7)

            ref_model = build_draft_model(
                draft,
                backend=local_backend_cls(),
                device=device,
                dtype=torch.float32,
            ).train()
            usp_backend = USPAttentionBackend(
                sequence_parallel=sp,
                local_backend=local_backend_cls(),
            )
            usp_model = build_draft_model(
                draft,
                backend=usp_backend,
                device=device,
                dtype=torch.float32,
            ).train()
            usp_model.load_state_dict(ref_model.state_dict())

            # Skew lm_head rows asymmetrically so per-token acceptance varies across
            # sequence positions (making lk_lambda sensitive to rank-local vs global stats).
            if scenario == "dflash_lk_lambda":
                with torch.no_grad():
                    ref_model.lm_head.weight.mul_(3.0)
                    usp_model.lm_head.weight.copy_(ref_model.lm_head.weight)

            teacher_head = None
            if needs_teacher:
                torch.manual_seed(99)
                teacher_head = torch.nn.Linear(
                    draft.hidden_size, draft.vocab_size, bias=False, device=device
                )

            ref_runtime = build_objective_model(
                ref_model,
                target_head=teacher_head,
                attention_backend=ref_backend_name,
                **obj_kwargs,
            )
            usp_runtime = build_objective_model(
                usp_model,
                target_head=teacher_head,
                attention_backend="usp",
                sequence_parallel=sp,
                **obj_kwargs,
            )

            # 1. Reference full-sequence forward + backward
            if obj_kwargs["anchor_sampling"] == "host":
                ref_host = ref_runtime.host_inputs(
                    full_batch_cpu, sample_ids=["sample-0"], epoch=0
                )
            else:
                ref_host = {}
            ref_batch = {
                k: v.to(device) for k, v in {**full_batch_cpu, **ref_host}.items()
            }
            if obj_kwargs["anchor_sampling"] == "device":
                torch.manual_seed(999)
                if use_cuda:
                    torch.cuda.manual_seed_all(999)
            ref_res = ref_runtime(
                ref_batch, step=0, total_steps=10, collect_detailed_metrics=True
            )
            ref_loss = ref_res.loss
            ref_loss.backward()

            # 2. Ulysses SP forward + backward on rank's non-overlapping shard
            local_cpu = shard_sequence(
                full_batch_cpu, rank=sp.rank, size=sp.size, overlap=0
            )
            if obj_kwargs["anchor_sampling"] == "host":
                usp_host = usp_runtime.host_inputs(
                    local_cpu, sample_ids=["sample-0"], epoch=0
                )
            else:
                usp_host = {}
            usp_batch = {k: v.to(device) for k, v in {**local_cpu, **usp_host}.items()}
            if obj_kwargs["anchor_sampling"] == "device":
                # Rank 0 draws the same global anchors as reference and broadcasts them;
                # non-zero ranks use a different seed to prove broadcast_anchors wins.
                seed = 999 if sp.rank == 0 else 1000 + sp.rank
                torch.manual_seed(seed)
                if use_cuda:
                    torch.cuda.manual_seed_all(seed)
            usp_res = usp_runtime(
                usp_batch, step=0, total_steps=10, collect_detailed_metrics=True
            )

            # Pool loss exactly as DataParallelRunner does across SP ranks
            if usp_res.terms:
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

            tol = 2e-4 if use_cuda else 1e-5
            torch.testing.assert_close(
                global_loss,
                ref_loss.detach(),
                atol=tol,
                rtol=tol,
                msg=f"[{scenario}] rank {rank} loss mismatch",
            )

            # Every trainable parameter gradient summed across SP ranks matches reference.
            grad_tol = 5e-4 if use_cuda else 1e-5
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
                    atol=grad_tol,
                    rtol=grad_tol,
                    msg=f"[{scenario}] rank {rank} grad mismatch on {name}",
                )

            # Verify walk_accepted_length, objective/lk_kl_weight, and moe_balance match reference.
            for key, ref_pair in ref_res.ratios.items():
                if key.endswith("walk_accepted_length") or key in (
                    "objective/lk_kl_weight",
                    "moe_balance",
                ):
                    self_num, self_den = _pool_ratio(
                        usp_res.ratios[key], sp.sequence_group
                    )
                    torch.testing.assert_close(
                        self_num,
                        ref_pair[0].detach(),
                        atol=1e-4,
                        rtol=1e-4,
                        msg=f"[{scenario}] {key} numerator mismatch",
                    )
                    torch.testing.assert_close(
                        self_den,
                        ref_pair[1].detach(),
                        atol=1e-4,
                        rtol=1e-4,
                        msg=f"[{scenario}] {key} denominator mismatch",
                    )

            # Verify MoE balancer token counts match full-sequence reference.
            if ref_res.statistics:
                for stat_name, ref_stat in ref_res.statistics.items():
                    usp_stat = usp_res.statistics[stat_name].detach().clone()
                    dist.all_reduce(
                        usp_stat, op=dist.ReduceOp.SUM, group=sp.sequence_group
                    )
                    torch.testing.assert_close(
                        usp_stat,
                        ref_stat.detach(),
                        atol=0,
                        rtol=0,
                        msg=f"[{scenario}] statistic {stat_name} mismatch",
                    )

            # Verify no-grad eval loss parity (especially global_microbatch DSpark).
            if check_eval:
                ref_model.eval()
                usp_model.eval()
                with torch.no_grad():
                    ref_eval = ref_runtime(
                        ref_batch, step=0, total_steps=10, collect_detailed_metrics=True
                    )
                    usp_eval = usp_runtime(
                        usp_batch, step=0, total_steps=10, collect_detailed_metrics=True
                    )
                if usp_res.terms:
                    torch.testing.assert_close(
                        usp_eval.loss,
                        ref_eval.loss,
                        atol=tol,
                        rtol=tol,
                        msg=f"[{scenario}] rank {rank} eval local loss mismatch",
                    )
                eval_num, eval_den = _pool_ratio(
                    (usp_eval.numerator, usp_eval.denominator), sp.sequence_group
                )
                torch.testing.assert_close(
                    eval_num / eval_den,
                    ref_eval.loss,
                    atol=tol,
                    rtol=tol,
                    msg=f"[{scenario}] rank {rank} evaluator pooled loss mismatch",
                )
    finally:
        if topology is not None:
            destroy_distributed(topology)
        elif dist.is_initialized():
            dist.destroy_process_group()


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
    torch.manual_seed(0)
    save_file(
        {
            "model.embed_tokens.weight": torch.randn(64, 64),
            "lm_head.weight": torch.randn(64, 64),
        },
        target / "model.safetensors",
    )
    return target


def _make_e2e_dspark_draft():
    base_dspark = dspark_config(kind="vanilla", confidence=True, with_markov=True)
    attn = GQASpec(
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
    return replace(
        base_dspark,
        hidden_size=64,
        vocab_size=64,
        attention_configs={k: attn for k in base_dspark.attention_configs},
        spec_config=replace(
            base_dspark.spec_config,
            target_features=replace(
                base_dspark.spec_config.target_features, hidden_size=64
            ),
        ),
    )


def _write_dspark_offline_dataset(features_dir: Path, draft, num_samples: int = 4):
    features_dir.mkdir(parents=True, exist_ok=True)
    seq_len = 64
    input_width = draft.spec_config.target_features.input_width()
    torch.manual_seed(1234)
    for i in range(num_samples):
        loss_mask = torch.ones(seq_len, dtype=torch.float32)
        loss_mask[:8] = 0.0
        torch.save(
            {
                "input_ids": torch.randint(0, draft.vocab_size, (seq_len,)),
                "loss_mask": loss_mask,
                "hidden_states": torch.randn(seq_len, input_width),
                "target_last_hidden_states": torch.randn(seq_len, draft.hidden_size),
            },
            features_dir / f"sample_{i:04d}.ckpt",
        )


def _fsdp2_trainer_worker(
    rank: int,
    world_size: int,
    port: int,
    work_dir: str,
    ulysses: int,
    accumulation_steps: int,
    max_steps: int,
    tag: str,
    batch_size: int = 1,
):
    topology = _init_cuda_rank(rank, world_size, port, ulysses=ulysses, ring=1)
    try:
        work = Path(work_dir)
        target_dir = work / "target"
        features_dir = work / "features"
        out_dir = work / f"output_{tag}"
        draft = _make_e2e_dspark_draft()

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
                "torch_dtype": "float32",
                "use_liger_kernel": False,
            },
            training={
                "runtime": "fsdp2",
                "attention_backend": "usp" if ulysses > 1 else "flex_attention",
                "sp_ulysses_size": ulysses,
                "sp_ring_size": 1,
                "batch_size": batch_size,
                "accumulation_steps": accumulation_steps,
                "max_steps": max_steps,
                "total_steps": max_steps,
                "log_interval": 1,
                "anchor_sampling": "host",
                "seed": 42,
                "objective_options": {"num_anchors": 8},
            },
            output_dir=str(out_dir),
            # Keep run_id identical across ref and SP so OfflineManifestReader emits
            # the same sample_ids and host_anchor_inputs draws identical anchors.
            run_id="dspark-sp-parity",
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
            (
                step,
                {
                    "loss": float(metrics["loss"]),
                    "grad_norm": float(metrics["grad_norm"]),
                },
            )
        )
        steps = run.run()
        assert (
            steps == max_steps
        ), f"rank {rank} expected {max_steps} steps, got {steps}"
        assert len(logged) == max_steps

        with open(work / f"{tag}_rank_{rank}.json", "w") as fh:
            json.dump(
                {
                    "rank": rank,
                    "sp_size": topology.sp_size,
                    "draft_dp_size": topology.draft_dp_size,
                    "steps": logged,
                },
                fh,
            )
    finally:
        destroy_distributed(topology)


class BlockUlyssesSPCPUParityTest(unittest.TestCase):
    def test_cpu_4rank_ulysses_parity_all_scenarios(self):
        mp.spawn(
            _parity_worker,
            nprocs=4,
            args=(4, get_available_port(), ALL_SCENARIOS, False),
            join=True,
        )


@unittest.skipUnless(
    CUDA and NGPU >= 2,
    "requires at least 2 CUDA devices for 2-GPU Ulysses SP CUDA parity tests",
)
class BlockUlyssesSP2GPUCUDATest(unittest.TestCase):
    def test_2gpu_ulysses_flex_forward_gradient_and_eval_parity(self):
        mp.spawn(
            _parity_worker,
            nprocs=2,
            args=(2, get_available_port(), ALL_SCENARIOS, True),
            join=True,
        )

    def test_2gpu_ulysses_fsdp2_trainer_matches_1gpu_reference(self):
        with tempfile.TemporaryDirectory(prefix="dspark_sp2_vs_1gpu_") as work:
            work_path = Path(work)
            _write_flex_target_directory(work_path)
            _write_dspark_offline_dataset(
                work_path / "features", _make_e2e_dspark_draft(), num_samples=4
            )

            # USP scales accumulation_steps by sp_size=2 in assembly.py so one
            # optimizer step consumes 2 logical samples; match with acc=2 on 1 GPU.
            mp.spawn(
                _fsdp2_trainer_worker,
                nprocs=1,
                args=(1, get_available_port(), work, 1, 2, 2, "ref1", 1),
                join=True,
            )
            mp.spawn(
                _fsdp2_trainer_worker,
                nprocs=2,
                args=(2, get_available_port(), work, 2, 1, 2, "sp2", 1),
                join=True,
            )

            ref = json.loads((work_path / "ref1_rank_0.json").read_text())
            for rank in range(2):
                sp = json.loads((work_path / f"sp2_rank_{rank}.json").read_text())
                self.assertEqual(sp["sp_size"], 2)
                self.assertEqual(sp["draft_dp_size"], 1)
                for (ref_step, ref_m), (sp_step, sp_m) in zip(
                    ref["steps"], sp["steps"]
                ):
                    self.assertEqual(sp_step, ref_step)
                    self.assertTrue(
                        math.isclose(
                            sp_m["loss"], ref_m["loss"], rel_tol=5e-4, abs_tol=5e-4
                        ),
                        f"step {sp_step} rank {rank} loss {sp_m['loss']} != ref {ref_m['loss']}",
                    )
                    self.assertTrue(
                        math.isclose(
                            sp_m["grad_norm"],
                            ref_m["grad_norm"],
                            rel_tol=5e-4,
                            abs_tol=5e-4,
                        ),
                        f"step {sp_step} rank {rank} grad_norm {sp_m['grad_norm']} != ref {ref_m['grad_norm']}",
                    )


@unittest.skipUnless(
    CUDA and NGPU >= 4,
    "requires 4 CUDA devices for 4-GPU DP=2 x Ulysses=2 FSDP2 parity test",
)
class BlockUlyssesSP4GPUCUDATest(unittest.TestCase):
    def test_4gpu_dp2_ulysses2_fsdp2_trainer_matches_1gpu_reference(self):
        with tempfile.TemporaryDirectory(prefix="dspark_dp2_sp2_vs_1gpu_") as work:
            work_path = Path(work)
            _write_flex_target_directory(work_path)
            _write_dspark_offline_dataset(
                work_path / "features", _make_e2e_dspark_draft(), num_samples=8
            )

            # DP=2 x SP=2 (batch_size=1, acc=1 -> effective acc=2) processes 2
            # samples per global microbatch across 2 microbatches (4/step).
            mp.spawn(
                _fsdp2_trainer_worker,
                nprocs=1,
                args=(1, get_available_port(), work, 1, 2, 2, "ref1_bs2_acc2", 2),
                join=True,
            )
            mp.spawn(
                _fsdp2_trainer_worker,
                nprocs=4,
                args=(4, get_available_port(), work, 2, 1, 2, "dp2_sp2", 1),
                join=True,
            )

            ref = json.loads((work_path / "ref1_bs2_acc2_rank_0.json").read_text())
            for rank in range(4):
                sp = json.loads((work_path / f"dp2_sp2_rank_{rank}.json").read_text())
                self.assertEqual(sp["sp_size"], 2)
                self.assertEqual(sp["draft_dp_size"], 2)
                for (ref_step, ref_m), (sp_step, sp_m) in zip(
                    ref["steps"], sp["steps"]
                ):
                    self.assertEqual(sp_step, ref_step)
                    self.assertTrue(
                        math.isclose(
                            sp_m["loss"], ref_m["loss"], rel_tol=5e-4, abs_tol=5e-4
                        ),
                        f"step {sp_step} rank {rank} loss {sp_m['loss']} != ref {ref_m['loss']}",
                    )
                    self.assertTrue(
                        math.isclose(
                            sp_m["grad_norm"],
                            ref_m["grad_norm"],
                            rel_tol=5e-4,
                            abs_tol=5e-4,
                        ),
                        f"step {sp_step} rank {rank} grad_norm {sp_m['grad_norm']} != ref {ref_m['grad_norm']}",
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
