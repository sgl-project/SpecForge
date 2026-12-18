"""Sequence shards preserve teacher lookahead and global positions."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from specforge.application.composition import resolve_run
from specforge.training.canonical_data import (
    build_streaming_transform,
    collate,
    normalize_sample,
    shard_sequence,
)
from tests.test_modeling.test_canonical_eagle3 import model_config
from tests.test_runtime.test_canonical_training import run_config, target_directory


def _cpu_cached_ring_attention(query, keys, values, ring_group, scale):
    import torch.distributed as dist

    assert dist.get_world_size(ring_group) == 1
    _, seq_len, q_heads, _ = query.shape
    kv_heads = keys[0].shape[2]
    groups = q_heads // kv_heads
    all_k = torch.cat(keys, dim=1).repeat_interleave(groups, dim=2)
    all_v = torch.cat(values, dim=1).repeat_interleave(groups, dim=2)
    depth = len(keys)
    q_idx = torch.arange(seq_len, device=query.device)
    k_idx = torch.arange(depth * seq_len, device=query.device)
    anchor = k_idx % seq_len
    visible = ((k_idx < seq_len) & (anchor[None] <= q_idx[:, None])) | (
        anchor[None] == q_idx[:, None]
    )
    scores = torch.einsum("bqhd,bkhd->bhqk", query, all_k) * scale
    scores = scores.masked_fill(~visible[None, None], float("-inf"))
    return torch.einsum("bhqk,bkhd->bqhd", scores.softmax(dim=-1), all_v)


def _build_tiny_usp_draft(family: str):
    from dataclasses import replace

    from specforge.config.draft.architecture.block import AnchoredBlockSpec
    from specforge.config.draft.architecture.mtp_conditioning import MTPConditioningSpec
    from specforge.config.draft.attention import GQASpec
    from specforge.config.draft.conv import GroupedCausalConvSpec
    from specforge.config.draft.layer import LayerSpec
    from tests.test_config.draft_fixtures import draft_config as dflash_config
    from tests.test_modeling.test_canonical_dmtp import model_config as dmtp_config
    from tests.test_modeling.test_canonical_domino import model_config as domino_config
    from tests.test_modeling.test_canonical_dspark import model_config as dspark_config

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
        is_causal=(family == "eagle3"),
        sliding_window=None,
        rope_parameters=None,
        qk_norm_config=None,
    )
    if family == "dflash":
        base = dflash_config()
    elif family == "dflash2":
        base = dmtp_config()
    elif family == "domino":
        base = domino_config()
    elif family == "dspark":
        base = dspark_config(kind="vanilla", confidence=True, with_markov=True)
    elif family == "eagle3":
        base = model_config(
            normalize=True, norm_output=True, bound=True, target_width=64
        )
    else:
        raise ValueError(f"unexpected family: {family}")

    mlp_configs = {
        k: replace(v, intermediate_size=64) for k, v in base.mlp_configs.items()
    }
    target_features = replace(base.spec_config.target_features, hidden_size=64)
    spec_cfg = replace(base.spec_config, target_features=target_features)
    extra_draft_kw = {}
    if family == "eagle3":
        extra_draft_kw["draft_vocab_size"] = 64
        extra_draft_kw["target_bindings"] = ("embed_tokens",)
    if family == "dflash2":
        spec_cfg = replace(
            spec_cfg,
            block=AnchoredBlockSpec(block_size=4, shift_label=False),
            mtp=MTPConditioningSpec(
                hidden_size=64,
                conditioning="residual_lowrank",
                residual_rank=8,
                residual_eps=1e-6,
                drop_anchor=False,
            ),
            selector_rank=8,
            selector_top_k=8,
        )
        extra_draft_kw = {
            "conv_configs": {
                "conv": GroupedCausalConvSpec(kernel_size=2, group_size=16)
            },
            "layer_configs": {
                "full_dense": LayerSpec(
                    attention="full", mlp="dense", sublayer_conv="conv"
                )
            },
        }

    return replace(
        base,
        hidden_size=64,
        vocab_size=64,
        attention_configs={k: attn for k in base.attention_configs},
        mlp_configs=mlp_configs,
        spec_config=spec_cfg,
        **extra_draft_kw,
    )


def _online_usp_consumer_worker(
    rank: int,
    world_size: int,
    port: int,
    work_dir: str,
    ulysses: int,
    accumulation_steps: int,
    tag: str,
) -> None:
    import json
    import os
    from unittest import mock

    import torch.distributed as dist

    from specforge.config import Config
    from specforge.config.draft.codec import encode_config
    from specforge.distributed import destroy_distributed, init_distributed
    from specforge.runtime.control_plane.metadata_store import SQLiteMetadataStore
    from specforge.runtime.data_plane.disaggregated import SharedDirFeatureStore
    from specforge.runtime.data_plane.streaming_ref_channel import StreamingRefChannel
    from specforge.training.assembly import build_training_run

    base_env = {
        "SPECFORGE_DEVICE": "cpu",
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(port),
        "RANK": str(rank),
        "LOCAL_RANK": str(rank),
        "WORLD_SIZE": str(world_size),
    }
    work = Path(work_dir)
    all_metrics = {}

    with mock.patch.dict(os.environ, base_env, clear=False):
        topology = init_distributed(
            timeout=10,
            tp_size=1,
            sp_ulysses_size=ulysses,
            sp_ring_size=1,
        )
        from specforge.modeling.draft.layers.attention.backends.usp_kernels import (
            _RING_BACKENDS,
            register_usp_ring_backend,
        )

        register_usp_ring_backend("cpu", _cpu_cached_ring_attention)
        try:
            for family in ("dflash", "dflash2", "domino", "dspark", "eagle3"):
                attempt_dir = work / f"attempt_{tag}_{family}"
                channel_path = str(attempt_dir / "refs.jsonl")
                store_root = str(attempt_dir / "shared_store")
                draft = _build_tiny_usp_draft(family)
                training_payload = {
                    "role": "consumer",
                    "runtime": "fsdp2",
                    "fsdp_sharding": "NO_SHARD",
                    "attention_backend": "usp" if ulysses > 1 else "eager",
                    "sp_ulysses_size": ulysses,
                    "sp_ring_size": 1,
                    "batch_size": 1,
                    "accumulation_steps": accumulation_steps,
                    "max_steps": 1,
                    "total_steps": 1,
                    "log_interval": 1,
                    "seed": 42,
                    "objective_options": (
                        {"ttt_length": 3} if family == "eagle3" else {"num_anchors": 4}
                    ),
                }
                if family != "eagle3":
                    training_payload["anchor_sampling"] = "host"

                cfg = Config.model_validate(
                    {
                        "model": {
                            "target_model_path": str(work / "target"),
                            "target_backend": "sglang",
                            "torch_dtype": "float32",
                            "use_liger_kernel": False,
                        },
                        "draft": encode_config(draft),
                        "data": {
                            "train_data_path": str(work / "prompts.jsonl"),
                            "max_length": 32,
                            "dataloader_num_workers": 0,
                        },
                        "training": training_payload,
                        "run_id": f"online-{family}-sp-parity",
                        "output_dir": str(attempt_dir / "out"),
                        "deployment": {
                            "mode": "disaggregated",
                            "trainer": {"nnodes": 1, "nproc_per_node": world_size},
                            "disaggregated": {
                                "control_dir": str(attempt_dir / "control"),
                                "consumer_state_dir": str(attempt_dir / "state"),
                                "backend": "mooncake",
                                "server_urls": ["http://127.0.0.1:30000"],
                                "mooncake_metadata_server": "http://127.0.0.1:35880/metadata",
                                "mooncake_master_server_addr": "127.0.0.1:35551",
                                "async_ack": False,
                            },
                        },
                    }
                )
                resolved = resolve_run(cfg)
                streaming = resolved.algorithm.providers.server_streaming_for("text")

                if rank == 0:
                    attempt_dir.mkdir(parents=True, exist_ok=True)
                    seed_store = SharedDirFeatureStore(
                        store_root,
                        store_id=f"online-usp-{family}",
                        retain_on_release=False,
                    )
                    torch.manual_seed(2026)
                    tf = draft.spec_config.target_features
                    input_width = (
                        tf.input_width if family == "eagle3" else tf.input_width()
                    )
                    refs = []
                    for idx in range(2):
                        loss_mask = torch.ones(1, 32, dtype=torch.float32)
                        loss_mask[:, :4] = 0.0
                        raw = {
                            "input_ids": torch.randint(0, draft.vocab_size, (1, 32)),
                            "loss_mask": loss_mask,
                            "hidden_states": torch.randn(1, 32, input_width),
                        }
                        if streaming.target_representation == "hidden_state":
                            raw["target_last_hidden_states"] = torch.randn(
                                1, 32, draft.hidden_size
                            )
                        if family == "dflash2":
                            raw["mtp_hidden_states"] = torch.randn(
                                1, 32, draft.hidden_size
                            )
                        refs.append(
                            seed_store.put(
                                raw,
                                sample_id=f"s{idx}",
                                metadata={
                                    "strategy": resolved.algorithm.name,
                                    "schema_version": "1",
                                    "target_repr": streaming.target_representation,
                                },
                            )
                        )
                    producer_channel = StreamingRefChannel(channel_path)
                    producer_channel.publish_batch(refs)
                    producer_channel.close()

                if world_size > 1:
                    dist.barrier()

                torch.manual_seed(0)
                consumer_store = SharedDirFeatureStore(
                    store_root,
                    store_id=f"online-usp-{family}",
                    retain_on_release=True,
                )
                consumer_store.close = lambda: None
                logged = []
                with (
                    mock.patch.dict(
                        os.environ, {"DISAGG_REF_CHANNEL": channel_path}, clear=False
                    ),
                    mock.patch(
                        "specforge.training.disaggregated._mooncake_store",
                        return_value=consumer_store,
                    ),
                ):
                    run = build_training_run(
                        resolved.config,
                        algorithm=resolved.algorithm,
                        topology=topology,
                    )
                    run.trainer._controller.logger = (
                        lambda metrics, step, sink=logged: sink.append(
                            {
                                "step": step,
                                "loss": float(metrics["loss"]),
                                "grad_norm": float(metrics["grad_norm"]),
                            }
                        )
                    )
                    steps = run.run()

                assert steps == 1, f"[{family}] expected 1 step, got {steps}"
                assert len(logged) == 1
                if rank == 0:
                    observer = StreamingRefChannel(channel_path)
                    assert observer.consumer_stopped()
                    assert observer.consumer_failure() is None
                    ledger = SQLiteMetadataStore(
                        str(attempt_dir / "state" / "consumer.sqlite")
                    )
                    try:
                        committed = ledger.committed_count()
                    finally:
                        ledger.close()
                    assert (
                        committed == 2
                    ), f"[{family}] expected 2 committed refs, got {committed}"
                    remaining_ckpts = list(Path(store_root).glob("*.ckpt"))
                    assert (
                        not remaining_ckpts
                    ), f"[{family}] uncleaned feature files: {remaining_ckpts}"
                    all_metrics[family] = logged[0]

                if world_size > 1:
                    dist.barrier()

            if rank == 0:
                (work / f"{tag}_metrics.json").write_text(
                    json.dumps(all_metrics), encoding="utf-8"
                )
        finally:
            _RING_BACKENDS.pop("cpu", None)
            destroy_distributed(topology)


class SequenceParallelTest(unittest.TestCase):
    def test_lookahead_and_collation(self):
        sample = {
            "input_ids": torch.arange(7)[None],
            "attention_mask": torch.ones(1, 7, dtype=torch.bool),
            "loss_mask": torch.ones(1, 7),
        }
        left = shard_sequence(sample, rank=0, size=2, overlap=2)
        right = shard_sequence(sample, rank=1, size=2, overlap=2)
        self.assertEqual(left["input_ids"].tolist(), [[0, 1, 2, 3, 4, 5]])
        self.assertEqual(right["input_ids"].tolist(), [[4, 5, 6, 0, 0, 0]])
        self.assertEqual(right["position_ids"].tolist(), [[4, 5, 6, 7, 8, 9]])
        result = collate([left, right], keys=("input_ids", "loss_mask"))
        self.assertEqual(result["position_ids"].shape, (2, 6))
        self.assertEqual(result["attention_mask"][1].sum(), 3)

    def test_saved_positions_mask_and_unpadded_loss_scale(self):
        keys = ("input_ids", "loss_mask")
        raw = {
            "input_ids": torch.arange(9),
            "loss_mask": torch.ones(9),
            "attention_mask": torch.tensor([1] * 7 + [0, 0]),
            "position_ids": torch.arange(9) + 17,
        }
        sample = normalize_sample(raw, keys=keys, max_len=9)
        right = shard_sequence(sample, rank=1, size=2, overlap=3)
        batch = collate([right], keys=keys)
        self.assertEqual(batch["position_ids"][0, :4].tolist(), [22, 23, 24, 25])
        self.assertEqual(batch["attention_mask"].sum(), 2)
        # The eager EAGLE objective divides each depth by the capture width.
        # Rank averaging must recover that width, including when 9 % 2 != 0.
        self.assertEqual(batch["shard_loss_denominator"].item(), 4.5)

    def test_mixed_saved_and_implicit_positions(self):
        keys = ("input_ids", "loss_mask")
        plain = normalize_sample(
            {"input_ids": torch.arange(4), "loss_mask": torch.ones(4)},
            keys=keys,
            max_len=4,
        )
        custom = {**plain, "position_ids": torch.tensor([[13, 14, 15, 16]])}
        for features in ([plain, custom], [custom, plain]):
            positions = collate(features, keys=keys)["position_ids"]
            self.assertEqual(positions[0, 0].item(), 0 if features[0] is plain else 13)
            self.assertEqual(positions[1, 0].item(), 0 if features[1] is plain else 13)

    def test_multi_axis_positions_are_sharded_on_sequence_axis(self):
        keys = ("input_ids", "loss_mask")
        raw = {"input_ids": torch.arange(7), "loss_mask": torch.ones(7)}
        positions = torch.arange(21).reshape(3, 1, 7)
        for saved in (positions, positions.squeeze(1)):
            sample = normalize_sample(
                {**raw, "position_ids": saved},
                keys=keys,
                max_len=6,
            )
            right = shard_sequence(sample, rank=1, size=2, overlap=2)
            batch = collate([right], keys=keys)
            torch.testing.assert_close(
                batch["position_ids"][..., :3], positions[..., 3:6]
            )
            plain = normalize_sample(raw, keys=keys, max_len=4)
            combined = collate([plain, sample], keys=keys)["position_ids"]
            self.assertEqual(combined.shape, (3, 2, 6))
            torch.testing.assert_close(combined[:, 1:2], positions[..., :6])
            torch.testing.assert_close(
                combined[:, 0, :4], torch.arange(4).expand(3, -1)
            )

    def test_usp_rejects_internal_attention_gaps(self):
        sample = {
            "input_ids": torch.arange(4)[None],
            "loss_mask": torch.ones(1, 4),
            "attention_mask": torch.tensor([[1, 0, 1, 1]]),
        }
        with self.assertRaisesRegex(ValueError, "right-padding"):
            shard_sequence(sample, rank=0, size=2, overlap=3)

    def test_legacy_manually_sharded_batch_uses_owned_width(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        from specforge.algorithms.objectives.protocols.eagle3 import Eagle3Objective

        model = Mock()
        model.fusion.side_effect = lambda value: value
        model.new_rollout.return_value.step.side_effect = (
            lambda tokens, hidden, *_: hidden
        )
        runtime = SimpleNamespace(
            attention_backend="usp",
            sequence_parallel=None,
            draft_model=model,
            predictions=lambda *_, **kwargs: kwargs,
        )
        batch = {
            "input_ids": torch.arange(5)[None],
            "loss_mask": torch.ones(1, 5),
            "hidden_states": torch.zeros(1, 5, 8),
        }
        first_depth = next(Eagle3Objective(ttt_length=2).rollout(runtime, batch))
        self.assertEqual(first_depth["denominator"].item(), 3)

    def test_explicit_metadata_keys_are_normalized_once(self):
        raw = {
            "input_ids": torch.arange(7),
            "loss_mask": torch.ones(7),
            "attention_mask": torch.ones(7),
            "position_ids": torch.arange(7) + 20,
            "lengths": torch.tensor([7]),
        }
        keys = tuple(raw)
        sample = normalize_sample(raw, keys=keys, max_len=5)
        batch = collate([sample], keys=keys)
        self.assertEqual(batch["position_ids"].tolist(), [[20, 21, 22, 23, 24]])
        self.assertEqual(batch["lengths"].tolist(), [5])
        self.assertEqual(batch["attention_mask"].shape, (1, 5))

    def test_direct_sharding_builds_missing_attention_mask(self):
        sample = {"input_ids": torch.arange(7)[None], "loss_mask": torch.ones(1, 7)}
        right = shard_sequence(sample, rank=1, size=2, overlap=2)
        self.assertEqual(right["attention_mask"].tolist(), [[1, 1, 1, 0, 0, 0]])

    def test_cached_offline_backends_validate_saved_padding(self):
        raw = {
            "input_ids": torch.arange(5),
            "loss_mask": torch.ones(5),
            "hidden_states": torch.zeros(5, 144),
            "target_last_hidden_states": torch.zeros(5, 32),
            "attention_mask": torch.tensor([0, 1, 1, 1, 0]),
        }
        with TemporaryDirectory() as temp:
            target = target_directory(Path(temp))
            for backend in ("fa", "flex_attention", "flex_flash", "eager", "sdpa"):
                cfg = run_config(
                    target, model_config(), training={"attention_backend": backend}
                )
                provider = resolve_run(cfg).algorithm.providers.offline_for("text")
                normalizer = provider.build_normalizer(5)
                if backend in ("fa", "flex_attention", "flex_flash"):
                    with self.assertRaisesRegex(ValueError, "right-padding"):
                        normalizer(raw)
                else:
                    self.assertTrue(
                        torch.equal(
                            normalizer(raw)["attention_mask"][0], raw["attention_mask"]
                        )
                    )

    def test_streaming_transform_shards_each_captured_sample(self):
        from types import SimpleNamespace

        from specforge.config import Config
        from specforge.distributed import Topology
        from specforge.runtime.data_plane.feature_dataloader import FeatureDataLoader
        from specforge.runtime.data_plane.mooncake_store import MooncakeFeatureStore
        from tests.test_runtime.test_mooncake_store import _FakeMooncakeStore

        raw = {
            "input_ids": torch.arange(8),
            "loss_mask": torch.ones(8),
            "hidden_states": torch.arange(32, dtype=torch.float32).reshape(8, 4),
            "target_last_hidden_states": torch.arange(32, dtype=torch.float32).reshape(
                8, 4
            ),
        }
        # Generic lookahead overlap=1 (e.g. causal sequence objective)
        lookahead_transform = build_streaming_transform(
            SimpleNamespace(
                training=SimpleNamespace(attention_backend="usp"),
                data=SimpleNamespace(max_length=8),
            ),
            SimpleNamespace(sp_size=2, sp_rank=1),
            keys=(
                "input_ids",
                "loss_mask",
                "hidden_states",
                "target_last_hidden_states",
            ),
            overlap=1,
        )
        lookahead_shard = lookahead_transform(raw)
        self.assertEqual(lookahead_shard["input_ids"].tolist(), [[4, 5, 6, 7, 0]])
        self.assertEqual(lookahead_shard["attention_mask"].tolist(), [[1, 1, 1, 1, 0]])
        self.assertEqual(lookahead_shard["position_ids"].tolist(), [[4, 5, 6, 7, 8]])

        # Real resolved DSpark online provider uses overlap=0 and shards on CPU
        # over a pinned MooncakeFeatureStore before device placement.
        resolved = resolve_run(
            Config.model_validate(
                {
                    "draft": "specforge/config/draft/presets/qwen3-8b-dspark.yaml",
                    "model": {"target_model_path": "target"},
                    "data": {"train_data_path": "prompts.jsonl", "max_length": 8},
                    "training": {
                        "max_steps": 2,
                        "batch_size": 1,
                        "accumulation_steps": 1,
                        "attention_backend": "usp",
                        "sp_ulysses_size": 2,
                        "sp_ring_size": 1,
                    },
                    "deployment": {
                        "mode": "disaggregated",
                        "trainer": {"nnodes": 1, "nproc_per_node": 2},
                        "disaggregated": {
                            "control_dir": "outputs/test/control",
                            "backend": "mooncake",
                            "server_urls": ["http://capture:30000"],
                        },
                    },
                }
            )
        )
        provider = resolved.algorithm.providers.server_streaming_for("text")
        topology = Topology(
            rank=1,
            world_size=2,
            local_rank=1,
            tp_size=1,
            sp_ulysses_size=2,
            sp_ring_size=1,
        )
        dspark_transform = provider.create_sample_transform(resolved.config, topology)
        self.assertIsNotNone(dspark_transform)

        non_usp_cfg = resolved.config.model_copy(
            update={
                "training": resolved.config.training.model_copy(
                    update={"attention_backend": "flex_attention", "sp_ulysses_size": 1}
                )
            }
        )
        self.assertIsNone(provider.create_sample_transform(non_usp_cfg, Topology()))

        fake_mc = _FakeMooncakeStore()
        store = MooncakeFeatureStore(
            store=fake_mc,
            store_id="online-usp",
            receive_buffers="pinned",
            retain_on_release=True,
        )
        ref = store.put(
            raw,
            sample_id="s0",
            metadata={
                "strategy": resolved.algorithm.name,
                "schema_version": "1",
                "target_repr": "hidden_state",
            },
        )
        loader = FeatureDataLoader(
            store,
            refs=[ref],
            device="cpu",
            batch_size=1,
            collate_fn=provider.build_collator(),
            per_sample_transform=dspark_transform,
            strategy=resolved.algorithm.name,
            num_workers=0,
        )
        try:
            batch = next(iter(loader))
            self.assertEqual(batch.tensors["hidden_states"].device.type, "cpu")
            self.assertEqual(tuple(batch.tensors["hidden_states"].shape), (1, 4, 4))
            self.assertEqual(batch.tensors["input_ids"].tolist(), [[4, 5, 6, 7]])
            self.assertEqual(batch.tensors["position_ids"].tolist(), [[4, 5, 6, 7]])
            self.assertAlmostEqual(
                float(batch.tensors["shard_loss_denominator"].item()), 4.0
            )
        finally:
            loader.close()
            store.close()

    def test_canonical_eagle_accepts_usp(self):
        with TemporaryDirectory() as temp:
            target = target_directory(Path(temp))
            cfg = run_config(
                target,
                model_config(),
                training={
                    "attention_backend": "usp",
                    "sp_ulysses_size": 2,
                    "objective_options": {"ttt_length": 3},
                },
            )
            run = resolve_run(cfg)
            self.assertEqual(run.config.training.sp_ulysses_size, 2)
            fsdp2_cfg = run_config(
                target,
                model_config(),
                training={
                    "runtime": "fsdp2",
                    "attention_backend": "usp",
                    "sp_ulysses_size": 2,
                    "objective_options": {"ttt_length": 3},
                },
            )
            fsdp2_run = resolve_run(fsdp2_cfg)
            self.assertEqual(fsdp2_run.config.training.runtime, "fsdp2")
            self.assertEqual(fsdp2_run.config.training.attention_backend, "usp")
            # chain weights are normalized inside each shard
            cfg.training.weighting = {"kind": "dpace"}
            with self.assertRaisesRegex(ValueError, "D-PACE weighting"):
                resolve_run(cfg)

    def test_online_usp_2rank_consumer_fit_matches_1rank_reference(self):
        import json

        import torch.multiprocessing as mp
        from safetensors.torch import save_file
        from transformers import Qwen3Config

        from tests.utils import get_available_port

        with TemporaryDirectory() as temp:
            work = Path(temp)
            target = work / "target"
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

            mp.spawn(
                _online_usp_consumer_worker,
                nprocs=1,
                args=(1, get_available_port(), str(work), 1, 2, "ref1"),
                join=True,
            )
            mp.spawn(
                _online_usp_consumer_worker,
                nprocs=2,
                args=(2, get_available_port(), str(work), 2, 1, "usp2"),
                join=True,
            )

            ref_metrics = json.loads((work / "ref1_metrics.json").read_text())
            usp_metrics = json.loads((work / "usp2_metrics.json").read_text())
            for family in ("dflash", "dflash2", "domino", "dspark", "eagle3"):
                with self.subTest(family=family):
                    self.assertAlmostEqual(
                        usp_metrics[family]["loss"],
                        ref_metrics[family]["loss"],
                        places=5,
                    )
                    self.assertAlmostEqual(
                        usp_metrics[family]["grad_norm"],
                        ref_metrics[family]["grad_norm"],
                        places=4,
                    )


if __name__ == "__main__":
    unittest.main()
