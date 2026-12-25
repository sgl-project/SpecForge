# coding=utf-8
"""Online consumer SP layout, sample-transform provider hook, and streaming wiring."""

from __future__ import annotations

import os
import socket
import tempfile
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

import torch

from specforge.algorithms.common.providers import (
    ServerCaptureLayout,
    ServerStreamingProvider,
)
from specforge.distributed import Topology
from specforge.launch import _dp_consumer_layout, build_disagg_online_consumer
from specforge.runtime.control_plane.metadata_store import SQLiteMetadataStore
from specforge.runtime.data_plane.feature_dataloader import FeatureDataLoader
from specforge.runtime.data_plane.mooncake_store import MooncakeFeatureStore
from specforge.runtime.data_plane.ref_distributor import RefDistributor
from specforge.runtime.data_plane.streaming_ref_channel import StreamingRefChannel
from tests.test_algorithms.fixtures import builtin_algorithm_registry
from tests.test_runtime._fixtures import reference_runtime
from tests.test_runtime.test_mooncake_store import _FakeMooncakeStore

ALGORITHM = builtin_algorithm_registry().resolve("eagle3")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _shard_transform(_cfg, topology: Topology):
    if topology.sp_size <= 1:
        return None

    def transform(raw: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out = {}
        for key, tensor in raw.items():
            chunk = tensor.shape[0] // topology.sp_size
            start = topology.sp_rank * chunk
            out[key] = tensor[start : start + chunk]
        return out

    return transform


def _single_rank_collectives():
    def fake_all_gather(output_list, obj, group=None):
        for idx in range(len(output_list)):
            output_list[idx] = obj

    def fake_broadcast(object_list, src=0, group=None):
        return None

    return (
        mock.patch("torch.distributed.all_gather_object", side_effect=fake_all_gather),
        mock.patch(
            "torch.distributed.broadcast_object_list", side_effect=fake_broadcast
        ),
    )


class OnlineUSPLayoutTest(unittest.TestCase):
    def test_online_layout_keeps_sp_peers_in_one_logical_dp_replica(self):
        topology = Topology(
            rank=3,
            world_size=4,
            sp_ulysses_size=2,
            sp_ring_size=1,
        )
        layout = _dp_consumer_layout(topology)

        self.assertEqual((layout.rank, layout.world_size), (3, 4))
        self.assertEqual((layout.dp_rank, layout.dp_size), (1, 2))
        self.assertEqual((layout.sp_rank, layout.sp_size), (1, 2))
        self.assertEqual(
            (topology.draft_dp_rank, topology.sp_rank),
            (layout.dp_rank, layout.sp_rank),
        )

    def test_online_layout_rejects_trainer_tensor_parallelism(self):
        with self.assertRaisesRegex(NotImplementedError, "tensor parallelism"):
            _dp_consumer_layout(
                Topology(
                    rank=0,
                    world_size=4,
                    tp_size=2,
                    sp_ulysses_size=2,
                    sp_ring_size=1,
                )
            )

    def test_online_layout_rejects_non_contiguous_sp_rank_override(self):
        with self.assertRaisesRegex(
            ValueError, r"contiguous \(draft_dp, sp\) rank ordering"
        ):
            _dp_consumer_layout(
                Topology(
                    rank=3,
                    world_size=4,
                    sp_ulysses_size=2,
                    sp_ring_size=1,
                    draft_dp_rank=1,
                    sp_rank=0,
                )
            )

    def test_streaming_provider_sample_transform_contract(self):
        base_layout = ServerCaptureLayout(
            aux_feature="hidden_states",
            last_hidden_feature=None,
            passthrough=(("input_ids", "input_ids", ()),),
        )
        default_provider = ServerStreamingProvider(
            modality="text",
            capture_method="eagle3",
            target_representation="hidden_state",
            layout=base_layout,
            build_collator=lambda: (lambda items: items),
        )
        self.assertIsNone(
            default_provider.create_sample_transform(object(), Topology())
        )

        with self.assertRaisesRegex(
            TypeError, "build_sample_transform must be callable"
        ):
            ServerStreamingProvider(
                modality="text",
                capture_method="eagle3",
                target_representation="hidden_state",
                layout=base_layout,
                build_collator=lambda: (lambda items: items),
                build_sample_transform="not-a-callable",  # type: ignore[arg-type]
            )

        bad_return_provider = replace(
            default_provider,
            build_sample_transform=lambda _cfg, _topo: "not-a-transform",
        )
        with self.assertRaisesRegex(
            TypeError, "build_sample_transform must return a callable"
        ):
            bad_return_provider.create_sample_transform(object(), Topology())

        sharding_provider = replace(
            default_provider,
            build_sample_transform=_shard_transform,
        )
        peer_topology = Topology(rank=3, world_size=4, sp_ulysses_size=2)
        transform = sharding_provider.create_sample_transform(object(), peer_topology)
        self.assertTrue(callable(transform))
        sharded = transform({"input_ids": torch.arange(8)})
        self.assertEqual(sharded["input_ids"].tolist(), [4, 5, 6, 7])

    def test_online_consumer_validates_sp_sample_transform(self):
        work = tempfile.mkdtemp(prefix="online_usp_validate_")
        channel = StreamingRefChannel(os.path.join(work, "refs.jsonl"))
        backend = _FakeMooncakeStore()
        store = MooncakeFeatureStore(
            store=backend, store_id="run0", retain_on_release=True
        )
        p_gather, p_bcast = _single_rank_collectives()

        with p_gather, p_bcast:
            with self.assertRaisesRegex(
                RuntimeError, "requires a callable per_sample_transform"
            ):
                build_disagg_online_consumer(
                    algorithm=ALGORITHM,
                    feature_store=store,
                    channel=channel,
                    draft_model=object(),
                    optimizer_factory=object(),
                    runtime=reference_runtime(),
                    run_id="run0",
                    output_dir=os.path.join(work, "out"),
                    metadata_db_path=os.path.join(work, "meta.sqlite"),
                    topology=Topology(rank=0, world_size=2, sp_ulysses_size=2),
                    async_ack=False,
                )

            with self.assertRaisesRegex(
                RuntimeError, "per_sample_transform must be callable or None"
            ):
                build_disagg_online_consumer(
                    algorithm=ALGORITHM,
                    feature_store=store,
                    channel=channel,
                    draft_model=object(),
                    optimizer_factory=object(),
                    runtime=reference_runtime(),
                    run_id="run0",
                    output_dir=os.path.join(work, "out2"),
                    metadata_db_path=os.path.join(work, "meta2.sqlite"),
                    topology=Topology(rank=0, world_size=2, sp_ulysses_size=2),
                    per_sample_transform="invalid",
                    async_ack=False,
                )

    def test_online_consumer_wires_sp_http_inboxes_transform_and_follower_retirement(
        self,
    ):
        for world_size, sp_size, sample_ids in (
            (4, 2, ("s0", "s1")),
            (2, 2, ("s0",)),
        ):
            with self.subTest(world_size=world_size, sp_size=sp_size):
                self._verify_sp_consumer_flow(world_size, sp_size, sample_ids)

    def _verify_sp_consumer_flow(
        self,
        world_size: int,
        sp_size: int,
        sample_ids: tuple[str, ...],
    ) -> None:
        work = tempfile.mkdtemp(prefix=f"online_usp_w{world_size}_")
        channel_path = os.path.join(work, "refs.jsonl")
        producer_channel = StreamingRefChannel(channel_path)
        consumer_channel = StreamingRefChannel(channel_path)
        inbox_dir = os.path.join(work, "inboxes")
        db_path = os.path.join(work, "metadata.sqlite")
        inbox_url = f"http://127.0.0.1:{_free_port()}"

        backend = _FakeMooncakeStore()
        producer_store = MooncakeFeatureStore(store=backend, store_id="run0")
        published_refs = []
        for idx, sid in enumerate(sample_ids):
            base = idx * 100
            published_refs.append(
                producer_store.put(
                    {"input_ids": torch.arange(base, base + 8)},
                    sample_id=sid,
                    metadata={"run_id": "run0", "num_tokens": 8},
                )
            )

        streaming_provider = replace(
            ALGORITHM.providers.server_streaming_for("text"),
            build_sample_transform=_shard_transform,
        )
        assembled_ranks = []

        def capture_assemble(**kwargs):
            node = SimpleNamespace(**kwargs)
            assembled_ranks.append(node)
            return node

        p_gather, p_bcast = _single_rank_collectives()
        env = {"DISAGG_INBOX_SERVER_URL": inbox_url}
        rank_stores = [
            MooncakeFeatureStore(store=backend, store_id="run0", retain_on_release=True)
            for _ in range(world_size)
        ]

        with (
            mock.patch.dict(os.environ, env, clear=False),
            p_gather,
            p_bcast,
            # This test pumps the distributor synchronously. A background pump
            # could forward the same inbox acknowledgements concurrently.
            mock.patch.object(
                RefDistributor, "start", autospec=True
            ) as start_distributor,
            mock.patch(
                "specforge.launch._assemble_trainer", side_effect=capture_assemble
            ),
        ):
            for rank in range(world_size):
                topo = Topology(
                    rank=rank, world_size=world_size, sp_ulysses_size=sp_size
                )
                transform = streaming_provider.create_sample_transform(object(), topo)
                build_disagg_online_consumer(
                    algorithm=ALGORITHM,
                    feature_store=rank_stores[rank],
                    channel=(
                        consumer_channel
                        if rank == 0
                        else StreamingRefChannel(channel_path)
                    ),
                    draft_model=object(),
                    optimizer_factory=object(),
                    runtime=reference_runtime(),
                    run_id="run0",
                    output_dir=os.path.join(work, f"out-r{rank}"),
                    batch_size=1,
                    accumulation_steps=1,
                    collate_fn=lambda items: {
                        k: torch.stack([item[k] for item in items], dim=0)
                        for k in items[0]
                    },
                    per_sample_transform=transform,
                    metadata_db_path=db_path,
                    inbox_dir=inbox_dir,
                    topology=topo,
                    consumer_dispatch="round_robin",
                    async_ack=False,
                )

        rank0_trainer = assembled_ranks[0]
        try:
            start_distributor.assert_called_once_with(rank0_trainer.ref_distributor)
            dp_size = world_size // sp_size
            self.assertEqual(producer_channel.consumer_quantum(), dp_size)

            for rank, node in enumerate(assembled_ranks):
                expected_cleanup = (rank % sp_size) == 0
                self.assertIs(node.controller.cleanup_local, expected_cleanup)

            producer_channel.publish_batch(published_refs)
            for _ in range(20):
                if not rank0_trainer.ref_distributor.pump():
                    break

            # Pull one batch on every physical rank (non-zero ranks read via HTTP
            # inbox) and verify rank-local SP sharding.
            rank_batches = []
            for rank, node in enumerate(assembled_ranks):
                loader = FeatureDataLoader(
                    node.store,
                    queue=node.ref_source["queue"],
                    batch_size=1,
                    collate_fn=node.collate_fn,
                    per_sample_transform=node.per_sample_transform,
                    strategy="eagle3",
                    ack=False,
                )
                batch = next(iter(loader))
                rank_batches.append(batch)
                dp_idx, sp_idx = divmod(rank, sp_size)
                expected_sid = sample_ids[dp_idx]
                base = dp_idx * 100 + sp_idx * 4
                self.assertEqual(batch.sample_ids, [expected_sid])
                self.assertEqual(
                    batch.tensors["input_ids"].tolist(),
                    [list(range(base, base + 4))],
                )
                self.assertEqual(rank_stores[rank].health()["resident_samples"], 1)

            # Simulate collective durable ack across all ranks, then advance inboxes.
            union_ids = list(sample_ids)
            for rank, node in enumerate(assembled_ranks):
                node.controller._gather = lambda _ids, u=union_ids: list(u)
                node.controller._sync_error = lambda err: err
                node.controller._sync_cleanup_error = lambda err: err
                local_ids = rank_batches[rank].sample_ids
                node.controller.ack_train_refs(
                    f"t{rank}", local_ids, global_step=1, optimizer_durable=True
                )
                node.ref_source["queue"].ack_ids(local_ids)

            for _ in range(20):
                if not rank0_trainer.ref_distributor.pump():
                    break

            self.assertEqual(producer_channel.in_flight_remote(), 0)
            self.assertEqual(backend.remove_calls, len(sample_ids))
            for rank in range(world_size):
                self.assertEqual(rank_stores[rank].health()["resident_samples"], 0)

            ledger = SQLiteMetadataStore(db_path)
            try:
                marker = ledger.durable_marker()
                self.assertEqual(sorted(marker["acked"]), sorted(sample_ids))
                self.assertEqual(marker["global_step"], 1)
            finally:
                ledger.close()
        finally:
            rank0_trainer.on_fit_finally()


if __name__ == "__main__":
    unittest.main()
