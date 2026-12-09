# coding=utf-8
"""Online consumer layout under DSpark Ulysses sequence parallelism."""

import pytest

from specforge.distributed import Topology
from specforge.launch import _dp_consumer_layout


def test_online_layout_keeps_sp_peers_in_one_logical_dp_replica():
    layout = _dp_consumer_layout(
        Topology(
            rank=3,
            world_size=4,
            sp_ulysses_size=2,
            sp_ring_size=1,
        )
    )

    assert (layout.rank, layout.world_size) == (3, 4)
    assert (layout.dp_rank, layout.dp_size) == (1, 2)
    assert (layout.sp_rank, layout.sp_size) == (1, 2)


def test_online_layout_rejects_trainer_tensor_parallelism():
    with pytest.raises(NotImplementedError, match="tensor parallelism"):
        _dp_consumer_layout(
            Topology(
                rank=0,
                world_size=4,
                tp_size=2,
                sp_ulysses_size=2,
                sp_ring_size=1,
            )
        )
