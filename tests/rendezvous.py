"""Rendezvous for tests that start their own ranks."""

import os
from contextlib import contextmanager
from unittest.mock import patch

import torch.distributed as dist
import torch.multiprocessing as mp


@contextmanager
def rendezvous_port():
    """Yield the port of a live store that ranks started in this block join.

    A free port that is looked up and closed again can be taken by another shard
    before rank zero binds it. Here the OS picks the port, and this process keeps
    the server open. As under a torchrun agent, all ranks connect as clients.

    The store keeps its keys, so use one block for each group of ranks.
    """
    server = dist.TCPStore("127.0.0.1", 0, is_master=True)
    environment = {
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": str(server.port),
        "TORCHELASTIC_USE_AGENT_STORE": "True",
    }
    with patch.dict(os.environ, environment):
        yield server.port


def spawn_ranks(worker, world_size, *args):
    """Run ``worker(rank, world_size, port, *args)`` on every rank and join them."""
    with rendezvous_port() as port:
        mp.spawn(worker, args=(world_size, port, *args), nprocs=world_size, join=True)
