import tempfile
import unittest
from collections import Counter
from copy import deepcopy
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as multiprocessing
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from specforge.algorithms.objectives.base import ObjectiveResult
from specforge.runtime.contracts import TrainBatch
from specforge.training.backend import FSDPTrainingBackend, ParallelConfig
from specforge.training.contracts import StepContext
from specforge.training.frame import run_window
from specforge.training.runner import DataParallelRunner, _reduce_ratio_metrics
from tests.test_runtime._fixtures import FakeProgram, fake_spec


class _Program(FakeProgram):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 2, bias=False)

    def forward(
        self, tensors, *, step, total_steps, collect_detailed_metrics, **replay
    ):
        return ObjectiveResult(
            self.linear(tensors["input"]).square().mean(), torch.ones(())
        )


class _Optimizer(torch.optim.SGD):
    def step(self):
        super().step()
        self.zero_grad(set_to_none=True)


class _ReplayProgram(_Program):
    """Declares the ``count`` statistic; a prepass reports one per micro-batch."""

    def forward(self, tensors, *, prepass=False, replay_values=None, **context):
        result = super().forward(tensors, **context)
        if prepass:
            result.statistics["count"] = torch.ones(1)
        return result


def _count_allreduce(state, bucket):
    state["calls"] += 1
    buffer = bucket.buffer()
    dist.all_reduce(buffer)
    buffer.div_(dist.get_world_size())
    future = torch.futures.Future()
    future.set_result(buffer)
    return future


def _input(rank, micro_step):
    return torch.arange(1, 9, dtype=torch.float32).reshape(2, 4) / (
        rank + micro_step + 2
    )


def _worker(rank, directory, replay):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{directory}/rendezvous",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        torch.manual_seed(77)
        program = _ReplayProgram() if replay else _Program()
        reference = deepcopy(program.linear)
        backend = FSDPTrainingBackend(
            ParallelConfig(world_size=2, sharding_strategy="NO_SHARD"),
            optimizer_factory=lambda target: _Optimizer(target.parameters(), lr=0.01),
        )
        wrapped = backend.prepare_model(program)
        state = {"calls": 0}
        wrapped.register_comm_hook(state, _count_allreduce)
        spec = fake_spec("input", replay_statistics=("count",) if replay else ())
        runner = DataParallelRunner(wrapped, backend, spec)
        ctx = StepContext(accumulation_steps=2)
        reference_optimizer = _Optimizer(reference.parameters(), lr=0.01)
        check = unittest.TestCase()
        for window in range(2):
            batches = [
                TrainBatch(
                    sample_ids=[str(micro_step)],
                    strategy="dflash",
                    tensors={"input": _input(rank, micro_step)},
                )
                for micro_step in (2 * window, 2 * window + 1)
            ]
            if replay:
                run_window(runner, iter(batches), ctx)
            else:
                check.assertIsNone(
                    runner.forward_backward(batches[0], ctx, is_boundary=False)
                )
                # Inside the window nothing is synchronized.
                check.assertEqual(state["calls"], window)
                check.assertTrue(wrapped.require_backward_grad_sync)
                runner.apply_step(
                    runner.forward_backward(batches[1], ctx, is_boundary=True)
                )
            # One gradient synchronization per window, replayed or not.
            check.assertEqual(state["calls"], window + 1)
            check.assertTrue(wrapped.require_backward_grad_sync)
            # One effective batch spans both ranks and both microsteps.
            inputs = torch.cat(
                [
                    _input(r, step)
                    for r in range(2)
                    for step in (2 * window, 2 * window + 1)
                ]
            )
            reference(inputs).square().mean().backward()
            reference_optimizer.step()
            torch.testing.assert_close(
                program.linear.weight, reference.weight, rtol=0, atol=1e-6
            )
    finally:
        dist.destroy_process_group()


def _ratio_worker(rank, directory):
    dist.init_process_group(
        "gloo",
        init_method=f"file://{directory}/ratios",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        metrics = _reduce_ratio_metrics(
            {"rate": (1 + rank, 2 + rank), "pos": ([rank, 0], [1 + rank, 0])},
            sums={"count": [rank, 2]},
            device=torch.device("cpu"),
            process_group=dist.group.WORLD,
            reduce=True,
        )
        unittest.TestCase().assertEqual(
            list(metrics), ["pos_0", "pos_1", "rate", "count_0", "count_1"]
        )
        torch.testing.assert_close(
            torch.stack(list(metrics.values())),
            torch.tensor([1 / 3, 0, 3 / 5, 1, 4]),
            atol=0,
            rtol=0,
        )
    finally:
        dist.destroy_process_group()


class RatioReductionTest(unittest.TestCase):
    def test_ratio_values_and_key_order(self):
        empty = torch.empty(0)
        values = {
            "z": (3, 4),
            "empty": (empty, empty),
            "m": (torch.tensor([[1, 0], [2, 3]]), torch.tensor([[2, 0], [3, 2]])),
            "a": ([1, 2], [0, 4]),
        }
        sums = {"tokens": [[4, 5]], "batches": 2, "unused": empty}
        ratios = {
            "a_0": 1e12,
            "a_1": 0.5,
            "m_0": 0.5,
            "m_1": 0.0,
            "m_2": 2 / 3,
            "m_3": 1.5,
            "z": 0.75,
        }
        totals = {"batches": 2.0, "tokens_0": 4.0, "tokens_1": 5.0}
        for pairs, counts, expected in (
            ({}, {}, {}),
            ({"empty": (empty, empty)}, {}, {}),
            ({}, sums, totals),
            (values, {}, ratios),
            (values, sums, {**ratios, **totals}),
        ):
            with self.subTest(ratios=list(pairs), sums=list(counts)):
                actual = _reduce_ratio_metrics(
                    pairs,
                    sums=counts,
                    device=torch.device("cpu"),
                    process_group=None,
                    reduce=False,
                )
                self.assertEqual(list(actual), list(expected))
                for key, value in expected.items():
                    torch.testing.assert_close(
                        actual[key], torch.tensor(value), atol=0, rtol=0
                    )

    def test_one_clamp_and_division_for_all_ratios(self):
        class RatioOps(TorchDispatchMode):
            def __init__(self):
                super().__init__()
                self.calls = Counter()

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                self.calls[func] += 1
                return func(*args, **(kwargs or {}))

        with RatioOps() as trace:
            _reduce_ratio_metrics(
                {"a": (1, 2), "b": ([1, 0], [3, 0]), "c": (5, 7)},
                device=torch.device("cpu"),
                process_group=None,
                reduce=False,
            )
        self.assertEqual(
            (
                trace.calls[torch.ops.aten.clamp_min.default],
                trace.calls[torch.ops.aten.div.Tensor],
            ),
            (1, 1),
        )

    def test_ratio_reduction_across_two_ranks(self):
        with tempfile.TemporaryDirectory() as directory:
            multiprocessing.spawn(_ratio_worker, args=(directory,), nprocs=2, join=True)


class DDPAccumulationTest(unittest.TestCase):
    def test_reduces_only_at_optimizer_boundaries(self):
        self._check_accumulation(False)

    def test_replay_reduces_only_at_optimizer_boundaries(self):
        self._check_accumulation(True)

    def _check_accumulation(self, replay):
        with tempfile.TemporaryDirectory() as directory:
            multiprocessing.spawn(
                _worker, args=(directory, replay), nprocs=2, join=True
            )


if __name__ == "__main__":
    unittest.main()
