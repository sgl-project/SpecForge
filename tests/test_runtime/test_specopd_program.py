"""Run one update through the upstream microbatch reduction path."""

import torch

from specforge.algorithms.specopd.objective import DFlashSpecOPD
from specforge.algorithms.specopd.target import Qwen3TreeTarget
from specforge.runtime.contracts import TrainBatch
from specforge.training.backend import FSDPTrainingBackend, ParallelConfig
from specforge.training.contracts import StepContext
from specforge.training.frame import run_window
from specforge.training.runner import DataParallelRunner
from tests.test_algorithms.test_specopd_objective import setup_model


def test_microbatch_mean_and_draft_export():
    draft, target, batch = setup_model()
    program = DFlashSpecOPD(
        draft, Qwen3TreeTarget(target), num_anchors=3, temperature=1, eos_token_id=63
    )
    backend = FSDPTrainingBackend(ParallelConfig())
    backend.prepare_model(program, wrap=False)
    backend.set_optimizer(torch.optim.SGD(draft.parameters(), lr=0.1))
    runner = DataParallelRunner(program, backend, program.spec)
    empty = {**batch, "loss_mask": torch.zeros_like(batch["loss_mask"])}
    torch.manual_seed(51)
    expected = program(batch, step=0, sample_ids=["a", "b"]).loss.item() / 2
    before = draft.lm_head.weight.detach().clone()
    torch.manual_seed(51)
    metrics = run_window(
        runner,
        [
            TrainBatch(["a", "b"], "dflash", batch),
            TrainBatch(["c", "d"], "dflash", empty),
        ],
        StepContext(accumulation_steps=2),
    ).materialize()
    assert abs(metrics["loss"] - expected) < 1e-6
    assert not torch.equal(before, draft.lm_head.weight)
    assert set(program.draft_state(program.state_dict())) == set(draft.state_dict())
