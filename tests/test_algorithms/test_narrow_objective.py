"""The DFlash objective trains a draft narrower than its target."""

import unittest

import torch
from torch import nn

from specforge.algorithms.objectives import build_objective_model
from specforge.modeling import build_draft_model
from tests.test_algorithms.test_objectives import training_batch
from tests.test_config.draft_fixtures import narrow_draft_config


class NarrowObjectiveTest(unittest.TestCase):
    def test_defaults_train_the_width_adapters(self):
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            with self.subTest(device=device):
                torch.manual_seed(11)
                config = narrow_draft_config()
                model = build_draft_model(config, device=device)
                width = config.spec_config.bound_table_width(config.hidden_size)
                for name in config.target_bindings:
                    model.get_submodule(name).load_target_weight(
                        torch.randn(config.vocab_size, width, device=device)
                    )
                runtime = build_objective_model(
                    model,
                    options={"num_anchors": 2},
                    target_head=nn.Linear(
                        width, config.vocab_size, bias=False, device=device
                    ),
                )
                result = runtime(training_batch(config, device), step=1, total_steps=10)
                self.assertTrue(torch.isfinite(result.loss))
                result.loss.backward()
                self.assertEqual(
                    [
                        n
                        for n, p in model.named_parameters()
                        if p.requires_grad
                        and (p.grad is None or not torch.isfinite(p.grad).all())
                    ],
                    [],
                )
                for adapter in (model.input_adapter, model.output_adapter):
                    self.assertTrue(adapter.weight.requires_grad)
                    self.assertTrue(adapter.weight.grad.abs().sum() > 0)


if __name__ == "__main__":
    unittest.main()
