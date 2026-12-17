"""The DFlash objective trains a draft narrower than its target."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

from specforge.algorithms.objectives import build_objective_model
from specforge.application.composition import resolve_run
from specforge.checkpoint import save_draft
from specforge.config.draft.architecture.mtp_conditioning import MTPConditioningSpec
from specforge.distributed import Topology
from specforge.export.to_sglang import export_to_sglang
from specforge.loading import load_draft
from specforge.modeling import build_draft_model
from specforge.training.assembly import build_model_bundle
from tests.test_algorithms.test_objectives import training_batch
from tests.test_config.draft_fixtures import narrow_draft_config
from tests.test_runtime.test_canonical_training import run_config, target_directory


class NarrowObjectiveTest(unittest.TestCase):
    def _build_bound_narrow_model(self, config, device):
        model = build_draft_model(config, device=device)
        width = config.spec_config.bound_table_width(config.hidden_size)
        for name in config.target_bindings:
            model.get_submodule(name).load_target_weight(
                torch.randn(config.vocab_size, width, device=device)
            )
        return model, width

    def test_defaults_train_the_width_adapters(self):
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            with self.subTest(device=device):
                torch.manual_seed(11)
                config = narrow_draft_config()
                model, width = self._build_bound_narrow_model(config, device)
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

    def test_distillation_and_teacher_metrics_align_at_target_width(self):
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            with self.subTest(device=device):
                torch.manual_seed(13)
                config = narrow_draft_config()
                model, width = self._build_bound_narrow_model(config, device)
                target_head = nn.Linear(
                    width, config.vocab_size, bias=False, device=device
                )
                runtime = build_objective_model(
                    model,
                    options={"num_anchors": 2, "teacher_metrics": True},
                    loss={"terms": {"token": {"kind": "kl"}}},
                    target_head=target_head,
                )
                batch = training_batch(config, device)
                self.assertEqual(batch["target_last_hidden_states"].shape[-1], width)
                result = runtime(batch, step=1, total_steps=10)
                self.assertTrue(torch.isfinite(result.loss))
                self.assertIn("kl_loss", result.ratios)
                self.assertIn("dflash/teacher/unary_top1_agreement", result.ratios)
                result.loss.backward()
                for adapter in (model.input_adapter, model.output_adapter):
                    self.assertIsNotNone(adapter.weight.grad)
                    self.assertTrue(adapter.weight.grad.abs().sum() > 0)
                self.assertIsNone(target_head.weight.grad)

    def test_mtp_conditioning_composes_with_narrow_adapters(self):
        torch.manual_seed(17)
        base = narrow_draft_config()
        config = narrow_draft_config(
            spec_config=replace(
                base.spec_config,
                mtp=MTPConditioningSpec(
                    hidden_size=32,
                    conditioning="residual_lowrank",
                    drop_anchor=False,
                    residual_rank=4,
                    residual_eps=1e-6,
                ),
            )
        )
        model, width = self._build_bound_narrow_model(config, "cpu")
        runtime = build_objective_model(model, options={"num_anchors": 2})
        result = runtime(training_batch(config, "cpu"), step=1, total_steps=10)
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

    def test_canonical_bundle_shares_bound_head_and_round_trips_checkpoint(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_dir = target_directory(root)
            config = narrow_draft_config()
            cfg = run_config(
                target_dir,
                config,
                model={
                    "target_model_path": str(target_dir),
                    "torch_dtype": "float32",
                    "use_liger_kernel": False,
                },
                training={
                    "attention_backend": "eager",
                    "max_steps": 1,
                    "objective_options": {"teacher_metrics": True},
                },
            )
            resolved = resolve_run(cfg)
            bundle = build_model_bundle(
                resolved.config, algorithm=resolved.algorithm, topology=Topology()
            )
            self.assertIs(bundle.model.target_head, bundle.draft_model.lm_head)
            save_draft(bundle.draft_model, root / "ckpt")
            reloaded = load_draft(root / "ckpt", target=str(target_dir))
            self.assertEqual(tuple(reloaded.embed_tokens.weight.shape), (64, 32))
            self.assertEqual(tuple(reloaded.lm_head.weight.shape), (64, 32))
            export_to_sglang(root / "ckpt", root / "serving")


if __name__ == "__main__":
    unittest.main()
