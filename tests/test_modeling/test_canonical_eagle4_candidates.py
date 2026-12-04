"""Canonical stage-1 -> stage-2 candidate retrieval training -> reload -> export."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from safetensors.torch import load_file

from specforge.algorithms.objectives import build_objective_model
from specforge.algorithms.objectives.protocols.eagle4_candidates import retrieval_loss
from specforge.algorithms.objectives.registry import resolve_objective
from specforge.checkpoint.draft_dir import write_artifact
from specforge.checkpoint.formats.sglang.converters import serving_weights
from specforge.config.draft.codec import encode_config
from specforge.export.model import export_draft
from specforge.loading import initialize_draft, load_draft
from specforge.modeling import build_draft_model
from specforge.modeling.draft.models.eagle3 import RETRIEVAL_FACTOR_KEYS
from tests.test_modeling.test_canonical_eagle4 import eagle4_style_config

ROOT = Path(__file__).resolve().parents[2]


def learned_config(base):
    return replace(
        base,
        spec_config=replace(
            base.spec_config,
            retrieval_head=replace(base.spec_config.retrieval_head, learned=True),
        ),
    )


class CandidateTrainingTest(unittest.TestCase):
    def test_stage1_to_stage2_training_reload_and_export(self):
        for norm_output, moe in ((True, False), (False, False), (True, True)):
            with (
                self.subTest(norm_output=norm_output, moe=moe),
                TemporaryDirectory() as temp,
            ):
                torch.manual_seed(42)
                config = eagle4_style_config(norm_output=norm_output)
                if moe:
                    from tests.test_modeling.test_draft_moe_ffn import (
                        expert_spec,
                        moe_spec,
                    )

                    moe_mlp = moe_spec(experts=expert_spec(16))
                    config = replace(
                        config,
                        mlp_configs={key: moe_mlp for key in config.mlp_configs},
                    )
                stage1 = build_draft_model(config, backend="sdpa")
                batch = dict(
                    input_ids=torch.arange(8)[None],
                    loss_mask=torch.ones(1, 8),
                    hidden_states=torch.randn(1, 8, 96),
                    target_last_hidden_states=torch.randn(1, 8, 32),
                )
                objective = build_objective_model(
                    stage1,
                    options={"ttt_length": 2},
                    target_head=torch.nn.Linear(32, 64, bias=False),
                )
                optimizer = torch.optim.SGD(stage1.parameters(), lr=0.1)
                objective(batch, step=0, total_steps=1).loss.backward()
                optimizer.step()

                source = Path(temp) / "stage1"
                write_artifact(source, encode_config(config), stage1.state_dict())

                candidate_config = learned_config(config)
                model = initialize_draft(
                    candidate_config,
                    weights_from=str(source),
                    allow_new=("efficient_lm_head", "efficient_lm_head_down_proj"),
                    backend="sdpa",
                )
                u, s, vh = torch.linalg.svd(
                    stage1.lm_head.weight.detach(), full_matrices=False
                )
                torch.testing.assert_close(
                    model.efficient_lm_head.weight
                    @ model.efficient_lm_head_down_proj.weight,
                    (u[:, :4] * s[:4]) @ vh[:4],
                )
                if moe:
                    model.gradient_checkpointing_enable()
                before = {k: v.detach().clone() for k, v in model.state_dict().items()}

                batch.pop("target_last_hidden_states")
                runtime = build_objective_model(
                    model, name="eagle4_candidates", options={"ttt_length": 2}
                )
                self.assertIsNone(runtime.target_head)
                self.assertEqual(
                    {n for n, p in model.named_parameters() if p.requires_grad},
                    RETRIEVAL_FACTOR_KEYS,
                )
                resolved = resolve_objective(
                    candidate_config.architecture, name="eagle4_candidates"
                )
                self.assertFalse(resolved.requires_teacher)
                self.assertNotIn(
                    "target_last_hidden_states",
                    resolved.required_inputs(candidate_config),
                )

                optimizer = torch.optim.AdamW(
                    (p for p in model.parameters() if p.requires_grad), lr=0.01
                )
                result = runtime(batch, step=0, total_steps=1)
                self.assertTrue(torch.isfinite(result.loss))
                for metric in (
                    "retrieval_top1_hit",
                    "retrieval_recall",
                    "retrieval_mass",
                    "retrieval_top1_hit_0",
                    "retrieval_top1_hit_1",
                ):
                    self.assertIn(metric, result.ratios)
                    num, den = result.ratios[metric]
                    self.assertGreater(den.item(), 0)
                    self.assertTrue(0 <= (num / den).item() <= 1)

                result.loss.backward()
                optimizer.step()
                for name, value in model.state_dict().items():
                    if name in RETRIEVAL_FACTOR_KEYS:
                        self.assertFalse(torch.equal(value, before[name]), name)
                    else:
                        torch.testing.assert_close(value, before[name], rtol=0, atol=0)

                destination = Path(temp) / "stage2"
                write_artifact(
                    destination, encode_config(candidate_config), model.state_dict()
                )
                restored = load_draft(str(destination))
                with patch(
                    "torch.linalg.svd",
                    side_effect=AssertionError("export/resume must preserve factors"),
                ):
                    continued = initialize_draft(
                        candidate_config, weights_from=str(destination)
                    )
                    for key in RETRIEVAL_FACTOR_KEYS:
                        torch.testing.assert_close(
                            continued.state_dict()[key],
                            model.state_dict()[key],
                            rtol=0,
                            atol=0,
                        )
                    exported = serving_weights(candidate_config, restored.state_dict())
                    if not moe:
                        bound = Path(temp) / "bound"
                        bound_cfg = replace(
                            candidate_config, target_bindings=("embed_tokens",)
                        )
                        write_artifact(
                            bound,
                            encode_config(bound_cfg),
                            {
                                k: v
                                for k, v in restored.state_dict().items()
                                if k != "embed_tokens.weight"
                            },
                        )
                        serving_dir = Path(temp) / "serving"
                        export_draft(str(bound), str(serving_dir), converter="sglang")
                        saved = load_file(str(serving_dir / "model.safetensors"))
                        for key in RETRIEVAL_FACTOR_KEYS:
                            torch.testing.assert_close(
                                saved[key], exported[key], rtol=0, atol=0
                            )
                        serving_cfg = json.loads(
                            (serving_dir / "config.json").read_text()
                        )
                        self.assertEqual(
                            serving_cfg["efficient_lm_head_config"],
                            {"type": "low_rank", "rank": 4, "num_candidates": 8},
                        )
                for key in RETRIEVAL_FACTOR_KEYS:
                    torch.testing.assert_close(
                        exported[key], model.state_dict()[key], rtol=0, atol=0
                    )
                torch.testing.assert_close(
                    exported["lm_head.weight"], stage1.lm_head.weight, rtol=0, atol=0
                )

                # Invalid initializations and mismatched objectives fail fast.
                with self.assertRaisesRegex(ValueError, "complete trained drafter"):
                    initialize_draft(candidate_config)
                with self.assertRaisesRegex(ValueError, "both retrieval factors"):
                    model.finalize_initialization(
                        loaded_keys=frozenset(before) - {"efficient_lm_head.weight"}
                    )
                with self.assertRaisesRegex(ValueError, "learned=True"):
                    build_objective_model(stage1, name="eagle4_candidates")
                with self.assertRaisesRegex(ValueError, "does not train serving"):
                    build_objective_model(restored, name="eagle3")

    def test_compute_logits_matches_exact_candidate_rescoring(self):
        for norm_output in (True, False):
            with self.subTest(norm_output=norm_output):
                torch.manual_seed(7)
                config = learned_config(eagle4_style_config(norm_output=norm_output))
                model = build_draft_model(config)
                # Exercise multiple 128-row chunks to verify chunked rescoring.
                hidden = torch.randn(2, 70, config.hidden_size)
                logits = model.compute_logits(hidden)

                normed = model.head_hidden(hidden)
                scores = model.efficient_lm_head(
                    model.efficient_lm_head_down_proj(normed)
                )
                chosen = scores.topk(8, dim=-1).indices
                dense = model.lm_head(normed)
                expected = torch.full_like(
                    scores, torch.finfo(scores.dtype).min
                ).scatter(-1, chosen, dense.gather(-1, chosen))
                torch.testing.assert_close(logits, expected)

    def test_canonical_training_assembly_with_bound_embeddings(self):
        from specforge.application.composition import resolve_run
        from specforge.distributed import Topology
        from specforge.training.assembly import build_model_bundle
        from tests.test_runtime.test_canonical_training import (
            run_config,
            target_directory,
        )

        with TemporaryDirectory() as temp:
            target = target_directory(Path(temp))
            config = replace(eagle4_style_config(), target_bindings=("embed_tokens",))
            stage1 = initialize_draft(config, target=str(target))
            source = Path(temp) / "source"
            write_artifact(
                source,
                encode_config(config),
                {
                    k: v
                    for k, v in stage1.state_dict().items()
                    if k != "embed_tokens.weight"
                },
            )
            # Selecting eagle4_candidates without retrieval_head fails at resolve_run.
            no_head = replace(
                config, spec_config=replace(config.spec_config, retrieval_head=None)
            )
            bad_cfg = run_config(
                target,
                no_head,
                initialization={"weights_from": {"checkpoint": str(source)}},
                training={
                    "objective": "eagle4_candidates",
                    "attention_backend": "eager",
                    "max_steps": 1,
                    "objective_options": {"ttt_length": 2},
                },
            )
            with self.assertRaisesRegex(ValueError, "retrieval_head"):
                resolve_run(bad_cfg)

            # Reuse the stage-1 draft config directly: eagle4_candidates enables learned=True.
            cfg = run_config(
                target,
                config,
                initialization={
                    "weights_from": {
                        "checkpoint": str(source),
                        "allow_new": [
                            "efficient_lm_head",
                            "efficient_lm_head_down_proj",
                        ],
                    }
                },
                training={
                    "objective": "eagle4_candidates",
                    "attention_backend": "eager",
                    "max_steps": 1,
                    "objective_options": {"ttt_length": 2},
                },
            )
            resolved = resolve_run(cfg)
            bundle = build_model_bundle(
                resolved.config, algorithm=resolved.algorithm, topology=Topology()
            )
            self.assertIsNone(bundle.target_head)
            self.assertEqual(
                {
                    n
                    for n, p in bundle.draft_model.named_parameters()
                    if p.requires_grad
                },
                RETRIEVAL_FACTOR_KEYS,
            )
            device = bundle.draft_model.lm_head.weight.device
            batch = dict(
                input_ids=torch.arange(8, device=device)[None],
                loss_mask=torch.ones(1, 8, device=device),
                hidden_states=torch.randn(1, 8, 96, device=device),
            )
            result = bundle.model(batch, step=0, total_steps=1)
            result.loss.backward()
            self.assertTrue(
                all(
                    p.grad is not None
                    for p in bundle.draft_model.parameters()
                    if p.requires_grad
                )
            )
            self.assertTrue(
                all(
                    p.grad is None
                    for p in bundle.draft_model.parameters()
                    if not p.requires_grad
                )
            )

    def test_cutoff_gradients_and_full_vocabulary_mass(self):
        scores = torch.tensor(
            [[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]], requires_grad=True
        )
        teacher = torch.tensor([[8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        loss = retrieval_loss(scores, None, teacher, num_candidates=4)
        expected = teacher.softmax(-1)[0, 0] * torch.nn.functional.softplus(
            scores[0, 4] - scores[0, 0]
        )
        torch.testing.assert_close(loss[0], expected)
        loss.sum().backward()
        self.assertLess(scores.grad[0, 0], 0)
        self.assertGreater(scores.grad[0, 4], 0)
        scores = torch.tensor(
            [[8.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]], requires_grad=True
        )
        self.assertEqual(
            retrieval_loss(scores, None, teacher, num_candidates=4).item(), 0
        )

    def test_single_config_cli_overrides_resolve_stage2(self):
        from specforge.application.composition import resolve_run
        from specforge.config import load_config
        from specforge.config.draft.codec import decode_config

        recipes = ROOT / "examples/configs/offline/colocated"
        for stem, target_meta in (
            (
                "qwen3-4b-eagle4",
                {"hidden_size": 2560, "vocab_size": 151936, "num_hidden_layers": 36},
            ),
            (
                "qwen3.8-27b-eagle4",
                {"hidden_size": 5120, "vocab_size": 248320, "num_hidden_layers": 64},
            ),
        ):
            with self.subTest(recipe=stem):
                cfg = load_config(
                    str(recipes / f"{stem}.yaml"),
                    overrides=[
                        "training.objective=eagle4_candidates",
                        "training.loss={}",
                        (
                            "initialization={weights_from: {"
                            f"checkpoint: ./outputs/{stem}-offline, "
                            "allow_new: [efficient_lm_head, efficient_lm_head_down_proj]}}"
                        ),
                        f"run_id={stem}-candidates",
                        f"output_dir=./outputs/{stem}-candidates",
                    ],
                )
                resolved = resolve_run(cfg, target_config=target_meta)
                draft = decode_config(resolved.config.draft)
                self.assertTrue(draft.spec_config.retrieval_head.learned)
                self.assertEqual(
                    resolved.config.training.objective, "eagle4_candidates"
                )
                self.assertEqual(
                    resolved.algorithm.spec.feature_contracts[0].required_tensors,
                    frozenset({"input_ids", "hidden_states", "loss_mask"}),
                )

    def test_retrieval_metrics_match_exact_formulas(self):
        from types import SimpleNamespace

        from specforge.algorithms.objectives.predictions import Predictions, Teacher
        from specforge.algorithms.objectives.projection import Projection
        from specforge.algorithms.objectives.protocols.eagle4_candidates import (
            retrieval_metrics,
        )

        # Vocabulary size 8, num_candidates=4 -> positives = top min(32, 4//4) = top 1.
        # Unit 0: teacher top-1 is token 0, candidates are {0, 1, 2, 3} -> hit=1, recall=1.
        # Unit 1: teacher top-1 is token 0, candidates are {4, 5, 6, 7} -> hit=0, recall=0.
        teacher_logits = torch.tensor(
            [
                [[4.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
                [[4.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            ]
        )
        scores = torch.tensor(
            [
                [[9.0, 8.0, 7.0, 6.0, 0.0, 0.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0, 0.0, 9.0, 8.0, 7.0, 6.0]],
            ]
        )
        pred = Predictions(
            hidden=scores,
            projection=Projection(lambda h: {"logits": h}),
            mask=torch.ones(2, 1),
            positions=torch.zeros(2, 1, dtype=torch.long),
            teacher=Teacher(teacher_logits),
        )
        runtime = SimpleNamespace(execution=SimpleNamespace(chunk_size=None))
        ratios, sums = retrieval_metrics(runtime, [pred], num_candidates=4)
        self.assertEqual(sums, {})
        probs = teacher_logits[0, 0].softmax(-1)
        expected_mass = 0.5 * (probs[:4].sum() + probs[4:].sum())
        for key, expected in (
            ("retrieval_top1_hit", 0.5),
            ("retrieval_top1_hit_0", 0.5),
            ("retrieval_recall", 0.5),
            ("retrieval_recall_0", 0.5),
            ("retrieval_mass", expected_mass.item()),
            ("retrieval_mass_0", expected_mass.item()),
        ):
            num, den = ratios[key]
            torch.testing.assert_close((num / den).item(), expected)


if __name__ == "__main__":
    unittest.main()
