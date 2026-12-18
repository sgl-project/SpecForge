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
            # Selecting eagle4_candidates without retrieval_head or with learned=False fails at resolve_run.
            no_head = replace(
                config, spec_config=replace(config.spec_config, retrieval_head=None)
            )
            for invalid_draft, pattern in (
                (no_head, "retrieval_head with learned=True"),
                (config, "retrieval_head with learned=True"),
            ):
                bad_cfg = run_config(
                    target,
                    invalid_draft,
                    initialization={"weights_from": {"checkpoint": str(source)}},
                    training={
                        "objective": "eagle4_candidates",
                        "attention_backend": "eager",
                        "max_steps": 1,
                        "objective_options": {"ttt_length": 2},
                    },
                )
                with self.assertRaisesRegex(ValueError, pattern):
                    resolve_run(bad_cfg)

            # Explicit stage-2 draft config (learned=True) resolves without mutating DraftConfig.
            cfg = run_config(
                target,
                learned_config(config),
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

    def test_recipe_header_cli_overrides_and_backend_matrix_resolve_stage2(self):
        import shlex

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
                recipe_path = recipes / f"{stem}.yaml"
                comment_lines = []
                in_stage2 = False
                for line in recipe_path.read_text().splitlines():
                    if not line.startswith("#"):
                        break
                    if line.startswith("# Stage 2"):
                        in_stage2 = True
                        continue
                    if in_stage2 and ("specforge train" in line or comment_lines):
                        stripped = line.lstrip("#").strip()
                        if stripped.endswith("\\"):
                            comment_lines.append(stripped[:-1].strip())
                        else:
                            comment_lines.append(stripped)
                            break
                tokens = shlex.split(" ".join(comment_lines))
                self.assertEqual(tokens[:3], ["specforge", "train", "--config"])
                config_arg = tokens[3]
                extracted_overrides = tokens[4:]
                self.assertEqual(
                    Path(config_arg),
                    Path(f"examples/configs/offline/colocated/{stem}.yaml"),
                )

                preset_text = (
                    ROOT / f"specforge/config/draft/presets/{stem}.yaml"
                ).read_text()
                self.assertIn("learned: false", preset_text)
                with TemporaryDirectory() as tmp:
                    stage2_preset = Path(tmp) / f"{stem}-stage2.yaml"
                    stage2_preset.write_text(
                        preset_text.replace("learned: false", "learned: true", 1)
                    )
                    self.assertIn(f"draft=./{stem}-stage2.yaml", extracted_overrides)
                    extracted_overrides = [
                        (
                            f"draft={stage2_preset}"
                            if item == f"draft=./{stem}-stage2.yaml"
                            else item
                        )
                        for item in extracted_overrides
                    ]
                    cfg = load_config(str(recipe_path), overrides=extracted_overrides)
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

                    # Omitting training.loss={} rejects stage-1's 'kl' loss instead of silently training KL.
                    without_loss_clear = [
                        item
                        for item in extracted_overrides
                        if not item.startswith("training.loss=")
                    ]
                    bad_loss_cfg = load_config(
                        str(recipe_path), overrides=without_loss_clear
                    )
                    with self.assertRaisesRegex(
                        ValueError, "lacks required capabilities"
                    ):
                        resolve_run(bad_loss_cfg, target_config=target_meta)

                    # Sliding-window EAGLE-4 presets resolve window-capable backends and
                    # reject cached Flash/USP at resolve_run (matching Eagle3DraftModel.new_rollout).
                    for extra in (
                        ["training.attention_backend=flex_flash"],
                        [
                            "training.attention_backend=sdpa",
                            "training.batching=varlen",
                            "training.batch_size=4",
                        ],
                    ):
                        backend_cfg = load_config(
                            str(recipe_path), overrides=extracted_overrides + extra
                        )
                        resolve_run(backend_cfg, target_config=target_meta)

                    cached_backends = (
                        ["training.attention_backend=fa"],
                        [
                            "training.attention_backend=fa",
                            "training.batching=varlen",
                            "training.batch_size=4",
                        ],
                        [
                            "training.attention_backend=usp",
                            "training.sp_ulysses_size=2",
                        ],
                    )
                    for extra in cached_backends:
                        backend_cfg = load_config(
                            str(recipe_path), overrides=extracted_overrides + extra
                        )
                        with self.assertRaisesRegex(
                            ValueError,
                            "cached Flash/USP requires causal full attention without dropout",
                        ):
                            resolve_run(backend_cfg, target_config=target_meta)

                    # Full-attention stage-2 presets resolve cached Flash and USP cleanly.
                    import re

                    full_stage2 = Path(tmp) / f"{stem}-full-stage2.yaml"
                    full_stage2.write_text(
                        re.sub(
                            r"sliding_window:\s*\d+",
                            "sliding_window: null",
                            stage2_preset.read_text(),
                            count=1,
                        )
                    )
                    full_overrides = [
                        (f"draft={full_stage2}" if item.startswith("draft=") else item)
                        for item in extracted_overrides
                    ]
                    for extra in cached_backends:
                        backend_cfg = load_config(
                            str(recipe_path), overrides=full_overrides + extra
                        )
                        resolve_run(backend_cfg, target_config=target_meta)

    def test_chunk_integrated_retrieval_metrics_match_exact_formulas(self):
        from specforge.algorithms.objectives.execution import evaluate_chunks
        from specforge.algorithms.objectives.losses import PositionWeighting, TokenLoss
        from specforge.algorithms.objectives.plan import LossPlan, LossTerm
        from specforge.algorithms.objectives.predictions import Predictions, Teacher
        from specforge.algorithms.objectives.projection import Projection
        from specforge.algorithms.objectives.protocols.eagle4_candidates import (
            _record_chunk_metrics,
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
            ],
            requires_grad=True,
        )
        plan = LossPlan(
            terms=(
                LossTerm(
                    name="token",
                    loss=TokenLoss("eagle4_retrieval", {"num_candidates": 4}),
                ),
            )
        )
        pred = Predictions(
            hidden=scores,
            projection=Projection(lambda h: {"logits": h}),
            mask=torch.ones(2, 1),
            positions=torch.zeros(2, 1, dtype=torch.long),
            teacher=Teacher(teacher_logits),
            requires=frozenset({"teacher_logits"}),
            draft_to_target=torch.zeros(8, dtype=torch.long),
            plan=plan,
            compute=_record_chunk_metrics,
            prediction_index=0,
        )
        # Evaluate across 1-unit chunks to verify chunk-local metric accumulation.
        result = evaluate_chunks(
            pred,
            None,
            PositionWeighting(),
            chunk_size=1,
            prediction_index=0,
        )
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
            num, den = result.ratios[key]
            torch.testing.assert_close((num / den).item(), expected)

    def test_varlen_packed_batch_matches_single_sample_microbatches(self):
        import copy

        from specforge.training import canonical_data

        torch.manual_seed(17)
        config = learned_config(eagle4_style_config())
        model = build_draft_model(config, backend="eager")
        packed_rt = build_objective_model(
            model,
            name="eagle4_candidates",
            options={"ttt_length": 3},
            attention_backend="eager",
        )
        single_rt = copy.deepcopy(packed_rt)

        keys = ("input_ids", "hidden_states", "loss_mask")
        samples = []
        for idx, length in enumerate((9, 4, 7)):
            g = torch.Generator().manual_seed(100 + idx)
            mask = (torch.rand(1, length, generator=g) > 0.25).float()
            mask[:, 0] = 0
            samples.append(
                {
                    "input_ids": torch.randint(
                        config.vocab_size, (1, length), generator=g
                    ),
                    "hidden_states": torch.randn(1, length, 96, generator=g),
                    "loss_mask": mask,
                }
            )

        packed_batch = canonical_data.collate(samples, keys=keys, varlen=True)
        packed_res = packed_rt(packed_batch, step=0, total_steps=1)
        (packed_res.numerator / packed_res.denominator).backward()

        single_results = []
        for sample in samples:
            b = {
                **sample,
                "attention_mask": torch.ones_like(
                    sample["input_ids"], dtype=torch.bool
                ),
            }
            single_results.append(single_rt(b, step=0, total_steps=1))
        num = sum(r.numerator for r in single_results)
        den = sum(r.denominator for r in single_results)
        (num / den).backward()

        torch.testing.assert_close(
            packed_res.numerator / packed_res.denominator,
            num / den,
            rtol=2e-4,
            atol=2e-5,
        )
        for key in RETRIEVAL_FACTOR_KEYS:
            torch.testing.assert_close(
                dict(packed_rt.draft_model.named_parameters())[key].grad,
                dict(single_rt.draft_model.named_parameters())[key].grad,
                rtol=2e-4,
                atol=2e-5,
            )
        for metric in (
            "retrieval_recall",
            "retrieval_top1_hit",
            "retrieval_mass",
            "retrieval_recall_0",
            "retrieval_recall_2",
        ):
            p_num, p_den = packed_res.ratios[metric]
            s_num = sum(r.ratios[metric][0] for r in single_results)
            s_den = sum(r.ratios[metric][1] for r in single_results)
            torch.testing.assert_close(
                p_num / p_den.clamp_min(1e-12),
                s_num / s_den.clamp_min(1e-12),
                rtol=2e-4,
                atol=2e-5,
            )

    def test_unbound_lm_head_fails_fast_and_frozen_drafter_runs_in_eval_mode(self):
        from specforge.config.draft.logits import NoLogitTransformSpec
        from specforge.modeling.draft.models.eagle3 import compute_retrieval_svd

        # 1. Unbound BoundLMHead fails fast instead of reading uninitialized memory.
        bound_head_cfg = learned_config(
            replace(
                eagle4_style_config(),
                target_bindings=("lm_head",),
                target_logit_transform=NoLogitTransformSpec(),
            )
        )
        unbound_model = build_draft_model(bound_head_cfg)
        with self.assertRaisesRegex(RuntimeError, "target weight is not bound"):
            unbound_model.compute_logits(torch.randn(1, 4, bound_head_cfg.hidden_size))
        with self.assertRaisesRegex(RuntimeError, "target weight is not bound"):
            unbound_model.finalize_initialization(
                loaded_keys=frozenset(unbound_model.state_dict())
                - RETRIEVAL_FACTOR_KEYS
            )
        unbound_model.lm_head.load_target_weight(
            torch.randn(bound_head_cfg.vocab_size, bound_head_cfg.hidden_size)
        )
        unbound_model.finalize_initialization(
            loaded_keys=frozenset(unbound_model.state_dict()) - RETRIEVAL_FACTOR_KEYS
        )
        self.assertEqual(
            unbound_model.compute_logits(
                torch.randn(1, 4, bound_head_cfg.hidden_size)
            ).shape,
            (1, 4, bound_head_cfg.vocab_size),
        )

        # 2. Frozen drafter runs deterministically in eval() even when attention_dropout > 0.
        base = learned_config(eagle4_style_config())
        dropout_cfg = replace(
            base,
            attention_configs={
                k: replace(v, attention_dropout=0.5)
                for k, v in base.attention_configs.items()
            },
        )
        dropout_model = build_draft_model(dropout_cfg, backend="eager")
        runtime = build_objective_model(
            dropout_model, name="eagle4_candidates", options={"ttt_length": 2}
        )
        runtime.train()
        batch = {
            "input_ids": torch.arange(8)[None],
            "loss_mask": torch.ones(1, 8),
            "hidden_states": torch.randn(1, 8, 96),
        }
        torch.manual_seed(1)
        r1 = runtime(batch, step=0, total_steps=2)
        torch.manual_seed(999)
        r2 = runtime(batch, step=0, total_steps=2)
        torch.testing.assert_close(r1.loss, r2.loss, rtol=0, atol=0)
        self.assertTrue(dropout_model.backbone.training)

        # 3. Gram SVD matches torch.linalg.svd on tall, rank-deficient, and wide matrices.
        for v, h, rank in ((96, 16, 4), (16, 32, 4)):
            w = torch.randn(v, h)
            u, s, vh = torch.linalg.svd(w, full_matrices=False)
            up, down = compute_retrieval_svd(w, rank)
            torch.testing.assert_close(
                up @ down, (u[:, :rank] * s[:rank]) @ vh[:rank], rtol=1e-4, atol=1e-5
            )
        with self.assertRaisesRegex(ValueError, "1 <= rank <= min"):
            compute_retrieval_svd(torch.randn(16, 8), 9)


if __name__ == "__main__":
    unittest.main()
