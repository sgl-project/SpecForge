"""Regression checks for canonical objective alignment and reduction contracts."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import torch
from torch import nn

from specforge.algorithms.objectives import build_objective_model
from specforge.algorithms.objectives.base import ObjectiveResult
from specforge.algorithms.objectives.execution import evaluate_predictions
from specforge.algorithms.objectives.inputs import prepare_blocks
from specforge.algorithms.objectives.losses import PositionWeighting, TokenLoss
from specforge.algorithms.objectives.plan import LossPlan, LossTerm
from specforge.algorithms.objectives.predictions import Predictions
from specforge.algorithms.objectives.projection import Projection
from specforge.algorithms.objectives.protocols.dflash2 import DFlash2Objective
from specforge.algorithms.objectives.protocols.dspark import DSparkObjective
from specforge.modeling import build_draft_model
from tests.test_algorithms.test_objectives import (
    capture_projections,
    configurations,
    dflash2_config,
    dspark_config,
    dspine_config,
    eagle_config,
    peagle_config,
    training_batch,
)
from tests.test_modeling.test_canonical_eagle3 import install_mapping


def build_runtime(architecture, *, dtype=None, **selection):
    if selection.get("name") == "eagle4_candidates":
        from tests.test_modeling.test_canonical_eagle4 import eagle4_style_config

        config = eagle4_style_config()
        config = replace(
            config,
            spec_config=replace(
                config.spec_config,
                retrieval_head=replace(config.spec_config.retrieval_head, learned=True),
            ),
        )
    else:
        config = next(c for c in configurations() if c.architecture == architecture)
    torch.manual_seed(0)
    model = build_draft_model(config, **({"dtype": dtype} if dtype else {}))
    if hasattr(model, "vocabulary"):
        install_mapping(model)
    for name in config.target_bindings:
        model.get_submodule(name).load_target_weight(
            torch.randn(config.vocab_size, config.hidden_size)
        )
    if hasattr(model, "initialize_transfer_space"):
        model.initialize_transfer_space()
    width = training_batch(config)["target_last_hidden_states"].shape[-1]
    head = nn.Linear(width, config.vocab_size, bias=False)
    return config, build_objective_model(model, target_head=head, **selection)


class ObjectiveContractTest(unittest.TestCase):
    def test_fractional_denominator_and_default_weighting(self):
        first = ObjectiveResult(torch.tensor(0.6), torch.tensor(0.2))
        self.assertAlmostEqual(first.loss.item(), 3)
        self.assertEqual(
            ObjectiveResult(torch.tensor(0.0), torch.tensor(0.0)).loss.item(), 0
        )

    def test_selector_schedule_and_disabled_parameters(self):
        objective = DFlash2Objective(selector_warmup_ratio=0.2, selector_ramp_ratio=0.3)
        self.assertEqual(
            [objective.selector_scale(i, 10) for i in range(6)],
            [0, 0, 1 / 3, 2 / 3, 1, 1],
        )
        with self.assertRaisesRegex(ValueError, "steps or ratio"):
            DFlash2Objective(selector_ramp_steps=2, selector_ramp_ratio=0.2)
        model = build_draft_model(dflash2_config())
        build_objective_model(
            model, options={}, loss={"terms": {"selector": {"coefficient": 0}}}
        )
        self.assertFalse(
            any(p.requires_grad for p in model.candidate_selector.parameters())
        )

    def test_freezing_failure_does_not_mutate_parameters(self):
        model = build_draft_model(dflash2_config())
        before = [p.requires_grad for p in model.parameters()]
        with self.assertRaisesRegex(ValueError, "unknown frozen"):
            build_objective_model(model, frozen=("fusion", "missing"))
        self.assertEqual(before, [p.requires_grad for p in model.parameters()])
        config = dspine_config()
        config = replace(config, target_bindings=("lm_head",))
        model = build_draft_model(config)
        with self.assertRaisesRegex(ValueError, "embed_tokens"):
            build_objective_model(model, frozen=("fusion",))
        self.assertTrue(all(p.requires_grad for p in model.fusion.parameters()))
        build_objective_model(model, frozen=("embed_tokens",))

    def test_capture_shapes_and_teacher_precision(self):
        model = build_draft_model(dflash2_config(), dtype=torch.bfloat16)
        runtime = build_objective_model(model, target_head=nn.Linear(32, 32))
        batch = training_batch(model.config.draft)
        for field in (
            "hidden_states",
            "target_last_hidden_states",
            "mtp_hidden_states",
            "target_logits",
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                runtime(
                    {**batch, field: torch.zeros(1, 8, 32)}, step=0, total_steps=None
                )
        with (
            patch.object(runtime, "objective") as objective,
            patch("specforge.algorithms.objectives.execution.execute_batch"),
        ):
            objective.return_value.diagnostics = None
            runtime(batch, step=0, total_steps=None)
            captured = objective.call_args.args[1]
            self.assertEqual(captured["hidden_states"].dtype, torch.bfloat16)
            self.assertEqual(captured["target_last_hidden_states"].dtype, torch.float32)
            teacher = runtime.predictions(
                torch.zeros(1, 1, 32, dtype=torch.bfloat16),
                captured,
                torch.tensor([[1]]),
                mask=torch.ones(1, 1),
                labels=torch.zeros(1, 1, dtype=torch.long),
                plan=LossPlan(
                    tuple(
                        LossTerm(name=name) for name in runtime.loss_configuration.terms
                    )
                ),
            ).teacher
            self.assertEqual(teacher.values.dtype, torch.float32)
            self.assertEqual(teacher.logits().dtype, torch.float32)

    def test_teacher_projects_records_in_its_own_dtype(self):
        """bf16 target records must not crash a float32 teacher at step one."""
        for architecture in ("DSparkDraftModel", "Eagle3DraftModel"):
            with self.subTest(architecture=architecture):
                config, runtime = build_runtime(architecture)
                batch = training_batch(config)
                records = batch["target_last_hidden_states"].to(torch.bfloat16)
                result = runtime(
                    {**batch, "target_last_hidden_states": records},
                    step=0,
                    total_steps=None,
                )
                self.assertTrue(torch.isfinite(result.loss))

    def test_dspark_stops_at_unsupervised_gap(self):
        config = dspark_config()
        batch = training_batch(config)
        batch["loss_mask"] = torch.tensor([[1, 1, 0, 1, 0, 0, 0, 0, 0]])
        runtime = build_objective_model(
            build_draft_model(config),
            options={"num_anchors": 1},
            target_head=nn.Linear(32, config.vocab_size),
        )
        captured = []

        def prepare(*args, **kwargs):
            blocks = prepare_blocks(*args, **kwargs)
            captured.append(blocks)
            return blocks

        with patch(
            "specforge.algorithms.objectives.protocols.dspark.prepare_blocks",
            side_effect=prepare,
        ):
            result = runtime(batch, step=0, total_steps=None)
        self.assertEqual(captured[0].weights.flatten().tolist(), [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(result.denominator.item(), 1)
        self.assertIn("acc", result.ratios)
        layout = captured[0].layer_inputs[0].attention_layout
        self.assertIsNone(layout.context_blocks.context_window)
        # The spec's block-anchored window reaches the layout the layers attend with.
        windowed = replace(
            config, spec_config=replace(config.spec_config, context_window=2)
        )
        runtime = build_objective_model(
            build_draft_model(windowed),
            options={"num_anchors": 1},
            target_head=nn.Linear(32, config.vocab_size),
        )
        with patch(
            "specforge.algorithms.objectives.protocols.dspark.prepare_blocks",
            side_effect=prepare,
        ):
            self.assertTrue(
                torch.isfinite(runtime(batch, step=0, total_steps=None).loss)
            )
        layout = captured[1].layer_inputs[0].attention_layout
        self.assertEqual(layout.context_blocks.context_window, 2)

    def test_dspark_pre_norm_confidence_matches_under_chunked_checkpointing(self):
        base = dspark_config()
        head = replace(base.spec_config.confidence, input="pre_norm", bias=False)
        config = replace(base, spec_config=replace(base.spec_config, confidence=head))
        torch.manual_seed(0)
        batch = training_batch(config)
        results = []
        for execution in ({"chunk_size": 0}, {"chunk_size": 1, "checkpoint": True}):
            torch.manual_seed(1)
            model = build_draft_model(config)
            with torch.no_grad():
                model.confidence_head.proj.weight.normal_()
            runtime = build_objective_model(
                model,
                options={"num_anchors": 2},
                loss={"execution": execution},
                target_head=nn.Linear(32, config.vocab_size),
            )
            calls, project = [], model.project

            def capture(*args, project=project, calls=calls, **kwargs):
                calls.append(kwargs)
                return project(*args, **kwargs)

            model.project = capture
            result = runtime(batch, step=0, total_steps=None)
            result.loss.backward()
            self.assertTrue(calls and all("pre_norm_hidden" in call for call in calls))
            grads = {
                name: parameter.grad
                for name, parameter in model.named_parameters()
                if parameter.grad is not None
            }
            self.assertGreater(grads["confidence_head.proj.weight"].abs().sum(), 0)
            results.append((result.loss.detach(), grads))
        torch.testing.assert_close(results[0][0], results[1][0], rtol=1e-6, atol=1e-6)
        self.assertEqual(results[0][1].keys(), results[1][1].keys())
        for name, grad in results[0][1].items():
            torch.testing.assert_close(
                results[1][1][name], grad, rtol=1e-5, atol=1e-6, msg=name
            )

    def test_deepseek_v41_shaped_draft_trains_through_the_dspark_objective(self):
        from tests.test_modeling.test_canonical_dspark import deepseek_v41_model_config

        torch.manual_seed(0)
        config = deepseek_v41_model_config()
        model = build_draft_model(config)
        runtime = build_objective_model(
            model,
            options={"num_anchors": 2},
            target_head=nn.Linear(32, config.vocab_size),
        )
        result = runtime(training_batch(config), step=0, total_steps=None)
        self.assertTrue(torch.isfinite(result.loss))
        result.loss.backward()
        for name in ("self_attn.sinks", "attention_connection.fn", "mlp.gate.weight"):
            grad = dict(model.named_parameters())[f"backbone.layers.0.{name}"].grad
            self.assertGreater(grad.abs().sum().item(), 0, name)

    def test_common_loss_and_weighting_keep_selector(self):
        config = dflash2_config()
        runtime = build_objective_model(
            build_draft_model(config),
            options={"num_anchors": 2},
            loss={"terms": {"token": {"kind": "kl"}}},
            weighting={"kind": "exponential", "gamma": 2},
        )
        batch = training_batch(config)
        batch["target_logits"] = torch.randn(1, 9, config.vocab_size)
        captured = capture_projections(runtime.draft_model)
        result = runtime(batch, step=0, total_steps=None)
        result.loss.backward()
        self.assertIn("target_last_hidden_states", runtime.registration.inputs)
        self.assertTrue(
            all(
                p.grad is not None
                for p in runtime.draft_model.candidate_selector.parameters()
            )
        )
        logits = captured[0]["logits"]
        teacher = torch.randn_like(logits)
        expected = torch.nn.functional.kl_div(
            logits.float().log_softmax(-1),
            teacher.float().softmax(-1),
            reduction="none",
        ).sum(-1)
        torch.testing.assert_close(
            runtime.loss_configuration.terms["token"].loss(
                logits, logits.argmax(-1), teacher=teacher
            ),
            expected,
        )
        torch.testing.assert_close(
            runtime.weighting(torch.ones(4), torch.arange(4)),
            torch.exp(-torch.arange(4) / 2),
        )

    def test_eagle_positions_and_full_vocabulary_accuracy(self):
        config = eagle_config()
        model = build_draft_model(config)
        install_mapping(model)
        batch = training_batch(config)
        batch["position_ids"] = torch.arange(9)[None] * 2 + 17
        batch["target_logits"] = torch.zeros(1, 9, config.vocab_size)
        batch["target_logits"][..., 1] = 20  # Outside the even-ID draft vocabulary.
        runtime = build_objective_model(model, options={"ttt_length": 2})
        entries = []
        model.register_forward_pre_hook(lambda m, args: entries.append(args[2][0]))
        result = runtime(batch, step=0, total_steps=None)
        for depth, entry in enumerate(entries):
            torch.testing.assert_close(
                entry.position_ids, batch["position_ids"] + depth
            )
            torch.testing.assert_close(
                entry.attention_layout.query_positions, torch.arange(9)[None] + depth
            )
        # six supervised positions at each depth; acc pools the depths
        for name, supervised in (("acc_0", 6), ("acc_1", 6), ("acc", 12)):
            self.assertEqual(result.ratios[name][0].item(), 0)
            self.assertEqual(result.ratios[name][1].item(), supervised)
        self.assertEqual(result.denominator.item(), 1)
        with self.assertRaisesRegex(ValueError, "unpacked"):
            runtime(
                {**batch, "lengths": torch.tensor([4, 5])}, step=0, total_steps=None
            )

    def test_option_bounds(self):
        for config, options in (
            (peagle_config(), {"down_sample_ratio": 0}),
            (peagle_config(), {"down_sample_ratio": 0.1, "down_sample_ratio_min": 0.2}),
            (dspine_config(), {"candidate_mass_threshold": 1}),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                build_objective_model(build_draft_model(config), options=options)
        with self.assertRaises(ValueError):
            PositionWeighting(kind="exponential")

    def test_dspine_eval_disables_replacement(self):
        config = dspine_config()
        model = build_draft_model(config)
        for name in config.target_bindings:
            model.get_submodule(name).load_target_weight(
                torch.randn(config.vocab_size, config.hidden_size)
            )
        model.initialize_transfer_space()
        runtime = build_objective_model(
            model,
            options={"num_anchors": 1},
            target_head=nn.Linear(32, config.vocab_size),
        )
        model.eval()  # Existing trainers change draft mode, not wrapper mode.
        with patch(
            "torch.rand_like", side_effect=AssertionError("replacement sampled in eval")
        ):
            result = runtime(training_batch(config), step=0, total_steps=None)
        self.assertTrue(torch.isfinite(result.loss))

    def test_registry_agreement(self):
        from specforge.algorithms.objectives import objective_registrations
        from specforge.config.draft.registry import _SPECS
        from specforge.modeling.draft.models.registry import _MODELS

        architectures = {
            architecture
            for registration in objective_registrations().values()
            for architecture in registration.architectures
        }
        self.assertEqual(architectures, set(_SPECS))
        self.assertEqual(architectures, set(_MODELS))

    def test_import_without_optional_kernels(self):
        import subprocess
        import sys

        result = subprocess.run(
            [sys.executable, "-m", "tests.test_algorithms.objective_import_check"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_peagle_excludes_cross_document_labels(self):
        config = peagle_config()
        model = build_draft_model(config)
        install_mapping(model)
        batch = {key: value[:, :6] for key, value in training_batch(config).items()}
        batch.update(
            loss_mask=torch.ones(1, 6),
            attention_mask=torch.ones(1, 6),
            lengths=torch.tensor([3, 3]),
        )
        teacher = torch.zeros(1, 6, config.vocab_size)
        teacher[..., 2] = 10
        batch["target_logits"] = teacher
        captured = capture_projections(model)
        runtime = build_objective_model(model, options={"num_depths": 1})
        result = runtime(batch, step=0, total_steps=None)
        probabilities = teacher[..., model.vocabulary.t2d].softmax(-1)
        ce = -(
            probabilities * captured[0]["logits"].reshape(1, 6, -1).log_softmax(-1)
        ).sum(-1)
        torch.testing.assert_close(result.loss, ce[:, [0, 1, 3, 4]].mean())
        self.assertEqual(result.denominator.item(), 1)

    def test_peagle_only_projects_teacher_once_per_chunk(self):
        from specforge.algorithms.objectives.execution import (
            evaluate_chunks,
            prepare_supervision,
        )
        from specforge.algorithms.objectives.execution_options import LossExecution

        config, runtime = build_runtime("PEagleDraftModel", options={"num_depths": 1})
        batch = training_batch(config)
        (predictions,) = runtime.objective(runtime, batch).predictions
        execution = LossExecution(checkpoint=False, trim=False)
        weighting = PositionWeighting()
        predictions = replace(predictions, plan=LossPlan())
        soft_ce = TokenLoss("soft_ce")
        teacher_tv = TokenLoss("lk_tv", {"target": "teacher"})
        fixed = replace(predictions, denominator=torch.tensor(4.0))
        opaque = replace(predictions, compute=lambda calc: calc.run())
        for p, loss, needs_mass, passes in (
            (predictions, soft_ce, False, 1),
            (predictions, teacher_tv, True, 1),
            (fixed, teacher_tv, True, 2),
            (opaque, soft_ce, True, 2),
        ):
            with self.subTest(loss=loss.kind, custom=p is opaque, fixed=p is fixed):
                supervision = prepare_supervision(p, loss, weighting, execution)
                self.assertEqual(supervision.teacher_mass is not None, needs_mass)
                rows = []
                with runtime.target_head.register_forward_hook(
                    lambda _, args, out: rows.append(out.shape[0])
                ):
                    evaluate_chunks(p, loss, weighting, 1, execution=execution)
                self.assertGreater(p.hidden.shape[0], 1)
                self.assertEqual(sum(rows), passes * p.hidden.shape[0])

    def test_peagle_accuracy_counts_out_of_vocabulary_teacher_tokens(self):
        config = peagle_config()
        model = build_draft_model(config)
        install_mapping(model)
        batch = training_batch(config)
        batch["target_logits"] = torch.zeros(1, 9, config.vocab_size)
        batch["target_logits"][..., 1] = 20  # Outside the even-ID draft vocabulary.
        runtime = build_objective_model(model, options={"num_depths": 1})
        result = runtime(batch, step=0, total_steps=None)
        # the loss skips all six supervised positions; the accuracy misses them
        for name in ("acc_0", "acc"):
            self.assertEqual(result.ratios[name][0].item(), 0)
            self.assertEqual(result.ratios[name][1].item(), 6)

    def test_registered_loss_extends_existing_algorithm(self):
        from specforge.algorithms.objectives import register_loss
        from specforge.algorithms.objectives.losses import _LOSSES

        with patch.dict(_LOSSES):

            @register_loss("custom", requires=("logits", "labels", "teacher_logits"))
            def custom(logits, labels, teacher):
                return (logits.float() - teacher).square().mean(-1)

            config = dflash2_config()
            runtime = build_objective_model(
                build_draft_model(config),
                options={"num_anchors": 1},
                loss={"terms": {"token": {"kind": "custom"}}},
            )
            batch = training_batch(config)
            batch["target_logits"] = torch.randn(1, 9, config.vocab_size)
            runtime(batch, step=0, total_steps=None).loss.backward()
            self.assertIn("target_last_hidden_states", runtime.registration.inputs)
            self.assertTrue(
                all(
                    p.grad is not None
                    for p in runtime.draft_model.candidate_selector.parameters()
                )
            )
            with self.assertRaisesRegex(ValueError, "already registered"):
                register_loss("custom")(custom)

    def test_explicit_weighting_replaces_eagle_default(self):
        config = eagle_config()
        model = build_draft_model(config)
        install_mapping(model)
        batch = training_batch(config)
        batch["target_logits"] = torch.randn(1, 9, config.vocab_size)
        runtime = build_objective_model(model, options={"ttt_length": 3})
        projected = capture_projections(model)
        # the diagnostics would project every depth a second time
        default_loss = runtime(
            batch, step=0, total_steps=None, collect_detailed_metrics=False
        ).loss
        expected = []
        valid = batch["loss_mask"].bool() & batch["attention_mask"].bool()
        for depth, output in enumerate(projected):
            positions = torch.arange(9)[None] + depth + 1
            safe = positions.clamp(max=8)
            mask = (
                valid.gather(1, safe)
                & (positions < 9)
                & model.vocabulary.t2d[
                    batch["target_logits"].argmax(-1).gather(1, safe)
                ]
            )
            teacher = batch["target_logits"][:, safe[0], :][
                ..., model.vocabulary.t2d
            ].softmax(-1)
            logits = output["logits"].reshape(1, 9, -1)
            ce = -(teacher * logits.log_softmax(-1)).sum(-1)
            expected.append((ce * mask).sum() / 9)
        torch.testing.assert_close(
            default_loss, sum(0.8**i * term for i, term in enumerate(expected))
        )
        for weighting in (
            {"kind": "uniform"},
            {"kind": "geometric", "factor": 0.5},
            {"kind": "exponential", "gamma": 2},
        ):
            with self.subTest(weighting=weighting):
                configured = build_objective_model(
                    model, options={"ttt_length": 3}, weighting=weighting
                )
                result = configured(batch, step=0, total_steps=None)
                factors = configured.weighting(torch.ones(3), torch.arange(3))
                torch.testing.assert_close(
                    result.loss, (torch.stack(expected) * factors).sum()
                )

    def test_mtp_rejects_position_weightings(self):
        """MTP proposes one token per position; decay or D-PACE has nothing to act on."""
        for weighting in (
            {"kind": "exponential", "gamma": 1.0},
            {"kind": "geometric", "factor": 0.5},
            {"kind": "dpace"},
        ):
            with self.subTest(weighting=weighting["kind"]):
                with self.assertRaisesRegex(ValueError, "capabilities"):
                    build_runtime("MTPDraftModel", weighting=weighting)
        config, default = build_runtime("MTPDraftModel")
        _, uniform = build_runtime("MTPDraftModel", weighting={"kind": "uniform"})
        batch = training_batch(config)
        torch.testing.assert_close(
            uniform(batch, step=0, total_steps=1).loss,
            default(batch, step=0, total_steps=1).loss,
        )

    def test_eagle_legacy_denominator_is_fp32_under_a_bf16_draft(self):
        config, runtime = build_runtime("Eagle3DraftModel", dtype=torch.bfloat16)
        batch = training_batch(config)
        del batch["mtp_hidden_states"]
        length = 257  # not representable in bf16
        batch["input_ids"] = torch.arange(length)[None] % config.vocab_size
        for key in ("loss_mask", "attention_mask"):
            batch[key] = torch.ones(1, length, dtype=torch.long)
        for key in ("hidden_states", "target_last_hidden_states"):
            batch[key] = torch.randn(1, length, batch[key].shape[-1])
        batch["hidden_states"] = batch["hidden_states"].to(torch.bfloat16)
        predictions = next(runtime.objective.rollout(runtime, batch))
        self.assertEqual(predictions.denominator.dtype, torch.float32)
        self.assertEqual(predictions.denominator.item(), length)

    def test_accuracy_counts_supervised_positions_unweighted(self):
        """Position weights shape the loss, not acc, which picks the best checkpoint."""
        logits = torch.full((1, 3, 5), -5.0)
        logits[0, 0, 4] = logits[0, 1, 1] = logits[0, 2, 2] = 5.0
        predictions = Predictions(
            hidden=torch.zeros(1, 3, 2),
            projection=Projection(lambda hidden: {"logits": logits}),
            mask=torch.ones(1, 3),
            positions=torch.tensor([[0, 1, 2]]),
            labels=torch.tensor([[3, 1, 2]]),
        )
        for weighting in (
            PositionWeighting(kind="uniform"),
            PositionWeighting(kind="exponential", gamma=1.0),
            PositionWeighting(kind="geometric", factor=0.5),
        ):
            with self.subTest(weighting=weighting.kind):
                correct, total = evaluate_predictions(
                    predictions, TokenLoss(), weighting
                ).ratios["acc"]
                self.assertEqual((correct.item(), total.item()), (2.0, 3.0))

    def test_explicit_selection_rejects_options_it_would_ignore(self):
        build_runtime("DSpineDraftModel", weighting={"kind": "uniform"})
        build_runtime("DSparkDraftModel", loss={"terms": {"token": {"kind": "kl"}}})
        build_runtime(
            "DSpineDraftModel",
            options={},
            loss={
                "terms": {
                    "token": {"kind": "kl"},
                    "refinement": {"options": {"ce_weight": 0.2, "l1_weight": 1 - 0.2}},
                }
            },
        )
        build_runtime(
            "DFlashDraftModel",
            options={"loss_decay_gamma": None},
            weighting={"kind": "uniform"},
        )
        uniform = {"weighting": {"kind": "uniform"}}
        for architecture, options, selection in (
            ("DFlashDraftModel", {"loss_decay_gamma": 7.0}, uniform),
            ("DSpineDraftModel", {"loss_decay_gamma": 7.0}, uniform),
            ("Eagle3DraftModel", {"depth_decay": 0.1}, uniform),
        ):
            with self.subTest(architecture=architecture, options=options):
                with self.assertRaisesRegex(ValueError, next(iter(options))):
                    build_runtime(architecture, options=options, **selection)

    def test_dspark_zero_confidence_weight_freezes_the_head(self):
        _, runtime = build_runtime(
            "DSparkDraftModel",
            options={},
            loss={"terms": {"confidence": {"coefficient": 0.0}}},
        )
        head = runtime.draft_model.confidence_head
        self.assertFalse(any(p.requires_grad for p in head.parameters()))
        self.assertEqual(runtime.frozen_parameters, ("confidence_head",))
        config = dspark_config(confidence=False)
        model = build_draft_model(config)
        for name in config.target_bindings:
            model.get_submodule(name).load_target_weight(
                torch.randn(config.vocab_size, config.hidden_size)
            )
        runtime = build_objective_model(
            model, options={}, loss={"terms": {"confidence": {"coefficient": 0.0}}}
        )
        self.assertEqual(runtime.frozen_parameters, ())
        from specforge.algorithms.objectives.configuration import LossDefinition

        misspelled = property(
            lambda objective: {
                "token": LossDefinition(objective.default_loss),
                "confidence": LossDefinition(TokenLoss("bce"), 0, ("confidence_haed",)),
            }
        )
        with patch.object(DSparkObjective, "loss_terms", misspelled):
            with self.assertRaisesRegex(ValueError, "confidence_haed"):
                build_runtime("DSparkDraftModel")

    def test_dspark_projection_requires_integer_predecessors(self):
        config = dspark_config()
        model = build_draft_model(config)
        slots = config.spec_config.protocol.num_model_slots
        hidden = torch.zeros(1, slots, config.hidden_size)
        for predecessors in (None, torch.zeros(1, slots)):
            with self.assertRaisesRegex(ValueError, "predecessor_ids"):
                model.project(hidden, predecessor_ids=predecessors)

    def test_peagle_accepts_two_dimensional_document_lengths(self):
        config = peagle_config()
        losses = []
        for lengths in (torch.tensor([3, 3]), torch.tensor([[3, 3]])):
            torch.manual_seed(0)
            model = build_draft_model(config)
            install_mapping(model)
            batch = {k: v[:, :6] for k, v in training_batch(config).items()}
            batch.update(
                loss_mask=torch.ones(1, 6),
                attention_mask=torch.ones(1, 6),
                lengths=lengths,
                target_logits=torch.randn(1, 6, config.vocab_size),
            )
            runtime = build_objective_model(model, options={"num_depths": 1})
            losses.append(runtime(batch, step=0, total_steps=None).loss)
        torch.testing.assert_close(losses[0], losses[1])

    def test_peagle_dpace_balances_each_packed_document(self):
        config = peagle_config()
        model = build_draft_model(config)
        install_mapping(model)
        batch = {k: v[:, :6] for k, v in training_batch(config).items()}
        teacher = torch.zeros(1, 6, config.vocab_size)
        teacher[..., 2] = 10
        batch.update(
            loss_mask=torch.ones(1, 6),
            attention_mask=torch.ones(1, 6),
            lengths=torch.tensor([3, 3]),
            target_logits=teacher,
        )
        runtime = build_objective_model(
            model, options={"num_depths": 1}, weighting={"kind": "dpace"}
        )
        result = runtime(batch, step=0, total_steps=None)
        self.assertEqual(result.denominator.item(), 2)

    def test_runtime_keeps_the_resolved_named_loss(self):
        _, dspark = build_runtime(
            "DSparkDraftModel",
            options={},
            loss={"terms": {"token": {"options": {"ce_weight": 0.3}}}},
        )
        self.assertEqual(
            dspark.loss_configuration.terms["token"].loss,
            TokenLoss(kind="ce_l1", options={"ce_weight": 0.3, "l1_weight": 0.9}),
        )
        _, eagle = build_runtime("Eagle3DraftModel")
        self.assertEqual(
            eagle.loss_configuration.terms["token"].loss, TokenLoss(kind="soft_ce")
        )

    def test_protocols_declare_their_default_weighting(self):
        _, dflash = build_runtime("DFlashDraftModel", options={"loss_decay_gamma": 2.0})
        self.assertEqual(
            dflash.weighting, PositionWeighting(kind="exponential", gamma=2.0)
        )
        _, dspine = build_runtime("DSpineDraftModel")
        self.assertEqual(
            dspine.weighting, PositionWeighting(kind="exponential", gamma=7.0)
        )
        _, mtp = build_runtime("MTPDraftModel")
        self.assertEqual(mtp.weighting, PositionWeighting())

    def test_window_statistic_cannot_take_a_keyword_of_the_forward(self):
        from specforge.algorithms.objectives.registry import WindowStatistic

        for name in (
            "prepass",
            "step",
            "total_steps",
            "batch",
            "collect_detailed_metrics",
        ):
            with self.subTest(argument=name):
                with self.assertRaisesRegex(ValueError, "takes that keyword itself"):
                    WindowStatistic(ratio_name="ce", argument_name=name)
        WindowStatistic(ratio_name="ce", argument_name="alignment_ce")

    def test_statistic_argument_is_given_in_every_call(self):
        """Zero in a prepass, the pooled ratio in a replay, None otherwise."""
        _, dspine = build_runtime("DSpineDraftModel")
        self.assertEqual(dspine.replay_arguments({}), {"alignment_ce": None})
        prepass = dspine.replay_arguments({}, prepass=True)["alignment_ce"]
        self.assertEqual((prepass.item(), prepass.requires_grad), (0.0, False))
        sums = {"alignment_ce": torch.tensor([768.0, 257.0])}
        replay = dspine.replay_arguments(sums)["alignment_ce"]
        self.assertEqual(replay.item(), (torch.tensor(768.0) / 257).item())
        empty = {"alignment_ce": torch.tensor([3.0, 0.0])}
        self.assertEqual(dspine.replay_arguments(empty)["alignment_ce"].item(), 3.0)
        # An objective without a statistic takes no such argument.
        _, dflash = build_runtime("DFlashDraftModel")
        self.assertEqual(dflash.replay_arguments({}), {})
        self.assertEqual(dflash.replay_arguments({}, prepass=True), {})

    def test_dspark_exports_window_loss_terms_without_microstep_collectives(self):
        """DSpark pools token denominators once per optimizer window, like DFlash."""
        config, runtime = build_runtime("DSparkDraftModel")
        batch = training_batch(config)
        with patch(
            "torch.distributed.all_reduce",
            side_effect=AssertionError("micro-step forward must not all_reduce"),
        ):
            torch.manual_seed(3)
            result = runtime(batch, step=0, total_steps=1)
        self.assertEqual(runtime.registration.training.reduction, "window")
        self.assertEqual(result.terms, ())
        self.assertGreater(result.denominator.item(), 1)
        self.assertFalse(result.denominator.requires_grad)
        torch.testing.assert_close(
            result.numerator / result.denominator, result.loss, rtol=0, atol=0
        )

        # A rank with zero supervised tokens in one micro-step stays finite;
        # only the reduced optimizer-window denominator must be positive.
        empty_raw = {
            k: v
            for k, v in batch.items()
            if k not in ("anchors", "anchor_keep", "anchor_capacity")
        }
        empty_raw["loss_mask"] = torch.zeros_like(batch["loss_mask"])
        empty_batch = {
            **empty_raw,
            **runtime.host_inputs(empty_raw, sample_ids=["s0"], epoch=0),
        }
        runtime.zero_grad(set_to_none=True)
        empty_result = runtime(empty_batch, step=0, total_steps=1)
        self.assertEqual(empty_result.denominator.item(), 0)
        self.assertEqual(empty_result.numerator.item(), 0)
        self.assertEqual(empty_result.loss.item(), 0)
        empty_result.numerator.backward()
        self.assertTrue(
            all(
                torch.isfinite(param.grad).all()
                for param in runtime.draft_model.parameters()
                if param.grad is not None
            )
        )

        # A protocol whose batches contradict its declaration is refused where
        # both are in hand, in evaluation as well.
        registration = runtime.registration
        runtime.registration = replace(
            registration,
            training=replace(registration.training, reduction="microbatch"),
        )
        for mode in (runtime.train, runtime.eval):
            mode()
            with self.assertRaisesRegex(
                ValueError,
                "declares the 'microbatch' reduction and returned a 'tokens'",
            ):
                runtime(batch, step=0, total_steps=1)
        runtime.registration = registration
        runtime.eval()
        torch.manual_seed(3)
        with torch.no_grad():
            evaluated = runtime(batch, step=0, total_steps=1)
        self.assertEqual(evaluated.terms, ())
        self.assertEqual(evaluated.denominator.item(), result.denominator.item())

    def test_dspark_runner_normalizes_by_optimizer_window_token_count(self):
        import copy

        from specforge.runtime.contracts import TrainBatch
        from specforge.training.backend import FSDPTrainingBackend, ParallelConfig
        from specforge.training.contracts import EPOCH_METADATA_KEY, StepContext
        from specforge.training.program import program_spec
        from specforge.training.runner import DataParallelRunner

        config, trained = build_runtime(
            "DSparkDraftModel", dtype=torch.float64, options={"num_anchors": 4}
        )
        trained.anchor_sampling = "host"
        reference = copy.deepcopy(trained)
        backend = FSDPTrainingBackend(
            ParallelConfig(),
            optimizer_factory=lambda module: torch.optim.SGD(
                [p for p in module.parameters() if p.requires_grad], lr=1.0
            ),
        )
        backend.prepare_model(trained, wrap=False)
        runner = DataParallelRunner(trained, backend, program_spec(trained))

        dense_tensors = {
            k: (v.double() if v.is_floating_point() else v.clone())
            for k, v in training_batch(config).items()
            if k not in ("anchors", "anchor_keep")
        }
        sparse_tensors = {k: v.clone() for k, v in dense_tensors.items()}
        sparse_tensors["loss_mask"][:, 4:] = 0

        ctx = StepContext(global_step=0, total_steps=10, accumulation_steps=2)
        initial_weights = {
            name: param.detach().clone()
            for name, param in trained.draft_model.named_parameters()
            if param.requires_grad
        }
        with (
            patch("torch.distributed.is_available", return_value=True),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_world_size", return_value=1),
            patch("torch.distributed.all_reduce") as mocked_reduce,
        ):
            self.assertIsNone(
                runner.forward_backward(
                    TrainBatch(
                        ["s0"],
                        "dspark",
                        dense_tensors,
                        metadata={EPOCH_METADATA_KEY: 0},
                    ),
                    ctx,
                    is_boundary=False,
                )
            )
            self.assertEqual(mocked_reduce.call_count, 0)
            pending = runner.forward_backward(
                TrainBatch(
                    ["s1"],
                    "dspark",
                    sparse_tensors,
                    metadata={EPOCH_METADATA_KEY: 0},
                ),
                ctx,
                is_boundary=True,
            )
            self.assertIsNotNone(pending)
            runner.apply_step(pending)

        numerators, denominators = [], []
        for index, raw in enumerate((dense_tensors, sparse_tensors)):
            prepared = {
                **raw,
                **reference.host_inputs(raw, sample_ids=[f"s{index}"], epoch=0),
            }
            out = reference(
                prepared, step=0, total_steps=10, collect_detailed_metrics=True
            )
            numerators.append(out.numerator)
            denominators.append(out.denominator)
        self.assertNotEqual(denominators[0].item(), denominators[1].item())
        (sum(numerators) / sum(denominators)).backward()

        for name, ref_param in reference.draft_model.named_parameters():
            if not ref_param.requires_grad:
                continue
            actual_grad = (
                initial_weights[name]
                - dict(trained.draft_model.named_parameters())[name].detach()
            )
            torch.testing.assert_close(
                actual_grad, ref_param.grad, rtol=1e-6, atol=1e-7, msg=name
            )

    def test_media_capable_block_objectives_isolate_unsupervised_placeholder_embeddings(
        self,
    ):
        """Supervised block losses must have zero gradient wrt placeholder token embeddings."""
        from specforge.config.draft.architecture.dspark import MarkovHeadSpec
        from tests.test_algorithms.test_objectives import domino_config

        configs = [
            next(c for c in configurations() if c.architecture == "DFlashDraftModel"),
            dflash2_config(),
            domino_config(shifted=False),
            domino_config(shifted=True),
            dspark_config(),
            replace(
                dspark_config(),
                spec_config=replace(
                    dspark_config().spec_config,
                    markov=MarkovHeadSpec(type="rnn", rank=8),
                ),
            ),
        ]
        for idx, config in enumerate(configs):
            with self.subTest(idx=idx, architecture=config.architecture):
                torch.manual_seed(0)
                model = build_draft_model(config)
                probe_embed = nn.Parameter(
                    torch.randn(config.vocab_size, config.hidden_size)
                )
                probe_head = nn.Parameter(
                    torch.randn(config.vocab_size, config.hidden_size)
                )
                if "embed_tokens" in config.target_bindings:
                    model.embed_tokens.load_target_weight(probe_embed)
                    model.embed_tokens.weight.requires_grad_(True)
                if "lm_head" in config.target_bindings:
                    model.lm_head.load_target_weight(probe_head)

                batch = training_batch(config)
                seq_len = max(12, batch["input_ids"].shape[1])
                placeholder_id = config.vocab_size - 3
                input_ids = torch.full((1, seq_len), 2, dtype=torch.long)
                # Turn 1 reply [1..3] (supervised), Turn 2 media prompt [3..5] (unsupervised placeholder),
                # Turn 2 reply [5..seq_len] (supervised): blocks anchored at 1 or 2 span across the gap.
                input_ids[0, 3:5] = placeholder_id
                loss_mask = torch.zeros((1, seq_len), dtype=torch.long)
                loss_mask[0, 1:3] = 1
                loss_mask[0, 5:] = 1
                hidden_dim = batch["hidden_states"].shape[-1]
                last_dim = batch["target_last_hidden_states"].shape[-1]
                multi_turn_batch = {
                    "input_ids": input_ids,
                    "attention_mask": torch.ones_like(input_ids),
                    "loss_mask": loss_mask,
                    "hidden_states": torch.randn(1, seq_len, hidden_dim),
                    "target_last_hidden_states": torch.randn(1, seq_len, last_dim),
                }
                runtime = build_objective_model(
                    model,
                    options={"num_anchors": 4},
                    target_head=nn.Linear(last_dim, config.vocab_size, bias=False),
                    has_media=True,
                )
                result = runtime(multi_turn_batch, step=1, total_steps=10)
                self.assertGreater(result.denominator.item(), 0)
                result.loss.backward()

                embed_grad = model.embed_tokens.weight.grad
                if embed_grad is not None:
                    self.assertEqual(embed_grad[placeholder_id].abs().max().item(), 0.0)
                if (
                    hasattr(model, "candidate_selector")
                    and model.candidate_selector is not None
                ):
                    sel_grad = model.candidate_selector.predecessor_codebook.grad
                    if sel_grad is not None:
                        self.assertEqual(
                            sel_grad[placeholder_id].abs().max().item(), 0.0
                        )
                if hasattr(model, "markov_head") and model.markov_head is not None:
                    markov_grad = model.markov_head.markov_w1.weight.grad
                    if markov_grad is not None:
                        self.assertEqual(
                            markov_grad[placeholder_id].abs().max().item(), 0.0
                        )

        eagle_model = build_draft_model(eagle_config())
        with self.assertRaisesRegex(ValueError, "does not support prompts with media"):
            build_objective_model(eagle_model, has_media=True)
