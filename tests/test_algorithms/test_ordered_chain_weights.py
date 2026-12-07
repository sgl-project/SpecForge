"""Whole-block D-PACE fast path agrees with generic chain weighting."""

import unittest
import warnings
from dataclasses import replace
from unittest.mock import Mock, patch

import torch
from torch import nn

from specforge.algorithms.objectives.chain import OrderedChainWeighting
from specforge.algorithms.objectives.execution import (
    _ordered_chain_weighting,
    chain_statistics,
    chain_weights,
    execute_batch,
    project_predictions,
)
from specforge.algorithms.objectives.execution_options import LossExecution
from specforge.algorithms.objectives.implementations.registry import ExecutionSelection
from specforge.algorithms.objectives.losses import PositionWeighting, TokenLoss
from specforge.algorithms.objectives.plan import LossPlan, LossTerm
from specforge.algorithms.objectives.predictions import (
    OrderedUnitChains,
    PredictionBatch,
    Predictions,
    Teacher,
)
from specforge.algorithms.objectives.projection import Projection
from tests.test_algorithms.test_objective_contracts import build_runtime
from tests.test_algorithms.test_objectives import training_batch


def make_prediction(*, kind="ce", device="cpu", dtype=torch.float32, stochastic=False):
    """Create uneven valid-anchor counts, leading gaps, and wholly empty blocks."""
    torch.manual_seed(19)
    units, slots, width, vocab = 8, 4, 5, 13
    hidden = torch.randn(
        units, slots, width, device=device, dtype=dtype, requires_grad=True
    )
    head = nn.Linear(width, vocab, device=device, dtype=dtype)
    confidence = nn.Linear(width, 1, device=device, dtype=dtype)
    teacher = torch.randn(units, slots, vocab, device=device, dtype=dtype)
    labels = torch.randint(vocab, (units, slots), device=device)
    mask = torch.tensor(
        [
            [0, 1, 1, 0],  # valid chain with a masked leading slot
            [0, 0, 0, 0],  # empty block inside sequence 0
            [1, 0, 1, 1],  # a hole leaves its prefix unchanged
            [0, 0, 0, 0],  # sequence 0 has two valid units, not three
            [0, 1, 0, 0],  # sequence 1 has one valid unit
            [0, 0, 0, 0],
            [0, 0, 0, 0],  # sequence 2 contributes no valid sequence denominator
            [0, 0, 0, 0],  # trailing empty block / incomplete final chunks
        ],
        device=device,
        dtype=dtype,
    )
    units_ids = torch.arange(units, device=device)
    sequence = torch.tensor([0, 0, 0, 1, 1, 2, 2, 2], device=device, dtype=torch.long)

    def project(value):
        if stochastic:
            value = value + 0.01 * torch.randn_like(value)
        output = {"logits": head(value)}
        if kind == "ce_l1_confidence":
            output["confidence_scores"] = confidence(value).squeeze(-1)
        return output

    plan = LossPlan()
    compute = None
    default_loss = TokenLoss("ce" if kind == "ce_l1_confidence" else kind)
    if kind == "ce_l1_confidence":

        def compute(calc):
            calc.run((0,))
            scores = calc.outputs()["confidence_scores"]
            with torch.no_grad():
                acceptance = (1 - calc.statistics[0]["teacher_l1"] / 2).clamp(0, 1)
            calc.add(1, calc.evaluate_term(1, scores, acceptance).values)

        plan = LossPlan((LossTerm(), LossTerm("confidence", loss=TokenLoss("bce"))))
        default_loss = TokenLoss("ce_l1", {"ce_weight": 0.2, "l1_weight": 0.8})
    prediction = Predictions(
        hidden=hidden,
        projection=Projection(project),
        mask=mask,
        positions=torch.arange(slots, device=device).expand(units, slots),
        chain_ids=units_ids[:, None].expand(units, slots),
        sequence_ids=sequence[:, None].expand(units, slots),
        labels=labels,
        teacher=Teacher(teacher),
        plan=plan,
        compute=compute,
        default_loss=default_loss,
        ordered_unit_chains=OrderedUnitChains(3),
    )
    parameters = {"hidden": hidden, "head.weight": head.weight, "head.bias": head.bias}
    if kind == "ce_l1_confidence":
        parameters.update(
            {"confidence.weight": confidence.weight, "confidence.bias": confidence.bias}
        )
    return prediction, parameters


def run_prediction(
    prediction,
    parameters,
    weighting,
    *,
    fast,
    chunk_size=3,
    checkpoint=False,
    fused=False,
    seed=101,
):
    """Run one realization and preserve all loss/gradient/RNG evidence."""
    for parameter in parameters.values():
        parameter.grad = None
    p = replace(
        prediction,
        ordered_unit_chains=prediction.ordered_unit_chains if fast else None,
    )
    if p.hidden.is_cuda:
        torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = execute_batch(
            PredictionBatch((p,)),
            p.default_loss,
            weighting,
            training=True,
            execution=LossExecution(
                chunk_size=chunk_size, checkpoint=checkpoint, fused=fused
            ),
        )
    output = {
        "loss": result.loss.detach().clone(),
        "denominator": result.denominator.detach().clone(),
        "ratios": {
            name: tuple(value.detach().clone() for value in pair)
            for name, pair in result.ratios.items()
        },
        "rng": torch.get_rng_state().clone(),
    }
    if p.hidden.is_cuda:
        output["cuda_rng"] = torch.cuda.get_rng_state().clone()
    result.loss.backward()
    output["grads"] = {
        name: None if parameter.grad is None else parameter.grad.detach().clone()
        for name, parameter in parameters.items()
    }
    output["backward_rng"] = torch.get_rng_state().clone()
    if p.hidden.is_cuda:
        output["backward_cuda_rng"] = torch.cuda.get_rng_state().clone()
    return output


def assert_realization_close(test, actual, expected, *, rtol, atol):
    test.assertEqual(actual.keys(), expected.keys())
    test.assertEqual(actual["grads"].keys(), expected["grads"].keys())
    for key in ("loss", "denominator"):
        torch.testing.assert_close(actual[key], expected[key], rtol=rtol, atol=atol)
    test.assertEqual(actual["ratios"].keys(), expected["ratios"].keys())
    for name in actual["ratios"]:
        torch.testing.assert_close(
            actual["ratios"][name], expected["ratios"][name], rtol=rtol, atol=atol
        )
    for name in actual["grads"]:
        test.assertIs(
            actual["grads"][name] is None, expected["grads"][name] is None, name
        )
        if actual["grads"][name] is not None:
            torch.testing.assert_close(
                actual["grads"][name],
                expected["grads"][name],
                rtol=rtol,
                atol=atol,
                msg=lambda message, name=name: f"{name}: {message}",
            )
    for key in ("rng", "backward_rng", "cuda_rng", "backward_cuda_rng"):
        if key in actual:
            test.assertTrue(torch.equal(actual[key], expected[key]), key)


class OrderedChainWeightTest(unittest.TestCase):
    def test_weights_denominator_loss_grads_and_rng_match_generic(self):
        for kind in ("ce", "ce_l1_confidence"):
            prediction, parameters = make_prediction(kind=kind)
            for mode in (
                "dpace",
                "dpace-cumulative-confidence-only",
                "dpace-continuation-value-only",
            ):
                for chunk_size, checkpoint in ((0, False), (3, False), (3, True)):
                    with self.subTest(
                        kind=kind,
                        mode=mode,
                        chunk_size=chunk_size,
                        checkpoint=checkpoint,
                    ):
                        weighting = PositionWeighting(mode, alpha=0.3)
                        generic = run_prediction(
                            prediction,
                            parameters,
                            weighting,
                            fast=False,
                            chunk_size=chunk_size,
                            checkpoint=checkpoint,
                        )
                        seen = []
                        original = OrderedChainWeighting.weights
                        test = self

                        def capture(self, cross_entropy, mask):
                            weights = original(self, cross_entropy, mask)
                            test.assertFalse(weights.requires_grad)
                            seen.append(weights.detach().clone())
                            return weights

                        with patch.object(
                            OrderedChainWeighting, "weights", new=capture
                        ):
                            fast = run_prediction(
                                prediction,
                                parameters,
                                weighting,
                                fast=True,
                                chunk_size=chunk_size,
                                checkpoint=checkpoint,
                            )
                        self.assertTrue(seen)
                        forward_chunks = 1 if chunk_size == 0 else 3
                        self.assertEqual(
                            len(seen), forward_chunks * (2 if checkpoint else 1)
                        )
                        actual_weights = torch.cat(seen[:forward_chunks]).flatten()
                        if checkpoint:
                            replayed = list(reversed(seen[forward_chunks:]))
                            for forward, replay in zip(seen[:forward_chunks], replayed):
                                torch.testing.assert_close(forward, replay)
                        with torch.no_grad():
                            projected = project_predictions(
                                prediction, prediction.default_loss, weighting
                            )
                            statistics = chain_statistics(projected, weighting)
                            [(expected_weights, expected_denominator)] = chain_weights(
                                [prediction], [statistics], weighting
                            )
                        torch.testing.assert_close(
                            actual_weights,
                            expected_weights,
                            rtol=3e-5,
                            atol=3e-7,
                        )
                        torch.testing.assert_close(
                            fast["denominator"], expected_denominator.sum()
                        )
                        self.assertEqual(fast["denominator"].item(), 2.0)
                        assert_realization_close(
                            self, fast, generic, rtol=5e-4, atol=8e-6
                        )

    def test_stochastic_projection_forward_and_checkpoint_rng_match(self):
        prediction, parameters = make_prediction(stochastic=True)
        weighting = PositionWeighting("dpace", alpha=0.3)
        for checkpoint in (False, True):
            with self.subTest(checkpoint=checkpoint):
                generic = run_prediction(
                    prediction,
                    parameters,
                    weighting,
                    fast=False,
                    chunk_size=3,
                    checkpoint=checkpoint,
                )
                fast = run_prediction(
                    prediction,
                    parameters,
                    weighting,
                    fast=True,
                    chunk_size=3,
                    checkpoint=checkpoint,
                )
                assert_realization_close(self, fast, generic, rtol=5e-4, atol=8e-6)

    def test_fast_path_has_no_projection_or_chain_statistics_prepass(self):
        base, parameters = make_prediction()
        weighting = PositionWeighting("dpace", alpha=0.3)
        for chunk_size in (0, 3):
            for checkpoint in (False, True):
                if chunk_size == 0 and checkpoint:
                    continue
                counts = []
                for fast in (False, True):
                    calls = Mock(wraps=base.projection.project)
                    p = replace(
                        base,
                        projection=Projection(calls),
                        ordered_unit_chains=base.ordered_unit_chains if fast else None,
                    )
                    with (
                        patch(
                            "specforge.algorithms.objectives.execution.chain_statistics",
                            wraps=chain_statistics,
                        ) as statistics,
                        patch(
                            "specforge.algorithms.objectives.execution.chain_weights",
                            wraps=chain_weights,
                        ) as generic_weights,
                    ):
                        result = execute_batch(
                            PredictionBatch((p,)),
                            TokenLoss("ce"),
                            weighting,
                            training=True,
                            execution=LossExecution(
                                chunk_size=chunk_size,
                                checkpoint=checkpoint,
                                fused=False,
                            ),
                        )
                    chunks = 1 if chunk_size == 0 else 3
                    expected_forward = chunks if fast or not chunk_size else 2 * chunks
                    self.assertEqual(calls.call_count, expected_forward)
                    self.assertEqual(statistics.call_count, 0 if fast else chunks)
                    self.assertEqual(generic_weights.call_count, 0 if fast else 1)
                    if checkpoint:
                        result.loss.backward()
                        self.assertEqual(calls.call_count, expected_forward + chunks)
                    counts.append(calls.call_count)
                if chunk_size:
                    self.assertLess(counts[1], counts[0])
                else:
                    self.assertEqual(counts[1], counts[0])

    def test_term_overrides_cannot_enter_fast_path(self):
        base, _ = make_prediction()
        original = base.plan.terms[0]
        terms = (
            replace(original, weighting=PositionWeighting()),
            replace(original, mask=torch.ones_like(base.mask)),
            replace(original, denominator=torch.tensor(2.0)),
            replace(original, reduction="scalar"),
        )
        for term in terms:
            with self.subTest(
                weighting=term.weighting,
                mask=term.mask is not None,
                denominator=term.denominator,
                reduction=term.reduction,
            ):
                p = replace(base, plan=LossPlan((term,)))
                self.assertIsNone(
                    _ordered_chain_weighting(
                        [p],
                        TokenLoss("ce"),
                        PositionWeighting("dpace"),
                        LossExecution(fused=False),
                    )
                )

    def test_empty_prediction_keeps_connected_zero_gradients(self):
        base, parameters = make_prediction()
        empty = base.select(slice(0, 0))
        for fast in (False, True):
            result = execute_batch(
                PredictionBatch(
                    (
                        replace(
                            empty,
                            ordered_unit_chains=(
                                empty.ordered_unit_chains if fast else None
                            ),
                        ),
                    )
                ),
                TokenLoss("ce"),
                PositionWeighting("dpace"),
                training=True,
                execution=LossExecution(chunk_size=3, fused=False),
            )
            self.assertEqual(result.loss.item(), 0.0)
            self.assertEqual(result.denominator.item(), 0.0)
            result.loss.backward()
            for parameter in parameters.values():
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                parameter.grad = None

    def test_ineligible_contracts_use_generic_chain_weights(self):
        base, _ = make_prediction()
        cases = {
            "missing unit-chain declaration": (
                replace(base, ordered_unit_chains=None),
                TokenLoss("ce"),
                PositionWeighting("dpace"),
            ),
            "D-PAL": (
                base,
                TokenLoss("ce"),
                PositionWeighting("dpal"),
            ),
            "non raw-CE loss": (
                base,
                TokenLoss("soft_ce"),
                PositionWeighting("dpace"),
            ),
            "joint CE group": (
                replace(
                    base,
                    plan=LossPlan((LossTerm(), LossTerm()), joint_groups=((0, 1),)),
                ),
                TokenLoss("ce"),
                PositionWeighting("dpace"),
            ),
            "draft-to-target mapping": (
                replace(base, draft_to_target=torch.zeros(13, dtype=torch.long)),
                TokenLoss("ce"),
                PositionWeighting("dpace"),
            ),
        }
        for name, (prediction, loss, weighting) in cases.items():
            with (
                self.subTest(name=name),
                patch(
                    "specforge.algorithms.objectives.execution.chain_weights",
                    wraps=chain_weights,
                ) as generic,
            ):
                execute_batch(
                    PredictionBatch((prediction,)),
                    loss,
                    weighting,
                    training=False,
                    execution=LossExecution(chunk_size=3, fused=False),
                )
                generic.assert_called_once()

        # Even if individual depth sets carry block metadata, chains spanning
        # prediction sets retain generic sequence/position canonicalization.
        depths = [replace(base, positions=base.positions + offset) for offset in (0, 4)]
        with patch(
            "specforge.algorithms.objectives.execution.chain_weights",
            wraps=chain_weights,
        ) as generic:
            execute_batch(
                PredictionBatch(depths),
                TokenLoss("ce"),
                PositionWeighting("dpace"),
                training=False,
                execution=LossExecution(chunk_size=3, fused=False),
            )
        generic.assert_called_once()

    def test_vocab_mapping_uses_generic_chain_weights(self):
        base, _ = make_prediction()
        vocab_mask = torch.ones(15, dtype=torch.bool)
        vocab_mask[[3, 8, 14]] = False
        target = torch.randn(8, 4, 15)
        p = replace(
            base,
            teacher=Teacher(target),
            vocab_mask=vocab_mask,
            requires=frozenset({"teacher_logits"}),
        )
        with patch(
            "specforge.algorithms.objectives.execution.chain_weights",
            wraps=chain_weights,
        ) as generic:
            execute_batch(
                PredictionBatch((p,)),
                TokenLoss("ce"),
                PositionWeighting("dpace"),
                training=False,
                execution=LossExecution(chunk_size=3, fused=False),
            )
        generic.assert_called_once()


class NativeBlockRuntimeTest(unittest.TestCase):
    @staticmethod
    def _run(runtime, batch, fast, *, chunk_size, checkpoint, fused, detailed=False):
        original = runtime.block_predictions
        projectors = []

        def predictions(*args, **kwargs):
            p = original(*args, **kwargs)
            p = p if fast else replace(p, ordered_unit_chains=None)
            projector = Mock(wraps=p.projection.project)
            projectors.append(projector)
            return replace(p, projection=replace(p.projection, project=projector))

        runtime.zero_grad(set_to_none=True)
        runtime.loss_implementations = ExecutionSelection()
        if batch["input_ids"].is_cuda:
            torch.cuda.manual_seed_all(71)
        torch.manual_seed(71)
        with (
            patch.object(runtime, "block_predictions", side_effect=predictions),
            patch(
                "specforge.algorithms.objectives.execution.chain_weights",
                wraps=chain_weights,
            ) as generic_chain_weights,
        ):
            result = runtime(
                batch,
                step=0,
                total_steps=1,
                collect_detailed_metrics=detailed,
            )
        values = {
            "loss": result.loss.detach().float(),
            "denominator": result.denominator.detach().float(),
            "ratios": {
                name: tuple(value.detach().float() for value in pair)
                for name, pair in result.ratios.items()
            },
            "kernels": dict(runtime.loss_implementations.names),
            "forward_projections": sum(
                projector.call_count for projector in projectors
            ),
            "chain_weight_calls": generic_chain_weights.call_count,
            "detailed": detailed,
            "grads": {},
        }
        values["forward_rng"] = torch.get_rng_state().clone()
        if batch["input_ids"].is_cuda:
            values["cuda_rng"] = torch.cuda.get_rng_state().clone()
        result.loss.backward()
        values["total_projections"] = sum(
            projector.call_count for projector in projectors
        )
        values["grads"] = {
            name: None if p.grad is None else p.grad.detach().float().clone()
            for name, p in runtime.draft_model.named_parameters()
        }
        values["rng"] = torch.get_rng_state().clone()
        if batch["input_ids"].is_cuda:
            values["backward_cuda_rng"] = torch.cuda.get_rng_state().clone()
        return values

    def _assert_native_pair(self, outputs, *, bf16, main_fast, chunked, detailed):
        generic, fast = outputs
        self.assertEqual(generic["kernels"], fast["kernels"])
        tolerance = dict(rtol=0.025, atol=3e-4) if bf16 else dict(rtol=6e-4, atol=1e-5)
        for key in ("loss", "denominator"):
            torch.testing.assert_close(generic[key], fast[key], **tolerance)
        self.assertEqual(generic["ratios"].keys(), fast["ratios"].keys())
        for name in generic["ratios"]:
            torch.testing.assert_close(
                generic["ratios"][name], fast["ratios"][name], **tolerance
            )
        self.assertEqual(generic["grads"].keys(), fast["grads"].keys())
        for name in generic["grads"]:
            first, second = generic["grads"][name], fast["grads"][name]
            self.assertIs(first is None, second is None, name)
            if first is not None:
                torch.testing.assert_close(
                    first,
                    second,
                    msg=lambda message, name=name: f"{name}: {message}",
                    **tolerance,
                )
        for key in ("forward_rng", "rng", "cuda_rng", "backward_cuda_rng"):
            if key in generic:
                self.assertTrue(torch.equal(generic[key], fast[key]), key)

        # Generic D-PACE always calls chain_weights once in main loss execution;
        # detailed diagnostics deliberately add their own independent call.
        diagnostic_calls = 1 if detailed else 0
        self.assertEqual(generic["chain_weight_calls"], 1 + diagnostic_calls)
        self.assertEqual(
            fast["chain_weight_calls"],
            (0 if main_fast else 1) + diagnostic_calls,
        )
        if not main_fast:
            # Explicit DFlash fused=True is the conservative generic fallback.
            self.assertEqual(
                generic["forward_projections"], fast["forward_projections"]
            )
            self.assertEqual(generic["total_projections"], fast["total_projections"])
        elif chunked:
            self.assertGreater(generic["forward_projections"], 0)
            self.assertLess(fast["forward_projections"], generic["forward_projections"])
        if detailed:
            # Logging still has its generic chain-weight projection/prepass; do not
            # describe a detailed step as projection-free or zero-prepass.
            self.assertGreater(fast["forward_projections"], 0)
            self.assertEqual(fast["chain_weight_calls"], 2 if not main_fast else 1)

    def _check_native(self, device, dtype, *, detailed=False):
        bf16 = dtype == torch.bfloat16
        runtime_dtype = torch.bfloat16 if bf16 else None
        cases = (
            ("DFlashDraftModel", None),
            ("DSparkDraftModel", None),
            (
                "DSparkDraftModel",
                {"terms": {"token": {"kind": "ce"}}},
            ),
        )
        for architecture, loss in cases:
            config, runtime = build_runtime(
                architecture,
                dtype=runtime_dtype,
                options={"num_anchors": 3},
                weighting={"kind": "dpace", "alpha": 0.3},
                **({"loss": loss} if loss is not None else {}),
            )
            runtime = runtime.to(device=device, dtype=dtype)
            batch = {
                key: value.to(device) for key, value in training_batch(config).items()
            }
            for chunk_size, checkpoint in ((0, False), (1, True), (2, False)):
                for fused in ((False, None, True) if device == "cuda" else (False,)):
                    with self.subTest(
                        architecture=architecture,
                        token_loss=(
                            "ce_l1"
                            if loss is None and architecture == "DSparkDraftModel"
                            else "ce"
                        ),
                        device=device,
                        dtype=dtype,
                        chunk_size=chunk_size,
                        checkpoint=checkpoint,
                        fused=fused,
                        detailed=detailed,
                    ):
                        runtime.execution = LossExecution(
                            chunk_size=chunk_size,
                            checkpoint=checkpoint,
                            fused=fused,
                        )
                        outputs = [
                            self._run(
                                runtime,
                                batch,
                                fast,
                                chunk_size=chunk_size,
                                checkpoint=checkpoint,
                                fused=fused,
                                detailed=detailed,
                            )
                            for fast in (False, True)
                        ]
                        self._assert_native_pair(
                            outputs,
                            bf16=bf16,
                            main_fast=not (
                                architecture == "DFlashDraftModel" and fused is True
                            ),
                            chunked=chunk_size > 0,
                            detailed=detailed,
                        )
                        if (
                            architecture == "DSparkDraftModel"
                            and loss is not None
                            and fused is not False
                        ):
                            # Reference selection does not record names. Optimized
                            # selection proves plain CE's fallback supplies confidence.
                            for output in outputs:
                                self.assertTrue(
                                    any(
                                        "/compute/distance:" in key
                                        for key in output["kernels"]
                                    )
                                )
                        self.assertEqual(outputs[0]["kernels"], outputs[1]["kernels"])
                        tolerance = (
                            dict(rtol=0.025, atol=3e-4)
                            if bf16
                            else dict(rtol=6e-4, atol=1e-5)
                        )
                        for key in ("loss", "denominator"):
                            torch.testing.assert_close(
                                outputs[0][key], outputs[1][key], **tolerance
                            )
                        self.assertEqual(
                            outputs[0]["ratios"].keys(), outputs[1]["ratios"].keys()
                        )
                        for name in outputs[0]["ratios"]:
                            torch.testing.assert_close(
                                outputs[0]["ratios"][name],
                                outputs[1]["ratios"][name],
                                **tolerance,
                            )
                        self.assertEqual(
                            outputs[0]["grads"].keys(), outputs[1]["grads"].keys()
                        )
                        for name in outputs[0]["grads"]:
                            first, second = (
                                outputs[0]["grads"][name],
                                outputs[1]["grads"][name],
                            )
                            self.assertIs(first is None, second is None, name)
                            if first is not None:
                                torch.testing.assert_close(
                                    first,
                                    second,
                                    msg=lambda message, name=name: f"{name}: {message}",
                                    **tolerance,
                                )
                        for key in ("rng", "cuda_rng", "backward_cuda_rng"):
                            if key in outputs[0]:
                                self.assertTrue(
                                    torch.equal(outputs[0][key], outputs[1][key]), key
                                )

    def test_dflash_and_dspark_cpu_match_generic(self):
        self._check_native("cpu", torch.float32)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_dflash_and_dspark_cuda_bf16_match_generic(self):
        self._check_native("cuda", torch.bfloat16)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_dflash_and_dspark_cuda_bf16_detailed_metrics_match_generic(self):
        self._check_native("cuda", torch.bfloat16, detailed=True)


if __name__ == "__main__":
    unittest.main()
