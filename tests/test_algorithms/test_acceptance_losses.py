"""Acceptance losses preserve legacy reduction and complete-chain weighting."""

import functools
import math
import unittest
import warnings
from dataclasses import replace
from unittest.mock import Mock, patch

import torch
from torch import nn

from specforge.algorithms.objectives import losses
from specforge.algorithms.objectives.execution import (
    OrderedChainWeighting,
    _ordered_chain_weighting,
    chain_statistics,
    chain_weights,
    evaluate_predictions,
    execute_batch,
    project_predictions,
)
from specforge.algorithms.objectives.execution_options import LossExecution
from specforge.algorithms.objectives.implementations.linear_ce import _linear_kernel
from specforge.algorithms.objectives.implementations.registry import ExecutionSelection
from specforge.algorithms.objectives.losses import (
    LossContext,
    PositionWeighting,
    TokenLoss,
    register_loss,
)
from specforge.algorithms.objectives.plan import LossPlan, LossTerm
from specforge.algorithms.objectives.predictions import (
    OrderedUnitChains,
    PredictionBatch,
    Predictions,
    Teacher,
)
from specforge.algorithms.objectives.projection import LinearProjection, Projection
from specforge.losses.position_weights import DPACE_LOSS_TYPES, dpace_weights
from tests.test_algorithms.test_objective_contracts import build_runtime
from tests.test_algorithms.test_objectives import training_batch


def _reference_lk_loss(
    *,
    kl_loss: torch.Tensor,
    acceptance_rate: torch.Tensor,
    log_acceptance_rate: torch.Tensor,
    lk_loss_type: str,
    kl_scale: float,
    kl_decay: float,
) -> torch.Tensor:
    if lk_loss_type == "alpha":
        return -log_acceptance_rate
    if lk_loss_type == "tv":
        return 1 - acceptance_rate
    kl_weight = kl_scale * torch.exp(-kl_decay * acceptance_rate.detach())
    return kl_weight * kl_loss + (1 - kl_weight) * (1 - acceptance_rate)


class AcceptanceLossTest(unittest.TestCase):
    def test_label_lk_and_dpace_match_formulas(self):
        torch.manual_seed(7)
        logits = torch.randn(2, 4, 7, requires_grad=True)
        labels = torch.randint(7, (2, 4))
        mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]]).float()
        for weighting in ("uniform", *sorted(DPACE_LOSS_TYPES)):
            for mode in ("alpha", "tv", "lambda"):
                probability = (
                    logits.softmax(-1).gather(-1, labels[..., None]).squeeze(-1)
                )
                weights = (
                    mask
                    if weighting == "uniform"
                    else mask
                    * dpace_weights(
                        probability.detach(), mask, alpha=0.1, mode=weighting
                    )
                )
                denominator = weights.sum()
                ce = -probability.log()
                expected = _reference_lk_loss(
                    kl_loss=(ce * weights).sum() / denominator,
                    acceptance_rate=(probability * weights).sum() / denominator,
                    log_acceptance_rate=(probability.log() * weights).sum()
                    / denominator,
                    lk_loss_type=mode,
                    kl_scale=0.7,
                    kl_decay=1.3,
                )
                loss = TokenLoss(
                    f"lk_{mode}",
                    {"kl_scale": 0.7, "kl_decay": 1.3} if mode == "lambda" else {},
                )
                actual = (
                    loss(
                        logits,
                        labels,
                        context=LossContext(weights, denominator=denominator),
                    )
                    * weights
                ).sum() / denominator
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(
                    torch.autograd.grad(actual, logits, retain_graph=True)[0],
                    torch.autograd.grad(expected, logits, retain_graph=True)[0],
                )

    def test_teacher_lk_preserves_vocabulary_mass_and_normalization(self):
        torch.manual_seed(9)
        logits = torch.randn(2, 3, 4, requires_grad=True)
        teacher = torch.randn(2, 3, 7)
        restricted = teacher[..., :4]
        p = teacher.softmax(-1)[..., :4]
        mass = p.sum(-1)
        mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
        denominator = torch.tensor(6.0)
        for mode in ("alpha", "tv", "lambda"):
            with self.subTest(mode=mode):
                loss = TokenLoss(
                    kind=f"lk_{mode}",
                    options={"target": "teacher"}
                    | ({"kl_scale": 0.7, "kl_decay": 1.3} if mode == "lambda" else {}),
                )
                actual = (
                    loss(
                        logits,
                        restricted.argmax(-1),
                        teacher=restricted,
                        context=LossContext(mask, mass, denominator),
                    )
                    * mask
                ).sum() / denominator
                acceptance = torch.minimum(p, logits.softmax(-1)).sum(-1)
                ce = -(restricted.softmax(-1) * logits.log_softmax(-1)).sum(-1)
                expected = _reference_lk_loss(
                    kl_loss=(ce * mask).sum() / denominator,
                    acceptance_rate=(acceptance * mask).sum() / mask.sum(),
                    log_acceptance_rate=(acceptance.log() * mask).sum() / mask.sum(),
                    lk_loss_type=mode,
                    kl_scale=0.7,
                    kl_decay=1.3,
                )
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(
                    torch.autograd.grad(actual, logits, retain_graph=True)[0],
                    torch.autograd.grad(expected, logits, retain_graph=True)[0],
                )
                self.assertIn("target_last_hidden_states", loss.inputs)

    def test_teacher_lk_zero_acceptance_and_masked_rows_across_optimizer_step(self):
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        # Row 0: q=(sigmoid(2), 1-sigmoid(2)), p=(0.8, 0.2), acceptance=0.8+q1.
        q0 = 1 / (1 + math.exp(-2))
        acceptance = 0.8 + (1 - q0)
        derivative = q0 * (1 - q0) / acceptance
        teacher0 = [math.log(0.8), math.log(0.2)]
        scenarios = (
            ("masked padding", [1000.0, -1000.0], [0.0, 0.0], [1.0, 0.0], [1.0, 0.0]),
            (
                "disjoint support",
                [1000.0, -1000.0],
                [-1000.0, 1000.0],
                [1.0, 1.0],
                [1.0, 1.0],
            ),
            ("ordinary padding", [1.0, -1.0], [0.0, 0.0], [1.0, 0.0], [1.0, 0.0]),
            ("fractional mask", [1000.0, -1000.0], [0.0, 0.0], [1.0, 0.0], [0.5, 0.0]),
            ("empty mask", [1000.0, -1000.0], [0.0, 0.0], [1.0, 0.0], [0.0, 0.0]),
        )
        cases = (
            (d, m, s)
            for d in devices
            for m in ("alpha", "tv", "lambda")
            for s in scenarios
        )
        for device_name, mode, (name, z_logits, z_teacher, mass, mask_vals) in cases:
            with self.subTest(device=device_name, mode=mode, scenario=name):
                device = torch.device(device_name)
                opts = {"target": "teacher"} | (
                    {"kl_scale": 1.0, "kl_decay": 1.0} if mode == "lambda" else {}
                )
                loss_fn = TokenLoss(kind=f"lk_{mode}", options=opts)
                logits = torch.nn.Parameter(
                    torch.tensor([[[2.0, 0.0], z_logits]], device=device)
                )
                teacher = torch.tensor([[teacher0, z_teacher]], device=device)
                labels = teacher.argmax(-1)
                mask = torch.tensor([mask_vals], device=device)
                denom = torch.tensor(2.0, device=device)
                ctx = LossContext(mask, torch.tensor([mass], device=device), denom)
                opt = torch.optim.SGD([logits], lr=0.1)

                for step in range(2):
                    opt.zero_grad(set_to_none=True)
                    loss = (
                        loss_fn(logits, labels, teacher=teacher, context=ctx) * mask
                    ).sum() / denom
                    self.assertTrue(bool(torch.isfinite(loss)))
                    loss.backward()
                    self.assertTrue(
                        logits.grad is not None
                        and bool(torch.isfinite(logits.grad).all())
                    )
                    if bool((mask == 0).any()):
                        torch.testing.assert_close(
                            logits.grad[mask == 0],
                            torch.zeros_like(logits.grad[mask == 0]),
                            atol=0.0,
                            rtol=0.0,
                        )
                    if step == 0 and mode == "alpha":
                        w = mask_vals[0] / max(sum(mask_vals), 1e-8)
                        expected_grad = [
                            [[derivative * w, -derivative * w], [0.0, 0.0]]
                        ]
                        torch.testing.assert_close(
                            loss,
                            torch.tensor(-math.log(acceptance) * w, device=device),
                            atol=1e-6,
                            rtol=1e-6,
                        )
                        torch.testing.assert_close(
                            logits.grad,
                            torch.tensor(expected_grad, device=device),
                            atol=1e-6,
                            rtol=1e-6,
                        )
                    if step == 1 and mode == "alpha" and name == "disjoint support":
                        torch.testing.assert_close(
                            logits.grad[0, 1],
                            torch.zeros(2, device=device),
                            atol=0.0,
                            rtol=0.0,
                        )
                    if step == 0:
                        opt.step()

    def test_dpace_groups_chains_across_prediction_sets(self):
        torch.manual_seed(13)
        logits = torch.randn(3, 3, 5, requires_grad=True)
        labels = torch.arange(9).reshape(3, 3) % 5
        mask = torch.tensor([[1, 0, 1], [1, 1, 0], [0, 1, 1]])
        prediction = Predictions(
            hidden=logits,
            projection=Projection(lambda x: {"logits": x}),
            mask=mask,
            positions=torch.arange(3).expand(3, 3),
            labels=labels,
            chain_ids=torch.arange(3)[:, None].expand(3, 3),
            sequence_ids=torch.tensor([0, 0, 1])[:, None].expand(3, 3),
        )
        # Interleave chains across depth sets, as EAGLE does.
        depths = [
            replace(
                prediction,
                **{
                    name: getattr(prediction, name)[:, d : d + 1]
                    for name in (
                        "hidden",
                        "labels",
                        "mask",
                        "positions",
                        "chain_ids",
                        "sequence_ids",
                    )
                },
            )
            for d in range(3)
        ]
        for kind in DPACE_LOSS_TYPES:
            weighting = PositionWeighting(kind=kind, alpha=0.3)
            actual = execute_batch(
                PredictionBatch(depths), TokenLoss(kind="ce"), weighting, training=False
            )
            ce = -logits.log_softmax(-1).gather(-1, labels[..., None]).squeeze(-1)
            weights = dpace_weights((-ce).exp(), mask, alpha=0.3, mode=kind) * mask
            expected = ((ce * weights).sum(-1) * torch.tensor([0.5, 0.5, 1])).sum() / 2
            torch.testing.assert_close(actual.loss, expected)
            torch.testing.assert_close(actual.denominator, torch.tensor(2.0))
            torch.testing.assert_close(
                torch.autograd.grad(actual.loss, logits, retain_graph=True)[0],
                torch.autograd.grad(expected, logits, retain_graph=True)[0],
            )
        with self.assertRaisesRegex(ValueError, "unique positions"):
            execute_batch(
                PredictionBatch([depths[0], depths[0]]),
                TokenLoss(kind="ce"),
                weighting,
                training=False,
            )

    def test_dpace_runs_all_protocols(self):
        from specforge.algorithms.objectives import build_objective_model
        from specforge.modeling import build_draft_model
        from tests.test_algorithms.test_objectives import configurations

        for config in configurations():
            if config.architecture == "MTPDraftModel":
                continue  # one proposal per position: D-PACE is rejected at build
            with self.subTest(architecture=config.architecture):
                torch.manual_seed(11)
                device = "cuda" if torch.cuda.is_available() else "cpu"
                model = build_draft_model(config, device=device)
                for name in config.target_bindings:
                    model.get_submodule(name).load_target_weight(
                        torch.randn(
                            config.vocab_size, config.hidden_size, device=device
                        )
                    )
                if hasattr(model, "vocabulary"):
                    model.vocabulary.load_mapping(
                        t2d=torch.arange(config.vocab_size, device=device)
                        < config.draft_vocab_size,
                        d2t=torch.zeros(
                            config.draft_vocab_size, dtype=torch.long, device=device
                        ),
                    )
                if hasattr(model, "initialize_transfer_space"):
                    model.initialize_transfer_space()
                runtime = build_objective_model(
                    model,
                    options={"num_anchors": 2} if config.spec_config.protocol else {},
                    target_head=nn.Linear(32, config.vocab_size, device=device),
                    weighting={"kind": "dpace"},
                )
                result = runtime(training_batch(config, device), step=1, total_steps=10)
                self.assertTrue(torch.isfinite(result.loss))
                result.loss.backward()
                self.assertTrue(
                    all(
                        p.grad is not None and torch.isfinite(p.grad).all()
                        for p in model.parameters()
                        if p.requires_grad
                    )
                )

    def test_option_bounds_and_hybrid_eta(self):
        for kwargs in (
            {"kind": "dpace", "alpha": -0.1},
            {"kind": "uniform", "alpha": 0.5},
        ):
            with self.assertRaises(ValueError):
                PositionWeighting(**kwargs)
        for options in (
            {"target": "other"},
            {"kl_scale": -1},
            {"kl_decay": float("nan")},
            {"unknown": 1},
        ):
            with self.assertRaises(ValueError):
                TokenLoss(kind="lk_lambda", options=options)
        logits, teacher = torch.randn(2, 1, 4), torch.randn(2, 1, 4)
        result = TokenLoss(kind="lk", options={"eta": 2.0})(
            logits, teacher.argmax(-1), teacher=teacher
        )
        self.assertTrue(torch.isfinite(result).all())

    def test_loss_options_are_checked_when_the_loss_is_built(self):
        TokenLoss(kind="lk", options={"eta": 2.0})
        TokenLoss(kind="ce_l1", options={"ce_weight": 0.2, "l1_weight": 0.8})
        TokenLoss(kind="lk_lambda", options={"kl_scale": 0.5, "kl_decay": 2.0})
        for kind, options in (
            ("ce_l1", {"ce_wieght": 0.2}),
            ("kl", {"eta": 2.0}),
            ("default", {"ce_weight": 0.2}),
            ("lk_tv", {"kl_scale": 0.5}),
            ("lk_alpha", {"kl_decay": 2.0}),
        ):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                TokenLoss(kind=kind, options=options)

    def test_registered_losses_keep_their_own_options(self):
        def temperature_ce(logits, labels, teacher=None, **options):
            return logits.new_zeros(labels.shape) + options["temperature"]

        def scaled(compute):
            @functools.wraps(compute)
            def loss(logits, labels, teacher=None, *, scale=1.0):
                return scale * compute(logits, labels, teacher, temperature=1.0)

            return loss

        register_loss("test_temperature_ce")(temperature_ce)
        register_loss("test_scaled_ce")(scaled(temperature_ce))
        try:
            labels = torch.zeros(1, 2, dtype=torch.long)
            for kind, options, expected in (
                ("test_temperature_ce", {"temperature": 2.0}, 2.0),
                ("test_scaled_ce", {"scale": 3.0}, 3.0),
            ):
                with self.subTest(kind=kind):
                    loss = TokenLoss(kind=kind, options=options)
                    values = loss(torch.zeros(1, 2, 3), labels)
                    self.assertTrue(bool((values == expected).all()))
            with self.assertRaises(ValueError):
                TokenLoss(kind="test_scaled_ce", options={"scael": 3.0})
        finally:
            losses._LOSSES.pop("test_temperature_ce")
            losses._LOSSES.pop("test_scaled_ce")

    def test_label_acceptance_is_normalized_by_supervised_positions(self):
        logits = torch.tensor([[[2.0, 0.0], [0.0, 2.0], [1.0, 1.0], [0.0, 0.0]]])
        labels = torch.tensor([[0, 1, 0, 0]])
        mask = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
        acceptance = logits.softmax(-1).gather(-1, labels[..., None]).squeeze(-1)
        context = LossContext(mask, None, torch.tensor(4.0))
        tv = TokenLoss(kind="lk_tv")(logits, labels, context=context)
        torch.testing.assert_close(tv, (1 - acceptance) * 2)

    def test_geometric_zero_factor_keeps_the_anchor_slot_finite(self):
        weights = PositionWeighting(kind="geometric", factor=0.0)(
            torch.tensor([0.0, 1.0, 1.0]), torch.tensor([-1, 0, 1])
        )
        self.assertTrue(torch.isfinite(weights).all())

    def test_dpace_continuation_survives_small_prefix_probabilities(self):
        token_probability = 1e-4
        probability = torch.full((1, 16), token_probability)
        weights = dpace_weights(
            probability,
            torch.ones_like(probability),
            alpha=0.0,
            mode="dpace-continuation-value-only",
        )
        expected = torch.tensor(
            [[sum(token_probability**i for i in range(n)) for n in range(16, 0, -1)]]
        )

        torch.testing.assert_close(weights, expected)

    def test_dpace_ends_chains_at_targets_outside_the_draft_vocabulary(self):
        """A teacher top-1 the draft cannot propose stops the acceptance chain."""
        teacher = torch.full((1, 3, 4), -5.0)
        teacher[0, 0, 0] = teacher[0, 1, 3] = teacher[0, 2, 1] = 5.0
        prediction = Predictions(
            hidden=torch.zeros(1, 3, 3),
            projection=Projection(lambda hidden: {"logits": hidden}),
            mask=torch.ones(1, 3),
            positions=torch.arange(3)[None],
            chain_ids=torch.zeros(1, 3, dtype=torch.long),
            sequence_ids=torch.zeros(1, 3, dtype=torch.long),
            teacher=Teacher(teacher),
            vocab_mask=torch.tensor([True, True, True, False]),
            requires=frozenset({"teacher_logits"}),
            default_loss=TokenLoss(kind="soft_ce"),
        )
        for kind in DPACE_LOSS_TYPES:
            with self.subTest(kind=kind):
                weighting = PositionWeighting(kind=kind, alpha=0.0)
                projected = project_predictions(prediction, TokenLoss(), weighting)
                [(weights, _)] = chain_weights([prediction], [projected], weighting)
                self.assertGreater(weights[0].item(), 0)
                self.assertEqual(weights[1:].tolist(), [0.0, 0.0])

    def test_dpace_orders_each_chain_by_position(self):
        torch.manual_seed(13)
        prediction = Predictions(
            hidden=torch.randn(3, 3, 5),
            projection=Projection(lambda x: {"logits": x}),
            mask=torch.tensor([[1, 0, 1], [1, 1, 0], [0, 1, 1]]),
            positions=torch.arange(3).expand(3, 3),
            labels=torch.arange(9).reshape(3, 3) % 5,
            chain_ids=torch.arange(3)[:, None].expand(3, 3),
            sequence_ids=torch.tensor([0, 0, 1])[:, None].expand(3, 3),
        )
        fields = ("hidden", "labels", "mask", "positions", "chain_ids", "sequence_ids")
        depths = [
            replace(
                prediction, **{n: getattr(prediction, n)[:, d : d + 1] for n in fields}
            )
            for d in range(3)
        ]
        weighting = PositionWeighting(kind="dpace", alpha=0.3)
        results = [
            execute_batch(
                PredictionBatch(sets), TokenLoss(kind="ce"), weighting, training=False
            )
            for sets in (depths, depths[::-1])
        ]
        torch.testing.assert_close(results[1].loss, results[0].loss)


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
    for key in ("rng", "forward_rng", "backward_rng", "cuda_rng", "backward_cuda_rng"):
        if key in actual:
            test.assertTrue(torch.equal(actual[key], expected[key]), key)


class OrderedChainWeightTest(unittest.TestCase):
    def test_credit_matches_each_bound_dpace_mode(self):
        cross_entropy = torch.tensor(
            [
                [0.1, 0.7, 0.2, 1.1, 0.4],
                [0.9, 0.3, 0.8, 0.2, 0.5],
                [0.4, 0.2, 0.6, 0.1, 0.9],
            ],
            requires_grad=True,
        )
        mask = torch.tensor(
            [
                [1.0, 1.0, 1.0, 1.0, 1.0],
                [1.0, 0.0, 1.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            requires_grad=True,
        )
        scale = torch.tensor([[0.5], [0.25], [0.0]])
        for kind in sorted(DPACE_LOSS_TYPES):
            with self.subTest(kind=kind):
                weighting = PositionWeighting(kind=kind, alpha=0.3)
                ordered = OrderedChainWeighting(
                    weighting.alpha,
                    weighting.chain_spec.credit,
                    scale,
                )
                actual = ordered.weights(cross_entropy, mask)
                supervision = mask.detach().float()
                expected = (
                    dpace_weights(
                        cross_entropy.detach().neg().exp(),
                        supervision,
                        alpha=weighting.alpha,
                        mode=kind,
                    )
                    * supervision
                    * scale
                )
                self.assertFalse(actual.requires_grad)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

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

                        def capture(weighting, cross_entropy, mask):
                            weights = original(weighting, cross_entropy, mask)
                            self.assertFalse(weights.requires_grad)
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
        base, _ = make_prediction()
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
                    )
                )

    def test_empty_prediction_keeps_connected_zero_gradients(self):
        base, parameters = make_prediction()
        empty = base.select(slice(0, 0))
        for fast in (False, True):
            p = replace(
                empty,
                ordered_unit_chains=empty.ordered_unit_chains if fast else None,
            )
            result = execute_batch(
                PredictionBatch((p,)),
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

    def assert_generic_weights(self, predictions, loss="ce", weighting="dpace"):
        with patch(
            "specforge.algorithms.objectives.execution.chain_weights",
            wraps=chain_weights,
        ) as generic:
            execute_batch(
                predictions,
                TokenLoss(loss),
                PositionWeighting(weighting),
                training=False,
                execution=LossExecution(chunk_size=3, fused=False),
            )
        generic.assert_called_once()

    def test_ineligible_contracts_use_generic_chain_weights(self):
        base, _ = make_prediction()
        joint = replace(
            base, plan=LossPlan((LossTerm(), LossTerm()), joint_groups=((0, 1),))
        )
        cases = {
            "missing unit-chain declaration": (
                replace(base, ordered_unit_chains=None),
                "ce",
                "dpace",
            ),
            "D-PAL": (base, "ce", "dpal"),
            "non raw-CE loss": (base, "soft_ce", "dpace"),
            "joint CE group": (joint, "ce", "dpace"),
            "draft-to-target mapping": (
                replace(base, draft_to_target=torch.zeros(13, dtype=torch.long)),
                "ce",
                "dpace",
            ),
        }
        for name, (prediction, loss, weighting) in cases.items():
            with self.subTest(name=name):
                self.assert_generic_weights(
                    PredictionBatch((prediction,)), loss, weighting
                )

        # Depth sets carrying block metadata still use generic canonicalization.
        depths = [replace(base, positions=base.positions + offset) for offset in (0, 4)]
        self.assert_generic_weights(PredictionBatch(depths))

    def test_vocab_mapping_uses_generic_chain_weights(self):
        base, _ = make_prediction()
        vocab_mask = torch.ones(15, dtype=torch.bool)
        vocab_mask[[3, 8, 14]] = False
        p = replace(
            base,
            teacher=Teacher(torch.randn(8, 4, 15)),
            vocab_mask=vocab_mask,
            requires=frozenset({"teacher_logits"}),
        )
        self.assert_generic_weights(PredictionBatch((p,)))

    def test_deferred_weights_reject_premature_access_and_dependent_terms(self):
        base, _ = make_prediction()
        two_terms = LossPlan((LossTerm(), LossTerm("aux", loss=TokenLoss("bce"))))

        def read_weights_early(calc):
            _ = calc.weights

        def add_dependent_early(calc):
            calc.add(1, torch.zeros_like(calc.labels, dtype=torch.float32))
            calc.run((0,))

        def run_second_term_early(calc):
            calc.run((1,))

        for name, plan, callback, pattern in (
            ("weights property", base.plan, read_weights_early, "unavailable before"),
            (
                "add dependent term",
                two_terms,
                add_dependent_early,
                "raw-CE token term before",
            ),
            (
                "run non-zero term",
                two_terms,
                run_second_term_early,
                "raw-CE token term first",
            ),
        ):
            with self.subTest(case=name):
                p = replace(base, plan=plan, compute=callback)
                with self.assertRaisesRegex(ValueError, pattern):
                    execute_batch(
                        PredictionBatch((p,)),
                        TokenLoss("ce"),
                        PositionWeighting("dpace"),
                        training=True,
                        execution=LossExecution(chunk_size=3, fused=False),
                    )

    def test_unchunked_fallback_preserves_checkpoint_warning_and_prediction_index(self):
        base, _ = make_prediction()
        for options in ({"chunk_safe": False}, {"recompute_safe": False}):
            with self.subTest(options=options):
                p = replace(
                    base,
                    projection=Projection(base.projection.project, **options),
                    prediction_index=5,
                )
                selection = ExecutionSelection()
                with warnings.catch_warnings(record=True) as notices:
                    warnings.simplefilter("always", RuntimeWarning)
                    execute_batch(
                        PredictionBatch((p,)),
                        TokenLoss("ce"),
                        PositionWeighting("dpace"),
                        training=True,
                        execution=LossExecution(
                            chunk_size=3, checkpoint=True, fused=None
                        ),
                        selection=selection,
                    )
                messages = [str(notice.message) for notice in notices]
                self.assertTrue(
                    any("D-PACE loss chunking is disabled" in m for m in messages)
                )
                self.assertTrue(
                    any(
                        "checkpointing is disabled for unchunked D-PACE" in m
                        for m in messages
                    )
                )
                self.assertIn("5:0", selection.names)

        # Direct evaluate_predictions(chain_weighting=...) derives its sequence
        # denominator from chain_weighting without an external denominator tensor.
        ordered = _ordered_chain_weighting(
            [base], TokenLoss("ce"), PositionWeighting("dpace", alpha=0.3)
        )
        self.assertIsInstance(ordered, OrderedChainWeighting)
        direct = evaluate_predictions(
            base,
            TokenLoss("ce"),
            PositionWeighting("dpace", alpha=0.3),
            execution=LossExecution(fused=False),
            chain_weighting=ordered,
        )
        self.assertEqual(direct.terms[0].denominator.item(), 2.0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_linear_ce_executes_ordered_chain_without_materializing_logits(self):
        import torch.nn.functional as F

        class _FakeLigerLinearCE(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, weight, target, bias, *_unused):
                logits = F.linear(x, weight, bias)
                ce = F.cross_entropy(logits.float(), target, reduction="none")
                ctx.save_for_backward(x, weight, bias, target)
                return ce, None, None, logits.argmax(-1)

            @staticmethod
            def backward(ctx, grad_ce, *_unused):
                x, weight, bias, target = ctx.saved_tensors
                with torch.enable_grad():
                    x_d = x.detach().requires_grad_(x.requires_grad)
                    w_d = weight.detach().requires_grad_(weight.requires_grad)
                    b_d = (
                        None
                        if bias is None
                        else bias.detach().requires_grad_(bias.requires_grad)
                    )
                    ce = F.cross_entropy(
                        F.linear(x_d, w_d, b_d).float(), target, reduction="none"
                    )
                    grads = torch.autograd.grad(
                        (ce * grad_ce).sum(),
                        [t for t in (x_d, w_d, b_d) if t is not None],
                    )
                gx, gw = grads[0], grads[1]
                gb = grads[2] if b_d is not None else None
                return (gx, gw, None, gb) + (None,) * 11

        torch.manual_seed(23)
        units, slots, width, vocab = 6, 4, 8, 16
        hidden = torch.randn(
            units, slots, width, device="cuda", dtype=torch.bfloat16, requires_grad=True
        )
        head = nn.Linear(width, vocab, device="cuda", dtype=torch.bfloat16)
        labels = torch.randint(vocab, (units, slots), device="cuda")
        mask = torch.tensor(
            [
                [0, 1, 1, 1],
                [0, 0, 0, 0],
                [1, 1, 0, 1],
                [0, 1, 1, 0],
                [0, 0, 0, 0],
                [1, 1, 1, 1],
            ],
            device="cuda",
            dtype=torch.bfloat16,
        )
        sequence = torch.tensor([0, 0, 0, 1, 1, 1], device="cuda", dtype=torch.long)
        project_calls = Mock(side_effect=lambda h: {"logits": head(h)})
        base = Predictions(
            hidden=hidden,
            projection=LinearProjection(project_calls, head),
            mask=mask,
            positions=torch.arange(slots, device="cuda").expand(units, slots),
            chain_ids=torch.arange(units, device="cuda")[:, None].expand(units, slots),
            sequence_ids=sequence[:, None].expand(units, slots),
            labels=labels,
            ordered_unit_chains=OrderedUnitChains(2),
        )
        params = {"hidden": hidden, "head.weight": head.weight, "head.bias": head.bias}
        weighting = PositionWeighting("dpace", alpha=0.3)

        kernel = _linear_kernel() or _FakeLigerLinearCE
        with patch(
            "specforge.algorithms.objectives.implementations.linear_ce._linear_kernel",
            return_value=kernel,
        ):
            for chunk_size, checkpoint in ((0, False), (2, False), (2, True)):
                with self.subTest(chunk_size=chunk_size, checkpoint=checkpoint):
                    project_calls.reset_mock()
                    generic_sel = ExecutionSelection()
                    generic = run_prediction(
                        base,
                        params,
                        weighting,
                        fast=False,
                        chunk_size=chunk_size,
                        checkpoint=checkpoint,
                        fused=True,
                    )
                    generic_proj = project_calls.call_count

                    project_calls.reset_mock()
                    fast_sel = ExecutionSelection()
                    for param in params.values():
                        param.grad = None
                    result = execute_batch(
                        PredictionBatch((base,)),
                        TokenLoss("ce"),
                        weighting,
                        training=True,
                        execution=LossExecution(
                            chunk_size=chunk_size, checkpoint=checkpoint, fused=True
                        ),
                        selection=fast_sel,
                    )
                    self.assertEqual(fast_sel.names, {"0:0": "linear_ce"})
                    self.assertEqual(project_calls.call_count, 0)
                    self.assertGreater(generic_proj, 0)
                    fast_out = {
                        "loss": result.loss.detach().clone(),
                        "denominator": result.denominator.detach().clone(),
                        "ratios": {
                            k: tuple(v.detach().clone() for v in pair)
                            for k, pair in result.ratios.items()
                        },
                    }
                    result.loss.backward()
                    fast_out["grads"] = {
                        k: v.grad.detach().clone() for k, v in params.items()
                    }
                    self.assertEqual(project_calls.call_count, 0)
                    for key in ("rng", "cuda_rng", "backward_rng", "backward_cuda_rng"):
                        generic.pop(key, None)
                    assert_realization_close(
                        self, fast_out, generic, rtol=0.025, atol=3e-4
                    )


class NativeBlockRuntimeTest(unittest.TestCase):
    @staticmethod
    def _run(runtime, batch, fast, *, detailed=False):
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
        values["backward_rng"] = torch.get_rng_state().clone()
        if batch["input_ids"].is_cuda:
            values["backward_cuda_rng"] = torch.cuda.get_rng_state().clone()
        return values

    def _assert_native_pair(
        self,
        outputs,
        *,
        bf16,
        chunked,
        detailed,
        unchunked_linear_fusion=False,
        tolerance=None,
    ):
        generic, fast = outputs
        if unchunked_linear_fusion:
            # Generic chunk_size=0 pre-materializes logits so linear_ce falls back
            # to token_ce; ordered-chain avoids pre-materialization and fuses directly.
            self.assertEqual(generic["kernels"].get("0:0"), "token_ce")
            self.assertEqual(fast["kernels"].get("0:0"), "linear_ce")
        else:
            self.assertEqual(generic["kernels"], fast["kernels"])
        if tolerance is None:
            if unchunked_linear_fusion and bf16:
                # Cross-kernel BF16 comparison: token_ce + cuBLAS vs Liger linear_ce.
                tolerance = dict(rtol=0.025, atol=1e-2)
            elif bf16:
                tolerance = dict(rtol=0.025, atol=3e-4)
            else:
                tolerance = dict(rtol=6e-4, atol=1e-5)
        assert_realization_close(self, generic, fast, **tolerance)

        # Generic D-PACE always calls chain_weights once in main loss execution;
        # detailed diagnostics deliberately add their own independent call.
        diagnostic_calls = 1 if detailed else 0
        self.assertEqual(generic["chain_weight_calls"], 1 + diagnostic_calls)
        self.assertEqual(fast["chain_weight_calls"], diagnostic_calls)
        if chunked or unchunked_linear_fusion:
            self.assertGreater(generic["forward_projections"], 0)
            self.assertLess(fast["forward_projections"], generic["forward_projections"])
        if detailed:
            # Logging still has its generic chain-weight projection/prepass; do not
            # describe a detailed step as projection-free or zero-prepass.
            self.assertGreater(fast["forward_projections"], 0)
            self.assertEqual(fast["chain_weight_calls"], 1)

    def _check_native(self, device, dtype, *, detailed=False):
        bf16 = dtype == torch.bfloat16
        runtime_dtype = torch.bfloat16 if bf16 else None
        has_liger = _linear_kernel() is not None
        cases = (
            ("DFlashDraftModel", None, "ce"),
            ("DFlash2DraftModel", None, "ce"),
            ("DFlash2DraftModel", {"terms": {"token": {"kind": "ce_l1"}}}, "ce_l1"),
            ("DSparkDraftModel", None, "ce_l1"),
            ("DSparkDraftModel", {"terms": {"token": {"kind": "ce"}}}, "ce"),
        )
        for architecture, loss, token_loss in cases:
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
                for fused in (False, None, True) if device == "cuda" else (False,):
                    with self.subTest(
                        architecture=architecture,
                        token_loss=token_loss,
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
                        if (
                            architecture == "DFlashDraftModel"
                            and fused is True
                            and not has_liger
                        ):
                            with self.assertRaisesRegex(
                                ValueError, "fused linear CE requires Liger"
                            ):
                                self._run(runtime, batch, True, detailed=detailed)
                            if chunk_size > 0:
                                with self.assertRaisesRegex(
                                    ValueError, "fused linear CE requires Liger"
                                ):
                                    self._run(runtime, batch, False, detailed=detailed)
                            continue
                        outputs = [
                            self._run(runtime, batch, fast, detailed=detailed)
                            for fast in (False, True)
                        ]
                        self._assert_native_pair(
                            outputs,
                            bf16=bf16,
                            chunked=chunk_size > 0,
                            detailed=detailed,
                            unchunked_linear_fusion=(
                                architecture == "DFlashDraftModel"
                                and fused is True
                                and chunk_size == 0
                            ),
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

    def test_dflash_dflash2_and_dspark_cpu_match_generic(self):
        self._check_native("cpu", torch.float32)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_dflash_dflash2_and_dspark_cuda_bf16_match_generic(self):
        self._check_native("cuda", torch.bfloat16)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_dflash_dflash2_and_dspark_cuda_bf16_detailed_metrics_match_generic(self):
        self._check_native("cuda", torch.bfloat16, detailed=True)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 9),
        "FP8 quantized frozen head requires CUDA sm>=8.9",
    )
    def test_quantized_frozen_head_fp8_executes_ordered_chain_on_dflash_and_dflash2(
        self,
    ):
        from specforge.algorithms.objectives import build_objective_model
        from specforge.losses._quantized_frozen_head_triton import _WEIGHT_CACHE
        from specforge.modeling import build_draft_model

        try:
            for architecture in ("DFlashDraftModel", "DFlash2DraftModel"):
                base_cfg, _ = build_runtime(architecture, dtype=torch.bfloat16)
                spec = (
                    replace(
                        base_cfg.spec_config,
                        output_multiplier=1.0,
                        final_logit_softcapping=None,
                    )
                    if architecture == "DFlash2DraftModel"
                    else base_cfg.spec_config
                )
                cfg = replace(
                    base_cfg,
                    vocab_size=128,
                    draft_vocab_size=128,
                    spec_config=spec,
                )
                torch.manual_seed(31)
                model = build_draft_model(cfg, device="cuda", dtype=torch.bfloat16)
                for name in cfg.target_bindings:
                    model.get_submodule(name).load_target_weight(
                        torch.randn(
                            cfg.vocab_size,
                            cfg.hidden_size,
                            device="cuda",
                            dtype=torch.bfloat16,
                        )
                    )
                model.lm_head.weight.requires_grad_(False)
                batch = {
                    k: (
                        v.to(device="cuda", dtype=torch.bfloat16)
                        if v.is_floating_point()
                        else v.to("cuda")
                    )
                    for k, v in training_batch(cfg).items()
                }
                runtime = build_objective_model(
                    model,
                    options={"num_anchors": 3},
                    weighting={"kind": "dpace", "alpha": 0.3},
                    loss={
                        "terms": {"token": {"kind": "ce"}},
                        "execution": {"frozen_head_precision": "fp8"},
                    },
                    frozen_modules=[model.lm_head],
                )

                for chunk_size, checkpoint in ((1, True), (2, False)):
                    with self.subTest(
                        architecture=architecture,
                        chunk_size=chunk_size,
                        checkpoint=checkpoint,
                    ):
                        runtime.execution = LossExecution(
                            chunk_size=chunk_size,
                            checkpoint=checkpoint,
                            frozen_head_precision="fp8",
                        )
                        generic, fast = [
                            self._run(runtime, batch, is_fast, detailed=False)
                            for is_fast in (False, True)
                        ]
                        self.assertEqual(
                            fast["kernels"].get("0:0"), "quantized_frozen_head_ce"
                        )
                        self.assertEqual(fast["forward_projections"], 0)
                        self.assertEqual(fast["total_projections"], 0)
                        # Generic chain_statistics prepass projects in BF16 while
                        # fast derives weights directly from FP8 CE, so compare within
                        # FP8 quantization tolerance.
                        for key in (
                            "rng",
                            "cuda_rng",
                            "forward_rng",
                            "backward_rng",
                            "backward_cuda_rng",
                        ):
                            generic.pop(key, None)
                            fast.pop(key, None)
                        self._assert_native_pair(
                            (generic, fast),
                            bf16=True,
                            chunked=True,
                            detailed=False,
                            tolerance=dict(rtol=5e-2, atol=5e-2),
                        )

                # Unchunked ordered-chain skips pre-materialization, so FP8 works
                # even at chunk_size=0 where generic unchunked chain weighting fails.
                with self.subTest(architecture=architecture, chunk_size=0):
                    runtime.execution = LossExecution(
                        chunk_size=0,
                        checkpoint=False,
                        frozen_head_precision="fp8",
                    )
                    with self.assertRaisesRegex(
                        ValueError, "cannot run after logits are already materialized"
                    ):
                        self._run(runtime, batch, False, detailed=False)
                    fast_unchunked = self._run(runtime, batch, True, detailed=False)
                    self.assertEqual(
                        fast_unchunked["kernels"].get("0:0"),
                        "quantized_frozen_head_ce",
                    )
                    self.assertEqual(fast_unchunked["forward_projections"], 0)
                    self.assertEqual(fast_unchunked["chain_weight_calls"], 0)
        finally:
            _WEIGHT_CACHE.clear()
