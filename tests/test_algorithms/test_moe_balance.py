"""MoE load balancing: a forward's counts per expert as an after-step statistic, and the expert-bias update."""

import unittest
import warnings
from dataclasses import replace
from unittest import mock

import torch
from torch import nn
from transformers.models.mixtral.modeling_mixtral import load_balancing_loss_func

from specforge.algorithms.objectives import (
    AuxLoss,
    LossDefinition,
    LossPlan,
    LossTerm,
    PredictionBatch,
    build_objective_model,
)
from specforge.algorithms.objectives.execution import execute_batch
from specforge.algorithms.objectives.losses import TokenLoss
from specforge.algorithms.objectives.moe_balance import (
    EXPERT_COUNTS,
    MoEBalancer,
    count_tokens_per_expert,
    dispatch_balance,
    moe_balance_loss,
)
from specforge.algorithms.objectives.registry import resolve_objective
from specforge.modeling import build_draft_model
from specforge.modeling.draft.layers.inputs import ExpertRouting
from specforge.modeling.draft.layers.mlp import MoEFFN
from specforge.training.program import program_spec
from tests.test_algorithms.test_objectives import configurations, training_batch
from tests.test_modeling.test_canonical_dspark import model_config as dense_config
from tests.test_modeling.test_canonical_dspark import moe_model_config
from tests.test_modeling.test_draft_moe_ffn import expert_spec, moe_spec, router_spec

# The objectives whose models carry expert routing out of the forward today.
BALANCED = ("DFlashDraftModel", "DSparkDraftModel")


class MoEBalanceTest(unittest.TestCase):
    def test_counts_and_dispatch_balance(self):
        expert_ids = torch.tensor([[0, 1], [0, 2], [3, 3], [1, 2]])
        keep = torch.tensor([True, True, False, True])
        counts = count_tokens_per_expert(expert_ids, keep, 4)
        self.assertEqual(counts.tolist(), [2, 2, 2, 0])
        self.assertEqual(counts.dtype, torch.long)
        uniform, collapsed = torch.tensor([3, 3, 3, 3]), torch.tensor([8, 0, 0, 0])
        torch.testing.assert_close(dispatch_balance(uniform), torch.tensor(1.0))
        torch.testing.assert_close(dispatch_balance(collapsed), torch.tensor(4.0))
        self.assertEqual(dispatch_balance(torch.zeros(4, dtype=torch.long)).item(), 0)
        with self.assertRaisesRegex(ValueError, "keep mask shape"):
            count_tokens_per_expert(expert_ids, torch.tensor([True]), 4)

    def test_option_is_validated_and_needs_a_biased_moe_draft(self):
        options = {"num_anchors": 2, "bias_update_rate": 0.001}
        resolved = resolve_objective("DSparkDraftModel", options=options)
        # The registry takes the balancing option for objectives that provide routing.
        self.assertFalse(hasattr(resolved.objective, "bias_update_rate"))
        self.assertEqual(resolved.statistics_settings, {"bias_update_rate": 0.001})
        resolve_objective("DFlashDraftModel", options={"bias_update_rate": 0.5})
        for architecture in ("DFlash2DraftModel", "DominoDraftModel"):
            # Their models do not carry expert routing out yet, so no option either.
            with self.subTest(architecture=architecture), self.assertRaises(TypeError):
                resolve_objective(architecture, options={"bias_update_rate": 0.5})
        for rate in (-1.0, None):
            with (
                self.subTest(rate=rate),
                self.assertRaisesRegex(ValueError, "bias_update_rate"),
            ):
                resolve_objective(
                    "DSparkDraftModel", options={"bias_update_rate": rate}
                )
        with self.assertRaisesRegex(ValueError, "MoE layers"):
            build_objective_model(build_draft_model(dense_config()), options=options)
        with self.assertRaisesRegex(ValueError, "expert_bias"):
            build_objective_model(
                build_draft_model(moe_model_config(expert_bias=False)), options=options
            )
        with self.assertRaisesRegex(ValueError, "frozen MoE routers"):
            build_objective_model(
                build_draft_model(moe_model_config()),
                options=options,
                frozen=("backbone.layers.1.mlp.gate",),
            )
        frozen_idle = build_objective_model(
            build_draft_model(moe_model_config()),
            options={"num_anchors": 2},
            frozen=("backbone.layers.1.mlp.gate",),
        )
        self.assertIsNone(frozen_idle.statistics)
        runtime = build_objective_model(
            build_draft_model(moe_model_config()), options={"num_anchors": 2}
        )
        self.assertIsNone(runtime.statistics)
        self.assertEqual(runtime.after_step_statistics, ())

    def test_a_windows_pooled_counts_move_each_bias_zero_mean(self):
        config = moe_model_config()
        model = build_draft_model(config)
        runtime = build_objective_model(
            model,
            options={"num_anchors": 2, "bias_update_rate": 0.01},
            target_head=nn.Linear(
                32, config.vocab_size, bias=False
            ),  # DSpark's teacher
        )
        self.assertIsInstance(runtime.statistics, MoEBalancer)
        # Declared to a runner, which sums it over the window and the ranks.
        self.assertEqual(runtime.after_step_statistics, (EXPERT_COUNTS,))
        self.assertEqual(program_spec(runtime).after_step_statistics, (EXPERT_COUNTS,))
        (layer,) = [m for m in model.modules() if isinstance(m, MoEFFN)]
        slots = config.spec_config.protocol.num_model_slots
        torch.manual_seed(0)
        window = []
        for _ in range(2):  # two micro-batches of one optimizer step
            result = runtime(training_batch(config), step=0, total_steps=2)
            result.loss.backward()
            counts = result.statistics[EXPERT_COUNTS]
            self.assertEqual(counts.dtype, torch.long)
            # Both anchors are kept: every slot routes to top-2 experts.
            self.assertEqual(counts.sum().item(), 2 * slots * 2)
            window.append(counts)
        runtime.eval()
        with (
            mock.patch.object(
                runtime.statistics,
                "observe",
                side_effect=AssertionError("eval must skip observe"),
            ),
            torch.no_grad(),
        ):
            result = runtime(training_batch(config), step=0, total_steps=2)
        self.assertEqual(result.statistics, {})
        runtime.train()
        pooled = window[0] + window[1]
        before = layer.gate.expert_bias.clone()
        metrics = runtime.apply_statistics({EXPERT_COUNTS: pooled})
        self.assertEqual(set(metrics), {"moe/step_balance"})
        moved = (
            layer.gate.expert_bias - before
        )  # the sign step is test_router_contract's
        self.assertTrue(torch.any(moved != 0))
        torch.testing.assert_close(moved.sum(), torch.zeros(()))
        torch.testing.assert_close(
            metrics["moe/step_balance"], dispatch_balance(pooled)
        )

    def test_dflash_and_dspark_emit_the_statistic_and_move_the_bias(self):
        """The two objectives that provide expert routing count kept slots and move the bias."""
        node = moe_spec(experts=expert_spec(16), router=router_spec(expert_bias=True))
        configs = [c for c in configurations() if c.architecture in BALANCED]
        self.assertEqual([c.architecture for c in configs], list(BALANCED))
        for config in configs:
            with self.subTest(architecture=config.architecture):
                moe_config = replace(
                    config,
                    mlp_configs={"moe": node},
                    layer_configs={
                        name: replace(layer, mlp="moe")
                        for name, layer in config.layer_configs.items()
                    },
                )
                torch.manual_seed(11)
                model = build_draft_model(moe_config)
                head = nn.Linear(32, config.vocab_size, bias=False)
                batch = training_batch(config)
                plain = build_objective_model(
                    model, options={"num_anchors": 2}, target_head=head
                )
                runtime = build_objective_model(
                    model,
                    options={"num_anchors": 2, "bias_update_rate": 0.01},
                    target_head=head,
                )
                self.assertIsNone(plain.statistics)
                self.assertEqual(plain.after_step_statistics, ())
                self.assertEqual(plain(batch, step=1, total_steps=10).statistics, {})
                self.assertIn("expert_routing", runtime.registration.provides)
                balancer = runtime.statistics
                self.assertEqual(len(balancer.layers), len(config.layer_types))
                torch.manual_seed(1)
                result = runtime(batch, step=1, total_steps=10)
                result.loss.backward()
                counts = result.statistics[EXPERT_COUNTS]
                self.assertEqual(counts.numel(), sum(balancer.sizes))
                for layer_counts in counts.split(balancer.sizes):
                    self.assertGreater(layer_counts.sum().item(), 0)
                before = [layer.gate.expert_bias.clone() for layer in balancer.layers]
                metrics = runtime.apply_statistics({EXPERT_COUNTS: counts})
                self.assertEqual(set(metrics), {"moe/step_balance"})
                for layer, old in zip(balancer.layers, before):
                    torch.testing.assert_close(
                        (layer.gate.expert_bias - old).sum(), torch.zeros(())
                    )

    def test_layers_with_different_expert_counts_keep_their_own_statistics(self):
        """An 8-expert and a 4-expert layer each move their bias on their own load."""
        config = moe_model_config()
        wide = replace(config.mlp_configs["moe"], num_experts=8)
        config = replace(
            config,
            mlp_configs={"moe8": wide, "moe4": config.mlp_configs["moe"]},
            layer_configs={
                "wide": replace(config.layer_configs["full_moe"], mlp="moe8"),
                "narrow": replace(config.layer_configs["full_moe"], mlp="moe4"),
            },
            layer_types=("wide", "narrow"),
        )
        model = build_draft_model(config)
        layers = [m for m in model.modules() if isinstance(m, MoEFFN)]
        self.assertEqual([layer.config.num_experts for layer in layers], [8, 4])
        runtime = build_objective_model(
            model,
            options={"num_anchors": 2, "bias_update_rate": 0.01},
            target_head=nn.Linear(32, config.vocab_size, bias=False),
        )
        torch.manual_seed(0)
        result = runtime(training_batch(config), step=0, total_steps=2)
        result.loss.backward()
        counts = result.statistics[EXPERT_COUNTS]
        self.assertEqual(tuple(counts.shape), (12,))
        loads = counts.split([8, 4])
        before = [layer.gate.expert_bias.clone() for layer in layers]
        metrics = runtime.apply_statistics({EXPERT_COUNTS: counts})
        for layer, old, load in zip(layers, before, loads):
            load = load.float()
            delta = 0.01 * torch.sign(load.mean() - load)
            torch.testing.assert_close(
                layer.gate.expert_bias - old, delta - delta.mean()
            )
        torch.testing.assert_close(
            metrics["moe/step_balance"],
            torch.stack([dispatch_balance(c) for c in loads]).mean(),
        )

    def test_moe_balance_loss_matches_reference(self):
        torch.manual_seed(0)
        num_experts, top_k = 4, 2
        keep_cases = (
            torch.ones(6, dtype=torch.bool),
            torch.tensor([True, False, True, True, False, True]),
        )
        # Softmax matches Mixtral's load_balancing_loss_func in value and logit grad.
        for keep in keep_cases:
            logits = tuple(
                torch.randn(6, num_experts, requires_grad=True) for _ in range(2)
            )
            routings = tuple(
                ExpertRouting(
                    s.topk(top_k, dim=-1).indices,
                    s,
                )
                for s in (g.softmax(dim=-1) for g in logits)
            )
            counts = tuple(
                count_tokens_per_expert(r.expert_ids, keep, num_experts)
                for r in routings
            )
            actual = moe_balance_loss(routings, keep, counts)
            actual_grads = torch.autograd.grad(actual, logits)
            expected = torch.stack(
                [
                    load_balancing_loss_func(
                        (layer_logits,),
                        num_experts=num_experts,
                        top_k=top_k,
                        attention_mask=keep[None].long(),
                    )
                    / top_k
                    for layer_logits in logits
                ]
            ).mean()
            expected_grads = torch.autograd.grad(expected, logits)
            torch.testing.assert_close(actual, expected)
            for got, want in zip(actual_grads, expected_grads):
                torch.testing.assert_close(got, want)

        # Sigmoid requires L1-normalizing router scores per token (DeepSeek-V3).
        keep = keep_cases[1]
        logits = tuple(
            torch.randn(6, num_experts, requires_grad=True) for _ in range(2)
        )
        routings = tuple(
            ExpertRouting(s.topk(top_k, dim=-1).indices, s)
            for s in (torch.sigmoid(g) for g in logits)
        )
        counts = tuple(
            count_tokens_per_expert(r.expert_ids, keep, num_experts) for r in routings
        )
        actual = moe_balance_loss(routings, keep, counts)
        actual_grads = torch.autograd.grad(actual, logits)
        per_layer = []
        for g, r in zip(logits, routings):
            s = torch.sigmoid(g)
            s_prime = s / s.sum(dim=-1, keepdim=True)
            P = s_prime[keep].mean(dim=0)
            one_hot = torch.nn.functional.one_hot(r.expert_ids[keep], num_experts)
            f = one_hot.float().sum(dim=(0, 1)) / (keep.sum() * top_k)
            per_layer.append(num_experts * (f * P).sum())
        expected = torch.stack(per_layer).mean()
        expected_grads = torch.autograd.grad(expected, logits)
        torch.testing.assert_close(actual, expected)
        for got, want in zip(actual_grads, expected_grads):
            torch.testing.assert_close(got, want)

        # Uniform routing equals 1; empty keep returns 0 with zero finite grad.
        uniform_ids = torch.tensor([[0, 1], [2, 3], [0, 2], [1, 3]])
        uniform_scores = torch.full((4, 4), 0.25)
        uniform_counts = (count_tokens_per_expert(uniform_ids, torch.ones(4), 4),)
        torch.testing.assert_close(
            moe_balance_loss(
                (ExpertRouting(uniform_ids, uniform_scores),),
                torch.ones(4, dtype=torch.bool),
                uniform_counts,
            ),
            torch.tensor(1.0),
        )
        empty_logits = torch.randn(4, 4, requires_grad=True)
        empty_scores = empty_logits.softmax(dim=-1)
        empty_routing = ExpertRouting(
            empty_scores.topk(2, dim=-1).indices, empty_scores
        )
        empty_keep = torch.zeros(4, dtype=torch.bool)
        empty_loss = moe_balance_loss(
            (empty_routing,),
            empty_keep,
            (count_tokens_per_expert(empty_routing.expert_ids, empty_keep, 4),),
        )
        self.assertEqual(empty_loss.item(), 0.0)
        (empty_grad,) = torch.autograd.grad(empty_loss, (empty_logits,))
        torch.testing.assert_close(empty_grad, torch.zeros_like(empty_logits))
        with self.assertRaisesRegex(ValueError, "at least one MoE layer"):
            moe_balance_loss((), empty_keep, ())
        with self.assertRaisesRegex(ValueError, "keep mask shape"):
            moe_balance_loss(
                (empty_routing,),
                torch.ones(2, dtype=torch.bool),
                (torch.zeros(4, dtype=torch.long),),
            )

    def test_aux_balance_term_folds_into_dflash_and_dspark(self):
        coef = 0.05
        node = moe_spec(experts=expert_spec(16), router=router_spec(expert_bias=True))
        configs = [c for c in configurations() if c.architecture in BALANCED]
        for config in configs:
            with self.subTest(architecture=config.architecture):
                moe_config = replace(
                    config,
                    mlp_configs={"moe": node},
                    layer_configs={
                        name: replace(layer, mlp="moe")
                        for name, layer in config.layer_configs.items()
                    },
                )
                torch.manual_seed(7)
                model = build_draft_model(moe_config)
                head = nn.Linear(32, config.vocab_size, bias=False)
                batch = training_batch(config)
                plain = build_objective_model(
                    model, options={"num_anchors": 2}, target_head=head
                )
                balanced = build_objective_model(
                    model,
                    options={"num_anchors": 2},
                    target_head=head,
                    loss={
                        "terms": {"moe_balance": {"coefficient": coef}},
                        "execution": {"chunk_size": 1},
                    },
                )
                torch.manual_seed(3)
                base_result = plain(batch, step=0, total_steps=4)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    torch.manual_seed(3)
                    result = balanced(batch, step=0, total_steps=4)
                self.assertFalse(
                    any("chunking is disabled" in str(w.message) for w in caught)
                )
                aux_num, aux_den = result.ratios["moe_balance"]
                torch.testing.assert_close(aux_den, result.denominator.detach())
                aux_val = aux_num / aux_den
                self.assertGreater(aux_val.item(), 0.0)
                torch.testing.assert_close(
                    result.loss, base_result.loss + coef * aux_val
                )
                self.assertEqual(result.terms, ())
                self.assertIn(EXPERT_COUNTS, result.statistics)
                # Direct execute_batch callers get the exact same folded result,
                # and global_microbatch still appends aux terms when requested.
                torch.manual_seed(3)
                prepared = balanced.objective(balanced, batch)
                direct = execute_batch(
                    prepared, None, balanced.weighting, training=True
                )
                torch.testing.assert_close(direct.loss, result.loss)
                self.assertEqual(direct.terms, ())
                torch.testing.assert_close(direct.ratios["moe_balance"][0], aux_num)
                if config.architecture == "DSparkDraftModel":
                    micro = execute_batch(
                        replace(prepared, reduction="global_microbatch"),
                        None,
                        balanced.weighting,
                        training=True,
                    )
                    self.assertEqual(len(micro.terms), 3)
                    torch.testing.assert_close(micro.loss, result.loss)
                    torch.testing.assert_close(
                        sum(c * n / d for c, n, d in micro.terms),
                        micro.loss,
                        rtol=0,
                        atol=0,
                    )
                # D-PACE chain weighting composes cleanly with aux losses on both.
                dpace_plain = build_objective_model(
                    model,
                    options={"num_anchors": 2},
                    target_head=head,
                    weighting={"kind": "dpace"},
                )
                dpace_bal = build_objective_model(
                    model,
                    options={"num_anchors": 2},
                    target_head=head,
                    weighting={"kind": "dpace"},
                    loss={"terms": {"moe_balance": {"coefficient": coef}}},
                )
                torch.manual_seed(3)
                dp_base = dpace_plain(batch, step=0, total_steps=4)
                torch.manual_seed(3)
                dp_res = dpace_bal(batch, step=0, total_steps=4)
                dp_num, dp_den = dp_res.ratios["moe_balance"]
                torch.testing.assert_close(dp_den, dp_res.denominator.detach())
                torch.testing.assert_close(
                    dp_res.loss,
                    dp_base.loss + coef * (dp_num / dp_den),
                )
                # Eval keeps aux loss & ratio without emitting after-step statistics.
                balanced.eval()
                plain.eval()
                with torch.no_grad():
                    torch.manual_seed(3)
                    eval_base = plain(batch, step=0, total_steps=4)
                    torch.manual_seed(3)
                    eval_res = balanced(batch, step=0, total_steps=4)
                self.assertEqual(eval_res.statistics, {})
                self.assertEqual(eval_res.terms, ())
                eval_num, eval_den = eval_res.ratios["moe_balance"]
                torch.testing.assert_close(eval_den, eval_res.denominator.detach())
                torch.testing.assert_close(
                    eval_res.loss,
                    eval_base.loss + coef * (eval_num / eval_den),
                )
                balanced.train()
                result.loss.backward()
                moe_layers = [m for m in model.modules() if isinstance(m, MoEFFN)]
                self.assertTrue(moe_layers)
                for layer in moe_layers:
                    self.assertIsNotNone(layer.gate.weight.grad)

        # Aux-only works without expert_bias and keeps balancer settings empty.
        no_bias_cfg = moe_model_config(expert_bias=False)
        no_bias_model = build_draft_model(no_bias_cfg)
        aux_only = build_objective_model(
            no_bias_model,
            options={"num_anchors": 2},
            target_head=nn.Linear(32, no_bias_cfg.vocab_size, bias=False),
            loss={"terms": {"moe_balance": {"coefficient": coef}}},
        )
        self.assertEqual(aux_only.statistics.settings, {})
        out = aux_only(training_batch(no_bias_cfg), step=0, total_steps=2)
        out.loss.backward()
        metrics = aux_only.apply_statistics(out.statistics)
        self.assertEqual(set(metrics), {"moe/step_balance"})

        # Dense draft rejects moe_balance > 0; frozen router allows aux-only.
        with self.assertRaisesRegex(ValueError, "MoE layers"):
            build_objective_model(
                build_draft_model(dense_config()),
                options={"num_anchors": 2},
                loss={"terms": {"moe_balance": {"coefficient": coef}}},
            )
        frozen_router_model = build_draft_model(moe_model_config(expert_bias=False))
        frozen_aux = build_objective_model(
            frozen_router_model,
            options={"num_anchors": 2},
            target_head=nn.Linear(32, no_bias_cfg.vocab_size, bias=False),
            frozen=("backbone.layers.1.mlp.gate",),
            loss={"terms": {"moe_balance": {"coefficient": coef}}},
        )
        frozen_aux(training_batch(no_bias_cfg), step=0, total_steps=2).loss.backward()
        (moe_layer,) = [
            m for m in frozen_router_model.modules() if isinstance(m, MoEFFN)
        ]
        self.assertIsNone(moe_layer.gate.weight.grad)
        self.assertIsNotNone(
            frozen_router_model.backbone.layers[0].mlp.up_proj.weight.grad
        )

    def test_aux_loss_configuration_and_boundary_contracts(self):
        # Optional default-off term stays out of to_dict(); zeroed default-on stays in.
        default_dspark = resolve_objective("DSparkDraftModel")
        self.assertNotIn("moe_balance", default_dspark.losses.to_dict()["terms"])
        zero_both = resolve_objective(
            "DSparkDraftModel",
            loss={
                "terms": {
                    "confidence": {"coefficient": 0.0},
                    "moe_balance": {"coefficient": 0.0},
                }
            },
        )
        self.assertEqual(
            set(zero_both.losses.to_dict()["terms"]), {"token", "confidence"}
        )
        active = resolve_objective(
            "DSparkDraftModel",
            loss={"terms": {"moe_balance": {"coefficient": 0.02}}},
        )
        self.assertEqual(
            active.losses.to_dict()["terms"]["moe_balance"],
            {"kind": "value", "options": {}, "coefficient": 0.02},
        )
        self.assertEqual(active.losses.aux_coefficients, {"moe_balance": 0.02})
        # in_plan=False requires value input_kind and stays out of LossPlan.bind().
        with self.assertRaisesRegex(ValueError, "input_kind='value'"):
            LossDefinition(TokenLoss("ce"), in_plan=False)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            resolve_objective(
                "DSparkDraftModel", loss={"terms": {"moe_balance": {"kind": "ce"}}}
            )
        active.losses.bind(LossPlan((LossTerm(), LossTerm("confidence"))))
        with self.assertRaisesRegex(ValueError, "do not match configured terms"):
            active.losses.bind(
                LossPlan((LossTerm(), LossTerm("confidence"), LossTerm("moe_balance")))
            )
        # AuxLoss validates scalar shape and finite positive coefficient.
        with self.assertRaisesRegex(ValueError, "scalar"):
            AuxLoss(torch.zeros(2), 0.1)
        for bad in (0.0, -0.1, float("nan"), float("inf"), True):
            with self.subTest(coefficient=bad), self.assertRaises(ValueError):
                AuxLoss(torch.zeros(()), bad)

        # ObjectiveModel.forward enforces exact aux_losses agreement with configuration.
        config = moe_model_config()
        model = build_draft_model(config)
        head = nn.Linear(32, config.vocab_size, bias=False)
        batch = training_batch(config)
        runtime = build_objective_model(
            model,
            options={"num_anchors": 2},
            target_head=head,
            loss={"terms": {"moe_balance": {"coefficient": 0.05}}},
        )
        real_prepared = runtime.objective(runtime, batch)
        for bad_aux in (
            {},
            {"moe_balance": AuxLoss(torch.tensor(1.0), 0.99)},
            {
                "moe_balance": AuxLoss(torch.tensor(1.0), 0.05),
                "extra": AuxLoss(torch.tensor(1.0), 0.1),
            },
        ):
            with mock.patch.object(
                runtime,
                "objective",
                return_value=replace(real_prepared, aux_losses=bad_aux),
            ):
                with self.assertRaisesRegex(ValueError, "aux_losses"):
                    runtime(batch, step=0, total_steps=2)
        for colliding in ("acc", "loss"):
            with (
                self.subTest(name=colliding),
                self.assertRaisesRegex(ValueError, "collides"),
            ):
                execute_batch(
                    PredictionBatch(
                        real_prepared.predictions,
                        reduction=real_prepared.reduction,
                        aux_losses={colliding: AuxLoss(torch.tensor(1.0), 0.1)},
                    ),
                    None,
                    runtime.weighting,
                    training=True,
                )
        with mock.patch.object(
            runtime,
            "objective",
            return_value=replace(
                real_prepared,
                diagnostics=lambda: (
                    {"moe_balance": (torch.tensor(0.0), torch.tensor(1.0))},
                    {},
                ),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "collide"):
                runtime(batch, step=0, total_steps=2)


if __name__ == "__main__":
    unittest.main()
