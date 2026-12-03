"""MoE load balancing: a forward's counts per expert as an after-step statistic, the expert-bias update, and the aux loss."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from specforge.algorithms.objectives import build_objective_model
from specforge.algorithms.objectives.configuration import (
    ConfiguredLoss,
    LossConfiguration,
)
from specforge.algorithms.objectives.losses import TokenLoss
from specforge.algorithms.objectives.moe_balance import (
    BALANCE_LOAD,
    EXPERT_COUNTS,
    MoEBalancer,
    count_tokens_per_expert,
    dispatch_balance,
    moe_balance_loss,
)
from specforge.algorithms.objectives.plan import LossPlan, LossTerm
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

    def test_option_is_validated_and_needs_a_biased_moe_draft(self):
        options = {"num_anchors": 2, "bias_update_rate": 0.001}
        resolved = resolve_objective("DSparkDraftModel", options=options)
        # The registry takes the balancing option for objectives that provide routing.
        self.assertFalse(hasattr(resolved.objective, "bias_update_rate"))
        self.assertEqual(
            resolved.statistics_settings,
            {"bias_update_rate": 0.001, "aux_loss_type": "microbatch_wise"},
        )
        with self.assertRaisesRegex(ValueError, "aux_loss_type"):
            resolve_objective(
                "DSparkDraftModel", options={"aux_loss_type": "sequence_wise"}
            )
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
        runtime = build_objective_model(
            build_draft_model(moe_model_config()), options={"num_anchors": 2}
        )
        self.assertIsNone(runtime.statistics)
        self.assertEqual(runtime.after_step_statistics, ())
        # The balance term alone needs the balancer too; the bias then stays.
        balanced = build_objective_model(
            build_draft_model(moe_model_config()),
            options={"num_anchors": 2},
            loss={"terms": {"moe_balance": {"coefficient": 0.5}}},
        )
        self.assertEqual(balanced.statistics.rate, 0.0)
        self.assertEqual(balanced.after_step_statistics, (EXPERT_COUNTS,))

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
        with torch.no_grad():  # an evaluation forward reports no statistic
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

    def test_the_loss_matches_transformers(self):
        from transformers.models.qwen3_moe.modeling_qwen3_moe import (
            load_balancing_loss_func,
        )

        torch.manual_seed(0)
        B, S, E, K = 2, 6, 4, 2
        logits = torch.randn(B * S, E, requires_grad=True)
        scores = logits.softmax(-1)
        expert_ids = scores.topk(K, dim=-1).indices
        output = SimpleNamespace(expert_routing=(ExpertRouting(expert_ids, scores),))
        mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0]])
        for attention_mask in (None, mask):
            with self.subTest(masked=attention_mask is not None):
                want = load_balancing_loss_func((logits,), E, K, attention_mask)
                keep = (
                    torch.ones(B * S, dtype=torch.bool)
                    if attention_mask is None
                    else attention_mask.reshape(-1).bool()
                )
                load = (count_tokens_per_expert(expert_ids, keep, E),)
                # Transformers sums the K slots of each token: K times the per-token form.
                torch.testing.assert_close(
                    K * moe_balance_loss(output, keep, load), want
                )
        uniform = SimpleNamespace(
            expert_routing=(ExpertRouting(expert_ids, torch.full((B * S, E), 1.0 / E)),)
        )
        torch.testing.assert_close(
            moe_balance_loss(
                uniform, torch.ones(B * S, dtype=torch.bool), (torch.full((E,), 2),)
            ),
            torch.tensor(1.0),
        )
        none = torch.zeros(B * S, dtype=torch.bool)
        loss = moe_balance_loss(
            output, none, (count_tokens_per_expert(expert_ids, none, E),)
        )
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(torch.all(logits.grad == 0))

    def test_the_balanced_plan_adds_the_term_while_on_and_counts_the_given_mask(self):
        """The plan gains the term only while it is on; the counts take the forward's token mask in routing order either way."""
        config = moe_model_config()
        model = build_draft_model(config)
        (layer,) = [m for m in model.modules() if isinstance(m, MoEFFN)]
        E, K = layer.config.num_experts, layer.config.num_experts_per_tok
        torch.manual_seed(0)
        scores = torch.randn(2 * 6, E, requires_grad=True).softmax(-1)
        ids = scores.topk(K, dim=-1).indices
        output = SimpleNamespace(
            expert_routing=(ExpertRouting(ids, scores),), hidden_states=scores
        )
        keep = torch.tensor([[True] * 4 + [False] * 2, [False] + [True] * 5])
        counts = count_tokens_per_expert(ids, keep.reshape(-1), E)
        self.assertEqual(counts.sum().item(), 9 * K)
        head = nn.Linear(32, config.vocab_size, bias=False)
        for coefficient in (0.0, 0.5):
            with self.subTest(coefficient=coefficient):
                runtime = build_objective_model(
                    model,
                    options={"num_anchors": 2, "bias_update_rate": 0.01},
                    loss={"terms": {"moe_balance": {"coefficient": coefficient}}},
                    target_head=head,
                )
                plan, values, statistics = runtime.balanced_plan(
                    (LossTerm(),), output, keep, {}
                )
                self.assertTrue(torch.equal(statistics[EXPERT_COUNTS], counts))
                if not coefficient:
                    self.assertEqual((len(plan.terms), values), (1, {}))
                    continue
                term = plan.terms[1]
                self.assertEqual(
                    (term.output, term.reduction), ("moe_balance", "scalar")
                )
                self.assertEqual(set(values), {1})
                expected = moe_balance_loss(output, keep.reshape(-1), (counts,))
                torch.testing.assert_close(values[1], expected)
                self.assertTrue(values[1].requires_grad)
        # Without a balancer the plan is the protocol's own and no statistic travels.
        dense = build_objective_model(build_draft_model(dense_config()))
        plan, values, statistics = dense.balanced_plan((LossTerm(),), output, keep, {})
        self.assertEqual((len(plan.terms), values, statistics), (1, {}, {}))

    def test_batch_wise_pools_the_load_through_a_replay_statistic(self):
        """batch_wise with the term on declares a replay statistic; the pooled load reaches the loss, the counts stay the forward's."""
        config = moe_model_config()
        model = build_draft_model(config)
        head = nn.Linear(32, config.vocab_size, bias=False)
        (layer,) = [m for m in model.modules() if isinstance(m, MoEFFN)]
        E, K = layer.config.num_experts, layer.config.num_experts_per_tok

        def runtime_with(aux_loss_type, coefficient):
            return build_objective_model(
                model,
                options={"num_anchors": 2, "aux_loss_type": aux_loss_type},
                loss={"terms": {"moe_balance": {"coefficient": coefficient}}},
                target_head=head,
            )

        # Only batch_wise with the term on needs the window pooled before the gradient pass.
        for aux_loss_type, coefficient, declared in (
            ("batch_wise", 0.5, (BALANCE_LOAD,)),
            ("microbatch_wise", 0.5, ()),
            ("batch_wise", 0.0, ()),
        ):
            with self.subTest(aux_loss_type=aux_loss_type, coefficient=coefficient):
                options = {"num_anchors": 2, "aux_loss_type": aux_loss_type}
                if not coefficient:
                    options["bias_update_rate"] = (
                        0.01  # the bias alone keeps no prepass
                    )
                runtime = build_objective_model(
                    model,
                    options=options,
                    loss={"terms": {"moe_balance": {"coefficient": coefficient}}},
                    target_head=head,
                )
                self.assertEqual(runtime.replay_statistics, declared)
                self.assertEqual(program_spec(runtime).replay_statistics, declared)
                self.assertEqual(runtime.after_step_statistics, (EXPERT_COUNTS,))
                self.assertEqual(
                    runtime.statistics.settings["aux_loss_type"], aux_loss_type
                )
        runtime = runtime_with("batch_wise", 0.5)
        pooled = torch.tensor([7, 1, 1, 1])
        # The pooled sums ride into the forward as they are; None otherwise.
        self.assertEqual(
            runtime.replay_arguments({}, prepass=True), {BALANCE_LOAD: None}
        )
        self.assertEqual(runtime.replay_arguments({}), {BALANCE_LOAD: None})
        self.assertIs(
            runtime.replay_arguments({BALANCE_LOAD: pooled})[BALANCE_LOAD], pooled
        )
        torch.manual_seed(0)
        scores = torch.randn(2 * 6, E, requires_grad=True).softmax(-1)
        ids = scores.topk(K, dim=-1).indices
        output = SimpleNamespace(
            expert_routing=(ExpertRouting(ids, scores),), hidden_states=scores
        )
        keep = torch.ones(2, 6, dtype=torch.bool)
        counts = count_tokens_per_expert(ids, keep.reshape(-1), E)
        plan, values, statistics = runtime.balanced_plan(
            (LossTerm(),), output, keep, {BALANCE_LOAD: pooled}
        )
        torch.testing.assert_close(
            values[1], moe_balance_loss(output, keep.reshape(-1), (pooled,))
        )
        self.assertTrue(torch.equal(statistics[EXPERT_COUNTS], counts))
        own, _, _ = runtime.balanced_plan(
            (LossTerm(),), output, keep, {BALANCE_LOAD: None}
        )
        # A prepass forward returns the counts under the replay statistic's name, nothing else: no loss projection.
        batch = training_batch(config)
        torch.manual_seed(1)
        with patch(
            "specforge.algorithms.objectives.execution.execute_batch",
            side_effect=AssertionError("the prepass projected the loss"),
        ):
            result = runtime(
                batch, step=0, total_steps=1, prepass=True, **{BALANCE_LOAD: None}
            )
        self.assertEqual(set(result.statistics), {BALANCE_LOAD})
        self.assertEqual(result.statistics[BALANCE_LOAD].sum().item(), 2 * 4 * K)
        torch.manual_seed(1)
        trained = runtime(batch, step=0, total_steps=1, **{BALANCE_LOAD: None})
        self.assertEqual(set(trained.statistics), {EXPERT_COUNTS})
        self.assertTrue(
            torch.equal(
                trained.statistics[EXPERT_COUNTS], result.statistics[BALANCE_LOAD]
            )
        )

    def test_an_off_term_may_stay_out_of_the_plan(self):
        """bind tolerates a configured term the plan leaves out only while its coefficient is 0."""
        token = ConfiguredLoss(TokenLoss("ce"), 1.0)
        off = LossConfiguration(
            {"token": token, "moe_balance": ConfiguredLoss(TokenLoss("value"), 0.0)}
        )
        self.assertEqual(len(off.bind(LossPlan((LossTerm(),))).terms), 1)
        on = LossConfiguration(
            {"token": token, "moe_balance": ConfiguredLoss(TokenLoss("value"), 0.5)}
        )
        with self.assertRaisesRegex(ValueError, "do not match configured terms"):
            on.bind(LossPlan((LossTerm(),)))
        balance = LossTerm("moe_balance", 1.0, TokenLoss("value"), reduction="scalar")
        self.assertEqual(len(on.bind(LossPlan((LossTerm(), balance))).terms), 2)
        with self.assertRaisesRegex(ValueError, "do not match configured terms"):
            off.bind(LossPlan((LossTerm(), LossTerm("confidence"))))

    def test_the_term_folds_into_the_loss_for_dflash_and_dspark(self):
        """The executor adds the term once, weighted by its coefficient, beside the token loss."""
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
                torch.manual_seed(11)
                model = build_draft_model(moe_config)
                head = nn.Linear(32, config.vocab_size, bias=False)
                batch = training_batch(config)
                plain = build_objective_model(
                    model, options={"num_anchors": 2}, target_head=head
                )
                runtime = build_objective_model(
                    model,
                    options={"num_anchors": 2},
                    loss={"terms": {"moe_balance": {"coefficient": 0.5}}},
                    target_head=head,
                )
                torch.manual_seed(1)
                base = plain(batch, step=1, total_steps=10)
                torch.manual_seed(1)
                result = runtime(batch, step=1, total_steps=10)
                aux, one = result.ratios["moe_balance"]
                self.assertEqual(one.item(), 1.0)
                self.assertGreater(aux.item(), 0.0)
                self.assertNotIn("moe_balance", base.ratios)
                torch.testing.assert_close(result.loss, base.loss + 0.5 * aux)
                self.assertEqual(
                    result.statistics[EXPERT_COUNTS].numel(),
                    sum(runtime.statistics.sizes),
                )
                result.loss.backward()
                gate = [m for m in model.modules() if isinstance(m, MoEFFN)][0].gate
                self.assertIsNotNone(gate.weight.grad)
                # The bias stays with no rate; the step still reports its balance.
                before = gate.expert_bias.clone()
                metrics = runtime.apply_statistics(result.statistics)
                self.assertEqual(set(metrics), {"moe/step_balance"})
                torch.testing.assert_close(gate.expert_bias, before)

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


if __name__ == "__main__":
    unittest.main()
