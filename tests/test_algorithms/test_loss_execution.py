"""Optimized execution preserves supervision, reductions and parameter gradients."""

import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import torch
from torch import nn

from specforge.algorithms.objectives.execution import execute_batch
from specforge.algorithms.objectives.execution_options import LossExecution
from specforge.algorithms.objectives.implementations.registry import _IMPLEMENTATIONS
from specforge.algorithms.objectives.losses import PositionWeighting, TokenLoss
from specforge.algorithms.objectives.predictions import (
    PredictionBatch,
    Predictions,
    Teacher,
)
from specforge.algorithms.objectives.projection import Projection
from tests.test_algorithms.test_objective_contracts import build_runtime
from tests.test_algorithms.test_objectives import training_batch


class LossExecutionTest(unittest.TestCase):
    def test_chunk_checkpoint_and_trim_preserve_objectives(self):
        for architecture in (
            "DFlashDraftModel",
            "DFlash2DraftModel",
            "DominoDraftModel",
            "DSparkDraftModel",
            "DSpineDraftModel",
            "Eagle3DraftModel",
            "PEagleDraftModel",
            "MTPDraftModel",
        ):
            options = (
                {"num_anchors": 3}
                if architecture
                not in ("Eagle3DraftModel", "PEagleDraftModel", "MTPDraftModel")
                else {}
            )
            config, runtime = build_runtime(architecture, options=options)
            batch = training_batch(config)
            for weighting in (None, {"kind": "dpace"}):
                if weighting and architecture == "MTPDraftModel":
                    continue
                if weighting:
                    runtime.weighting = PositionWeighting(**weighting)
                expected = None
                for checkpoint, trim, chunk in (
                    (False, False, 0),
                    (False, False, 1),
                    (True, True, 1),
                ):
                    with self.subTest(
                        architecture=architecture,
                        weighting=weighting,
                        checkpoint=checkpoint,
                    ):
                        runtime.execution = LossExecution(
                            chunk_size=chunk, checkpoint=checkpoint, trim=trim
                        )
                        runtime.zero_grad(set_to_none=True)
                        torch.manual_seed(19)
                        result = runtime(
                            batch,
                            step=1,
                            total_steps=10,
                            alignment_ce=torch.tensor(0.5),
                        )
                        result.loss.backward()
                        actual = (
                            result.loss.detach(),
                            result.denominator,
                            {
                                n: p.grad.clone()
                                for n, p in runtime.named_parameters()
                                if p.grad is not None
                            },
                            result.ratios,
                        )
                        if expected is None:
                            expected = actual
                        else:
                            torch.testing.assert_close(
                                actual, expected, rtol=5e-4, atol=3e-5
                            )

    def test_compact_teacher_and_trim_do_not_project_full_vocabulary(self):
        for architecture in ("Eagle3DraftModel", "PEagleDraftModel"):
            config, runtime = build_runtime(architecture)
            batch = training_batch(config)
            batch.pop("target_logits", None)
            expected = None
            for compact in (None, 7):
                with self.subTest(architecture=architecture, chunk=compact):
                    runtime.execution = LossExecution(
                        chunk_size=2,
                        checkpoint=True,
                        teacher_chunk_size=compact,
                        trim=bool(compact),
                    )
                    runtime.zero_grad(set_to_none=True)
                    torch.manual_seed(23)
                    with patch.object(
                        runtime.target_head,
                        "forward",
                        wraps=runtime.target_head.forward,
                    ) as head:
                        result = runtime(batch, step=0, total_steps=10)
                        result.loss.backward()
                    actual = (
                        result.loss.detach(),
                        result.ratios,
                        {
                            n: p.grad.clone()
                            for n, p in runtime.named_parameters()
                            if p.grad is not None
                        },
                    )
                    if compact is None:
                        self.assertGreater(head.call_count, 0)
                        expected = actual
                    else:
                        self.assertEqual(head.call_count, 0)
                        torch.testing.assert_close(
                            actual, expected, rtol=3e-4, atol=2e-5
                        )

    def _teacher_checkpoint_result(self, *, device, force_fallback):
        cuda = device == "cuda"
        dtype = torch.bfloat16 if cuda else None
        config, runtime = build_runtime(
            "DSparkDraftModel", dtype=dtype, options={"num_anchors": 3}
        )
        runtime.execution = LossExecution(chunk_size=1, checkpoint=True)
        if force_fallback:
            runtime.target_head.register_forward_hook(lambda *_args: None)
        if cuda:
            runtime.draft_model.to(device=device, dtype=dtype)
            runtime.target_head.to(device=device, dtype=dtype)
        torch.manual_seed(0)
        batch = training_batch(config, device=device)
        if dtype is not None:
            batch = {
                key: value.to(dtype=dtype) if value.is_floating_point() else value
                for key, value in batch.items()
            }
        with patch.object(
            runtime.target_head, "forward", wraps=runtime.target_head.forward
        ) as calls:
            torch.manual_seed(19)
            result = runtime(
                batch,
                step=1,
                total_steps=10,
                collect_detailed_metrics=False,
            )
            result.loss.backward()
        if cuda:
            torch.cuda.synchronize()
        metrics = (result.loss.detach(), result.denominator, result.ratios)
        gradients = {
            name: parameter.grad.detach().clone()
            for name, parameter in runtime.named_parameters()
            if parameter.grad is not None
        }
        rng = (
            torch.random.get_rng_state(),
            torch.cuda.get_rng_state() if cuda else None,
        )
        return metrics, gradients, calls.call_count, rng

    def test_frozen_teacher_is_not_replayed(self):
        devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
        for device in devices:
            with self.subTest(device=device):
                expected, expected_grad, expected_calls, expected_rng = (
                    self._teacher_checkpoint_result(device=device, force_fallback=True)
                )
                actual, actual_grad, calls, rng = self._teacher_checkpoint_result(
                    device=device, force_fallback=False
                )
                # Three chunks retain checkpointing; only the frozen-head replay
                # is removed. A hook forces the original fallback for comparison.
                self.assertEqual(expected_calls, 6)
                self.assertEqual(calls, 3)
                tolerance = {"rtol": 5e-4, "atol": 3e-5} if device == "cuda" else {}
                torch.testing.assert_close(actual, expected, **tolerance)
                self.assertEqual(actual_grad.keys(), expected_grad.keys())
                for name in actual_grad:
                    torch.testing.assert_close(
                        actual_grad[name], expected_grad[name], **tolerance
                    )
                for state, expected_state in zip(rng, expected_rng, strict=True):
                    if state is None or expected_state is None:
                        self.assertIs(state, expected_state)
                    else:
                        self.assertTrue(torch.equal(state, expected_state))

    def test_frozen_teacher_checkpoint_fallbacks(self):
        torch.manual_seed(23)
        hidden = torch.randn(2, 1, 3, requires_grad=True)
        draft = nn.Linear(3, 3, bias=False)
        teacher = nn.Linear(3, 3, bias=False)
        base = Predictions(
            hidden=hidden,
            projection=Projection(lambda value: {"logits": draft(value)}),
            mask=torch.ones(2, 1),
            positions=torch.zeros(2, 1, dtype=torch.long),
            labels=torch.zeros(2, 1, dtype=torch.long),
            teacher=Teacher(torch.randn(2, 1, 3), teacher),
        )
        cases = (
            ("unused teacher", {}, 0),
            (
                "draft_to_target",
                {
                    "requires": frozenset({"teacher_logits"}),
                    "draft_to_target": torch.zeros(3, dtype=torch.long),
                },
                4,  # Both chunks retain forward and replay projection.
            ),
        )
        for name, overrides, expected_calls in cases:
            with (
                self.subTest(case=name),
                patch.object(teacher, "forward", wraps=teacher.forward) as calls,
            ):
                result = execute_batch(
                    PredictionBatch((replace(base, **overrides),)),
                    TokenLoss("ce"),
                    PositionWeighting(),
                    training=True,
                    execution=LossExecution(chunk_size=1, checkpoint=True),
                )
                result.loss.backward()
            self.assertEqual(calls.call_count, expected_calls)

    def test_vocabulary_mapping_and_compact_teacher_keep_their_fallbacks(self):
        torch.manual_seed(23)
        hidden = torch.randn(4, 2, 5, requires_grad=True)
        captured = torch.randn(4, 2, 5)
        draft = nn.Linear(5, 3, bias=False)
        teacher = nn.Linear(5, 7, bias=False)
        vocab_mask = torch.tensor([False, True, False, True, False, False, True])
        predictions = Predictions(
            hidden=hidden,
            projection=Projection(lambda value: {"logits": draft(value)}),
            mask=torch.ones(4, 2),
            positions=torch.arange(2).expand(4, 2),
            labels=torch.randint(7, (4, 2)),
            teacher=Teacher(captured, teacher),
            default_loss=TokenLoss("ce_l1"),
            vocab_mask=vocab_mask,
            draft_to_target=torch.tensor([1, 2, 3]),
        )

        def run(checkpoint, teacher_chunk_size):
            with patch.object(teacher, "forward", wraps=teacher.forward) as calls:
                result = execute_batch(
                    PredictionBatch((predictions,)),
                    None,
                    PositionWeighting(),
                    training=True,
                    execution=LossExecution(
                        chunk_size=2,
                        checkpoint=checkpoint,
                        teacher_chunk_size=teacher_chunk_size,
                    ),
                )
                gradients = torch.autograd.grad(result.loss, (hidden, draft.weight))
            return (
                (result.loss.detach(), result.denominator, result.ratios),
                gradients,
                calls.call_count,
            )

        for compact in (None, 3):
            with self.subTest(teacher_chunk_size=compact):
                expected, expected_gradients, _ = run(False, compact)
                actual, actual_gradients, calls = run(True, compact)
                self.assertEqual(calls, 0 if compact else 4)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(actual_gradients, expected_gradients)

    def test_empty_trim_and_fractional_weights(self):
        hidden = torch.randn(5, 1, 8, requires_grad=True)
        head = nn.Linear(8, 17, bias=False)
        for mask in (
            torch.zeros(5, 1),
            torch.tensor([[0.2], [0.0], [0.5], [0.0], [0.1]]),
        ):
            predictions = Predictions(
                hidden=hidden,
                projection=Projection(lambda h: {"logits": head(h)}),
                mask=mask,
                positions=torch.zeros(5, 1, dtype=torch.long),
                labels=torch.zeros(5, 1, dtype=torch.long),
                denominator=torch.tensor(5.0),
            )
            values = []
            for trim in (False, True):
                head.zero_grad(set_to_none=True)
                hidden.grad = None
                with patch.object(head, "forward", wraps=head.forward) as calls:
                    result = execute_batch(
                        PredictionBatch((predictions,), reduction="sum_means"),
                        TokenLoss(kind="ce"),
                        PositionWeighting(),
                        training=True,
                        execution=LossExecution(chunk_size=2, trim=trim),
                    )
                    result.loss.backward()
                values.append(
                    (
                        result.loss.detach(),
                        hidden.grad.clone(),
                        head.weight.grad.clone(),
                    )
                )
                self.assertTrue(
                    all(call.args[0].shape[0] <= 2 for call in calls.call_args_list)
                )
            torch.testing.assert_close(values[0], values[1])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fused_losses_match_eager_values_and_gradients(self):
        for dtype in (torch.float32, torch.bfloat16):
            logits = torch.randn(
                3, 2, 67, device="cuda", dtype=dtype, requires_grad=True
            )
            teacher = torch.randn_like(logits)
            labels = torch.randint(67, (3, 2), device="cuda")
            for kind in (
                "ce",
                "soft_ce",
                "ce_l1",
                "kl",
                "reverse_kl",
                "js",
                "tv",
                "nla",
                "renyi_half",
                "neg_log_overlap",
                "lk",
                "lk_lambda",
            ):
                with self.subTest(dtype=dtype, kind=kind):
                    loss = TokenLoss(kind=kind)
                    # LK uses complete-set statistics even when chunking is requested.
                    from specforge.algorithms.objectives.losses import LossContext

                    context = LossContext(torch.ones_like(labels))
                    reference = loss(logits, labels, teacher=teacher, context=context)
                    (expected_grad,) = torch.autograd.grad(reference.sum(), logits)
                    entry = _IMPLEMENTATIONS["token_" + kind]
                    compute = entry.compute
                    optimized = Mock(wraps=compute)
                    prediction = Predictions(
                        hidden=logits,
                        projection=Projection(lambda x: {"logits": x}),
                        mask=torch.ones_like(labels),
                        positions=torch.zeros_like(labels),
                        labels=labels,
                        teacher=Teacher(teacher),
                    )
                    with patch.dict(
                        _IMPLEMENTATIONS,
                        {entry.name: replace(entry, compute=optimized)},
                    ):
                        actual = execute_batch(
                            PredictionBatch((prediction,)),
                            loss,
                            PositionWeighting(),
                            training=True,
                            execution=LossExecution(fused=True),
                        ).numerator
                    optimized.assert_called_once()
                    (actual_grad,) = torch.autograd.grad(actual.sum(), logits)
                    self.assertIsNotNone(compute)
                    tolerance = 0.02 if dtype == torch.bfloat16 else 2e-4
                    torch.testing.assert_close(
                        actual, reference.sum(), rtol=tolerance, atol=2e-5
                    )
                    torch.testing.assert_close(
                        actual_grad,
                        expected_grad,
                        rtol=tolerance,
                        atol=tolerance * 0.01,
                    )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_canonical_fused_convolution_values_and_gradients(self):
        from specforge.config.draft.conv import GroupedCausalConvSpec
        from specforge.modeling.draft.layers.conv import triton as kernels
        from specforge.modeling.draft.layers.conv.grouped_causal import (
            GroupedCausalConv,
        )
        from specforge.modeling.draft.layers.kernels import configure_kernels

        conv = GroupedCausalConv(
            GroupedCausalConvSpec(kernel_size=3, group_size=4),
            hidden_size=32,
            block_size=4,
            device="cuda",
            dtype=torch.float32,
        )
        with torch.no_grad():
            conv.base_kernel.normal_(std=0.1)
            conv.kernel_projection.weight.normal_(std=0.05)
        hidden = torch.randn(
            2, 8, 32, device="cuda", dtype=torch.float32, requires_grad=True
        )
        results = []
        for fused in (False, True):
            configure_kernels(conv, use_fused_conv=fused)
            with patch.object(
                kernels,
                "dflash2_grouped_conv_fused",
                wraps=kernels.dflash2_grouped_conv_fused,
            ) as kernel:
                first, coefficients = conv.prepare(hidden)
                output = conv.finish(first.tanh(), coefficients)
                gradients = torch.autograd.grad(
                    output.float().square().sum(), (hidden, *conv.parameters())
                )
            self.assertEqual(kernel.call_count, 2 if fused else 0)
            results.append((output, gradients))
        tolerance = 2e-4
        torch.testing.assert_close(
            results[1], results[0], rtol=tolerance, atol=tolerance * 0.1
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fused_auxiliary_and_domino_objectives(self):
        from specforge.losses import domino as domino_loss

        for architecture in (
            "DFlash2DraftModel",
            "DominoDraftModel",
            "DSparkDraftModel",
            "DSpineDraftModel",
        ):
            config, runtime = build_runtime(architecture, options={"num_anchors": 3})
            runtime.cuda()
            for name in config.target_bindings:
                runtime.draft_model.get_submodule(name).load_target_weight(
                    torch.randn(config.vocab_size, config.hidden_size, device="cuda")
                )
            batch = {k: v.cuda() for k, v in training_batch(config).items()}
            expected = None
            for fused in (False, True):
                with self.subTest(architecture=architecture, fused=fused):
                    runtime.execution = LossExecution(
                        chunk_size=1, checkpoint=True, fused=fused is True
                    )
                    runtime.zero_grad(set_to_none=True)
                    torch.manual_seed(31)
                    with patch.object(
                        domino_loss,
                        "domino_weighted_cross_entropy",
                        wraps=domino_loss.domino_weighted_cross_entropy,
                    ) as kernel:
                        result = runtime(
                            batch,
                            step=1,
                            total_steps=10,
                            alignment_ce=torch.tensor(0.5, device="cuda"),
                        )
                        result.loss.backward()
                    actual = (
                        result.loss.detach(),
                        {
                            n: p.grad.clone()
                            for n, p in runtime.named_parameters()
                            if p.grad is not None
                        },
                    )
                    if not fused:
                        expected = actual
                    else:
                        single_pass = {
                            "DFlash2DraftModel": "token_ce",
                            "DSpineDraftModel": "token_ce_l1",
                        }
                        if architecture in single_pass:
                            self.assertEqual(
                                runtime.loss_implementations.names["0:0"],
                                single_pass[architecture],
                            )
                            self.assertNotIn(
                                "0/compute/candidates:0",
                                runtime.loss_implementations.names,
                            )
                        torch.testing.assert_close(
                            actual, expected, rtol=8e-4, atol=3e-5
                        )
                        if architecture == "DominoDraftModel":
                            self.assertGreater(kernel.call_count, 0)
                        if architecture == "DFlash2DraftModel":
                            saved = dict(runtime.loss_implementations.names)
                            saved["0:0"] = "reference"
                            runtime.loss_implementations.restore(saved)
                            with self.assertRaisesRegex(
                                ValueError, "changed on resume"
                            ):
                                runtime(batch, step=1, total_steps=10)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fused_soft_ce_matches_eager_real_vocabulary(self):
        from specforge.losses.fused import fused_soft_ce_loss

        torch.manual_seed(1175)
        logits = torch.randn(2, 3, 128256, device="cuda", dtype=torch.bfloat16)
        teacher = torch.randn_like(logits)
        mask = torch.tensor([[1, 0, 1], [0, 1, 1]], device="cuda")
        expected_input = logits.clone().requires_grad_()
        actual_input = logits.clone().requires_grad_()
        expected = (
            -(teacher.float().softmax(-1) * expected_input.float().log_softmax(-1)).sum(
                -1
            )
            * mask
        ).mean()
        actual = (fused_soft_ce_loss(actual_input, teacher) * mask).mean()
        (expected_grad,) = torch.autograd.grad(expected, expected_input)
        (actual_grad,) = torch.autograd.grad(actual, actual_input)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0.02, atol=2e-8)
        self.assertEqual(torch.count_nonzero(actual_grad[mask == 0]), 0)

    def test_fused_loss_rejects_unsupported_device_and_dtype(self):
        inputs = [("cpu", torch.float32), ("cpu", torch.float64)]
        if torch.cuda.is_available():
            inputs.append(("cuda", torch.float64))
        for device, dtype in inputs:
            with self.subTest(device=device, dtype=dtype):
                config, runtime = build_runtime(
                    "DSparkDraftModel", options={"num_anchors": 2}
                )
                runtime = runtime.to(device=device, dtype=dtype)
                runtime.execution = LossExecution(fused=True)
                batch = {
                    key: value.to(device)
                    for key, value in training_batch(config).items()
                }
                with self.assertRaisesRegex(ValueError, "requires CUDA/ROCm"):
                    runtime(batch, step=0, total_steps=1)

    def test_checkpoint_false_does_not_recompute(self):
        from torch.utils.checkpoint import checkpoint

        config, runtime = build_runtime("MTPDraftModel")
        for chunk_size in (0, 1, 4096):
            for enabled in (False, True):
                runtime.execution = LossExecution(
                    chunk_size=chunk_size, checkpoint=enabled
                )
                with patch(
                    "torch.utils.checkpoint.checkpoint", wraps=checkpoint
                ) as calls:
                    runtime(
                        training_batch(config), step=0, total_steps=1
                    ).loss.backward()
                self.assertEqual(calls.called, enabled and chunk_size == 1)

    def test_fused_conv_rejects_invalid_configuration(self):
        from specforge.config.draft.conv import GroupedCausalConvSpec
        from specforge.modeling.draft.layers.conv.grouped_causal import (
            GroupedCausalConv,
        )
        from specforge.modeling.draft.layers.kernels import configure_kernels

        with self.assertRaisesRegex(ValueError, "requires a grouped convolution"):
            configure_kernels(nn.Linear(4, 4), use_fused_conv=True)
        conv = GroupedCausalConv(
            GroupedCausalConvSpec(kernel_size=2, group_size=4),
            hidden_size=4,
            block_size=2,
        )
        with self.assertRaisesRegex(ValueError, "CUDA"):
            configure_kernels(conv, use_fused_conv=True)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fused_conv_rejects_runtime_fallbacks(self):
        from specforge.config.draft.conv import GroupedCausalConvSpec
        from specforge.modeling.draft.layers.conv.grouped_causal import (
            GroupedCausalConv,
        )
        from specforge.modeling.draft.layers.kernels import configure_kernels

        conv = GroupedCausalConv(
            GroupedCausalConvSpec(kernel_size=2, group_size=4),
            hidden_size=8,
            block_size=2,
            device="cuda",
        )
        for group_size in (3, 2048):
            invalid = GroupedCausalConv(
                GroupedCausalConvSpec(kernel_size=2, group_size=group_size),
                hidden_size=group_size,
                block_size=2,
                device="cuda",
            )
            with self.assertRaisesRegex(ValueError, "power-of-two"):
                configure_kernels(invalid, use_fused_conv=True)
        configure_kernels(conv, use_fused_conv=True)
        hidden = torch.randn(1, 2, 8, device="cuda")
        _, coefficients = conv.prepare(hidden)
        with self.assertRaisesRegex(ValueError, "matching"):
            conv.finish(hidden.to(torch.bfloat16), coefficients)
        with patch("torch.compiler.is_compiling", return_value=True):
            with self.assertRaisesRegex(ValueError, "torch.compile"):
                conv.prepare(hidden)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_selection_is_logged_recorded_and_checked_on_resume(self):
        from specforge.algorithms.objectives.implementations.registry import (
            ExecutionSelection,
        )

        logits = torch.randn(3, 1, 17, device="cuda", requires_grad=True)
        prediction = Predictions(
            hidden=logits,
            projection=Projection(lambda x: {"logits": x}),
            mask=torch.ones(3, 1, device="cuda"),
            positions=torch.zeros(3, 1, device="cuda", dtype=torch.long),
            labels=torch.zeros(3, 1, device="cuda", dtype=torch.long),
        )

        def run(selection, p=prediction, *, fused=True):
            return execute_batch(
                PredictionBatch((p,)),
                TokenLoss(kind="ce"),
                PositionWeighting(),
                training=True,
                execution=LossExecution(fused=fused),
                selection=selection,
            )

        selected = ExecutionSelection()
        with self.assertLogs(
            "specforge.algorithms.objectives.implementations.registry", level="INFO"
        ) as logs:
            run(selected, prediction.select(slice(0, 0))).loss.backward()
            expected = run(selected).loss
            run(selected)
        self.assertEqual(len(logs.output), 1)
        self.assertEqual(selected.names, {"0:0": "token_ce"})
        restored = ExecutionSelection()
        restored.restore(selected.names)
        torch.testing.assert_close(run(restored).loss, expected)
        restored.restore({"0:0": "linear_ce"})
        with self.assertRaisesRegex(ValueError, "changed on resume"):
            run(restored)
        # An unsupported loss contract raises under fused=True and is a visible
        # reference fallback under fused=None.
        with patch.dict(
            _IMPLEMENTATIONS,
            {k: v for k, v in _IMPLEMENTATIONS.items() if v.category == "reference"},
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "No fused implementation supports"):
                run(ExecutionSelection(), fused=True)
            with self.assertLogs(
                "specforge.algorithms.objectives.implementations.registry", level="INFO"
            ) as logs:
                fallback = ExecutionSelection()
                torch.testing.assert_close(run(fallback, fused=None).loss, expected)
        self.assertEqual(fallback.names, {"0:0": "reference"})
        self.assertIn("reference", logs.output[0])

    def test_execution_options_reject_invalid_values(self):
        for values in (
            {"chunk_size": -1},
            {"teacher_chunk_size": 0},
            {"checkpoint": 1},
            {"fused": "yes"},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                LossExecution(**values)

    def test_chunked_dpace_forks_rng_with_device_type(self):
        from contextlib import nullcontext
        from types import SimpleNamespace

        hidden = torch.randn(4, 2, 5, requires_grad=True)
        labels = torch.zeros(4, 2, dtype=torch.long)
        draws = {False: [], True: []}

        def stochastic_project(x):
            raw = x._tensor if hasattr(x, "_tensor") else x
            noise = torch.randn_like(raw)
            draws[torch.is_grad_enabled()].append(noise.detach().clone())
            return {"logits": raw + 0.1 * noise}

        base = Predictions(
            hidden=hidden,
            projection=Projection(stochastic_project),
            mask=torch.ones(4, 2),
            positions=torch.arange(2).expand(4, 2),
            chain_ids=torch.arange(4)[:, None].expand(4, 2),
            sequence_ids=torch.zeros(4, 2, dtype=torch.long),
            labels=labels,
        )

        def run_dpace(pred):
            execute_batch(
                PredictionBatch((pred,)),
                TokenLoss(kind="ce"),
                PositionWeighting(kind="dpace"),
                training=True,
                execution=LossExecution(chunk_size=2, checkpoint=False, fused=False),
            )

        torch.manual_seed(77)
        run_dpace(base)
        self.assertEqual(len(draws[False]), 2)
        for stats_draw, grad_draw in zip(draws[False], draws[True]):
            self.assertTrue(torch.equal(stats_draw, grad_draw))

        class _DeviceHidden:
            def __init__(self, tensor, device):
                self._tensor, self.device = tensor, device
                self.shape, self.ndim = tensor.shape, tensor.ndim

            def __getitem__(self, item):
                return _DeviceHidden(self._tensor[item], self.device)

            def __getattr__(self, name):
                return getattr(self._tensor, name)

        npu_pred = replace(
            base, hidden=_DeviceHidden(hidden, SimpleNamespace(type="npu", index=2))
        )
        with patch("torch.random.fork_rng", return_value=nullcontext()) as fork_rng:
            run_dpace(npu_pred)
        fork_rng.assert_called_once_with(devices=[2], device_type="npu")


class AcceptedDraftTokensTest(unittest.TestCase):
    def test_chain_stops_at_a_miss_or_an_unsupervised_slot(self):
        from specforge.algorithms.objectives.execution import accepted_draft_tokens

        # Slot 0 is the anchor: outside the chain, whatever it holds.
        slots = torch.tensor([False, True, True, True])
        hit = torch.tensor(
            [
                [False, True, True, False],  # two, then a miss
                [False, True, True, True],  # three, but the last is unsupervised
                [True, False, True, True],  # a miss first
                [True, True, True, True],  # no supervised chain slot: not a chain
            ]
        )
        supervised = torch.tensor(
            [
                [False, True, True, True],
                [False, True, True, False],
                [False, True, True, True],
                [True, False, False, False],
            ]
        )
        accepted, chains = accepted_draft_tokens(hit, supervised, slots)
        self.assertEqual((accepted.item(), chains.item()), (4.0, 3.0))

    def test_chain_requires_first_slot_to_be_supervised(self):
        from specforge.algorithms.objectives.execution import accepted_draft_tokens

        # DMTP can leave the first draft slot unsupervised while later slots
        # carry supervision; that unit must not count as a zero-accepted chain.
        slots = torch.tensor([False, True, True, True])
        hit = torch.tensor(
            [
                [False, True, True, True],
                [False, True, True, True],
            ]
        )
        supervised = torch.tensor(
            [
                [False, True, True, False],
                [False, False, True, True],
            ]
        )
        accepted, chains = accepted_draft_tokens(hit, supervised, slots)
        self.assertEqual((accepted.item(), chains.item()), (2.0, 1.0))

    def test_predictions_rejects_acceptance_slots_on_wrong_device(self):
        from types import SimpleNamespace

        class _FakeDeviceTensor:
            def __init__(self, tensor, device):
                self._tensor = tensor
                self.device = device
                self.shape = tensor.shape
                self.ndim = tensor.ndim
                self.dtype = tensor.dtype

        hidden = _FakeDeviceTensor(torch.zeros(2, 3, 4), SimpleNamespace(type="cuda"))
        with self.assertRaisesRegex(ValueError, "hidden states' device"):
            Predictions(
                hidden=hidden,
                projection=Projection(lambda h: {"logits": h}),
                mask=torch.ones(2, 3),
                positions=torch.zeros(2, 3, dtype=torch.long),
                acceptance_slots=torch.ones(3, dtype=torch.bool),
            )

    def test_shifted_domino_caps_accepted_draft_tokens_at_num_draft_tokens(self):
        from tests.test_algorithms.test_objective_goldens import block_runtime

        runtime = block_runtime("domino", shifted=True)
        config = runtime.draft_model.config.draft
        protocol = config.spec_config.protocol
        batch = training_batch(config)
        # Force every prediction to match its target label so the accepted
        # prefix hits the serving cap (num_draft_tokens = block_size - 1).
        original = runtime.block_predictions

        def perfect_predictions(output, blocks, batch_in, **options):
            pred = original(output, blocks, batch_in, **options)
            expected = torch.zeros(protocol.num_model_slots, dtype=torch.bool)
            expected[list(protocol.candidate_positions)] = True
            self.assertTrue(torch.equal(pred.acceptance_slots, expected))
            vocab = config.vocab_size
            labels = pred.labels
            logits = torch.full((*labels.shape, vocab), -10.0)
            logits.scatter_(-1, labels[..., None], 10.0)
            return replace(
                pred,
                mask=torch.ones_like(pred.mask),
                projection=Projection(
                    lambda h, **kw: {"base_logits": logits, "logits": logits}
                ),
            )

        with patch.object(
            runtime, "block_predictions", side_effect=perfect_predictions
        ):
            result = runtime(
                batch, step=1, total_steps=10, collect_detailed_metrics=False
            )
        accepted, chains = result.ratios["accepted_draft_tokens"]
        self.assertGreater(chains.item(), 0.0)
        self.assertAlmostEqual(
            (accepted / chains).item(), float(protocol.num_draft_tokens), places=5
        )

    def test_dflash2_accepted_draft_tokens_reflects_candidate_selector(self):
        config, runtime = build_runtime("DFlash2DraftModel", options={"num_anchors": 2})
        batch = training_batch(config)
        runtime.eval()

        # Make the unary head rank the wrong token 1st and the true label 2nd
        # (inside top_k), while the selector prefers the true label. The loss
        # sees each block without its leading unsupervised slots.
        def controlled_score(
            *, candidate_ids, unary_logits, hidden_states, predecessor_ids
        ):
            labels = true_labels[:, -candidate_ids.shape[1] :]
            return torch.where(
                candidate_ids == labels[..., None],
                torch.full_like(unary_logits, 10.0),
                torch.full_like(unary_logits, -10.0),
            )

        original = runtime.block_predictions
        true_labels = None

        def inject_unary(output, blocks, batch_in, **options):
            nonlocal true_labels
            pred = original(output, blocks, batch_in, **options)
            true_labels = pred.labels
            vocab = config.vocab_size
            wrong = (true_labels + 1) % vocab
            logits = torch.full((*true_labels.shape, vocab), -10.0)
            logits.scatter_(-1, true_labels[..., None], 1.0)
            logits.scatter_(-1, wrong[..., None], 5.0)
            return replace(
                pred,
                projection=Projection(lambda h: {"logits": logits[:, -h.shape[1] :]}),
            )

        with (
            patch.object(runtime, "block_predictions", side_effect=inject_unary),
            patch.object(
                runtime.draft_model.candidate_selector,
                "score_candidates",
                side_effect=controlled_score,
            ),
        ):
            result = runtime(
                batch, step=1, total_steps=10, collect_detailed_metrics=False
            )
        # Unary argmax missed every slot, while the selector accepted the chain.
        self.assertEqual(result.ratios["acc"][0].item(), 0.0)
        accepted, chains = result.ratios["accepted_draft_tokens"]
        self.assertGreater(chains.item(), 0.0)
        self.assertGreater(accepted.item(), 0.0)

    def test_dspine_accepted_draft_tokens_reflects_refinement_head(self):
        config, runtime = build_runtime("DSpineDraftModel", options={"num_anchors": 2})
        batch = training_batch(config)
        runtime.eval()

        # Backbone puts the wrong token 1st and the true label 2nd (in top_k);
        # refinement aligns with the true label's candidate weight row.
        original = runtime.block_predictions
        true_labels = None

        def inject_backbone(output, blocks, batch_in, **options):
            nonlocal true_labels
            pred = original(output, blocks, batch_in, **options)
            true_labels = pred.labels
            vocab = config.vocab_size
            wrong = (true_labels + 1) % vocab
            logits = torch.full((*true_labels.shape, vocab), -10.0)
            logits.scatter_(-1, true_labels[..., None], 1.0)
            logits.scatter_(-1, wrong[..., None], 5.0)
            return replace(
                pred,
                projection=Projection(lambda h: {"logits": logits}),
            )

        def perfect_refine(pre_injection, predecessors):
            weights = runtime.draft_model.lm_head.bound_weight()
            return weights[true_labels] * 10.0

        with (
            patch.object(runtime, "block_predictions", side_effect=inject_backbone),
            patch.object(runtime.draft_model, "refine", side_effect=perfect_refine),
        ):
            result = runtime(batch, step=1, total_steps=10)
        self.assertEqual(result.ratios["acc"][0].item(), 0.0)
        accepted, chains = result.ratios["accepted_draft_tokens"]
        self.assertGreater(chains.item(), 0.0)
        self.assertGreater(accepted.item(), 0.0)

    def test_peagle_emits_per_depth_accuracy_and_simulated_acc_len(self):
        from specforge.eval import Evaluator
        from specforge.runtime.contracts import TrainBatch
        from specforge.training.backend import FSDPTrainingBackend, ParallelConfig
        from specforge.training.contracts import StepContext
        from specforge.training.program import program_spec
        from specforge.training.runner import DataParallelRunner

        config, runtime = build_runtime("PEagleDraftModel", options={"num_depths": 3})
        batch = training_batch(config)
        runtime.eval()
        result = runtime(batch, step=0, total_steps=1, collect_detailed_metrics=False)
        for depth in range(3):
            self.assertIn(f"acc_{depth}", result.ratios)
        self.assertAlmostEqual(
            sum(result.ratios[f"acc_{d}"][0].item() for d in range(3)),
            result.ratios["acc"][0].item(),
            places=5,
        )
        self.assertAlmostEqual(
            sum(result.ratios[f"acc_{d}"][1].item() for d in range(3)),
            result.ratios["acc"][1].item(),
            places=5,
        )
        runner = DataParallelRunner(
            runtime, FSDPTrainingBackend(ParallelConfig()), program_spec(runtime)
        )
        metrics = Evaluator().run(
            runner,
            [TrainBatch(sample_ids=["s0"], strategy="peagle", tensors=batch)],
            StepContext(global_step=0, total_steps=1),
        )
        self.assertIn("eval/per_position_acc", metrics)
        self.assertEqual(len(metrics["eval/per_position_acc"]), 3)
        self.assertIn("eval/simulated_acc_len", metrics)
