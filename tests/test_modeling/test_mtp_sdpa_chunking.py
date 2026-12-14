"""MTP SDPA and chunked head loss preserve loss and gradients."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import torch

from specforge.algorithms.objectives import build_objective_model
from specforge.algorithms.objectives.inputs import sequence_inputs
from specforge.algorithms.objectives.protocols.mtp import (
    MTPObjective,
    prepare_supervised_rows,
)
from specforge.modeling import build_draft_model
from specforge.modeling.draft.layers.attention.kv import AttentionKV
from tests.test_algorithms.test_objectives import training_batch
from tests.test_checkpoint.test_native_presets import native_configs


def owned_mtp_config():
    return replace(
        next(native_configs(small=True)),
        target_bindings=(),
        target_logit_transform=None,
    )


def gradients(model):
    return {name: param.grad for name, param in model.named_parameters()}


class MTPBackendObjectiveTest(unittest.TestCase):
    def test_sdpa_chunked_loss_and_gradients(self):
        cases = [("cpu", torch.float32)]
        if torch.cuda.is_available():
            cases += [("cuda", torch.float32), ("cuda", torch.bfloat16)]
        for device, dtype in cases:
            rtol, atol = (3e-2, 3e-3) if dtype == torch.bfloat16 else (3e-4, 2e-6)
            config = owned_mtp_config()
            torch.manual_seed(31)
            reference = build_draft_model(config, device=device, dtype=dtype)
            batch = training_batch(config, device)
            batch = {
                k: v.to(dtype) if v.is_floating_point() else v for k, v in batch.items()
            }
            batch["position_ids"] = torch.arange(9, device=device)[None] + 17
            batch["attention_mask"][0, -2:] = 0
            batch["loss_mask"][:, 3:5] = 0
            selected = prepare_supervised_rows(batch, config)["mtp_supervised_rows"]
            dense_batch = batch | {
                "mtp_supervised_rows": torch.arange(8, device=device)
            }
            expected = build_objective_model(
                reference, options={"objective_chunk_size": 0}
            )(dense_batch, step=0, total_steps=None)
            expected.loss.backward()
            for chunk_size in (0, 1, 3, 4096):
                with self.subTest(device=device, dtype=dtype, chunk_size=chunk_size):
                    model = build_draft_model(
                        config, device=device, dtype=dtype, backend="sdpa"
                    )
                    model.load_state_dict(reference.state_dict())
                    runtime = build_objective_model(
                        model, options={"objective_chunk_size": chunk_size}
                    )
                    with (
                        patch.object(
                            model.lm_head, "forward", wraps=model.lm_head.forward
                        ) as head,
                        patch.object(
                            torch.nn.functional,
                            "scaled_dot_product_attention",
                            wraps=torch.nn.functional.scaled_dot_product_attention,
                        ) as sdpa,
                    ):
                        actual = runtime(batch, step=0, total_steps=None)
                        self.assertTrue(sdpa.called)
                        self.assertEqual(
                            sum(c.args[0].shape[0] for c in head.call_args_list),
                            selected.numel(),
                        )
                        forward_calls = head.call_count
                        actual.loss.backward()
                        self.assertEqual(
                            head.call_count,
                            forward_calls
                            * (
                                2
                                if 0 < chunk_size < selected.numel()
                                and runtime.execution.checkpoint
                                else 1
                            ),
                        )
                        self.assertLessEqual(
                            max(call.args[0].shape[0] for call in head.call_args_list),
                            chunk_size or 8,
                        )
                    torch.testing.assert_close(
                        actual.loss, expected.loss, rtol=rtol, atol=atol
                    )
                    torch.testing.assert_close(
                        gradients(model), gradients(reference), rtol=rtol, atol=atol
                    )
                    torch.testing.assert_close(actual.ratios, expected.ratios)

    def test_frozen_backbone_and_empty_loss_mask(self):
        model = build_draft_model(owned_mtp_config()).requires_grad_(False)
        model.lm_head.requires_grad_(True)
        batch = training_batch(model.config.draft)
        runtime = build_objective_model(model, options={"objective_chunk_size": 2})
        runtime(batch, step=0, total_steps=None).loss.backward()
        self.assertIsNotNone(model.lm_head.weight.grad)
        batch["loss_mask"].zero_()
        self.assertEqual(runtime(batch, step=0, total_steps=None).loss.item(), 0)

    def test_host_rows_and_empty_backward(self):
        from specforge.runtime.contracts import TrainBatch
        from specforge.training.contracts import StepContext
        from tests.test_runtime._fixtures import forward_program

        config = owned_mtp_config()
        for empty in (False, True):
            model = build_draft_model(config)
            runtime = build_objective_model(model)
            batch = training_batch(config)
            batch["loss_mask"][:, ::2] = 0
            if empty:
                batch["loss_mask"].zero_()
            host = prepare_supervised_rows(batch, config)
            expected = runtime(batch, step=0, total_steps=None)
            with patch.object(runtime, "forward", wraps=runtime.forward) as forward:
                actual = forward_program(
                    runtime,
                    TrainBatch(sample_ids=["test"], strategy="mtp", tensors=batch),
                    StepContext(),
                )
            torch.testing.assert_close(
                forward.call_args.args[0]["mtp_supervised_rows"],
                host["mtp_supervised_rows"],
            )
            torch.testing.assert_close(actual.loss, expected.loss)
            actual.loss.backward()
            if empty:
                for parameter in model.parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertEqual(parameter.grad.count_nonzero().item(), 0)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_host_rows_avoid_device_nonzero(self):
        config = owned_mtp_config()
        batch = training_batch(config)
        batch.update(prepare_supervised_rows(batch, config))
        batch = {key: value.cuda() for key, value in batch.items()}
        runtime = build_objective_model(build_draft_model(config, device="cuda"))
        previous = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            with patch.object(
                torch.Tensor, "nonzero", side_effect=AssertionError("device row lookup")
            ):
                runtime(batch, step=0, total_steps=None).loss.backward()
        finally:
            torch.cuda.set_sync_debug_mode(previous)

    def test_multistep_matches_independent_chains(self):
        torch.manual_seed(41)
        config = owned_mtp_config()
        batch = training_batch(config)
        batch["position_ids"] = torch.arange(9)[None] + 17
        batch["loss_mask"][:, 3] = 0
        with torch.no_grad():
            reference = build_draft_model(config, backend="eager")
            ids = batch["input_ids"]
            length = int(batch["attention_mask"].sum())
            positions = torch.arange(1, length)[None, :]
            seed = reference(
                ids[:, 1:length],
                batch["target_last_hidden_states"][:, : length - 1],
                sequence_inputs(
                    config,
                    positions,
                    positions[:, :, None] >= positions[:, None, :],
                    rotary_positions=batch["position_ids"][:, 1:length],
                ),
                output_kv=True,
                output_logits=False,
            )
            expected = [[] for _ in range(4)]
            for anchor in range(length - 2):
                kv = AttentionKV(
                    seed.kv.key[:, :, : anchor + 1],
                    seed.kv.value[:, :, : anchor + 1],
                )
                hidden = seed.hidden_states[:, anchor : anchor + 1]
                for depth in range(min(4, length - 2 - anchor)):
                    label = anchor + depth + 2
                    if depth:
                        token = label - 1
                        keys = torch.arange(1, token + 1)[None]
                        output = reference(
                            ids[:, token : token + 1],
                            hidden,
                            sequence_inputs(
                                config,
                                keys[:, -1:],
                                torch.ones(1, 1, token, dtype=torch.bool),
                                key_positions=keys,
                                rotary_positions=batch["position_ids"][:, token:label],
                            ),
                            kv_prefix=kv,
                            output_kv=True,
                            output_logits=False,
                        )
                        hidden = output.hidden_states
                        kv = output.kv.prepend(kv)
                    if batch["loss_mask"][0, label]:
                        expected[depth].append(
                            torch.nn.functional.cross_entropy(
                                reference.project(hidden)["logits"].flatten(0, 1),
                                ids[:, label],
                            )
                        )
            means = [torch.stack(losses).mean() for losses in expected]

        for backend in ("eager", "sdpa"):
            for steps in (1, 2, 3, 4):
                with self.subTest(backend=backend, steps=steps):
                    model = build_draft_model(config, backend=backend)
                    model.load_state_dict(reference.state_dict())
                    if steps == 4:
                        model.gradient_checkpointing_enable()
                    runtime = build_objective_model(
                        model,
                        options={
                            "num_steps": steps,
                            "depth_decay": 0.7,
                            "objective_chunk_size": 2,
                        },
                    )
                    prepared = runtime.host_inputs(batch, sample_ids=["test"], epoch=0)
                    self.assertEqual(
                        [rows.numel() for rows in prepared.values()],
                        [len(items) for items in expected[:steps]],
                    )
                    with patch.object(model, "forward", wraps=model.forward) as forward:
                        actual = runtime(batch | prepared, step=0, total_steps=None)
                        self.assertEqual(forward.call_count, steps)
                    torch.testing.assert_close(
                        actual.loss,
                        sum(0.7**depth * means[depth] for depth in range(steps)),
                    )
                    actual.loss.backward()
                    for parameter in model.parameters():
                        self.assertTrue(parameter.grad.isfinite().all())

    def test_multistep_gradient_flows_through_states_and_kv(self):
        config = owned_mtp_config()
        model = build_draft_model(config, backend="sdpa")
        runtime = build_objective_model(model, options={"num_steps": 3})
        batch = training_batch(config)
        # Train from the last step alone so an accidentally detached cache or
        # hidden state cannot be masked by the first step's direct supervision.
        outputs = []
        with model.register_forward_hook(
            lambda _model, _args, output: outputs.append(output)
        ):
            prediction = list(runtime.objective.rollout(runtime, batch))[-1]
        loss = prediction.project()["logits"].square().mean()
        for gradient in torch.autograd.grad(
            loss, (outputs[0].hidden_states, outputs[0].kv.key, outputs[0].kv.value)
        ):
            self.assertGreater(gradient.abs().max().item(), 0)

    def test_multistep_short_and_empty_supervision(self):
        config = owned_mtp_config()
        model = build_draft_model(config, backend="sdpa")
        runtime = build_objective_model(model, options={"num_steps": 4})
        batch = {key: value[:, :2] for key, value in training_batch(config).items()}
        result = runtime(batch, step=0, total_steps=None)
        self.assertEqual(result.loss.item(), 0.0)
        result.loss.backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertEqual(parameter.grad.count_nonzero().item(), 0)

    def test_rollout_options_validate(self):
        for options in (
            {"num_steps": 0},
            {"num_steps": True},
            {"num_steps": 2.5},
            {"num_steps": None},
            {"depth_decay": -0.1},
            {"depth_decay": 1.1},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                MTPObjective(**options)

    def test_chunk_sizes_validate(self):
        for value in (-1, True, 0.5):
            with self.assertRaises(ValueError):
                MTPObjective(objective_chunk_size=value)

    def test_fp32_ce_against_legacy_bf16_and_fp64(self):
        from specforge.algorithms.objectives.losses import cross_entropy

        logits = (
            torch.randn(4, 248320, generator=torch.Generator().manual_seed(31))
            .bfloat16()
            .requires_grad_()
        )
        reference_logits = logits.detach().double().requires_grad_()
        labels = torch.tensor([1, 123, 45000, 248319])
        actual = cross_entropy(logits, labels)
        reference = torch.nn.functional.cross_entropy(
            reference_logits, labels, reduction="none"
        )
        legacy = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
        self.assertEqual(actual.dtype, torch.float32)
        fp32 = torch.nn.functional.cross_entropy(
            logits.float(), labels, reduction="none"
        )
        torch.testing.assert_close(actual, fp32, rtol=0, atol=0)
        # fp32 log-sum-exp over 248k logits drifts ~2e-5 from fp64 on some CPUs
        torch.testing.assert_close(actual.double(), reference, rtol=0, atol=1e-4)
        torch.testing.assert_close(actual, legacy.float(), rtol=0.01, atol=0.01)
        self.assertLess(
            (actual - reference).abs().max(), (legacy - reference).abs().max()
        )
        actual_grad = torch.autograd.grad(actual.mean(), logits)[0].double()
        legacy_grad = torch.autograd.grad(legacy.mean(), logits)[0].double()
        reference_grad = torch.autograd.grad(reference.mean(), reference_logits)[0]
        # The FP32 CE backward is rounded back to the BF16 input dtype.
        torch.testing.assert_close(actual_grad, reference_grad, rtol=0.004, atol=1e-9)
        # Historical BF16 log-softmax changes small probabilities substantially;
        # compare the aggregate gradient rather than impose elementwise parity.
        relative_change = torch.linalg.vector_norm(
            actual_grad - legacy_grad
        ) / torch.linalg.vector_norm(reference_grad)
        self.assertLess(relative_change, 0.01)
        self.assertLess(
            torch.linalg.vector_norm(actual_grad - reference_grad),
            torch.linalg.vector_norm(legacy_grad - reference_grad),
        )


if __name__ == "__main__":
    unittest.main()
