"""Aligned Domino heads retain GRU numerics, gradients and HF loading."""

import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from specforge.config.draft.architecture.domino import GRUHeadSpec
from specforge.modeling.draft.heads import DominoGRUHead
from specforge.modeling.draft.pretrained import DraftPreTrainedModel
from tests.test_modeling.test_draft_pretrained import model_config


class DFlashDraftModel(DraftPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.head = DominoGRUHead(
            GRUHeadSpec(hidden_size=3, projection_size=2), hidden_size=4, vocab_size=7
        )
        self.post_init()


class DominoGRUTest(unittest.TestCase):
    @unittest.skipUnless(
        torch.cuda.is_available() and torch.backends.cudnn.is_available(),
        "requires cuDNN",
    )
    def test_gru_preserves_flat_parameter_views(self):
        gru = DominoGRUHead(
            GRUHeadSpec(hidden_size=3, projection_size=2),
            hidden_size=4,
            vocab_size=7,
            device="cuda",
        ).prefix_gru
        params = dict(gru.named_parameters())
        flat = torch.cat(
            [p.detach().flatten() for p in params.values()]
        ).requires_grad_()
        views = {
            name: chunk.view_as(p)
            for (name, p), chunk in zip(
                params.items(), flat.split([p.numel() for p in params.values()])
            )
        }
        inputs = torch.randn(2, 5, 4, device="cuda")
        expected, _ = gru(inputs)
        actual, _ = torch.func.functional_call(gru, views, (inputs,))
        for view in views.values():
            self.assertEqual(
                view.untyped_storage().data_ptr(), flat.untyped_storage().data_ptr()
            )
        torch.testing.assert_close(actual, expected)
        expected_grads = torch.autograd.grad(expected.sum(), tuple(params.values()))
        (grad,) = torch.autograd.grad(actual.sum(), flat)
        torch.testing.assert_close(
            grad, torch.cat([g.flatten() for g in expected_grads])
        )

    def test_aligned_head_matches_explicit_gru_for_both_label_conventions(self):
        cases = [("cpu", torch.float32), ("cpu", torch.bfloat16)]
        if torch.cuda.is_available():
            cases.extend(
                ("cuda", dtype)
                for dtype in (torch.float32, torch.float16, torch.bfloat16)
            )
        for device, dtype in cases:
            for shifted in (False, True):
                for prefix in (0, 1, 2):
                    with self.subTest(
                        device=device, dtype=dtype, shifted=shifted, prefix=prefix
                    ):
                        legacy = torch.nn.Module()
                        legacy.prefix_gru = torch.nn.GRU(
                            4,
                            3,
                            batch_first=True,
                            bias=False,
                            device=device,
                            dtype=dtype,
                        )
                        legacy.embed_proj = torch.nn.Sequential(
                            torch.nn.Linear(
                                7, 2, bias=False, device=device, dtype=dtype
                            ),
                            torch.nn.SiLU(),
                            torch.nn.Linear(
                                2, 7, bias=False, device=device, dtype=dtype
                            ),
                        )
                        legacy.suffix_start = prefix + (0 if shifted else 1)
                        head = DominoGRUHead(
                            GRUHeadSpec(hidden_size=3, projection_size=2),
                            hidden_size=4,
                            vocab_size=7,
                            device=device,
                            dtype=dtype,
                        )
                        head.load_state_dict(legacy.state_dict(), strict=True)
                        hidden = torch.randn(
                            2, 2, 4, 4, device=device, dtype=dtype, requires_grad=True
                        )
                        embeddings = torch.randn_like(hidden, requires_grad=True)
                        other_hidden = hidden.detach().clone().requires_grad_()
                        other_embeddings = embeddings.detach().clone().requires_grad_()
                        # Independent alignment reference from the original Domino path.
                        prefix_tokens = embeddings if shifted else embeddings[:, :, :-1]
                        states = legacy.prefix_gru(
                            prefix_tokens.reshape(-1, prefix_tokens.shape[-2], 4)
                        )[0]
                        states = states.reshape(2, 2, prefix_tokens.shape[-2], 3)
                        start = (
                            legacy.suffix_start if shifted else legacy.suffix_start - 1
                        )
                        expected = legacy.embed_proj(
                            torch.cat(
                                (
                                    hidden[:, :, legacy.suffix_start :],
                                    states[:, :, start:],
                                ),
                                -1,
                            )
                        )
                        actual = head(
                            other_hidden[:, :, legacy.suffix_start :],
                            (
                                other_embeddings
                                if shifted
                                else other_embeddings[:, :, :-1]
                            ),
                        )
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                        upstream = torch.randn_like(actual)
                        actual.backward(upstream)
                        expected.backward(upstream)
                        for a, b in (
                            (other_hidden, hidden),
                            (other_embeddings, embeddings),
                        ):
                            torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
                        for name, parameter in head.named_parameters():
                            torch.testing.assert_close(
                                parameter.grad,
                                dict(legacy.named_parameters())[name].grad,
                                rtol=0,
                                atol=0,
                            )

    def test_prefix_causality_and_empty_suffix(self):
        head = DominoGRUHead(
            GRUHeadSpec(hidden_size=3, projection_size=2), hidden_size=4, vocab_size=7
        )
        hidden, prefix = torch.randn(2, 3, 4), torch.randn(2, 5, 4)
        expected = head(hidden, prefix)
        changed = prefix.clone()
        changed[:, -1] += 10
        torch.testing.assert_close(
            head(hidden, changed)[:, :-1], expected[:, :-1], rtol=0, atol=0
        )
        self.assertEqual(head(hidden[:, :0], prefix).shape, (2, 0, 7))
        with self.assertRaises(ValueError):
            head(hidden, prefix[:, :2])

    def test_meta_and_loaded_gru_parameters(self):
        head = DominoGRUHead(
            GRUHeadSpec(hidden_size=3, projection_size=2),
            hidden_size=4,
            vocab_size=7,
            device="meta",
        )
        head.to_empty(device="cpu")
        head.prefix_gru.reset_draft_parameters(initializer_range=0.02)
        for parameter in head.prefix_gru.parameters():
            self.assertTrue(torch.isfinite(parameter).all())
            self.assertLessEqual(parameter.abs().max().item(), 3**-0.5)
            with torch.no_grad():
                parameter.fill_(7)
            parameter._is_hf_initialized = True
        head.prefix_gru.reset_draft_parameters(initializer_range=0.02)
        for parameter in head.prefix_gru.parameters():
            torch.testing.assert_close(parameter, torch.full_like(parameter, 7))

    def test_generic_hf_initialization_and_roundtrip(self):
        model = DFlashDraftModel(model_config())
        hidden, prefix = torch.randn(2, 3, 4), torch.randn(2, 5, 4)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.normal_(std=0.1)
        expected = model.head(hidden, prefix)
        model.post_init()
        torch.testing.assert_close(model.head(hidden, prefix), expected, rtol=0, atol=0)
        with TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            restored = DFlashDraftModel.from_pretrained(directory)
        torch.testing.assert_close(
            restored.state_dict(), model.state_dict(), rtol=0, atol=0
        )
        torch.testing.assert_close(
            restored.head(hidden, prefix), expected, rtol=0, atol=0
        )

    def test_mismatched_batch_dimensions_are_rejected_before_gru(self):
        head = DominoGRUHead(
            GRUHeadSpec(hidden_size=3, projection_size=2), hidden_size=4, vocab_size=7
        )
        # Equal flattened batch sizes would otherwise hide the incompatible layout.
        with patch.object(head.prefix_gru, "forward") as run:
            with self.assertRaisesRegex(ValueError, "batch/hidden dimensions"):
                head(torch.randn(2, 3, 2, 4), torch.randn(3, 2, 5, 4))
            run.assert_not_called()

    def test_invalid_constructor_inputs_fail_before_allocation(self):
        with patch("torch.nn.Linear") as allocate:
            with self.assertRaises(TypeError):
                DominoGRUHead({}, hidden_size=4, vocab_size=7)
            for width, vocab in ((0, 7), (4, True)):
                with self.assertRaises(ValueError):
                    DominoGRUHead(
                        GRUHeadSpec(hidden_size=3, projection_size=2),
                        hidden_size=width,
                        vocab_size=vocab,
                    )
            allocate.assert_not_called()


class ManualLoopGRUTest(unittest.TestCase):
    """Device-agnostic checks for the manual-loop NPU GRU path.

    The fused DynamicGRUV2 op has no FP32 forward engine and its FP16 backward
    hits a tiling bug on Ascend, so ``_run_gru`` runs the single-layer prefix
    GRU as an explicit FP32 recurrent loop on NPU. These tests pin that the
    manual loop is numerically identical to ``nn.GRU`` (with an FP32 reference
    to avoid BF16 rounding across recurrent steps) and that input and parameter
    gradients match the reference, without requiring an NPU.
    """

    def _assert_matches_nn_gru(self, input_size, hidden_size, seq_len, batch, bias):
        import copy

        from specforge.modeling.draft.heads.domino_gru import _run_gru

        gru = torch.nn.GRU(
            input_size, hidden_size, num_layers=1, bias=bias, batch_first=True
        ).to(torch.bfloat16)
        inputs = torch.randn(batch, seq_len, input_size, dtype=torch.bfloat16)

        # FP32 reference with the same quantized weights: the manual loop runs
        # in FP32, so comparing against an FP32 nn.GRU (then casting back) is
        # exact up to op ordering instead of inheriting BF16 rounding error.
        reference = copy.deepcopy(gru).float()
        expected = reference(inputs.float())[0].to(inputs.dtype)

        actual = _run_gru(gru, inputs, device_type="npu")  # manual fp32 loop
        self.assertEqual(actual.dtype, inputs.dtype)
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)

    def test_manual_loop_matches_nn_gru_with_bias(self):
        self._assert_matches_nn_gru(16, 32, seq_len=8, batch=4, bias=True)

    def test_manual_loop_matches_nn_gru_without_bias(self):
        self._assert_matches_nn_gru(16, 32, seq_len=8, batch=4, bias=False)

    def test_manual_loop_handles_domino_shapes(self):
        # Domino prefix shapes: long hidden with block suffix 15/16. Keep the
        # batches small so the FP32 reference stays fast on CPU CI runners.
        self._assert_matches_nn_gru(4096, 1024, seq_len=15, batch=2, bias=True)
        self._assert_matches_nn_gru(1024, 256, seq_len=16, batch=8, bias=True)

    def test_manual_loop_matches_nn_gru_in_fp16(self):
        import copy

        from specforge.modeling.draft.heads.domino_gru import _run_gru

        gru = torch.nn.GRU(16, 32, num_layers=1, bias=True, batch_first=True).to(
            torch.float16
        )
        inputs = torch.randn(4, 8, 16, dtype=torch.float16)
        reference = copy.deepcopy(gru).float()
        expected = reference(inputs.float())[0].to(inputs.dtype)
        actual = _run_gru(gru, inputs, device_type="npu")
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)

    def test_manual_loop_matches_nn_gru_gradients(self):
        import copy

        from specforge.modeling.draft.heads.domino_gru import _run_gru

        for dtype in (torch.bfloat16, torch.float16):
            for bias in (False, True):
                with self.subTest(dtype=dtype, bias=bias):
                    gru = torch.nn.GRU(16, 32, bias=bias, batch_first=True).to(dtype)
                    reference = copy.deepcopy(gru).float()
                    inputs = torch.randn(4, 8, 16, dtype=dtype, requires_grad=True)
                    ref_inputs = inputs.detach().float().requires_grad_()

                    actual = _run_gru(gru, inputs, device_type="npu")
                    expected = reference(ref_inputs)[0]
                    upstream = torch.randn_like(actual)
                    actual.backward(upstream)
                    expected.backward(upstream.float())

                    torch.testing.assert_close(
                        inputs.grad, ref_inputs.grad.to(dtype), rtol=1e-2, atol=1e-4
                    )
                    ref_params = dict(reference.named_parameters())
                    for name, param in gru.named_parameters():
                        torch.testing.assert_close(
                            param.grad,
                            ref_params[name].grad.to(dtype),
                            rtol=1e-2,
                            atol=1e-4,
                            msg=lambda msg: f"{name}: {msg}",
                        )

    def test_manual_loop_used_for_fp32_inputs_on_npu_and_under_autocast(self):
        import copy

        from specforge.modeling.draft.heads.domino_gru import _run_gru

        for use_autocast in (False, True):
            with self.subTest(use_autocast=use_autocast):
                gru = torch.nn.GRU(16, 32, bias=True, batch_first=True)
                reference = copy.deepcopy(gru)
                inputs = torch.randn(4, 8, 16, dtype=torch.float32, requires_grad=True)
                ref_inputs = inputs.detach().clone().requires_grad_()

                expected = reference(ref_inputs)[0]
                with (
                    torch.autocast("cpu", dtype=torch.bfloat16, enabled=use_autocast),
                    patch.object(gru, "forward", wraps=gru.forward) as spy,
                ):
                    actual = _run_gru(gru, inputs, device_type="npu")
                    spy.assert_not_called()

                self.assertEqual(actual.dtype, torch.float32)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

                upstream = torch.randn_like(actual)
                actual.backward(upstream)
                expected.backward(upstream)
                torch.testing.assert_close(
                    inputs.grad, ref_inputs.grad, rtol=1e-5, atol=1e-5
                )
                ref_params = dict(reference.named_parameters())
                for name, param in gru.named_parameters():
                    torch.testing.assert_close(
                        param.grad,
                        ref_params[name].grad,
                        rtol=1e-5,
                        atol=1e-5,
                        msg=lambda msg: f"{name}: {msg}",
                    )

    def test_manual_loop_stays_fp32_under_autocast(self):
        from specforge.modeling.draft.heads.domino_gru import _run_gru

        gru = torch.nn.GRU(16, 32, bias=True, batch_first=True).to(torch.bfloat16)
        inputs = torch.randn(4, 8, 16, dtype=torch.bfloat16)
        expected = _run_gru(gru, inputs, device_type="npu")

        seen_dtypes = []
        orig_linear = torch.nn.functional.linear

        def spy_linear(inp, weight, bias=None):
            out = orig_linear(inp, weight, bias)
            seen_dtypes.append((inp.dtype, out.dtype))
            return out

        with (
            torch.autocast("cpu", dtype=torch.bfloat16),
            patch.object(torch.nn.functional, "linear", side_effect=spy_linear),
        ):
            actual = _run_gru(gru, inputs, device_type="npu")

        self.assertTrue(seen_dtypes)
        self.assertTrue(
            all(
                in_dt == torch.float32 and out_dt == torch.float32
                for in_dt, out_dt in seen_dtypes
            ),
            f"Expected all F.linear ops in manual loop to stay FP32, got {seen_dtypes}",
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_manual_loop_supports_meta_tensors(self):
        from specforge.modeling.draft.heads.domino_gru import _run_gru

        gru = torch.nn.GRU(16, 32, bias=False, batch_first=True, device="meta")
        inputs = torch.empty(2, 4, 16, device="meta", dtype=torch.float32)
        actual = _run_gru(gru, inputs, device_type="npu")
        self.assertEqual(actual.shape, (2, 4, 32))
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(actual.is_meta)


if __name__ == "__main__":
    unittest.main()
