"""Ascend split attention against an independent dense softmax and SDPA."""

import os
import unittest
from unittest.mock import patch

import torch

from specforge.modeling.draft.layers.attention.backends import resolve_attention_backend
from specforge.modeling.draft.layers.attention.masks import (
    AttentionLayout,
    ContextBlocks,
)


def layout_for(size, n, device):
    lengths = torch.tensor([[0, n // 2, n, n]], device=device)
    blocks = ContextBlocks(
        block_size=size,
        context_lengths=lengths,
        active_blocks=torch.tensor([[True, True, False, True]], device=device),
        context_valid=(torch.arange(n, device=device) % 5 != 0)[None],
        context_window=37,
    )
    return AttentionLayout(
        query_positions=torch.arange(size * 4, device=device)[None],
        key_positions=torch.arange(n + size * 4, device=device)[None],
        context_blocks=blocks,
    )


def prepare(name, layout, heads=8):
    backend = resolve_attention_backend(name)
    mask, active = backend.prepare(
        layout, batch_size=2, num_heads=heads, is_causal=False, sliding_window=None
    )
    return backend, mask, active


class TestAscendAttention(unittest.TestCase):
    def test_auto_routing(self):
        from specforge.modeling.draft.layers.attention.backends.ascend import (
            _use_ascendc,
        )

        for count, heads, dense in [
            (64, 32, True),
            (128, 32, True),
            (256, 32, False),
            (512, 32, False),
            (64, 8, True),
        ]:
            blocks = ContextBlocks(
                block_size=16,
                context_lengths=torch.ones(1, count, dtype=torch.long),
                context_valid=torch.ones(1, 3, dtype=torch.bool),
                active_blocks=torch.ones(1, count, dtype=torch.bool),
            )
            self.assertEqual(_use_ascendc(blocks, heads), not dense)
        layout = layout_for(16, 71, "cpu")
        q = torch.randn(2, 8, 64, 64)
        k, v = torch.randn(2, 2, 2, 135, 64)

        def run(name):
            op, mask, _ = prepare(name, layout)
            return op.attend(
                q,
                k,
                v,
                mask=mask,
                scale=0.125,
                dropout_p=0.0,
                training=True,
                return_lse=False,
            )[0]

        torch.testing.assert_close(run("auto"), run("sdpa"))

    def test_dspark_auto(self):
        from specforge.algorithms.objectives.registry import protocol_registrations
        from specforge.modeling.draft.layers.attention.backends.ascend import (
            _use_ascendc,
        )

        training = protocol_registrations()["dspark"].training
        self.assertTrue({"ascend", "auto"} <= training.attention_backends)
        for n, threshold in [(4096, 256), (8192, 384), (16384, 384)]:
            for count in (threshold - 1, threshold):
                blocks = ContextBlocks(
                    block_size=7,
                    context_lengths=torch.ones(1, count, dtype=torch.long),
                    context_valid=torch.ones(1, n, dtype=torch.bool),
                    active_blocks=torch.ones(1, count, dtype=torch.bool),
                    contiguous_positions=True,
                )
                for heads in (32, 64):
                    self.assertEqual(
                        _use_ascendc(blocks, heads, dense_a3=True), count == threshold
                    )
                    self.assertFalse(_use_ascendc(blocks, heads))

    def test_padded_merge_limit(self):
        from types import SimpleNamespace

        from specforge.modeling.draft.layers.attention.backends.ascend import (
            _use_ascendc,
        )
        from specforge.modeling.draft.layers.attention.backends.ascend_merge import (
            _tile,
            supports_merge,
        )

        mask = SimpleNamespace(size=16, local_empty=None)
        for length, batch in [(65536, 4), (32768, 8), (65520, 4)]:
            blocks = SimpleNamespace(
                block_size=16, num_queries=length, num_context_rows=4096
            )
            for b in (batch - 1, batch):
                q = torch.empty(b, length, 64, 128, device="meta")
                self.assertEqual(_use_ascendc(blocks, 64, b), b < batch)
                self.assertEqual(supports_merge(q, mask), b < batch)
        self.assertEqual(_tile(2048, 16, True), 16)
        self.assertEqual(_tile(2040, 12, False), 96)
        self.assertEqual(_tile(3584, 7, False), 112)
        self.assertEqual(_tile(3584, 7, True), 7)

    def test_dense_prefix_ranges(self):
        from specforge.modeling.draft.layers.attention.backends.ascend_swa import (
            dense_prefixes,
        )

        for size, count, stride, parts in [(8, 512, 16, 1), (32, 63, 32, 2)]:
            ends = torch.arange(count).mul(8192).div(count, rounding_mode="floor")
            ends = torch.stack((ends, ends.flip(0)))
            blocks = ContextBlocks(
                block_size=size,
                context_lengths=ends,
                active_blocks=ends != 0,
                context_valid=torch.ones(1, 8192, dtype=torch.bool),
                contiguous_positions=True,
            )
            plans = list(dense_prefixes(blocks, 2))
            self.assertEqual(len(plans), parts)
            for prefix, plan in plans:
                self.assertEqual(prefix.block_size, stride)
                rows = torch.arange(0, prefix.num_queries, stride)
                self.assertTrue((prefix.context_lengths <= plan.context).all())
                self.assertTrue(
                    (prefix.context_lengths - 1 <= rows + plan.bounds[1]).all()
                )

    def test_dense_single_block_after_unpadding(self):
        from specforge.modeling.draft.layers.attention.backends.ascend_swa import (
            dense_prefixes,
        )

        blocks = ContextBlocks(
            block_size=1024,
            context_lengths=torch.tensor([[9000], [-1], [8192]]),
            active_blocks=torch.tensor([[True], [True], [False]]),
            context_valid=torch.ones(1, 8192, dtype=torch.bool),
            contiguous_positions=True,
        )
        ((prefix, plan),) = dense_prefixes(blocks, 3)
        self.assertEqual(prefix.context_lengths.tolist(), [[8192], [0], [0]])
        self.assertEqual(plan.bounds[1], 8191)
        self.assertEqual(blocks.context_lengths.tolist(), [[9000], [-1], [8192]])

    def test_spans_and_group_mask(self):
        from specforge.modeling.draft.layers.attention.backends.ascend import (
            _group_mask,
            _valid_spans,
        )

        valid = torch.tensor([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 0, 0]]).bool()
        self.assertEqual(_valid_spans(valid), [[0, 1], [1, 3], [0, 3], [0, 1]])
        blocked = _group_mask("cpu", 8, 4, True, 2)
        for i in range(8):
            for j in range(8):
                self.assertEqual(not blocked[i, j], i // 4 == j // 4 and 0 <= i - j < 2)

    def test_noncontiguous_empty_rows(self):
        op = resolve_attention_backend("ascend")
        blocks = ContextBlocks(
            block_size=2,
            context_lengths=torch.tensor([[1, 0]]),
            active_blocks=torch.ones(1, 2, dtype=torch.bool),
            context_valid=torch.ones(1, 1, dtype=torch.bool),
            contiguous_positions=False,
        )
        q = torch.tensor([[0, 1, 2, 3]])
        k = torch.tensor([[0, 10, 11, 12, 13]])
        mask, active = op._prepare_blocks(blocks, q, k, 1, True, 4)
        torch.testing.assert_close(active, torch.tensor([[True, True, False, False]]))
        torch.testing.assert_close(mask.local_empty.flatten(), active.flatten())

    def test_configured_auto_threshold(self):
        from specforge.modeling.draft.layers.attention.backends.dense import DenseMask

        blocks = ContextBlocks(
            block_size=16,
            context_lengths=torch.ones(1, 128, dtype=torch.long),
            active_blocks=torch.ones(1, 128, dtype=torch.bool),
            context_valid=torch.ones(1, 1024, dtype=torch.bool),
        )
        layout = AttentionLayout(
            query_positions=torch.arange(2048)[None],
            key_positions=torch.arange(3072)[None],
            context_blocks=blocks,
        )
        from specforge.modeling.draft.layers.attention.backends.ascend import (
            _use_ascendc,
        )

        self.assertTrue(_use_ascendc(blocks, 32))
        _, (selected, mask), _ = prepare("auto", layout, 32)
        self.assertIs(selected, resolve_attention_backend("sdpa"))
        self.assertIsInstance(mask, DenseMask)  # CPU always uses SDPA.

    def test_auto_static_fallback(self):
        from types import SimpleNamespace

        for dim, dropout in [(128, 0.1), (128, 0)]:
            config = SimpleNamespace(head_dim=dim, attention_dropout=dropout)
            expected = "sdpa" if dropout else "auto"
            self.assertIs(
                resolve_attention_backend("auto", config=config),
                resolve_attention_backend(expected),
            )

    def test_auto_ascend_devices(self):
        from specforge.modeling.draft.layers.attention.backends import _supported_device

        _supported_device.cache_clear()
        self.addCleanup(_supported_device.cache_clear)
        with patch.object(torch, "npu", create=True) as npu:
            npu.get_device_name.side_effect = [
                "Ascend910_9392",
                "Ascend910C",
                "Ascend950DT_9582",
                "Ascend910B3",
                "unknown",
            ]
            self.assertEqual(
                [_supported_device(i) for i in range(5)],
                [True, True, True, False, False],
            )

    def test_auto_logs_each_backend_once(self):
        from specforge.modeling.draft.layers.attention import backends

        layout = layout_for(16, 71, "cpu")
        logger = backends.logging.get_logger(self.id())
        with patch.object(backends, "logger", logger), self.assertLogs(logger) as logs:
            for _ in range(2):
                prepare("auto", layout, 32)
        self.assertEqual(
            [r.getMessage() for r in logs.records], ["Attention auto selected sdpa"]
        )

    def test_auto_device_selection(self):
        from types import SimpleNamespace

        from specforge.modeling.draft.layers.attention import backends

        # Simulate accelerator layouts without initializing a device runtime.
        layout = layout_for(16, 71, "cpu")
        for device, hip, dim, expected in [
            ("cuda", None, 128, "flex_attention"),
            ("cuda", None, 96, "flex_attention"),
            ("cuda", "6.0", 128, "sdpa"),
            ("npu", None, 96, "sdpa"),
            ("npu", None, 128, "ascend"),
        ]:
            config = SimpleNamespace(head_dim=dim, attention_dropout=0.0)
            auto = resolve_attention_backend("auto", config=config)
            backend = resolve_attention_backend(expected)
            positions = SimpleNamespace(
                device=SimpleNamespace(type=device), size=layout.query_positions.size
            )
            mock_layout = SimpleNamespace(
                query_positions=positions,
                key_positions=layout.key_positions,
                active_queries=layout.active_queries,
                context_blocks=SimpleNamespace(
                    block_size=16, num_queries=8192, num_context_rows=4096
                ),
            )
            with (
                self.subTest(device=device, hip=hip, dim=dim),
                patch.object(torch.version, "hip", hip, create=True),
                patch.object(backends, "_supported_device", return_value=True),
                patch.object(backends, "toolchain_error", return_value=None),
                patch.object(backend, "prepare", return_value=("mask", None)),
                patch.object(backend, "attend") as attend,
            ):
                mask, _ = auto.prepare(
                    mock_layout,
                    batch_size=1,
                    num_heads=32,
                    is_causal=False,
                    sliding_window=None,
                )
                q = torch.empty(1, dtype=torch.bfloat16)
                auto.attend(q, "k", "v", mask=mask, scale=0.125)
                attend.assert_called_once_with(q, "k", "v", mask="mask", scale=0.125)

    def test_auto_ascend_fallback(self):
        from specforge.modeling.draft.layers.attention import backends

        layout = layout_for(16, 71, "cpu")
        ascend = resolve_attention_backend("ascend")
        sdpa = resolve_attention_backend("sdpa")
        with (
            patch.object(backends, "auto_backend_for_device", return_value="auto"),
            patch.object(backends, "_supported_device", return_value=True),
            patch.object(backends, "_use_ascendc", return_value=True),
            patch.object(backends, "toolchain_error", return_value="no bisheng") as env,
            patch.object(ascend, "prepare") as native,
        ):
            _, (selected, _), _ = prepare("auto", layout)
            self.assertIs(selected, sdpa)
            native.assert_not_called()
            env.return_value = None
            native.side_effect = backends.AscendUnavailable("no Triton")
            _, (selected, _), _ = prepare("auto", layout)
            self.assertIs(selected, sdpa)
            with self.assertRaisesRegex(backends.AscendUnavailable, "no Triton"):
                prepare("ascend", layout)
            native.side_effect = RuntimeError("device error")
            with self.assertRaisesRegex(RuntimeError, "device error"):
                prepare("auto", layout)

    def test_auto_unsupported_dtype_falls_back_to_sdpa(self):
        from specforge.modeling.draft.layers.attention import backends

        layout = layout_for(16, 71, "cpu")
        ascend = resolve_attention_backend("ascend")
        sdpa = resolve_attention_backend("sdpa")
        q = torch.randn(2, 8, 64, 64, dtype=torch.float32)
        k = torch.randn(2, 8, 135, 64, dtype=torch.float32)
        opts = dict(scale=0.125, dropout_p=0.0, training=True, return_lse=False)
        ref, _ = sdpa.attend(q, k, k, mask=prepare("sdpa", layout)[1], **opts)
        with (
            patch.object(backends, "auto_backend_for_device", return_value="auto"),
            patch.object(backends, "_supported_device", return_value=True),
            patch.object(backends, "_use_ascendc", return_value=True),
            patch.object(backends, "toolchain_error", return_value=None),
            patch.object(
                ascend, "prepare", return_value=("native", layout.active_queries)
            ),
            patch.object(sdpa, "prepare", wraps=sdpa.prepare) as dense_mask,
            patch.object(ascend, "attend") as native,
            patch.object(sdpa, "attend", wraps=sdpa.attend) as dense,
        ):
            op, mask, _ = prepare("auto", layout)
            self.assertIs(mask[0], ascend)
            dense_mask.assert_not_called()
            for _ in range(2):
                y, _ = op.attend(q, k, k, mask=mask, **opts)
                torch.testing.assert_close(y, ref)
            native.assert_not_called()
            dense_mask.assert_called_once()
            self.assertEqual(dense.call_count, 2)

    @unittest.skipUnless(
        hasattr(torch, "npu") and torch.npu.is_available(), "Ascend required"
    )
    def test_auto_training_step(self):
        from dataclasses import replace

        from specforge.algorithms.objectives import build_objective_model
        from specforge.modeling import build_draft_model
        from specforge.modeling.draft.layers.attention.backends import _supported_device
        from tests.test_modeling.test_canonical_dflash2 import dflash2_config
        from tests.test_modeling.test_canonical_dspark import model_config

        if not _supported_device(torch.npu.current_device(), a3_only=True):
            self.skipTest("Seven-token DSpark auto threshold requires A3")
        torch.manual_seed(1452)
        device, dtype = "npu", torch.bfloat16
        ascend = resolve_attention_backend("ascend")
        for base, size, anchors in [
            (model_config(), 7, 256),
            (dflash2_config(), 16, 128),
        ]:
            with self.subTest(architecture=base.architecture):
                attention = replace(
                    base.attention_configs["full"],
                    num_attention_heads=32,
                    num_key_value_heads=8,
                    head_dim=64,
                )
                spec = base.spec_config
                config = replace(
                    base,
                    max_position_embeddings=2048,
                    attention_configs={"full": attention},
                    spec_config=replace(
                        spec, block=replace(spec.block, block_size=size)
                    ),
                )
                model = build_draft_model(
                    config, device=device, dtype=dtype, backend="auto"
                ).train()
                objective = build_objective_model(
                    model,
                    options={"num_anchors": anchors},
                    attention_backend="auto",
                    target_head=torch.nn.Linear(
                        32, config.vocab_size, bias=False, device=device, dtype=dtype
                    ),
                )
                batch = dict(
                    input_ids=torch.arange(1024, device=device)[None] % 63,
                    attention_mask=torch.ones(1, 1024, device=device, dtype=torch.long),
                    loss_mask=torch.ones(1, 1024, device=device, dtype=torch.long),
                    hidden_states=torch.randn(1, 1024, 64, device=device, dtype=dtype),
                    target_last_hidden_states=torch.randn(
                        1, 1024, 32, device=device, dtype=dtype
                    ),
                )
                optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
                with patch.object(ascend, "attend", wraps=ascend.attend) as native:
                    loss = objective(batch, step=1, total_steps=2).loss
                    self.assertTrue(native.called)
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                grads = [p.grad for p in model.parameters() if p.requires_grad]
                self.assertTrue(
                    all(g is not None and g.isfinite().all() for g in grads)
                )
                optimizer.step()

    def test_prefix_mask(self):
        layout = layout_for(16, 71, "cpu")
        _, mask, active = prepare("ascend", layout)
        expected = layout.context_blocks.compute_visibility()[..., :71]
        self.assertEqual(mask.blocked.shape, (2, 1, 64, 71))
        actual = ~mask.blocked & ~mask.empty & active[:, None, :, None]
        torch.testing.assert_close(actual, expected.expand_as(actual))
        self.assertFalse(mask.blocked.all(-1).any())

    def test_mask_compatibility(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        from specforge.modeling.draft.layers.attention.backends import ascend as fa

        backend = resolve_attention_backend("ascend")
        blocks = SimpleNamespace(
            block_size=16,
            context_lengths=Mock(),
            num_context_rows=71,
            context_window=None,
        )
        blocks.context_lengths.device = SimpleNamespace(type="npu")
        blocks.context_lengths.size.return_value = 4
        with (
            patch.object(backend, "_torch_prefix_mask", return_value="torch"),
            patch.object(fa, "_load_mask_kernel") as load,
            patch.dict(os.environ),
        ):
            os.environ.pop("SPECFORGE_ASCEND_MASK", None)
            kernel = load.return_value
            kernel.COMPILATION_ERRORS = (SyntaxError,)
            kernel.build_prefix_mask.return_value = "triton"
            self.assertEqual(backend._prefix_mask(blocks, 2), "triton")
            kernel.build_prefix_mask.side_effect = SyntaxError("compiler")
            with self.assertRaisesRegex(RuntimeError, "pip install triton-ascend"):
                backend._prefix_mask(blocks, 2)
            kernel.build_prefix_mask.side_effect = RuntimeError("device error")
            with self.assertRaisesRegex(RuntimeError, "^device error$"):
                backend._prefix_mask(blocks, 2)
            load.reset_mock()
            os.environ["SPECFORGE_ASCEND_MASK"] = "torch"
            self.assertEqual(backend._prefix_mask(blocks, 2), "torch")
            os.environ["SPECFORGE_ASCEND_MASK"] = "triton"
            blocks.num_context_rows = 65537
            self.assertEqual(backend._prefix_mask(blocks, 2), "torch")
            load.assert_not_called()

    def test_missing_ascend_backend(self):
        from types import SimpleNamespace

        from specforge.modeling.draft.layers.attention.backends import ascend as fa

        for module in (None, SimpleNamespace(backends={})):
            fa._load_mask_kernel.cache_clear()
            with patch.dict(
                "sys.modules",
                {
                    "triton.backends": module,
                    "triton.runtime": SimpleNamespace(driver=None),
                },
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "SPECFORGE_ASCEND_MASK=torch"
                ):
                    fa._load_mask_kernel()

    @unittest.skipUnless(
        hasattr(torch, "npu") and torch.npu.is_available(), "Ascend required"
    )
    @patch.dict(os.environ, {"SPECFORGE_ASCEND_MASK": "triton"})
    def test_indexed_position_limits(self):
        backend = resolve_attention_backend("ascend")
        blocks = ContextBlocks(
            block_size=1,
            context_lengths=torch.full((1, 4), 17, device="npu"),
            context_valid=torch.ones(1, 17, device="npu", dtype=torch.bool),
            active_blocks=torch.ones(1, 4, device="npu", dtype=torch.bool),
            contiguous_positions=True,
        )
        for dtype, limit in [(torch.int32, 2**31 - 1), (torch.int64, 2**40)]:
            q = torch.tensor([[-limit, -1, 4, limit]], dtype=dtype).npu()
            k = torch.arange(17, device="npu")[None]
            for causal in (True, False):
                got = backend._prefix_mask(blocks, 1, (q, k), causal, 7)
                ref = backend._torch_prefix_mask(blocks, 1, (q.long(), k), causal, 7)
                for x, y in zip(got, ref):
                    torch.testing.assert_close(x, y)

    @unittest.skipUnless(
        hasattr(torch, "npu") and torch.npu.is_available(), "Ascend required"
    )
    @patch.dict(os.environ, {"SPECFORGE_ASCEND_MASK": "triton"})
    def test_fused_prefix_mask(self):
        try:
            __import__("triton")
        except ModuleNotFoundError:
            self.skipTest("Triton required")
        from specforge.modeling.draft.layers.attention.backends import ascend_mask

        backend = resolve_attention_backend("ascend")
        for n, window, dtype, shared in [
            (1, None, torch.int64, True),
            (71, 37, torch.int32, False),
            (3072, None, torch.int64, False),
            (4096, 4097, torch.int64, True),
        ]:
            with self.subTest(context=n, window=window):
                lengths = torch.tensor([[0, 1, n // 2, n]], dtype=dtype)
                if not shared:
                    lengths = torch.cat([lengths, lengths.flip(1)])
                valid = (torch.arange(n * 2) % 5 != 0)[None].npu()[:, ::2]
                if not shared:
                    valid = torch.cat([valid, torch.zeros_like(valid)])
                blocks = ContextBlocks(
                    block_size=16,
                    context_lengths=lengths.npu(),
                    context_valid=valid,
                    active_blocks=(lengths > 0).npu(),
                    context_window=window,
                )
                with patch.object(
                    ascend_mask,
                    "build_prefix_mask",
                    wraps=ascend_mask.build_prefix_mask,
                ) as fused:
                    actual = backend._prefix_mask(blocks, 2)
                    fused.assert_called_once()
                expected = backend._torch_prefix_mask(blocks, 2)
                for got, want in zip(actual, expected):
                    self.assertTrue(got.is_contiguous())
                    torch.testing.assert_close(got, want, rtol=0, atol=0)

    @unittest.skipUnless(
        hasattr(torch, "npu") and torch.npu.is_available(), "Ascend required"
    )
    def test_output_and_backward(self):
        torch.manual_seed(1427)
        for size, n, kv, dtype in [
            (8, 71, 1, torch.bfloat16),
            (16, 128, 2, torch.bfloat16),
            (32, 128, 2, torch.bfloat16),
            (16, 0, 2, torch.bfloat16),
            (16, 71, 2, torch.float16),
        ]:
            with self.subTest(size=size, context=n, kv=kv, dtype=dtype):
                layout = layout_for(size, n, "npu")
                length = 4 * size
                inputs = [
                    torch.randn(2, t, h, 128, dtype=dtype, device="npu")
                    .transpose(1, 2)
                    .requires_grad_()
                    for t, h in [(length, 8), (length + n, kv), (length + n, kv)]
                ]
                grad = torch.randn_like(inputs[0])

                def run(name):
                    backend, mask, _ = prepare(name, layout)
                    out, _ = backend.attend(
                        *inputs,
                        mask=mask,
                        scale=128**-0.5,
                        dropout_p=0.0,
                        training=True,
                        return_lse=False,
                    )
                    return (out.detach(), *torch.autograd.grad(out, inputs, grad))

                actual, baseline = run("ascend"), run("sdpa")
                q, k, v = [x.detach().float().cpu().requires_grad_() for x in inputs]
                visible = layout.context_blocks.compute_visibility().cpu()
                scores = (
                    q
                    @ k.repeat_interleave(8 // kv, dim=1).transpose(-1, -2)
                    * (128**-0.5)
                )
                prob = scores.masked_fill(
                    ~visible, torch.finfo(scores.dtype).min
                ).softmax(-1)
                out = prob.masked_fill(~visible, 0) @ v.repeat_interleave(
                    8 // kv, dim=1
                )
                reference = (
                    out.detach(),
                    *torch.autograd.grad(out, (q, k, v), grad.float().cpu()),
                )
                for x, y, z in zip(actual, baseline, reference):
                    x = x.float().cpu()
                    for ref in (y.float().cpu(), z):
                        self.assertLess(((x - ref).norm() / ref.norm()).item(), 0.01)
                for x in actual[:2]:
                    self.assertEqual(
                        x[:, :, 2 * size : 3 * size].count_nonzero().item(), 0
                    )

    @unittest.skipUnless(
        hasattr(torch, "npu") and torch.npu.is_available(),
        "Ascend required",
    )
    def test_ascendc_merge(self):
        torch.manual_seed(42)
        for length in (71, 1024):
            layout = layout_for(16, length, "npu")
            inputs = [
                torch.randn(2, t, h, 128, device="npu", dtype=torch.bfloat16)
                .transpose(1, 2)
                .requires_grad_()
                for t, h in [(64, 32), (64 + length, 8), (64 + length, 8)]
            ]
            grad = torch.randn_like(inputs[0])

            def run(name):
                backend, mask, _ = prepare(name, layout, 32)
                y, _ = backend.attend(
                    *inputs,
                    mask=mask,
                    scale=128**-0.5,
                    dropout_p=0.0,
                    training=True,
                    return_lse=False,
                )
                return (y.detach(), *torch.autograd.grad(y, inputs, grad))

            actual = run("ascend")
            for x, ref in zip(actual, run("sdpa")):
                err = (x.float() - ref.float()).norm() / ref.float().norm()
                self.assertLess(err.item(), 0.01)
            for x in actual[:2]:
                self.assertEqual(x[:, :, 32:48].count_nonzero().item(), 0)

    @unittest.skipUnless(
        hasattr(torch, "npu") and torch.npu.is_available(),
        "Ascend required",
    )
    def test_grouped_tail_and_empty_prefix(self):
        # 33 blocks * 2 batches crosses a sample boundary and pads the final tile.
        # 5 and 6 blocks also exercise the unpadded 16- and 64-token tiles.
        torch.manual_seed(1428)
        for count in (5, 6, 33, 128):
            with self.subTest(count=count):
                length = count * 16
                n = 1024 if count == 128 else 71
                limits = torch.randint(1, n + 1, (2, count))
                limits[:, 0] = 0
                active = torch.ones_like(limits, dtype=torch.bool)
                active[1, -1] = False
                layout = AttentionLayout(
                    query_positions=torch.arange(length, device="npu")[None],
                    key_positions=torch.arange(n + length, device="npu")[None],
                    context_blocks=ContextBlocks(
                        block_size=16,
                        context_lengths=limits.npu(),
                        active_blocks=active.npu(),
                        context_valid=torch.ones(2, n, dtype=torch.bool, device="npu"),
                    ),
                )
                q, k, v = [
                    torch.randn(
                        2, t, h, 128, device="npu", dtype=torch.bfloat16
                    ).transpose(1, 2)
                    for t, h in [(length, 32), (n + length, 8), (n + length, 8)]
                ]
                # Large dummy prefix logits must never leak into block 0.
                q[:, :, :16, 0] = 64
                k[:, :, :n, 0] = 64
                k[:, :, n : n + 16, 0] = 0
                inputs = tuple(x.requires_grad_() for x in (q, k, v))
                grad = torch.randn_like(q)

                def run(name):
                    op, mask, _ = prepare(name, layout, 32)
                    y, _ = op.attend(
                        *inputs,
                        mask=mask,
                        scale=128**-0.5,
                        dropout_p=0.0,
                        training=True,
                        return_lse=False,
                    )
                    return (y.detach(), *torch.autograd.grad(y, inputs, grad))

                ref = run("sdpa")
                result = run("ascend")
                for x, y in zip(result, ref):
                    self.assertTrue(torch.isfinite(x).all().item())
                    self.assertLess(
                        ((x.float() - y.float()).norm() / y.float().norm()).item(),
                        0.015,
                    )
                for x in result:
                    self.assertEqual(x[1, :, -16:].count_nonzero().item(), 0)
                if count == 128:
                    op, mask, _ = prepare("auto", layout, 32)
                    with torch.autocast("npu", dtype=torch.bfloat16):
                        cast, _ = op.attend(
                            q.float(),
                            k.float(),
                            v,
                            mask=mask,
                            scale=128**-0.5,
                            dropout_p=0.0,
                            training=True,
                            return_lse=False,
                        )
                    torch.testing.assert_close(cast, run("ascend")[0], atol=0, rtol=0)

    @unittest.skipUnless(
        hasattr(torch, "npu") and torch.npu.is_available(),
        "Ascend required",
    )
    def test_general_merge(self):
        from specforge.modeling.draft.layers.attention.backends.ascend_merge import (
            Hybrid,
        )

        torch.manual_seed(42)
        for h, kv, d, size, n, causal, window, dtype in [
            (32, 4, 128, 16, 3072, True, 2048, torch.bfloat16),
            (16, 2, 128, 8, 8192, True, 2048, torch.bfloat16),
            (24, 8, 128, 8, 8192, False, 2048, torch.bfloat16),
            (14, 2, 64, 32, 4097, False, 19, torch.float16),
            (64, 8, 64, 12, 71, True, None, torch.bfloat16),
            (8, 2, 64, 8, 129, False, 3, torch.bfloat16),
            (8, 2, 64, 8, 129, True, 1, torch.bfloat16),
            (32, 8, 128, 7, 131, False, None, torch.bfloat16),
            (64, 16, 64, 7, 1024, False, None, torch.bfloat16),
            (32, 8, 128, 7, 1024, False, None, torch.bfloat16),
            (8, 1, 64, 16, 16384, False, None, torch.bfloat16),
            (8, 1, 64, 8, 16384, False, 4096, torch.bfloat16),
        ]:
            with self.subTest(
                heads=h, dim=d, size=size, context=n, window=window, causal=causal
            ):
                # Exercise a partial final tile with both DSpark GQA layouts.
                count = 257 if size == 7 and n == 1024 else 3
                lengths = torch.arange(count)[None] * n // (count - 1)
                length = count * size
                query = (lengths[:, :, None] + torch.arange(size)).flatten(1)
                keys = torch.cat([torch.arange(n)[None], query], dim=1)
                # No draft key is visible to the last query in a narrow window.
                if window == 19:
                    keys[:, -size:] += 1000
                layout = AttentionLayout(
                    query_positions=query.npu(),
                    key_positions=keys.npu(),
                    context_blocks=ContextBlocks(
                        block_size=size,
                        context_lengths=lengths.npu(),
                        contiguous_positions=window != 19,
                        active_blocks=torch.ones_like(lengths, dtype=torch.bool).npu(),
                        context_valid=(torch.arange(n)[None] % 7 != 0).npu(),
                    ),
                )
                xs = tuple(
                    torch.randn(1, t, m, d, device="npu", dtype=dtype)
                    .transpose(1, 2)
                    .requires_grad_()
                    for t, m in [(length, h), (length + n, kv), (length + n, kv)]
                )
                grad = torch.randn_like(xs[0])

                def run(name):
                    backend = resolve_attention_backend(name)
                    mask, active = backend.prepare(
                        layout,
                        batch_size=1,
                        num_heads=h,
                        is_causal=causal,
                        sliding_window=window,
                    )
                    y, _ = backend.attend(
                        *xs,
                        mask=mask,
                        scale=d**-0.5,
                        dropout_p=0.0,
                        training=True,
                        return_lse=False,
                    )
                    return active, (y.detach(), *torch.autograd.grad(y, xs, grad))

                valid, ref = run("sdpa")
                with patch.object(Hybrid, "apply", wraps=Hybrid.apply) as call:
                    active, got = run("ascend")
                    call.assert_called_once()
                torch.testing.assert_close(active, valid)
                for index, (x, y) in enumerate(zip(got, ref)):
                    if window == 1 and index in (1, 2):
                        # This layout exposes exactly the current token.
                        # dQ and dK are analytically zero, so relative error
                        # against the tiny SDPA roundoff is ill-conditioned.
                        self.assertLess(x.float().abs().max().item(), 1e-5)
                        self.assertLess(y.float().abs().max().item(), 1e-5)
                        continue
                    self.assertLess(
                        float(
                            (x.float() - y.float()).norm()
                            / y.float().norm().clamp_min(1e-8)
                        ),
                        0.015,
                    )

    def test_swa_envelope_and_group_windows(self):
        from specforge.modeling.draft.layers.attention.backends.ascend_swa import (
            _bounds,
            _compact,
        )

        size, n, window = 8, 2048, 128
        ends = torch.tensor([[0, 17, 820, 701, 960, 985, 0, 0]])
        active = torch.tensor([[True] * 6 + [False, False]])
        blocks = ContextBlocks(
            block_size=size,
            context_lengths=ends,
            active_blocks=active,
            context_valid=(torch.arange(n)[None] % 7 != 0),
            contiguous_positions=True,
        )
        q = (ends[..., None] + torch.arange(size) - 1).flatten(1)
        pre, post = _bounds(blocks, q, window)
        keys = torch.arange(n)[None]
        op = resolve_attention_backend("ascend")
        full, empty = op._torch_prefix_mask(blocks, 1, (q, keys), False, window)
        allowed = (~full & ~empty)[0, 0]
        row, col = allowed.nonzero(as_tuple=True)
        self.assertTrue(((row - col <= pre) & (col - row <= post)).all())
        plan, compact, rebased = _compact(blocks, q, 1, window, 4)
        width = compact.num_context_rows
        m, e = op._torch_prefix_mask(
            compact, 4, (rebased, torch.arange(width)[None]), False, window
        )
        restored = torch.zeros_like(allowed)
        restored.scatter_(
            1,
            plan.indices.view(4, -1)[:, :width].repeat_interleave(size * 2, 0),
            (~m & ~e).reshape(-1, width),
        )
        torch.testing.assert_close(restored, allowed)

    def test_unpadded_swa_keeps_logical_end(self):
        from specforge.modeling.draft.layers.attention.backends.ascend_swa import (
            _bounds,
            _compact,
        )

        # The last anchor lies beyond the unpadded prefix. Its context
        # window still starts at 600 - 100, not 512 - 100.
        ends = torch.tensor([[600, 600]])
        blocks = ContextBlocks(
            block_size=8,
            context_lengths=ends,
            active_blocks=torch.ones_like(ends, dtype=torch.bool),
            context_valid=torch.ones(1, 512, dtype=torch.bool),
            context_window=100,
            contiguous_positions=True,
        )
        q = (ends[..., None] + torch.arange(8)).flatten(1)
        self.assertEqual(_bounds(blocks, q, 300)[1], 511)
        plan, compact, rebased = _compact(blocks, q, 1, 300, 2)
        self.assertEqual(compact.num_context_rows, 256)
        op = resolve_attention_backend("ascend")
        blocked, empty = op._torch_prefix_mask(
            compact, 2, (rebased, torch.arange(256)[None]), False, 300
        )
        keys = plan.indices.view(2, -1)[:, :256]
        visible = (~blocked & ~empty)[:, 0]
        torch.testing.assert_close(visible, (keys[:, None] >= 500).expand_as(visible))

    @unittest.skipUnless(
        hasattr(torch, "npu") and torch.npu.is_available(),
        "Ascend required",
    )
    def test_prefix_routes(self):
        from specforge.modeling.draft.layers.attention.backends import ascend
        from specforge.modeling.draft.layers.attention.backends.ascend_swa import (
            PrefixPlan,
        )

        torch.manual_seed(147)
        op = resolve_attention_backend("ascend")
        for mode, n, a, size, kv, window in [
            ("bounded", 4096, 512, 8, 2, 1024),
            ("compact", 16384, 128, 8, 2, 1024),
            ("fold", 8192, 512, 8, 2, None),
            ("mha", 8192, 128, 32, 16, None),
            ("split", 8192, 63, 32, 2, None),
        ]:
            with self.subTest(mode=mode):
                h, d = 16, 128
                length = a * size
                ends = torch.arange(a) * n // a
                ends[-1] = 0
                keep = torch.ones(a, dtype=torch.bool)
                keep[-1] = False
                qpos = (ends[:, None] + torch.arange(size)).reshape(1, -1)
                layout = AttentionLayout(
                    query_positions=qpos.npu(),
                    key_positions=torch.cat((torch.arange(n)[None], qpos), 1).npu(),
                    context_blocks=ContextBlocks(
                        block_size=size,
                        context_lengths=ends[None].npu(),
                        active_blocks=keep[None].npu(),
                        context_valid=(torch.arange(n)[None] % 7 != 0).npu(),
                        contiguous_positions=True,
                    ),
                )
                xs = tuple(
                    torch.randn(1, t, m, d, device="npu", dtype=torch.bfloat16)
                    .transpose(1, 2)
                    .requires_grad_()
                    for t, m in [(length, h), (n + length, kv), (n + length, kv)]
                )
                grad = torch.randn_like(xs[0])

                def run():
                    mask, _ = op.prepare(
                        layout,
                        batch_size=1,
                        num_heads=h,
                        is_causal=window is not None,
                        sliding_window=window,
                    )
                    y, _ = op.attend(
                        *xs,
                        mask=mask,
                        scale=d**-0.5,
                        dropout_p=0.0,
                        training=True,
                        return_lse=False,
                    )
                    return mask, (y.detach(), *torch.autograd.grad(y, xs, grad))

                if window is None:
                    planner = "dense_prefixes"
                    baseline = [(layout.context_blocks, PrefixPlan(n))]
                else:
                    planner = "plan_prefix"
                    baseline = (PrefixPlan(n), layout.context_blocks, qpos.npu())
                with patch.object(ascend, planner, return_value=baseline):
                    _, ref = run()
                mask, got = run()
                if mode == "bounded":
                    self.assertIsNotNone(mask.plan.bounds)
                elif mode == "compact":
                    self.assertEqual(mask.plan.groups, 4)
                elif mode == "split":
                    self.assertTrue(mask.split_queries)
                else:
                    self.assertEqual(mask.blocked.size(2), 2 * length)
                for x, y in zip(got, ref):
                    self.assertLess(
                        float(
                            (x.float() - y.float()).norm()
                            / y.float().norm().clamp_min(1e-8)
                        ),
                        0.015,
                    )

    @unittest.skipUnless(
        hasattr(torch, "npu") and torch.npu.is_available(),
        "NPU required",
    )
    def test_variable_prefixes(self):
        torch.manual_seed(1427)
        n, size, b = 512, 8, 4
        valid = torch.zeros(b, n, dtype=torch.bool)
        valid[0, :129] = True
        valid[1, -147:] = True
        valid[1, -40:-31] = False
        valid[2] = True
        ends = torch.tensor([[0, 71, 125], [365, 400, 503], [0, 201, 500], [0, 0, 0]])
        active = torch.ones_like(ends, dtype=torch.bool)
        active[0, -1] = False
        positions = (ends[..., None] + torch.arange(size)).flatten(1)
        layout = AttentionLayout(
            query_positions=positions.npu(),
            key_positions=torch.cat(
                (torch.arange(n).expand(b, -1), positions), 1
            ).npu(),
            context_blocks=ContextBlocks(
                block_size=size,
                context_lengths=ends.npu(),
                context_valid=valid.npu(),
                active_blocks=active.npu(),
                contiguous_positions=True,
            ),
        )
        length = positions.size(1)
        xs = tuple(
            torch.randn(
                b, h, t, 128, device="npu", dtype=torch.bfloat16, requires_grad=True
            )
            for h, t in [(16, length), (2, length + n), (2, length + n)]
        )
        dy = torch.randn_like(xs[0])
        for window, causal in [(None, False), (73, True)]:

            def run(name):
                backend = resolve_attention_backend(name)
                mask, _ = backend.prepare(
                    layout,
                    batch_size=b,
                    num_heads=16,
                    is_causal=causal,
                    sliding_window=window,
                )
                if name == "ascend":
                    self.assertEqual(
                        [(lo, hi) for lo, hi, _ in mask.rows],
                        [(0, 129), (365, 512), (0, 512), (0, 1)],
                    )
                y, _ = backend.attend(
                    *xs,
                    mask=mask,
                    scale=128**-0.5,
                    dropout_p=0.0,
                    training=True,
                    return_lse=False,
                )
                return (y.detach(), *torch.autograd.grad(y, xs, dy))

            with patch.dict(os.environ, {"SPECFORGE_ASCEND_VARLEN": "1"}):
                ref = run("sdpa")
                got = run("ascend")
            for x, y in zip(got, ref):
                self.assertLess(
                    float(
                        (x.float() - y.float()).norm()
                        / y.float().norm().clamp_min(1e-8)
                    ),
                    0.015,
                )
            for grad in got[2:]:
                self.assertEqual(
                    grad[:, :, :n].transpose(1, 2)[~valid.npu()].count_nonzero().item(),
                    0,
                )
            for x in got[:2]:
                self.assertEqual(x[0, :, -size:].count_nonzero().item(), 0)
