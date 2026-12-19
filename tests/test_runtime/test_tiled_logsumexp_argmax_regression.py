"""Regression test for tiled_logsumexp_argmax mixed hidden/weight dtypes and leading -inf vocab tiles."""

import torch
import torch.nn.functional as F

from specforge.algorithms.objectives.teacher import tiled_logsumexp_argmax


def test_tiled_logsumexp_argmax_handles_mixed_dtype_and_neginf_tile():
    """tiled_logsumexp_argmax must cast hidden to weight.dtype and stay finite across all--inf tiles."""
    torch.manual_seed(0)
    hidden = torch.randn(2, 4, dtype=torch.float32)
    weight = torch.randn(8, 4, dtype=torch.bfloat16)

    log_z, argmax, _ = tiled_logsumexp_argmax(hidden, weight, chunk_size=4)
    ref_logits = F.linear(hidden.to(weight.dtype), weight).float()
    torch.testing.assert_close(
        log_z, torch.logsumexp(ref_logits, dim=-1, keepdim=True), atol=1e-5, rtol=1e-5
    )
    assert torch.equal(argmax, ref_logits.argmax(dim=-1))

    # Leading all--inf tile followed by finite tile [1.0, 2.0]
    h2 = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    w2 = torch.tensor(
        [[float("-inf"), 0.0], [float("-inf"), 0.0], [1.0, 0.0], [2.0, 0.0]],
        dtype=torch.float32,
    )
    log_z2, argmax2, _ = tiled_logsumexp_argmax(h2, w2, chunk_size=2)
    assert torch.isfinite(log_z2).all()
    expected = torch.logsumexp(torch.tensor([[1.0, 2.0]]), dim=-1, keepdim=True)
    torch.testing.assert_close(log_z2, expected, atol=1e-5, rtol=1e-5)
    assert argmax2.item() == 3
