"""Merge prefix and block FA outputs and write both stats layouts in one kernel."""

import ctypes as c
from functools import lru_cache

import torch

from .ascend import _group_mask, _mask_local_stats, _prefix_backward_max
from .ascend_build import build_merge_library


@lru_cache(maxsize=16)
def _merge_launcher(device):
    path = build_merge_library(torch.npu.get_device_name(device))
    try:
        launch = c.CDLL(path).launch_merge
    except (OSError, AttributeError) as exc:
        raise RuntimeError(f"Cannot load AscendC merge from {path}: {exc}") from exc
    launch.argtypes = [c.c_void_p] * 12 + [c.c_int] * 6
    launch.restype = None
    return launch


def _tile(rows, size, positional):
    if positional:
        return size
    if 128 % size:
        if rows < 512:
            return size
        # Pack whole blocks even after splitting a long prefix into groups.
        tile = size
        while tile <= 64:
            tile *= 2
        return tile
    if rows >= 1024:
        return 128
    return next(t for t in (128, 64, size) if t >= size and rows % t == 0)


def supports_merge(q, mask):
    b, length, heads, dim = q.shape
    if not (
        0 < heads <= 64
        and dim in (64, 128)
        and 0 < length <= 65536
        and 0 < mask.size <= 128
        and q.numel() < 2**31
        and b > 0
    ):
        return False
    tile = _tile(b * length, mask.size, mask.local_empty is not None)
    padded = ((b * length + tile - 1) // tile) * tile
    return padded * heads * dim < 2**31


def merge(block, prefix, bm, bz, cm, cz):
    batch, length, heads, dim = prefix.shape
    tile = bm.shape[2]
    if (
        not 0 < heads <= 64
        or dim not in (64, 128)
        or not 0 < length <= 65536
        or not 0 < tile <= 128
        or block.dtype != prefix.dtype
        or prefix.dtype not in (torch.float16, torch.bfloat16)
        or block.numel() != ((batch * length + tile - 1) // tile) * tile * heads * dim
        or block.numel() >= 2**31
    ):
        raise ValueError("Invalid BSND merge shape")
    if (
        not all(
            x.is_contiguous() and x.device == prefix.device
            for x in (block, prefix, bm, bz, cm, cz)
        )
        or prefix.device.type != "npu"
    ):
        raise ValueError("Merge requires contiguous tensors on one NPU")
    if not (
        bm.shape == bz.shape == ((batch * length + tile - 1) // tile, heads, tile, 8)
        and cm.shape == cz.shape == (batch, heads, length, 8)
        and all(t.dtype == torch.float32 for t in (bm, bz, cm, cz))
    ):
        raise ValueError("Invalid FA softmax statistics")
    out = [torch.empty_like(x) for x in (prefix, cm, cz, bm, bz)]
    # The merge writes real rows only. Give padding a finite denominator.
    if batch * length % tile:
        out[3][-1].zero_()
        out[4][-1].fill_(1.0)
    with torch.npu.device(prefix.device):
        launch = _merge_launcher(prefix.device)
        launch(
            c.c_void_p(torch.npu.current_stream(prefix.device).npu_stream),
            *[c.c_void_p(t.data_ptr()) for t in (block, prefix, bm, bz, cm, cz, *out)],
            batch * length,
            length,
            tile,
            heads,
            dim,
            int(prefix.dtype == torch.float16),
        )
    return out


def _blocks(tile, x):
    rows = x.size(0) * x.size(1)
    if rows % tile:
        # Only pad whole blocks. Their outputs are ignored, and their zero
        # gradients cannot interact with a real block through the diagonal mask.
        x = torch.nn.functional.pad(x.flatten(0, 1), (0, 0, 0, 0, 0, -rows % tile))
        return x.view(-1, tile, *x.shape[1:])
    return x.reshape(-1, tile, *x.shape[2:])


def _gqa_rows(x, rows, kv_heads):
    """Trade two replicas per KV head for two rows, or undo that permutation."""
    batch, length, heads, dim = x.shape
    if length == rows:
        return x
    if length < rows:
        x = x.view(batch, length, kv_heads, 2, -1, dim)
    else:
        x = x.view(batch, rows, 2, kv_heads, -1, dim)
    return x.transpose(2, 3).contiguous().view(batch, rows, -1, dim)


def _gqa_stats(x, rows, kv_heads):
    return _gqa_rows(x.transpose(1, 2), rows, kv_heads).transpose(1, 2).contiguous()


class Hybrid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask, scale):
        import torch_npu

        n = k.size(1) - q.size(1)
        assert n

        rows = q.size(0) * q.size(1)
        tile = _tile(rows, mask.size, mask.local_empty is not None)
        group_mask = (
            mask.local
            if mask.local_empty is not None
            else _group_mask(q.device, tile, mask.size, mask.causal, mask.sliding)
        )

        def fa(x, a, b, blocked=None, bounds=None):
            return torch_npu.npu_fusion_attention(
                x,
                a,
                b,
                x.size(2),
                "BSND",
                atten_mask=blocked,
                pre_tockens=bounds[0] if bounds else 2147483647,
                next_tockens=bounds[1] if bounds else 2147483647,
                scale=scale,
                keep_prob=1.0,
            )[:3]

        b, bm, bz = fa(
            _blocks(tile, q),
            _blocks(tile, k[:, n:]),
            _blocks(tile, v[:, n:]),
            group_mask,
        )
        _mask_local_stats(bm, bz, mask.local_empty)
        length, heads = q.size(1), k.size(2)
        prefix_q = _gqa_rows(q, mask.blocked.size(2), heads)
        y, m, z = fa(prefix_q, k[:, :n], v[:, :n], mask.blocked, mask.plan.bounds)
        if prefix_q is not q:
            y = _gqa_rows(y, length, heads)
            m = _gqa_stats(m, length, heads)
            z = _gqa_stats(z, length, heads)
        m.masked_fill_(mask.empty, torch.finfo(m.dtype).min)
        z.masked_fill_(mask.empty, 0.0)
        o, m, z, sm, sz = merge(b, y, bm, bz, m, z)
        o.masked_fill_(mask.inactive, 0)
        ctx.scale = scale
        ctx.bounds = mask.plan.bounds
        ctx.save_for_backward(
            q,
            k,
            v,
            o,
            m,
            z,
            sm,
            sz,
            mask.blocked,
            mask.empty,
            mask.inactive,
            group_mask,
            mask.local_empty,
        )
        return o

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        import torch_npu

        (
            q,
            k,
            v,
            o,
            m,
            z,
            sm,
            sz,
            blocked,
            empty,
            inactive,
            group_mask,
            local_empty,
        ) = ctx.saved_tensors
        n = k.size(1) - q.size(1)
        dy = dy.masked_fill(inactive, 0).contiguous()

        tile = sm.size(2)

        def grad(x, a, b, d, y, mm, zz, mask=None, bounds=None):
            return torch_npu.npu_fusion_attention_grad(
                x,
                a,
                b,
                d,
                x.size(2),
                "BSND",
                atten_mask=mask,
                pre_tockens=bounds[0] if bounds else 2147483647,
                next_tockens=bounds[1] if bounds else 2147483647,
                scale_value=ctx.scale,
                keep_prob=1.0,
                attention_in=y,
                softmax_max=mm,
                softmax_sum=zz,
            )[:3]

        dq, dk, dv = grad(
            _blocks(tile, q),
            _blocks(tile, k[:, n:]),
            _blocks(tile, v[:, n:]),
            _blocks(tile, dy),
            _blocks(tile, o),
            _prefix_backward_max(sm, local_empty) if local_empty is not None else sm,
            sz,
            group_mask,
        )
        length, heads = blocked.size(2), k.size(2)
        m = _prefix_backward_max(m, empty)
        if length != q.size(1):
            m = _gqa_stats(m, length, heads)
            z = _gqa_stats(z, length, heads)
        cq, ck, cv = grad(
            _gqa_rows(q, length, heads),
            k[:, :n],
            v[:, :n],
            _gqa_rows(dy, length, heads),
            _gqa_rows(o, length, heads),
            m,
            z,
            blocked,
            ctx.bounds,
        )
        cq = _gqa_rows(cq, q.size(1), heads)
        rows = q.size(0) * q.size(1)
        dq, dk, dv = (x.flatten(0, 1)[:rows] for x in (dq, dk, dv))
        return (
            cq + dq.view_as(q),
            torch.cat((ck, dk.view_as(k[:, n:])), 1),
            torch.cat((cv, dv.view_as(v[:, n:])), 1),
            None,
            None,
        )
