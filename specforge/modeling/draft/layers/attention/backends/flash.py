"""FlashAttention-2 / Ascend FusionAttention over padded sequences, shared by layers."""

import math
from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import Tensor

from ..masks import PaddingMask
from .base import AttentionBackend

# CANN INT32_MAX token sentinel for unbounded pre_tockens / next_tockens.
_NPU_UNBOUNDED_TOKENS = 2147483647


def _is_npu_tensor(tensor: Tensor) -> bool:
    return tensor.device.type == "npu"


def _unpad_metadata(valid, *, materialize_host: bool = False):
    lengths = valid.sum(dim=-1, dtype=torch.int32)
    if materialize_host:
        lengths_list = lengths.tolist()
        if any(length == 0 for length in lengths_list):
            raise ValueError(
                "FlashAttention requires at least one query and key per sequence"
            )
        indices = valid.flatten().nonzero().flatten()
        cumulative = torch.cat(
            (lengths.new_zeros(1), lengths.cumsum(0, dtype=torch.int32))
        )
        actual_seq_lens = []
        running = 0
        for length in lengths_list:
            running += length
            actual_seq_lens.append(running)
        return (
            indices,
            cumulative,
            max(lengths_list, default=0),
            tuple(actual_seq_lens),
            tuple(lengths_list),
        )
    if (lengths == 0).any():
        raise ValueError(
            "FlashAttention requires at least one query and key per sequence"
        )
    indices = valid.flatten().nonzero().flatten()
    cumulative = torch.cat((lengths.new_zeros(1), lengths.cumsum(0, dtype=torch.int32)))
    return indices, cumulative, int(lengths.max().item()), (), ()


def _reject_lse_gradient(grad):
    raise NotImplementedError(
        "FlashAttention does not backpropagate through LSE; use eager or Flex"
    )


class _RejectLSEGradient(torch.autograd.Function):
    """Attach a loud backward error when the kernel returns a detached LSE."""

    @staticmethod
    def forward(ctx, lse, *inputs):
        return lse.detach().clone()

    @staticmethod
    def backward(ctx, grad_lse):
        _reject_lse_gradient(grad_lse)


@lru_cache(maxsize=8)
def _npu_compressed_mask(device):
    # CANN's right-down causal (sparse_mode=3) and band (sparse_mode=4) modes
    # consume this fixed 2048x2048 upper-triangular bool mask even for sequences
    # longer than 2048. Disable inference_mode so an eval-first call never caches
    # an inference tensor that breaks subsequent training backward saves.
    with torch.inference_mode(False):
        return torch.ones(2048, 2048, dtype=torch.bool).triu_(1).to(device)


def _npu_sparse_config(mask, device):
    """Map FlashMask's bottom-right causal/window contract to CANN sparse_mode."""
    left, right = mask.window
    if left >= 0 or right >= 0:
        return (
            4,
            _npu_compressed_mask(device),
            min(left, _NPU_UNBOUNDED_TOKENS) if left >= 0 else _NPU_UNBOUNDED_TOKENS,
            min(right, _NPU_UNBOUNDED_TOKENS) if right >= 0 else _NPU_UNBOUNDED_TOKENS,
        )
    if mask.causal:
        return 3, _npu_compressed_mask(device), _NPU_UNBOUNDED_TOKENS, 0
    return 0, None, _NPU_UNBOUNDED_TOKENS, _NPU_UNBOUNDED_TOKENS


class _AttachZeroGrad(torch.autograd.Function):
    """Pass output through while emitting exact zero grads for unused inputs."""

    @staticmethod
    def forward(ctx, output, *unused_inputs):
        ctx.unused_meta = [
            (t.shape, t.dtype, t.device, t.requires_grad) for t in unused_inputs
        ]
        return output.view_as(output)

    @staticmethod
    def backward(ctx, grad_output):
        grads = [
            torch.zeros(shape, dtype=dtype, device=device) if req else None
            for shape, dtype, device, req in ctx.unused_meta
        ]
        return (grad_output, *grads)


def _attend_npu_single_token_window(
    q_unpad: Tensor,
    k_unpad: Tensor,
    v_unpad: Tensor,
    *,
    actual_seq_qlen: list[int],
    actual_seq_kvlen: list[int],
    heads: int,
    scale: float,
    dropout_p: float,
    training: bool,
    return_lse: bool,
) -> tuple[Tensor, Tensor | None]:
    """Exact O(T*N*D) path for sliding_window=1 (pre_tockens=0, next_tockens=0).

    CANN's aclnnFlashAttentionUnpaddingScoreGradV4 rejects (pre_token=0,
    next_token=0) under sparse_mode=4. With window=(0, 0) and active queries
    bottom-right aligned (s1_active <= s2), each active query attends to
    exactly one key, so softmax([score]) == 1.0, output == aligned_v (with
    optional dropout), lse == (q . aligned_k) * scale, and dq == dk == 0.
    """
    kv_indices_parts = []
    prev_q = 0
    for cq, ck in zip(actual_seq_qlen, actual_seq_kvlen):
        ql = cq - prev_q
        kv_indices_parts.append(
            torch.arange(ck - ql, ck, device=k_unpad.device, dtype=torch.long)
        )
        prev_q = cq
    partner_idx = torch.cat(kv_indices_parts)
    k_aligned = k_unpad[partner_idx]
    v_aligned = v_unpad[partner_idx]
    groups = heads // v_aligned.shape[1]
    if groups > 1:
        k_aligned = k_aligned.repeat_interleave(groups, dim=1)
        v_aligned = v_aligned.repeat_interleave(groups, dim=1)
    if training and dropout_p > 0.0:
        keep_mask = torch.nn.functional.dropout(
            torch.ones(
                (q_unpad.shape[0], heads, 1),
                device=q_unpad.device,
                dtype=torch.float32,
            ),
            p=dropout_p,
            training=True,
        )
        output = (v_aligned.float() * keep_mask).to(v_aligned.dtype)
    else:
        output = v_aligned
    if torch.is_grad_enabled() and (q_unpad.requires_grad or k_unpad.requires_grad):
        output = _AttachZeroGrad.apply(output, q_unpad, k_unpad)
    lse = None
    if return_lse:
        lse = (q_unpad.detach().float() * k_aligned.detach().float()).sum(
            dim=-1
        ).transpose(0, 1) * scale
    return output, lse


def _extract_npu_lse(
    softmax_max,
    softmax_sum,
    *,
    total_q: int,
    heads: int,
    softmax_layout: str = "TND",
) -> Tensor:
    """Convert CANN TND softmax_max/softmax_sum ([T, N, 8]) to [N, T] FP32 LSE.

    With ``softmax_layout="TND"`` (aclnnFlashAttentionVarLenScoreV4), entries
    are stored in logical ``[T, N, 8]`` order. When ``softmax_layout=""``
    (legacy V1), CANN packs logical ``[N, T, 8]`` values into the ``[T, N, 8]``
    output buffer. Parsing strictly by ``softmax_layout`` avoids ambiguity when
    ``total_q == heads``.
    """
    if softmax_max.ndim != 3 or softmax_max.shape[-1] != 8:
        raise RuntimeError(
            "Unexpected npu_fusion_attention softmax_max shape "
            f"{tuple(softmax_max.shape)} for total_q={total_q}, heads={heads}"
        )
    if softmax_sum.shape != softmax_max.shape:
        raise RuntimeError(
            "Mismatched npu_fusion_attention softmax_sum shape "
            f"{tuple(softmax_sum.shape)} vs softmax_max {tuple(softmax_max.shape)}"
        )
    if softmax_layout == "TND":
        if softmax_max.shape[:2] != (total_q, heads):
            raise RuntimeError(
                "Unexpected TND softmax_max shape "
                f"{tuple(softmax_max.shape)} for total_q={total_q}, heads={heads}"
            )
        row_max = softmax_max.detach()[..., 0].float().transpose(0, 1)
        row_sum = softmax_sum.detach()[..., 0].float().transpose(0, 1)
    else:
        if softmax_max.numel() != heads * total_q * 8:
            raise RuntimeError(
                "Unexpected NTD softmax_max shape "
                f"{tuple(softmax_max.shape)} for total_q={total_q}, heads={heads}"
            )
        row_max = softmax_max.detach().reshape(heads, total_q, 8)[..., 0].float()
        row_sum = softmax_sum.detach().reshape(heads, total_q, 8)[..., 0].float()
    tiny = torch.finfo(torch.float32).tiny
    return torch.where(
        row_sum > 0,
        row_max + torch.log(row_sum.clamp_min(tiny)),
        torch.full_like(row_max, -torch.inf),
    )


@dataclass(frozen=True, eq=False)
class FlashMask:
    query_indices: Tensor
    key_indices: Tensor
    cu_query: Tensor
    cu_key: Tensor
    max_query: int
    max_key: int
    causal: bool
    window: tuple[int, int]
    active_queries: Tensor
    npu_query_indices: Tensor | None = None
    actual_seq_qlen: tuple[int, ...] = ()
    actual_seq_kvlen: tuple[int, ...] = ()


class FlashAttentionBackend(AttentionBackend):
    def validate(self, *, head_dim, value_head_dim, dropout_p):
        if head_dim > 256 or value_head_dim != head_dim:
            raise ValueError(
                "FlashAttention requires equal Q/K/V head dimensions no greater than 256"
            )
        if not math.isfinite(dropout_p) or not 0.0 <= dropout_p < 1.0:
            raise ValueError("FlashAttention requires finite dropout_p in [0, 1)")

    def prepare(self, layout, *, batch_size, num_heads, is_causal, sliding_window):
        padding = layout.visibility
        if not isinstance(padding, PaddingMask):
            raise ValueError(
                "FlashAttention requires PaddingMask visibility; use Flex for arbitrary masks"
            )
        layout.validate_dimensions(batch_size, num_heads)
        sliding_window = layout._resolve_window(sliding_window)
        qvalid = padding.query_valid.expand(batch_size, -1)
        kvalid = padding.key_valid.expand(batch_size, -1)
        if layout.active_queries is not None:
            qvalid = qvalid & layout.active_queries
        is_npu = _is_npu_tensor(qvalid)
        qi, cq, mq, seq_q, q_lens = _unpad_metadata(qvalid, materialize_host=is_npu)
        ki, ck, mk, seq_k, k_lens = _unpad_metadata(kvalid, materialize_host=is_npu)
        if is_causal or sliding_window is not None:
            # FA2 aligns query/key sequence ends. Check logical positions after
            # unpadding so causal/window semantics are identical to other backends.
            ends = []
            for valid, positions in (
                (qvalid, layout.query_positions),
                (kvalid, layout.key_positions),
            ):
                positions = positions.expand(batch_size, -1)
                ranks = valid.long().cumsum(-1)
                offsets = positions - ranks
                first = valid.long().argmax(-1, keepdim=True)
                start = offsets.gather(1, first)
                if ((offsets != start) & valid).any():
                    raise ValueError(
                        "FlashAttention requires consecutive unpadded positions"
                    )
                ends.append(start.squeeze(1) + valid.sum(-1))
            if not torch.equal(*ends):
                raise ValueError(
                    "FlashAttention requires bottom-right aligned query/key positions"
                )
        window = (
            (-1, -1)
            if sliding_window is None
            else (sliding_window - 1, 0 if is_causal else sliding_window - 1)
        )
        active = qvalid
        # Q can be longer than KV. Preserve packing/alignment while marking
        # leading rows with no visible key inactive (including projection bias).
        aligned = (
            qvalid.long().cumsum(-1)
            - qvalid.sum(-1, keepdim=True)
            + kvalid.sum(-1, keepdim=True)
            - 1
        )
        if is_causal:
            active = active & (aligned >= 0)
            has_empty_rows = is_npu and any(ql > kl for ql, kl in zip(q_lens, k_lens))
        elif sliding_window is not None:
            active = active & (aligned >= 1 - sliding_window)
            has_empty_rows = is_npu and any(
                ql - kl > sliding_window - 1 for ql, kl in zip(q_lens, k_lens)
            )
        else:
            has_empty_rows = False
        # CANN TND sparse_mode=3/4 forbids leading all-masked rows (Sq > Skv + right).
        # Unpadding only active queries (a bottom-right aligned suffix with >= 1
        # query per sequence) guarantees Sq_active <= Skv + right while leaving
        # inactive rows zeroed on scatter.
        if has_empty_rows:
            npu_qi, _, _, npu_seq_q, _ = _unpad_metadata(active, materialize_host=True)
        elif is_npu:
            npu_qi, npu_seq_q = qi, seq_q
        else:
            npu_qi, npu_seq_q = None, ()
        return (
            FlashMask(
                qi,
                ki,
                cq,
                ck,
                mq,
                mk,
                is_causal,
                window,
                active,
                npu_qi,
                npu_seq_q,
                seq_k,
            ),
            active,
        )

    def _attend_npu(
        self,
        q_unpad,
        k_unpad,
        v_unpad,
        *,
        mask: FlashMask,
        heads: int,
        scale: float,
        dropout_p: float,
        training: bool,
        return_lse: bool,
    ):
        try:
            import torch_npu
        except ImportError as error:
            raise ImportError(
                f"backend='fa' on Ascend NPU requires torch_npu: {error}"
            ) from error

        actual_seq_qlen = (
            list(mask.actual_seq_qlen)
            if mask.actual_seq_qlen
            else mask.cu_query[1:].tolist()
        )
        actual_seq_kvlen = (
            list(mask.actual_seq_kvlen)
            if mask.actual_seq_kvlen
            else mask.cu_key[1:].tolist()
        )
        if mask.window == (0, 0):
            return _attend_npu_single_token_window(
                q_unpad,
                k_unpad,
                v_unpad,
                actual_seq_qlen=actual_seq_qlen,
                actual_seq_kvlen=actual_seq_kvlen,
                heads=heads,
                scale=scale,
                dropout_p=dropout_p,
                training=training,
                return_lse=return_lse,
            )

        sparse_mode, atten_mask, pre_tockens, next_tockens = _npu_sparse_config(
            mask, q_unpad.device
        )
        keep_prob = 1.0 - float(dropout_p) if training else 1.0
        kwargs = {
            "head_num": heads,
            "input_layout": "TND",
            "atten_mask": atten_mask,
            "scale": scale,
            "keep_prob": keep_prob,
            "pre_tockens": pre_tockens,
            "next_tockens": next_tockens,
            "actual_seq_qlen": actual_seq_qlen,
            "actual_seq_kvlen": actual_seq_kvlen,
            "sparse_mode": sparse_mode,
        }
        softmax_layout = "TND"
        q_c = q_unpad.contiguous()
        k_c = k_unpad.contiguous()
        v_c = v_unpad.contiguous()
        try:
            result = torch_npu.npu_fusion_attention(
                q_c, k_c, v_c, softmax_layout="TND", **kwargs
            )
        except (TypeError, RuntimeError) as exc:
            if "softmax_layout" not in str(exc):
                raise
            softmax_layout = ""
            result = torch_npu.npu_fusion_attention(q_c, k_c, v_c, **kwargs)
        output = result[0]
        lse = (
            _extract_npu_lse(
                result[1],
                result[2],
                total_q=q_unpad.shape[0],
                heads=heads,
                softmax_layout=softmax_layout,
            )
            if return_lse
            else None
        )
        return output, lse

    def attend(
        self, query, key, value, *, mask, scale, dropout_p, training, return_lse
    ):
        device_type = query.device.type
        if (
            device_type in ("cuda", "npu")
            and query.dtype == torch.float32
            and torch.is_autocast_enabled(device_type)
        ):
            # weighted QK norm promotes Q/K to FP32 under autocast; cast like SDPA
            dtype = torch.get_autocast_dtype(device_type)
            query, key, value = query.to(dtype), key.to(dtype), value.to(dtype)
        if device_type not in ("cuda", "npu") or query.dtype not in (
            torch.float16,
            torch.bfloat16,
        ):
            raise ValueError(
                "FlashAttention requires CUDA or NPU fp16/bf16 query/key/value"
            )
        self.validate(
            head_dim=query.shape[-1],
            value_head_dim=value.shape[-1],
            dropout_p=dropout_p if training else 0.0,
        )

        def unpad(tensor, indices):
            return tensor.transpose(1, 2).flatten(0, 1)[indices]

        batch, heads, length, width = query.shape
        q_indices = (
            mask.npu_query_indices
            if device_type == "npu" and mask.npu_query_indices is not None
            else mask.query_indices
        )
        q_unpad = unpad(query, q_indices)
        k_unpad = unpad(key, mask.key_indices)
        v_unpad = unpad(value, mask.key_indices)

        if device_type == "npu":
            output, lse = self._attend_npu(
                q_unpad,
                k_unpad,
                v_unpad,
                mask=mask,
                heads=heads,
                scale=scale,
                dropout_p=dropout_p,
                training=training,
                return_lse=return_lse,
            )
        else:
            # in try, Transformers' remote-code import check treats it as optional
            try:
                from flash_attn import flash_attn_varlen_func
            except ImportError as error:
                raise ImportError(
                    f"backend='flash' requires flash-attn: {error}"
                ) from error

            result = flash_attn_varlen_func(
                q_unpad,
                k_unpad,
                v_unpad,
                mask.cu_query,
                mask.cu_key,
                mask.max_query,
                mask.max_key,
                dropout_p=dropout_p if training else 0.0,
                softmax_scale=scale,
                causal=mask.causal,
                window_size=mask.window,
                return_attn_probs=return_lse,
            )
            output, lse = (result[0], result[1]) if return_lse else (result, None)

        padded = output.new_zeros(batch * length, heads, width).index_copy(
            0, q_indices, output
        )
        if lse is not None:
            lse = lse.new_full((heads, batch * length), -torch.inf).index_copy(
                1, q_indices, lse
            )
            lse = lse.view(heads, batch, length).transpose(0, 1)
            lse = lse.masked_fill(~mask.active_queries[:, None, :], -torch.inf)
            if torch.is_grad_enabled() and any(
                t.requires_grad for t in (query, key, value)
            ):
                if lse.requires_grad:
                    # flash_attn's varlen backward silently drops the LSE gradient
                    lse.register_hook(_reject_lse_gradient)
                else:
                    # kernel/helper returned a detached LSE (e.g., _extract_npu_lse)
                    lse = _RejectLSEGradient.apply(lse, query, key, value)
        return padded.view(batch, length, heads, width).transpose(1, 2), lse
