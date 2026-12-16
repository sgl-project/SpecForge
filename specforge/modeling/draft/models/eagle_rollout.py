"""Model-owned recurrent execution with caller-scoped, differentiable KV caches."""

from dataclasses import dataclass

import torch
from torch.utils.checkpoint import checkpoint

from specforge.modeling.draft.layers.attention.backends import (
    AttentionBackend,
    AttentionPreparationScope,
    resolve_attention_backend,
)
from specforge.modeling.draft.layers.attention.masks import AttentionLayout
from specforge.modeling.draft.layers.rope import apply_rotary


@dataclass(frozen=True)
class RolloutDocuments:
    """Independent documents packed into one ``[1, length]`` rollout row.

    Anchors attend only within their own document, and a depth is active only
    for anchors whose rollout token stays inside it, exactly as if each
    document were an unpadded row of its own.

    Attributes:
        ids: ``[1, length]`` document index of every anchor.
        ends: ``[1, length]`` exclusive end (row index) of the anchor's document.
        lengths: ``[documents]`` document lengths in row order.
        host_lengths: The same lengths on the host, when known: FlashAttention
            then sizes its segments without reading the device.
    """

    ids: torch.Tensor
    ends: torch.Tensor
    lengths: torch.Tensor
    host_lengths: tuple[int, ...] | None = None

    def __post_init__(self):
        if (
            self.ids.ndim != 2
            or self.ids.shape[0] != 1
            or self.ids.shape[1] < 1
            or self.ends.shape != self.ids.shape
        ):
            raise ValueError(
                "RolloutDocuments ids and ends must be matching nonempty [1, length] tensors"
            )
        if self.lengths.ndim != 1 or self.lengths.numel() < 1:
            raise ValueError(
                "RolloutDocuments lengths must be a nonempty 1D [documents] tensor"
            )
        if not (self.ids.device == self.ends.device == self.lengths.device):
            raise ValueError("RolloutDocuments tensors must share a device")
        if self.host_lengths is not None:
            if len(self.host_lengths) != self.lengths.numel():
                raise ValueError("host_lengths must list the same documents as lengths")
            if (
                min(self.host_lengths) < 1
                or sum(self.host_lengths) != self.ids.shape[1]
            ):
                raise ValueError(
                    "host_lengths must be positive and sum to the packed row length"
                )

    def sizes(self, depth):
        """Host ``(total, max)`` anchors active at ``depth``, when known."""
        if self.host_lengths is None:
            return None
        active = [max(0, length - depth) for length in self.host_lengths]
        return sum(active), max(active)

    def active(self, depth):
        """``[1, length]`` anchors whose depth-``depth`` token is in their document."""
        index = torch.arange(self.ids.shape[1], device=self.ids.device)[None]
        return index + depth < self.ends


class EagleRollout:
    def __init__(self, model, backend, *, ring_group=None, ulysses_group=None):
        self.model, self.backend = model, backend
        self.ring_group, self.ulysses_group = ring_group, ulysses_group
        self.keys, self.values = (), ()

    def step(self, input_ids, features, padding, positions, documents=None):
        input_embeds = self.model.embed_tokens(input_ids).to(features.dtype)
        hidden_states, attention_mask, position_ids = features, padding, positions
        # Capture immutable cache tuples before checkpointing. Recompute must
        # neither append a branch twice nor observe a later rollout's cache.
        previous_keys, previous_values = self.keys, self.values

        cached_step = EagleCachedStep(
            backend=self.backend,
            padding=attention_mask,
            positions=position_ids,
            keys=previous_keys,
            values=previous_values,
            rotary=self.model.backbone.rotary[0],
            ring_group=self.ring_group,
            ulysses_group=self.ulysses_group,
            documents=documents,
        )

        def run(embeds, features):
            # Enter the stage through __call__: FSDP owns its parameter gathers.
            hidden, key, value = self.model.backbone.layers[0](
                torch.cat((embeds, features), -1), cached_step=cached_step
            )
            if self.model.config.draft.spec_config.norm_output:
                hidden = self.model.backbone.final_norm(hidden)
            return hidden, key, value

        backbone = self.model.backbone
        if (
            backbone.gradient_checkpointing
            and backbone.training
            and torch.is_grad_enabled()
        ):
            output, key, value = checkpoint(
                run, input_embeds, hidden_states, use_reentrant=False
            )
        else:
            output, key, value = run(input_embeds, hidden_states)
        self.keys, self.values = (*previous_keys, key), (*previous_values, value)
        return output


@dataclass(frozen=True)
class EagleCachedStep:
    """Immutable inputs for one recurrent stage, including its previous cache."""

    backend: str | AttentionBackend
    padding: torch.Tensor
    positions: torch.Tensor
    keys: tuple
    values: tuple
    rotary: object
    ring_group: object = None
    ulysses_group: object = None
    documents: RolloutDocuments | None = None

    def active(self, length, depth):
        """``[batch, length]`` anchors attending at ``depth``, and per-segment counts.

        A segment is a padded row, or a packed document of a varlen row.
        """
        if self.documents is not None:
            counts = (self.documents.lengths - depth).clamp_min(0)
            return self.documents.active(depth), counts
        counts = (self.padding.sum(-1) - depth).clamp(0, length)
        index = torch.arange(length, device=self.padding.device)[None]
        return index < counts[:, None], counts

    def forward(self, stage, hidden):
        embeds, features = hidden.split(stage.hidden_size, dim=-1)
        padding, positions, keys, values = (
            self.padding,
            self.positions,
            self.keys,
            self.values,
        )
        attention, node = stage.self_attn, stage.self_attn.config
        hidden, residual = stage.prepare_fusion(embeds, features)
        batch, length = hidden.shape[:2]
        if self.documents is not None:
            if self.backend == "usp":
                raise ValueError(
                    "USP attention does not support packed RolloutDocuments"
                )
            if batch != 1 or self.documents.ids.shape[1] != length:
                raise ValueError(
                    "RolloutDocuments must match the [1, length] rollout row"
                )
        query, gate = attention.project_query(hidden)
        key = (
            attention.k_proj(hidden)
            .view(batch, length, node.num_key_value_heads, node.head_dim)
            .transpose(1, 2)
        )
        if node.qk_norm_position == "before_rope":
            key = attention._normalize(key, attention.k_norm)
        value = (
            attention.v_proj(hidden)
            .view(batch, length, node.num_key_value_heads, node.head_dim)
            .transpose(1, 2)
        )
        depth = len(keys)
        rotary = self.rotary
        if rotary is not None:
            # Canonical rotary modules use fixed frequencies, so the global
            # positions give every SP rank the embeddings of the whole sequence.
            embeddings = rotary(hidden, positions + depth)
            query = apply_rotary(
                query, embeddings, interleaved=attention.rope.interleaved
            )
            key = apply_rotary(key, embeddings, interleaved=attention.rope.interleaved)
        if node.qk_norm_position == "after_rope":
            query = attention._normalize(query, attention.q_norm)
            key = attention._normalize(key, attention.k_norm)
        value = value.to(query.dtype)
        if self.backend in ("fa", "usp"):
            output, key, value, active = self._flash(
                query, key, value, keys, values, depth
            )
        else:
            all_keys, all_values = (*keys, key), (*values, value)
            logical_positions = positions[0] if positions.ndim == 3 else positions
            key_positions = torch.cat(
                [logical_positions + i for i in range(depth + 1)], -1
            )
            if self.documents is None:
                valid_length = padding.sum(-1) - depth

                def visible(b, h, q, k):
                    anchor = k % length
                    return (
                        ((k < length) & (anchor <= q) | (anchor == q))
                        & (q < valid_length[b])
                        & (anchor < valid_length[b])
                    )

            else:
                ids, ends = self.documents.ids, self.documents.ends

                def visible(b, h, q, k):
                    anchor = k % length
                    return (
                        ((k < length) & (anchor <= q) | (anchor == q))
                        & (ids[b, q] == ids[b, anchor])
                        & (q + depth < ends[b, q])
                    )

            layout = AttentionLayout(
                query_positions=logical_positions + depth,
                key_positions=key_positions,
                visibility=visible,
                active_queries=(
                    self.documents.active(depth)
                    if self.documents is not None
                    else self.active(length, depth)[0]
                ),
                shared_heads=True,
            )
            with AttentionPreparationScope() as scope:
                prepared = scope.prepare(
                    resolve_attention_backend(self.backend),
                    layout,
                    batch_size=batch,
                    num_heads=node.num_attention_heads,
                    is_causal=node.is_causal,
                    sliding_window=node.sliding_window,
                )
            result = prepared.attend(
                query,
                torch.cat(all_keys, 2),
                torch.cat(all_values, 2),
                scale=node.head_dim**-0.5,
                dropout_p=node.attention_dropout,
                training=stage.training,
            )
            output, active = result.output, result.active_queries
        output = attention.project_output(output, gate, active)
        hidden = residual + output
        hidden = hidden + stage.mlp(stage.post_attention_layernorm(hidden))
        return hidden, key, value

    def _flash(self, query, key, value, keys, values, depth):
        if self.backend == "usp":
            from specforge.modeling.draft.layers.attention.backends.usp_kernels import (
                usp_cached_attention,
            )

            output, key, value = usp_cached_attention(
                query,
                key,
                value,
                keys,
                values,
                ulysses_group=self.ulysses_group,
                ring_group=self.ring_group,
            )
            active, _ = self.active(query.shape[2], depth)
            return output, key, value, active

        from specforge.modeling.draft.layers.attention.backends.cached_flash import (
            _FlashCachedMergeFunc,
            _raise_standard_flash_attn_unavailable,
            _std_flash_attn_varlen_func,
        )

        if _std_flash_attn_varlen_func is None:
            _raise_standard_flash_attn_unavailable()
        query, key, value = [tensor.transpose(1, 2) for tensor in (query, key, value)]
        all_keys = torch.stack((*keys, key), 1)
        all_values = torch.stack((*values, value), 1)
        scale = query.shape[-1] ** -0.5
        active, counts = self.active(query.shape[1], depth)
        sizes = None if self.documents is None else self.documents.sizes(depth)
        output = _FlashCachedMergeFunc.apply(
            query, all_keys, all_values, active, counts, scale, sizes
        )
        return output.transpose(1, 2), key, value, active
