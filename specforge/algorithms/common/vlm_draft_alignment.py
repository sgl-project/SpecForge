"""Draft-side alignment of expanded vision-language captures."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(kw_only=True)
class VisionTokenOptions:
    """DFlash/DSpark opt-in via training.objective_options.vision_token_ids.

    A batch may instead provide a boolean [batch, sequence] vision_token_mask.
    The union is excluded from supervision, never from context attention.
    """

    vision_token_ids: tuple[int, ...] = ()

    def __post_init__(self):
        if not isinstance(self.vision_token_ids, (list, tuple)) or any(
            type(token) is not int for token in self.vision_token_ids
        ):
            raise ValueError("vision_token_ids must be a sequence of integers")
        self.vision_token_ids = tuple(self.vision_token_ids)

    def prepare_batch(self, batch):
        """Apply the same mask before host anchor selection and device forward."""
        vision = batch.get("vision_token_mask")
        if vision is None and not self.vision_token_ids:
            return batch

        ids, loss = batch["input_ids"], batch["loss_mask"]
        if ids.ndim != 2 or loss.shape != ids.shape:
            raise ValueError("input_ids and loss_mask must share [batch, sequence]")
        embeddings = batch.get("inputs_embeds")
        if embeddings is not None and (
            embeddings.ndim != 3 or embeddings.shape[:2] != ids.shape
        ):
            raise ValueError(
                "inputs_embeds must align with input_ids [batch, sequence, width]"
            )
        if vision is not None:
            if (
                not isinstance(vision, Tensor)
                or vision.shape != ids.shape
                or vision.dtype != torch.bool
            ):
                raise ValueError(
                    "vision_token_mask must be boolean and match input_ids"
                )
            vision = vision.to(ids.device)
        for token in self.vision_token_ids:
            matches = ids == token
            vision = matches if vision is None else vision | matches

        # CE and the DSpark predecessor embedding index even zero-weight slots.
        # Keep out-of-vocabulary placeholders out of both lookups. Captured
        # features, attention_mask and the caller's tensors remain untouched.
        aligned = {
            **batch,
            "input_ids": ids.masked_fill(vision, 0),
            "loss_mask": loss.masked_fill(vision.to(loss.device), 0),
            "vision_token_mask": vision,
        }
        positions = batch.get("position_ids")
        if positions is not None:
            if not isinstance(positions, Tensor):
                raise ValueError("position_ids must be a tensor")
            if positions.shape == ids.shape[1:]:
                positions = positions.expand_as(ids)
            if positions.shape not in (ids.shape, (3, *ids.shape)):
                raise ValueError(
                    "position_ids must be [sequence], [batch, sequence] or "
                    f"[3, batch, sequence] for input_ids {tuple(ids.shape)}, "
                    f"got {tuple(positions.shape)}"
                )
            aligned["position_ids"] = positions
        return aligned


def block_position_ids(
    context: Tensor, slots: Tensor, *, sequence_parallel=None
) -> Tensor:
    """Append rotary coordinates for local input slots in global token space.

    Preserve all three M-RoPE axes. Slots past the captured tail are masked
    from loss but still need distinct rotary coordinates in the draft block.
    """
    positions = context
    if sequence_parallel is not None and sequence_parallel.size > 1:
        positions = sequence_parallel.all_gather_sequence(context, dim=-1)
    indices = slots.flatten(1).long()
    bounded = indices.clamp(0, positions.shape[-1] - 1)
    offset = (indices - bounded).to(context.dtype)
    if positions.ndim == 3:
        bounded = bounded.expand(3, -1, -1)
    selected = positions.gather(-1, bounded) + offset
    return torch.cat((context, selected), dim=-1)
