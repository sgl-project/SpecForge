"""Shared-trunk Qwen3 full-attention teacher."""

import torch
from torch import nn


class Qwen3TreeTarget(nn.Module):
    """Use a frozen Qwen3 decoder with a per-request ancestry mask."""

    def __init__(self, model, *, max_packed_tokens=4096):
        super().__init__()
        config = model.config
        if config.model_type != "qwen3" or any(
            layer != "full_attention" for layer in config.layer_types
        ):
            raise ValueError("requires a full-attention Qwen3 target")
        if config._attn_implementation not in ("eager", "sdpa"):
            raise ValueError("tree masks require eager or SDPA attention")
        if type(max_packed_tokens) is not int or max_packed_tokens < 1:
            raise ValueError("max_packed_tokens must be a positive integer")
        self.max_packed_tokens = max_packed_tokens
        self.target_id = "qwen3"
        self.head_id = "lm_head"
        self.decoder = model.model
        self.head = model.lm_head
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def score_tree_hidden(self, request):
        request.validate()
        if request.target_id != self.target_id or request.head_id != self.head_id:
            raise ValueError("unexpected target or output head")
        packed = len(request.trunk) + sum(
            max(b.valid_length - 1, 0) for b in request.branches
        )
        if packed > self.max_packed_tokens:
            raise ValueError("proposal exceeds packed-token limit")
        weight = self.head.weight
        tree = request.build_tree(device=weight.device, include_visibility=True)
        mask = weight.new_zeros(tree.visibility.shape).masked_fill_(
            ~tree.visibility, torch.finfo(weight.dtype).min
        )
        states = self.decoder(
            input_ids=tree.input_ids[None],
            position_ids=tree.position_ids[None],
            attention_mask=mask[None, None],
            use_cache=False,
        ).last_hidden_state
        indices = tree.readout_indices
        return states[0, indices.clamp_min(0)].masked_fill_(
            (indices < 0).unsqueeze(-1), 0
        )
