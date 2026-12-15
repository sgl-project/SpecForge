"""Family-independent HF base for draft models."""

from itertools import chain

import torch
from torch import nn
from transformers import PreTrainedModel
from transformers import initialization as init
from transformers.modeling_utils import (
    get_device,
    get_torch_context_manager_or_global_device,
)

from .backbone import DraftBackbone
from .bindings import _TargetWeight
from .hf_config import SpecForgeDraftConfig


class DraftPreTrainedModel(PreTrainedModel):
    config_class = SpecForgeDraftConfig
    _supports_attention_backend = False
    supports_gradient_checkpointing = True
    _no_split_modules = []
    _tied_weights_keys = {"lm_head.weight": "embed_tokens.weight"}
    #: DelayedFP8Scales once configure_fp8_backbone enables FP8 projections;
    #: training state, never exported. Unannotated: PreTrainedModel resolves
    #: class annotations when a subclass is defined.
    delayed_scales = None

    def __init__(self, config: SpecForgeDraftConfig):
        if not isinstance(config, SpecForgeDraftConfig):
            raise TypeError("draft models require SpecForgeDraftConfig")
        if type(self).__name__ != config.draft.architecture:
            raise ValueError("model class name must match draft.architecture")
        super().__init__(config)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        """Restore complete draft artifacts; partial weights use explicit loading APIs."""
        output_loading_info = kwargs.pop("output_loading_info", False)
        model, info = super().from_pretrained(*args, output_loading_info=True, **kwargs)
        invalid = {
            key: info[key]
            for key in ("missing_keys", "unexpected_keys", "mismatched_keys")
            if info.get(key)
        }
        if invalid:
            raise ValueError(f"Invalid draft checkpoint: {invalid}")
        # HF restores tensors directly, bypassing load_state_dict post-hooks.
        for module in model.modules():
            validate = getattr(module, "validate_draft_state", None)
            if validate is not None:
                validate()
        return (model, info) if output_loading_info else model

    def validate_export_state(self, state) -> None:
        """Validate owned checkpoint tensors without loading them into the model.

        The model may be on meta and target bindings remain unmaterialized.
        Components receive their local state keys; model-owned state is checked by
        `validate_own_export_state`.
        """
        for name, module in self.named_modules():
            if not name:
                continue
            validate = getattr(module, "validate_export_state", None)
            if validate is not None:
                prefix = name + "."
                validate(
                    {
                        key[len(prefix) :]: value
                        for key, value in state.items()
                        if key.startswith(prefix)
                    }
                )
        self.validate_own_export_state(state)

    def validate_own_export_state(self, state) -> None:
        """Check state the model itself owns; components are checked separately."""

    def finalize_initialization(self, *, loaded_keys: frozenset[str]) -> None:
        """Finish scratch/warm-start initialization after copying and binding weights.

        loaded_keys names the draft state supplied by the weight plan. Overrides
        may initialize fresh derived state, but must preserve loaded state and
        reject incomplete groups. This hook performs no file I/O and is not
        called when restoring a complete checkpoint.
        """

    def init_weights(self):
        on_meta = [
            tensor.is_meta for tensor in chain(self.parameters(), self.buffers())
        ]
        if (
            on_meta and all(on_meta)
        ) or get_torch_context_manager_or_global_device() == torch.device("meta"):
            self.tie_weights(recompute_mapping=False)
            return
        if any(on_meta):
            raise ValueError("draft is partly on meta; materialize every tensor first")
        super().init_weights()

    def _move_missing_keys_from_meta_to_device(
        self, missing_keys, device_map, device_mesh, hf_quantizer
    ):
        super()._move_missing_keys_from_meta_to_device(
            missing_keys, device_map, device_mesh, hf_quantizer
        )
        # Bound weights are deliberately absent from the draft state_dict, so HF
        # does not include them in missing_keys. Allocate, but leave them unbound.
        for name, module in self.named_modules():
            if isinstance(module, _TargetWeight) and module.weight.is_meta:
                device = get_device(
                    device_map, f"{name}.weight", valid_torch_device=True
                )
                module.to_empty(device=device)

    def _initialize_weights(self, module, is_custom_code=False):
        # HF's custom-code shortcut skips resets that initialize child tensors.
        super()._initialize_weights(module, False)

    @torch.no_grad()
    def _init_weights(self, module):
        """Own basic initialization without HF family defaults or name matching.

        Components with special parameters or buffers implement
        reset_draft_parameters(*, initializer_range), one signature for all;
        those that scale by the model's initializer_range use it.
        They must respect HF's initialized-tensor flags when restoring partial
        weights, for example by using transformers.initialization primitives.
        HF's module flags prevent repeated post_init from overwriting weights.
        """
        custom = getattr(module, "reset_draft_parameters", None)
        if custom is not None:
            custom(initializer_range=self.config.draft.initializer_range)
        elif isinstance(module, (nn.Linear, nn.Embedding)):
            init.normal_(
                module.weight, mean=0.0, std=self.config.draft.initializer_range
            )
            if isinstance(module, nn.Linear) and module.bias is not None:
                init.zeros_(module.bias)
            if isinstance(module, nn.Embedding) and module.padding_idx is not None:
                if not getattr(module.weight, "_is_hf_initialized", False):
                    init.zeros_(module.weight[module.padding_idx])
        elif isinstance(module, nn.LayerNorm):
            if module.weight is not None:
                init.ones_(module.weight)
            if module.bias is not None:
                init.zeros_(module.bias)
        elif any(
            True
            for _ in chain(
                module.parameters(recurse=False), module.buffers(recurse=False)
            )
        ):
            raise TypeError(
                f"{type(module).__name__} must define reset_draft_parameters"
            )

    def compute_logits(self, hidden):
        """Project decoder states; specialized models retain their own transforms."""
        return self.lm_head(hidden)

    def project(self, hidden):
        """Run prediction heads without repeating backbone execution."""
        return {"logits": self.compute_logits(hidden)}

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        options = dict(gradient_checkpointing_kwargs or {})
        if options.pop("use_reentrant", False) is not False or options:
            raise ValueError("DraftBackbone supports only use_reentrant=False")
        backbones = [
            module for module in self.modules() if isinstance(module, DraftBackbone)
        ]
        if not backbones:
            raise ValueError("model has no DraftBackbone to checkpoint")
        for backbone in backbones:
            backbone.gradient_checkpointing = True

    def gradient_checkpointing_disable(self):
        for module in self.modules():
            if isinstance(module, DraftBackbone):
                module.gradient_checkpointing = False
