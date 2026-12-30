"""Resolve draft metadata and preflight training kernels before model assembly."""


def resolve_draft_config(cfg):
    from .canonical import resolve_config

    return resolve_config(cfg)


def preflight_draft_kernels(cfg, *, algorithm):
    from .canonical import preflight_kernels

    preflight_kernels(cfg)


def draft_config_dict(cfg):
    from specforge.config.draft.codec import encode_config

    return encode_config(resolve_draft_config(cfg))


def training_target_config(cfg):
    """Use the checkpoint reader's target metadata for canonical training."""
    from specforge.checkpoint.resolve import read_target_config

    return read_target_config(
        cfg.model.target_model_path, cache_dir=cfg.model.cache_dir
    )


def training_target_weights(cfg):
    """Open target tensor metadata with configured embedding and LM-head keys."""
    from specforge.checkpoint.target import TargetWeights
    from specforge.config.schema import ModelConfig

    return TargetWeights(
        cfg.model.target_model_path,
        cache_dir=cfg.model.cache_dir,
        keys={
            name: getattr(cfg.model, field)
            for name, field in (
                ("embed_tokens", "embedding_key"),
                ("lm_head", "lm_head_key"),
            )
            if getattr(cfg.model, field) != ModelConfig.model_fields[field].default
        },
    )
