import logging
import types

import pytest
import torch

from specforge.loading import (
    _check_mask_token_embedding,
    _warn_if_mask_token_weight_is_dead,
)


def test_dead_mask_token_weight_warns(caplog):
    embedding_weight = torch.randn(16, 8)
    embedding_weight[3] = 0.0

    with caplog.at_level(logging.WARNING):
        assert _warn_if_mask_token_weight_is_dead(embedding_weight, 3)

    assert "mask_token_id=3" in caplog.text
    assert "may be untrained" in caplog.text


def test_live_mask_token_weight_does_not_warn(caplog):
    embedding_weight = torch.randn(16, 8)

    with caplog.at_level(logging.WARNING):
        assert not _warn_if_mask_token_weight_is_dead(embedding_weight, 3)

    assert caplog.text == ""


@pytest.mark.parametrize("mask_token_id", [-1, 16])
def test_mask_token_weight_out_of_range_raises(mask_token_id):
    embedding_weight = torch.randn(16, 8)

    with pytest.raises(ValueError, match="within the embedding vocabulary"):
        _warn_if_mask_token_weight_is_dead(embedding_weight, mask_token_id)


def test_meta_mask_token_weight_is_skipped():
    embedding_weight = torch.empty(16, 8, device="meta")

    assert not _warn_if_mask_token_weight_is_dead(embedding_weight, 3)


def test_check_skips_missing_mask_token_id(caplog):
    embedding = types.SimpleNamespace(weight=torch.zeros(16, 8), _bound=True)
    config = types.SimpleNamespace(
        draft=types.SimpleNamespace(
            spec_config=types.SimpleNamespace(
                target_features=types.SimpleNamespace(mask_token_id=None)
            )
        )
    )

    with caplog.at_level(logging.WARNING):
        _check_mask_token_embedding(
            types.SimpleNamespace(embed_tokens=embedding), config
        )

    assert caplog.text == ""


def test_check_skips_unbound_target_embedding(caplog):
    embedding = types.SimpleNamespace(
        weight=torch.zeros(16, 8),
        _bound=False,
    )
    config = types.SimpleNamespace(
        draft=types.SimpleNamespace(
            spec_config=types.SimpleNamespace(
                target_features=types.SimpleNamespace(mask_token_id=3)
            )
        )
    )

    with caplog.at_level(logging.WARNING):
        _check_mask_token_embedding(
            types.SimpleNamespace(embed_tokens=embedding), config
        )

    assert caplog.text == ""
