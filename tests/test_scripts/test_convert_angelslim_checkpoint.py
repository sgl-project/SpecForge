import json
import sys

import pytest
import torch
from safetensors.torch import load_file, save_file

from scripts.convert_angelslim_checkpoint import convert, main
from specforge.modeling import build_draft_model
from specforge.modeling.draft.models import DFlareDraftModel
from tests.test_config.draft_fixtures import draft_config
from tests.test_modeling.test_canonical_dflash import inputs_for


@pytest.fixture
def source(tmp_path):
    config = draft_config(architecture="DFlareDraftModel")
    model = build_draft_model(config)
    with torch.no_grad():
        model.fusion.weights.normal_()
    payload = dict(
        architectures=["QwenDFlareDraftModel"],
        model_type="qwen3",
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_hidden_layers=2,
        max_position_embeddings=256,
        vocab_size=64,
        intermediate_size=64,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        rope_theta=10000,
        block_size=8,
        tie_word_embeddings=True,
        dflash_config=dict(mask_token_id=63, target_layer_ids=[1, 3]),
    )
    (tmp_path / "config.json").write_text(json.dumps(payload))
    state = {
        f"layers.{key}": value
        for key, value in model.backbone.layers.state_dict().items()
    }
    state["norm.weight"] = model.backbone.final_norm.weight
    state["layer_fusion_weights"] = model.fusion.weights
    state["hidden_norm.weight"] = model.fusion.hidden_norm.weight
    save_file(state, tmp_path / "model.safetensors")
    return model


def test_roundtrip(tmp_path, source, monkeypatch):
    output = tmp_path / "converted"
    args = [
        "convert_angelslim_checkpoint.py",
        "--checkpoint",
        str(tmp_path),
        "--output-dir",
        str(output),
    ]
    monkeypatch.setattr(sys, "argv", args + ["--dry-run"])
    main()
    assert not output.exists()
    monkeypatch.setattr(sys, "argv", args + ["--verify"])
    main()
    restored = DFlareDraftModel.from_pretrained(output)
    assert restored.config.draft == source.config.draft
    torch.testing.assert_close(
        restored.state_dict(), source.state_dict(), atol=0, rtol=0
    )
    for name in source.config.draft.target_bindings:
        table = torch.randn(64, 32)
        for model in (source, restored):
            getattr(model, name).load_target_weight(table)
    inputs = inputs_for(source.config.draft)
    torch.testing.assert_close(
        source(*inputs).logits, restored(*inputs).logits, atol=0, rtol=0
    )


@pytest.mark.parametrize("error", ["missing", "unexpected", "invalid tensor"])
def test_bad_checkpoint(tmp_path, source, error):
    path = tmp_path / "model.safetensors"
    state = dict(load_file(path))
    if error == "missing":
        del state["layers.0.self_attn.k_proj_target.weight"]
    elif error == "unexpected":
        state["extra"] = torch.zeros(1)
    else:
        state["layer_fusion_weights"] = torch.ones(3, 2)
    path.unlink()
    save_file(state, path)
    pattern = {
        "missing": "missing keys: .*k_proj_target",
        "unexpected": "unexpected keys: .*extra",
        "invalid tensor": "invalid tensor layer_fusion_weights",
    }[error]
    with pytest.raises(ValueError, match=pattern):
        convert(tmp_path, tmp_path / "out", dry_run=True)
