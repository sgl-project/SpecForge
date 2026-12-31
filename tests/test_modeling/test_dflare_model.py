import pytest
import torch

from specforge.modeling import build_draft_model
from specforge.modeling.draft.hf_config import SpecForgeDraftConfig
from specforge.modeling.draft.layers.inputs import LayerInputs
from specforge.modeling.draft.models import DFlareDraftModel, resolve_draft_model
from tests.test_config.draft_fixtures import draft_config
from tests.test_modeling.test_draft_gqa import layout_for


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
def test_dflare(device, dtype):
    torch.manual_seed(42)
    config = draft_config(
        architecture="DFlareDraftModel", target_bindings=(), target_logit_transform=None
    )
    assert resolve_draft_model(config.architecture) is DFlareDraftModel
    assert (
        SpecForgeDraftConfig.from_dict(SpecForgeDraftConfig(config).to_dict()).draft
        == config
    )
    model = build_draft_model(config, device=device, dtype=dtype)
    probs = model.fusion.weights.softmax(-1)
    torch.testing.assert_close(probs.sum(-1), torch.ones_like(probs[:, 0]))
    for length, context in [(1, 3), (4, 5)]:
        model.zero_grad(set_to_none=True)
        ids = torch.arange(length, device=device).expand(2, -1)
        features = torch.randn(
            2, context, 64, device=device, dtype=dtype, requires_grad=True
        )
        left, right = features.chunk(2, -1)
        reference = torch.stack(
            [row[0] * left + row[1] * right for row in probs], dim=2
        )
        torch.testing.assert_close(
            model.fusion(features),
            model.fusion.hidden_norm(reference),
            atol=0.04 if dtype != torch.float32 else 1e-6,
            rtol=0.02,
        )
        layout = layout_for(ids, context)
        inputs = [
            LayerInputs(attention_layout=layout, position_ids=layout.key_positions)
            for _ in config.layer_types
        ]
        logits = model(ids, features, inputs).logits
        assert logits.shape == (2, length, 64)
        assert logits.dtype == dtype
        logits.float().square().sum().backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters())
        assert model.fusion.weights.grad.ne(0).all()
        assert all(t.ne(0).any() for t in features.grad.chunk(2, -1))
        with torch.inference_mode():
            model.eval()
            decoded = model(ids, features, inputs)
            torch.testing.assert_close(decoded.logits, logits)
            model.train()
