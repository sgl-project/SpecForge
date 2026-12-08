from pathlib import Path

import yaml

from specforge.config.draft.codec import parse_draft

PRESET = (
    Path(__file__).resolve().parents[2]
    / "specforge/config/draft/presets/glm-5.2-dspark.yaml"
)


def test_glm52_dspark_preset_uses_live_mask_token():
    config = parse_draft(yaml.safe_load(PRESET.read_text()), target_config=None)

    assert config.spec_config.target_features.mask_token_id == 154852
