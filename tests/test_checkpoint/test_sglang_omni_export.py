"""The speculators layout that SGLang-Omni loads, and what it cannot carry."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file

from specforge.checkpoint import save_draft
from specforge.checkpoint.formats.sglang import convert_config
from specforge.checkpoint.formats.sglang.converters import serving_weights
from specforge.cli import main
from specforge.export.to_sglang_omni import convert_to_speculators
from specforge.loading import read_draft
from specforge.modeling import build_draft_model
from tests.test_checkpoint.test_loading import write_target
from tests.test_config.draft_fixtures import draft_config, narrow_draft_config
from tests.test_modeling.test_canonical_dflash2 import dflash2_config
from tests.test_modeling.test_canonical_domino import model_config as domino_config


def _dflash2(**spec):
    config = dflash2_config(bound=True)
    return replace(config, spec_config=replace(config.spec_config, **spec))


def _export(root, config, *, target=None):
    model = build_draft_model(config)
    save_draft(model, root / "draft")
    argv = ["export", "--converter", "sglang_omni"]
    argv += ["--checkpoint", str(root / "draft"), "--output-dir", str(root / "omni")]
    if target is not None:
        argv += ["--target-model", str(target)]
    assert main(argv) == 0
    fields = json.loads((root / "omni" / "config.json").read_text())
    return model, fields, load_file(root / "omni" / "model.safetensors")


class SGLangOmniExportTest(unittest.TestCase):
    def test_dflash_ships_the_target_head_and_an_identity_mapping(self):
        config = draft_config()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = write_target(root / "target")
            model, fields, weights = _export(root, config, target=root / "target")
            with self.assertRaisesRegex(ValueError, "serving-only"):
                read_draft(root / "omni")
        expected = serving_weights(config, model.state_dict())
        self.assertEqual(weights.keys(), expected.keys() | {"lm_head.weight", "d2t"})
        for name, tensor in expected.items():
            self.assertTrue(torch.equal(weights[name], tensor), name)
        torch.testing.assert_close(weights["lm_head.weight"], target["lm_head.weight"])
        self.assertEqual(weights["d2t"].tolist(), [0] * config.vocab_size)

        serving = convert_config(config)
        self.assertEqual(fields["speculators_model_type"], "dflash")
        self.assertEqual(fields["draft_vocab_size"], config.vocab_size)
        self.assertEqual(
            [i - 1 for i in fields["aux_hidden_state_layer_ids"]],
            serving["dflash_config"]["target_layer_ids"],
        )
        for name in ("block_size", "mask_token_id"):
            self.assertEqual(fields[name], serving["dflash_config"][name])
        for name in ("is_causal", "sliding_window", "rope_parameters", "head_dim"):
            self.assertEqual(fields["transformer_layer_config"][name], serving[name])

    def test_dflash2_borrows_the_served_head(self):
        config = _dflash2(output_multiplier=1.0, final_logit_softcapping=None)
        with TemporaryDirectory() as tmp:
            model, fields, weights = _export(Path(tmp), config)
        self.assertEqual(
            weights.keys(), serving_weights(config, model.state_dict()).keys()
        )
        self.assertEqual(fields["speculators_model_type"], "dflash2")
        serving = convert_config(config)["dflash_config"]
        for name in (
            "conv_kernel_size",
            "conv_group_size",
            "selector_rank",
            "selector_top_k",
        ):
            self.assertEqual(fields[name], serving[name])

    def test_a_dflash_draft_needs_its_target(self):
        with (
            TemporaryDirectory() as tmp,
            self.assertRaisesRegex(ValueError, "requires --target-model"),
        ):
            _export(Path(tmp), draft_config())

    def test_settings_that_omni_would_ignore_are_rejected(self):
        for config, message in (
            (_dflash2(final_logit_softcapping=None), "output_multiplier"),
            (_dflash2(output_multiplier=1.0), "final_logit_softcapping"),
            (narrow_draft_config(), "target_hidden_size"),
            (domino_config(bound=True), "DominoDraftModel"),
        ):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                convert_to_speculators(config)


if __name__ == "__main__":
    unittest.main()
