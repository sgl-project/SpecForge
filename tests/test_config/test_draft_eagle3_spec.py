"""EAGLE3 fusion dimensions and feature semantics are explicit and immutable."""

import dataclasses
import json
import unittest
from unittest.mock import patch

from specforge.config.draft.architecture import Eagle3Spec, RetrievalHeadSpec
from specforge.config.draft.architecture.eagle_fusion import AuxiliaryFeatureSpec
from specforge.config.draft.codec import decode_config, encode_config
from tests.test_config.draft_fixtures import draft_config


def eagle_config(**overrides):
    base = draft_config()
    return dataclasses.replace(
        base,
        **(
            dict(
                architecture="Eagle3DraftModel",
                layer_types=("full_dense",),
                attention_configs={
                    "full": dataclasses.replace(
                        base.attention_configs["full"], is_causal=True
                    )
                },
                draft_vocab_size=32,
                target_bindings=("embed_tokens",),
                target_logit_transform=None,
                spec_config=Eagle3Spec(
                    target_features=AuxiliaryFeatureSpec(
                        target_layer_ids=(1, 3, 4), hidden_size=32
                    ),
                    normalize_features=False,
                    norm_output=False,
                    attention_fusion=False,
                    post_mlp_norm=False,
                    retrieval_head=None,
                ),
            )
            | overrides
        ),
    )


class Eagle3SpecTest(unittest.TestCase):
    def test_fusion_and_output_norm_choices_round_trip(self):
        for feature_norm in (False, True):
            for output_norm in (False, True):
                base = eagle_config()
                spec = dataclasses.replace(
                    base.spec_config,
                    normalize_features=feature_norm,
                    norm_output=output_norm,
                )
                node = dataclasses.replace(base, spec_config=spec)
                self.assertIsNone(spec.protocol)
                self.assertEqual(spec.target_features.input_width, 96)
                self.assertEqual(spec.attention_input_width(32, 0), 64)
                restored = decode_config(json.loads(json.dumps(encode_config(node))))
                self.assertEqual(restored, node)
                self.assertEqual(hash(restored), hash(node))

    def test_target_feature_width_and_layers_are_checked_on_reload(self):
        payload = encode_config(eagle_config(target_bindings=()))
        target = {"hidden_size": 32, "vocab_size": 64, "num_hidden_layers": 8}
        decode_config(payload, target_config=target)
        for field, value, message in (
            ("hidden_size", 64, "target_features.hidden_size"),
            ("num_hidden_layers", 4, "target_layer_ids"),
            ("num_hidden_layers", 5, "final target layer"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                decode_config(payload, target_config=target | {field: value})
        spec = dataclasses.replace(
            eagle_config().spec_config,
            target_features=AuxiliaryFeatureSpec(
                target_layer_ids=(1, 3, 4), hidden_size=64
            ),
        )
        node = eagle_config(spec_config=spec, target_bindings=())
        decode_config(encode_config(node), target_config=target | {"hidden_size": 64})

    def test_single_layer_causality_and_bound_head_constraints(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            eagle_config(layer_types=("full_dense", "full_dense"))
        with self.assertRaisesRegex(ValueError, "causal"):
            eagle_config(attention_configs=draft_config().attention_configs)
        with self.assertRaisesRegex(ValueError, "bound lm_head"):
            eagle_config(
                target_bindings=("lm_head",),
                target_logit_transform=draft_config().target_logit_transform,
            )
        for index in (-1, True, 1):
            with self.assertRaises(ValueError):
                eagle_config().spec_config.attention_input_width(32, index)

    def test_attention_must_support_projected_kv(self):
        attention = eagle_config().attention_configs["full"]
        flags = attention.capabilities() - {"projected_kv"}
        with patch.object(type(attention), "capabilities", return_value=flags):
            with self.assertRaisesRegex(ValueError, "projected_kv"):
                eagle_config()

    def test_auxiliary_fusion_accepts_any_nonempty_ordered_selection(self):
        for layers in ((1,), (1, 3), (0, 1, 3, 4)):
            features = AuxiliaryFeatureSpec(target_layer_ids=layers, hidden_size=32)
            self.assertEqual(features.input_width, 32 * len(layers))
            spec = dataclasses.replace(
                eagle_config().spec_config, target_features=features
            )
            node = eagle_config(spec_config=spec)
            self.assertEqual(decode_config(encode_config(node)), node)

    def test_feature_nodes_and_boolean_settings_are_strict(self):
        for layers in ([], (), (2, 1), (1, 1), (1, True, 3), (1, -1, 3)):
            with self.assertRaisesRegex(ValueError, "target_layer_ids"):
                AuxiliaryFeatureSpec(target_layer_ids=layers, hidden_size=32)
        for width in (0, True, 1.5):
            with self.assertRaisesRegex(ValueError, "hidden_size"):
                AuxiliaryFeatureSpec(target_layer_ids=(1, 2, 3), hidden_size=width)
        for field, value in (
            ("target_features", {}),
            ("normalize_features", 1),
            ("norm_output", None),
        ):
            with self.assertRaisesRegex(ValueError, field):
                dataclasses.replace(eagle_config().spec_config, **{field: value})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            eagle_config().spec_config.norm_output = True

    def test_runtime_and_mapping_tensors_do_not_enter_structure(self):
        node = eagle_config()
        for field in ("ttt_length", "num_steps", "d2t", "loss_weight", "mask_token_id"):
            payload = encode_config(node)
            payload["spec_config"][field] = 1
            with self.assertRaisesRegex(ValueError, field):
                decode_config(payload)
        for field in (
            "target_features",
            "normalize_features",
            "norm_output",
            "attention_fusion",
            "post_mlp_norm",
            "retrieval_head",
        ):
            payload = encode_config(node)
            payload["spec_config"].pop(field)
            with self.assertRaisesRegex(ValueError, field):
                decode_config(payload)

    def test_attention_fusion_post_mlp_norm_and_retrieval_head_validation(self):
        base = eagle_config(draft_vocab_size=64)
        spec = dataclasses.replace(
            base.spec_config,
            attention_fusion=True,
            post_mlp_norm=True,
            retrieval_head=RetrievalHeadSpec(rank=8, num_candidates=16, learned=False),
        )
        node = dataclasses.replace(base, spec_config=spec)
        self.assertEqual(spec.attention_input_width(32, 0), 32)
        self.assertEqual(
            decode_config(json.loads(json.dumps(encode_config(node)))), node
        )
        # Mutual exclusion between norm_output and post_mlp_norm.
        with self.assertRaisesRegex(ValueError, "post_mlp_norm"):
            dataclasses.replace(spec, norm_output=True)
        # retrieval_head requires full vocabulary and valid dimensions.
        with self.assertRaisesRegex(ValueError, "full vocabulary"):
            eagle_config(
                draft_vocab_size=32,
                spec_config=dataclasses.replace(
                    eagle_config().spec_config,
                    retrieval_head=RetrievalHeadSpec(
                        rank=4, num_candidates=8, learned=False
                    ),
                ),
            )
        for bad_head in (
            RetrievalHeadSpec(rank=33, num_candidates=8, learned=False),
            RetrievalHeadSpec(rank=4, num_candidates=65, learned=False),
        ):
            with self.assertRaisesRegex(ValueError, "exceed the dense head"):
                dataclasses.replace(
                    base,
                    spec_config=dataclasses.replace(
                        base.spec_config, retrieval_head=bad_head
                    ),
                )
        learned_spec = dataclasses.replace(
            spec,
            retrieval_head=RetrievalHeadSpec(rank=8, num_candidates=16, learned=True),
        )
        learned_node = dataclasses.replace(base, spec_config=learned_spec)
        self.assertEqual(
            decode_config(json.loads(json.dumps(encode_config(learned_node)))),
            learned_node,
        )
        from specforge.config.draft.codec import parse_draft

        legacy_payload = encode_config(node)
        del legacy_payload["spec_config"]["retrieval_head"]["learned"]
        self.assertEqual(parse_draft(legacy_payload, target_config=None), node)
        for bad_head in (
            RetrievalHeadSpec(rank=4, num_candidates=3, learned=True),
            RetrievalHeadSpec(rank=4, num_candidates=64, learned=True),
        ):
            with self.assertRaisesRegex(ValueError, "4 <= num_candidates < vocab_size"):
                dataclasses.replace(
                    base,
                    spec_config=dataclasses.replace(
                        base.spec_config, retrieval_head=bad_head
                    ),
                )
        for bad_kwargs in (
            {"rank": 0, "num_candidates": 8, "learned": False},
            {"rank": 4, "num_candidates": 0, "learned": False},
            {"rank": 4, "num_candidates": 8, "learned": 1},
        ):
            with self.assertRaises(ValueError):
                RetrievalHeadSpec(**bad_kwargs)
        # parse_draft fills omitted optional EAGLE3 fields while decode stays strict.
        payload = encode_config(eagle_config())
        for key in ("attention_fusion", "post_mlp_norm", "retrieval_head"):
            payload["spec_config"].pop(key)
        with self.assertRaisesRegex(ValueError, "missing fields"):
            decode_config(payload)
        self.assertEqual(parse_draft(payload, target_config=None), eagle_config())


if __name__ == "__main__":
    unittest.main()
