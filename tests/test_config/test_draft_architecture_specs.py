"""Shared protocol values do not imply inheritance between algorithms."""

import dataclasses
import unittest

from specforge.config.draft.architecture import DFlash2Spec, DFlashSpec
from specforge.config.draft.architecture.block import (
    AnchoredBlockSpec,
    DraftOnlyBlockSpec,
)
from specforge.config.draft.architecture.features import TargetFeatureSpec
from specforge.config.draft.architecture.mtp_conditioning import (
    MTPConditioningSpec,
    resolve_mtp_protocol,
)


def dflash2(**overrides):
    return DFlash2Spec(
        **dict(
            block=AnchoredBlockSpec(block_size=16, shift_label=False),
            target_features=TargetFeatureSpec(
                hidden_size=32,
                mask_token_id=31,
                target_layer_ids=(1, 4, 7),
                hidden_source=None,
            ),
            selector_rank=8,
            selector_top_k=4,
            output_multiplier=1.0,
            final_logit_softcapping=None,
            **overrides,
        ),
        mtp=None,
    )


class ArchitectureSpecsTest(unittest.TestCase):
    def test_each_protocol_owns_its_counts(self):
        cases = (
            (
                AnchoredBlockSpec(block_size=16, shift_label=False),
                16,
                15,
                0,
                16,
                tuple(range(1, 16)),
            ),
            (DraftOnlyBlockSpec(block_size=7), 7, 7, 0, 8, tuple(range(7))),
            (
                resolve_mtp_protocol(
                    AnchoredBlockSpec(block_size=7, shift_label=False),
                    MTPConditioningSpec(
                        hidden_size=32,
                        conditioning="replace",
                        residual_rank=None,
                        residual_eps=None,
                        drop_anchor=True,
                    ),
                ),
                7,
                6,
                1,
                8,
                tuple(range(1, 7)),
            ),
            (
                resolve_mtp_protocol(
                    AnchoredBlockSpec(block_size=8, shift_label=False),
                    MTPConditioningSpec(
                        hidden_size=32,
                        conditioning="replace",
                        residual_rank=None,
                        residual_eps=None,
                        drop_anchor=False,
                    ),
                ),
                8,
                6,
                1,
                8,
                tuple(range(2, 8)),
            ),
            (
                resolve_mtp_protocol(
                    DraftOnlyBlockSpec(block_size=7),
                    MTPConditioningSpec(
                        hidden_size=32,
                        conditioning="replace",
                        residual_rank=None,
                        residual_eps=None,
                        drop_anchor=True,
                    ),
                ),
                7,
                7,
                1,
                9,
                tuple(range(7)),
            ),
            (
                resolve_mtp_protocol(
                    DraftOnlyBlockSpec(block_size=8),
                    MTPConditioningSpec(
                        hidden_size=32,
                        conditioning="replace",
                        residual_rank=None,
                        residual_eps=None,
                        drop_anchor=False,
                    ),
                ),
                8,
                7,
                1,
                9,
                tuple(range(1, 8)),
            ),
        )
        for node, slots, predictions, external, window, positions in cases:
            with self.subTest(node=node):
                self.assertEqual(node.num_model_slots, slots)
                self.assertEqual(node.num_draft_tokens, predictions)
                self.assertEqual(node.num_external_candidates, external)
                self.assertEqual(node.verify_window, window)
                self.assertEqual(node.prediction_positions, positions)

    def test_invalid_block_sizes_are_rejected(self):
        factories = (
            lambda size: AnchoredBlockSpec(block_size=size, shift_label=False),
            lambda size: DraftOnlyBlockSpec(block_size=size),
            lambda size: resolve_mtp_protocol(
                AnchoredBlockSpec(block_size=size, shift_label=False),
                MTPConditioningSpec(
                    hidden_size=32,
                    conditioning="replace",
                    residual_rank=None,
                    residual_eps=None,
                    drop_anchor=True,
                ),
            ),
            lambda size: resolve_mtp_protocol(
                AnchoredBlockSpec(block_size=size, shift_label=False),
                MTPConditioningSpec(
                    hidden_size=32,
                    conditioning="replace",
                    residual_rank=None,
                    residual_eps=None,
                    drop_anchor=False,
                ),
            ),
        )
        for make in factories:
            for value in (True, 0, -1, 2.0, "2", None):
                with self.assertRaisesRegex(ValueError, "block_size"):
                    make(value)
        for make in factories[:3]:
            with self.assertRaisesRegex(ValueError, "at least 2"):
                make(1)
        with self.assertRaisesRegex(ValueError, "leaves no draft candidate slots"):
            factories[3](2)
        self.assertEqual(
            resolve_mtp_protocol(
                AnchoredBlockSpec(block_size=7, shift_label=False),
                MTPConditioningSpec(
                    hidden_size=32,
                    conditioning="replace",
                    residual_rank=None,
                    residual_eps=None,
                    drop_anchor=True,
                ),
            ).t1_input_slot,
            0,
        )
        self.assertEqual(
            resolve_mtp_protocol(
                AnchoredBlockSpec(block_size=8, shift_label=False),
                MTPConditioningSpec(
                    hidden_size=32,
                    conditioning="replace",
                    residual_rank=None,
                    residual_eps=None,
                    drop_anchor=False,
                ),
            ).t1_input_slot,
            1,
        )
        for bad in (0, 1, "true", None):
            with self.assertRaisesRegex(ValueError, "drop_anchor"):
                MTPConditioningSpec(
                    hidden_size=32,
                    conditioning="replace",
                    residual_rank=None,
                    residual_eps=None,
                    drop_anchor=bad,
                )

    def test_target_feature_order_and_width(self):
        node = TargetFeatureSpec(
            hidden_size=32,
            mask_token_id=0,
            target_layer_ids=(1, 4, 7),
            hidden_source=None,
        )
        self.assertEqual(node.target_layer_ids, (1, 4, 7))
        self.assertEqual(node.input_width(), 96)
        for value in ([], (), (True,), (-1,), ("1",), [1, 2], (7, 1, 7)):
            with self.assertRaisesRegex(ValueError, "target_layer_ids"):
                TargetFeatureSpec(
                    hidden_size=32,
                    mask_token_id=0,
                    target_layer_ids=value,
                    hidden_source=None,
                )
        for value in (True, -1, 0.0, "0", None):
            with self.assertRaisesRegex(ValueError, "mask_token_id"):
                TargetFeatureSpec(
                    hidden_size=32,
                    mask_token_id=value,
                    target_layer_ids=(1,),
                    hidden_source=None,
                )
        for value in (True, 0, -1, 32.0, "32", None):
            with self.assertRaisesRegex(ValueError, "target_features.hidden_size"):
                TargetFeatureSpec(
                    hidden_size=value,
                    mask_token_id=0,
                    target_layer_ids=(1,),
                    hidden_source=None,
                )

    def test_architectures_compose_nodes_without_inheriting_each_other(self):
        second = dflash2()
        first = DFlashSpec(
            block=second.block, target_features=second.target_features, mtp=None
        )
        self.assertNotIn(DFlashSpec, DFlash2Spec.__mro__)
        self.assertNotIn(DFlash2Spec, DFlashSpec.__mro__)
        self.assertIs(first.protocol, second.protocol)
        self.assertEqual(first.protocol.num_draft_tokens, 15)
        for node in (first, second, first.block, first.target_features):
            self.assertEqual(hash(node), hash(dataclasses.replace(node)))
            with self.assertRaises(dataclasses.FrozenInstanceError):
                node.new_setting = 1

    def test_algorithm_fields_cannot_leak_into_component_or_training_settings(self):
        fields = dataclasses.asdict(dflash2())
        # Reconstruct typed children, rather than letting dictionaries into a frozen node.
        fields.update(
            block=AnchoredBlockSpec(block_size=16, shift_label=False),
            target_features=TargetFeatureSpec(
                hidden_size=32,
                mask_token_id=31,
                target_layer_ids=(1,),
                hidden_source=None,
            ),
        )
        for name in ("conv_kernel_size", "ce_weight", "replacement_probability"):
            with self.assertRaisesRegex(TypeError, name):
                DFlash2Spec(**fields, **{name: 1})
        for name in fields:
            with self.assertRaisesRegex(TypeError, name):
                DFlash2Spec(**{k: v for k, v in fields.items() if k != name})

    def test_mismatched_protocols_and_raw_children_are_rejected(self):
        for block in (
            DraftOnlyBlockSpec(block_size=16),
            {"block_size": 16},
        ):
            with self.assertRaisesRegex(ValueError, "AnchoredBlockSpec"):
                DFlashSpec(
                    block=block,
                    target_features=TargetFeatureSpec(
                        hidden_size=32,
                        mask_token_id=0,
                        target_layer_ids=(1,),
                        hidden_source=None,
                    ),
                    mtp=None,
                )
        with self.assertRaisesRegex(ValueError, "TargetFeatureSpec"):
            DFlashSpec(
                block=AnchoredBlockSpec(block_size=16, shift_label=False),
                target_features={},
                mtp=None,
            )

    def test_selector_and_logit_parameters_are_explicit(self):
        node = dflash2()
        for name in ("selector_rank", "selector_top_k"):
            for value in (True, 0, -1, 1.5, "8"):
                with self.assertRaisesRegex(ValueError, name):
                    dataclasses.replace(node, **{name: value})
        for name in ("output_multiplier", "final_logit_softcapping"):
            for value in (True, 0, -1, "8", float("nan"), float("inf")):
                with self.assertRaisesRegex(ValueError, name):
                    dataclasses.replace(node, **{name: value})
        self.assertEqual(
            dataclasses.replace(
                node, final_logit_softcapping=30
            ).final_logit_softcapping,
            30,
        )


if __name__ == "__main__":
    unittest.main()
