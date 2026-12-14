"""Orthogonal MTPConditioningSpec and MTPBlockProtocol across all 4 draft families."""

import dataclasses
import unittest

from specforge.config.draft.architecture import (
    DFlash2Spec,
    DFlashSpec,
    DominoSpec,
    DSparkSpec,
    MTPBlockProtocol,
    MTPConditioningSpec,
)
from specforge.config.draft.architecture.block import (
    AnchoredBlockSpec,
    DraftOnlyBlockSpec,
)
from specforge.config.draft.architecture.domino import DominoBlockSpec, GRUHeadSpec
from specforge.config.draft.architecture.dspark import (
    ConfidenceHeadSpec,
    MarkovHeadSpec,
)
from specforge.config.draft.codec import decode_config, encode_config, parse_draft
from tests.test_config.draft_fixtures import draft_config


def mtp_spec(**overrides) -> MTPConditioningSpec:
    values = dict(
        hidden_size=32,
        conditioning="residual_lowrank",
        residual_rank=8,
        residual_eps=1e-6,
        drop_anchor=False,
    )
    return MTPConditioningSpec(**(values | overrides))


def dmtp_config(
    *,
    drop_anchor: bool = False,
    conditioning: str = "residual_lowrank",
    residual_rank: int | None = 8,
    residual_eps: float | None = 1e-6,
    block_size: int = 8,
    **overrides,
):
    base = draft_config(**overrides)
    if conditioning not in ("residual_lowrank", "residual_lowrank_linear"):
        residual_rank = None
        residual_eps = None
    return dataclasses.replace(
        base,
        architecture="DFlash2DraftModel",
        spec_config=DFlash2Spec(
            block=AnchoredBlockSpec(block_size=block_size, shift_label=False),
            target_features=base.spec_config.target_features,
            mtp=MTPConditioningSpec(
                hidden_size=base.hidden_size,
                conditioning=conditioning,
                residual_rank=residual_rank,
                residual_eps=residual_eps,
                drop_anchor=drop_anchor,
            ),
            selector_rank=8,
            selector_top_k=4,
            output_multiplier=1.0,
            final_logit_softcapping=None,
        ),
    )


class MTPConditioningSpecTest(unittest.TestCase):
    def test_conditioning_modes_and_strict_fields(self):
        for mode in ("replace", "residual_fusion"):
            spec = MTPConditioningSpec(
                hidden_size=32,
                conditioning=mode,
                residual_rank=None,
                residual_eps=None,
                drop_anchor=True,
            )
            self.assertEqual(spec.conditioning, mode)
            with self.assertRaisesRegex(ValueError, "residual_rank"):
                MTPConditioningSpec(
                    hidden_size=32,
                    conditioning=mode,
                    residual_rank=8,
                    residual_eps=None,
                    drop_anchor=True,
                )
            with self.assertRaisesRegex(ValueError, "residual_eps"):
                MTPConditioningSpec(
                    hidden_size=32,
                    conditioning=mode,
                    residual_rank=None,
                    residual_eps=1e-6,
                    drop_anchor=True,
                )

        for mode in ("residual_lowrank", "residual_lowrank_linear"):
            spec = MTPConditioningSpec(
                hidden_size=32,
                conditioning=mode,
                residual_rank=8,
                residual_eps=1e-6,
                drop_anchor=False,
            )
            self.assertEqual(spec.conditioning, mode)
            with self.assertRaisesRegex(ValueError, "residual_rank"):
                MTPConditioningSpec(
                    hidden_size=32,
                    conditioning=mode,
                    residual_rank=None,
                    residual_eps=1e-6,
                    drop_anchor=False,
                )
            with self.assertRaisesRegex(ValueError, "residual_eps"):
                MTPConditioningSpec(
                    hidden_size=32,
                    conditioning=mode,
                    residual_rank=8,
                    residual_eps=None,
                    drop_anchor=False,
                )

    def test_four_families_dropped_and_dual_protocol_geometry(self):
        tf = draft_config().spec_config.target_features
        cases = [
            (
                "dflash_dropped",
                DFlashSpec(
                    block=AnchoredBlockSpec(block_size=7, shift_label=False),
                    target_features=tf,
                    mtp=mtp_spec(drop_anchor=True),
                ),
                dict(
                    input_offset=1,
                    label_offset=1,
                    context_end_offset=-1,
                    known_prefix_tokens=1,
                    t1_input_slot=0,
                    prediction_start=1,
                    prediction_positions=(1, 2, 3, 4, 5, 6),
                    candidate_positions=(1, 2, 3, 4, 5, 6),
                    min_anchor=1,
                    anchor_span=3,
                    verify_window=8,
                    step_offset=2,
                ),
            ),
            (
                "dflash2_dual",
                DFlash2Spec(
                    block=AnchoredBlockSpec(block_size=8, shift_label=False),
                    target_features=tf,
                    mtp=mtp_spec(drop_anchor=False),
                    selector_rank=8,
                    selector_top_k=4,
                    output_multiplier=1.0,
                    final_logit_softcapping=None,
                ),
                dict(
                    input_offset=0,
                    label_offset=0,
                    context_end_offset=0,
                    known_prefix_tokens=2,
                    t1_input_slot=1,
                    prediction_start=2,
                    prediction_positions=(2, 3, 4, 5, 6, 7),
                    candidate_positions=(2, 3, 4, 5, 6, 7),
                    min_anchor=1,
                    anchor_span=3,
                    verify_window=8,
                    step_offset=2,
                ),
            ),
            (
                "dspark_dropped",
                DSparkSpec(
                    block=DraftOnlyBlockSpec(block_size=5),
                    context_window=None,
                    target_features=tf,
                    mtp=mtp_spec(drop_anchor=True),
                    markov=MarkovHeadSpec(type="rnn", rank=8),
                    confidence=ConfidenceHeadSpec(
                        with_markov=True, input="post_norm", bias=True
                    ),
                ),
                dict(
                    input_offset=1,
                    label_offset=2,
                    context_end_offset=-1,
                    known_prefix_tokens=1,
                    t1_input_slot=0,
                    prediction_start=0,
                    prediction_positions=(0, 1, 2, 3, 4),
                    candidate_positions=(0, 1, 2, 3, 4),
                    min_anchor=1,
                    anchor_span=3,
                    verify_window=7,
                    step_offset=2,
                ),
            ),
            (
                "dspark_dual",
                DSparkSpec(
                    block=DraftOnlyBlockSpec(block_size=5),
                    context_window=None,
                    target_features=tf,
                    mtp=mtp_spec(drop_anchor=False),
                    markov=MarkovHeadSpec(type="rnn", rank=8),
                    confidence=ConfidenceHeadSpec(
                        with_markov=True, input="post_norm", bias=True
                    ),
                ),
                dict(
                    input_offset=0,
                    label_offset=1,
                    context_end_offset=0,
                    known_prefix_tokens=2,
                    t1_input_slot=1,
                    prediction_start=1,
                    prediction_positions=(1, 2, 3, 4),
                    candidate_positions=(1, 2, 3, 4),
                    min_anchor=1,
                    anchor_span=3,
                    verify_window=6,
                    step_offset=2,
                ),
            ),
            (
                "domino_unshift_dual",
                DominoSpec(
                    block=DominoBlockSpec(block_size=6, shift_label=False),
                    target_features=tf,
                    mtp=mtp_spec(drop_anchor=False),
                    gru=GRUHeadSpec(hidden_size=16, projection_size=8),
                    pure_draft_prefix_len=1,
                ),
                dict(
                    input_offset=0,
                    label_offset=0,
                    context_end_offset=0,
                    known_prefix_tokens=2,
                    t1_input_slot=1,
                    prediction_start=2,
                    prediction_positions=(2, 3, 4, 5),
                    candidate_positions=(2, 3, 4, 5),
                    min_anchor=1,
                    anchor_span=3,
                    verify_window=6,
                    step_offset=2,
                ),
            ),
            (
                "domino_shift_dual",
                DominoSpec(
                    block=DominoBlockSpec(block_size=6, shift_label=True),
                    target_features=tf,
                    mtp=mtp_spec(drop_anchor=False),
                    gru=GRUHeadSpec(hidden_size=16, projection_size=8),
                    pure_draft_prefix_len=1,
                ),
                dict(
                    input_offset=0,
                    label_offset=1,
                    context_end_offset=0,
                    known_prefix_tokens=2,
                    t1_input_slot=1,
                    prediction_start=1,
                    prediction_positions=(1, 2, 3, 4, 5),
                    candidate_positions=(1, 2, 3, 4),
                    min_anchor=1,
                    anchor_span=3,
                    verify_window=6,
                    step_offset=2,
                ),
            ),
        ]
        for label, spec, expected in cases:
            with self.subTest(case=label):
                protocol = spec.protocol
                self.assertIsInstance(protocol, MTPBlockProtocol)
                for attr, val in expected.items():
                    self.assertEqual(getattr(protocol, attr), val, attr)

        self.assertEqual(cases[4][1].suffix_start, 3)
        self.assertEqual(cases[5][1].suffix_start, 2)

    def test_immediate_post_init_rejects_too_small_block_size(self):
        tf = draft_config().spec_config.target_features
        with self.assertRaisesRegex(ValueError, "candidate slots"):
            DFlashSpec(
                block=AnchoredBlockSpec(block_size=2, shift_label=False),
                target_features=tf,
                mtp=mtp_spec(drop_anchor=False),
            )
        with self.assertRaisesRegex(ValueError, "candidate slots"):
            DominoSpec(
                block=DominoBlockSpec(block_size=2, shift_label=True),
                target_features=tf,
                mtp=mtp_spec(drop_anchor=False),
                gru=GRUHeadSpec(hidden_size=16, projection_size=8),
                pure_draft_prefix_len=0,
            )

    def test_codec_round_trip_and_yaml_default_vs_strict_decode(self):
        cfg = dmtp_config()
        payload = encode_config(cfg)
        self.assertEqual(decode_config(payload), cfg)

        base_payload = encode_config(draft_config())
        del base_payload["spec_config"]["mtp"]
        parsed = parse_draft(base_payload, target_config=None)
        self.assertIsNone(parsed.spec_config.mtp)
        with self.assertRaisesRegex(ValueError, "missing fields"):
            decode_config(base_payload)

    def test_validate_target_checks_mtp_hidden_size(self):
        cfg = dmtp_config()
        target = {"hidden_size": 32, "vocab_size": 64, "num_hidden_layers": 8}
        cfg.spec_config.validate_target(target)
        mismatch = dataclasses.replace(
            cfg.spec_config,
            mtp=mtp_spec(hidden_size=64),
        )
        with self.assertRaisesRegex(ValueError, "mtp.hidden_size"):
            mismatch.validate_target(target)

    def test_lowrank_linear_and_rmsnorm_conditioning_modes(self):
        for mode in ("residual_lowrank_linear", "residual_lowrank_linear_rmsnorm"):
            spec = mtp_spec(conditioning=mode, residual_rank=16, residual_eps=1e-6)
            base = dmtp_config()
            cfg = dataclasses.replace(
                base, spec_config=dataclasses.replace(base.spec_config, mtp=spec)
            )
            self.assertEqual(decode_config(encode_config(cfg)), cfg)
            with self.assertRaisesRegex(ValueError, "residual_rank"):
                mtp_spec(conditioning=mode, residual_rank=None, residual_eps=1e-6)
            with self.assertRaisesRegex(ValueError, "residual_eps"):
                mtp_spec(conditioning=mode, residual_rank=16, residual_eps=None)

    def test_anchored_block_shift_label_protocol_and_defaults(self):
        from specforge.config.draft.architecture.dspine import (
            AdjacentInjectionSpec,
            DSpineSpec,
        )
        from specforge.config.draft.codec import fill_absent_spec_defaults

        # Plain shifted AnchoredBlockSpec (sample_from_anchor): slots 0..7 predict T1..T8
        shifted = AnchoredBlockSpec(block_size=8, shift_label=True)
        self.assertEqual(shifted.label_offset, 1)
        self.assertEqual(shifted.prediction_start, 0)
        self.assertEqual(shifted.prediction_positions, tuple(range(8)))
        self.assertEqual(shifted.num_draft_tokens, 8)
        self.assertEqual(shifted.anchor_span, 2)

        # Dual-anchor DMTP with shift_label=True: [A, T1, MASK*6], slots 1..7 predict T2..T8
        base_dual = dmtp_config()
        dual_cfg = dataclasses.replace(
            base_dual,
            spec_config=dataclasses.replace(
                base_dual.spec_config,
                block=shifted,
            ),
        )
        dual = dual_cfg.spec_config.protocol
        self.assertEqual(dual.label_offset, 1)
        self.assertEqual(dual.prediction_start, 1)
        self.assertEqual(dual.prediction_positions, (1, 2, 3, 4, 5, 6, 7))
        self.assertEqual(dual.num_draft_tokens, 7)
        self.assertEqual(dual.anchor_span, 3)

        # Dropped-anchor DMTP with shift_label=True: [T1, MASK*6], slots 0..6 predict T2..T8
        dropped_cfg = dmtp_config(
            drop_anchor=True,
            block_size=7,
        )
        dropped_cfg = dataclasses.replace(
            dropped_cfg,
            spec_config=dataclasses.replace(
                dropped_cfg.spec_config,
                block=AnchoredBlockSpec(block_size=7, shift_label=True),
            ),
        )
        dropped = dropped_cfg.spec_config.protocol
        self.assertEqual(dropped.label_offset, 2)
        self.assertEqual(dropped.prediction_start, 0)
        self.assertEqual(dropped.prediction_positions, (0, 1, 2, 3, 4, 5, 6))
        self.assertEqual(dropped.num_draft_tokens, 7)
        self.assertEqual(dropped.anchor_span, 3)

        # Codec round-trip & backward-compatible absent default (False)
        self.assertEqual(decode_config(encode_config(dual_cfg)), dual_cfg)
        payload = encode_config(draft_config())
        del payload["spec_config"]["block"]["shift_label"]
        self.assertEqual(
            decode_config(
                fill_absent_spec_defaults(payload)
            ).spec_config.block.shift_label,
            False,
        )

        # DSpine explicitly rejects shift_label=True
        with self.assertRaisesRegex(ValueError, "shift_label=False"):
            DSpineSpec(
                block=AnchoredBlockSpec(block_size=4, shift_label=True),
                target_features=dual_cfg.spec_config.target_features,
                injection=AdjacentInjectionSpec(transfer_rank=4, message_size=4),
            )
