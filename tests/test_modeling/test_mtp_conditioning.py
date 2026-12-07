"""Model-level tests for orthogonal MTP conditioning across all 4 draft architectures."""

import unittest
from dataclasses import replace
from tempfile import TemporaryDirectory

import torch

from specforge.config.draft.architecture import DominoSpec, MTPConditioningSpec
from specforge.config.draft.architecture.domino import DominoBlockSpec
from specforge.modeling import build_draft_model
from specforge.modeling.draft.layers.attention.masks import AttentionLayout
from specforge.modeling.draft.layers.inputs import LayerInputs
from specforge.modeling.draft.models import (
    DFlash2DraftModel,
    DFlashDraftModel,
    DominoDraftModel,
    DSparkDraftModel,
)
from tests.test_config.draft_fixtures import draft_config
from tests.test_modeling.test_canonical_dflash2 import dflash2_config
from tests.test_modeling.test_canonical_domino import model_config as domino_config
from tests.test_modeling.test_canonical_dspark import model_config as dspark_config


def _mtp_spec(
    *,
    hidden_size: int = 48,
    drop_anchor: bool = True,
    conditioning: str = "replace",
) -> MTPConditioningSpec:
    if conditioning in ("residual_lowrank", "residual_lowrank_linear"):
        return MTPConditioningSpec(
            hidden_size=hidden_size,
            conditioning=conditioning,
            residual_rank=8,
            residual_eps=1e-6,
            drop_anchor=drop_anchor,
        )
    return MTPConditioningSpec(
        hidden_size=hidden_size,
        conditioning=conditioning,
        residual_rank=None,
        residual_eps=None,
        drop_anchor=drop_anchor,
    )


def _with_mtp(
    config,
    *,
    drop_anchor: bool,
    conditioning: str = "replace",
    hidden_size: int = 48,
):
    spec = config.spec_config
    block = spec.block
    if not drop_anchor and block.block_size < 3:
        block = replace(block, block_size=4)
    if isinstance(spec, DominoSpec):
        min_size = (
            3 + int(spec.block.shift_label)
            if not drop_anchor
            else 2 + int(spec.block.shift_label)
        )
        if block.block_size < min_size:
            block = DominoBlockSpec(
                block_size=max(4, min_size), shift_label=spec.block.shift_label
            )
    mtp = _mtp_spec(
        hidden_size=hidden_size,
        drop_anchor=drop_anchor,
        conditioning=conditioning,
    )
    return replace(config, spec_config=replace(spec, block=block, mtp=mtp))


def _simple_entries(config, *, ctx_len: int, query_len: int):
    ctx_pos = torch.arange(ctx_len)[None]
    q_pos = torch.arange(query_len)[None]
    k_pos = torch.cat((ctx_pos, q_pos), dim=1)
    layout = AttentionLayout(
        query_positions=q_pos,
        key_positions=k_pos,
        visibility=torch.ones(1, 1, query_len, ctx_len + query_len, dtype=torch.bool),
    )
    return [
        LayerInputs(attention_layout=layout, position_ids=k_pos)
        for _ in config.layer_types
    ]


class OrthogonalMTPModelTest(unittest.TestCase):
    def test_all_four_models_forward_backward_and_round_trip(self):
        cases = [
            (
                "dflash",
                draft_config(target_bindings=(), target_logit_transform=None),
                DFlashDraftModel,
            ),
            ("dflash2", dflash2_config(), DFlash2DraftModel),
            ("dspark-rnn", dspark_config(kind="rnn"), DSparkDraftModel),
            ("domino-unshifted", domino_config(shifted=False), DominoDraftModel),
            ("domino-shifted", domino_config(shifted=True), DominoDraftModel),
        ]
        for label, base_cfg, model_cls in cases:
            for drop_anchor in (True, False):
                for conditioning in (
                    "replace",
                    "residual_lowrank",
                    "residual_lowrank_linear",
                    "residual_fusion",
                ):
                    with self.subTest(
                        model=label,
                        drop_anchor=drop_anchor,
                        conditioning=conditioning,
                    ):
                        torch.manual_seed(0)
                        cfg = _with_mtp(
                            base_cfg,
                            drop_anchor=drop_anchor,
                            conditioning=conditioning,
                        )
                        model = build_draft_model(cfg)
                        self.assertIsInstance(model, model_cls)
                        self.assertIsNotNone(model.mtp_fusion)

                        slots = cfg.spec_config.protocol.num_model_slots
                        num_blocks = 2
                        q_len = num_blocks * slots
                        ctx_len = 6
                        input_ids = torch.arange(q_len)[None] % cfg.vocab_size
                        target_features = torch.randn(
                            1, ctx_len, cfg.spec_config.target_features.input_width()
                        )
                        mtp_features = torch.randn(1, num_blocks, 48)
                        entries = _simple_entries(cfg, ctx_len=ctx_len, query_len=q_len)
                        kwargs = {"mtp_features": mtp_features}
                        if model_cls in (DSparkDraftModel, DominoDraftModel):
                            kwargs["predecessor_ids"] = input_ids
                        out = model(input_ids, target_features, entries, **kwargs)
                        loss = out.logits.float().square().mean()
                        self.assertTrue(torch.isfinite(loss))
                        loss.backward()
                        grads = [
                            p.grad
                            for p in model.mtp_fusion.parameters()
                            if p.grad is not None
                        ]
                        self.assertTrue(len(grads) > 0)
                        for g in grads:
                            self.assertTrue(torch.isfinite(g).all())

                        with torch.no_grad():
                            for p in model.mtp_fusion.parameters():
                                p.fill_(0.125)
                        with TemporaryDirectory() as root:
                            model.save_pretrained(root)
                            restored = model_cls.from_pretrained(root)
                        self.assertEqual(restored.config, model.config)
                        for key, tensor in model.state_dict().items():
                            self.assertTrue(
                                torch.equal(restored.state_dict()[key], tensor),
                                key,
                            )

    def test_residual_lowrank_linear_omits_activation(self):
        torch.manual_seed(7)
        base_cfg = dflash2_config()
        linear_cfg = _with_mtp(
            base_cfg, drop_anchor=False, conditioning="residual_lowrank_linear"
        )
        silu_cfg = _with_mtp(
            base_cfg, drop_anchor=False, conditioning="residual_lowrank"
        )
        linear_model = build_draft_model(linear_cfg)
        silu_model = build_draft_model(silu_cfg)
        with torch.no_grad():
            linear_model.mtp_fusion.down.weight.normal_(std=0.2)
            linear_model.mtp_fusion.up.weight.normal_(std=0.2)
        silu_model.mtp_fusion.load_state_dict(linear_model.mtp_fusion.state_dict())

        embeddings = torch.randn(2, 3, base_cfg.hidden_size)
        features = torch.randn(2, 3, 48)
        out_linear = linear_model.mtp_fusion(embeddings, features)
        out_silu = silu_model.mtp_fusion(embeddings, features)

        h = features.float()
        normed = (h * torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + 1e-6)).to(
            features.dtype
        )
        expected_linear = embeddings + linear_model.mtp_fusion.up(
            linear_model.mtp_fusion.down(normed)
        )
        torch.testing.assert_close(out_linear, expected_linear, rtol=0, atol=0)
        self.assertFalse(torch.allclose(out_linear, out_silu))

    def test_zero_linear_meta_materialization_and_step0_identity(self):
        for conditioning in (
            "residual_lowrank",
            "residual_lowrank_linear",
            "residual_fusion",
        ):
            with self.subTest(conditioning=conditioning):
                torch.manual_seed(11)
                base_cfg = draft_config(target_bindings=(), target_logit_transform=None)
                mtp_cfg = _with_mtp(
                    base_cfg, drop_anchor=True, conditioning=conditioning
                )

                meta_model = build_draft_model(mtp_cfg, device="meta")
                materialized = meta_model.to_empty(device="cpu")
                materialized.apply(materialized._initialize_weights)

                zero_mod = (
                    materialized.mtp_fusion.up
                    if conditioning in ("residual_lowrank", "residual_lowrank_linear")
                    else materialized.mtp_fusion.fc
                )
                self.assertEqual(torch.count_nonzero(zero_mod.weight).item(), 0)

                ref_model = build_draft_model(base_cfg)
                mtp_state = materialized.state_dict()
                for key, val in ref_model.state_dict().items():
                    mtp_state[key] = val.clone()
                materialized.load_state_dict(mtp_state)

                slots = base_cfg.spec_config.protocol.num_model_slots
                input_ids = torch.arange(2 * slots)[None] % base_cfg.vocab_size
                target_features = torch.randn(
                    1, 6, base_cfg.spec_config.target_features.input_width()
                )
                entries = _simple_entries(base_cfg, ctx_len=6, query_len=2 * slots)
                with torch.no_grad():
                    ref_out = ref_model(input_ids, target_features, entries)
                    mtp_out = materialized(
                        input_ids,
                        target_features,
                        entries,
                        mtp_features=torch.randn(1, 2, 48),
                    )
                torch.testing.assert_close(
                    mtp_out.logits, ref_out.logits, rtol=0, atol=0
                )

    def test_mtp_features_presence_and_shape_validation(self):
        base_cfg = draft_config(target_bindings=(), target_logit_transform=None)
        mtp_cfg = _with_mtp(base_cfg, drop_anchor=True, conditioning="replace")
        plain = build_draft_model(base_cfg)
        conditioned = build_draft_model(mtp_cfg)
        slots = base_cfg.spec_config.protocol.num_model_slots
        input_ids = torch.arange(slots)[None] % base_cfg.vocab_size
        target_features = torch.randn(
            1, 4, base_cfg.spec_config.target_features.input_width()
        )
        entries = _simple_entries(base_cfg, ctx_len=4, query_len=slots)

        with self.assertRaisesRegex(ValueError, "without mtp conditioning"):
            plain(
                input_ids,
                target_features,
                entries,
                mtp_features=torch.randn(1, 1, 48),
            )
        with self.assertRaisesRegex(ValueError, "mtp_features is required"):
            conditioned(input_ids, target_features, entries)

        # Non-MTP fast path accepts non-whole-block lengths untouched; active MTP validates t1_slot.
        from specforge.modeling.draft.models.token_feature_fusion import (
            apply_mtp_conditioning,
        )

        odd_len = torch.randn(1, slots + 1, base_cfg.hidden_size)
        self.assertIs(
            apply_mtp_conditioning(odd_len, None, None, slots=slots, t1_slot=None),
            odd_len,
        )
        whole = torch.randn(1, slots, base_cfg.hidden_size)
        for bad_slot in (None, -1, slots, True):
            with self.assertRaisesRegex(ValueError, "t1_slot"):
                apply_mtp_conditioning(
                    whole,
                    conditioned.mtp_fusion,
                    torch.randn(1, 1, 48),
                    slots=slots,
                    t1_slot=bad_slot,
                )

    def test_lowrank_linear_and_rmsnorm_conditioner_math_and_identity(self):
        from specforge.modeling.draft.models.token_feature_fusion import (
            LowRankMTPResidualConditioner,
        )

        torch.manual_seed(3)
        emb = torch.randn(2, 3, 16)
        feat = torch.randn(2, 3, 24)

        for use_act, norm_weight in ((False, False), (False, True)):
            cond = LowRankMTPResidualConditioner(
                hidden_size=16,
                feature_size=24,
                rank=8,
                eps=1e-6,
                use_activation=use_act,
                norm_weight=norm_weight,
            )
            self.assertEqual(cond.norm.weight is not None, norm_weight)
            # Zero-initialized up starts at exact identity
            torch.testing.assert_close(cond(emb, feat), emb)

            with torch.no_grad():
                cond.up.weight.normal_(0.0, 0.1)
                if norm_weight:
                    cond.norm.weight.uniform_(0.5, 1.5)
            out = cond(emb, feat)
            h = feat.float()
            normed = (h * torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + 1e-6)).to(
                feat.dtype
            )
            if norm_weight:
                normed = cond.norm.weight * normed
            expected = emb + cond.up(cond.down(normed))
            torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
