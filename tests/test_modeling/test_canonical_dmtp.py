"""Orthogonal MTP conditioning tests across DFlash, DFlash2, DSpark, and Domino."""

import unittest
from dataclasses import replace
from tempfile import TemporaryDirectory

import torch

from specforge.algorithms.objectives import build_objective_model
from specforge.algorithms.objectives.inputs import prepare_blocks
from specforge.config.draft.architecture import (
    DominoSpec,
    MTPConditioningSpec,
)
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
from tests.test_config.test_draft_dmtp_spec import dmtp_config
from tests.test_modeling.test_canonical_dflash2 import dflash2_config
from tests.test_modeling.test_canonical_domino import model_config as domino_config
from tests.test_modeling.test_canonical_dspark import model_config as dspark_config


def _mtp_spec(
    *,
    hidden_size: int = 48,
    drop_anchor: bool = True,
    conditioning: str = "replace",
) -> MTPConditioningSpec:
    if conditioning == "residual_lowrank":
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


def model_config(
    *,
    bound: bool = False,
    causal: bool = False,
    drop_anchor: bool = True,
    conditioning: str = "replace",
    mtp_hidden_size: int = 48,
):
    base = dmtp_config(
        block_size=4,
        drop_anchor=drop_anchor,
        conditioning=conditioning,
        residual_rank=8 if conditioning == "residual_lowrank" else None,
        residual_eps=1e-6 if conditioning == "residual_lowrank" else None,
    )
    return replace(
        base,
        spec_config=replace(
            base.spec_config,
            mtp=replace(base.spec_config.mtp, hidden_size=mtp_hidden_size),
        ),
        attention_configs={
            "full": replace(base.attention_configs["full"], is_causal=causal)
        },
        **({} if bound else {"target_bindings": (), "target_logit_transform": None}),
    )


def _training_batch(config, *, mtp_hidden_size=48, seq_len=12, device="cpu"):
    spec = config.spec_config
    context_width = spec.target_features.input_width()
    return dict(
        input_ids=torch.arange(seq_len, device=device)[None] % config.vocab_size,
        loss_mask=torch.tensor(
            [[0, 0] + [1] * (seq_len - 3) + [0]], device=device, dtype=torch.long
        ),
        hidden_states=torch.randn(
            1, seq_len, context_width, device=device, requires_grad=True
        ),
        target_last_hidden_states=torch.randn(
            1, seq_len, config.hidden_size, device=device, requires_grad=True
        ),
        mtp_hidden_states=torch.randn(
            1, seq_len, mtp_hidden_size, device=device, requires_grad=True
        ),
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


class CanonicalOrthogonalMTPTest(unittest.TestCase):
    def test_all_four_models_dropped_and_dual_forward_backward_and_round_trip(self):
        cases = [
            (
                "dflash",
                draft_config(target_bindings=(), target_logit_transform=None),
                DFlashDraftModel,
            ),
            ("dflash2", dflash2_config(), DFlash2DraftModel),
            ("dspark-vanilla", dspark_config(kind="vanilla"), DSparkDraftModel),
            ("dspark-gated", dspark_config(kind="gated"), DSparkDraftModel),
            ("dspark-rnn", dspark_config(kind="rnn"), DSparkDraftModel),
            ("domino-unshifted", domino_config(shifted=False), DominoDraftModel),
            ("domino-shifted", domino_config(shifted=True), DominoDraftModel),
        ]
        for label, base_cfg, model_cls in cases:
            for drop_anchor in (True, False):
                for conditioning in ("replace", "residual_lowrank", "residual_fusion"):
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

                        head = torch.nn.Linear(
                            cfg.hidden_size, cfg.vocab_size, bias=False
                        )
                        head.requires_grad_(False)
                        objective = build_objective_model(
                            model,
                            target_head=head if model_cls is DSparkDraftModel else None,
                        )
                        batch = _training_batch(cfg)
                        result = objective(batch, step=0, total_steps=10)
                        self.assertTrue(torch.isfinite(result.loss))
                        result.loss.backward()

                        grads = [
                            p.grad
                            for p in model.mtp_fusion.parameters()
                            if p.grad is not None
                        ]
                        self.assertTrue(len(grads) > 0)
                        for g in grads:
                            self.assertTrue(torch.isfinite(g).all())

                        # Save/load round-trip preserves non-zero mtp_fusion weights.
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

    def test_zero_linear_meta_materialization_and_step0_identity(self):
        for conditioning in ("residual_lowrank", "residual_fusion"):
            with self.subTest(conditioning=conditioning):
                torch.manual_seed(11)
                base_cfg = draft_config(target_bindings=(), target_logit_transform=None)
                mtp_cfg = _with_mtp(
                    base_cfg, drop_anchor=True, conditioning=conditioning
                )

                # Build on meta device, materialize with to_empty(), and run _initialize_weights
                # (the exact FSDP2 initialization sequence).
                meta_model = build_draft_model(mtp_cfg, device="meta")
                materialized = meta_model.to_empty(device="cpu")
                materialized.apply(materialized._initialize_weights)

                # Verify _ZeroLinear weights are identically zero after meta init.
                zero_mod = (
                    materialized.mtp_fusion.up
                    if conditioning == "residual_lowrank"
                    else materialized.mtp_fusion.fc
                )
                self.assertEqual(torch.count_nonzero(zero_mod.weight).item(), 0)

                # Step-0 identity: with zero-initialized _ZeroLinear, MTP model matches
                # non-MTP model with identical base weights.
                ref_model = build_draft_model(base_cfg)
                ref_state = ref_model.state_dict()
                mtp_state = materialized.state_dict()
                for k, v in ref_state.items():
                    mtp_state[k] = v.clone()
                materialized.load_state_dict(mtp_state)

                slots = base_cfg.spec_config.protocol.num_model_slots
                entries = _simple_entries(base_cfg, ctx_len=4, query_len=slots)
                ids = torch.randint(base_cfg.vocab_size, (1, slots))
                ctx = torch.randn(
                    1, 4, base_cfg.spec_config.target_features.input_width()
                )
                mtp_feat = torch.randn(1, 1, 48, requires_grad=True)

                out_ref = ref_model(ids, ctx, entries)
                out_mtp = materialized(ids, ctx, entries, mtp_features=mtp_feat)
                torch.testing.assert_close(out_mtp.logits, out_ref.logits)

                # Step-1 gradient flows into the zero-init linear so it leaves zero on step 1.
                out_mtp.logits.sum().backward()
                self.assertIsNotNone(zero_mod.weight.grad)
                self.assertGreater(
                    torch.count_nonzero(zero_mod.weight.grad).item(),
                    0,
                )

    def test_mtp_conditioning_xor_and_non_mtp_fast_path(self):
        base_cfg = draft_config(target_bindings=(), target_logit_transform=None)
        mtp_cfg = _with_mtp(base_cfg, drop_anchor=True, conditioning="replace")
        base_model = build_draft_model(base_cfg)
        mtp_model = build_draft_model(mtp_cfg)

        # Non-MTP fast path accepts non-whole-block sequence length (e.g., 5 with block_size=4).
        entries_5 = _simple_entries(base_cfg, ctx_len=4, query_len=5)
        ids_5 = torch.randint(base_cfg.vocab_size, (1, 5))
        ctx_5 = torch.randn(1, 4, base_cfg.spec_config.target_features.input_width())
        out = base_model(ids_5, ctx_5, entries_5)
        self.assertEqual(out.logits.shape[:2], (1, 5))

        # Passing mtp_features when mtp=None raises ValueError.
        with self.assertRaisesRegex(ValueError, "mtp_features"):
            base_model(ids_5, ctx_5, entries_5, mtp_features=torch.randn(1, 1, 48))

        # Omitting mtp_features when mtp is configured raises ValueError.
        entries_4 = _simple_entries(mtp_cfg, ctx_len=4, query_len=4)
        ids_4 = torch.randint(mtp_cfg.vocab_size, (1, 4))
        ctx_4 = torch.randn(1, 4, mtp_cfg.spec_config.target_features.input_width())
        with self.assertRaisesRegex(ValueError, "mtp_features"):
            mtp_model(ids_4, ctx_4, entries_4)

    def test_prepare_blocks_masks_inactive_mtp_features(self):
        cfg = model_config(drop_anchor=False)
        batch = _training_batch(cfg, seq_len=10)
        # Put NaN in an unsupervised position that will not be chosen as an anchor.
        mtp_h = batch["mtp_hidden_states"].detach().clone()
        mtp_h[:, 0, :] = float("nan")
        mtp_h.requires_grad_()
        batch["mtp_hidden_states"] = mtp_h
        blocks = prepare_blocks(cfg, batch, num_anchors=6)
        self.assertIsNotNone(blocks.mtp_features)
        self.assertTrue(torch.isfinite(blocks.mtp_features).all())
        self.assertEqual(
            torch.count_nonzero(blocks.mtp_features[~blocks.keep]).item(), 0
        )


if __name__ == "__main__":
    unittest.main()
