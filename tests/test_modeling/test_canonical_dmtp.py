"""Orthogonal MTP conditioning tests across DFlash, DFlash2, DSpark, and Domino."""

import copy
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from specforge.algorithms.objectives import build_objective_model
from specforge.algorithms.objectives.inputs import host_anchor_inputs, prepare_blocks
from specforge.config.draft.architecture import DominoSpec, MTPConditioningSpec
from specforge.config.draft.architecture.domino import DominoBlockSpec
from specforge.loading import initialize_draft
from specforge.modeling import build_draft_model
from specforge.modeling.draft.layers.attention.masks import (
    AttentionLayout,
    ContextBlocks,
)
from specforge.modeling.draft.layers.inputs import LayerInputs
from specforge.modeling.draft.models import (
    DFlash2DraftModel,
    DFlashDraftModel,
    DominoDraftModel,
    DSparkDraftModel,
)
from specforge.runtime.contracts import TrainBatch
from specforge.training.contracts import StepContext
from specforge.training.program import program_spec
from specforge.training.runner import DataParallelRunner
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

    def test_t1_slot_isolation_and_block_independence(self):
        base_cfg = draft_config(target_bindings=(), target_logit_transform=None)
        for drop_anchor, expected_slot in ((True, 0), (False, 1)):
            with self.subTest(drop_anchor=drop_anchor):
                torch.manual_seed(3)
                cfg = _with_mtp(
                    base_cfg, drop_anchor=drop_anchor, conditioning="replace"
                )
                self.assertEqual(cfg.spec_config.protocol.t1_input_slot, expected_slot)
                model = build_draft_model(cfg)
                slots = cfg.spec_config.protocol.num_model_slots
                num_blocks = 2
                ctx_len = 5
                ids = torch.randint(cfg.vocab_size, (2, num_blocks * slots))
                ctx = torch.randn(
                    2, ctx_len, cfg.spec_config.target_features.input_width()
                )
                mtp = torch.randn(2, num_blocks, 48)
                anchors = torch.tensor([[2, 4], [3, 2]])
                q_pos = (
                    anchors[..., None]
                    + cfg.spec_config.protocol.input_offset
                    + torch.arange(slots)
                ).flatten(1)
                c_pos = torch.arange(ctx_len).expand(2, -1)
                k_pos = torch.cat((c_pos, q_pos), dim=1)
                layout = AttentionLayout(
                    query_positions=q_pos,
                    key_positions=k_pos,
                    context_blocks=ContextBlocks(
                        block_size=slots,
                        context_lengths=anchors,
                        context_valid=torch.ones(2, ctx_len, dtype=torch.bool),
                        active_blocks=torch.ones(2, num_blocks, dtype=torch.bool),
                    ),
                )
                entries = [
                    LayerInputs(attention_layout=layout, position_ids=k_pos)
                    for _ in cfg.layer_types
                ]
                captured = []
                hook = model.backbone.register_forward_pre_hook(
                    lambda _, values: captured.append(values[0].detach().clone())
                )
                try:
                    out = model(ids, ctx, entries, mtp_features=mtp)
                finally:
                    hook.remove()
                original = model.embed_tokens(ids).reshape(
                    2, num_blocks, slots, cfg.hidden_size
                )
                assembled = captured[0].reshape_as(original)
                fused = model.mtp_fusion(original[..., expected_slot, :], mtp)
                torch.testing.assert_close(
                    assembled[..., expected_slot, :], fused, rtol=0, atol=0
                )
                for s in range(slots):
                    if s != expected_slot:
                        torch.testing.assert_close(
                            assembled[..., s, :], original[..., s, :], rtol=0, atol=0
                        )
                # Perturbing block 0's MTP feature must leave block 1's logits untouched.
                changed = mtp.clone()
                changed[:, 0] += torch.randn_like(changed[:, 0])
                other = model(ids, ctx, entries, mtp_features=changed)
                torch.testing.assert_close(
                    other.logits[:, slots:], out.logits[:, slots:], rtol=0, atol=0
                )
                self.assertFalse(
                    torch.equal(other.logits[:, :slots], out.logits[:, :slots])
                )

    def test_dspark_dual_isolates_slot0_from_markov_and_confidence(self):
        for kind in ("vanilla", "gated", "rnn"):
            with self.subTest(markov=kind):
                torch.manual_seed(5)
                cfg = _with_mtp(
                    dspark_config(kind=kind),
                    drop_anchor=False,
                    conditioning="replace",
                )
                self.assertEqual(cfg.spec_config.protocol.prediction_start, 1)
                model = build_draft_model(cfg)
                slots = cfg.spec_config.protocol.num_model_slots
                hidden = torch.randn(2, 2 * slots, cfg.hidden_size)
                prev = torch.randint(cfg.vocab_size, (2, 2 * slots))

                out = model.project(hidden, predecessor_ids=prev)
                base_blocks = model.lm_head(hidden).reshape(2, 2, slots, cfg.vocab_size)
                logits_blocks = out["logits"].reshape_as(base_blocks)
                conf_blocks = out["confidence_scores"].reshape(2, 2, slots)

                # Slot 0 keeps raw base logits and zero confidence score.
                torch.testing.assert_close(
                    logits_blocks[..., 0, :], base_blocks[..., 0, :], rtol=0, atol=0
                )
                self.assertEqual(torch.count_nonzero(conf_blocks[..., 0]).item(), 0)

                # Slots 1..B-1 match running Markov + Confidence strictly on [1:].
                hidden_blocks = hidden.reshape(2, 2, slots, cfg.hidden_size)
                prev_blocks = prev.reshape(2, 2, slots)
                ref_logits = model.markov_head.apply_block_logits(
                    base_blocks[..., 1:, :],
                    token_ids=prev_blocks[..., 1:],
                    hidden_states=hidden_blocks[..., 1:, :],
                )
                torch.testing.assert_close(
                    logits_blocks[..., 1:, :], ref_logits, rtol=0, atol=0
                )
                ref_prev_emb = model.markov_head.get_prev_embeddings(
                    prev_blocks[..., 1:]
                ).to(hidden.dtype)
                ref_conf = model.confidence_head(
                    torch.cat((hidden_blocks[..., 1:, :], ref_prev_emb), dim=-1)
                ).float()
                torch.testing.assert_close(
                    conf_blocks[..., 1:], ref_conf, rtol=0, atol=0
                )

                # Corrupting slot 0 hidden/predecessor never contaminates slots 1..B-1.
                dirty_hidden = hidden_blocks.clone()
                dirty_hidden[..., 0, :] += 100.0
                dirty_prev = prev_blocks.clone()
                dirty_prev[..., 0] = (dirty_prev[..., 0] + 1) % cfg.vocab_size
                dirty_out = model.project(
                    dirty_hidden.flatten(1, 2), predecessor_ids=dirty_prev.flatten(1)
                )
                torch.testing.assert_close(
                    dirty_out["logits"].reshape_as(base_blocks)[..., 1:, :],
                    logits_blocks[..., 1:, :],
                    rtol=0,
                    atol=0,
                )
                torch.testing.assert_close(
                    dirty_out["confidence_scores"].reshape(2, 2, slots)[..., 1:],
                    conf_blocks[..., 1:],
                    rtol=0,
                    atol=0,
                )

    def test_domino_mtp_gru_prefix_and_suffix_start_alignment(self):
        for shifted in (False, True):
            for drop_anchor in (True, False):
                with self.subTest(shifted=shifted, drop_anchor=drop_anchor):
                    torch.manual_seed(7)
                    base = domino_config(shifted=shifted)
                    base = replace(
                        base,
                        spec_config=replace(
                            base.spec_config,
                            block=DominoBlockSpec(block_size=5, shift_label=shifted),
                            pure_draft_prefix_len=1,
                        ),
                    )
                    cfg = _with_mtp(
                        base, drop_anchor=drop_anchor, conditioning="replace"
                    )
                    spec = cfg.spec_config
                    start = spec.protocol.prediction_start
                    self.assertEqual(
                        spec.suffix_start, spec.pure_draft_prefix_len + start
                    )

                    model = build_draft_model(cfg)
                    slots = spec.protocol.num_model_slots
                    hidden = torch.randn(2, 2 * slots, cfg.hidden_size)
                    prev = torch.randint(cfg.vocab_size, (2, 2 * slots))
                    out = model.project(
                        hidden, predecessor_ids=prev, output_correction_logits=True
                    )

                    states = hidden.reshape(2, 2, slots, cfg.hidden_size)
                    base_blocks = model.lm_head(hidden).reshape(
                        2, 2, slots, cfg.vocab_size
                    )
                    prev_emb = model.embed_tokens(prev).reshape_as(states)
                    ref_corr = model.gru_head(
                        states[..., spec.suffix_start :, :],
                        prev_emb[..., start:, :],
                    )
                    torch.testing.assert_close(
                        out["correction_logits"], ref_corr, rtol=0, atol=0
                    )
                    logits_blocks = out["logits"].reshape_as(base_blocks)
                    torch.testing.assert_close(
                        logits_blocks[..., : spec.suffix_start, :],
                        base_blocks[..., : spec.suffix_start, :],
                        rtol=0,
                        atol=0,
                    )
                    torch.testing.assert_close(
                        logits_blocks[..., spec.suffix_start :, :],
                        base_blocks[..., spec.suffix_start :, :] + ref_corr,
                        rtol=0,
                        atol=0,
                    )
                    if start > 0:
                        dirty_prev = prev.reshape(2, 2, slots).clone()
                        dirty_prev[..., :start] = (
                            dirty_prev[..., :start] + 1
                        ) % cfg.vocab_size
                        dirty_out = model.project(
                            hidden,
                            predecessor_ids=dirty_prev.flatten(1),
                            output_correction_logits=True,
                        )
                        torch.testing.assert_close(
                            dirty_out["logits"], out["logits"], rtol=0, atol=0
                        )

    def test_warm_start_from_non_mtp_checkpoint_and_frozen_mtp_fusion(self):
        base_cfg = dflash2_config()
        non_mtp_model = build_draft_model(base_cfg)
        with self.assertRaisesRegex(ValueError, "unknown frozen parameter or module"):
            build_objective_model(non_mtp_model, frozen=("mtp_fusion",))

        with TemporaryDirectory() as root:
            base_ckpt = Path(root) / "non_mtp"
            non_mtp_model.save_pretrained(base_ckpt)

            for conditioning in ("residual_lowrank", "residual_fusion"):
                with self.subTest(conditioning=conditioning):
                    mtp_cfg = _with_mtp(
                        base_cfg, drop_anchor=False, conditioning=conditioning
                    )
                    probe = build_draft_model(mtp_cfg, device="meta")
                    mtp_keys = tuple(
                        k for k in probe.state_dict() if k.startswith("mtp_fusion.")
                    )
                    # Warm-start from non-MTP checkpoint: base weights copied, mtp_fusion starts at identity.
                    warm = initialize_draft(
                        mtp_cfg, weights_from=base_ckpt, allow_new=mtp_keys
                    )
                    for key, tensor in non_mtp_model.state_dict().items():
                        torch.testing.assert_close(
                            warm.state_dict()[key], tensor, rtol=0, atol=0
                        )
                    zero_mod = (
                        warm.mtp_fusion.up
                        if conditioning == "residual_lowrank"
                        else warm.mtp_fusion.fc
                    )
                    self.assertEqual(torch.count_nonzero(zero_mod.weight).item(), 0)

                    # Freezing mtp_fusion requires loaded mtp_fusion weights.
                    with self.assertRaisesRegex(
                        ValueError, "Frozen parameters require loaded weights"
                    ):
                        initialize_draft(
                            mtp_cfg,
                            weights_from=base_ckpt,
                            allow_new=mtp_keys,
                            require_loaded=("mtp_fusion",),
                        )

                    # Once saved with mtp_fusion, reloading with require_loaded & frozen works.
                    mtp_ckpt = Path(root) / f"mtp_{conditioning}"
                    with torch.no_grad():
                        zero_mod.weight.fill_(0.05)
                    warm.save_pretrained(mtp_ckpt)
                    reloaded = initialize_draft(
                        mtp_cfg,
                        weights_from=mtp_ckpt,
                        require_loaded=("mtp_fusion",),
                    )
                    torch.testing.assert_close(
                        reloaded.mtp_fusion.state_dict()[
                            (
                                "up.weight"
                                if conditioning == "residual_lowrank"
                                else "fc.weight"
                            )
                        ],
                        zero_mod.weight,
                        rtol=0,
                        atol=0,
                    )
                    frozen_obj = build_objective_model(reloaded, frozen=("mtp_fusion",))
                    self.assertTrue(
                        all(
                            not p.requires_grad
                            for p in frozen_obj.draft_model.mtp_fusion.parameters()
                        )
                    )

    def test_dspark_and_domino_mtp_chunked_loss_and_diagnostics_parity(self):
        cases = [
            (
                "dspark-dropped",
                _with_mtp(dspark_config(kind="rnn"), drop_anchor=True),
                True,
                "dspark/hard_label/t1_conditioned_walk_accepted_length",
                "t1_conditioned_tau_probabilistic",
            ),
            (
                "dspark-dual",
                _with_mtp(dspark_config(kind="rnn"), drop_anchor=False),
                True,
                "dspark/hard_label/t1_conditioned_walk_accepted_length",
                "t1_conditioned_tau_probabilistic",
            ),
            (
                "domino-unshifted-dual",
                _with_mtp(domino_config(shifted=False), drop_anchor=False),
                False,
                "domino/final/t1_conditioned_walk_accepted_length",
                "t1_conditioned_accept_len",
            ),
            (
                "domino-shifted-dual",
                _with_mtp(domino_config(shifted=True), drop_anchor=False),
                False,
                "domino/final/t1_conditioned_walk_accepted_length",
                "t1_conditioned_accept_len",
            ),
        ]
        for label, cfg, needs_head, walk_key, extra_key in cases:
            with self.subTest(case=label):
                torch.manual_seed(17)
                unchunked_model = build_draft_model(cfg)
                chunked_model = copy.deepcopy(unchunked_model)
                head = torch.nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
                head.requires_grad_(False)
                unchunked = build_objective_model(
                    unchunked_model,
                    options={"num_anchors": 4},
                    target_head=head if needs_head else None,
                    loss={"execution": {"chunk_size": 0}},
                )
                chunked = build_objective_model(
                    chunked_model,
                    options={"num_anchors": 4},
                    target_head=copy.deepcopy(head) if needs_head else None,
                    loss={"execution": {"chunk_size": 1}},
                )
                batch = _training_batch(cfg, seq_len=14)
                torch.manual_seed(19)
                r_un = unchunked(
                    batch, step=1, total_steps=10, collect_detailed_metrics=True
                )
                r_un.loss.backward()
                torch.manual_seed(19)
                r_ch = chunked(
                    batch, step=1, total_steps=10, collect_detailed_metrics=True
                )
                r_ch.loss.backward()

                torch.testing.assert_close(r_ch.loss, r_un.loss, rtol=1e-5, atol=1e-5)
                for (name, p_un), (_, p_ch) in zip(
                    unchunked_model.named_parameters(),
                    chunked_model.named_parameters(),
                ):
                    if p_un.requires_grad:
                        self.assertIsNotNone(p_un.grad, name)
                        torch.testing.assert_close(
                            p_ch.grad, p_un.grad, rtol=1e-4, atol=1e-5, msg=name
                        )
                self.assertIn(walk_key, r_ch.ratios)
                self.assertIn(extra_key, r_ch.ratios)
                walk_num, walk_den = r_ch.ratios[walk_key]
                self.assertGreaterEqual(walk_num.item() / walk_den.item(), 2.0)
                for key in (walk_key, extra_key):
                    torch.testing.assert_close(
                        r_ch.ratios[key][0], r_un.ratios[key][0], rtol=1e-5, atol=1e-5
                    )
                    torch.testing.assert_close(
                        r_ch.ratios[key][1], r_un.ratios[key][1], rtol=1e-5, atol=1e-5
                    )

    def test_program_spec_runner_missing_mtp_and_dpace_dpal_dual_isolation(self):
        # ProgramSpec & DataParallelRunner enforce mtp_hidden_states iff mtp is enabled.
        plain_model = build_draft_model(dflash2_config())
        plain_obj = build_objective_model(plain_model)
        self.assertNotIn("mtp_hidden_states", program_spec(plain_obj).inputs)

        dual_cfg = _with_mtp(dflash2_config(), drop_anchor=False)
        dual_model = build_draft_model(dual_cfg)
        dual_obj = build_objective_model(dual_model, options={"num_anchors": 3})
        spec = program_spec(dual_obj)
        self.assertIn("mtp_hidden_states", spec.inputs)

        runner = DataParallelRunner(dual_obj, None, spec)
        incomplete = _training_batch(dual_cfg)
        incomplete.pop("mtp_hidden_states")
        with self.assertRaisesRegex(
            ValueError, r"missing required features \['mtp_hidden_states'\]"
        ):
            runner._forward(
                TrainBatch(sample_ids=["s0"], strategy="dflash", tensors=incomplete),
                StepContext(),
            )

        # DPACE & DPAL weighting isolate negative chain_positions on leading known slots.
        for label, base_cfg in (
            ("dflash2-dual", dflash2_config()),
            ("dspark-dual", dspark_config(kind="rnn")),
            ("domino-dual", domino_config(shifted=False)),
        ):
            for weighting in ("dpace", "dpal"):
                with self.subTest(model=label, weighting=weighting):
                    torch.manual_seed(23)
                    cfg = _with_mtp(base_cfg, drop_anchor=False)
                    model = build_draft_model(cfg)
                    head = torch.nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
                    head.requires_grad_(False)
                    obj = build_objective_model(
                        model,
                        options={"num_anchors": 3},
                        target_head=head,
                        weighting={"kind": weighting},
                    )
                    batch = _training_batch(cfg, seq_len=12)
                    result = obj(
                        batch, step=1, total_steps=10, collect_detailed_metrics=True
                    )
                    self.assertTrue(torch.isfinite(result.loss))
                    result.loss.backward()
                    self.assertTrue(
                        all(
                            p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.mtp_fusion.parameters()
                        )
                    )

    def test_short_sequence_l3_boundary_yields_no_kept_anchors_without_oob(self):
        for drop_anchor in (True, False):
            cfg = model_config(drop_anchor=drop_anchor)
            protocol = cfg.spec_config.protocol
            context_width = cfg.spec_config.target_features.input_width()
            for seq_len in (2, 3):
                with self.subTest(drop_anchor=drop_anchor, seq_len=seq_len):
                    batch = {
                        "input_ids": torch.arange(seq_len, dtype=torch.long)[None],
                        "loss_mask": torch.ones((1, seq_len), dtype=torch.long),
                        "hidden_states": torch.randn(1, seq_len, context_width),
                        "mtp_hidden_states": torch.randn(1, seq_len, 48),
                    }
                    blocks = prepare_blocks(cfg, batch, num_anchors=4)
                    self.assertFalse(blocks.keep.any())
                    self.assertEqual(blocks.weights.sum().item(), 0.0)

                    host = host_anchor_inputs(
                        batch,
                        num_anchors=4,
                        seed=7,
                        sample_ids=["short"],
                        epoch=0,
                        min_anchor=protocol.min_anchor,
                        anchor_span=protocol.anchor_span,
                    )
                    self.assertFalse(host["anchor_keep"].any())
                    host_blocks = prepare_blocks(cfg, {**batch, **host}, num_anchors=4)
                    self.assertFalse(host_blocks.keep.any())
                    self.assertEqual(host_blocks.weights.sum().item(), 0.0)

            # L=4 with [0, 1, 1, 1] is the minimal sequence with one eligible anchor (a=1).
            with self.subTest(drop_anchor=drop_anchor, seq_len=4):
                batch_l4 = {
                    "input_ids": torch.arange(4, dtype=torch.long)[None],
                    "loss_mask": torch.tensor([[0, 1, 1, 1]], dtype=torch.long),
                    "hidden_states": torch.randn(1, 4, context_width),
                    "mtp_hidden_states": torch.randn(1, 4, 48),
                }
                host_l4 = host_anchor_inputs(
                    batch_l4,
                    num_anchors=4,
                    seed=7,
                    sample_ids=["min_valid"],
                    epoch=0,
                    min_anchor=protocol.min_anchor,
                    anchor_span=protocol.anchor_span,
                )
                self.assertEqual(host_l4["anchors"].tolist(), [[1]])
                self.assertEqual(host_l4["anchor_keep"].tolist(), [[True]])
                blocks_l4 = prepare_blocks(cfg, {**batch_l4, **host_l4}, num_anchors=4)
                self.assertTrue(blocks_l4.keep.all())
                self.assertGreater(blocks_l4.weights.sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
