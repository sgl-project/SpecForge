"""EAGLE recurrent distillation with an explicit, differentiable rollout tree."""

from dataclasses import dataclass
from functools import partial

import torch

from specforge.algorithms.metrics.rollout import expected_acceptance

from ..base import check_options
from ..diagnostics import measure_predictions
from ..inputs import gather, sequence_inputs, valid_tokens
from ..losses import TokenLoss
from ..predictions import PredictionBatch
from ..registry import TrainingRequirements, register_protocol
from ..varlen import packed_row


@register_protocol(
    "eagle3",
    training=TrainingRequirements(
        capture_method="eagle3",
        supports_vocab_mapping=True,
        attention_backends=frozenset(
            {"eager", "sdpa", "flex_attention", "flex_flash", "fa", "usp"}
        ),
        varlen_attention_backends=frozenset(
            {"eager", "sdpa", "flex_attention", "flex_flash", "fa"}
        ),
        supports_sequence_parallel=True,
        supports_ring_sequence_parallel=True,
        # evaluation reports the expected acceptance of every depth
        evaluation_diagnostics=True,
    ),
    requires=("teacher_logits",),
    architectures=("Eagle3DraftModel",),
    inputs=("input_ids", "hidden_states", "target_last_hidden_states", "loss_mask"),
    provides=(
        "logits",
        "labels",
        "teacher_logits",
        "chain_positions",
        "acceptance_chain",
    ),
    trains=("backbone", "fusion", "embed_tokens", "lm_head"),
)
@dataclass
class Eagle3Objective:
    ttt_length: int = 7
    depth_decay: float = 0.8

    default_loss = TokenLoss(kind="soft_ce")
    default_weighting_options = ("depth_decay",)

    def __post_init__(self):
        check_options(
            counts={"ttt_length": self.ttt_length},
            probabilities={"depth_decay": self.depth_decay},
        )

    @property
    def default_weighting(self):
        return {"kind": "geometric", "factor": self.depth_decay}

    def __call__(self, runtime, batch, **context):
        collect = context.get("collect_detailed_metrics", True)
        inline = collect and not runtime.weighting.is_chain
        deferred = [] if collect and runtime.weighting.is_chain else None
        packed = packed_row(batch)
        samples = 1 if packed is None else packed.num_samples
        return PredictionBatch(
            self.rollout(runtime, batch, deferred, packed, collect_acceptance=inline),
            reduction="sum_means",
            samples=samples,
            set_metrics=partial(
                depth_metrics if inline else depth_losses,
                runtime,
                sets_per_depth=samples,
            ),
            diagnostics=(
                None
                if deferred is None
                else partial(
                    depth_acceptance, runtime, deferred, sets_per_depth=samples
                )
            ),
        )

    def rollout(
        self, runtime, batch, deferred=None, packed=None, *, collect_acceptance=False
    ):
        """Yield each depth's predictions as the rollout reaches it.

        A list passed as ``deferred`` receives one builder per prediction set:
        the diagnostics rebuild a depth from it, so no depth's gathered teacher
        outlives its loss.

        A ``packed`` row holds independent samples. Each depth then yields one
        set per sample, normalized by that sample's length exactly as an
        unpadded batch of one would be; no anchor attends to, or reads a
        rollout token from, another sample.
        """
        model, ids = runtime.draft_model, batch["input_ids"]
        valid = valid_tokens(batch)
        backend, groups = runtime.attention_backend, runtime.sequence_parallel
        parallel = backend == "usp"
        if packed is None:
            if "lengths" in batch and batch["lengths"].numel() > ids.shape[0]:
                raise ValueError("EAGLE requires unpacked sequences")
        elif packed.document_lengths.numel() != packed.num_samples:
            raise ValueError("EAGLE varlen packing requires one document per sample")
        elif parallel:
            raise ValueError("EAGLE varlen packing does not support USP")
        length = ids.shape[1] - (self.ttt_length if parallel else 0)
        if length < 1:
            raise ValueError("EAGLE requires at least one owned sequence position")
        # A rollout never reads or predicts past the end of its own sequence.
        limit = ids.shape[1] if packed is None else packed.document_ends[None]
        documents = None
        if packed is not None:
            from specforge.modeling.draft.models.eagle_rollout import RolloutDocuments

            documents = RolloutDocuments(
                ids=packed.document_ids[None],
                ends=packed.document_ends[None],
                lengths=packed.document_lengths,
                host_lengths=packed.document_host,
            )
        # Device scalars made once: a host scalar copied per prediction set
        # would synchronize the stream every time.
        depth_ids = torch.arange(self.ttt_length, device=ids.device)
        vocab_columns = model.vocabulary.target_ids()
        if packed is None:
            shard_denom = batch.get("shard_loss_denominator") if parallel else None
            # Manually sharded batches from earlier callers carry owned width only.
            padded_denom = (
                torch.tensor(float(ids.shape[0] * length), device=ids.device)
                if shard_denom is None
                else shard_denom
            )
            denominators = (padded_denom,)
        else:
            denominators = packed.sample_lengths.float()
        cached = (
            model.new_rollout(
                backend,
                ring_group=groups.ring_group if groups else None,
                ulysses_group=groups.ulysses_group if groups else None,
            )
            if backend in ("fa", "usp", "flex_attention", "flex_flash")
            else None
        )
        anchor = torch.arange(length, device=ids.device)
        initial = model.fusion(batch["hidden_states"][:, :length])
        hidden, prefix, positions = initial, None, []
        for depth in range(self.ttt_length):
            original = (anchor + depth + 1).expand(ids.shape[0], -1)
            tokens = gather(ids, original).masked_fill(original >= limit, 0)
            positions.append((anchor + depth).expand(ids.shape[0], -1))
            if cached is not None:
                padding = batch.get("attention_mask", torch.ones_like(ids))
                rope_positions = batch.get("position_ids", anchor[None])[..., :length]
                if documents is None:
                    hidden = cached.step(tokens, hidden, padding, rope_positions)
                else:
                    hidden = cached.step(
                        tokens, hidden, padding, rope_positions, documents=documents
                    )
            else:
                all_anchor = anchor.repeat(depth + 1)
                all_depth = torch.arange(
                    depth + 1, device=ids.device
                ).repeat_interleave(length)
                visibility = (
                    (all_depth[None] == 0) & (anchor[:, None] >= all_anchor[None])
                ) | (anchor[:, None] == all_anchor[None])
                if packed is not None:
                    document = packed.document_ids
                    visibility &= document[:, None] == document[all_anchor][None]
                padding = (
                    batch.get("attention_mask", torch.ones_like(ids, dtype=torch.bool))
                    .bool()
                    .repeat(1, depth + 1)
                )
                visibility = (
                    visibility[None] & padding[:, None, :] & padding[:, -length:, None]
                )
                output = model(
                    tokens,
                    None,
                    sequence_inputs(
                        model.config.draft,
                        positions[-1],
                        visibility,
                        key_positions=torch.cat(positions, 1),
                        rotary_positions=(
                            batch["position_ids"] + depth
                            if "position_ids" in batch
                            else None
                        ),
                    ),
                    recurrent_hidden=hidden,
                    kv_prefix=prefix,
                    output_logits=False,
                )
                hidden = output.hidden_states
                prefix = output.kv.prepend(prefix)
            model.vocabulary.require_ready()
            supervised = gather(valid, original) & (original < limit)
            common = dict(
                positions=depth_ids[depth],
                vocab_mask=model.vocabulary.t2d,
                vocab_columns=vocab_columns,
                draft_to_target=model.vocabulary.d2t,
                requires=frozenset({"teacher_logits"}),
                default_loss=self.default_loss,
                prediction_index=depth,
                chunk_metric=expected_acceptance if collect_acceptance else None,
                # every depth also counts toward the pooled ``acc``
                accuracy_name=f"acc_{depth}",
                reduce_statistics=groups.reduce_statistics if groups else None,
            )
            if packed is None:
                builds = [
                    partial(
                        runtime.predictions,
                        hidden,
                        batch,
                        original,
                        mask=supervised,
                        denominator=denominators[0],
                        **common,
                    )
                ]
            else:
                builds = [
                    partial(
                        runtime.predictions,
                        hidden[:, start:end],
                        batch,
                        original[:, start:end],
                        mask=supervised[:, start:end],
                        chain_ids=anchor[start:end, None],
                        sequence_ids=torch.full((1, 1), index, device=ids.device),
                        denominator=denominators[index],
                        **common,
                    )
                    for index, (start, end) in enumerate(packed.sample_bounds)
                ]
            for build in builds:
                if deferred is not None:
                    deferred.append(build)
                yield build()
            hidden = model.feedback_hidden(hidden)


def depth_losses(runtime, results, sets_per_depth=1):
    """Name what each depth's loss computed as the training wrappers did.

    ``ploss_<depth>`` is the depth's mean loss before its depth weight, which
    moves to the denominator here; a depth the weighting zeroes reports zero.
    The same ratios, and their weighted sum, carry the token loss's own name:
    ``kl_loss`` for soft cross entropy and ``lk_loss`` for an LK loss.

    A packed row has ``sets_per_depth`` consecutive sets per depth, one per
    sample; their statistics add as separate micro-batches' would.
    """
    kind = runtime.loss_configuration.terms["token"].loss.kind
    name = (
        "lk_loss"
        if kind.startswith("lk_")
        else "kl_loss" if kind == "soft_ce" else f"{kind}_loss"
    )
    ratios, total = {}, 0
    depth_sets = [
        results[start : start + sets_per_depth]
        for start in range(0, len(results), sets_per_depth)
    ]
    for depth, group in enumerate(depth_sets):
        numerator = sum(result.terms[0].numerator.detach() for result in group)
        denominator = sum(result.terms[0].denominator for result in group)
        weight = float(runtime.weighting(torch.ones(()), torch.tensor(depth)))
        pair = (numerator, denominator * weight)
        ratios[f"ploss_{depth}"] = ratios[f"{name}_{depth}"] = pair
        total = total + numerator
    ratios[name] = (total, sum(result.terms[0].denominator for result in depth_sets[0]))
    return ratios


def depth_metrics(runtime, results, sets_per_depth=1):
    """Report depth losses and acceptance after all chunks of each set merge."""
    ratios = depth_losses(runtime, results, sets_per_depth)
    statistics = (
        (
            result.partials["accepted"],
            result.partials["supervised"],
            result.terms[0].denominator,
        )
        for result in results
    )
    ratios.update(_acceptance_ratios(runtime, statistics, sets_per_depth))
    return ratios


def depth_acceptance(runtime, deferred, sets_per_depth=1):
    """Chain weighting bypasses set metrics, so measure these sets separately."""

    def statistics():
        for build in deferred:
            predictions = build()
            measured = measure_predictions(runtime, predictions, expected_acceptance)
            yield measured["accepted"], measured["supervised"], predictions.denominator

    return _acceptance_ratios(runtime, statistics(), sets_per_depth), {}


def _acceptance_ratios(runtime, statistics, sets_per_depth):
    """Combine shards before computing a rate, then weight each sample by length."""
    groups = runtime.sequence_parallel if runtime.attention_backend == "usp" else None
    ratios, accepted, tokens = {}, 0, 0
    for index, (accepted_sum, count, denominator) in enumerate(statistics):
        depth = index // sets_per_depth
        if groups is not None:
            accepted_sum, count, _ = groups.reduce_statistics(accepted_sum, count, None)
        rate = accepted_sum / count.clamp_min(1e-8)
        pair = (rate * denominator, denominator)
        for key in (f"acceptance_rate_{depth}", f"expected_acceptance_{depth}"):
            previous = ratios.get(key)
            ratios[key] = (
                pair
                if previous is None
                else (previous[0] + pair[0], previous[1] + pair[1])
            )
        accepted, tokens = accepted + pair[0], tokens + pair[1]
    ratios["acceptance_rate"] = ratios["expected_acceptance"] = (accepted, tokens)
    return ratios
