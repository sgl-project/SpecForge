"""P-EAGLE COD sampling and vocabulary-aware parallel distillation."""

from dataclasses import dataclass
from functools import partial
from itertools import accumulate

import torch

from specforge.algorithms.common.cod import (
    create_peagle_mask_mod,
    generate_cod_sample_indices,
)
from specforge.algorithms.metrics.rollout import depth_accuracy

from ..base import check_options
from ..diagnostics import measure_predictions
from ..inputs import gather, sequence_inputs, valid_tokens
from ..losses import TokenLoss
from ..predictions import PredictionBatch
from ..registry import TrainingRequirements, register_protocol
from ..varlen import packed_row


@register_protocol(
    "peagle",
    training=TrainingRequirements(
        capture_method="eagle3",
        supports_vocab_mapping=True,
        required_batch_size=1,
        attention_backends=frozenset({"eager", "sdpa", "flex_attention", "flex_flash"}),
        varlen_attention_backends=frozenset(
            {"eager", "sdpa", "flex_attention", "flex_flash"}
        ),
    ),
    requires=("teacher_logits",),
    architectures=("PEagleDraftModel",),
    inputs=("input_ids", "hidden_states", "target_last_hidden_states", "loss_mask"),
    provides=(
        "logits",
        "labels",
        "teacher_logits",
        "chain_positions",
        "acceptance_chain",
    ),
    trains=("backbone", "fusion", "embed_tokens", "lm_head", "mask_hidden"),
)
@dataclass
class PEagleObjective:
    num_depths: int = 8
    down_sample_ratio: float = 0.8
    down_sample_ratio_min: float = 0.2

    default_loss = TokenLoss(kind="soft_ce")

    def __post_init__(self):
        check_options(
            counts={"num_depths": self.num_depths},
            probabilities={
                "down_sample_ratio": self.down_sample_ratio,
                "down_sample_ratio_min": self.down_sample_ratio_min,
            },
        )

        if not 0 < self.down_sample_ratio_min <= self.down_sample_ratio:
            raise ValueError("sampling ratios must satisfy 0 < min <= ratio <= 1")

    def __call__(self, runtime, batch, **context):
        model, ids = runtime.draft_model, batch["input_ids"]
        if ids.shape[0] != 1:
            raise ValueError("P-EAGLE COD sampling requires batch size one")
        packed = packed_row(batch)
        valid = valid_tokens(batch)
        # The capture contract is unshifted; align once before COD expansion.
        shifted = torch.cat((ids[:, 1:], torch.zeros_like(ids[:, :1])), 1)
        supervised = torch.cat((valid[:, 1:], torch.zeros_like(valid[:, :1])), 1)
        lengths = batch.get("lengths", ids.new_tensor([ids.shape[1]]))
        # A shifted label must stay in the same packed document.
        ends = lengths.reshape(-1).to(device=ids.device).cumsum(0)
        supervised &= ~torch.isin(
            torch.arange(1, ids.shape[1] + 1, device=ids.device), ends
        )[None]
        sampling = (self.num_depths, self.down_sample_ratio, self.down_sample_ratio_min)
        if packed is None:
            anchors, depths = generate_cod_sample_indices(
                ids.shape[1], supervised, *sampling, lengths=lengths
            )
            units = None
        else:
            # Sample each packed sample as a micro-batch of its own, in order,
            # then lay the samples' COD sequences end to end.
            pieces = []
            for (start, end), documents in zip(
                packed.sample_bounds, packed.sample_documents
            ):
                # a sample's last input token would otherwise be the next one's
                shifted[:, end - 1] = 0
                sample_anchors, sample_depths = generate_cod_sample_indices(
                    end - start,
                    supervised[:, start:end],
                    *sampling,
                    lengths=documents,
                )
                pieces.append((sample_anchors + start, sample_depths))
            anchors = torch.cat([piece[0] for piece in pieces])
            depths = torch.cat([piece[1] for piece in pieces])
            units = [piece[0].numel() for piece in pieces]
        original = (anchors + depths)[None]
        feature_mask = (depths > 0)[None]
        sampled = shifted[:, anchors + depths]
        mask_mod = create_peagle_mask_mod(anchors, depths, lengths, ids.shape[1])
        rotary = None if packed is None else gather(batch["position_ids"], original)
        if runtime.attention_backend in ("flex_attention", "flex_flash"):
            # Flex derives the block-sparse mask from mask_mod; materializing
            # it would cost the squared COD length, and a packed row's is long.
            # The COD mask reads neither batch nor head: one mask for all heads.
            covered = torch.arange(ids.shape[1], device=ids.device) < ends[-1]
            layer_inputs = sequence_inputs(
                model.config.draft,
                original,
                mask_mod,
                rotary_positions=rotary,
                active_queries=covered[anchors][None],
            )
        else:
            index = torch.arange(anchors.numel(), device=ids.device)
            visible = mask_mod(0, 0, index[:, None], index[None])[None]
            layer_inputs = sequence_inputs(
                model.config.draft, original, visible, rotary_positions=rotary
            )
        output = model(
            sampled,
            gather(batch["hidden_states"], original),
            layer_inputs,
            feature_mask=feature_mask,
            output_logits=False,
        )
        model.vocabulary.require_ready()

        def compute(calc):
            calc.run()
            with torch.no_grad():
                prediction = calc.predicted.get("logits")
                if prediction is None:
                    prediction = calc.outputs()["logits"].argmax(-1)
                    calc.predicted["logits"] = prediction
                # teacher token outside the draft vocabulary: no loss, a miss
                supervised = calc.predictions.mask > 0
                in_vocab = calc.request.terms[0].mask > 0
                correct = (prediction == calc.labels) & in_vocab
                depth = calc.predictions.positions.flatten()
                counts = torch.zeros(self.num_depths, device=depth.device)
                hit = counts.index_add(0, depth, correct.flatten().float())
                total = counts.index_add(0, depth, supervised.flatten().float())
                for index in range(self.num_depths):
                    calc.ratios[f"acc_{index}"] = (hit[index], total[index])

        predictions = runtime.predictions(
            output.hidden_states,
            batch,
            original + 1,
            mask=gather(supervised, original),
            positions=depths[None],
            chain_ids=anchors.reshape(-1, 1),
            sequence_ids=torch.searchsorted(ends, anchors, right=True)[None],
            vocab_mask=model.vocabulary.t2d,
            vocab_columns=model.vocabulary.target_ids(),
            draft_to_target=model.vocabulary.d2t,
            compute=compute,
            requires=frozenset({"teacher_logits"}),
            default_loss=self.default_loss,
            prediction_index=0,
        )
        collect = context.get("collect_detailed_metrics", True)
        sets = (predictions,)
        if units is not None:
            bounds = [0, *accumulate(units)]
            sets = tuple(
                predictions.select(slice(start, end))
                for start, end in zip(bounds[:-1], bounds[1:])
            )
        return PredictionBatch(
            sets,
            reduction="sum_means",
            samples=len(sets),
            set_metrics=(
                partial(depth_counts_from_results, depths=self.num_depths)
                if collect and not runtime.weighting.is_chain
                else None
            ),
            diagnostics=(
                partial(depth_counts, runtime, predictions, self.num_depths, len(sets))
                if collect and runtime.weighting.is_chain
                else None
            ),
        )


def depth_counts_from_results(results, depths):
    """Reuse computed accuracy counts without another teacher/draft projection.

    Keep both count series as ratio-over-one values (or over ``samples`` for a
    packed row) so micro-batches and ranks average the per-sample counts
    identically to the deferred diagnostics.
    """
    denom = results[0].ratios["acc_0"][1].new_full((), float(len(results)))
    ratios = {}
    for depth in range(depths):
        correct = sum(result.ratios[f"acc_{depth}"][0] for result in results)
        supervised = sum(result.ratios[f"acc_{depth}"][1] for result in results)
        ratios[f"position_{depth}_acc_sum"] = (correct, denom)
        ratios[f"position_{depth}_acc_total"] = (supervised, denom)
    return ratios


def depth_counts(runtime, predictions, depths, samples=1):
    """Count correct and supervised positions per depth under the wrapper's names.

    The wrapper logged each count as a scalar, which accumulation and ranks
    average: a ratio over one keeps that, and the two series still divide to
    the depth's accuracy.
    """
    measured = measure_predictions(
        runtime, predictions, partial(depth_accuracy, depths=depths)
    )
    one = measured["supervised"].new_full((), float(samples))
    ratios = {}
    for depth in range(depths):
        ratios[f"position_{depth}_acc_sum"] = (measured["correct"][depth], one)
        ratios[f"position_{depth}_acc_total"] = (measured["supervised"][depth], one)
    return ratios, {}
