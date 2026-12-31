# DSpark

## Overview

In [speculative decoding](./speculative_decoding.md), block-parallel drafters
like [DFlash](https://arxiv.org/abs/2602.06036) generate a full block of
tokens in one pass instead of stepping token by token.
[DSpark](https://arxiv.org/abs/2607.05147) (*Confidence-Scheduled
Semi-Autoregressive Generation*) builds on this idea in `DSparkDraftModel`
with three additions:

- A **Markov head** (`spec_config.markov`) passes each predicted token into the
  next slot inside the block, without adding more transformer layers.
- A **confidence head** (`spec_config.confidence`) predicts how likely each
  slot is to be accepted, so serving can stop early when confidence drops.
- An optional **`context_window`** (`spec_config.context_window`) limits each
  block to a fixed number of context tokens before its anchor. This matches
  DeepSeek-V4.1's DSpark serving window.

## How it works?

![Official DSpark architecture and decoding cycle showing the parallel draft backbone, lightweight sequential head, confidence scoring, and hardware-aware prefix scheduling.](/diagrams/dspark-official-architecture.svg)

<p align="center"><em>Source: <a href="https://arxiv.org/html/2607.05147v1#S3.F1">DSpark: Confidence-Scheduled Semi-Autoregressive Generation, Figure 1</a>.</em></p>

Each DSpark block runs in three steps:

1. **Draft-only block attention.** Target hidden states from
   `spec_config.target_features.target_layer_ids` are projected into the draft
   width as context KV. Each block of `block_size` draft slots attends to its
   context prefix and bidirectionally within the block.
2. **Optional Markov head.** The frozen `lm_head` projects the backbone output
   to base logits. The Markov head adds a bias to those logits at each predicted
   slot. The `vanilla` variant uses only the previous token's embedding. The
   `gated` and `rnn` variants also use the slot's hidden state, and `rnn` carries
   recurrent state across slots within the block.
3. **Optional confidence head.** When `spec_config.confidence` is enabled,
   `AcceptRatePredictor` scores each predicted slot to estimate target
   acceptance. It can also take the Markov embedding as extra input.

### Configuration (`spec_config`)

These `spec_config` settings match the Qwen3-4B draft preset.

```yaml
spec_config:
  block:
    block_size: 7
  context_window: null          # optional int: last N context rows before each block anchor
  target_features:
    hidden_size: 2560
    mask_token_id: 151669
    target_layer_ids: [1, 9, 17, 25, 33]
  mtp: null                     # optional DMTP conditioning
  markov:
    type: vanilla               # vanilla | gated | rnn
    rank: 256
  confidence:
    with_markov: true
    input: post_norm            # post_norm | pre_norm (pre_norm projects in FP32)
    bias: true
```

| Field | Default / Type | Description |
| --- | --- | --- |
| `block.block_size` | required `int` | Number of draft slots in each block (`DraftOnlyBlockSpec`). |
| `context_window` | `null` (`int \| null`) | Block-anchored context window $W$. Every slot in a block anchored at $a$ attends only to context positions $[\max(0, a - W), a)$ plus its own block. Unlike per-token `attention_configs.*.sliding_window`, all slots in the block share the same $W$ context tokens. Keep `attention_configs.*.sliding_window: null` when using `context_window`. |
| `target_features` | required | Target `hidden_size`, `mask_token_id`, and `target_layer_ids` captured from the target model. |
| `mtp` | `null` | Optional external first-candidate conditioning. See [DMTP](./DMTP.md). |
| `markov` | required, nullable | Set `null` to disable the head. Otherwise specify `type` (`vanilla`, `gated`, or `rnn`) and a positive integer `rank`. |
| `confidence` | required, nullable | Set `null` to disable the predictor. Otherwise specify `with_markov` (must be `false` if `markov` is `null`). By default the predictor scores the output of `final_norm` (`input: post_norm`, `bias: true`). With `input: pre_norm`, it scores the input to `final_norm` using an FP32 projection. |

Other draft components stay independent of `spec_config`, including
`attention_configs` (`gqa`, `mha`, `mla`, `deepseek_v4`), `mlp_configs`
(`dense` or `moe`), and `residual_config` (`standard` or `mhc`).

## Training

DSpark uses the `dspark` objective with `window` reduction. Training needs
teacher logits from `target_last_hidden_states` and the frozen `lm_head`:

- **Token loss (`token`)**: defaults to joint CE and teacher L1 distillation
  (`kind: ce_l1`, `ce_weight: 0.1`, `l1_weight: 0.9`) over every predicted slot
  in the block.
- **Confidence loss (`confidence`)**: binary cross-entropy (`bce`) on
  `confidence_head` against the detached acceptance target
  $\mathrm{clamp}(1 - \mathrm{L1}/2, 0, 1)$. Set
  `training.loss.terms.confidence.coefficient: 0` when training without a
  confidence head.
- **MoE load balance (`moe_balance`)**: optional auxiliary loss for MoE DSpark
  drafts (`coefficient: 0.0` by default).

`training.objective_options` supports:

- `num_anchors` (default `512`): sampled block anchors per sequence.
- `loss_decay_gamma` (default `null`) enables exponential decay across slots.
  Use it only when `training.weighting` is unset.

DSpark supports `eager`, `sdpa`, `flex_attention`, and `usp` attention
backends. If you use `deepseek_v4` attention, choose `eager`, `flex_attention`,
or Ulysses `usp` (`sp_ring_size=1`).

### Dynamic packing for offline training

With one document per rank, a long record can leave other data-parallel
ranks waiting at synchronization points. To give each rank a similar amount
of context, set **`training.pack_max_tokens`** to a positive integer. Omit
it or set it to `null` to keep ordinary training.

Use [Prepare Hidden](../basic_usage/offline_capture.md) as usual. Keep one
document per `.ckpt` or `.ckpt.gz` file and point `data.hidden_states_path`
at the directory. For example, with captures for the Qwen3-4B offline recipe:

```bash
specforge train -c examples/configs/offline/colocated/qwen3-4b-dspark.yaml \
  training.pack_max_tokens=6144
```

The recipe already uses `batch_size: 1`. Leave `training.batching` at its
default. One micro-batch now contains **one packed row per rank**. This
option supports offline `local_colocated` text training with a dense DSpark
draft, GQA or MHA, no attention dropout, and `eager`, `sdpa` or
`flex_attention`. Evaluation keeps the original single-document batches.
Online capture, disaggregated training and sequence parallelism are outside
this mode.

#### What changes in a step

- The budget counts real context tokens after each record is truncated to
  `data.max_length` and right padding is removed. A record that is still too
  long or has no tokens is an error. The budget excludes draft blocks and
  attention workspace. Start small, especially with dense attention masks.
- Ranks share a deterministic shuffle using `training.seed` plus the epoch.
  Within a shuffled group, longer documents go to the least-loaded ranks
  first. Documents that do not fit carry over to the next round. Every rank
  gets a nonempty row. Fewer than one document per rank at the end of an
  epoch are dropped without duplication. Accumulation spans epochs, and
  only complete optimizer windows are retained at the end of the run.
- Context attention, rotary positions, teacher rows, predecessors and
  labels stay within a document. Rotary positions restart at zero.
  With fixed anchors, the row computes the same supervised predictions
  as the individual documents, up to floating-point rounding.
- **Sampling changes.** `training.objective_options.num_anchors` caps
  the entire row. Anchors are sampled uniformly without replacement from
  eligible positions. Longer supervised spans offer more candidates.
  Even a document with eligible anchors may receive none. Host draws use
  the existing per-document seeds and compete for the same shared budget.
- A document with no selected anchors contributes no loss weight. A row
  with no eligible anchors runs a masked block so every rank participates.
  A whole optimizer window with zero global weight fails before the update.
  Default DSpark loss pools the weighted slot sums and their denominators
  over ranks and accumulation steps. Overlapping predictions count
  separately. Chain weighting retains its per-document normalization.

For packed training, `perf/global_samples_per_second` counts document
visits and `perf/global_tokens_per_second` counts real context tokens.
`dspark/supervised_slots` counts valid prediction slots in the logged
optimizer update across all ranks. Set `training.log_interval=1` to count
every update. A raw loss-mask count cannot measure sampled supervision.
Compare held-out loss and acceptance at matched training budgets before
drawing conclusions about time to quality.

#### Planning and resume

All ranks must see the same immutable files in the same paths. At startup
they divide the length scan and rebuild the plan for all epochs. Plain
checkpoints use memory mapping. Gzip files require decompression during
the scan and again at training time.

Resume an optimizer-boundary checkpoint with `resume=/path/to/checkpoint`.
Keep the same run ID, files, token and anchor budgets, seed, sampling mode,
DP size, epoch count, accumulation and schedule. The checkpoint records
the plan fingerprint, epoch, completed DP rounds and global document cursor.
The fingerprint includes paths, sizes, modification times and lengths.
It does not hash every feature tensor. Packed and ordinary checkpoints
cannot resume each other. To interrupt a test early with `training.max_steps`,
set `training.total_steps` to the full schedule before the first update.

Run a tiny synthetic training and resume example from the repository root
without a capture server or model download:

```bash
python -m pytest -q tests/test_runtime/test_dspark_packed_training.py::TestPackedTraining::test_offline_training_and_resume
```

This example trains on nine documents with a 16-token budget, accumulates
two rounds per update and checks all five updates against an interrupted
run that resumes after update three.

## Inference and serving export

Export a DSpark checkpoint for SGLang with:

```bash
specforge export --checkpoint ./outputs/qwen3-4b-dspark-offline \
  --converter sglang --output-dir ./outputs/qwen3-4b-dspark-serving
```

`--converter sglang` targets SGLang's generic `DSparkDraftModel`. It checks
the draft config up front and rejects unsupported options instead of dropping
them:

- `spec_config.markov` must be set.
- `spec_config.mtp` must be `null`.
- `spec_config.context_window` must be `null`.
- If `spec_config.confidence` is set, it must use `input: post_norm` and
  `bias: true`.
- `norm_config.weight_offset` must be `0`, and `residual_config.type` must be
  `standard`.

Drafts with DeepSeek-V4/V4.1 options (`context_window`,
`confidence.input: pre_norm`, `confidence.bias: false`, or `mhc`) still work
with standalone export (without `--converter sglang`). See the
[export guide](/draft_export.md) for details.

## Using DSpark in SpecForge

Start from the checked-in presets and recipes:

- [Qwen3-4B preset](https://github.com/sgl-project/SpecForge/blob/main/specforge/config/draft/presets/qwen3-4b-dspark.yaml)
  and [offline recipe](https://github.com/sgl-project/SpecForge/blob/main/examples/configs/offline/colocated/qwen3-4b-dspark.yaml)
  / [online external recipe](https://github.com/sgl-project/SpecForge/blob/main/examples/configs/online/disaggregated/external/qwen3-4b-dspark.yaml)
- [Qwen3-8B MoE preset](https://github.com/sgl-project/SpecForge/blob/main/specforge/config/draft/presets/qwen3-8b-moe-dspark.yaml)
  and [managed-local recipe](https://github.com/sgl-project/SpecForge/blob/main/examples/configs/online/disaggregated/managed-local/qwen3-8b-moe-dspark.yaml)
- [DeepSeek-V4-Flash DSpark recipe](/recipes/deepseek-v4-flash-dspark-disaggregated)
  and [Kimi-K3 DSpark recipe](/recipes/kimi-k3-dspark-disaggregated)
- [DeepSeek-V4.1-Flash preset](https://github.com/sgl-project/SpecForge/blob/main/specforge/config/draft/presets/deepseek-v4.1-flash-dspark.yaml)
  and [disaggregated recipe](/recipes/deepseek-v4.1-flash-dspark-disaggregated)
  (uses `context_window`, `confidence.input: pre_norm`, `confidence.bias: false`,
  and `mhc`, starting from the official weights)

Launch training with:

```bash
specforge train --config examples/configs/offline/colocated/qwen3-4b-dspark.yaml
```

See the [training guide](../basic_usage/training.md) and
[recipe configuration reference](https://github.com/sgl-project/SpecForge/blob/main/examples/configs/README.md)
for run-level options.
