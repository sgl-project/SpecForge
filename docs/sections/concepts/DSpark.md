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

DSpark uses the `dspark` objective with `microbatch` reduction. Training needs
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
