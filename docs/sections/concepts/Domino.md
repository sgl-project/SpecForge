# Domino

## Overview

In [speculative decoding](./speculative_decoding.md), pure block-parallel
drafters like [DFlash](https://arxiv.org/abs/2602.06036) predict all slots in
a block from one parallel pass. Because later slots do not see earlier draft
tokens, acceptance drops further into the block.

[Domino](https://arxiv.org/abs/2605.29707) (`DominoDraftModel`) keeps the
parallel backbone and adds a small **GRU correction head** (`gru_head`). The
GRU reads predecessor token embeddings across the block and corrects the
logits only for the suffix.

## How it works?

![Official Domino architecture showing the parallel draft backbone decoupled from the lightweight sequential refinement head over the block suffix.](/diagrams/domino-official-architecture.png)

<p align="center"><em>Source: <a href="https://arxiv.org/html/2605.29707v1">Domino: Decoupling Causal Modeling from Autoregressive Drafting in Speculative Decoding</a>.</em></p>

Each Domino block runs in two steps:

1. **Parallel block backbone.** Target hidden states from
   `spec_config.target_features.target_layer_ids` provide context KV. The draft
   backbone runs one parallel pass over `block_size` slots (attending to the
   valid prefix and bidirectionally within the block) to produce backbone
   hidden states and `base_logits`.
2. **GRU correction.** Starting at `prediction_start`, the GRU reads each
   predicted slot's predecessor embedding. The first `pure_draft_prefix_len`
   slots build recurrent state and keep their base logits. From
   `suffix_start = prediction_start + pure_draft_prefix_len` onward, the head
   concatenates each GRU state with the corresponding backbone state and
   projects the result to a correction that it adds to `base_logits`.

### Configuration (`spec_config`)

These `spec_config` settings match the Qwen3-8B draft preset.

```yaml
spec_config:
  block:
    block_size: 16
    shift_label: true
  target_features:
    hidden_size: 4096
    mask_token_id: 151669
    target_layer_ids: [1, 9, 17, 25, 33]
  mtp: null                     # optional DMTP conditioning
  gru:
    hidden_size: 1024
    projection_size: 256
  pure_draft_prefix_len: 1
```

The slot counts and offsets below assume `mtp: null`. In this example, the GRU
reads 16 embeddings and corrects slots 1–15. Training supervises all 16 slots,
and serving uses slots 0–14 as draft candidates. With dual-anchor [DMTP](./DMTP.md),
the first prediction moves to slot 1 and the draft supplies 14 candidates in
addition to the external first token.

| Field | Default / Type | Description |
| --- | --- | --- |
| `block.block_size` | required `int` (`>= 2`) | Total slots per block (`num_draft_tokens = block_size - 1`). |
| `block.shift_label` | required `bool` | Controls label alignment (`label_offset = int(shift_label)`). When `true`, prediction starts at slot `0` and supervises all `block_size` slots. When `false`, prediction starts at slot `1`. |
| `target_features` | required | Target `hidden_size`, `mask_token_id`, and `target_layer_ids` captured from the target model. |
| `mtp` | `null` | Optional external first-candidate conditioning. See [DMTP](./DMTP.md). |
| `gru.hidden_size` | required positive `int` | Hidden width of the GRU cell. |
| `gru.projection_size` | required positive `int` | Intermediate width of the projection from the concatenated backbone and GRU states to the vocabulary correction. |
| `pure_draft_prefix_len` | required non-negative `int` | Number of leading predicted slots kept on the raw backbone output before the GRU suffix starts. Must leave at least one slot for the GRU suffix. |

## Training

Domino uses the `domino` objective. It combines cross-entropy on `base_logits`
(`base`) and on the GRU-corrected `logits` (`final`):

$$
\mathcal{L} = \lambda_{\mathrm{base}}(t)\,\mathcal{L}_{\mathrm{base}}
+ \left(1 - \lambda_{\mathrm{base}}(t)\right)\mathcal{L}_{\mathrm{final}}
$$

$\lambda_{\mathrm{base}}(t)$ decays linearly from `lambda_base_start`
(default `1.0`) to `0` over the first `lambda_base_decay_ratio * total_steps`
steps (default `0.5`). This warms up the parallel backbone first, then shifts
full supervision to the GRU-corrected output.

`training.objective_options` supports:

- `num_anchors` (default `512`): sampled block anchors per sequence.
- `loss_decay_gamma` (default `null`) enables exponential decay across slots.
  Use it only when `training.weighting` is unset. The Qwen3-8B offline recipe
  already sets exponential weighting, so adjust `training.weighting.gamma` there.
- `lambda_base_start` (default `1.0`): initial weight on `base_logits` loss.
- `lambda_base_decay_ratio` (default `0.5`): fraction of `total_steps` over
  which `lambda_base` decays to `0`.

Domino supports `eager`, `sdpa`, `flex_attention`, and `usp` attention
backends. On CUDA, ROCm, or Ascend NPU, Domino uses its specialized fused CE
kernel when `training.loss.fused` is unset or `true`.

## Inference and serving export

Export a Domino checkpoint for SGLang with:

```bash
specforge export --checkpoint ./outputs/qwen3-8b-domino-offline \
  --converter sglang --output-dir ./outputs/qwen3-8b-domino-serving
```

`--converter sglang` writes a `DFlashDraftModel` with `projector_type="domino"`.
It also writes `shift_label`, `pure_draft_prefix_len`, `gru_hidden_dim`, and
`emb_dim` into `dflash_config`. The SGLang converter requires `spec_config.mtp`
to be `null` and rejects `MuPLogitTransformSpec` and `mhc` residuals.
Standalone export preserves the full canonical layout.
See the [export guide](/draft_export.md) for details.

## Using Domino in SpecForge

Start from the checked-in presets and recipes:

- [Qwen3-8B preset](https://github.com/sgl-project/SpecForge/blob/main/specforge/config/draft/presets/qwen3-8b-domino.yaml)
  and [offline recipe](https://github.com/sgl-project/SpecForge/blob/main/examples/configs/offline/colocated/qwen3-8b-domino.yaml)
  / [online external recipe](https://github.com/sgl-project/SpecForge/blob/main/examples/configs/online/disaggregated/external/qwen3-8b-domino.yaml)
- [Qwen3.6-27B full-attention preset](https://github.com/sgl-project/SpecForge/blob/main/specforge/config/draft/presets/qwen3.6-27b-domino-full-attention.yaml)
  and [online external recipe](https://github.com/sgl-project/SpecForge/blob/main/examples/configs/online/disaggregated/external/qwen3.6-27b-domino.yaml)
- [Qwen3.5-4B NPU recipe](https://github.com/sgl-project/SpecForge/blob/main/examples/configs/online/disaggregated/external/qwen3.5-4b-domino-npu.yaml)

Launch training with:

```bash
specforge train --config examples/configs/offline/colocated/qwen3-8b-domino.yaml
```

See [Domino Disaggregated Performance](../benchmarks/domino-disaggregated-performance.md)
for throughput results. See the [training guide](../basic_usage/training.md)
and [recipe configuration reference](https://github.com/sgl-project/SpecForge/blob/main/examples/configs/README.md)
for run-level options.
