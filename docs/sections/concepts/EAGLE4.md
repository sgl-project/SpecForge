# EAGLE4

## Overview

In [speculative decoding](./speculative_decoding.md), a lightweight draft
proposes candidate tokens and the frozen target verifies them.
[EAGLE3](./EAGLE3.md) reduces drafting cost by restricting the draft head to a
pruned vocabulary (`draft_vocab_size < vocab_size`) mapped through `t2d`/`d2t`
tables. For large-vocabulary models, pruning drops tail tokens and introduces
extra mapping management between capture, training, and serving.

[EAGLE4](https://github.com/eagle-hq/eagle-4) keeps the same recurrent multi-layer feature-fusion backbone as
[EAGLE3](./EAGLE3.md), but trains over the **full target vocabulary** and uses
a two-stage **retrieve-and-rescore head** during inference. In SpecForge,
EAGLE4 stage 1 is expressed directly on the canonical `Eagle3DraftModel` and
`eagle3` objective by enabling full vocabulary, built-in forward KL
distillation, an optional `retrieval_head` export specification, and optional
fusion/feedback-norm variants.

## How it works?

One draft-and-verify cycle follows the same recurrent rollout as EAGLE3, with
a two-stage language-model head at inference:

1. **Fuse target features and tokens.** Target hidden states from selected
   layers are projected into the draft width and combined with token
   embeddings.
2. **Run the draft decoder.** Attention reads the valid prefix (and cached
   rollout depths) under causal and optional sliding-window masking, followed
   by the configured FFN component (`mlp_configs`).
3. **Retrieve and rescore candidates.** Instead of evaluating a dense
   full-vocabulary GEMM on every draft step, a low-rank retrieval head proposes
   `num_candidates` candidate tokens, and the dense `lm_head` rescores only
   those candidate rows for exact logits.
4. **Feed back and verify.** Draft hidden states feed the next rollout depth
   until the draft budget is reached, and the target verifies the proposal.

### Two-stage retrieve-and-rescore head

Let $W \in \mathbb{R}^{V \times H}$ denote the trained full-vocabulary dense
`lm_head`. During stage-1 serving export, SpecForge computes an FP32 truncated
SVD $W \approx U_r \Sigma_r V_r^{\top}$ of rank $r$:

$$
W_{\mathrm{down}} = V_r^{\top} \in \mathbb{R}^{r \times H}, \qquad
W_{\mathrm{up}} = U_r \Sigma_r \in \mathbb{R}^{V \times r}.
$$

At inference, the runtime projects the draft hidden state into $\mathbb{R}^{r}$
with $W_{\mathrm{down}}$, scores the vocabulary cheaply via $W_{\mathrm{up}}$
to retrieve the top-`num_candidates` token IDs, and gathers only those rows of
the preserved dense $W$ to compute exact rescoring logits. Stage-2 training
can further refine the low-rank retrieval factors while keeping $W$ and the
backbone frozen.

### Optional fusion and feedback-norm variants

EAGLE4 adds two optional architectural switches on `Eagle3Spec`:

- **Projected attention fusion (`attention_fusion: true`).** Standard EAGLE3
  concatenates normalized token embeddings and hidden states into a $2H$-wide
  attention input. With `attention_fusion: true`, a linear projection
  `eh_proj` ($2H \to H$) produces the **unnormalized** attention residual, and
  `pre_attention_layernorm` normalizes only the $H$-wide attention input:

  $$
  r_t = W_{eh}[\mathrm{Norm}(e_t); \mathrm{Norm}(h_t)], \qquad
  x_t = \mathrm{Norm}_{\mathrm{pre}}(r_t).
  $$

- **Decoupled feedback normalization (`post_mlp_norm: true`).** When
  `norm_output: false`, logit projection applies `final_norm` while the
  recurrent state passed to the next rollout depth can optionally pass through
  an independent `post_mlp_layernorm`. `norm_output: true` and
  `post_mlp_norm: true` are mutually exclusive.

Component choices such as FFN architecture (`dense` or canonical `moe`),
sliding-window attention, and disabled RoPE (`rope_type: none`) remain
orthogonal through standard canonical `mlp_configs`, `attention_configs`, and
`rope_parameters`.

## Training

Stage-1 training uses the canonical `eagle3` objective with full vocabulary
(`draft_vocab_size == vocab_size`) and built-in forward KL distillation
(`training.loss.terms.token.kind: kl`):

$$
\mathcal{L}_{\mathrm{KL}} = \sum_{v=1}^{V} p_{\mathrm{target}}(v)
\left(\log p_{\mathrm{target}}(v) - \log p_{\mathrm{draft}}(v)\right).
$$

Rollout depths use `ttt_length` and geometric `depth_decay` (default `0.8`),
identical to [EAGLE3 training](./EAGLE3.md#training). The dense `lm_head` is
trainable throughout stage 1, and `spec_config.retrieval_head` does not add
extra training parameters during stage 1. Because the vocabulary is full,
`DraftVocabulary` uses an identity mapping automatically and no external
`vocab_mapping_path` is required (including in disaggregated runs).

### Stage-2 candidate retrieval training

Stage 2 refines the low-rank retrieval factors while keeping the stage-1
drafter (backbone, auxiliary feature projection, token embeddings, and dense
`lm_head`) frozen. Only `efficient_lm_head_down_proj.weight` and
`efficient_lm_head.weight` are trainable.

Stage 2 uses a draft configuration with `spec_config.retrieval_head.learned:
true` (requiring `4 <= num_candidates < vocab_size`) and `training.objective:
eagle4_candidates`. Copy an EAGLE4 preset (such as `qwen3-4b-eagle4.yaml` or
`qwen3.8-27b-eagle4.yaml`), set `retrieval_head.learned: true`, and pass the
edited file as `draft`:

```yaml
draft: ./qwen3.8-27b-eagle4-stage2.yaml  # copy of qwen3.8-27b-eagle4.yaml with learned: true
initialization:
  weights_from:
    checkpoint: ./outputs/qwen3.8-27b-eagle4-offline
    allow_new: [efficient_lm_head, efficient_lm_head_down_proj]
training:
  objective: eagle4_candidates
  loss: {}
  objective_options:
    ttt_length: 7
```

All frozen tensors must load from the stage-1 checkpoint or declared target
bindings; scratch initialization and partial factor pairs are rejected. When
both retrieval factors are absent during warm start, `finalize_initialization`
initializes `efficient_lm_head_down_proj.weight` with $V_r^{\top}$ and
`efficient_lm_head.weight` with $U_r \Sigma_r$ from an FP32 truncated SVD of
the loaded dense `lm_head.weight`. When both factors are already present
(stage-2 continuation or `weights_from` a stage-2 checkpoint), their weights
are preserved verbatim.

The `eagle4_candidates` objective runs the frozen rollout under `torch.no_grad()`
and trains `eagle4_retrieval` cutoff loss against the frozen drafter's own dense
`lm_head` (so no target teacher head or `target_last_hidden_states` is required).
For candidate budget $C$ (read from `spec_config.retrieval_head.num_candidates`),
let $m = \min(32, \lfloor C / 4 \rfloor)$. Using the teacher's top-$m$ tokens
weighted by their full-vocabulary softmax probabilities $p_i$, and letting $c$
be the $(C - m + 1)$-th largest retrieval score among the remaining tokens:

$$
\mathcal{L}_{\mathrm{retrieval}} = \sum_{i=1}^{m} p_i \, \mathrm{softplus}(c - s_i) \, \mathbb{1}[s_i \le c].
$$

Depths have equal weight by default (`depth_decay: 1.0`), projection runs in
chunks of 128 positions unless `training.loss.execution.chunk_size` overrides
it, and diagnostics report `retrieval_top1_hit`, `retrieval_recall`, and
`retrieval_mass` (pooled and per depth).

## Inference and serving export

Declare the retrieval head under `spec_config.retrieval_head`:

```yaml
spec_config:
  retrieval_head:
    rank: 128
    num_candidates: 128
    learned: false
```

Export a canonical stage-1 checkpoint to SGLang with:

```bash
specforge export --checkpoint ./outputs/qwen3-4b-eagle4-offline \
  --converter sglang --output-dir ./outputs/qwen3-4b-eagle4-serving
```

When an `Eagle3DraftModel` enables any EAGLE4 serving feature
(`retrieval_head`, `attention_fusion`, `post_mlp_norm`, sliding-window
attention, or disabled RoPE), `--converter sglang` emits the
`LlamaForCausalLMEagle4` configuration and weight layout; ordinary EAGLE3
drafts continue exporting as `LlamaForCausalLMEagle3`. When `retrieval_head` is
configured with `learned: false` (stage 1), export
writes `efficient_lm_head.weight` ($U_r \Sigma_r$) and
`efficient_lm_head_down_proj.weight` ($V_r^{\top}$) in the dense head's dtype
via FP32 truncated SVD (running on GPU automatically when CUDA is available, or
CPU otherwise). When `learned: true` (stage 2), export preserves the learned
factors verbatim without recomputing SVD, while keeping `lm_head.weight`
unchanged for exact candidate rescoring. Plain standalone export (without
`--converter sglang`) preserves the
canonical training layout.

## Using EAGLE4 in SpecForge

Start from the checked-in presets and recipes:

- [Qwen3-4B preset](https://github.com/sgl-project/SpecForge/blob/main/specforge/config/draft/presets/qwen3-4b-eagle4.yaml)
  and [offline recipe](https://github.com/sgl-project/SpecForge/blob/main/examples/configs/offline/colocated/qwen3-4b-eagle4.yaml)
  / [online external recipe](https://github.com/sgl-project/SpecForge/blob/main/examples/configs/online/disaggregated/external/qwen3-4b-eagle4.yaml):
  `attention_fusion: true`, 512-token sliding window, disabled RoPE, and a
  rank-128 retrieval head.
- [Qwen3.8-27B preset](https://github.com/sgl-project/SpecForge/blob/main/specforge/config/draft/presets/qwen3.8-27b-eagle4.yaml)
  and [offline recipe](https://github.com/sgl-project/SpecForge/blob/main/examples/configs/offline/colocated/qwen3.8-27b-eagle4.yaml):
  dense MLP, RoPE, 4,096-token sliding window, and a rank-128 retrieval head.

Run stage-1 and stage-2 training with the shared entry point:

```bash
# Stage 1 (dense full-vocabulary draft)
specforge train --config examples/configs/offline/colocated/qwen3-4b-eagle4.yaml
specforge train --config examples/configs/offline/colocated/qwen3.8-27b-eagle4.yaml

# Stage 2 (optional candidate retrieval refinement, reusing the stage-1 recipe)
sed 's/learned: false/learned: true/' \
  specforge/config/draft/presets/qwen3-4b-eagle4.yaml > ./qwen3-4b-eagle4-stage2.yaml
specforge train --config examples/configs/offline/colocated/qwen3-4b-eagle4.yaml \
  draft=./qwen3-4b-eagle4-stage2.yaml \
  training.objective=eagle4_candidates \
  training.loss='{}' \
  initialization='{weights_from: {checkpoint: ./outputs/qwen3-4b-eagle4-offline, allow_new: [efficient_lm_head, efficient_lm_head_down_proj]}}' \
  run_id=qwen3-4b-eagle4-candidates \
  output_dir=./outputs/qwen3-4b-eagle4-candidates
```

The [training guide](../basic_usage/training.md) covers configuration,
parallelism, and metrics. The [export guide](/draft_export.md) documents
standalone and serving export modes.
