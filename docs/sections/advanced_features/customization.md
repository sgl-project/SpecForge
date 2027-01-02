# Customize a training run

Customization starts from a typed YAML config. Pick the closest checked-in
file under
[`examples/configs`](https://github.com/sgl-project/SpecForge/tree/main/examples/configs),
change model and data paths, and keep the same training entry point:

```bash
specforge train --config ./my-run.yaml
```

For one-off changes, use dotted overrides rather than adding another launcher:

```bash
specforge train \
  --config examples/configs/online/disaggregated/external/qwen3-8b-eagle3.yaml \
  model.target_model_path=/models/my-target \
  data.train_data_path=/datasets/my-training-data.jsonl \
  training.learning_rate=5e-5
```

The config is strict: unknown fields, invalid strategy/topology combinations,
and unsupported attention backends are errors. See
[`specforge/config/schema.py`](https://github.com/sgl-project/SpecForge/blob/main/specforge/config/schema.py) and the
[training guide](../basic_usage/training.md) for the accepted fields.

## Chat templates

Register a text chat template in `TEMPLATE_REGISTRY` in
`specforge/data/template.py`, then reference its name with
`data.chat_template`:

```python
TEMPLATE_REGISTRY.register(
    name="your-template-name",
    template=ChatTemplate(
        assistant_header="...",
        user_header="...",
        system_prompt="...",
        end_of_turn_token="...",
    ),
)
```

```yaml
data:
  train_data_path: /datasets/my-training-data.jsonl
  chat_template: your-template-name
  max_length: 4096
```

The server capture runtime accepts text input only. VLM training, including
`qwen2_5_vl`, is not supported. Attention backends are a closed,
strategy-specific set:

| Strategy | Accepted `training.attention_backend` values |
| --- | --- |
| EAGLE3 | `sdpa`, `flex_attention`, `fa`, offline `usp` |
| P-EAGLE | `flex_attention` |
| DFlash, DFlash2, Domino, DSpark | `eager`, `sdpa`, `flex_attention` |

## Target models

For a Hugging Face-compatible target, normally only these model fields need to
change:

```yaml
model:
  target_model_path: organization/model-name
  target_backend: sglang
  trust_remote_code: false
  embedding_key: model.embed_tokens.weight
  lm_head_key: lm_head.weight
```

Every online run uses `model.target_backend: sglang`, or `sglang_omni` for speech
recognition targets. Add target-model support to the capture server instead of
adding an HF/custom target loader to the trainer. Target TP/EP and model-specific
inference stay on that server; the SpecForge consumer receives only the
algorithm's versioned feature schema.
Offline feature training performs no target inference.

EAGLE3 offline sequence parallelism is selected with
`training.attention_backend: usp` plus `training.sp_ulysses_size` and
`training.sp_ring_size`. Evaluation, compact-teacher projection, and experiment
tracking are also config features rather than custom launchers; see the
[training guide](../basic_usage/training.md) for their validated combinations.

## Draft components and architectures

Copy a YAML file from `specforge/config/draft/presets/` and pass its path as
`draft` in the run config. Named `attention_configs` select GQA, MHA, MLA or
DeepSeek-V4's attention;
`mlp_configs` define FFNs; `layer_configs` composes these nodes and `layer_types`
selects one named layer per position. Attention direction and sliding windows are
explicit on each attention node. Changing components does not require a new
training launcher.

`type: deepseek_v4` is the attention of DeepSeek-V4 and V4.1: low-rank queries
(`q_lora_rank`), one key/value head shared by every query head, a learned sink per
head inside the softmax, RoPE on the trailing `qk_rope_head_dim` of each head, and an
output projection in `o_groups` groups of rank `o_lora_rank`.

```yaml
attention_configs:
  deepseek_v4:
    type: deepseek_v4
    rope_parameters: null
    num_attention_heads: 64
    head_dim: 512
    qk_rope_head_dim: 64
    q_lora_rank: 1280
    o_groups: 8
    o_lora_rank: 1024
    q_head_norm: false    # true: DeepSeek-V4's per-head query norm; false: DeepSeek-V4.1
    is_causal: false
    sliding_window: null
    attention_dropout: 0.0
```

The sink needs a differentiable attention log-sum-exp, so this node trains on
`eager`, `flex_attention`, or Ulysses `usp` (`sp_ring_size=1` with an LSE-capable
local backend), and refuses `sdpa` and `fa`.

Architecture-specific `spec_config` fields are documented in their concept
guides: [EAGLE3](../concepts/EAGLE3.md), [EAGLE4](../concepts/EAGLE4.md),
[DFlash2](../concepts/DFlash2.md), [DSpark](../concepts/DSpark.md),
[Domino](../concepts/Domino.md), and [DMTP](../concepts/DMTP.md).

`residual_config` sets the residual layout of the whole model. `standard` is one
stream. `mhc` is DeepSeek's manifold-constrained hyper-connections: every sublayer
reads `num_streams` parallel streams as one weighted sum, then writes its update back
while a Sinkhorn-normalized matrix mixes the streams.

```yaml
residual_config:
  type: mhc
  num_streams: 4
  sinkhorn_iters: 20
  eps: 1.0e-06          # read floor and Sinkhorn epsilon
  rms_eps: 1.0e-06      # epsilon of the mix input's RMS
  pre_from_prev: true   # true: DeepSeek-V4.1; false: DeepSeek-V4
```

With `pre_from_prev: true` each sublayer reads with the mix the previous sublayer
computed and the last mix collapses the streams; with `false` it reads with the mix of
its own input and a learned head collapses them. DFlash, DFlash2, DSpark and Domino
accept `mhc`; DSpine, EAGLE3, P-EAGLE and MTP need a single stream and reject it
during validation. The coefficient parameters are stored in the draft dtype and
computed in FP32.

Attention and FFN still run on one stream, so `mhc` adds few parameters, but carrying
the streams costs about 1.6x the step time and 1.3x to 1.5x the peak memory of
`standard` (measured on the DeepSeek-V4-Flash DSpark preset: one 8192-token sequence,
BF16, flex attention with Liger kernels, one B200).
The SGLang converter targets SGLang's generic draft models, which have no
hyper-connections, so `specforge export --converter sglang` refuses an `mhc` draft; the
standalone export works.

The canonical codec parses complete configurations into frozen nodes before model
construction. Architecture schemas register in `config.draft`; model classes use
`register_draft_model` in `modeling.draft.models`. Component schemas and builders
register separately. `build_draft_model` dispatches on the single `architectures`
entry and constructs the declared components without reading files.

An objective registers independently in `algorithms.objectives`: it declares the
architectures, inputs, outputs and trainable modules it supports. The model owns
learned execution, fusion and heads; the objective owns supervision and loss.
`training.objective_options` contains training-only settings. See
[draft training](/draft_training.md) for loading and optimization options.

Export uses `specforge export --converter sglang`. The converter checks the complete
structure against supported serving implementations and rejects incompatible
component combinations.

## Fused token losses

Import losses from `specforge.losses.fused`. Unprefixed functions are eager.

| API pair (eager / fused) | Label input | Per-token objective |
| --- | --- | --- |
| `tv_loss` / `fused_tv_loss` | Teacher logits `[B, T, V]` | `1 - sum(min(p, q))` |
| `ce_l1_loss` / `fused_ce_l1_loss` | Explicit token IDs `[...]`; optional teacher logits `[..., V]` | CE and optional `sum(abs(p - q))`, returned separately |

Here `p = softmax(draft_logits)` and `q = softmax(teacher_logits)`.
The joint CE/L1 API uses the supplied token IDs even when they differ from the
teacher argmax. For normalized distributions, `TV = L1 / 2`. Its backward shares
draft normalization and combines both loss gradients before casting to the
input dtype. This is useful when CE and teacher L1/TV train the same logits.

```python
from specforge.losses.fused import fused_ce_l1_loss

logits = lm_head(hidden)                    # [..., V], BF16/FP16/FP32 on CUDA
terms = fused_ce_l1_loss(
    logits,
    target_ids,                             # [...], int64, values in [0, V)
    teacher_logits=teacher_logits,          # optional [..., V], not probabilities
)
per_token_loss = 0.1 * terms.cross_entropy + 0.9 * terms.teacher_l1
loss = (per_token_loss * loss_mask).sum() / loss_mask.sum().clamp_min(1)
loss.backward()
```

The returned `CEL1Loss` contains unreduced FP32 losses. Without teacher logits,
`teacher_l1` is `None`; use `terms.cross_entropy` alone. Both inputs use the same
device and vocabulary. There is no `ignore_index`: masked positions still need
valid token IDs. Teacher logits never receive gradients. Masks, coefficients
and reduction belong to the caller; use `0.5 * terms.teacher_l1` for TV.

`top_k=K` additionally returns differentiable `topk_values` and integer
`topk_ids` with shape `[..., K]`, for DFlash2's selector. `argmax_ids` and the
optional draft/teacher top-1 probabilities are detached diagnostics. The
fused implementation requires Triton on CUDA/ROCm or Triton Ascend on NPU.
On Ascend, candidate selection always uses native `torch.topk` rather than
the fused statistics kernel; only the top-k candidate gradients are fused
with the CE and teacher L1 backward in FP32 before casting to the logits
dtype. Use `ce_l1_loss` on CPU.
Importing the public module does not require Triton. The eager reference promotes low-precision
CE to FP32 and preserves explicitly supplied FP64 inputs for numerical checks.

`training.loss.fused` is unset by default: objectives then use an
optimized implementation where one applies and the reference elsewhere.
`false` always evaluates the reference.
An explicit `fused: true` for a categorical loss raises if no kernel supports
the device, dtype or requested outputs (see
[loss execution](/draft_training.md#loss-execution)).
Domino selects its specialized CE kernel under the same flag on CUDA/ROCm and
Ascend NPU.

`training.loss.execution.chunk_size` sets the chunk size, and
`training.loss.execution.checkpoint` (default `true`) controls recomputation of
each chunk's projection and objective. The executor checkpoints only when the
prediction set is actually split.
Without checkpointing, all chunks can retain
logits until backward: smaller chunks do not bound total saved-logits memory.
DFlash always skips its zero-weight anchor projection in multi-slot objectives;
DSpark supervises every slot. Detailed diagnostics retain the full blocks.

The selector consumes top-k candidates and hidden states, computes its own CE,
and joins the logits backward only through candidate values. Its direct hidden
state gradient is separate; `training.objective_options.selector_stop_gradient` detaches
both inputs.
Weights, masks and loss coefficients are applied outside the logits operators.

## Canonical draft component changes

Legacy training is retired; the canonical component path is the only one.
Its schema version 1 is provisional until the canonical-format cutover (design
step 6). Intermediate configurations must include the current explicit structural
fields, including RoPE `interleaved`, attention `qk_norm_*`, and RMSNorm
`has_weight`; they are not a stable checkpoint interchange format yet. After the
cutover, incompatible changes require a schema migration.

Canonical RoPE computes frequencies, phases, and cosine/sine tables in FP32.
Rotation also computes in FP32 and casts once to the Q/K dtype. This follows
SGLang's base rotary embedding, which keeps an FP32 cosine/sine cache on CUDA
for head sizes 64, 128, 256 and 512, and intentionally changes BF16 numerics
relative to legacy frequency/table rounding. For other head sizes, and for
SGLang's multi-axis rotary embedding, SGLang casts the cache to the activation
dtype before rotating, so such drafts differ from serving by at least that
rounding. Linear scaling divides positions; dynamic NTK
uses a fixed `factor * original_max_position_embeddings`, independent of previous
calls. Legacy EAGLE dynamic configurations remain unsupported. Continued training
can therefore differ numerically; acceptance impact must be measured before the
training cutover.

Runtime attention names are `eager`, `sdpa`, `flex_attention`, and `fa`, matching
training configuration. `usp` is available for offline and online training on sequence-parallel
objectives (`dflash`, `dflash2`, `domino`, `dspark`, and `eagle3`). The
objective selects it together with the sequence-parallel process groups, while
`resolve_attention_backend("usp")` itself still fails explicitly. Block
objectives (`dflash`, `dflash2`, `domino`, and `dspark`) support the Ulysses
axis only, so keep `sp_ring_size` at 1 for them.
Flex defaults to the general TRITON kernel for sparse short-query batches; an
explicit `FlexAttentionBackend(kernel_backend="FLASH")` uses `(256, 128)` blocks.
