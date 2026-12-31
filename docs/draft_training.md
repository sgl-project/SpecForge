# Canonical draft objectives

`algorithms/objectives` owns training computation. `build_objective_model` wraps a
canonical draft and an optional frozen target head in one module, so distributed
training executes the entire differentiable computation through its wrapper.
Objectives register independently from model construction and checkpoint formats.
A registration declares supported architectures, input names, capabilities and parameter
prefixes it trains. A trainable parameter outside that coverage fails construction;
explicitly frozen parameters and target bindings are excluded.

The default objectives cover EAGLE3, P-EAGLE, DFlash, DFlash2, DSpark, Domino,
DSpine and MTP. They reuse explicit-label CE/L1 loss primitives and functional
sampling/mask construction. EAGLE3 runs each TTT depth once over a differentiable
KV prefix with explicit dense visibility; it does not add algorithm hooks or mutable
KV caches to the backbone.
Reference and optimized loss implementations share the same executor.
MTP CE is evaluated in FP32 for stable log-softmax; it need not match the
legacy BF16 reduction bitwise.

Loss and position weighting can be selected independently of the architecture:

```python
runtime = build_objective_model(
    draft, loss={"terms": {"token": {"kind": "kl"}}}, weighting={"kind": "exponential", "gamma": 7.0}
)
result = runtime(batch, step=optimizer_step, total_steps=total_optimizer_steps)
```

`loss.terms.<name>.kind` accepts `ce` (the protocol's labels: data tokens for block and
MTP protocols, the teacher's top-1 within the draft vocabulary for EAGLE3/P-EAGLE),
`soft_ce`, `kl`, `reverse_kl`,
`js`, `tv`, `nla`, `renyi_half`, `neg_log_overlap`, `lk`, `lk_alpha`, `lk_tv`, `lk_lambda` and `ce_l1`. Distillation needs aligned teacher logits or final states
plus a frozen head. Omitting a term preserves its algorithm default. Selector,
confidence, refinement and alignment supervision remain owned by the algorithm.
Weighting accepts `uniform`, `exponential` (gamma), `geometric` (factor),
`dpace`, `dpace-cumulative-confidence-only`, `dpace-continuation-value-only`
(alpha, default 0.5), [D-PAL](/concepts/dpal) (`kind: dpal`,
alpha default 0.3, requiring `acceptance_chain` and `teacher_logits`, validated
on DFlash), or end-to-end TV weighting (`kind: e2e_tv`, alpha default 0.0,
requiring `acceptance_chain` and `teacher_logits`; pairs with linear `tv` or
`lk_tv` (`target: teacher`) for the exact first-order gradient of negative
expected accepted length, or with teacher-overlap hybrids `lk`, `lk_lambda`
(`target: teacher`), or `ce_l1` for cold-start bootstrapping).
Omitting it preserves block loss decay and EAGLE's geometric factor of 0.8.
An explicit weighting replaces that default; EAGLE does not apply another depth
factor, and `loss_decay_gamma` or `depth_decay` given with it is rejected, rather than silently ignored. EAGLE/P-EAGLE apply weighting to rollout depth; MTP proposes one token per
position and accepts only uniform weighting. DFlash2 selector warmup
and ramp accept either absolute steps or ratios of total optimizer steps.

Input batches use **unshifted** `input_ids`, `loss_mask` and teacher features at the
same original sequence positions. Teacher tensors are detached at the boundary.
Auxiliary features are `hidden_states`; final normalized target states are
`target_last_hidden_states`, or callers can supply preprojected `target_logits`.
A block draft with `spec_config.mtp` (DMTP conditioning on DFlash, DFlash2, DSpark
or Domino) additionally requires `mtp_hidden_states` from a frozen MTP provider: state
at anchor A fuses with token A+1, and the objective supervises A+2 onward. Objectives
never run the target or frozen MTP themselves. P-EAGLE additionally needs an
`PEagleSpec.mask_token_id` configuration and requires batch size one unless
batches are packed (see [varlen batching](#variable-length-varlen-batching)).

`ObjectiveResult` exposes an additive numerator, denominator and metric ratios.
EAGLE/P-EAGLE return each microbatch mean with denominator one, or for a
packed row the sum of its per-sample means with the sample count. Other objectives
return token-weighted sums. Pooling these pairs preserves each method's existing
accumulation semantics. DSpark uses the `window` reduction. The runner
pools the numerator and denominator over all ranks and accumulation rounds.
No objective issues a collective across
samples. Ranks may have unequal evaluation batch counts unless the wrapper's
forward is itself a collective (FSDP) or the objective runs sequence-parallel.
All objectives expose accuracy under the `acc` ratio key; EAGLE uses rollout depth
zero and compares mapped draft predictions against the full target vocabulary.
DSpine's
alignment multiplier uses the global backbone CE for the optimizer window; with
accumulation, a graph-free prepass followed by RNG-preserving replay supplies that
multiplier. Its transfer space must be initialized or restored before the first
forward. Callers pass `step` and `total_steps` explicitly (`None` when no total-step
schedule is used). Block objectives reject packed sequences except for DSpark in multipack mode; EAGLE
accepts only varlen rows of single-document samples. P-EAGLE supports packed
documents and excludes shifted labels crossing document ends.

Each protocol owns sampling, model execution and auxiliary supervision. It returns
`Predictions` containing hidden states, aligned labels/masks, a deferred teacher
source and model-owned `project()`. The shared executor checks capabilities,
projects logits, applies the selected loss and weighting, then reduces results.
Auxiliary selector, confidence and alignment losses remain protocol callbacks.
All differentiable work runs inside `ObjectiveModel.forward`, including projection.

`register_protocol` declares the capabilities a protocol provides;
`register_loss(name, requires=...)` declares what a loss consumes. Compatibility
is checked at construction and against the actual predictions before projection.
Teacher-dependent losses extend capture inputs; teacher projection runs only when
needed. Architecture checks select execution protocols, not permitted loss lists.

`Predictions.select()` slices complete projection units. DSpark's Markov head and
Domino's GRU keep a full block together; independent token projections use
single-token units. Projection does not rerun the backbone, and Domino computes
base and corrected logits together. This boundary supports later chunked projection
and fused-loss executors; this PR still uses the eager executor. Chunked DSpine
training must reuse the optimizer-window alignment multiplier across chunks.
D-PACE groups predictions by stable `chain_ids` and ordered `positions`, including
chains spanning EAGLE depth sets. `sequence_ids` balance valid anchors within each
sequence. Credit weights are detached; the denominator counts valid sequences,
not credit mass. This applies to explicit D-PACE selection, including protocols
whose default loss uses a microbatch mean. The eager executor materializes complete
chains before weighting; future chunked executors must preserve this normalization.
On a reduced-vocabulary draft, a supervised depth whose teacher top-1 is outside the
draft vocabulary carries no loss and ends its chain, since the draft cannot propose it.

Legacy LK modes use `lk_alpha`, `lk_tv` and `lk_lambda`. Their `options.target` is
`labels` by default (one-hot acceptance), or `teacher` for distribution overlap.
`lk_lambda` also takes `kl_scale` and `kl_decay` (default 1.0) and uses detached mean
acceptance over supervised positions; the other modes reject them. Unknown loss
options fail when the loss is built. Teacher LK preserves the target probability mass outside a
reduced draft vocabulary, and uses soft cross-entropy for its legacy KL term.
The existing `lk` remains the per-token KL/TV hybrid, with configurable `eta`.

```python
runtime = build_objective_model(
    draft,
    loss={"terms": {"token": {"kind": "lk_lambda", "options": {"kl_scale": 1.0, "kl_decay": 1.0}}}},
    weighting={"kind": "dpace", "alpha": 0.5},
)
```

For legacy EAGLE LK semantics, select `loss.terms.token.options.target="teacher"` and retain the
default geometric weighting. The training entry resolves loss and weighting
before capture, and records both in the exact-resume contract.

## Training entry point

The existing `specforge train -c run.yaml` command accepts an expanded draft
mapping or an ordinary YAML/JSON file. Presets use this same file path; there is
no separate preset selector. The architecture chooses the default objective.
`training.objective` can select another compatible registration, and its settings
are passed through `training.objective_options` (unknown options are errors).
`training.loss` and `training.weighting` select the common token objective and
position weights; omitting them preserves the protocol defaults. Capture inputs
combine protocol and loss requirements. A teacher head is loaded only when the
loss or protocol requires teacher logits; final-state inputs alone do not imply
a head is needed.
Use loss/weighting for the common objective and objective_options for sampling
and auxiliary training. DFlash2 selector_warmup_ratio/selector_ramp_ratio belong
in objective_options. Removed flat training options are rejected.

```yaml
model:
  target_model_path: /models/target
  torch_dtype: bfloat16

draft: /configs/dflash.yaml

data:
  hidden_states_path: /data/canonical-features

training:
  attention_backend: eager
  objective_options:
    num_anchors: 128
  loss:
    terms:
      token:
        kind: kl
  weighting:
    kind: exponential
    gamma: 7.0
  max_steps: 1000
  save_interval: 100

output_dir: /output/draft
```

Only one loading path may be selected:

- `draft`: construct a new model with its declared target bindings.
- `initialization.checkpoint`: restore a complete draft through `load_draft`.
- `draft` plus `initialization.weights_from`: pass `checkpoint`, `mapping` and
  `allow_new` to the initialization planner. Optional `initialization.from_target`
  supplies disjoint strict target copies.
- `resume`: restore a training checkpoint through the existing trainer, including
  optimizer, scheduler, RNG and data position. No draft YAML is required. An
  optional draft must equal the saved structure exactly. Training options and
  the original schedule horizon must still match the recorded run contract.

`initialization.adapter` selects a registered checkpoint reader. Built-in loading
accepts canonical checkpoints only. `resume` and initialization are mutually exclusive;
legacy `model.draft_*` source fields and `initialization.legacy_config` are rejected.

Checkpoints contain the canonical `config.json` alongside the existing
`training_state.pt` and per-rank optimizer/RNG files. The public loader reads only
the draft tensors, while the trainer alone restores training state. Exact resume
checks structure, resolved loss/weighting, objective/options, frozen prefixes,
target provenance and dtype. A changed or missing loss/weighting contract is
rejected rather than guessed.
An existing vocabulary mapping is preserved on resume; it is not regenerated from
the dataset. `training.frozen` lists module or parameter paths excluded from
training, and is part of the resume contract.

Canonical records use the tensor names listed above; EAGLE records using legacy
`hidden_state` / `aux_hidden_state` names must be regenerated with the canonical
capture layout or explicitly converted. The generic offline preparation and
server capture adapters now supply unshifted canonical records. MTP-conditioned (DMTP) drafts support both offline `.ckpt` records and disaggregated server capture
(online streaming or offline preparation via `scripts/prepare_hidden_states.py`)
when the SGLang capture server runs with `--enable-return-mtp-hidden-states`
and `--disable-radix-cache` alongside the capture plugin to produce
`mtp_hidden_states` and `hidden_states`.

Training supports the attention backends declared by each objective, DDP/FSDP,
and USP for objectives that declare sequence-parallel support. Frozen target
bindings and teacher heads remain replicated outside FSDP. Trainer TP remains
restricted to one. There is no fallback to old training wrappers.

DSpine training uses a graph-free prepass and RNG-preserving replay for every
optimizer window, including a single microbatch. The strategy reduces backbone
CE once per window and passes the alignment coefficient into the objective.
Objective evaluation performs no collectives; the objective itself never reduces
its alignment statistics across ranks. Transfer-space initialization and
restoration remain owned by the public model loader.

Historical draft checkpoints cannot be loaded or resumed; convert their weights
first (see [Checkpoint and configuration boundary](#checkpoint-and-configuration-boundary)).
Canonical checkpoints support exact training resume; native target weights are
copied through explicit `from_target` mappings.

For scratch training, `model.load_target_embedding: true` copies the target table
into an owned embedding with shape validation. Like legacy `load_embedding`, this
default copy casts to `model.torch_dtype`; explicit `from_target` copies stay
bit-preserving and only widen. Explicit target mappings take precedence;
checkpoint and warm-start embeddings are preserved. Target-bound tables always
follow their bindings. Teacher heads
and draft bindings use the same target key resolver and cached source tensors;
a compatible bound head is shared directly.

`model.use_liger_kernel` selects Liger RMSNorm and SiLU/SwiGLU on CUDA/ROCm; other
activations retain their PyTorch implementation. Its default depends on the
objective and is described under Loss execution. This option does not change
parameter names or canonical configuration and is recorded in the training resume
contract.

MoE drafts run their routed experts with one `F.grouped_mm` call per projection,
which torch accepts only when `hidden_size` and the expert `intermediate_size`
are multiples of 8 for bf16/fp16 or 4 for fp32. Startup probes every MoE layer
and fails with that rule rather than falling back.

A draft's FFN may be a mixture of experts. The `mlp_configs` node `type: moe`
holds the expert count, top-k, an `experts` sub-node (per-expert
`intermediate_size`, `hidden_act`, `gated`, and `swiglu_limit`: a clamp of a SwiGLU
expert, the gate from above and the up branch on both sides, or `null`), an
optional `shared_expert` sub-node
of the same shape (gated as in Qwen and DeepSeek, or Nemotron's non-gated `relu2`
MLP) with an optional sigmoid `shared_expert_gate`, and a `router` sub-node: `softmax`,
`sigmoid` or DeepSeek-V4's `sqrtsoftplus` scoring, top-k renormalization (rejected with top-1, where it would fix
every weight at 1 and leave the router no task-loss gradient), `route_scale`, and
a fp32 `expert_bias` that shifts the choice only. Experts are stored and exported fused (`experts.gate_up_proj`,
`experts.down_proj`).
The preset `specforge/config/draft/presets/qwen3-8b-moe-dspark.yaml` with its
recipe trains a DSpark draft whose every FFN is a MoE of 8 experts with top-1
routing.

Load balancing offers two independent knobs on DFlash and DSpark MoE drafts,
both off (`0`) by default and both issuing no objective collectives:

- **Aux-loss-free bias update** (`training.objective_options.bias_update_rate`,
  recipe `0.001`): requires `router.expert_bias: true` and unfrozen routers.
  Every training forward counts kept-block tokens routed to each expert per MoE
  layer and emits `moe_expert_counts` as an after-step statistic; the step
  runner sums counts across micro-batches and ranks and, after the optimizer
  step, moves each router's fp32 `expert_bias` toward under-loaded experts with
  a zero-mean sign step. The bias shifts expert selection only, not weights.
- **Auxiliary load-balance loss** (`training.loss.terms.moe_balance.coefficient`,
  recipe `0.005`): DeepSeek-V3's sequence/forward-local balance loss
  `E * sum_e share_e * P_e` averaged across MoE layers (1 when uniform), using
  L1-normalized router scores over kept tokens so `sigmoid` and `softmax`
  routers normalize identically. Works with or without `expert_bias` and
  composes with `bias_update_rate`. Folded once per forward at the tail of
  `execute_batch` so chunking, trimming, and D-PACE stay intact: under `window`
  reduction (DFlash and DSpark) each micro-batch's scalar is weighted by
  the batch denominator. Logged as `moe_balance`.

While either balancer is enabled, `moe/step_balance` reports the dispatch's
pooled balance (1 when uniform, `E / K` when collapsed). Each knob joins the
resume contract only while non-zero (`bias_update_rate` in
`canonical_objective_options`, `moe_balance` in `canonical_loss`), leaving
dense and disabled runs unchanged.

### Loss execution

The preferred configuration names mathematical terms and uses one shared fusion
switch. Omitting fused selects an optimized implementation where one applies and
the reference calculation elsewhere.

```yaml
training:
  objective: dspark
  objective_options:
    num_anchors: 512
  loss:
    terms:
      token:
        kind: ce_l1
        options:
          ce_weight: 0.1
          l1_weight: 0.9
      confidence:
        kind: bce
        coefficient: 1.0
    execution:
      chunk_size: 128
      checkpoint: true
```

Algorithms declare stable input names and defaults through `LossDefinition`.
The resolver rejects unknown names or incompatible mathematical input contracts.
DSpark confidence uses binary scores and soft targets; DSpine alignment uses
feature groups. DSpine refinement additionally requires independently masked
CE/L1 components. Omitted terms retain algorithm defaults.

| Algorithm | Terms |
| --- | --- |
| DFlash | token, moe_balance |
| EAGLE3, P-EAGLE, MTP | token |
| DSpark | token, confidence, moe_balance |
| DFlash2 | token, selector |
| DSpine | token, refinement, alignment |
| Domino | base, final |

A term's coefficient multiplies its algorithm-supplied schedule factor. Sampling
and input construction stay in objective_options. Mathematical parameters
and coefficients belong to loss.terms; loss.fused controls optimization. Dependent auxiliary
calculations call `calc.evaluate_term()` using those resolved settings.

Loss term names are declared by the algorithm and must match the keys under
`loss.terms`. They identify training purposes, not model output tensors or token
positions. Model output names are defined by `project()`; `LossTerm` binds an
output to a configured term, so the two names need not match.

An algorithm declares its terms in the objective's `loss_terms` property: each
name maps to a `LossDefinition` holding the default formula and coefficient.
Objectives without the property have the single term `token`. A plan term whose
name is not declared there is rejected when the plan is bound (`Algorithm loss
terms ... do not match configured terms ...`), and a declared term's own `loss=`
is replaced by the configured formula. An extension that adds a term, such as a
MoE router loss, therefore adds an entry to `loss_terms` first.

For Domino:

| Loss term | Model output | Purpose |
| --- | --- | --- |
| `base` | `base_logits` | Train the base token predictions |
| `final` | `logits` | Train the final predictions after the GRU suffix correction |

For example, `LossTerm("base_logits", weight, name="base")` applies the formula
configured in `loss.terms.base` to the `base_logits` output. `final` refers to
the final prediction stage, not the last token in a sequence.

Domino uses the same configuration shape; its algorithm declares joint inputs internally:

```yaml
training:
  objective: domino
  loss:
    fused: true
    terms:
      base: {kind: ce}
      final: {kind: ce}
    execution:
      chunk_size: 128
      checkpoint: true
```

With fused enabled, the executor selects the highest-priority compatible
implementation, including joint optimizations. Unsupported groups split into
individual terms; unsupported terms use reference formulas. Selection and fallback
reasons are logged. Missing dependencies and execution failures propagate.

Execution accepts chunk_size, checkpoint, trim, teacher_chunk_size and
frozen_head_precision.
Chunking and checkpointing are independent of fusion; checkpointing applies
only when the prediction set spans multiple chunks. Losses needing whole-set statistics stay unsplit with a warning
when a requested split cannot be honored. Unsafe replay disables checkpointing
with a warning. Unchunked D-PACE also reports that its materialized
chain-weighting path cannot use loss checkpointing.

To trade extra compute for lower activation memory, set
`draft_gradient_checkpointing: true` under `training`. This recomputes draft
backbone layers during backward, independently of `training.loss.execution.checkpoint`.
Keep the same setting on resume. The default is `false`, including for checkpoints
saved before this option was added.

LossConfiguration.bind() installs formulas and coefficients while preserving
algorithm-owned joint ranges. The effective settings are stored in the resume
contract. Users do not configure groups, implementation names or term execution.

Available formulas depend on the term input contract: built-in confidence uses
`bce`, alignment uses `cosine`, and refinement uses `ce_l1`. Extensions must
register compatible input kinds and required capabilities.

Only the named configuration above is accepted. Flat loss dictionaries,
separate `loss_execution`, old top-level loss flags, and loss coefficients in
`objective_options` are rejected.

- `chunk_size` counts complete prediction units (blocks for block protocols,
  independent rows for EAGLE/P-EAGLE/MTP). Omission preserves the protocol's
  default; zero disables chunking. Recurrent heads always keep whole blocks.
- `checkpoint` controls recomputation of chunk projections and losses during
  backward when the prediction set spans multiple chunks. A single chunk is
  not recomputed. It defaults to true and is independent of fused execution.
- `fused` is unset by default (see the three settings below). Registered CUDA
  FP16/BF16/FP32 kernels implement CE,
  soft CE, CE/L1 and supported divergences. DFlash2 selector and DSpine refinement
  use the same CE/L1 kernel; Domino's CE path consumes base and compact GRU
  corrections without constructing full corrected logits. With `fused: true`,
  categorical requests on CPU or FP64 raise. An eligible kernel path with missing Triton or
  Liger also raises. A projection that does not match a specialization can use
  another compatible kernel or a logged reference on a supported device/dtype.
  Empty inputs use the reference only to preserve zero gradients.
  The first selection for each prediction group is logged at INFO, checked across
  ranks, and recorded for resume. Rejection reasons explain lower-priority choices.
- `trim` defaults to false and skips prediction units with no supervised positions.
  It preserves explicit denominators and does not truncate recurrent blocks.
  D-PACE keeps complete chains; prediction-scope losses and scalar terms keep all rows.
  Trimming also respects both prediction and projection chunk-safety declarations.
- `teacher_chunk_size` enables compact teacher projection for offline
  vocabulary-aware protocols with a reduced vocabulary and a frozen linear
  teacher. It preserves full-vocabulary argmax and retained probability mass
  while projecting vocabulary tiles; no full-vocabulary logits are retained.
- `frozen_head_precision` (`none` by default) projects a frozen, bias-free
  `lm_head` in low precision for a `token` term of plain `kind: ce`: `fp8`
  (FP8 forward and backward, CUDA sm>=8.9), `nvfp4_fwd` (NVFP4 forward, FP8
  backward) or `nvfp4` (NVFP4 both ways); the NVFP4 modes need Blackwell and
  FlashInfer. The backward quantizes the logit gradient too. FP8 uses one
  scale per tensor (its largest entry / 448), so on real vocabularies most
  small entries flush to zero: an emulation at a 152k vocabulary flushed
  55-97% of them and changed the hidden-state gradient by 2-17%. NVFP4 scales
  blocks of 16 columns but still rounds entries below about 1/24 of their
  block's largest to zero. The quantized modes are a biased approximation;
  `none` is exact. Unmet preconditions raise instead of falling back. The
  quantized modes save the `[rows, vocab]` logits for the backward; pair them
  with `chunk_size` at large vocabularies to bound peak activation memory.

`loss.fused` has three settings. Unset (auto) uses an optimized implementation
wherever one applies. Unsupported devices, dtypes and missing optional kernels
use the reference formula. On Ascend, Triton Ascend supports FP16/BF16/FP32
`ce` and `ce_l1`; when top-k candidates are requested (such as DFlash2 or
DSpine), native `torch.topk` selects candidates and Triton fuses only their
backward gradients with CE and teacher L1. `true` requires optimized execution
and raises where a categorical loss cannot be optimized. `false` always
evaluates the reference. The implementations chosen for
each loss group are logged once and recorded for resume. On resume an unset
`fused` takes the setting the checkpoint recorded, so a run written with the
reference formulas (including every checkpoint from before the auto setting
existed) continues with them; an explicit `fused` must equal the recorded one.

For plain DFlash/MTP linear heads, `fused: true` can also use Liger linear CE
without retaining full logits. Auto never selects it: it was not part of the
training paths the recipes were validated on. It requires a compatible Liger kernel that also returns
predicted tokens. Its installed version is checked against the project's Liger
requirement before loading the kernel; an out-of-range version raises, including
after a no-deps installation. An unavailable kernel also raises for an eligible
linear head.
Wrapped/transformed heads retain ordinary projection and may use a token kernel.

Chunked D-PACE first collects detached chain statistics, then recomputes projection
chunks with the complete-chain weights. Only `lk_lambda` among the LK variants retains whole-set
execution, and DSpine retains it when no window alignment statistic is supplied.
Thus requesting chunking does not promise bounded loss memory for those paths.

`model.use_fused_conv` selects the Triton kernel of the grouped convolution.
Unset (auto) uses it when the draft has grouped convolutions and all of them
support it: CUDA/ROCm FP16/BF16/FP32 weights, a power-of-two group size up to
1024, and Triton installed. `true` fails during setup without a grouped
convolution or where the kernel cannot run; `false` keeps the eager one.
Incompatible runtime input dtypes and compiled execution raise while the kernel
is selected. The selected path is logged during setup and recorded for resume.

`model.use_liger_kernel` follows the same three settings. Unset enables Liger
RMSNorm/SwiGLU on a CUDA/ROCm trainer for the objectives that declare it as
their default (DFlash and DFlash2) when the draft's FFNs use `silu`/`swish`;
`true` enables it for any objective and fails where it cannot run. Liger's
SwiGLU never covers a MoE draft's routed experts, only dense FFNs and gated
shared experts; on a draft without those, such as the bundled MoE preset
(`shared_expert: null`), `use_liger_kernel` means Liger RMSNorm only.

The block objectives (DFlash, DFlash2, Domino, DSpark, DSpine) project and
checkpoint 128 blocks per batch row at a time unless
`loss.execution.chunk_size` says otherwise; the unit of an explicit value is
flattened rows x blocks, so 128 blocks per row at batch size 2 is 256. Ordinary loading
through specforge.loading and exported models use eager convolution by default;
this training option is not stored in the model architecture.
The fused kernel accumulates in FP32 and rounds once, so
BF16 results need not be bit-identical to eager per-tap rounding. Parameter names
and checkpoint tensors do not change. Liger selection remains independent.

Execution settings are saved and checked on full resume. Checkpoints must record
the current named loss settings and execution policy; old loss metadata is not
converted or assigned defaults. All runs must record selected implementation
identities, effective total steps, the current model provenance format and the
RNG device type. These fields are written by the current checkpoint writer.

MTP uses `loss.execution.chunk_size` to control loss projection chunks.
Its objective's default chunk size remains 4096; `objective_options.objective_chunk_size`
sets that default.

`resume` and `training.resume_from` are alternative inputs for one resolved resume
path. Neither is copied into the other. Loss settings always come from
the new training configuration; `weights_from` copies canonical weights only.


### Extending loss execution

Algorithm implementations live in `specforge/algorithms/objectives/protocols/`:
one module per algorithm, imported by that package to register the built-in
protocols. The parent `objectives/` package holds shared contracts, registration,
loss definitions and execution. New algorithms belong in `protocols/`; they reuse
the public registration and execution interfaces without adding algorithm branches
to shared modules.


Objectives describe supervision and return `Predictions` carrying a `Projection`
and an immutable `LossPlan`. The projection exposes ordinary named outputs and,
optionally, a typed optimization contract. It references existing model parameters
and must not bypass wrapping, sharding or head transforms.

`LossPlan.terms` declares outputs, coefficients and optional per-term loss, mask,
weighting and fixed denominator. Omitted settings inherit the prediction/runtime
defaults. `joint_groups` contains non-overlapping tuples of term indices that
**may** execute together; it does not select a kernel or combine their denominators.
Without a matching joint implementation, the executor selects an implementation
for each term. Removing a joint range preserves the mathematical objective.

Domino declares its existing `lambda * base_CE + (1 - lambda) * final_CE` schedule
and a `DominoSuffixProjection` contract. Its `domino_suffix_ce` implementation
uses compact corrections; the reference path computes both outputs normally.
There is no algorithm-name branch in the executor.

Execution adapters live in `objectives/implementations/`: `registry.py` owns
registration and selection, `linear_ce.py` implements linear fusion, and `ce.py`
contains shared CE applicability checks. `token_kernels.py` registers token-loss
adapters. Shared numerical formulas and kernels live in
`specforge/losses/fused.py`, with CE/L1 Triton details in
`specforge/losses/_fused_logits_loss_triton.py`. Both the mathematical loss layer
and execution adapters depend on this library; it imports neither protocols nor
registries. Import numerical losses from `specforge.losses`; the old loss
module paths are no longer supported.
`DominoSuffixProjection` lives with the other contracts in `projection.py`;
`implementations/domino_ce.py` contains only its execution adapter.
Fusion requires one complete block per
projection unit, additive corrections on a contiguous suffix, and base/final CE
terms with shared supervision weights. Other layouts fall back to compatible per-term implementations or reference calculation.

All final and intermediate calculations use `compute_loss(request, group, ...)`.
The algorithm chooses the mathematical terms and their coefficients. The loss
entry chooses how to evaluate them:

| Mode | Configuration | Selection |
| --- | --- | --- |
| Default | fused unset | A default-enabled optimization where one applies (CUDA/ROCm, plus Ascend NPU for Triton CE, teacher L1 and distillation kernels), otherwise the reference formula. Unsupported devices, dtypes, or missing kernel packages fall back silently. |
| Reference | fused: false | Registered mathematical formulas |
| Required | fused: true | Compatible joint or per-term optimization, including opt-in kernels such as `linear_ce`. Categorical losses require an optimized kernel on a supported device and FP16/BF16/FP32 dtype and raise otherwise; non-categorical losses fall back to their reference implementations. |

Both generic kernels and projection-specific kernels participate in automatic
selection. Matching checks the mathematical loss, projection, requested outputs,
device and dtype. Runtime errors and missing required dependencies propagate.
The execution API has no explicit implementation argument.

Register formulas with `register_loss`; its optional `outputs` callback provides
extra reference results without changing the formula. CE's L1/top-k outputs use
the same reference and token CE paths, not separate statistics registrations.
Register implementations with `register_implementation(category=..., losses=...)`,
or use `register_token_kernel` for generic per-token optimization. An
implementation registered with `quantizes_frozen_head=True` alone serves the
logits term under `frozen_head_precision`, and its `losses` are the token losses
that setting accepts.
`implementation_registrations()` exposes the names, categories, loss mapping and
applicability callbacks for inspection without a second routing table.

Domino declares the base/final joint range; the shared selector matches
domino_suffix_ce automatically when fused is enabled. Explicit implementation
names are not accepted.

Implementations return weighted numerators by term index, plus predictions or
requested statistics; they do not apply coefficients or final normalization.
Selection uses priority and stable names. INFO logs report the first selection
and fallback reasons, and distributed/resume validation retains the actual name.

Term statistics are combined across chunks before normalization. Independent
masks/denominators require `sum_means` (normalize each prediction set) or
`global_microbatch` (normalize each term across ranks during training; the protocol
declares `TrainingRequirements(reduction="microbatch")` and the step runner pools the
denominators, so the forward issues no collective). The existing
`tokens` contract and D-PACE require shared term reduction. Differentiable
denominators and arbitrary accumulation-window normalization are not implemented.
Existing trainer accumulation and protocol semantics are unchanged.

Projection outputs and intermediate results are scoped to one chunk. No logits
cache is stored on the model. Loss registrations distinguish context inputs from statistics scope: prediction-scope
losses stay unsplit; per-position contextual losses can share fixed whole-set counts.
Algorithms must set `chunk_safe=False` when their computation couples units.
Losses declare `context_statistics` separately from accepting `LossContext`:
`supervised_count` requests a whole-set count, and `teacher_mass` requests the
probability mass retained by vocabulary selection. CE/L1 uses component masks
without requesting either statistic. Contextual extensions that omit this
declaration retain both statistics for compatibility. A declared statistic is
always delivered. When the need depends on the selected options, the
declaration is a callable `(options, *, fixed_denominator)`: the LK losses read
the teacher mass only for a teacher target, and `lk_alpha` / `lk_tv` use the
whole-set count only to rescale to a fixed denominator. A prediction set with a
`compute` callback gets both statistics, because the callback may evaluate any
registered formula.


Per-position objective terms live in `LossPlan.terms` (`in_plan=True`).
Pre-computed forward-level scalar terms (`in_plan=False`, such as `moe_balance`)
travel in `PredictionBatch.aux_losses` as `AuxLoss(value, coefficient)` and are
folded into `ObjectiveResult` once at the end of `execute_batch` after chunk
reduction, keeping projection chunking, trimming, and chain weighting intact;
`ObjectiveModel.forward` verifies that `aux_losses` matches the configured
active non-plan terms. By default the executor runs `LossPlan` groups directly.
Algorithms with dependent computations supply `Predictions.compute(calc)`,
executed inside each chunk and checkpoint replay:

- `calc.run((0,))` executes a declared term (or a joint group).
- `calc.evaluate(key, loss, logits, labels, teacher=...)` requests per-position
  values and statistics through the same implementation registry. Request extra
  CE outputs explicitly with `return_teacher_l1=True` or `top_k=k`; these
  do not change the mathematical loss or its coefficient.
- `calc.add(index, values)` supplies already-computed values for a declared term,
  including `TokenLoss("value")` or a formula term. It applies that term's weighting
  and denominator without evaluating its formula again.
- `calc.ratios` holds additive metric pairs.

Every declared term executes exactly once. Intermediate keys must be unique and
stable across ranks, steps and checkpoint replays. Reference and optimized
implementations share the result contract: weighted numerators for final terms,
or differentiable per-position values for intermediate requests. Projection-fused
implementations can decline requests requiring intermediate values.
Statistics retain gradients; algorithms explicitly detach supervision targets.
Callbacks share the run's fused policy; individual calls cannot override it.
Implementations that handle intermediate or non-categorical requests must declare
their supported `losses`. Without this declaration, an optimization receives only
ordinary categorical prediction requests. Intermediate requests may have
`predictions=None`, direct `tensors`, `unreduced=True`, and `requested_outputs`;
support checks must inspect these fields without projecting model outputs.
The protocol's default loss defines its main loss input kind. Selecting another
input kind fails during objective construction.


For example, DSpark reuses `teacher_l1` from the main loss, constructs a detached
acceptance target, and requests BCE through the registry. DFlash2 requests top-k
CE statistics, runs its selector, then requests candidate CE. DSpine similarly
keeps refinement and alignment logic in its protocol. There is no separate
primitive registry or auxiliary-loss execution channel.

A MoE model can expose per-token router z-loss through `context_inputs` and add
it as a value term with its own coefficient and mask. This preserves gradients
to router parameters and supports additive chunk reduction. Load-balancing losses
that depend on whole-batch expert statistics require whole-set execution and
explicit normalization; do not recompute them independently per chunk. Router
statistics, cross-rank aggregation, and optimizer-step updates remain model/training
responsibilities, not loss-kernel responsibilities. Scalar model losses use `LossTerm(..., loss=TokenLoss("value"), reduction="scalar")`
and `calc.add(index, scalar)`, with the term declared in the objective's
`loss_terms` as `LossDefinition(TokenLoss("value"))`. Such a plan runs unsplit and untrimmed, counts the scalar
once per prediction set, and applies no token mask or denominator. It requires
sum_means or global_microbatch reduction. The latter averages local scalars across
ranks; cross-rank expert statistics must be computed explicitly by the model.
No router state updates run inside loss callbacks or checkpoint recomputation.

Fused resume contracts include stable implementation identities for intermediate
calls as well as final terms. Checkpoints using the previous auxiliary primitive
identities fail the existing resume check rather than silently changing execution.

The fused soft CE kernel implements the same mathematical formula as the reference.
Its BF16 loss and gradients are checked against the eager soft cross-entropy reference
on a 128,256-token vocabulary.

Functionality and optimization support are separate: a method can use its ordinary
projection without supporting linear/Domino suffix fusion. TP, LoRA and quantized heads
need explicit compatible projection implementations before using these fused paths.

### Canonical training requirements

`register_protocol(..., training=TrainingRequirements(...))` declares capture
method, vocabulary mapping, batch-size constraints, `attention_backends`, `varlen_attention_backends` and an optional `loss_mask_filter` callable. EAGLE3 and MTP also accept `sdpa`; the other objectives keep
eager attention; block objectives register the shared consecutive-supervision filter.
`explicit_initialization=True` makes training refuse to start without an
initialization choice or resume, and `host_inputs` computes extra batch tensors on
the host before the device copy (MTP precomputes its supervised rows there). Canonical
composition builds providers directly from these requirements. An optional `window_statistic=WindowStatistic(ratio_name=..., argument_name=...)`
requests accumulation-window reduction and replay, passing the result to the
objective by the declared argument name.

`runtime_name` is separate registration metadata that preserves existing data
and rendezvous identifiers; it does not select a provider.
`supports_vocab_mapping` declares draft-vocabulary support.
`dataloader_workers` is the objective's default worker count when
`data.dataloader_num_workers` is unset: 8 for the block objectives (DFlash,
DFlash2, Domino, DSpark, DSpine), the shared default of 4 otherwise. An explicit
`data.dataloader_num_workers` always wins.

Canonical parsing, training and capture read target metadata from the same raw
`config.json` reader, including nested `text_config`. Transformers defaults are
not added to the canonical configuration.

Parameters frozen by `training.frozen` or an objective must have loaded weights:
a complete checkpoint, `weights_from`, `from_target`, or a target binding. An
objective's frozen head that the draft disables (DSpark's confidence head at
`loss.terms.confidence.coefficient: 0`) needs none.
Freezing a newly initialized parameter fails before model allocation; partial
imports must cover every frozen parameter, including tied aliases.

Prepare canonical records from the run YAML used for training, so the records
carry what its objective and loss read (for example `target_last_hidden_states`
for `loss: {terms: {token: {kind: kl}}}`):

```bash
python scripts/prepare_hidden_states.py -c /configs/run.yaml \
  --server-urls http://localhost:30000 \
  --data-path /data/train.jsonl --output-path /data/canonical-features
```

`--target-model-path` defaults to the run's `model.target_model_path`.
`--draft /configs/eagle3.yaml` captures for the default objective and loss only.
`-c` and `--draft` are mutually exclusive. The
canonical YAML selects the architecture, capture layers and output schema.

### Variable-length (varlen) batching

`training.batching: varlen` packs each micro-batch's `batch_size` samples into
one `[1, total_length]` row instead of padding them to `[batch_size,
max_length]`. Only the layout changes: the sampler, resume position,
accumulation and step counts are those of a padded run with the same
`batch_size`.

| Objective | Varlen attention backends |
| --- | --- |
| EAGLE3 / `eagle4_candidates` | `fa`, `flex_attention`, `flex_flash`; `eager` and `sdpa` as dense reference paths |
| P-EAGLE | `flex_attention`, `flex_flash`; `eager` and `sdpa` as dense reference paths. `batch_size` may exceed 1 |

Other objectives, `attention_backend: usp` and online features are rejected at
configuration time, and EAGLE3 requires each sample to be one document.

Samples never attend to each other. A packed micro-batch of B samples trains
like B micro-batches of one sample: each sample's loss is normalized as at
batch size one, and the micro-batch loss is their mean. Padded EAGLE3 instead
divides each depth by `batch_size * padded_length`, so at `batch_size > 1` its
loss scale differs from varlen's, which matches a `batch_size: 1` run. To
migrate, keep `batch_size` and `accumulation_steps` and add `batching: varlen`.

On `fa`, `flex_attention` and `flex_flash` memory grows linearly with the packed row's
tokens; `eager` and `sdpa` materialize a dense mask that grows with the square
of `batch_size * max_length`, and configuration warns about them. To bound
memory, lower `batch_size` and raise `accumulation_steps` by the same factor:
under varlen the two train identically. `perf/global_tokens_per_second` and
`perf/padding_fraction` in the training log show the effect of either layout.

### DSpark token-budget batching

Experimental `multipack` changes both the number of documents per update and
the distribution of supervision. It supports colocated offline text with a
full-vocabulary, dense GQA DSpark draft, without convolution, MTP or sequence
parallelism. Keep evaluation features separate. For a compatible draft with
`spec_config.block.block_size` set to 16, merge these settings into the run YAML.

```yaml
data:
  max_length: 65536
  dataloader_num_workers: 1
training:
  batching: multipack
  batch_size: 1
  pack_max_tokens: 65536
  anchor_sampling: host
  attention_backend: sdpa
  accumulation_steps: 2
  objective_options:
    num_anchors: 832
    loss_decay_gamma: 6.0
  loss:
    execution:
      chunk_size: 32
```

Each file must contain one unshifted document without explicit positions.
Rank zero indexes lengths after truncation and removal of contiguous right
padding. The cache under `data.cache_dir/multipack` uses the ordered files,
sample IDs, sizes, modification times, protocol and truncation limit.
Regenerate features with fresh modification times when changing their content.
A document exceeding the pack budget after truncation is an error.

Each round assigns the largest fitting prefix of the epoch shuffle to ranks
by longest processing time first, rotating the bins across ranks. Fewer
remaining documents than ranks are dropped and their indices are recorded
in the checkpoint. No samples are repeated to fill a round. Accumulation
continues across epochs. Use `max_steps` to stop at a complete update if the
total round count leaves a partial window. Unless explicitly set, the
scheduler horizon is the number of available updates capped by `max_steps`.
Resume uses the saved epoch and round and checks the plan against its digest.

Within a pack, the host draws up to `num_anchors` adjacent supervised pairs
uniformly without replacement. The seed, epoch and ordered sample IDs identify
the draw. A document can receive zero anchors, even when it has eligible
positions. An entire pack with no eligible pairs is rejected. Evaluation
keeps one document per batch and uses the usual fixed evaluation epoch.
RoPE positions restart per document. SDPA runs on local context and query
slices, so one long document can still dominate memory use.

On detailed logging steps, `pack/document_coverage` reports the fraction of
documents with an anchor and `pack/short_coverage` restricts that fraction to
documents with at most 128 eligible pairs. Compare `pack/anchors` and
`pack/supervised_slots` as well as throughput and held-out quality. An increase
in documents per second can come from processing fewer supervised slots.

### Checkpoint and configuration boundary

Training accepts current canonical configuration and checkpoints only.
Deployment settings belong under `deployment`; the former
`training.deployment_mode`, `training.server_urls` and
`training.metadata_db_path` fields are rejected. The training
wrappers have been removed.

Resume reads only current records; it never converts old loss metadata.
Convert a pre-named-loss canonical checkpoint into a new directory:

```bash
PYTHONPATH=. python scripts/convert_canonical_checkpoint.py \
  --checkpoint CHECKPOINT_PATH --output-dir CONVERTED_PATH
```

The converter accepts the old flat `canonical_loss` record, with or without
the execution metadata introduced later. It rewrites loss-related `canonical_*`
fields in `training_state.pt` using the current objective resolver. Weights,
optimizer state, counters, provenance, `config.json` and rank shards are preserved;
the source directory is unchanged. Known DSpine refinement identities map from
CE plus explicit L1 to CE/L1, and alignment gains its reference identity.
Unknown refinement implementations are rejected.

Use the corresponding named settings in the run YAML:

| Previous objective option | Named setting |
| --- | --- |
| `selector_loss_alpha` | `loss.terms.selector.coefficient` |
| `confidence_loss_alpha` | `loss.terms.confidence.coefficient` |
| `alignment_weight` | `loss.terms.alignment.coefficient` |
| `ce_loss_alpha` / `l1_loss_alpha` | `loss.terms.token.options.ce_weight` / `l1_weight` |
| DSpine `ce_weight: x` | `options: {ce_weight: x, l1_weight: 1-x}` on refinement, and on token when the old run used the objective's default loss. An old run with an explicit flat `ce_l1` loss kept that loss's own weights on token |

Both CE/L1 weights must be specified to preserve a non-default mixture; changing
only `ce_weight` does not derive `l1_weight`. Domino's old token formula maps to
both `base` and `final`.

The package reads only the canonical draft format. A historical (pre-canonical)
draft checkpoint is converted once, by a script that keeps the old configuration
decoders outside the package:

```bash
PYTHONPATH=. python scripts/convert_legacy_checkpoint.py \
  --checkpoint OLD_CHECKPOINT --target-model TARGET_MODEL \
  --output-dir CANONICAL_CHECKPOINT
```

The output is a canonical draft directory for `initialization.checkpoint`,
`initialization.weights_from` and `specforge export`: the decoded `config.json`
and every weight under its canonical name, with values and dtypes unchanged.
The source is only read, an existing output is refused, and optimizer, scheduler
and RNG state are not converted. Supported sources are DFlash, DFlash2, Domino,
DSpark, DSpine, EAGLE3, P-EAGLE and Qwen3.5 MTP checkpoints.

- `--target-model` is the target the checkpoint was trained against. Its
  configuration resolves target-derived settings. A saved copy of its embedding
  or LM head must equal the target's table and is left out of the output; only
  then are target weights read.
- `--draft-config OLD.json` supplies the old configuration for a checkpoint
  without `config.json` (a weights file, or a directory holding only
  `training_state.pt`). Settings recorded in `training_state.pt` must agree
  with it.
- P-EAGLE needs `--mask-token-id` (the old `model.mask_token_id`) unless
  `training_state.pt` records it. `--norm-before-residual` /
  `--no-norm-before-residual` and `--capture-layers` supply the old
  `training.norm_before_residual` and `model.aux_hidden_state_layer_ids`
  (EAGLE3 and P-EAGLE) when the old configuration omits them; they may not
  contradict recorded values.
- DSpine training options stored in the old `dspine_config` are not part of a
  draft directory. Set them in the run YAML.

### Inspecting loss implementations

Use `loss_registrations()` and `implementation_registrations()` to inspect the
formula-to-implementation mapping. Each execution registration names its category,
mathematical loss names, and a supports callback for dynamic constraints.


Generate the implementation inventory directly from the registry:

```bash
python -m specforge.algorithms.objectives.implementations
```


### Diagnostic metrics

The block objectives report the metrics of the training wrappers under the same
names. Detailed diagnostics run only on logging steps, without gradients and in
the loss's projection chunks (`loss.execution.chunk_size`; `0` keeps the set
whole). They return additive counts and numerator/denominator pairs, which the
trainer sums across accumulation and ranks before forming a ratio. They change
neither the loss, the gradients nor the random state. Evaluation skips them,
except for EAGLE3, whose evaluation reports them.

DFlash and DFlash2 report the hard-label, selector, prefix and sampled-anchor
walk metrics, `ce_loss` (`lk_loss` for an LK token loss), `target_probability`
and, for `lk_lambda` on hard labels, `objective/lk_kl_weight`. While the selector
objective trains (a positive `loss.terms.selector.coefficient`), DFlash2 also
reports `dflash2/selector/loss`, its per-position values, the covered-accuracy
and gold-probability ratios and `selector_loss_alpha`. The teacher-distribution
metrics (`dflash/teacher/*`,
`dflash2/selector/self_conditioned_teacher_argmax_agreement`) are off by
default: set `training.objective_options.teacher_metrics: true` to request them
together with the target's final hidden state. Plain DFlash also accepts
`metric_top_k` (default 16). Both options only select what is logged and are
not part of the resume record.

Domino reports `final_loss`, `base_loss`, `base_accuracy`, `accept_len`,
`base_accept_len`, `lambda_base` and the two `domino/*/walk_accepted_length`
ratios. DSpark reports its CE, L1 and confidence terms, per-position CE and
accuracy, the teacher statistics and `dspark/hard_label/walk_accepted_length`;
a draft without a confidence head omits the two confidence metrics. DSpine
reports `dspine/backbone_ce`, `backbone_l1`, `refinement_loss`,
`alignment_loss` and `candidate_coverage` on every step, from values its loss
already computes.

EAGLE3 reports the metrics of its wrapper too. On every step, from what its
loss computes: the accuracy of each depth (`acc_<depth>`) and of all depths
together (`acc`), and each depth's mean loss before its depth weight, as
`ploss_<depth>` and `kl_loss_<depth>` (`lk_loss_<depth>` for an LK token loss);
`kl_loss` or `lk_loss` is their weighted sum. D-PACE weighting, whose loss is
not a sum of depth means, reports no depth losses. A logging step adds the
expected acceptance of each depth, `acceptance_rate_<depth>` and
`expected_acceptance_<depth>`: the mean over the depth's supervised positions
of the probability mass the draft and the target share. `acceptance_rate` and
`expected_acceptance` are the mean over the depths. Evaluation reports
`eval/ploss_<depth>`, `eval/acceptance_rate_<depth>` and
`eval/expected_acceptance_<depth>`.

P-EAGLE reports, on a logging step, the correct and the supervised sampled
positions of each depth as `position_<depth>_acc_sum` and
`position_<depth>_acc_total`. The wrapper's `loss_sum`, `loss_total`,
`full_acc_sum` and `full_acc_total` repeated `loss` and `acc` and are no longer
logged.
