# DMTP

## Overview

DMTP combines native multi-token prediction (MTP) with parallel drafting
from the DFlash family. The parallel draft can use DFlash, DFlash2, or
another DFlash-family variant. Native MTP proposes the first candidate, T1;
the parallel draft uses that candidate and its MTP representation to propose
the rest of the block. The target verifies the combined proposals.

The motivation is the accepted-prefix rule: if the first proposal is rejected,
the rest of the block cannot be committed in that round. A target model's
pretrained MTP module can provide a useful first proposal, while a small
parallel draft provides a longer continuation at low additional drafting cost.
DMTP combines these roles and passes the MTP predictor representation to the
parallel draft. Its benefit depends on the target's MTP quality and the cost
of the extra MTP step.

Start with [speculative decoding](./speculative_decoding.md) for the common
verification procedure. [DFlash2](./DFlash2.md) describes one of the parallel
draft architectures that can be used inside DMTP.

[Method blog](https://sylvan820.github.io/D-MTP/) ·
[Training implementation](https://github.com/sgl-project/SpecForge/tree/feat/dmtp-plugin) ·
[Inference implementation](https://github.com/Sylvan820/sglang-dmtp/tree/dmtp-qsa-four-slot-20261113) ·
[SGLang PR #50270](https://github.com/sgl-project/sglang/pull/50270)

## How it works?

![Official dual-anchor DMTP architecture: native MTP proposes T1 and its predictor state conditions the parallel draft through a residual added to T1's embedding.](/diagrams/dmtp-official-architecture.svg)

<p align="center"><em>Source: <a href="https://sylvan820.github.io/D-MTP/">the official DMTP blog, Figure 2</a>. The diagram illustrates dual-anchor residual conditioning; the conditioning adapter and proposal layout are checkpoint-specific.</em></p>

Let A be the last emitted token and T1 the next candidate. One round proceeds
as follows:

1. **Run native MTP once.** Given the aligned target state and token input,
   MTP predicts T1. Retain the hidden representation that produced T1.
2. **Condition the parallel draft.** Provide T1 and its predictor state along
   with the normal target-context features. In the released residual adapters,
   the conditioning update is added only to T1's token embedding.
3. **Draft the remaining positions.** A DFlash-family model predicts the
   continuation in parallel. In the 27B release, `[A, T1, MASK × 6]` yields
   seven proposals: T1 from MTP and six from DFlash2. A is already emitted and
   is not a new proposal.
4. **Verify the combined block.** The target applies the runtime's speculative
   verification rules. Commit the accepted prefix and correction or bonus
   token, update caches, and repeat from the new verified context.

### Why pass both a token and a hidden state?

T1 identifies the concrete first candidate. The MTP predictor state also
contains information useful for continuing after it. The residual interface
can be written schematically as

$$
\widetilde e_{T1}=e_{T1}+f(e_{T1},\operatorname{stopgrad}(h_{\mathrm{MTP}})).
$$

The function `f` is checkpoint-specific. It can project the MTP state through
a low-rank network or combine separately normalized token and MTP features.
The original token embedding remains available through the residual path.
The released variants below use these different adapters.

Correct alignment matters: the predictor state for T1 is the state that
generated T1, not the state obtained after consuming T1. The target context
must also stop at the boundary expected by the checkpoint. These interfaces
affect what the draft can read, so they belong to the training and serving
contract rather than being interchangeable tensor shapes.

## Training

The target and native MTP remain frozen while the parallel draft and its
conditioning adapter are trained. In the released checkpoints, T1 is taken
from the training sequence; at inference it is proposed by native MTP.
The unknown continuation positions receive draft prediction supervision.
The MTP predictor state is detached, so the draft loss does not fine-tune
the target's MTP module.

### Capture contract

The optional `mtp_hidden` server artifact is stored under the canonical
`mtp_hidden_states` feature key with shape `[1, sequence_length, hidden_size]`.
Its shifted alignment is:

```text
mtp_hidden_states[a] = MTP(input_ids[a], target_last_hidden[a - 1], causal MTP history)
T1                   = input_ids[a + 1]
```

- Captured tensors are taken after the native MTP final RMSNorm, before `lm_head`.
- Row `0` is zero padding and is never selected as a training anchor.
- Target context visible to a block ends before anchor `a` (`context_end_offset = -1`).
- Native MTP uses SGLang's shifted-prefill positions (`0 .. L - 2` for rows `1 .. L - 1`)
  and retains causal history across the entire single-document request.
- Multimodal capture and packed multi-document requests are not supported.

The capture plugin executes `FrozenMTPCapture` (backed by canonical
`MTPDraftModel` and selective safetensors loading) inside `CaptureObserver`
after target prefill. It does not enable speculative decoding or modify SGLang
source files, and drops `lm_head` before loading weights to avoid unnecessary
GPU memory overhead.

### Capture server setup

Install the plugin and SpecForge (`--no-deps`) in the SGLang capture environment
so the server's Torch/SGLang pins remain intact:

```bash
pip install --no-deps plugins/sglang-spec-capture
pip install --no-deps -e .
```

Launch the target server with `SPECFORGE_SPEC_CAPTURE=1` and
`SPECFORGE_MTP_MODEL_PATH` pointing to the same unquantized dense Qwen3.5/3.6
checkpoint as `--model-path` (in `managed_local` mode, the SpecForge launcher
sets `SPECFORGE_MTP_MODEL_PATH` automatically):

```bash
export SGLANG_PLUGINS=specforge_spec_capture
export SPECFORGE_SPEC_CAPTURE=1
export SPECFORGE_MTP_MODEL_PATH=/path/to/Qwen3.6-27B
export MOONCAKE_MASTER_SERVER_ADDR=127.0.0.1:35551
export MOONCAKE_METADATA_SERVER=http://127.0.0.1:35880/metadata
export MOONCAKE_LOCAL_HOSTNAME=127.0.0.1
export MOONCAKE_PROTOCOL=tcp

python -m sglang.launch_server \
  --model-path /path/to/Qwen3.6-27B \
  --speculative-algorithm DFLASH \
  --enable-return-aux-hidden-states \
  --return-aux-hidden-state-layer-ids 1 16 31 46 61 \
  --return-hidden-states-mode full \
  --chunked-prefill-size -1 \
  --port 30000
```

When enabled, `/server_info` advertises `spec_capture_mtp_hidden: true`.

### Online disaggregated training

Run canonical `specforge train` against the capture server using the bundled
preset (`specforge/config/draft/presets/qwen3.6-27b-dmtp.yaml`) and example
configuration (`examples/configs/online/disaggregated/external/qwen3.6-27b-dmtp.yaml`):

```bash
specforge train -c examples/configs/online/disaggregated/external/qwen3.6-27b-dmtp.yaml
```

### Offline preparation and training

DMTP uses the standard `scripts/prepare_hidden_states.py` entrypoint with a
DMTP draft preset. Each saved `.ckpt` record contains `input_ids`, `loss_mask`,
`hidden_states`, and `mtp_hidden_states`:

```bash
python scripts/prepare_hidden_states.py \
  --target-model-path /path/to/Qwen3.6-27B \
  --draft specforge/config/draft/presets/qwen3.6-27b-dmtp.yaml \
  --data-path ./cache/dataset/nemotron_v2_train.jsonl \
  --output-path ./cache/hidden_states/qwen3.6-27b-dmtp \
  --chat-template qwen3.5 \
  --max-length 4096 \
  --server-urls http://127.0.0.1:30000
```

Then train offline with `specforge train` pointing `data.hidden_states_path` at
`./cache/hidden_states/qwen3.6-27b-dmtp` and `draft` at
`specforge/config/draft/presets/qwen3.6-27b-dmtp.yaml`.

### Dual-anchor DFlash2 training with a low-rank residual

`DMTPResidualDraftModel` adds a separate DFlash2 training path. The existing
`DMTPDraftModel` remains single-anchor with direct token/hidden fusion.
The residual variant uses `[A, T1, MASK x 6]`, where T1 is the ground-truth
next token during training. Only slots T2 through T7 receive token and
selector supervision. Its T1 input is

```text
E(T1) + W_up W_down RMS(stopgrad(h_MTP))
```

RMS is parameter-free and computed in FP32 with epsilon `1e-6`. The default
rank is 256. `W_down` uses the draft initializer (`std=0.02` in the preset)
and `W_up` is zero-initialized. There is no activation between the two
projections. A, MASK embeddings, target-context processing, DFlash2
convolutions, and the selector are retained. The target and native MTP stay
frozen while the draft, selector, and residual train together.

The capture contract above is unchanged: for anchor `a`, read
`mtp_hidden_states[a]`, which predicts `input_ids[a+1]`. Target context ends
before A. This differs from a native Megatron array that stores the same MTP
predictor state at `a-1`; do not shift already-captured features a second time.
Training diagnostics describe the teacher-forced suffix, not end-to-end
acceptance of an MTP-sampled T1.

The Qwen3.8-27B preset keeps the DFlash2 2048-token sliding window, five draft
layers, kernel-size-2/group-size-16 convolutions, and rank-256/top-16 selector:

```bash
specforge train -c examples/configs/offline/colocated/qwen3.8-27b-dmtp-residual.yaml
```

Set the target, feature, and checkpoint paths first. The example warm-starts
from a **canonical DFlash2 checkpoint** via `initialization.weights_from`,
preserving its backbone, convolutions, context projection, and selector;
only `mtp_residual` is new. Convert an older public DFlash2 artifact first:

```bash
python scripts/convert_legacy_checkpoint.py \
  --checkpoint /path/to/public-dflash2 \
  --target-model /path/to/Qwen3.8-27B \
  --output-dir /path/to/canonical-dflash2
```

The example uses 32K features, global batch 64 on eight trainers, 3634 steps,
LR `1e-4`, about 100 warmup steps, and the standard DFlash2 token/selector
losses. It is a training configuration, not a reproduced quality result.
Online disaggregated training can use the same draft preset with the capture
setup above, subject to the capture backend's existing model restrictions.
This addition does not add DMTP speculative serving or SGLang checkpoint
export; use a runtime that implements the matching dual-anchor residual.

## Inference

DMTP adds an MTP step before parallel drafting. The runtime must coordinate
the two proposal sources, use the corresponding proposal distributions for
exact sampling, and commit or roll back their cache state after verification.
An ordinary DFlash worker does not acquire this behavior merely by loading
DMTP draft weights.

Performance should be measured over the entire cycle, including MTP, parallel
drafting, selection, target verification, and cache management. Improving T1's
acceptance can help later candidates become usable, but does not by itself
guarantee higher throughput. Sampling settings, concurrency, and the model's
native MTP implementation all affect the result.

## Using DMTP in SpecForge

Follow the training workflow above for online or offline DMTP training,
and use a checkpoint-compatible serving implementation for inference. The
following release details identify the two published drafts and their
runtime requirements.

### Checkpoints

The two checkpoints released here use DFlash2 as their parallel drafting
component.

| Target | Draft checkpoint | Draft parameters | T1 conditioning |
| --- | --- | --- | --- |
| [Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) | [Piggy12/Qwen3.6-27B-DMTP](https://huggingface.co/Piggy12/Qwen3.6-27B-DMTP) | 1.167B | Rank-256 residual network over the MTP representation |
| [Qwen3.8-Flash-Next (120B)](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | [Piggy12/Qwen3.8-next-120b-dmtp](https://huggingface.co/Piggy12/Qwen3.8-next-120b-dmtp) | 616.2M | Projection of separately normalized T1 embedding and MTP representation, concatenated |

Both repositories contain BF16 draft weights. Supply the matching target,
its native MTP module, and shared embedding and language-model head separately.
The conditioning residual is added to the T1 embedding. The two checkpoints
use different adapters and are not interchangeable.

The 120B draft was continued from
[incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2).
Its released step-7000 export has passed artifact checks; GPU generation
validation remains pending according to its model card.

### Qwen3.6-27B acceptance results

The [27B model card](https://huggingface.co/Piggy12/Qwen3.6-27B-DMTP#evaluation)
compares DMTP with a DFlash2 baseline under the same training configuration.
Both use token-level rejection sampling, seven proposals per verification
round, TP4, concurrency up to 32, and temperature 1. Each task uses 64 fixed
inputs. See the card for the full evaluation settings.

| Task | DFlash2 | DMTP |
| --- | ---: | ---: |
| Code | 3.9621 | 4.6022 |
| Math | 4.2909 | 4.8871 |
| MT-Bench | 4.0044 | 4.1826 |
| Agent | 3.8197 | 4.6871 |
| SWE | 2.9273 | 3.9427 |
| Long-horizon | 3.1929 | 4.3310 |

The metric is tokens advanced per verification round:
`1 + total accepted draft tokens / total verification rounds`.
These are acceptance results, not task accuracy or throughput measurements.
They are reported separately from the SpecBundle throughput dashboard.

### Serving

Use a DMTP-aware runtime with the adapter matching the checkpoint. For 27B,
follow the reference launch command in the
[model card](https://huggingface.co/Piggy12/Qwen3.6-27B-DMTP#quick-start) or its
[serve_dmtp.sh](https://huggingface.co/Piggy12/Qwen3.6-27B-DMTP/blob/main/serve_dmtp.sh).
That reference uses the implementation
[branch](https://github.com/Sylvan820/sglang-dmtp/tree/feat/dmtp-upstream-20261113)
and enables `SGLANG_DMTP_T1_RESIDUAL=1`.

For 120B, follow its
[model card](https://huggingface.co/Piggy12/Qwen3.8-next-120b-dmtp#quick-start)
and the implementation
[branch](https://github.com/Sylvan820/sglang-dmtp/tree/dmtp-qsa-four-slot-20261113). It additionally
requires the architecture-specific HC/QSA adapter. Its configuration defines
its own query-slot and proposal layout; do not reuse the 27B launch settings.

These release-specific serving paths do not establish support in an
unmodified SGLang release or in SpecForge's canonical SGLang exporter.
See [training and export](../basic_usage/training.md) for the current exporter
support. Inference performance is still being optimized; consult the model
cards for runtime requirements and validation status.
