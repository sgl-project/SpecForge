# specforge-sglang-capture

An SGLang plugin that writes a target model's prefill hidden states straight
into Mooncake for SpecForge's disaggregated training and offline preparation. It requires an SGLang
build with these generic extension points:

- `--enable-return-aux-hidden-states` / `--return-aux-hidden-state-layer-ids`:
  aux hidden-state capture on a target without a draft. `--speculative-algorithm`
  only names the capture convention (EAGLE3, DFLASH or DSPARK); SGLang resets
  it, so no draft runs. The post-norm last hidden states are kept next to the
  aux concatenation.
- `ModelRunner.forward_observer`: reads each prefill's hidden states and hands
  them to the auxiliary-output path.
- `Scheduler.defer_response(req, completion)`: SGLang holds a finished
  request until its objects are written, then reads the completion on the
  scheduler thread before returning capture metadata. Cancelling one request
  does not cancel a shared write needed by other requests. It queues reclamation
  of that request's objects on the writer after publication, so a client cleanup
  that ran before the objects existed cannot leave them orphaned. Cleanup RPC
  failures are retried and logged if they persist.

## Install

This version requires SGLang's [aux-capture changes in PR #43449](https://github.com/sgl-project/sglang/pull/43449)
and the completion-based `defer_response` revision of
[PR #43450](https://github.com/sgl-project/sglang/pull/43450), or a branch containing
both. Install SGLang manually at commit
`c19e9c7d19a873498c4fee1d789596c1a2b6e6f0` on the `release/v1.0.0` branch; the released
0.5.23 wheel still lacks the forward observer, completion and auxiliary-capture
APIs required here.

The aux-capture API returns `last_hidden_states` after the final norm and
before LM-head-only scaling, including Inkling's muP division. The plugin
preserves those values; SpecForge folds `logits_mup_width_multiplier` into
its frozen target head. Older builds that return scaled states are unsupported;
upgrade the capture environment to a build with the required API.

The supported capture setup uses this SGLang revision with
Torch 2.14.1 and Transformers 5.19.0. SpecForge does not install SGLang as a
package dependency. They can run in the same environment;
the server remains a separate process. Separate environments are also supported
through `capture_servers[].python_executable`. The plugin itself does not import the main SpecForge package. Optional
`mtp_hidden` capture consumes SGLang's native
`--enable-return-mtp-hidden-states` output (`LogitsProcessorOutput.mtp_hidden_states`)
directly. See [DMTP training](../../docs/sections/concepts/DMTP.md#training)
for setup and the shifted `mtp_hidden` tensor contract. CI uses a separate `sf-capture` environment for
the live server. Both CI environments install the revision specified by
`SGLANG_COMMIT` in `.github/workflows/test.yaml`.

Install into the SGLang server's environment. The plugin declares no
dependencies, so the server's pins stay intact:

```bash
pip install --no-deps plugins/sglang-spec-capture
```

Install a Mooncake wheel compatible with the server's CUDA version separately.
For a live store test, it must provide both `mooncake.store` and the
`mooncake_master` executable (for example, `mooncake-transfer-engine-cuda13`
on CUDA 13).

Source installation requires the Rust toolchain pinned by SGLang, a C/C++
compiler, and CUDA development tools. An existing compatible SGLang server
environment can also be used.

For example, from the SpecForge checkout on a CUDA 13 host with the Rust,
C/C++ and CUDA build tools required by the pinned SGLang revision:

```bash
uv venv .venv -p 3.12
source .venv/bin/activate
uv pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
uv pip install wheel setuptools setuptools-rust setuptools-scm
uv pip install --no-build-isolation --prerelease=allow -e .
uv pip install --no-build-isolation --prerelease=allow \
  "sglang @ git+https://github.com/sgl-project/sglang.git@c19e9c7d19a873498c4fee1d789596c1a2b6e6f0#subdirectory=python"
uv pip install --no-deps plugins/sglang-spec-capture
uv pip install mooncake-transfer-engine-cuda13
```

The SGLang requirement uses the exact commit above; no cache refresh is forced. Rebuild
optional compiled training kernels against the installed Torch when upgrading.

SGLang discovers the plugin through the `sglang.srt.plugins` entry point. If
`SGLANG_PLUGINS` is set, it must include `specforge_spec_capture`.

## Launch a capture server

```bash
SPECFORGE_SPEC_CAPTURE=1 \
MOONCAKE_MASTER_SERVER_ADDR=127.0.0.1:50051 \
MOONCAKE_METADATA_SERVER=http://127.0.0.1:8080/metadata \
python -m sglang.launch_server --model-path <target> --skip-tokenizer-init \
  --chunked-prefill-size -1 \
  --speculative-algorithm DFLASH --enable-return-aux-hidden-states \
  --return-aux-hidden-state-layer-ids 1 16 31 46 61 \
  --return-hidden-states-mode full
```

The scheduler refuses to start if capture is enabled without
`--speculative-algorithm`, `--enable-return-aux-hidden-states`, and
`--return-hidden-states-mode full`. Chunked prefill (a positive
`--chunked-prefill-size`) is also supported: contiguous prefill chunks are
assembled per request on the writer rank before publication to Mooncake. For
long sequences on TCP/RDMA, prefer host staging
(`SGLANG_SPEC_CAPTURE_GPU_PUT=0`) so full assembled features live in host RAM
instead of GPU HBM (NVLink always stages on device).

SpecForge selects the plugin with `deployment.disaggregated.server_capture`.
The default, `auto`, finds it without configuration:

- Managed-local servers: while planning, SpecForge probes each capture
  server's Python. It selects the plugin when `specforge_sglang_capture`,
  `sglang.srt.model_executor.forward_observer` and
  `sglang.srt.managers.deferred_output` (with `ResponseCompletion`, the
  `defer_response` completion protocol) import. Otherwise startup fails with
  installation instructions. It renders the flags above and
  `SPECFORGE_SPEC_CAPTURE=1`. `specforge train --plan` shows the result.
- External servers: before the first request, the producer reads each
  server's `/server_info`. The enabled plugin adds `spec_capture_backend:
  plugin` to every scheduler's `internal_states`, together with
  `spec_capture_method` and `spec_capture_aux_layer_ids`. Offline preparation
  validates these fields before submitting prompts; reinstall this plugin on
  existing servers when updating the preparation client.

`server_capture: plugin`, or `DISAGG_SERVER_CAPTURE=plugin` when the config
leaves it at `auto`, skips detection.

For managed servers in a separate environment, set the server's Python
executable explicitly while launching SpecForge from its training environment:

```yaml
deployment:
  disaggregated:
    managed_local:
      capture_servers:
        - port: 32000
          cuda_visible_devices: ["0"]
          tp_size: 1
          python_executable: /path/to/sglang-venv/bin/python
```

## Requests

The producer sends `max_new_tokens=0` requests. Each one carries its spec as a
JSON string in `sampling_params.custom_params["spec_capture"]`:
`{store_id, sample_id, gen, replace, features, passthrough}`.

The response's `meta_info["spec_capture"]` holds `[result]`, where `result` is
`{sample_id, store_id, gen, aux_layer_ids, features: {name: {shape, dtype}}}`
or `{sample_id, error}`. Objects are stored at
`{store_id}/{sample_id}/g{gen}/{name}`.

### Media prompts

SGLang expands an audio, image or video placeholder after the request leaves
the client, so the client cannot size `passthrough` tensors. It sends the
rendered `text` with the media, and `expand_mask` instead of `passthrough`:

```json
{
  "unexpanded_input_ids": [1, 900, 50, 51],
  "unexpanded_loss_mask": [0, 0, 1, 1],
  "slots": [
    {
      "kind": "image",
      "span": [1, 2],
      "rule": {"placeholder_ids": [900], "prefix": [], "between": null, "suffix": []}
    }
  ],
  "max_length": 4096,
  "min_loss_tokens": 1,
  "min_anchor": 0,
  "anchor_span": 2,
  "features": {"input_ids": "input_ids", "loss_mask": "loss_mask"}
}
```

Each slot is a half-open span of the unexpanded prompt, and expands to one
region that matches `prefix run (between run)* suffix`. A run is a media
interval filled with one of `placeholder_ids`, and every listed ID must appear.
In a pattern, an integer matches that ID and a list matches one or more IDs
from it. `between: null` allows exactly one run. `features` may also name
`attention_mask`.

The plugin requires an exact ID match outside the regions, gives every region
loss zero, and writes the expanded IDs and mask with the hidden states. The
result then adds `num_tokens` and `valid_anchor_count`. Two other results write
nothing:

- `{sample_id, error, retryable: false}`: the request and the expanded prompt
  disagree, or the request is not supported. `mtp_hidden` is not supported.
- `{sample_id, skipped}`: the expanded sample is longer than `max_length`, has
  fewer than `min_loss_tokens`, or has no anchor with `anchor_span` consecutive
  supervised tokens from `min_anchor` on. The text before the first colon is a
  category, `too long` or `too little supervision`, that clients count by.

Servers with this support report `spec_capture_expand_mask: true` in
`/server_info`. Launch them without `--skip-tokenizer-init`, which SGLang needs
to accept `text`. Send each media prompt in its own request: SGLang fails a
whole batch when it cannot load one input or the prompt exceeds the context.

## SGLang-Omni

The plugin also captures from single-rank (`tp_size=1`), decoder-only speech
recognition pipelines of [SGLang-Omni](https://github.com/sgl-project/sglang-omni),
without changes to it. Install the plugin into SGLang-Omni's environment and
start the server through it:

```bash
python -m specforge_sglang_capture.omni_server --layer-ids 2,8,14,20,25 \
  serve --model-path Qwen/Qwen3-ASR-1.7B --port 30000 --mps off
```

Arguments after the capture options go to `sgl-omni`. The normal API remains
available, though the server runs eager without a draft, prefix cache, CUDA
graphs or `torch.compile` and captures full aux hidden states on every forward.
`GET /model_info` reports `spec_capture_reply_mask: true` for the stage. Set the
same `MOONCAKE_*` variables as for an SGLang capture server. When
`--admin-api-key` or `SGLANG_OMNI_ADMIN_KEY` is configured, `POST /spec_capture`
requires the same `Authorization: Bearer <key>` header as `/model_info`.

`POST /spec_capture` captures one clip:

```json
{
  "audio": "/data/clip.wav",
  "language": "English",
  "prompt": "SpecForge, DFlash",
  "reply": "Hello.",
  "spec_capture": {
    "store_id": "...", "sample_id": "...", "gen": 1, "replace": false,
    "features": {"aux": "hidden_states"},
    "reply_mask": {
      "max_length": 2048, "min_loss_tokens": 2, "min_anchor": 0, "anchor_span": 2,
      "features": {"input_ids": "input_ids", "loss_mask": "loss_mask"}
    }
  }
}
```

- `language` and `prompt` mean the same as in `/v1/audio/transcriptions`. The
  pipeline builds the prompt from them, so capture and serving use the same one.
- Without `reply`, the server transcribes the clip greedily first and captures
  those exact tokens (skipping clips whose greedy transcription hits
  `max_new_tokens`). An explicit `reply` must be the exact continuation after
  the pipeline's prompt (for example, `Qwen3-ASR` puts
  `language English<asr_text>` in the prompt when `language` is set and
  generates it in the reply when `language` is omitted), followed by the end
  token.
- The loss mask covers the reply only. The result has the same fields as for a
  [media prompt](#media-prompts), including `skipped`.
- Clips longer than the pipeline's `max_audio_clip_s` are skipped, because the
  server would split them.

This works for single-rank decoder-only pipelines whose stage is built by
SGLang-Omni's `AsrEngineBuilder` and takes only audio (`Whisper` and other
encoder-decoder pipelines are rejected at startup). Qwen3-ASR-1.7B,
Fun-ASR-Nano-2512 and ARK-ASR-3B were checked. It relies on SGLang-Omni's
internals and was tested with commit `cb19f90`. The server refuses to start when
a method it needs is missing.

## Prefix reuse

For a fixed text target with unchunked prefill,
`deployment.disaggregated.server_capture_prefix_cache` defaults to `auto`.
Set it to `true` to require prefix reuse (failing fast if the capture layout or
server lacks prefix capacity) or `false` to force full prefill. Give each
capture server a positive `SGLANG_SPEC_CAPTURE_PREFIX_CACHE_BYTES` budget (or
`capture_servers[].prefix_cache_bytes` under `managed_local` with
`model.sglang_disable_radix_cache: false`) and reserve that device memory below
`--mem-fraction-static`. When `SGLANG_SPEC_CAPTURE_PREFIX_CACHE_BYTES` is unset
or `0`, the plugin registers zero hooks on `UnifiedRadixCache`. When enabled,
the budget must hold at least one radix page of aux and last hidden states, and
the writer allocates hidden buffers only for the artifacts requested by the run
(`aux` only or `aux` + `last_hidden`). Each producer adapter uses its own radix
namespace.

`auto` samples up to 512 prepared prompts in deterministic random order. It
approximates lease assignment across endpoints and estimates reusable full
pages in a history capped at 64K tokens and the advertised hidden capacity per
scheduler. It enables endpoints with at least 5% estimated reuse.

The plugin coordinates admission with SGLang's on-device unified radix cache.
It keeps hidden rows outside the radix tree, indexed by the KV page slots
published by the cache. When the hidden pool needs space, SGLang's eviction
policy selects KV pages and the plugin releases the corresponding hidden
slots. Evicting KV for allocator pressure and resetting the tree also release
their hidden slots. A capture request uses only the longest prefix available
in both caches, determined before prefill. The store receives full-length
tensors, and an unexpected missing hidden prefix still triggers one cold retry.

Servers without a supported on-device unified cache or enough budget use full
prefill. Host/external KV tiers, recurrent-state caches, pipeline parallelism,
and multimodal or custom-input captures use the full-prefill path. Chunked
prefill and native MTP hidden capture use the existing capture path without
prefix reuse. Lease retries also use full prefill.

## Ascend NPU notes

The plugin follows the model runner's actual device instead of CUDA-only
detection; see the
[Ascend NPU tutorial](https://github.com/sgl-project/SpecForge/blob/main/docs/sections/basic_usage/Ascend/ascend_npu.md#3-online-training-external-capture-server)
for a complete launch recipe.

- Publication on NPU uses host staging in auto mode. Only TCP has been
  validated; RDMA host publication is available but unvalidated. An explicit
  `SGLANG_SPEC_CAPTURE_GPU_PUT=1` or `MOONCAKE_PROTOCOL=nvlink` / `nvlink_intra`
  is rejected at install time on a non-CUDA runner instead of failing inside the
  first capture. Explicit `GPU_PUT=1` on CUDA-type devices (ROCm included) keeps
  its previous behavior.
- With `mooncake-transfer-engine-npu`, set `MC_FORCE_TCP=1` together with
  `MOONCAKE_PROTOCOL=tcp` when starting external capture servers by hand
  (`specforge train` sets it automatically for managed-local and trainer roles
  on Ascend TCP). Protocol selection alone can still initialize the Ascend
  transport and attempt host-buffer registration.
- The Ascend CPU-segment mount (`setup(0, 0)` +
  `allocate_and_mount_segment(size, protocol, "cpu")`) is built into the sink;
  no source patch is needed.
- The sink writer thread binds its NPU device context before Mooncake
  `setup()`. The device comes from the model runner; when its device string
  has no index (e.g. `device="npu"` with a separate `gpu_id`), the logical
  card is filled from `gpu_id`, never defaulted to card 0.
- On 910B3, GDN hybrid models need `SGLANG_MAMBA_SSM_DTYPE=bfloat16`. Keep the
  Ascend toolkit paths on `PYTHONPATH` (prepend, never overwrite) when graph
  paths import the CANN `acl` module.
- Validated on 8x 910B3 with Qwen3.5-4B + DFlash at TP1/TP2; EAGLE3/DSPARK
  routes are not yet gated on NPU.

## NVLink Arena (`nvlink` and `nvlink_intra`)

`MOONCAKE_PROTOCOL=nvlink` (multi-node MNNVL on GB200/GB300 NVL72) and
`MOONCAKE_PROTOCOL=nvlink_intra` (single-node intra-host NVLink via CUDA IPC)
move captures from GPU to GPU without the Mooncake store. The sink copies
captures into one arena that the TransferEngine allocates on the writer GPU
(fabric memory for `nvlink`, or CUDA IPC-managed memory for `nvlink_intra`),
on the first capture. Its size comes from the required
`SGLANG_SPEC_CAPTURE_ARENA_BYTES`, which the scheduler checks at
startup. Reserve that much HBM below `--mem-fraction-static`.

Each sample result adds `"arena": {"session", "control"}` and gives every
feature its `"address"` in that arena. Clients read objects directly over NVLink
from `session` and free them by writing JSON key lists, one per line, to the
`control` TCP endpoint (`SGLANG_SPEC_CAPTURE_CONTROL_PORT`, ephemeral by
default). `/server_info` publishes `spec_capture_control` before any GPU
memory is allocated, so clients can still clean up after an abandoned capture.

Only the writer thread touches the arena; it reads pending frees before
allocating, so cleanup does not compete with the scheduler for the GIL. When a
batch does not fit, all its objects share one 30 s allocation deadline. On
timeout, the writer finishes queued copies and releases objects placed by that
batch before reporting failure.

Both NVLink transports publish device tensors only, so
`SGLANG_SPEC_CAPTURE_GPU_PUT=0` and `MC_FORCE_TCP` are rejected, and trainers
must set `deployment.disaggregated.receive_buffers=cuda` and
`runtime.resident_high_watermark_bytes`. Note that `receive_buffers=cuda` keeps
a per-rank device receive pool bounded by
`deployment.disaggregated.receive_pool_bytes` (default `8 GiB` per trainer GPU)
in addition to each capture server's `SGLANG_SPEC_CAPTURE_ARENA_BYTES`.

- `MOONCAKE_PROTOCOL=nvlink` requires a Mooncake build with `USE_MNNVL` (the
  aarch64 CUDA wheels), an IMEX channel in the container, `MC_FORCE_MNNVL=1` on
  hosts with RDMA NICs (otherwise Mooncake installs its RDMA transport), and
  `MC_INTRANODE_NVLINK` unset.
- `MOONCAKE_PROTOCOL=nvlink_intra` requires single-node online capture and
  training (`deployment.trainer.nnodes=1`), a Mooncake build with
  `USE_INTRA_NVLINK`, `MC_INTRANODE_NVLINK=1`, and `MC_FORCE_MNNVL` unset. When
  external capture servers and trainers run in separate containers on the same
  host, they must share a PID namespace (e.g. `docker run --pid=host` or
  Kubernetes `shareProcessNamespace: true`) because CUDA IPC handles embed the
  exporter's PID.

## Environment

| Variable | Meaning |
|---|---|
| `SPECFORGE_SPEC_CAPTURE=1` | Enable the plugin (otherwise it does nothing). Native `mtp_hidden` capture is controlled by SGLang's `--enable-return-mtp-hidden-states` flag (with `--disable-radix-cache`). |
| `SGLANG_SPEC_CAPTURE_GPU_PUT` | `1`: publish device tensors (needs RDMA). `0`: publish from pinned host memory. Unset: device on RDMA+CUDA or NVLink, host otherwise. |
| `SGLANG_SPEC_CAPTURE_MAX_PENDING_BATCHES` | Scheduler batches the writer may hold (default 2). |
| `SGLANG_SPEC_CAPTURE_PREFIX_CACHE_BYTES` | Device-memory byte budget for hidden-state prefix reuse (`0` or unset disables radix-cache hooks completely). |
| `SGLANG_SPEC_CAPTURE_TIMING=1` | Log per-batch publish timings. |
| `SGLANG_SPEC_CAPTURE_ARENA_BYTES` | Arena size in bytes. Required with `MOONCAKE_PROTOCOL=nvlink` or `nvlink_intra`. |
| `SGLANG_SPEC_CAPTURE_CONTROL_PORT` | Port of the NVLink free endpoint (default: ephemeral). |
| `MOONCAKE_*` | Mooncake client settings. |
