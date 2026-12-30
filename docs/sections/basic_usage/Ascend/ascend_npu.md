# Ascend NPU Tutorial

This is an end-to-end tutorial for running SpecForge on Ascend NPU hosts. It
walks through **installation → data preparation → online disaggregated training
with external services → the managed-local full stack → split multi-node
roles**, using Qwen3.5-4B DFlash as the running example. Validated on a 16-card
A3 (64GB) host.

---

## 1. Installation

You need an Ascend host with the driver, CANN, and a `torch_npu`-enabled
PyTorch already installed, plus an NPU-compatible SGLang `main` build with
the capture extension APIs described below. Then install
SpecForge without touching that stack:

```bash
git clone https://github.com/sgl-project/SpecForge.git
cd SpecForge
python -m pip install -e . --no-deps
```

`--no-deps` keeps pip from pulling CUDA wheels over the working NPU
torch/sglang. If a later step reports a missing lightweight dependency, install
just that package, also with `--no-deps`.

`liger-kernel` is not needed: on NPU, DFlash drafts keep the native
RMSNorm/SwiGLU (`model.use_liger_kernel` resolves to off). Liger's Ascend
backend is not validated in SpecForge; an explicit `model.use_liger_kernel:
true` tries it and logs a warning.

### Install the SGLang capture plugin (online and offline preparation)

Use an Ascend-compatible SGLang build with the generic extension APIs required
by [the plugin guide](https://github.com/sgl-project/SpecForge/blob/main/plugins/sglang-spec-capture/README.md):

```bash
python -m pip install --no-deps plugins/sglang-spec-capture
export SPECFORGE_SPEC_CAPTURE=1
```

Release 0.5.23 lacks the required capture APIs. The plugin handles Ascend's CPU
segment mount directly. Offline training from
existing feature files needs no capture service.

### Device visibility on Ascend

Ascend selects devices through `ASCEND_RT_VISIBLE_DEVICES`, and the driver
rejects an *empty* value — hiding devices from a process means **unsetting**
the variable, not setting it to `""`. SpecForge handles this internally: device
ordinals from the config are injected through `CUDA_VISIBLE_DEVICES` on CUDA
hosts and `ASCEND_RT_VISIBLE_DEVICES` on Ascend hosts, and a "hide all devices"
role unsets the variable. You only need to export the visible set once for the
supervisor:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
```

Two more environment settings are recommended for long online runs:

```bash
export HCCL_CONNECT_TIMEOUT=7200 HCCL_EXEC_TIMEOUT=7200
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
```

### Attention backends on Ascend

The external and managed-local DFlash NPU recipes default to
`auto`. On 910C the standard 512-anchor recipe automatically builds and
caches the [AscendC merge kernel](#ascendc-merge-on-910c) on first use.
Source the CANN toolkit environment before training. To require AscendC explicitly, run

```bash
specforge train -c examples/configs/online/disaggregated/external/qwen3.5-4b-dflash-npu.yaml \
  training.attention_backend=ascend_dflash
```

Leave `model.use_split_context_attention` unset. That option controls Flex.
The trainer runs native FA over the shared prefix and each draft block.
AscendC merges both outputs and their softmax statistics. Backward uses
the merged values for both calls to `npu_fusion_attention_grad`.
For blocks of 1–128 tokens and up to 65,536 context rows, the AscendC backend
uses Triton-Ascend by default to combine padding, prefix bounds, the context
window and empty-row handling. Masks with at least 2^31 elements, oversized
windows and unsupported shapes use PyTorch. The 16-token path up to 4096
context rows retains its specialized kernel for noncausal full attention.
Longer prefixes use tiled construction. The prefix mask scales with
batch × draft length × prefix width. Grouped sliding-window attention uses
the gathered width. Other paths use the full context length.
The first use includes JIT compilation. If the NPU backend is unavailable or compilation
fails, training stops with a diagnostic. Install Triton-Ascend matching the
training environment. We tested Torch 2.10.0, torch-npu 2.10.0.post7 and CANN
9.2.1 with `python -m pip install triton-ascend==3.6.0.post3`. To keep native
FA and build masks with PyTorch, set `SPECFORGE_ASCEND_MASK=torch`.

Use DFlash or DFlash2 ContextBlocks with equal Q/K/V head widths of 64 or
128, BF16 or FP16, and zero attention dropout. Causal layers and sliding
windows apply to both branches using logical token positions. A window of
W keeps distances strictly below W, with future keys excluded on causal
layers. The standard draft input builder provides contiguous positions
within each block and zero-based prefix keys. Other layouts use explicit
position comparisons.

On 910C, auto selects AscendC for 32–64 query heads
and 4,096–65,536 draft query slots per sample, including padding, with block sizes
up to 128. For 32 heads, 16-token blocks and at least 1,024 context rows,
the lower threshold is 2,048 slots. Auto also checks that the batch-wide
padded query count times the query head count times 128 is below 2³¹.
On NVIDIA CUDA, `auto` selects `flex_attention` and follows the same
`model.use_split_context_attention` and checkpoint settings as explicit Flex.
Other devices (including ROCm), unsupported Ascend shapes and layers with
attention dropout use SDPA. A build or load failure
raises an error when AscendC is selected. SDPA materializes a
dense mask, so check memory before using it on very long contexts.

For noncausal dense DFlash, the backend bounds prefix FA using the anchor
end positions. Long prefixes can use two block-aligned query groups or
reshape GQA replicas into additional rows. The latter increases mask memory.
Sliding-window layers retain their existing window planner.

For offline EAGLE3 and EAGLE3.1
training, `usp` can split one sequence across several NPUs. The Ascend path
uses HCCL for Ulysses all-to-all and Ring send/receive, and
`torch_npu.npu_fusion_attention` for local attention blocks. It requires
the matching CANN and torch_npu installation. It runs independently of
Yunchang and CUDA FlashAttention.

For example, set `TARGET`, `FEATURES` and `VOCAB_MAP` to the target
snapshot, offline EAGLE3 capture directory and matching draft vocabulary
map. Run from the repository root with four allocated chip logic IDs:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 SPECFORGE_DEVICE=npu \
specforge train -c examples/configs/offline/colocated/qwen3-8b-eagle3.yaml \
  "model.target_model_path=$TARGET" "model.vocab_mapping_path=$VOCAB_MAP" \
  "data.hidden_states_path=$FEATURES" data.max_length=16384 \
  training.attention_backend=usp training.batch_size=1 \
  training.sp_ulysses_size=2 training.sp_ring_size=2 \
  deployment.trainer.nproc_per_node=4
```

The product of the two SP sizes is the number of devices per sequence.
Ulysses exchanges contiguous position ranges for query-head partitions.
The query head count must be divisible by the Ulysses size. Ring peers
circulate the causal prefix K/V while computing attention on the current
block. Later EAGLE rollout branches attend to the same anchor and their
K/V stays local to the corresponding position. Each shard retains the
lookahead needed to align the next tokens and teacher features across its
right boundary.

Use a single unpacked, right-padded sequence per microbatch, full causal
attention and zero attention dropout. The trainer multiplies the configured
accumulation steps by the SP size for USP. Account for that factor when
comparing global batches with SDPA. This path covers the EAGLE3 objective;
DFlash and DSpark retain their existing trainer backends.

On 64 GiB 910B3 devices with CANN 9.1.0 and torch_npu 2.10.0.post6,
the Qwen3-30B-A3B-Instruct-2507 EAGLE3.1 draft completed optimizer updates
on an unpadded 65,536-token offline capture in BF16. With three rollout
depths, loss projection chunks of 512 positions and four logical sequences
per update, peak allocated memory was 25.48 GiB per device for Ulysses 2
and 15.30 GiB for Ulysses 2 × Ring 2. Single-device SDPA ran out of memory
on that capture.

For the **capture server**, the recipes set `model.sglang_attention_backend:
ascend`. If a config leaves it at the flashinfer default, the launcher falls
back to `ascend` automatically on Ascend hosts (flashinfer does not exist
there).

---

## 2. Data preparation

Data preparation is platform independent. From the repository root:

```bash
python scripts/prepare_data.py --dataset sharegpt
```

This writes `./cache/dataset/sharegpt_train.jsonl`. For custom datasets and
target-model regeneration, see the [Data Preparation](../data_preparation.md)
guide.

---

## 3. Online training (external capture server)

Online training is always **disaggregated**: a producer drives prompts through
a SGLang capture server, features stream through Mooncake, and a
consumer trains the draft. The checked-in
[`qwen3.5-4b-dflash-npu.yaml`](https://github.com/sgl-project/SpecForge/blob/main/examples/configs/online/disaggregated/external/qwen3.5-4b-dflash-npu.yaml)
recipe targets an externally started capture server.

### Step 1: Start Mooncake and the capture server

```bash
mooncake_master --enable_http_metadata_server=true \
  --rpc_port=35551 --http_metadata_server_port=35880 \
  --metrics_port=35903 --enable_metric_reporting=false &
```

Start the plugin-enabled capture server on NPU 0. The `--return-aux-hidden-state-layer-ids`
must match the draft's `target_layer_ids` — for DFlash these come from
`specforge/config/draft/presets/qwen3.5-4b-dflash.yaml`: `1 8 15 22 29`. A mismatch produces zero
features with no error:

```bash
ASCEND_RT_VISIBLE_DEVICES=0 \
MOONCAKE_LOCAL_HOSTNAME=127.0.0.1 \
MOONCAKE_METADATA_SERVER=http://127.0.0.1:35880/metadata \
MOONCAKE_MASTER_SERVER_ADDR=127.0.0.1:35551 \
MOONCAKE_PROTOCOL=tcp \
MC_FORCE_TCP=1 \
SGLANG_MAMBA_SSM_DTYPE=bfloat16 \
MOONCAKE_GLOBAL_SEGMENT_SIZE=$((32<<30)) \
SPECFORGE_SPEC_CAPTURE=1 \
python -m sglang.launch_server \
  --model-path Qwen/Qwen3.5-4B \
  --trust-remote-code \
  --skip-tokenizer-init \
  --tp-size 1 \
  --mem-fraction-static 0.8 \
  --attention-backend ascend \
  --chunked-prefill-size -1 \
  --enable-return-aux-hidden-states --return-hidden-states-mode full --speculative-algorithm DFLASH \
  --return-aux-hidden-state-layer-ids 1 8 15 22 29 \
  --host 127.0.0.1 --port 30000 &
```

Wait for `curl --fail http://127.0.0.1:30000/health` to return 200.

### Step 2: Launch training

On the remaining NPUs:

```bash
ASCEND_RT_VISIBLE_DEVICES=1,2,3,4,5,6,7,8 \
MC_FORCE_TCP=1 \
specforge train -c examples/configs/online/disaggregated/external/qwen3.5-4b-dflash-npu.yaml
```

Before rerunning, clear stale control state:
`rm -rf outputs/qwen3.5-4b-dflash-npu-online`.

### Success criteria

- Producer log ends with `prompts_failed=0`.
- Consumer prints `step N: {...loss..., acc...}` lines and no
  `could not drain` error at teardown.
- If the capture producer dies with `ACL_ERROR_RT_CONTEXT_NULL` (107002), the
  installed SpecForge predates the NPU transport bind — upgrade past #722.

### Example 1: Train an EAGLE3.1 draft on three Ascend 910B3 devices

**Prepare the inputs.** The tested environment used CANN/HCCL 9.1.0,
torch_npu 2.10.0.post6 and SGLang `c757c4bb`. Set `TARGET_MODEL` to the local
`Qwen/Qwen3-30B-A3B-Instruct-2507` snapshot (`0d7cf239`) and `RUN_BASE` to a
fresh output directory. Set `DATA` to a directory containing eight pretokenized
ShareGPT examples in `train.jsonl` (each with `input_ids` and `loss_mask`) and
the matching `vocab.pt`. The vocabulary map can be built from the tokenized
dataset with `generate_vocab_mapping_file` in `specforge/data/preprocessing.py`.

**Capture target features.** Start Mooncake as in step 1 above. On two 64 GiB
910B3 devices (logic IDs 0 and 1), start the TP2 server with layers 1, 23 and 44
from the EAGLE3.1 preset:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 SPECFORGE_SPEC_CAPTURE=1 \
MOONCAKE_LOCAL_HOSTNAME=127.0.0.1 MOONCAKE_PROTOCOL=tcp MC_FORCE_TCP=1 \
MOONCAKE_METADATA_SERVER=http://127.0.0.1:35880/metadata \
MOONCAKE_MASTER_SERVER_ADDR=127.0.0.1:35551 \
MOONCAKE_GLOBAL_SEGMENT_SIZE=1073741824 SGLANG_SPEC_CAPTURE_GPU_PUT=0 \
python -m sglang.launch_server --model-path "$TARGET_MODEL" \
  --device npu --dtype bfloat16 --tp-size 2 --attention-backend ascend \
  --skip-tokenizer-init --context-length 1024 --max-running-requests 1 \
  --mem-fraction-static 0.8 --chunked-prefill-size -1 --disable-radix-cache \
  --disable-cuda-graph --enable-return-aux-hidden-states \
  --return-hidden-states-mode full --speculative-algorithm EAGLE3 \
  --return-aux-hidden-state-layer-ids 1 23 44 --host 127.0.0.1 --port 30000
```

**Train and export.** In another shell with the same paths, run the eight-update
example from the SpecForge repository root. Device 2 trains the draft with SDPA.

```bash
set -e
export ASCEND_RT_VISIBLE_DEVICES=2 MOONCAKE_LOCAL_HOSTNAME=127.0.0.1
curl --fail http://127.0.0.1:30000/health
run=qwen30b-910b3-eagle3.1
out="$RUN_BASE/$run"
specforge train \
  -c "examples/configs/online/disaggregated/external/qwen3-30b-a3b-eagle3.1.yaml" \
  "model.target_model_path=$TARGET_MODEL" "model.vocab_mapping_path=$DATA/vocab.pt" \
  'data.train_data_path=' "data.prompts_path=$DATA/train.jsonl" data.max_length=512 \
  data.build_dataset_num_proc=1 data.dataloader_num_workers=0 \
  training.attention_backend=sdpa deployment.trainer.nproc_per_node=1 \
  training.num_epochs=1 training.warmup_ratio=0 training.max_steps=8 \
  training.save_interval=8 training.log_interval=1 tracking.report_to=none \
  "run_id=$run" "output_dir=$out" "deployment.disaggregated.control_dir=$out/control" \
  "deployment.disaggregated.consumer_state_dir=$out/consumer-state"
specforge export --converter sglang --target-model "$TARGET_MODEL" \
  --checkpoint "$out/$run-step8" --output-dir "$out/sglang-export"
```

**Verify serving.** Stop the capture server to free devices 0 and 1. From the
training shell, launch SGLang with the exported draft. EAGLE3.1 uses the
`EAGLE3` serving algorithm.

```bash
ASCEND_RT_VISIBLE_DEVICES=0,1 python -m sglang.launch_server \
  --model-path "$TARGET_MODEL" --device npu --dtype bfloat16 --tp-size 2 \
  --attention-backend ascend --mem-fraction-static 0.8 --context-length 1024 \
  --max-running-requests 1 --chunked-prefill-size -1 --disable-radix-cache \
  --speculative-algorithm EAGLE3 --speculative-draft-model-path "$out/sglang-export" \
  --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
  --host 127.0.0.1 --port 30000
```

Once the server is ready, send a request from another shell:

```bash
curl --fail --json '{"text":"Hello","sampling_params":{"temperature":0,"max_new_tokens":8}}' \
  http://127.0.0.1:30000/generate
```

### Example 2: Train a DFlash 2 draft on Ascend

DFlash 2 reuses the DFlash strategy and capture path end to end, so the
external-server setup above carries over unchanged — including the
`--return-aux-hidden-state-layer-ids 1 8 15 22 29` flags, which match
`specforge/config/draft/presets/qwen3.5-4b-dflash2.yaml`. Use the checked-in
[`qwen3.5-4b-dflash2-npu.yaml`](https://github.com/sgl-project/SpecForge/blob/main/examples/configs/online/disaggregated/external/qwen3.5-4b-dflash2-npu.yaml)
recipe:

```bash
ASCEND_RT_VISIBLE_DEVICES=1,2,3,4,5,6,7,8 \
specforge train -c examples/configs/online/disaggregated/external/qwen3.5-4b-dflash2-npu.yaml
```

Notes specific to DFlash 2 on Ascend:

- The DFlash 2 recipe retains `attention_backend: sdpa` by default. The
  schema default `flex_attention` is rejected at the first training forward
  with `flex_attention is not available on this device; use sdpa/eager`.
- **`sdpa` and `eager` share the explicit boolean-mask path**; both implement
  the same block-local draft visibility, and the grouped convolutions operate
  inside each proposal block independently of the attention mask. The checked-in
  4B draft uses `full_attention` layers only, so no sliding-window mask is
  involved.
- **Selector knobs keep their defaults** (`loss.terms.selector.coefficient: 1.0`,
  zero warmup/ramp). The selector and convolutions are stock torch ops and need
  no NPU-specific settings.
- **Serving the export** still requires an SGLang build with DFlash 2 support
  (SGLang PR #35371); training-side capture is unchanged.

---

## 4. Managed-local full stack (one command)

Instead of starting Mooncake and capture servers by hand, the
[`qwen3.5-4b-dflash-npu.yaml`](https://github.com/sgl-project/SpecForge/blob/main/examples/configs/online/disaggregated/managed-local/qwen3.5-4b-dflash-npu.yaml)
recipe lets a single `specforge train` command own the whole single-node
stack — Mooncake, capture server(s), and the trainer — and derives their
endpoints and device assignments:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export HCCL_CONNECT_TIMEOUT=7200 HCCL_EXEC_TIMEOUT=7200
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

specforge train -c examples/configs/online/disaggregated/managed-local/qwen3.5-4b-dflash-npu.yaml
```

The checked-in layout parks the capture server on device 0 and runs a 14-rank
trainer on devices 2-15 (8-card hosts: trainer on devices 1-7 with
`deployment.trainer.nproc_per_node=7`). On Ascend TCP, `managed_local` injects
`MC_FORCE_TCP=1` into every capture server and trainer role automatically.

### Scaling capture throughput

One capture server is enough for correctness but bounds the pipeline: the
trainer's data wait then dominates step time. To give capture more cards,
override the layout inline — e.g. a 6:10 split with six TP=1 capture servers:

```bash
# Inline capture_servers overrides replace the YAML list entry (including its
# env block), so export SGLANG_MAMBA_SSM_DTYPE in the shell.
export SGLANG_MAMBA_SSM_DTYPE=bfloat16

specforge train -c examples/configs/online/disaggregated/managed-local/qwen3.5-4b-dflash-npu.yaml \
  'deployment.trainer.nproc_per_node=10' \
  'deployment.disaggregated.managed_local.trainer_cuda_visible_devices=["6","7","8","9","10","11","12","13","14","15"]' \
  'deployment.disaggregated.managed_local.capture_servers=[{port: 40000, cuda_visible_devices: ["0"], tp_size: 1}, {port: 40001, cuda_visible_devices: ["1"], tp_size: 1}, {port: 40002, cuda_visible_devices: ["2"], tp_size: 1}, {port: 40003, cuda_visible_devices: ["3"], tp_size: 1}, {port: 40004, cuda_visible_devices: ["4"], tp_size: 1}, {port: 40005, cuda_visible_devices: ["5"], tp_size: 1}]'
```

In the validated 16-card run this cut step time from ~20s to ~4.5s.

### Cleanup between runs

Managed children exit with the supervisor, but after an interrupted run check
for strays before relaunching:

```bash
pkill -9 -f specforge; pkill -9 -f mooncake_master; pkill -9 -f torch.distributed.run
rm -rf outputs/qwen3.5-4b-dflash-npu-managed
```

---

## 5. Split producer and consumer roles across nodes

The same configs split across nodes with an explicit `--role`:

```bash
specforge train -c run.yaml --role producer   # inference / capture pool
specforge train -c run.yaml --role consumer --node-rank 0   # trainer-0
specforge train -c run.yaml --role consumer --node-rank 1   # trainer-1
```

Every capture server must use the same target model, capture method, and aux
layer ids. For external-service prerequisites, freshness rules, and resume, see
the [Disaggregated training](../disaggregated_training.md) guide.

---

## 6. NPU notes and troubleshooting

- **Empty `ASCEND_RT_VISIBLE_DEVICES` is invalid** — the Ascend driver rejects
  it. SpecForge unsets the variable instead of emptying it; do not export
  `ASCEND_RT_VISIBLE_DEVICES=` by hand.
- **Selecting an SP topology** — for offline EAGLE3, set the trainer
  backend to `usp` and set the Ulysses and Ring sizes to match the allocated
  devices. Keep both at 1 for `sdpa`.
- **Ascend Mooncake rejects wildcard buffer registration** — the trainer side
  forces `local_buffer_size=0` automatically (SpecForge roles are pure
  zero-copy clients), and the capture plugin mounts its feature segment
  with `location="cpu"`.
- **`ACL_ERROR_RT_CONTEXT_NULL` in the capture producer** — the Mooncake
  transfer engine needs a bound device context; SpecForge binds the local NPU
  before `setup()`. Seeing this error means the installation predates #722.
- **Teardown drain** — the lifecycle drain window (~20s) covers Mooncake's
  read-lease TTL, and managed-local masters start with
  `default_kv_lease_ttl_ms=500`. A `could not drain pending removals` error
  after an otherwise successful run means one of these is missing — upgrade
  SpecForge.

---

## Reference results on 16x A3 (64GB)

End-to-end online run on the managed-local stack, training a **Qwen3.5-4B
DFlash** draft (`specforge/config/draft/presets/qwen3.5-4b-dflash.yaml`) with 6 TP=1 capture servers
(devices 0-5) and 10 trainer ranks (devices 6-15): ~9.5k prompts x 10 epochs,
global batch 80/step, ~1.18k optimizer steps, ~1.5h total.

- Loss falls from ~6.0 to ~2.0 over the run with cosine LR (6e-4 -> 0); no
  NaN, no stall.
- ~4.5s/optimizer step with six capture servers (~20s/step with one).
- Memory: ~29GB per trainer rank, ~31-33GB per capture server; no OOM with
  `num_anchors: 512` (lower it on smaller cards).
- Clean terminal drain on shutdown.

![Qwen3.5-4B DFlash online training on 16x A3](https://github.com/user-attachments/assets/1b94b455-cb61-4374-a548-9a219a37ed64)

These numbers are a functional reference for the NPU managed-local stack, not
a tuned performance benchmark.

## Reference results on two Ascend 910B3 devices

A separate EAGLE3.1 run used two devices for capture and four for draft training,
with 12,288 optimizer updates over 65,536 distinct examples. Serving was measured
on two 64 GiB 910B3 devices with TP2.

| Concurrency | Target only (tokens/s) | With trained EAGLE3.1 (tokens/s) | Speedup | Output tokens per verification round |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 47.39 | 65.52 | 1.38× | 1.78 |
| 4 | 133.41 | 174.95 | 1.31× | 1.80 |

The last column divides verified output tokens (including target tokens) by total verification rounds across all requests.
Each cell represents one timing pass over 16 held-out MT-Bench prompts with
greedy decoding and up to 256 new tokens. At each concurrency, 7 of 16 draft-assisted
responses matched the target-only token sequence exactly.

### AscendC merge on 910C

The tested target is Ascend 910C (A3, `dav-2201`). Explicit
`ascend_dflash` bypasses the device check in `auto` and builds for this
target even on other devices. Use `auto` or `sdpa` on unverified hardware.

`ascend_dflash` keeps both native FA calls and
their native gradients. Its AscendC vector kernel combines both outputs in
BSND and writes the two softmax statistic layouts required by backward.
This saves two additional FP32 tensors (32 MiB per layer for batch 2 at
512 anchors with 16 slots and 32 heads).

The kernel accepts up to 64 query heads, head widths 64/128, BF16 or FP16,
and block sizes 1–128, subject to native FA support. The KV head count must
divide the query head count. The draft length must be at most 65,536 and
the padded output must fit signed 32-bit indexing.

Blocks dividing 128 can share a tile. A block-diagonal mask isolates
them even across batch boundaries. The final tile may include padding
by whole blocks. Non-divisors and layouts with arbitrary per-block
position masks use one block per tile. This optimization does not
turn prefix attention into a sparse band kernel.

SpecForge ships `ascend_merge.asc` and invokes `bisheng` for dav-2201
on first use. Ranks sharing a cache coordinate through a file lock.
The cache lives under `$XDG_CACHE_HOME/specforge/ascend` (by default
`~/.cache/specforge/ascend`). Source and toolchain changes invalidate it.
Each node needs the CANN toolkit environment and a writable cache.
Select `training.attention_backend=sdpa` to skip AscendC entirely.

For contiguous DFlash positions in eager mode, the backend uses the
layer's `sliding_window` to bound native FA work. At context lengths of
8,192 or more it may gather overlapping KV ranges for groups of anchors.
Planning may synchronize with the host. Gathering can
increase peak memory and change the order of gradient accumulation.
Graph capture and compilation skip this planning step.

### Mixed sequence lengths in DFlash

The default batched path masks padded context keys and inactive draft blocks.
For batches with very different effective lengths, try
`SPECFORGE_ASCEND_VARLEN=1`. During eager execution the AscendC backend
trims left and right context padding per example, preserves internal
holes and keeps the draft positions relative to the retained prefix.
An empty prefix uses a masked dummy key. The external Q/K/V layout stays
padded and gradients retain their original shapes. Each example runs
separately, so the host synchronization and extra launches can outweigh
the reduction in attention work. Measure on your length distribution.
Compilation, graph capture and arbitrary position layouts retain the
batched path. This option does not accept packed documents or
`cu_seqlens` and does not change the generic `fa` backend.
