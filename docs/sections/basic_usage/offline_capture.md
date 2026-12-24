# Prepare offline features with the capture plugin

Offline preparation uses a CPU client, SGLang capture servers, and Mooncake:

`dataset -> plugin prefill -> Mooncake -> CPU client -> .ckpt/.ckpt.gz`

Offline colocated and disaggregated **training** continue to read these files;
they do not need a capture server or a local ModelRunner. The preparation client
does not import SGLang or load target model weights. It still needs the target's
config/tokenizer and the same draft config used for training.

## Start the services

Use an SGLang environment with the native APIs described in the
[plugin installation guide](https://github.com/sgl-project/SpecForge/blob/main/plugins/sglang-spec-capture/README.md), and
install the current plugin there. Use the SGLang commit pinned in `pyproject.toml`; released 0.5.23
still lacks the capture APIs. The server and SpecForge client may use the same
environment with a compatible Mooncake wheel, or separate environments.

For a single-host TCP example, start a Mooncake master in a separate terminal:

```bash
mooncake_master --enable-http-metadata-server=true
```

Export the following in both the server and client terminals:

```bash
export MOONCAKE_MASTER_SERVER_ADDR=127.0.0.1:50051
export MOONCAKE_METADATA_SERVER=http://127.0.0.1:8080/metadata
export MOONCAKE_LOCAL_HOSTNAME=127.0.0.1
export MOONCAKE_PROTOCOL=tcp
```

Across hosts, replace loopback addresses with reachable addresses and set each
process's `MOONCAKE_LOCAL_HOSTNAME` to its own reachable address. The offline CPU
client supports TCP/RDMA; NVLink GPU receive buffers are not used here.

For `specforge/config/draft/presets/qwen3-8b-dflash.yaml`, launch this server in the SGLang environment:

```bash
SPECFORGE_SPEC_CAPTURE=1 SGLANG_SPEC_CAPTURE_GPU_PUT=0 \
python -m sglang.launch_server \
  --model-path Qwen/Qwen3-8B --skip-tokenizer-init \
  --port 30000 --tp-size 1 \
  --speculative-algorithm DFLASH \
  --enable-return-aux-hidden-states \
  --return-aux-hidden-state-layer-ids 1 9 17 25 33 \
  --return-hidden-states-mode full --chunked-prefill-size -1
```

Choose the method and layers from the resolved draft capture plan. Domino uses
the DFLASH convention; EAGLE3 and DSpark use EAGLE3 and DSPARK respectively.
The client checks every server's `/server_info` for the exact `model_path`,
capture method, and ordered layer IDs. Use the same model identifier/path on
both sides, and reinstall the plugin on existing servers to advertise these
fields. TP size, device selection, attention backend, context length and radix
cache options belong to the server command.

## Capture and resume

From the SpecForge environment:

```bash
python scripts/prepare_hidden_states.py \
  --server-urls http://127.0.0.1:30000 \
  --target-model-path Qwen/Qwen3-8B \
  --draft specforge/config/draft/presets/qwen3-8b-dflash.yaml \
  --data-path ./cache/dataset/sharegpt_train.jsonl \
  --output-path ./cache/hidden_states/qwen3-8b-dflash-sharegpt \
  --chat-template qwen --max-length 3072 --batch-size 32
```

For last-turn-only supervision, set `data.train_only_last_turn: true` in the
run YAML. Replace `--draft <preset>` with `--config run.yaml` and pass the matching
`--chat-template`. With this setting, capture skips rows where truncation
leaves fewer supervised tokens than the objective requires. Capture writes
the loss mask into each record. Use a fresh output directory when changing
this setting or rebuilding older captures that included historical answers.

Add `--compress` for `.ckpt.gz`. The output retains the existing
`rows_START-END/data_INDEX.ckpt[.gz]` layout and vocabulary mapping. Algorithms
own the persisted feature names. Input IDs and loss masks remain client-side;
the service only returns hidden-state artifacts.

Multiple `--server-urls` are used in round-robin order. To run concurrent CPU
clients, replace `python` with `torchrun --standalone --nproc_per_node=4`.
Workers partition samples without sampler padding or duplicate submissions;
this worker count is independent of server TP size.

Rerun the same command to skip completed files. Changing the batch size or CPU
worker count preserves sample IDs. Keep dataset contents/order, preprocessing,
strategy, target, draft config, and file-group size unchanged when resuming;
use a new output directory for a different dataset or capture configuration.

Writes use temporary files and atomic rename. The client waits for writes to
finish before releasing temporary Mooncake objects, and attempts cleanup on
request, read, or write errors. A response timeout fails the batch instead of
silently retrying it. This is not a durable job/lease protocol: abrupt process
termination or a server publication arriving after a timed-out request can
leave objects until the store is reclaimed. Size the store for concurrent
batches and use `--capture-timeout` appropriate to the target.

The service still runs SGLang's normal prefill/logits path with
`max_new_tokens=0`; this migration does not bypass the target LM head.

## Capture with vLLM

For offline algorithms that only consume standard pre-norm auxiliary hidden
states (`dflash`, `dflash2`, `domino`, and `dspine` with `hidden_source: null`
and without `mtp` conditioning or last-hidden losses such as KL), an external
`vllm serve` endpoint can produce the same `.ckpt` records without SGLang or
Mooncake. vLLM's `extract_hidden_states` speculative method and
`ExampleHiddenStatesConnector` write each request's hidden states to a
safetensors file. The client reads it from the shared storage path, verifies
the token IDs and tensor shape, writes the offline `.ckpt` record, and deletes
the temporary file.

Algorithms that require the post-norm final hidden state (`eagle3`, `eagle4`,
`peagle`, `dspark`, or KL loss), native MTP states (`mtp` and `dmtp`), or
hyper-connection `hidden_source` taps are not exported by stock vLLM and still
require the SGLang capture plugin.

`target_layer_ids` name the output of layer `k`, whereas vLLM's
`eagle_aux_hidden_state_layer_ids` name the input before layer `i`, so the
server is launched with `k + 1`. The preparation script prints the exact flags.
For `specforge/config/draft/presets/qwen3-4b-dflash.yaml` (layers 1, 9, 17, 25,
33):

```bash
vllm serve Qwen/Qwen3-4B --port 8000 --served-model-name Qwen/Qwen3-4B \
  --speculative-config '{"method": "extract_hidden_states", "num_speculative_tokens": 1, "draft_model_config": {"hf_config": {"eagle_aux_hidden_state_layer_ids": [2, 10, 18, 26, 34]}}}' \
  --kv-transfer-config '{"kv_connector": "ExampleHiddenStatesConnector", "kv_role": "kv_producer", "kv_connector_extra_config": {"shared_storage_path": "/dev/shm/specforge-hs"}}'
```

```bash
python scripts/prepare_hidden_states.py --capture-backend vllm \
  --server-urls http://127.0.0.1:8000 \
  --target-model-path Qwen/Qwen3-4B \
  --draft specforge/config/draft/presets/qwen3-4b-dflash.yaml \
  --data-path ./cache/dataset/sharegpt_train.jsonl \
  --output-path ./cache/hidden_states/qwen3-4b-dflash-sharegpt \
  --chat-template qwen --max-length 3072 --batch-size 32
```

- `--served-model-name` must match `--target-model-path`. The client checks
  `/v1/models`, and vLLM may otherwise report a resolved local snapshot path.
- The client must access `shared_storage_path` on the same host or a shared
  filesystem. A RAM filesystem such as `/dev/shm` is fastest. Keep the
  connector's default `use_synchronization_lock` enabled so the client waits on
  each file's lock until the server finishes writing it.
- vLLM does not report which layer indices it captures over HTTP, so the client
  validates the layer count, hidden size, and token IDs of every file. Launch
  the server with the flags printed by the script.
- If you pass `--max-model-len` to `vllm serve`, set it strictly above
  `--max-length` (at least `--max-length + 2`, for example `3088` for
  `--max-length 3072`). Unlike SGLang's `max_new_tokens=0` prefill path, vLLM
  completions require `max_tokens=1` with `num_speculative_tokens=1`, and the
  client rejects servers whose `/v1/models` `max_model_len` cannot fit a
  full-length sample.
- Each batch is sent as concurrent `max_tokens=1` completions and distributed
  across all configured `--server-urls`, allowing vLLM's scheduler to batch
  prefills. Resume, worker sharding, and output layout match the SGLang path.
