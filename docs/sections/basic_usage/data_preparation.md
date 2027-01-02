# Data Preparation

## Overview

Data is an important aspect of speculative decoding as the quality of the dataset directly affects the acceptance rate of the draft model. In this section, we will introduce how to prepare the dataset for both online and offline training.

## Canonical Dataset Presets

`scripts/prepare_data.py --dataset NAME` exposes the same 19 text presets
used by the checked-in recipes:

| Family | Presets |
| --- | --- |
| General chat | `ultrachat`, `sharegpt`, `eaglechat`, `perfectblend`, `perfectblend-llama3.1-8b-instruct`, `perfectblend-llama3.3-70b-instruct`, `perfectblend-llama4-scout-instruct`, `perfectblend-llama4-maverick-instruct`, `magpie-qwen2.5-pro-1m-v0.1`, `nebius-llama31-8b-infinity-instruct` |
| Reasoning, math, and code | `opc`, `gsm8k`, `hendrycks_math`, `math_qa`, `codealpaca-20k`, `opencodeinstruct`, `magicoder-evol-instruct`, `sciq`, `camel` |

VLM data preparation and training, including ALLaVA and ShareGPT4V, are not
supported.

Every successful preset writes the same stable `id` + `conversations` JSONL
contract. Use `--split-eval` to create a deterministic 95/5 train/eval split;
`opc` additionally accepts `--opc-subset`.

Run the script from the repository root:

```bash
# ultrachat
python scripts/prepare_data.py --dataset ultrachat

# sharegpt
python scripts/prepare_data.py --dataset sharegpt
```

By default, each command writes `<preset>_train.jsonl` under `cache/dataset`.
Use `--output-path` to choose another output directory and `--sample-size` to
cap the number of source rows.

For a local ShareGPT-format dataset, pass a JSON or JSONL file with
`--data-path`:

```bash
python scripts/prepare_data.py \
    --dataset sharegpt \
    --data-path ./raw_sharegpt.jsonl \
    --output-path ./cache/dataset
```

Each raw row must contain an `id` and a `conversations` list whose messages use
ShareGPT's `from` and `value` keys. Custom paths are intentionally limited to
the `sharegpt` preset.


## ↩️ Regenerate Datasets

When training speculative decoding draft models for a specific target model, instead of using the original dataset, we can regenerate the assistant responses using the target model to better align the draft model with the target model's output distribution. This will improve the acceptance rate of the draft model and the overall performance of the speculative decoding. According to the [EAGLE1 paper](https://arxiv.org/pdf/2401.15077), the EAGLE method is not very sensitive to the dataset quality, which means the performance is still good even if you use the original dataset. However, if you are looking for optimal performance in the production environment, it is recommended to regenerate the dataset using the target model.

The regeneration utility uses the OpenAI-compatible client to call SGLang's
HTTP API. Install it in the source-checkout environment before running the
repository script:

```bash
pip install -e '.[data]'
```

We can follow the following steps to regenerate the dataset. In the example below, we will use `meta-llama/Llama-3.1-8B-Instruct` as an example, you can replace it with your own target model.

1. Start the SGLang server for the target model.

```shell
python3 -m sglang.launch_server \
    --model-path meta-llama/Llama-3.1-8B-Instruct \
    --cuda-graph-max-bs 128 \
    --dtype bfloat16 \
    --mem-fraction-static 0.8 \
    --port 30000
```

2. Regenerate the dataset using the `regenerate_train_data.py` script.

```shell
python scripts/regenerate_train_data.py \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --concurrency 128 \
    --max-tokens 98304 \
    --server-address localhost:30000 \
    --temperature 0.8 \
    --input-file-path ./cache/dataset/sharegpt_train.jsonl \
    --output-file-path ./cache/dataset/sharegpt_train_regen.jsonl
```

For an output file named `train.jsonl`, the script writes `train_error.jsonl`, `train_skipped.jsonl`, and `train_checkpoint.sqlite3` in the same directory. Use `--resume` with the same input order, generation settings, and output filename to reuse pending results. A fresh run overwrites these outputs and clears the checkpoint.

For reasoning models, add `--reasoning save` to store `reasoning_content` in the regenerated dataset (forwarding `chat_template_kwargs={"enable_thinking": true, "thinking": true}`). To use a reasoning model with thinking disabled, add `--reasoning disable`, which forwards `chat_template_kwargs={"enable_thinking": false, "thinking": false}` to the SGLang server and does not save `reasoning_content`.

### Multi-turn structured reasoning

A regenerated multi-turn reasoning conversation stores several assistant
targets in one row. When training uses last-turn-only loss masking, only the
final assistant target is supervised. Convert the validated conversation-level
output into one generation-event row per assistant turn so every reasoning
target is trained with the visible history available at its serving boundary:

```bash
python scripts/expand_reasoning_conversations.py \
    --input-file-path ./cache/dataset/sharegpt_train_regen_reasoning.jsonl \
    --output-file-path ./cache/dataset/sharegpt_train_regen_reasoning_exploded.jsonl
```

Each event ends at its current assistant target and preserves that turn's
`reasoning_content` and visible `content`. Historical assistant messages keep
only visible `content`; their hidden reasoning is removed from the event
context. Train the exploded output with `data.train_only_last_turn: true` in
the typed run config.

The converter accepts only successful rows with non-empty IDs, message content,
and assistant `reasoning_content`. Invalid input is written to a skipped JSONL;
if any turn is invalid, the entire source conversation is skipped. Output files
must be fresh and distinct from the input.

For maximum performance, we recommend to scale the number of GPUs to regenerate the dataset in data parallel mode. To do this, you can simply add more server addresses to the `--server-address` argument, e.g. `--server-address localhost:30000 localhost:30001 localhost:30002 localhost:30003`.

### Qwen ShareGPT recipes

The Qwen recipe wraps regeneration, complete-row accounting, and output
validation. It expects one or more SGLang servers to already be running; it does
not launch or stop the servers itself.

For Qwen3-8B non-reasoning regeneration, start a target server in one terminal:

```bash
python -m sglang.launch_server \
    --model-path Qwen/Qwen3-8B \
    --tp-size 1 \
    --dtype bfloat16 \
    --mem-fraction-static 0.8 \
    --host 0.0.0.0 \
    --port 30000
```

After `curl --fail http://127.0.0.1:30000/health` succeeds, run the recipe from
the SpecForge repository root:

```bash
MODEL_PROFILE=qwen3-8b \
INPUT_FILE=./cache/dataset/sharegpt_train.jsonl \
OUTPUT_FILE=./cache/dataset/sharegpt_train_regen_qwen3_8b_temperature0_non_reasoning.jsonl \
SERVER_ADDRESSES="localhost:30000" \
bash examples/data_regeneration/run_qwen_sharegpt_regeneration.sh
```

This profile sets temperature to zero, disables thinking through
`chat_template_kwargs` (`enable_thinking=false`, `thinking=false`), and rejects non-empty structured
reasoning in successful rows.

For Qwen3.6-27B structured-reasoning regeneration, start SGLang with the Qwen3
reasoning parser so the OpenAI-compatible response includes
`reasoning_content`:

```bash
python -m sglang.launch_server \
    --model-path Qwen/Qwen3.6-27B \
    --tp-size 1 \
    --dtype bfloat16 \
    --mem-fraction-static 0.8 \
    --reasoning-parser qwen3 \
    --host 0.0.0.0 \
    --port 30000
```

After `curl --fail http://127.0.0.1:30000/health` succeeds, run:

```bash
MODEL_PROFILE=qwen3.6-27b \
INPUT_FILE=./cache/dataset/sharegpt_train.jsonl \
OUTPUT_FILE=./cache/dataset/sharegpt_train_regen_qwen3.6-27b_temperature0_reasoning.jsonl \
SERVER_ADDRESSES="localhost:30000" \
bash examples/data_regeneration/run_qwen_sharegpt_regeneration.sh
```

The default maximum completion lengths are 4096 tokens for Qwen3-8B and 32768
tokens for Qwen3.6-27B. The server context length must accommodate both the
rendered prompt and `MAX_TOKENS`; override `MAX_TOKENS` when using a shorter
server context.

`INPUT_FILE` may point to another dataset without changing the recipe as long
as it is JSONL in the conversation format documented below, with a non-empty
string `id` and alternating `user`/`assistant` messages. Always choose a fresh
`OUTPUT_FILE`: the recipe deliberately refuses to overwrite or resume an
existing run.

For an output such as `dataset_regen.jsonl`, the recipe produces:

- `dataset_regen.jsonl`: successful regenerated training rows;
- `dataset_regen_error.jsonl`: request or generation errors;
- `dataset_regen_skipped.jsonl`: schema-invalid inputs and outputs excluded by the
  selected reasoning contract.

The run passes accounting only when
`success + error + skipped == input`. It prints the success fraction without a
fixed minimum threshold, then strictly validates every successful row,
including its conversation structure, reasoning contract, and absence of raw
`<think>` markers.

To distribute regeneration across independently launched servers, provide all
addresses as a space-separated list, for example:

```bash
SERVER_ADDRESSES="localhost:30000 localhost:30010" \
CONCURRENCY=64 \
bash examples/data_regeneration/run_qwen_sharegpt_regeneration.sh
```

## Prepare your own dataset

Besides the provided datasets, you can also prepare your own dataset. We support three formats:

### Option 1: Conversation Format

You should prepare the dataset in JSONL format (one JSON object per line). A minimal conversation row looks like this:

```json
{
    "id": "xxxx",
    "conversations": [
        {
            "role": "user | assistant",
            "content": "The message content"
        }
    ]
}
```

#### Qwen3 non-thinking conversations

For plain answers with hybrid Qwen3 models such as Qwen3-4B and Qwen3-8B,
use `data.chat_template: qwen3-instruct`. The tokenizer can insert an empty
`<think>\n\n</think>\n\n` before the answer. This template keeps those tokens
in the context, excludes them from the loss, and leaves the system prompt
empty when the conversation omits it. For reasoning traces, see
`qwen3-thinking`.

For offline training, pass `--chat-template qwen3-instruct` during capture.
When changing templates, regenerate the features in a fresh output directory
because the saved features already include the loss masks.

#### Multi-turn reasoning, tool calling, and per-row controls (e.g., Qwen4)

In addition to `conversations`, each JSONL row may include optional top-level columns:

- `tools`: list of OpenAI-format tool definitions (or a JSON-encoded list string).
- Per-row template controls forwarded to the parser when present and non-`null` (rows that omit a column or set it to `null` fall back to the chat template's default):
  - For `qwen4` and `qwen4-non-thinking`: `reasoning_effort` (`"off" | "low" | "high" | "xhigh"`), `enable_thinking` (`true | false`), and `preserve_thinking` (`true | false`).
  - Use `data.chat_template: qwen4` as the default template: it leaves `enable_thinking` unset (`None`, defaulting to Qwen4's native `reasoning_effort="high"`) so a single dataset can mix thinking and non-thinking rows via per-row `reasoning_effort` / `enable_thinking`. Use `data.chat_template: qwen4-non-thinking` to force `reasoning_effort="off"` across datasets that do not specify it. Conflicting `enable_thinking` and `reasoning_effort` values on the same row raise `ValueError`.
- Message fields inside `conversations`: `role` (`system`, `developer`, `user`, `assistant`, `tool`; ShareGPT `from`/`value` keys are also accepted), `content`, `reasoning_content` (alias `reasoning`), `tool_calls`, `name`, and `tool_call_id`.
- `content` is a string, or a list of text parts when the selected chat template accepts structured content blocks (for example `qwen4` or multimodal templates such as Qwen-VL). Image and video parts need [`data.media_kinds`](#images-and-video). Any other media part is an error.

Below are two multi-turn example rows (pretty-printed for readability; store each object on a single line in `.jsonl`) that can live in the same dataset with `data.chat_template: qwen4`:

```json
{
  "id": "example-1",
  "reasoning_effort": "high",
  "preserve_thinking": true,
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get current weather by city name",
        "parameters": {
          "type": "object",
          "properties": {
            "city": { "type": "string" }
          },
          "required": ["city"]
        }
      }
    }
  ],
  "conversations": [
    { "role": "system", "content": "You are a helpful assistant." },
    { "role": "user", "content": "What is the weather in Beijing today?" },
    {
      "role": "assistant",
      "reasoning_content": "The user asks for Beijing's weather; call get_weather.",
      "content": "",
      "tool_calls": [
        {
          "id": "call_1",
          "type": "function",
          "function": {
            "name": "get_weather",
            "arguments": "{\"city\": \"Beijing\"}"
          }
        }
      ]
    },
    {
      "role": "tool",
      "tool_call_id": "call_1",
      "name": "get_weather",
      "content": "{\"temp_c\": 22, \"condition\": \"Sunny\"}"
    },
    {
      "role": "assistant",
      "reasoning_content": "The tool returned 22C and sunny. Summarize for the user.",
      "content": "It is sunny and 22C in Beijing today."
    },
    { "role": "user", "content": "What should I wear?" },
    {
      "role": "assistant",
      "reasoning_content": "22C sunny weather is mild; light layers work well.",
      "content": "A light long-sleeve shirt or a t-shirt with a light jacket."
    }
  ]
}
```

```json
{
  "id": "example-2",
  "reasoning_effort": "off",
  "conversations": [
    { "role": "user", "content": "Explain speculative decoding in one sentence." },
    {
      "role": "assistant",
      "content": "Speculative decoding uses a small draft model to propose multiple tokens that the target model verifies in parallel."
    },
    { "role": "user", "content": "Does it change the output distribution?" },
    {
      "role": "assistant",
      "content": "No, lossless verification preserves the exact target model distribution."
    }
  ]
}
```

#### Images and video

A user message may mix text with images and videos. Text-only rows can live in the same dataset:

```json
{
  "id": "example-3",
  "conversations": [
    {
      "role": "user",
      "content": [
        { "type": "image", "image": "/data/images/chart.png" },
        { "type": "video", "video": "https://example.com/clip.mp4" },
        { "type": "text", "text": "Does the clip match the chart?" }
      ]
    },
    { "role": "assistant", "content": "Yes, both show a rising trend." }
  ]
}
```

Name the kinds in `data.media_kinds`. [`qwen3.5-4b-dflash-image-video.yaml`](https://github.com/sgl-project/SpecForge/blob/main/examples/configs/online/disaggregated/managed-local/qwen3.5-4b-dflash-image-video.yaml) is a complete recipe:

```yaml
data:
  train_data_path: ./cache/dataset/image_video_train.jsonl
  media_kinds: [image, video]
  chat_template: qwen3.5
  max_length: 8192
training:
  max_steps: 10000
```

- **References** are absolute paths, `file://` URLs or `http(s)` URLs, not inline base64. The capture server opens them, so a path must exist on the server's machine.
- **Settings for one input**, such as `fps`, `max_pixels` or `detail`, are an error. SGLang samples frames and resizes images with one server-wide configuration.
- **Text is optional.** A user message may contain only media.
- **Replies** are text. Media in an assistant message is an error.
- **`data.max_length`** counts tokens after media expands. Longer prompts are skipped. So are prompts whose media the server cannot read, or whose text contains a literal placeholder such as `<|image_pad|>`. The producer logs the first reason, and stops the run once more than `data.max_skipped_fraction` of the prompts are skipped.
- **`training.max_steps` or `training.total_steps`** is required, because skipped prompts make the number of samples unknown in advance.
- **Drafts**: DFlash, DFlash2, DSpark and Domino, without `spec_config.mtp`.
- **Targets**: Qwen3.5 with `chat_template: qwen3.5`. Qwen3-VL Instruct models use `chat_template: qwen3-vl`, but the pinned SGLang cannot start its dense models as capture servers: `Qwen3VLForConditionalGeneration.set_dflash_layers_to_capture` calls a method that their language model lacks. [sgl-project/sglang#60437](https://github.com/sgl-project/sglang/pull/60437) fixes it.
- **Audio** in conversations is not supported. For speech recognition models, see [below](#speech-recognition).

A managed capture server needs no extra setting. Start an external one without `--skip-tokenizer-init`, and give every server the same `--mm-process-config`, which controls image resizing and video frame sampling.

#### Speech recognition

A draft for a speech recognition model trains on audio clips captured from [SGLang-Omni](https://github.com/sgl-project/sglang-omni). Write one clip per line. Only `audio` is required:

```json
{"audio": "/data/clips/0001.wav"}
{"audio": "/data/clips/0002.wav", "language": "English", "prompt": "SpecForge, DFlash"}
```

[`qwen3-asr-1.7b-dflash.yaml`](https://github.com/sgl-project/SpecForge/blob/main/examples/configs/online/disaggregated/managed-local/qwen3-asr-1.7b-dflash.yaml) is a complete recipe:

```yaml
model:
  target_model_path: Qwen/Qwen3-ASR-1.7B
  target_backend: sglang_omni
data:
  train_data_path: ./cache/dataset/speech_train.jsonl
  media_kinds: [audio]
training:
  max_steps: 20000
```

- **The prompt** comes from SGLang-Omni, so a draft trains on what it will serve. `language` and `prompt` mean the same as in its transcription API. `data.chat_template` is not used.
- **The reply** is the target's own greedy transcript, and the server generates it on every epoch. With `data.speech_reply_source: dataset`, the row's `transcript` or `text` is used instead, exactly as the target would write it. Qwen3-ASR starts with `language English<asr_text>` unless `language` is set.
- **Clips** follow the same rules as [images and video](#images-and-video): paths must exist on the server's machine, and `data.max_length` counts audio tokens. The server skips clips longer than it transcribes in one piece, 30 seconds for Qwen3-ASR. Cut them first.
- **The server** runs in SGLang-Omni's Python environment with the capture plugin installed. Name it in `capture_servers[].python_executable`, or start the server yourself and set `server_urls`. See the [plugin README](https://github.com/sgl-project/SpecForge/blob/main/plugins/sglang-spec-capture/README.md#sglang-omni).
- **Serving**: export with [`--converter sglang_omni`](/draft_export.md#sglang-omni). SGLang-Omni does not load a `--converter sglang` directory.

### Option 2: Pre-formatted Text Format

If you already have conversations formatted with a specific chat template, you can use the pre-formatted text directly:

```json
{
    "id": "xxxx",
    "text": "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\nHi there!<|im_end|>\n"
}
```

Set `data.is_preformatted: true` and match `data.chat_template` to the
format of the text. The ChatML example above uses `qwen`.

Prefer structured `conversations` when messages quote chat markers.
SpecForge can distinguish a quoted assistant header in a user message from
the start of a real answer, and keep the text after a literal `<|im_end|>`
in an answer. A preformatted `text` string loses that distinction.

To rebuild cached samples affected by quoted markers without modifying the
input file, clear the dataset cache directory or set a new `data.cache_key`
(`--cache-key`).

```bash
# After copying an online disaggregated example YAML, set these data fields:
# data:
#   train_data_path: ./your_preformatted_dataset.jsonl
#   is_preformatted: true
#   chat_template: qwen
specforge train --config ./my-eagle3-disaggregated.yaml
```

### Option 3: Pre-tokenized Format

If you already captured exact token IDs and supervision masks (for example from an inference server or custom chat template), pass them directly as JSONL or a top-level JSON array:

```json
{"input_ids": [1, 2, 3], "loss_mask": [0, 0, 1]}
```

This format works both for online training (`data.prompts_path` / `data.train_data_path`) and offline feature capture (`scripts/prepare_hidden_states.py --data-path`). The first row determines the file format, so every row must provide equal-length `input_ids` (non-negative token IDs within `[0, vocab_size)`) and `loss_mask` (`0` or `1` per token). When a row includes both `input_ids`/`loss_mask` and `conversations` or `text`, `input_ids` and `loss_mask` take precedence. Token IDs are never re-rendered or re-tokenized: no registered `chat_template` is required, and `is_preformatted` / `train_only_last_turn` do not alter them. Rows are right-truncated to `max_length` and dropped when no supervised token remains.

## Prepare offline target features

First start a compatible SGLang plugin capture server and Mooncake using the
[offline capture guide](offline_capture.md). The commands below
are CPU clients; `--server-urls` must point to servers configured for the same
target, capture method and layer IDs. TP and attention-backend flags belong to
the server. Optional `torchrun --standalone --nproc_per_node=N` launches N CPU
clients with non-overlapping dataset shards.

Offline EAGLE3, DFlash, DFlash2, Domino, and DSpark runs consume
target features created by `scripts/prepare_hidden_states.py`. Select the same
strategy and draft
configuration that the later training recipe uses; these values determine both
the target layers captured and the checkpoint schema. For example, prepare the
checked-in Qwen3-8B DFlash recipe with:

```bash
python scripts/prepare_hidden_states.py \
    --server-urls http://127.0.0.1:30000 \
    --target-model-path Qwen/Qwen3-8B \
    --draft specforge/config/draft/presets/qwen3-8b-dflash.yaml \
    --data-path ./cache/dataset/sharegpt_train.jsonl \
    --output-path ./cache/hidden_states/qwen3-8b-dflash-sharegpt \
    --chat-template qwen3-instruct \
    --max-length 3072 \
    --batch-size 32
```

Use these strategy/model pairs for the checked-in offline colocated recipes:

| Strategy | Target model | Draft config | Output path used by the recipe |
| --- | --- | --- | --- |
| EAGLE3 | `Qwen/Qwen3-8B` | `specforge/config/draft/presets/qwen3-8b-eagle3.yaml` | `cache/hidden_states/qwen3-8b-sharegpt` |
| DFlash | `Qwen/Qwen3-8B` | `specforge/config/draft/presets/qwen3-8b-dflash.yaml` | `cache/hidden_states/qwen3-8b-dflash-sharegpt` |
| Domino | `Qwen/Qwen3-8B` | `specforge/config/draft/presets/qwen3-8b-domino.yaml` | `cache/hidden_states/qwen3-8b-domino-sharegpt` |
| DSpark | `Qwen/Qwen3-4B` | `specforge/config/draft/presets/qwen3-4b-dspark.yaml` | `cache/hidden_states/qwen3-4b-dspark-sharegpt` |

Pass either `--draft` (a canonical draft YAML, including the presets; the
architecture's default objective and loss apply) or `-c RUN.yaml` (a canonical
run file; capture then follows its draft, objective options, loss and
weighting). Capture layers and output feature names are resolved from that
complete draft. Options that change the required teacher features, such as
DFlash's `objective_options.teacher_metrics`, are set in the run file.

To capture the preformatted ChatML example with the same Qwen3-8B server,
override the input format and use a separate directory.

```bash
python scripts/prepare_hidden_states.py \
    -c examples/configs/offline/colocated/qwen3-8b-dflash.yaml \
    --server-urls http://127.0.0.1:30000 \
    --data-path ./your_preformatted_dataset.jsonl \
    --output-path ./cache/hidden_states/qwen3-8b-dflash-preformatted \
    --is-preformatted
```

The preparation world size only parallelizes capture. The subsequent offline
run still uses the one `specforge train` entry and self-launches the
data-parallel or EAGLE3 USP topology recorded under `deployment.trainer`.
Launch the matching recipe after its `data.hidden_states_path` points at the
generated directory:

```bash
specforge train --config examples/configs/offline/colocated/qwen3-8b-dflash.yaml
```

See the [Training](training.md) guide for the complete run schema and supported
combinations.


## Handling Multiple Datasets

If you have multiple datasets, you can just merge them into the one jsonl file. For example, you can do something like this

```bash
cat dataset1.jsonl dataset2.jsonl > merged_dataset.jsonl
```

For D-PAL, pass the training YAML to offline capture so it records final teacher hidden states as well as auxiliary features. See the [D-PAL weighting](/concepts/dpal).
