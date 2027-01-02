# Shared text preparation and multimodal capture

**Design proposal.** Extend the [current SGLang capture path](DESIGN.md) to
train block and anchor-based text drafters (starting with DFlash) on targets
conditioned on audio, images or video across **native SGLang** and
**SGLang-Omni autoregressive stages**. Model enablement follows the
[target checks below](#before-enabling-a-target).

Every in-sequence multimodal or speech-to-text target injects continuous media
embeddings into a causal decoder sequence and emits one text token per decode
step. Anchor-only drafters (**DFlash, DFlash2, DSpark, Domino**) read captured
target `aux_hidden_states` across the sequence and index `embed_tokens` only at
supervised text anchors (`loss_mask == 1`). Neither `algorithms/`, `training/`,
`modeling/`, `losses/`, nor `MooncakeFeatureStore` ever touch raw media,
media libraries or target recurrent states—even when the target decoder itself
is a hybrid Mamba or linear-attention backbone (`NemotronH`, `LingV3`,
`Qwen3.5`).

A text-only conversation produces the exact same token IDs and loss mask
whether media support is disabled or enabled on the same target.

## Scope and model taxonomy

Multimodal and speech models served in the SGLang / SGLang-Omni ecosystem fall
into four architectural families. This design covers **Family 1** and
**Family 2**, which share one feature-store and training contract:

| Dimension | Supported (Families 1 & 2) | Out of scope |
| --- | --- | --- |
| **Family 1: In-sequence Audio-LLM ASR & speech translation** | `Qwen3-ASR`, `Fun-ASR-Nano`, `ARK-ASR-3B`, `MOSS-Transcribe-Diarize`, `Hy-SimulMT`, `Ming-3.0-asr-tiny`, `Nemotron Transcribe` | **Family 3: Cross-attention encoder-decoder ASR** (`Whisper`, `Cohere Transcribe 2 Nano`), where audio never enters the decoder token sequence and requires shared-encoder seq2seq draft distillation. |
| **Family 2: In-sequence Omni & VLM Thinker (text output)** | `Qwen3.5`, `Qwen3-VL`, `Qwen3-Omni`, `MiniCPM-o`, `Ming-3.0-audio-flash`, `Ming-Omni`, `Index-Translate Omni / Echo-S2TT`, `Sophon-Realtime`, `Cosmos3-Nano` (Reasoner) | **Family 4: Non-causal / non-AR decoders** (`Nemotron 3.5 ASR` RNN-T transducer; `LLaDA2.0-Uni` discrete diffusion dLLM). Planning rejects them. |
| **Server runtimes** | **Path A:** Native SGLang (`sglang.launch_server` `/generate`) at the commit pinned in `pyproject.toml`.<br>**Path B:** SGLang-Omni AR stages that output text (`OmniScheduler`) writing through the same `SpecCaptureSink`. | Speech / codec generation stages (`Talker`, `Code2Wav`, TTS, music, avatar motion, frame-locked full-duplex S2S). |
| **Media inputs** | External URLs and file paths for audio, image, video, and video with its own audio track (`video_with_audio`), in any order and count per row. | Inline raw media bytes (`data:...;base64`, `input_audio.data`, embedded Arrow/Parquet blobs), per-item media metadata (`fps`, `max_pixels`, `*_start`/`*_end`), or a kind with no [expansion rule](#expansion-rules) on Path A. |
| **Draft objectives** | **DFlash** first; **DFlash2, DSpark, Domino** via the same anchor-only capability flag. | Prefix-embedding objectives (**EAGLE-3, P-EAGLE, MTP**) and any draft with `spec_config.mtp` ([DMTP](../../docs/sections/concepts/DMTP.md#capture-contract)), whose inputs embed every prefix token ID including media placeholders. |

## Where the paths meet

Both serving runtimes converge on one `SpecCaptureSink` write and one
`SampleRef` training layout. Path A is implemented for images and video in
[#1406](https://github.com/sgl-project/SpecForge/pull/1406),
[#1408](https://github.com/sgl-project/SpecForge/pull/1408),
[#1409](https://github.com/sgl-project/SpecForge/pull/1409) and
[#1410](https://github.com/sgl-project/SpecForge/pull/1410). Path B is
implemented for speech recognition in
[#1414](https://github.com/sgl-project/SpecForge/pull/1414),
[#1415](https://github.com/sgl-project/SpecForge/pull/1415),
[#1416](https://github.com/sgl-project/SpecForge/pull/1416) and
[#1417](https://github.com/sgl-project/SpecForge/pull/1417).
Omni conversations on Path B are a follow-up.

- **Path A (Native SGLang `/generate`)** serves targets whose processor and
  multimodal encoders execute inside upstream SGLang (`Qwen3.5`, `Qwen3-VL`,
  `Qwen3-Omni` Thinker, `Cosmos3-Nano`, `MiniCPM-o`, `Bailing-MM-V3`). Today
  [server_capture.py](adapters/server_capture.py) checks captured length against submitted IDs. Because one media slot expands to a
  multi-token *region* on the server, text-only rows keep batched `passthrough`
  with client length checks, while media rows send rendered `text` plus
  `expand_mask` (one row per concurrent request) and align `loss_mask` inside
  the capture plugin.
- **Path B (SGLang-Omni text-output AR stage)** serves targets whose audio or
  vision preprocessing, VAD segmentation (`Index-Echo-S2TT`), `mm_aggregate`
  fusion (`Ming-Omni`) or model-specific transcription prompt builders
  (`Qwen3-ASR`, `Fun-ASR-Nano`, `ARK-ASR-3B`, `MOSS-Transcribe-Diarize`,
  `Hy-SimulMT`, `Nemotron Transcribe`, `Ming-3.0-asr-tiny`,
  `Ming-3.0-audio-flash`, `Sophon-Realtime`) live in `SGLang-Omni` stages ahead
  of an `OmniScheduler`-wrapped SGLang AR decoder (`Qwen2`, `Qwen3`, `Qwen3.5`,
  `LingV3`, `HunyuanV3`, `NemotronH`). Upstream stages already construct the
  exact expanded prompt `input_ids[L_prompt]` and precomputed `input_embeds`.
  The AR stage appends supervised reply tokens `[L_prompt, L)`, assigns
  `loss_mask = 0` on prompt/media spans and `1` on supervised reply spans, and
  publishes through the exact same `SpecCaptureSink`.

```mermaid
flowchart TB
  C["Mainstream JSONL row (messages, sidecar columns, or flat ASR)"]
  N["Dataset reader · resolve media_root, reject inline bytes & per-item metadata"]
  C --> N

  subgraph PA["Path A · Native SGLang (/generate)"]
    R["Text parser · render once, tokenize without truncation, mark text loss_mask"]
    B["Media binding · 1:1 placeholder-to-slot binding"]
    J["PreparedPrompt"]
    A["SGLang adapter · choose per row"]
    I["Text only · passthrough · batched"]
    E["Text + media + expand_mask · one row per request"]
    R -->|"Text, IDs, mask"| J
    R -.->|"IDs and mask"| B
    B -.->|"Bound slots"| J
    J --> A
    A --> I
    A --> E
  end

  subgraph PB["Path B · SGLang-Omni (text-output AR stage)"]
    OE["Omni preprocessing & encoder stages · build prompt_ids[L_prompt] + input_embeds"]
    OA["OmniScheduler AR stage · append reply_ids, mask [0..L_prompt)=0"]
    OE --> OA
  end

  N -->|"Native SGLang target"| R
  N -.->|"Ordered media refs"| B
  N -->|"SGLang-Omni target"| OE

  subgraph S["Target decoder prefill & single-writer capture"]
    F["SGLang ModelRunner forward_observer"]
    K["Capture plugin · validate L, mask & anchors"]
    W["SpecCaptureSink · atomic write to Mooncake / NvlinkArena"]
    F --> K --> W
  end

  I --> F
  E --> F
  OA --> F
  W --> D["Identical SampleRef & training tensors (input_ids, loss_mask, aux_hidden)"]
```

An ordinary LLM and a text-only row on an Omni target both take the batched
`passthrough` fast path on Path A. Adding a new SGLang-Omni Audio-LLM or Omni
target on Path B requires no client-side `ExpansionRule` regex and no changes
to `FeatureStore`, `RolloutWorker`, `OfflineCaptureClient` file layout or
`algorithms/`.

## Dataset contract: mainstream external references only

Online rollout and [offline preparation](../../scripts/prepare_hidden_states.py)
share one streaming/sharded JSONL reader. To keep the control plane free of raw
media bytes and guarantee deterministic server preprocessing, JSON records carry
**only text and external media references**:

1. **Accepted mainstream JSONL schemas** (normalized into one internal message
   list of ordered text parts and typed media parts `{kind, ref}`):
   - **Typed-part chat (`messages`)** — OpenAI / Qwen `content` lists with
     `text` parts and `{image, image_url, audio, audio_url, video, video_url}`
     reference parts. List `content` is preserved as a list.
   - **Sidecar-column chat (`conversations` / `messages` + top-level lists)** —
     ShareGPT / LLaMA-Factory records whose message text contains `<image>`,
     `<audio>` or `<video>` tags paired one-to-one in order with top-level
     `images`, `audios` or `videos` lists. The reader replaces those tags with
     typed media parts before text parsing; extra or missing sidecar entries
     are rejected.
   - **Flat single-audio ASR / translation** (Path B) —
     `{"audio": <ref>, "transcript" (or "text")?: <reply>, "language"?: <hint>, "prompt"?: <context>}`,
     normalized into a canonical single-turn record.
   [#1408](https://github.com/sgl-project/SpecForge/pull/1408) reads typed parts
   with absolute references, and
   [#1415](https://github.com/sgl-project/SpecForge/pull/1415) reads flat ASR
   rows. Sidecar columns and relative references are follow-ups.
2. **External reference resolution (`data.media_root`)**:
   - Every `ref` must be an `http://`, `https://` or `file://` URL, an absolute
     path `/...`, or a relative path resolved once against `data.media_root`
     into a path readable by every capture server.
3. **Strict rejection of inline bytes and per-item media metadata**:
   - **No inline media bytes:** `data:<mime>;base64,...` URIs, OpenAI
     `input_audio: {data, format}` base64 payloads, overlong URI strings, and
     embedded Arrow/Parquet byte or waveform columns are rejected up front so
     raw media never enters `PromptTask.payload`
     ([control-plane contract](../runtime/CONTRACTS.md)).
   - **No per-item media metadata in JSON:** Per-item sampling, resizing or
     time-slicing fields (`fps`, `nframes`, `min_pixels`, `max_pixels`,
     `resized_height`, `resized_width`, `detail`, `audio_start`/`audio_end`,
     `video_start`/`video_end`, or pre-extracted frame lists `video: [...]`)
     are rejected explicitly rather than silently ignored. Frame sampling and
     pixel budgets belong exclusively to server-global configuration
     (`mm_process_config` / Omni stage config) so captured hidden states never
     drift from the audio or video span that produced the transcript.

## Client contract (Path A)

Bind the target tokenizer revision, chat template, system-prompt policy, tool
and thinking options, and supervision policy once. Resolve processor-distributed
templates (`chat_template.json` / `processor_config.json`) at setup when
`tokenizer_config.json` omits them. Bind server media preprocessing settings
(`mm_process_config`) once across all capture and reply-generation servers, and
record both in provenance for resume.

| Owner | Produces | Boundary |
| --- | --- | --- |
| Dataset reader | Normalized messages with text parts, typed `{kind, ref}` parts, and optional ASR conditioning (`prompt`, `language`) | Resolve `data.media_root`, reject inline bytes and per-item metadata, and assign a stable slot order per occurrence (including repeated refs). Never drop a media part of a disabled kind: fail fast so its placeholder is never trained on without media. |
| [Text parser](../data/parse.py) | Rendered text, `input_ids[N]`, `loss_mask[N]` | Render the complete prompt once and tokenize media rows with `truncation=False`. Keep role, tool, `assistant_prefix`, ignored-token and last-turn rules here. Stay unaware of media loading. |
| Media binding | Ordered `(slot_id, kind, ref, span)` | Locate placeholders in `input_ids[N]`, match them 1-to-1 by kind and order, and require `loss_mask == 0` on each `span`. Never rewrite text, tokenize, estimate feature lengths or emit SGLang wire fields. |
| [Prompt builder](../data/prompt_builder.py) | `PreparedPrompt` inside `PromptTask.payload` | Keep pretokenized text-only validation and truncation intact. For media rows, derive rendered text, `input_ids[N]`, `loss_mask[N]` and slots from one untruncated prompt; if `N > max_length` or a row contains a stray literal placeholder token in user/assistant text, count it as a client skip rather than pairing truncated IDs with full text or crashing mid-run. |

`span` is a half-open range `[start, end)` in `input_ids[N]` (`[p, p + 1)` for
single-placeholder kinds). A video whose embedded audio track is enabled uses
the kind `video_with_audio` (one slot, one file reference). Because SGLang
enables `use_audio_in_video` at request scope, a single request never mixes
`video` and `video_with_audio`; standalone `audio` clips in the same
conversation keep their own `audio` slots.

### Expansion rules

An expansion rule declares what one slot of a kind may become on Path A. The
client resolves its token IDs once at setup and sends the rule with each slot,
keeping the capture plugin free of tokenizer and model imports. Each expanded
*region* must match:

```text
prefix  run  (between run)*  suffix
```

where each `run` is a media interval reported by SGLang filled with one of the
rule's `placeholder_ids`. Each separator element matches either one exact token
ID or one-or-more token IDs drawn from a fixed set (such as timestamp digits
and punctuation). `between = None` permits a single run only; `between = []`
permits adjacent runs that touch.

| Target family and kind | Placeholder IDs | Prefix | Between runs | Suffix |
| --- | --- | --- | --- | --- |
| `Qwen3-ASR`, `Qwen3-Omni`, `Qwen3-VL`, `Qwen3.5`, `Cosmos3` — `audio` or `image`; `Qwen3-Omni` — `video` | Kind's placeholder ID | None | Single run (`None`) | None |
| `MiniCPM-o` / `Bailing-MM` — sliced `image` or multi-frame `video` | Kind's placeholder ID | Delimiter before slice, if outside template | Slice/frame delimiter sequence | Trailing delimiter, if outside template |
| `Qwen3-VL` / `Qwen3.5` — `video` (one run per temporal patch) | `<\|video_pad\|>` | Timestamp set, `<\|vision_start\|>` | `<\|vision_end\|>`, timestamp set, `<\|vision_start\|>` | `<\|vision_end\|>` |
| `Qwen3-Omni` — `video_with_audio` (inside template `<\|vision_start\|>…<\|vision_end\|>`) | `<\|video_pad\|>`, `<\|audio_pad\|>` | `<\|audio_start\|>` | Runs touch (`[]`) | `<\|audio_end\|>` |

`Cosmos3` video needs its own check. `Cosmos3ForConditionalGeneration` uses the
Qwen3-VL processor. `Cosmos3EdgeForConditionalGeneration` writes a timestamp
before every frame and replaces the template's outer vision markers, so its slot
`span` covers three tokens, `<|vision_start|>`, the placeholder and
`<|vision_end|>`.

Setup fails if a template places a token right after a slot that could continue
its region (prevented by closing markers such as `<|vision_end|>` or
`<|audio_end|>`). Onboarding another Path A target or media kind requires only
a rule registration and unit tests—no wire-format or algorithm change.

### Supervised text and ASR conditioning

Supervise the target's own greedy/sampled replies by default, generated on the
same SGLang / SGLang-Omni version and media preprocessing config as capture.
Training on dataset ground-truth replies/transcripts is an explicit opt-in.

**A row may contain media and no text.** This is the normal ASR case. The
prompt is still never empty, because the template adds role markers and the
audio delimiters. Slot binding and mask alignment therefore need no special
case, and the draft reads the audio through the target hidden states captured at
the audio positions. The reply must supply every supervised token:

- With no forced language, Qwen3-ASR answers a silent clip with
  `language None<asr_text>`, which leaves four supervised tokens and is trained.
- With a forced language, an empty transcript leaves only the end-of-turn token.
  It falls below `min_loss_tokens` and is counted as a skip.

Chat/Omni targets and dedicated ASR/translation targets differ in three prompt
invariants. On Path B the stage's request builder already applies them, and the
client sends only `language` and `prompt`. On Path A the parser must preserve
them:

1. **System-turn isolation (persona vs. ASR hotword biasing):**
   - Chat and Omni models (`Qwen3-Omni`, `MiniCPM-o`, `Ming-Omni`) use a
     configured default `system_prompt` when a row has no `system` message.
   - Dedicated ASR models use `system` (or an instruction suffix) strictly for
     per-row vocabulary/context biasing (`prompt` in `Qwen3-ASR`,
     `Fun-ASR-Nano`, `MOSS-Transcribe-Diarize`, and single-line `prompt` in
     `Ming-3.0-asr-tiny`), while fixed-prompt models (`ARK-ASR-3B`) ignore
     `prompt` and `Nemotron Transcribe` treats `prompt` as an instruction
     override. ASR templates must set `system_prompt = None` so audio-only rows
     never receive a persona prompt that corrupts acoustic biasing.
   - Qwen3-ASR's template drops text in the user message. Reject such a row, so
     that a hotword list in the wrong place is not lost unnoticed.
2. **Generation-prompt rendering and forced `assistant_prefix` (`loss_mask = 0`):**
   - Setup probes the template with a sample conversation and fails if media
     placeholders or supervised reply tokens vanish, unless the target uses
     generation-prompt rendering.
   - Official ASR templates such as `Qwen3-ASR` drop historical assistant turns
     and user text. Furthermore, rows with a forced language or continuation
     hint prefill tokens inside the assistant header—for example, `Qwen3-ASR`
     prefills `language English<asr_text>`, `Ming-3.0-asr-tiny` prefills `en` /
     `zh`, and `Sophon-Realtime` supports `assistant_prefix`.
   - For generation-prompt targets (and any row with a forced assistant
     prefix), the parser renders one complete string:
     `generation_prompt + forced_assistant_prefix + supervised_reply + end_of_turn`.
     Tokens in `generation_prompt + forced_assistant_prefix` receive
     `loss_mask = 0`; only `supervised_reply + end_of_turn` receives
     `loss_mask = 1`.
   - When `language` is *not* forced on `Qwen3-ASR`, the model itself predicts
     `language <CanonicalName><asr_text>` before the transcript (`loss_mask = 1`).
     Target-generated replies include this header automatically. If training on
     raw dataset `transcript`s without target regeneration, rows must either
     supply `language` or format the native header; bare transcripts without it
     fail the pre-training greedy-agreement check.
3. **One prompt for generation, capture and serving:**
   - Qwen3-ASR's template writes an empty system turn even without a `prompt`,
     and SGLang-Omni does the same. Native SGLang's `DEFAULT_ASR_PROMPT`, used by
     `/v1/audio/transcriptions` and for an empty `/generate` text, omits it.
   - Render the checkpoint's template and send that string to `/generate`, both
     when generating replies and when capturing. Before serving a draft through
     the native transcription endpoint, make its prompt match, or measure the
     acceptance length with the prompt it does use.

Media rows on Path A require one rendered string because SGLang tokenizes that
string around media features; segment-only encoders that build no string (such
as `Qwen4Parser`) are rejected at setup when `data.media_kinds` is non-empty.

## Transport and server contracts

### Path A: Native SGLang adapter and plugin alignment

[SGLangServerCaptureAdapter](adapters/server_capture.py) owns `/generate` and
`sampling_params.custom_params["spec_capture"]`, sharing identity, retry keys
(`gen=1` with `replace=True` on retry) and requested hidden layers across both
request forms:

| Validated row | `/generate` input | `spec_capture` instructions |
| --- | --- | --- |
| No slots | `input_ids`, batched as today | Existing `passthrough` tensors. Client verifies length `N`. |
| Bound slots | Rendered `text` plus `audio_data`, `image_data`, `video_data` (plain per-kind lists in slot order), **one row per concurrent request**. Set `use_audio_in_video` for `video_with_audio`. | `expand_mask` with `unexpanded_input_ids`, `unexpanded_loss_mask`, ordered slots + `ExpansionRule`s, `max_length`, `min_loss_tokens`, `min_anchor`, `anchor_span`, and output `features` names (`input_ids`, `loss_mask`, optional `attention_mask`). |

**Why one media row per request:** SGLang loads media and checks context bounds
before the capture plugin runs. In a batched `/generate`, one corrupt file,
trackless video or context overflow fails the entire batch. Concurrent
single-row requests isolate HTTP 400 errors to the offending task ID while
keeping server batching full in SGLang's scheduler. Before `POST /generate`,
the adapter registers all output feature names with `track_external_attempt` so
lost responses clean up every server-written tensor.

Let **L** be the unpadded expanded prefill length on the server. Every Path A
attempt disables prefix-cache reuse (or uses a fresh cache namespace) until
prefix reuse preserves unpadded IDs, media intervals and full prefill chunks:

1. **Copy synchronously on the scheduler thread.** In
   `CaptureHostOutput.consume`, read `req.origin_input_ids_unpadded` and
   convert inclusive `req.multimodal_inputs.mm_items[].offsets` pairs to
   half-open intervals before SGLang clears `req.multimodal_inputs` at prefill
   completion (`max_new_tokens = 0`). Require
   `len(origin_input_ids_unpadded) == len(origin_input_ids) == L` (holds for
   `TokenizerManager` 1-to-M expansion such as Qwen-VL/ASR/Omni, Cosmos3 and
   Bailing-MM, and for equal-length in-place padding such as MiniCPM-o; rejects
   models that expand 1-to-M inside scheduler `pad_input_ids`).
2. **Align regions.** Walk `unexpanded_input_ids` and
   `origin_input_ids_unpadded` in lockstep, assigning intervals by sequence
   position (SGLang merges multiple Qwen3-Omni videos into one `mm_items`
   entry). Match each slot's `ExpansionRule` and set `loss_mask = 0` across its
   region; require exact token-ID parity everywhere outside regions and copy
   the prepared `loss_mask` bit.
   - If a `video_with_audio` slot produces only video placeholder runs because
     an individual `.mp4` file has no audio stream (or raises HTTP 400 during
     audio extraction), classify the row as `ServerCaptureSkipped("missing_audio_track")`
     rather than a fatal alignment error. Server regressions that silently
     ignore `use_audio_in_video` are caught up front by the setup probe on a
     known audiovisual clip.
3. **Validate eligibility before writing.** Check tensor sequence axes against
   `L`, enforce `L <= max_length`, verify `sum(loss_mask) >= min_loss_tokens`,
   apply [`has_valid_anchor`](../data/loss_mask.py) (`min_anchor`,
   `anchor_span`), and compute `valid_anchor_count` matching
   [`eligible_anchors`](../algorithms/common/batch_shapes.py) (verified by a
   shared unit test without training imports in the plugin).
4. **Write atomically.** Write `aux`, optional `last_hidden`, `input_ids`,
   `loss_mask` and optional `attention_mask` in one `SpecCaptureSink` batch
   (identical across TCP, RDMA and `NvlinkArena`), then return `num_tokens = L`
   and `valid_anchor_count` in `meta_info["spec_capture"]`.

Token-alignment trace for a single slot `@` at index 2 expanding to `[2, 5)`:

```text
Index                    0   1   2   3   4   5   6   7
Prepared IDs             U   x   @   A   y   z
Parser loss_mask         0   0   0   0   1   1
Expanded IDs             U   x   m   m   m   A   y   z
Aligned loss_mask        0   0   0   0   0   0   1   1
```

Trace for a `Qwen3-VL` / `Qwen3.5` video with two temporal runs (`t` =
timestamp tokens, `[` / `]` = `<|vision_start|>` / `<|vision_end|>`):

```text
Index                    0   1   2   3   4   5   6   7   8   9  10  11  12  13  14
Prepared IDs             U   [   @   ]   A   y
Parser loss_mask         0   0   0   0   0   1
Expanded IDs             U   [   t   [   m   m   ]   t   [   m   m   ]   ]   A   y
Aligned loss_mask        0   0   0   0   0   0   0   0   0   0   0   0   0   0   1
```

### Path B: SGLang-Omni AR-stage capture

Most Family 1 and Family 2 checkpoints (`Qwen3-ASR`, `Fun-ASR-Nano`,
`ARK-ASR-3B`, `MOSS-Transcribe-Diarize`, `Hy-SimulMT`, `Nemotron Transcribe`,
`Ming-3.0-asr-tiny`, `Ming-3.0-audio-flash`, `Ming-Omni`,
`Index-Translate Omni / Echo-S2TT`, `Sophon-Realtime`) run media preprocessing
and encoders in `SGLang-Omni` stages (`SimpleScheduler`) and execute their LLM
decoder in an `OmniScheduler` stage backed by upstream SGLang's scheduler and
`ModelRunner`.

Instead of duplicating each model's Python request builder and audio/VAD
preprocessor on the SpecForge client, Path B captures directly at the
`OmniScheduler` AR stage:

1. **Text-output pipeline topology:** Pipelines with a speech stage, such as
   `Qwen3-Omni`, `Ming-Omni` and `Sophon-Realtime`, launch with
   `sgl-omni serve --text-only`, so `Talker` and `Code2Wav` are never
   instantiated. The flag selects the pipeline's `text` variant. The ASR
   pipelines have none and reject it, so launch them without it. The capture
   server turns off the prefix cache, because a prefix hit would leave the
   reused rows out of the capture. It also removes the draft that SGLang-Omni
   serves by default for several ASR models.
2. **Stage-authoritative prompt & span masks:** Upstream `SGLang-Omni` stages
   encode the media and build the exact expanded prompt `input_ids[L_prompt]`
   (including any forced `language` / `assistant_prefix` tokens) alongside
   `input_embeds`.
   - For single-turn ASR/translation (all Family 1 targets) and last-turn-only
     Omni supervision (`train_only_last_turn = True`), the stage request builder
     appends tokenized `reply_ids` for a single `max_new_tokens = 0` prefill.
     Generate on-policy replies in an earlier request: capture reads prefills
     only, so states computed while decoding a reply would be missing.
     The expanded sequence has length `L = L_prompt + L_reply` with
     `loss_mask = [0] * L_prompt + [1] * L_reply`—requiring no client
     placeholder regexes even when preprocessing inserts dynamic VAD timestamps
     (`Index-Echo-S2TT`).
   - For multi-turn Omni conversations with `train_only_last_turn = False`, the
     request builder records exact `(start, end)` supervised assistant spans as
     it assembles turn segments around expanded media chunks.
3. **Shared `ForwardObserver` and `SpecCaptureSink`, with no SGLang-Omni
   change:** SGLang-Omni never calls `load_plugins()`, its `ModelWorker` skips
   the `TpModelWorker` step that publishes observer output, and `OmniScheduler`
   never polls deferred responses. The capture server is therefore started
   through the plugin:

   ```bash
   python -m specforge_sglang_capture.omni_server --layer-ids 2,8,14,20,25 \
     serve --model-path Qwen/Qwen3-ASR-1.7B
   ```

   This module wraps `sgl-omni` and adds the missing steps in each stage
   process. SGLang-Omni starts stages with `spawn`, which imports the module
   again there. Startup fails if a method that it wraps no longer exists. The
   stage then runs the same layer hooks, validates `L <= max_length` and anchor
   eligibility, and writes `{aux, last_hidden, input_ids, loss_mask}` through
   `SpecCaptureSink`.
4. **One request per clip:** `POST /spec_capture` takes `{audio, language?,
   prompt?, reply?}` and the capture fields, with `reply_mask` in place of
   `expand_mask`. Without `reply`, the server transcribes the clip greedily and
   then captures those exact token IDs, so replies are on-policy by default. The
   response has the same metadata as Path A. `OmniServerCaptureAdapter` is a
   subclass of `SGLangServerCaptureAdapter` that changes only the request.
5. **Stored IDs:** Stages put content hashes at the media positions of
   `origin_input_ids` for the prefix cache. The capture restores the placeholder
   IDs, so `input_ids` holds vocabulary IDs only.

In both paths, the resulting training sample has `input_ids[1, L]`,
`loss_mask[1, L]` and `hidden_states[1, L, K*D]`. Media positions have
`attention_mask = 1` and `loss_mask = 0`; batch padding has both `0`.

## Results, skips and failure isolation

Every capture task resolves to one of three outcomes across online and offline
execution:

| Result | Trigger | Handling |
| --- | --- | --- |
| `SampleRef` | Prefill capture, mask alignment/construction, eligibility checks and store write all succeeded. | Commit with server-reported `num_tokens = L` and `valid_anchor_count`. |
| `ServerCaptureSkipped(task_id, reason)` | Unexpanded or expanded length `> max_length`; `< min_loss_tokens` or no valid anchor; stray literal placeholder in a row's text; trackless video under `video_with_audio`; or HTTP 400 from unreadable/corrupt media or server context overflow. | Write nothing, release any tracked attempt keys, and **do not retry**. Count separately by reason; offline preparation continues. |
| `ServerCaptureFailure(task_id, reason, retryable)` | Transport timeout/5xx (`retryable = True`), or deterministic contract bug: token-ID mismatch outside regions, missing `mm_items`, unsupported `mtp_hidden`, or tensor shape mismatch (`retryable = False`). | Retry transient errors only; fail fast on non-retryable contract violations. |

- **Fail-loud skip budget (`data.max_skipped_fraction`):** Log skip counts and
  first reasons, and abort the run if the skipped fraction exceeds the
  configured threshold after warmup. This prevents a wrong `data.media_root`,
  broken template or undersized `data.max_length` (default 2048, easily
  exceeded by video or long audio; 10,000 positions × 5 layers × width 1024 in
  bf16 ≈ 100 MB) from silently training on short text-only rows alone.
- **Online step scheduling:** Because server-side skips make total yielded
  samples unknown ahead of expansion, media runs require explicit
  `training.max_steps` or `training.total_steps` and surface early stream
  exhaustion cleanly.
- **No mid-media truncation:** Keep server automatic input truncation disabled
  on capture servers.

## Composite and hybrid target layout

Family 1 and Family 2 checkpoints ship four distinct directory and config
structures that `specforge/checkpoint/` must resolve uniformly (extending
[#1379](https://github.com/sgl-project/SpecForge/pull/1379)) without
model-name-specific branches in training code:

1. **Package subdirectories (`model.target_subdir`):** Multi-stage bundles such
   as `Sophon-Realtime` (`thinker/`, `talker/`, `voices/`) and
   `Index-Translate` place the LLM config and weights inside a subdirectory
   rather than the repository root. Resolve decoder config and weights relative
   to `target_subdir` when set.
2. **Nested text config (`model.target_text_config_path`):** Resolve the
   decoder text config along an explicit dotted path or automatic probe order
   (`thinker_config.text_config` → `llm_config` / `llm_conf` → `text_config` →
   root). Inherit `tie_word_embeddings` strictly along that ancestor chain
   (leaf overrides parent; sibling subtrees such as `talker_config` are never
   consulted) and record the resolved path in resume provenance.
3. **Decoupled tokenizer path (`model.tokenizer_path`):** Checkpoints such as
   `Ming-flash-omni-2.0` omit root tokenizer files and fall back to a companion
   repository (`Ming-flash-omni-Preview`). Support an explicit
   `model.tokenizer_path` override recorded in provenance.
4. **Frozen weight prefixes and hybrid backbones:** Support `model.*`,
   `language_model.model.*`, `thinker.model.*` and `llm.model.*` (plus explicit
   `model.embedding_key` / `model.lm_head_key` overrides) when loading frozen
   `embed_tokens` and `lm_head`. Hybrid SSM / linear-attention targets
   (`NemotronH` in `Nemotron Transcribe`, `LingV3` with Kimi Delta Attention in
   `Ming-3.0-audio-flash`, `Qwen3.5` in `Index-Translate`) require **no**
   recurrent modules in DFlash/DSpark drafts: single-pass `max_new_tokens = 0`
   prefill capture involves no SSM state rollback, and the pure-attention draft
   consumes only `aux_hidden_states` and the frozen token tables.

## Before enabling a target

- **Capability-based draft gating & de-modalized providers:** Algorithms
  declare whether media placeholder IDs in the prefix are safe.
  [Planning](../application/planning.py) checks the resolved draft config—not
  just the algorithm name—so DFlash2 with `spec_config.mtp` (DMTP) is rejected
  for media while text-only DMTP is unaffected. Media runs keep the standard
  feature contract, allowing removal of `(mode, modality)` provider keys and
  `ServerInputAdapter` in [providers.py](../algorithms/common/providers.py)
  without breaking existing text configs.
- **Strict training-plane import boundary:** Enforce an AST import rule in
  `tests/test_runtime/test_training_boundaries.py` forbidding media libraries
  and media-binding modules inside `algorithms/`, `training/`, `modeling/` and
  `losses/`. `training/assembly.py` and `training/disaggregated.py` are exempt,
  because they prepare a run's prompts.
- **Pruned draft vocabulary:** Count token frequencies strictly over supervised
  positions (`loss_mask == 1`) as `generate_vocab_mapping_file` does today, so
  media placeholder IDs never pollute the draft vocabulary.
- **Server readiness checks:** When `data.media_kinds` is non-empty on Path A,
  omit `--skip-tokenizer-init` in the [launcher](../launch_plan.py) and verify
  in `/server_info` that `skip_tokenizer_init` is false,
  `spec_capture_expand_mask` is true on every scheduler and all servers report
  identical `mm_process_config`. Planning rejects
  `server_capture_prefix_cache: true`. On Path B, verify that the AR stage
  reports `spec_capture_reply_mask: true` in `/model_info`. Only the capture
  launcher sets it, and the launcher also turns off the prefix cache.
- **Pre-training greedy-agreement & draft-position parity:** On a held-out
  slice, verify that `argmax(lm_head(captured_last_hidden))` matches the
  target's greedy token at supervised positions (a 1-token mask or prefix shift
  drops agreement near 0%). Verify that 1D draft positions in
  [inputs.py](../algorithms/objectives/inputs.py) match the live SGLang /
  SGLang-Omni draft worker after media expansion (especially on 3D M-RoPE /
  TM-RoPE targets such as `Qwen3-Omni`, `Qwen3-VL` and `Qwen3.5`).

### Target enablement roadmap (Families 1 & 2)

| Phase | Target(s) | Runtime path & kinds | Prerequisite work |
| --- | --- | --- | --- |
| **1a** | `Qwen3.5` | Path A · `image`, `video` | None in SGLang. 4B validated end-to-end (capture, training, serving) in [#1410](https://github.com/sgl-project/SpecForge/pull/1410). |
| **1b** | `Qwen3-VL` (dense & MoE), `Cosmos3-Nano` (Reasoner) | Path A · `image`, `video` | Fix dense `Qwen3VLForConditionalGeneration.set_dflash_layers_to_capture` in SGLang (`Qwen3LLMModel` lacks the inner setter), as [sglang#60437](https://github.com/sgl-project/sglang/pull/60437) does; with that change `Qwen3-VL-2B` passes live capture; add the `Cosmos3` rules described [above](#expansion-rules) and a layer-capture setter for `Cosmos3Edge`, which has none. |
| **1c** | `Qwen3-ASR` | Path B · `audio` | None in SGLang or SGLang-Omni. 1.7B validated end-to-end (capture, training, serving) in [#1416](https://github.com/sgl-project/SpecForge/pull/1416) and [#1417](https://github.com/sgl-project/SpecForge/pull/1417). |
| **1d** | `Qwen3-Omni` (`30B-A3B` Thinker), `MiniCPM-o 4.5` | Path A · `audio`, `image`, `video`, `video_with_audio` | Forward capture hooks from outer wrappers (`Qwen3OmniMoeForConditionalGeneration`, `MiniCPMO`) to the Thinker/LLM; resolve `thinker_config.text_config` & `thinker.*` weights; honor `use_audio_in_video` in SGLang's `qwen_vl.py` (`use_audio_in_video=False` is currently hardcoded at the pinned commit). Path B is an alternative: SGLang-Omni's wrappers for both already have the hook, but its capture takes audio only so far. |
| **2a** | Family 1 stage-encoded ASR & translation: `Fun-ASR-Nano`, `ARK-ASR-3B`, `MOSS-Transcribe-Diarize`, `Ming-3.0-asr-tiny`, `Hy-SimulMT`, `Nemotron Transcribe` | Path B · `audio` | `Fun-ASR-Nano` and `ARK-ASR-3B` pass live capture in [#1414](https://github.com/sgl-project/SpecForge/pull/1414) and need a draft preset. SGLang-Omni's wrapper for `MOSS-Transcribe-Diarize` also has `set_dflash_layers_to_capture`, and capture from it is untested. The other three have no such method in their SGLang-Omni model code. |
| **2b** | Family 2 stage-encoded Omni: `Ming-3.0-audio-flash`, `Ming-Omni`, `Index-Translate Omni / Echo-S2TT`, `Sophon-Realtime` | Path B · `audio`, `image`, `video` | Combine Path B AR-stage capture with composite checkpoint resolution (`target_subdir="thinker"` for `Sophon-Realtime` / `Index-Translate`, `tokenizer_path` fallback for `Ming-Omni`) and multi-turn segment `loss_mask` propagation. |

## Acceptance tests

| Case | Required result |
| --- | --- |
| Text-only row on the same target with media support off vs. on | Identical `input_ids` and `loss_mask` before batch padding, including tools, multi-turn history and `train_only_last_turn`. |
| Mainstream schema normalization (online & offline readers) | Typed-part `messages`, ShareGPT sidecar `images`/`audios`/`videos` columns, and flat ASR `{audio, transcript, language, prompt}` rows resolve `data.media_root` identically. |
| Inline media bytes or per-item media metadata in JSON | `data:...;base64`, `input_audio.data`, embedded byte blobs, `fps`, `max_pixels`, `audio_start`/`video_start` and frame lists fail fast at reader validation before dispatch. |
| ASR row with audio and no text, including a silent clip | Same alignment as a row with text. The silent clip is trained when the reply carries the language header, and is a counted skip when only the end-of-turn token is supervised. |
| ASR `system` hotword biasing vs. audio-only rows | Audio-only ASR rows render no persona `system` block; rows with `prompt` place context in `system` (`loss_mask = 0`); forced `language` / `assistant_prefix` tokens have `loss_mask = 0` while transcript tokens have `loss_mask = 1`. |
| Repeated and interleaved audio, image and video slots (including adjacent videos and `video_with_audio` beside standalone `audio`) | Collapsing expanded regions recovers unexpanded IDs and `loss_mask` exactly; delimiters and timestamp-like user text outside regions match verbatim. |
| Trackless `.mp4` under `video_with_audio` vs. server ignoring `use_audio_in_video` | Trackless `.mp4` yields `ServerCaptureSkipped` without failing siblings; a server that ignores `use_audio_in_video` on the audiovisual setup probe fails before capture starts. |
| Stray literal placeholder token in a dataset row vs. broken template at setup | Broken template fails the setup probe immediately; an individual dataset row with a literal placeholder in text becomes a counted client skip bounded by `data.max_skipped_fraction`. |
| Bad media file or context overflow next to a valid row; high skip rate | Only the bad row is skipped without retry; exceeding `data.max_skipped_fraction` aborts the run with reason counts. |
| Media with DMTP (`spec_config.mtp`), non-AR target (RNN-T / dLLM), encoder-decoder target (Whisper / Cohere), missing rule, mismatched `mm_process_config` or `server_capture_prefix_cache: true` | Setup / planning fails with a clear diagnostic before any capture request. |
| Composite & hybrid checkpoints (`target_subdir`, `target_text_config_path`, `tokenizer_path` fallback, `NemotronH` / `LingV3` prefill) | Ancestor-only `tie_word_embeddings` (no `talker_config` leakage), frozen tables loaded, resume provenance recorded, and hybrid prefill hidden states captured cleanly. |
| Chunked prefill, lost response cleanup, and Path A / Path B parity | Chunked prefill matches single-forward capture; lost responses clean up all Mooncake / `NvlinkArena` keys; Path A and Path B write identical tensor layouts and draft positions match the serving worker. |
