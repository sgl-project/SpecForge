# Shared text preparation and multimodal capture in SGLang

**Design proposal.** Extend the [current SGLang capture path](DESIGN.md) to
train DFlash on text conditioned on audio, images or video. Model support still
requires the [checks below](#before-enabling-a-target).

A text-only conversation should produce the same token IDs and loss mask
whether it runs alone or alongside media examples on the same target. The
parser decides which text to supervise. A media binding step attaches
references to slots. SGLang determines how many positions each slot occupies.

Today the [adapter](adapters/server_capture.py) sizes passthrough tensors
and checks the captured sequence against the submitted ID count. A single
audio slot can expand to many positions on the server. Keep the existing
length check for text. For media, align the mask in the capture plugin,
which sees the final sequence and owns the tensor writes.

## Scope

| Dimension | Supported | Not covered |
| --- | --- | --- |
| Server | SGLang at the commit pinned in `pyproject.toml` | SGLang Omni, whose separate scheduler needs its own capture implementation |
| Media kinds | Audio, image, video, and video with its own audio track, in any order and number per row | A kind with no [expansion rule](#expansion-rules) for the target. Setup rejects it. |
| Target input | Media positions sit in the decoder sequence | Encoder-decoder targets such as Whisper, where the draft cannot see the audio positions |
| Target output | One text token per decode step | Speech codes |
| Draft | DFlash first. DFlash2, DSpark and Domino read the same anchor blocks and can declare the same capability. | Objectives that embed every prefix ID: EAGLE-3, P-EAGLE and MTP. Also any draft with `spec_config.mtp` ([DMTP](../../docs/sections/concepts/DMTP.md#capture-contract)), whose native MTP states depend on the whole prefix. |

All kinds share one contract. Each slot expands to one *region*, and every
position in a region has loss zero. A region is not always one run of a
placeholder ID. Qwen3-VL puts timestamps between video frames, and a video
with its audio track interleaves two placeholder IDs.

## Where the paths meet

```mermaid
flowchart TB
  C["Conversation with ordered parts"]
  subgraph T["Shared text pipeline · every conversation"]
    R["Normalize roles and render once"] --> P["Tokenize the whole prompt and mark supervision"]
  end
  subgraph M["Multimodal extension · only when present"]
    B["Locate placeholders and bind media one-to-one"]
  end
  C --> R
  C -.->|"Ordered media references"| B
  P -.->|"IDs and mask"| B
  P -->|"Text, IDs, mask"| J["PreparedPrompt"]
  B -.->|"Bound slots"| J
  J --> A["SGLang adapter · choose per row"]
  subgraph S["SGLang capture server"]
    I["Use supplied IDs"] --> F["Target prefill"]
    E["Expand slots and encode media"] --> F
    F --> K["Capture plugin · verify IDs and align mask"]
  end
  A -->|"Text only · passthrough · batched"| I
  A -->|"Text + media + expand_mask · one row per request"| E
  K --> W["One write to the feature store"]
  W --> D["Same training tensors for both paths"]
```

An ordinary LLM and a text-only request to an Omni model both take the
passthrough path. The target fixes the text rules for the run. The slots in
each row, not a run-level modality setting, select the request format.

## Client contract

Bind the target tokenizer revision, chat template, system prompt, tool and
thinking options, and supervision policy once. Use the same settings for
online production and [offline preparation](../../scripts/prepare_hidden_states.py).
If the model distributes its template with its processor, resolve it at setup.
Changing the template is an explicit configuration change.

Bind the media preprocessing settings once too, because they change expanded
lengths. Frame sampling and pixel limits are SGLang server settings
(`mm_process_config`), and the Qwen processors ignore a per-request
`video_config`. Every capture server, and the server that generates replies,
must use the same values. Record them for resume.

| Owner | Produces | Boundary |
| --- | --- | --- |
| Dataset reader | Ordered messages with text parts and typed media parts | Assign a stable slot ID per occurrence, including repeated references. Online and offline preparation share one reader and must keep list content as a list. Never drop a media part: today its placeholder is rendered and trained on without the media. |
| [Text parser](../data/parse.py) | Rendered text, `input_ids[N]`, `loss_mask[N]` | Render the complete conversation once. Keep role, tool, ignored-token and last-turn rules here. Stay unaware of media kinds. Tokenize media rows without truncation. |
| Media binding | Ordered `(slot_id, kind, ref, span)` | Locate placeholders in `input_ids` and match them to references one-to-one by kind and order. Require loss zero on each span. Never rewrite text, tokenize, choose supervision, estimate feature lengths or emit SGLang request fields. |
| [Prompt builder](../data/prompt_builder.py) | `PreparedPrompt` carried in the existing `PromptTask.payload` | Reject missing, extra or mismatched bindings before dispatch. This includes a literal placeholder string in user or assistant text, which would otherwise take a slot. |

`PreparedPrompt` names a logical record. **N** is the length before expansion.
The existing text-only payload needs just IDs and a binary mask of equal length.
Keep the current validation and truncation of pretokenized text rows. A media
row additionally carries the rendered text and bound slots. Derive all fields
from the same complete prompt. If it already exceeds the limit, skip the row
before sending it. Never pair truncated IDs with full text.
Keep media bytes and feature tensors out of the [control plane](../runtime/CONTRACTS.md).
Accept an iterator or shard of rows without materializing a second dataset.

`span` is a half-open range in the prepared IDs. The supported kinds use
`[p, p + 1)`. A video whose audio track is used is one slot with one reference
and its own kind, `video_with_audio`. SGLang turns the track on for a whole
request, so reject a row that mixes videos with and without it. A separate
audio clip in the same row keeps its own slot.

### Expansion rules

An expansion rule says what one slot of a kind may become. The client resolves
its token IDs once at setup and sends the rule with each slot, so the plugin
needs no tokenizer or model code. A region must match

```text
prefix  run  (between run)*  suffix
```

where a run is one media interval reported by SGLang, filled with one of the
kind's placeholder IDs. Each separator is a sequence of exact IDs, plus at most
one stretch of IDs from a fixed set for text that varies, such as a timestamp.

| Target and kind | Placeholder IDs | Prefix | Between runs | Suffix |
| --- | --- | --- | --- | --- |
| Audio or image on the targets below, and Qwen3-Omni video | Its own | None | One run only | None |
| Qwen3-VL video, one run per temporal patch | Video | Timestamp, `<\|vision_start\|>` | `<\|vision_end\|>`, timestamp, `<\|vision_start\|>` | `<\|vision_end\|>` |
| Qwen3-Omni `video_with_audio` | Video and audio | `<\|audio_start\|>` | Runs touch | `<\|audio_end\|>` |

Setup fails if the template lets the token after a slot continue its region.
These templates always place `<|vision_end|>` or `<|audio_end|>` there.
Another target or kind needs a new rule and its tests, not a new wire format,
parser or algorithm provider.

### Supervised text

Supervise the target's own replies by default. Generate them on the same
SGLang version, with the same media preprocessing that capture will use.
Training on dataset transcripts is an explicit option.

The template must render every supervised turn. Setup renders a short probe
conversation and fails if its assistant text or a media placeholder is missing.
Some official templates only build an inference prompt. Qwen3-ASR's template
drops assistant turns and user text, so the parser finds nothing to supervise.
For such a target, the parser renders the generation prompt and appends the
reply and end-of-turn token. This is still one render of one complete string.

Media rows need that string, because it is what SGLang receives. `Qwen4Parser`
encodes a conversation as segments and never builds one, so setup rejects
media with it.

## One adapter, two request forms

The [SGLang adapter](adapters/server_capture.py) owns `/generate` and
`sampling_params.custom_params["spec_capture"]`. Keep identity, retry keys and
requested layers common to both forms.

| Validated row | Model input | Capture instructions |
| --- | --- | --- |
| No slots | `input_ids`, batched as today | Existing `passthrough` fields. The server preserves IDs and mask, and the client checks length N. |
| Bound slots | Rendered `text` plus any of `audio_data`, `image_data` and `video_data`, one row per request. Each list follows slot order within its kind. Set `use_audio_in_video` for `video_with_audio`. | Proposed `expand_mask` with `unexpanded_input_ids`, `unexpanded_loss_mask`, ordered slots with their expansion rules, length limit, sample requirements and the output feature names. Omit length-N passthrough tensors. |

**Send each media row in its own request.** SGLang loads media and checks the
context length before the capture plugin runs. In a batched request, one
unreadable file or overlong row raises an error for the entire batch, so valid
siblings are lost with it. Send these requests concurrently and restore
results by task ID. An HTTP error affects only its own task.

`expand_mask` names the features the plugin will write: `input_ids`,
`loss_mask` and, when the algorithm requires it, `attention_mask`. The adapter
registers these names with `track_external_attempt` before the request, so
cleanup covers a write whose response was lost.

Only SGLang loads media and runs the target encoders. References must resolve
on the server. The server processor may tokenize the rendered string. It must
not apply a second chat template or infer assistant spans.

## Server contract

**L** is the actual unpadded prefill length. For media, the
[capture plugin](../../plugins/sglang-spec-capture/README.md) needs the
expanded vocabulary IDs before cache padding (`origin_input_ids_unpadded`),
ordered media intervals and a complete capture, including all prefill chunks.
Use a fresh cache namespace per attempt until prefix reuse can preserve all three.
Cache hash IDs cannot index the draft vocabulary.

1. **Read the request on the scheduler thread.** In `CaptureHostOutput.consume`,
   copy `origin_input_ids_unpadded` and `multimodal_inputs.mm_items[].offsets`
   before handing work to the sink. SGLang clears `multimodal_inputs` in the
   same scheduler step once the request finishes. Offsets are inclusive pairs.
   Convert them to half-open intervals here. Require
   `len(origin_input_ids_unpadded) == len(origin_input_ids) == L`. Some models
   expand only the padded copy and are not supported.
2. **Align regions.** Walk the prepared and expanded IDs together. At each slot,
   match its [expansion rule](#expansion-rules), taking as many runs as fit, and
   set every loss bit in the region to zero. Every placeholder ID the rule
   lists must appear, so a server that ignores a video's audio track fails here.
   Everywhere else, require an exact ID match and copy the original mask bit.
   Consume both sequences and every reported interval completely. Assign
   intervals by position, not by `mm_items` entry. SGLang reports two
   Qwen3-Omni videos as one entry. This comparison uses the **same rendered
   prompt** before and after expansion. Inserting media into a string can
   itself change token boundaries.
3. **Validate before publishing.** Check every sequence axis against L, then
   the length limit and supervision. The algorithm supplies `min_loss_tokens`,
   `min_anchor` and `anchor_span`. Apply the same eligibility rule as
   [`has_valid_anchor`](../data/loss_mask.py) and count starts as
   [`eligible_anchors`](../algorithms/common/batch_shapes.py) does. The plugin
   carries its own copy, checked against both by a shared test, and needs no
   training imports. Reject unsupported filters during planning.
4. **Write once.** The plugin writes all requested tensors in one
   `SpecCaptureSink` batch. Only after success may it return feature specs,
   layer IDs and, for expanded requests, `num_tokens=L` and
   `valid_anchor_count` in `meta_info["spec_capture"]`. The adapter
   [validates the feature specs](capture.py) against L and adopts the
   reference. The online producer never reads back tensors or patches a mask
   in the NVLink arena.

In this example the slot `@` at index 2 expands to the region `[2, 5)`, marked
`m`. The supervised tokens `y` and `z` move from indices 4–5 to 6–7.

```text
Index                    0   1   2   3   4   5   6   7
Prepared IDs             U   x   @   A   y   z
Parser loss_mask         0   0   0   0   1   1
Expanded IDs             U   x   m   m   m   A   y   z
Aligned loss_mask        0   0   0   0   0   0   1   1
```

A Qwen3-VL video with two runs follows the same steps. Here `t` is timestamp
text, `[` and `]` are the vision markers, and the region is `[2, 12)`. The
outer markers belong to the template and must match exactly.

```text
Index                    0   1   2   3   4   5   6   7   8   9  10  11  12  13  14
Prepared IDs             U   [   @   ]   A   y
Parser loss_mask         0   0   0   0   0   1
Expanded IDs             U   [   t   [   m   m   ]   t   [   m   m   ]   ]   A   y
Aligned loss_mask        0   0   0   0   0   0   0   0   0   0   0   0   0   0   1
```

The initial DFlash sample has `input_ids[1,L]`, `loss_mask[1,L]` and
`hidden_states[1,L,D]`. The loader pads rows to a common batch width. Media
have attention 1 and loss 0. Batch padding has both bits zero. Neither the
trainer nor the objective needs media references.

## Results and failures

Each task ends in one of three results. Today every plugin error is retryable,
and the offline client raises on any failure.

| Result | When | Handling |
| --- | --- | --- |
| `SampleRef` | Capture, alignment and write all succeeded | Commit it with the server's `num_tokens` and `valid_anchor_count`. |
| `ServerCaptureSkipped(task_id, reason)` | The plugin found the row over the length limit, short of supervision or without an eligible anchor. Or SGLang returned HTTP 400 for the row, because its media is unreadable or expands past the context length. | Write nothing and do not retry. Count it apart from failures. Offline preparation continues. |
| `ServerCaptureFailure(task_id, reason, retryable)` | Any other error | Retry only transient transport or server errors. ID, slot, interval and shape mismatches are not retryable. |

- **Online** — Commit only validated `SampleRef` metadata. Use the server's
  expanded counts for scheduling. Set `training.max_steps` or
  `training.total_steps` when rows can be skipped after expansion. Surface
  early stream exhaustion.
- **Offline** — Pass the same prepared records to the [capture client](../offline_capture/client.py).
  Persist the aligned tensors in the existing file layout, then release the
  temporary objects. Retain the ID-only entry point for existing callers.
- **Skips** — Count them, log a reason, and stop the run when their share passes
  a configured limit. Otherwise a small `data.max_length` or a wrong media
  directory silently leaves only the text rows in training.
- **Truncation** — Never truncate through a media region. Keep SGLang's
  automatic input truncation off on capture servers.
- **Cleanup** — A rejected or lost response must release any uncommitted
  objects. No failed attempt publishes a ref.

`data.max_length` applies to expanded positions and defaults to 2048, which a
short video can exceed. Choose it together with the frame sampling settings and
the feature store size. Five captured layers of width 1024 in bf16 take
about 10 KB per position, or 100 MB for 10,000 positions.

## Before enabling a target

- Algorithms declare required tensors and whether placeholder IDs are safe.
  [Planning](../application/planning.py) checks that against the resolved draft
  config, not just the algorithm name: DMTP is DFlash2 or a sibling with
  `spec_config.mtp` set, and must be rejected for media. Its text-only runs are
  unaffected. Adding a media kind should require no new algorithm provider.
- Media runs keep `input_modality: text` and use its provider, so the
  `(mode, modality)` key in feature contracts and
  [providers](../algorithms/common/providers.py) and `ServerInputAdapter` have no
  role in them. Remove both in a separate change. Keep existing text
  configurations valid.
- Keep media binding and media libraries out of `algorithms/`, `training/`,
  `modeling/` and `losses/`. Enforce this with an import rule in
  `tests/test_runtime/test_training_boundaries.py`.
- Build a pruned draft vocabulary from the prepared IDs where the prepared loss
  mask is one, as `generate_vocab_mapping_file` does today. Placeholder IDs then
  never enter the counts.
- Resolve the target text config, embeddings and output head from the same
  decoder, including the Thinker in a composite model. Record that choice for
  resume. [#1379](https://github.com/sgl-project/SpecForge/pull/1379) covers
  the layout details.
- `data.media_kinds` names the media a run accepts. Empty, the default, keeps
  preparation text-only. When it is set, omit `--skip-tokenizer-init` in the
  [launcher](../launch_plan.py). For managed and external servers, check in
  `/server_info` that the tokenizer is loaded, that all servers share one
  `mm_process_config` and that the plugin advertises expansion support.
- Before training, measure on a held-out slice how often the target's greedy
  choice at each supervised position equals the label. A low rate means that
  the captured input differs from the one that produced the reply.
- Check the [one-dimensional draft positions](../algorithms/objectives/inputs.py)
  on a live server. At the pinned commit, SGLang's DFlash worker also uses
  one-dimensional positions without a rotary offset. Defer multi-axis draft
  positions until training and serving agree on them.

Enable targets in this order:

| Target | Kind | Work needed first |
| --- | --- | --- |
| Qwen3.5 | Image and video | Nothing in SGLang. The 4B model passes live capture, training and serving in [#1410](https://github.com/sgl-project/SpecForge/pull/1410). |
| Qwen3-VL | Image and video | Fix `set_dflash_layers_to_capture` for the dense models in SGLang. It calls a setter that their language model lacks, so a capture server cannot start. The MoE models have the setter but have not been run. |
| Qwen3-ASR | Audio | Add `set_dflash_layers_to_capture` to the SGLang wrapper. Render from the generation prompt, as described [above](#supervised-text). |
| Qwen3-Omni | Audio, image and video | Forward the capture hooks from the outer SGLang wrapper to the Thinker. Load the Thinker's embeddings and output head. |
| Qwen3-Omni | `video_with_audio` | Make SGLang's Qwen processor honor `use_audio_in_video`. At the pinned commit it accepts the field, ignores it and computes positions as if it were false. |

## Acceptance tests

| Case | Required result |
| --- | --- |
| Text-only row on the same target, with media support off and on | Identical IDs and loss mask before batch padding, including tools, multiple turns and last-turn-only supervision. |
| Repeated and interleaved audio, image and video slots, including adjacent videos | Collapsing the regions recovers the original IDs and mask exactly. Delimiters outside the regions are checked too. |
| Video next to user text that looks like a timestamp | The user text stays outside the region and matches exactly. |
| Video with its audio track, alone and beside a separate audio clip | Two slots in the second case. A row that mixes videos with and without the track is rejected before dispatch. |
| Server ignores the track, a frame's placeholder tokens are missing, or other text appears between frames | A non-retryable failure and no published reference. |
| List content through the online and offline readers | Identical prepared records. |
| Template that drops assistant turns or media | Setup fails, unless the target uses generation-prompt rendering. |
| Literal placeholder string in user or assistant text | Rejected on the client. No request is sent. |
| Media with DFlash2 and `spec_config.mtp` set | Setup fails. The same draft without `spec_config.mtp` is accepted. |
| Kind without a rule, media with a parser that builds no rendered string, different media settings between servers, or a server without expansion support | Setup fails before any capture. |
| Unreadable media or a context overflow next to a valid row | Only the bad row is skipped. The valid row is captured without a retry. |
| Missing binding, changed text ID or incomplete prefill | A non-retryable failure and no published reference. |
| Media prompt split across prefill chunks | Same IDs, mask and tensor shapes as a single-forward capture. |
| Expanded length exceeds the limit or the final mask has no valid anchor | A counted skip reaches neither the trainer nor an offline file. |
| Response lost after the server write | Cleanup removes every feature, including `input_ids` and `loss_mask`. |
| Same row captured online and offline | Matching IDs, masks, layer order, tensor shapes and position convention. Text and media rows can share a padded training batch. |
| Draft positions for a media prompt | Training and the SGLang DFlash worker use the same positions after expansion. |
