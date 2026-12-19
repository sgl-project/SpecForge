# Shared text preparation and multimodal capture in SGLang

**Design proposal.** Extend the [current SGLang capture path](DESIGN.md) to
train DFlash on text conditioned on audio or images. Model support still
requires the [checks below](#before-enabling-a-target).

A text-only conversation should produce the same token IDs and loss mask
whether it runs alone or alongside media examples on the same target. The
parser decides which text to supervise. A media handler binds references to
slots. SGLang determines how many positions each slot occupies.

Today the [adapter](adapters/server_capture.py) sizes passthrough tensors
and checks the captured sequence against the submitted ID count. A single
audio slot can expand to many positions on the server. Keep the existing
length check for text. For media, align the mask in the capture plugin,
which sees the final sequence and owns the tensor writes.

## Where the paths meet

```mermaid
flowchart TB
  C["Conversation with ordered parts"]
  subgraph T["Shared text pipeline · every conversation"]
    R["Normalize roles and render once"] --> P["Tokenize the whole prompt and mark supervision"]
  end
  subgraph M["Multimodal extension · only when present"]
    B["Validate and bind media by slot ID"]
  end
  C --> R
  C -.-> B
  P -->|"Text, IDs, mask, slots"| J["PreparedPrompt"]
  B -.->|"Ordered media references"| J
  J --> A["SGLang adapter · choose per sample"]
  subgraph S["SGLang capture server"]
    I["Use supplied IDs"] --> F["Target prefill"]
    E["Expand slots and encode media"] --> F
    F --> K["Capture plugin · verify IDs and align mask"]
  end
  A -->|"Text only · passthrough"| I
  A -->|"Text + media + expand_mask"| E
  K --> W["One write to the feature store"]
  W --> D["Same training tensors for both paths"]
```

An ordinary LLM and a text-only request to an Omni model both take the
passthrough path. The target fixes the text rules for the run. The contents
of each row select the request format.

## Client contract

Bind the target tokenizer revision, chat template, system prompt, tool and
thinking options, and supervision policy once. Use the same settings for
online production and [offline preparation](../../scripts/prepare_hidden_states.py).
If the model distributes its template with its processor, resolve it at setup.
Fail setup if the chosen template cannot represent the enabled media kinds.
Changing the template is an explicit configuration change.

| Owner | Produces | Boundary |
| --- | --- | --- |
| Dataset reader | Ordered messages with text parts and typed media slots | Assign a stable slot ID per occurrence, including repeated references. Normalize a flat audio/transcript pair into a user input and assistant reply here. |
| [Text parser](../data/parse.py) | Rendered text, `input_ids[N]`, `loss_mask[N]`, slot IDs and token offsets | Render the complete conversation once. Keep role, tool, ignored-token and last-turn rules here. Each expandable slot starts as one token with loss zero. |
| Media handler | Ordered `(slot_id, kind, ref)` bindings | Validate the media kind and reference. Never rewrite text, tokenize, choose supervision, estimate feature lengths or emit SGLang request fields. |
| [Prompt builder](../data/prompt_builder.py) | `PreparedPrompt` carried in the existing `PromptTask.payload` | Match slots and references one-to-one by ID, kind and order. Reject missing, extra or mismatched bindings before dispatch. |

`PreparedPrompt` names a logical record. **N** is the length before expansion.
The existing text-only payload needs just IDs and a binary mask of equal length.
Keep the current validation and truncation of pretokenized text rows. A media
row additionally carries the rendered text, slots and references. Derive
all fields from the same complete prompt. If it already exceeds the limit,
skip the row before sending it. Never pair truncated IDs with full text.
Keep media bytes and feature tensors out of the [control plane](../runtime/CONTRACTS.md).
Accept an iterator or shard of rows without materializing a second dataset.

## One adapter, two request forms

The [SGLang adapter](adapters/server_capture.py) owns `/generate` and
`sampling_params.custom_params["spec_capture"]`. Keep identity, retry keys and
requested layers common to both forms.

| Validated row | Model input | Capture instructions |
| --- | --- | --- |
| Empty slots and bindings | `input_ids` | Existing `passthrough` fields. The server preserves IDs and mask, and the client checks length N. |
| Bound slots | Rendered `text` plus `audio_data`, `image_data` or both | Proposed `expand_mask` with `unexpanded_input_ids`, `unexpanded_loss_mask`, ordered slot descriptors, length limit and sample requirements. Omit length-N passthrough tensors. |

For mixed input, group compatible requests and restore results by task ID.
One failed task must not invalidate successful siblings. Only SGLang loads
media and runs the target encoders. References must resolve on the server.
The server processor may tokenize the rendered string. It must not apply a
second chat template or infer assistant spans.

## Server contract

**L** is the actual unpadded prefill length. For media, the
[capture plugin](../../plugins/sglang-spec-capture/README.md) needs the
expanded vocabulary IDs before cache padding (`origin_input_ids_unpadded`),
ordered media intervals and a complete capture, including all prefill chunks.
Use a fresh cache namespace per attempt until prefix reuse can preserve all three.
Cache hash IDs cannot index the draft vocabulary.

1. Walk the original sequence and expanded IDs together. At each declared slot,
   check the expected kind and placeholder ID, consume its matching nonempty
   interval and set every loss bit there to zero. Intervals must be ordered,
   disjoint and in bounds.
2. Everywhere else, require an exact ID match and copy the original mask bit.
   Consume both sequences and all intervals completely. This comparison uses
   the **same rendered prompt** before and after expansion. Inserting media
   into a string can itself change token boundaries.
3. Check every sequence axis against L, enforce the length limit and validate
   supervision before publishing. The algorithm supplies `min_loss_tokens`,
   `min_anchor` and `anchor_span`. Count eligible starts using the
   [same rule as training](../data/loss_mask.py). Reject unsupported filters
   during planning. The plugin needs no training imports.
4. The plugin writes all requested tensors in one `SpecCaptureSink` batch.
   Only after success may it return feature specs, layer IDs and, for expanded
   requests, `num_tokens=L` and `valid_anchor_count` in `meta_info["spec_capture"]`.
   The adapter [validates the feature specs](capture.py) against L and adopts
   the reference. The online producer never reads back tensors or patches a
   mask in the NVLink arena.

In this example the slot `@` at index 2 expands to three media positions
marked `m`. The supervised tokens `y` and `z` move from indices 4–5 to 6–7.

```text
Index                    0   1   2   3   4   5   6   7
Prepared IDs             U   x   @   A   y   z
Parser loss_mask         0   0   0   0   1   1
Expanded IDs             U   x   m   m   m   A   y   z
Aligned loss_mask        0   0   0   0   0   0   1   1
```

The initial DFlash sample has `input_ids[1,L]`, `loss_mask[1,L]` and
`hidden_states[1,L,D]`. The loader pads rows to a common batch width. Media
have attention 1 and loss 0. Batch padding has both bits zero. Neither the
trainer nor the objective needs media references.

## Delivery and failures

- **Online** — Commit only validated `SampleRef` metadata. Use the server's
  expanded counts for scheduling. Set `training.max_steps` or
  `training.total_steps` when rows can be skipped after expansion. Count
  skips by reason and surface early stream exhaustion.
- **Offline** — Pass the same prepared records to the [capture client](../offline_capture/client.py).
  Persist the aligned tensors in the existing file layout, then release the
  temporary objects. Retain the ID-only entry point for existing callers.
- **Invalid alignment** — Fail the task on an ID, binding, interval or shape
  mismatch. A rejected response must release any uncommitted objects.
- **Unusable sample** — Retire an overlength row or one with insufficient
  supervision or no eligible anchor as a counted skip. Never truncate through
  a media interval. Retry only transient failures. No failed attempt publishes a ref.

## Before enabling a target

- Move input selection out of per-algorithm [providers](../algorithms/common/providers.py).
  [Planning](../application/planning.py) should select a feature contract by
  mode and check capabilities separately. Algorithms declare required tensors
  and whether placeholder IDs are safe. Adding a media kind should require
  no new algorithm provider. Keep existing text configurations valid.
- Resolve the target text config, embeddings and output head from the same
  decoder, including the Thinker in a composite model. Record that choice for
  resume. Require full auxiliary capture from the target wrapper. For media
  runs, omit `--skip-tokenizer-init` in the [launcher](../launch_plan.py) and
  verify that the plugin advertises expansion support in `/server_info`.
- Check the [one-dimensional draft positions](../algorithms/objectives/inputs.py)
  against the SGLang serving worker after expansion, including any rotary
  offset. Defer multi-axis draft positions and objectives that embed every
  prefix ID, such as EAGLE-3 and MTP, until training and serving agree on
  positions and media embeddings.

## Acceptance tests

| Case | Required result |
| --- | --- |
| Text-only row on the same target, with media support off and on | Identical IDs and loss mask before batch padding, including tools, multiple turns and last-turn-only supervision. |
| Repeated and interleaved audio/image slots | Collapsing the declared intervals recovers the original IDs and mask exactly. Delimiters outside the intervals are checked too. |
| Missing binding, changed text ID or incomplete prefill | No published reference. A valid sibling in the same request group still succeeds. |
| Expanded length exceeds the limit or the final mask has no valid anchor | A counted skip reaches neither the trainer nor an offline file. |
| Same row captured online and offline | Matching IDs, masks, layer order, tensor shapes and position convention. Text and media rows can share a padded training batch. |
