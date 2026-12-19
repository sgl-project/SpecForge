# ASR and Omni Model Adaptation Design

This document defines the system architecture for supporting Automatic Speech Recognition (ASR) models (such as **Fun-ASR-Nano** and **Qwen3-ASR**) and multimodal Omni models (such as **Qwen3-Omni-30B-A3B-Instruct**) in SpecForge.

The primary design goal is **maintainability, contract safety, and clean layer boundaries**: target audio/vision towers stay strictly on external capture servers, the control plane stays tensor-free, and the data/training planes remain modality-agnostic.

---

## 1. Motivation and Scope

### Why ASR and Omni Models Fit SpecForge
- **Low-entropy text decoding**: In ASR and audio-conditioned transcription, the speech waveform strongly constrains the target token sequence ($H(Y_t \mid X_{\text{audio}}, Y_{<t}) \approx 0$). Block-parallel drafters such as **DFlash (`block8`)** and **DFlash2** achieve high acceptance lengths with a single parallel forward pass per block.
- **Architectural alignment with SpecForge**: SpecForge already separates target execution from draft training across four planes ([`specforge/runtime/ARCHITECTURE.md`](../specforge/runtime/ARCHITECTURE.md)). Once the external capture server runs the audio/vision tower and target LLM prefill, the resulting intermediate hidden states already encode multimodal context.

### Phase 1 Scope
- **Target stage**: Accelerate **text / Thinker decoding** conditioned on audio (and optional image/video/text) prompts.
- **Draft families**: Algorithms that read target context via `aux_hidden_states` and query `embed_tokens` only on supervised text anchors (`loss_mask == 1`): **DFlash, DFlash2, DSpark, Domino** (gated via an explicit algorithm capability flag).
- **Capture backend**: **SGLang** (`plugins/sglang-spec-capture/`) for both **offline capture** (`scripts/prepare_hidden_states.py`) and **online disaggregated training** (`SGLangServerCaptureAdapter` + TCP/RDMA/`NvlinkArena`).
- **Position encoding**: Standard 1D RoPE on the draft side (with explicit serving-side RoPE offset verification before shipping 3D-TMRoPE target presets).

### Explicit Phase 2 / Non-Goals
- **No in-process target or audio-tower execution** inside the SpecForge trainer or producer.
- **No tensors in the control plane** (`PromptTask` / `SampleRef` remain strictly metadata-only under `assert_no_tensors`).
- **EAGLE-3 / P-EAGLE / MTP / DMTP multimodal support → Phase 2**: These protocols feed `embed_tokens(input_ids[:, 1:])` across the entire prefix including media placeholder tokens, which yields dummy constant vectors unless SGLang serving-side `inputs_embeds` parity is verified. Phase 1 gates them loudly in `planning.py`.
- **Multi-axis `position_ids` (3D TMRoPE / M-RoPE) → Phase 2**: Requires updating `prepare_blocks()` (`specforge/algorithms/objectives/inputs.py`), `mtp.py`, `canonical_data.py::pack()` (`varlen`), `server_capture.py` shape checks (currently `shape[1] == expected_len`, which breaks `[3, 1, L]`), `FeatureDataLoader._validate_refs` (uniform rank across mixed batches), and fixing the interleaved frequency-truncation bug in `specforge/modeling/draft/layers/rope/multiaxis.py`.
- **vLLM multimodal capture → Phase 2**: Current `vllm_client.py` posts `prompt: list[int]` to `/v1/completions` and asserts `token_ids == list(ids)`; multimodal support requires `/v1/chat/completions` and verified `ExampleHiddenStatesConnector` support for audio/omni.
- **Talker / audio codec token drafting → Phase 2**: Phase 1 accelerates `Thinker` / LLM text decoding only.

---

## 2. Architecture Overview

Modality handling is strictly isolated at **three thin boundaries**: (1) target config & frozen-table resolution, (2) backend-agnostic multimodal prompt preparation, and (3) single-writer server-side expansion in `plugins/sglang-spec-capture/`. The control plane, data plane, training plane, and Phase 1 draft models remain modality-agnostic.

```mermaid
flowchart LR
  subgraph CFG["Target Metadata & Frozen Tables (specforge/checkpoint)"]
    TL["resolve_target_text_config()<br/>(explicit path > thinker_config > text_config > root)"]
    TW["TargetWeights<br/>(embed_tokens & lm_head)"]
  end

  subgraph MOD["Backend-Agnostic Modality Layer (specforge/data/modalities)"]
    AD["TextInputAdapter | MultimodalInputAdapter<br/>(internal media/{image,audio,video}.py helpers)"]
  end

  subgraph CTRL["Control Plane (UNCHANGED, assert_no_tensors)"]
    PT["PromptTask<br/>(prompt_text, unexpanded_ids/mask, media URIs)"]
    SR["SampleRef<br/>(authoritative num_tokens + valid_anchor_count)"]
  end

  subgraph INF["Inference Plane + External SGLang Server"]
    SCA["SGLangServerCaptureAdapter<br/>(owns /generate wire format + expand_mask JSON)"]
    SRV["SGLang Server + plugins/sglang-spec-capture<br/>(Audio Tower + Target Prefill + SOLE ATOMIC WRITER)"]
    SCA --> SRV
  end

  subgraph DATA["Data Plane (UNCHANGED)"]
    FS["FeatureStore (Local / Mooncake TCP·RDMA·NvlinkArena)"]
    FDL["FeatureDataLoader -> TrainBatch"]
    FS --> FDL
  end

  subgraph TRAIN["Training Plane & Phase 1 Drafts (UNCHANGED)"]
    TR["Trainer -> DataParallelRunner -> DFlash / DFlash2 / DSpark / Domino"]
  end

  AD --> PT --> SCA
  SRV -->|"single-writer atomic put:<br/>aux + origin_input_ids_unpadded + expanded loss_mask"| FS
  SRV -->|"metadata only (num_tokens, valid_anchor_count)"| SR --> FDL
  TL --> TR
  TW --> TR
  FDL --> TR
```

### Load-Bearing Invariants Preserved
1. **Single-writer FeatureStore ownership**: `plugins/sglang-spec-capture` is the **sole atomic writer** of every tensor for a sample (`aux`, optional `last_hidden`/`mtp_hidden`, `input_ids`, `loss_mask`). The Producer never reads tensors back or calls `put()`, ensuring full compatibility with `MOONCAKE_PROTOCOL=nvlink` (`ArenaObjectClient.put_from` raises `RuntimeError` by design) as well as TCP/RDMA.
2. **No-tensor control plane** (`assert_no_tensors`): `PromptTask.payload` carries only JSON-safe strings, token ID lists, and media URIs/paths.
3. **Strict training-boundary AST rules**: `tests/test_runtime/test_training_boundaries.py` will be extended in PR 2 to forbid audio/media libraries and `specforge.data.modalities` inside `training/`, `algorithms/`, `modeling/draft/`, and `losses/`.

---

## 3. Gap Analysis Against Current `main`

| # | Area | Current Codebase State | Gap for ASR / Omni |
|---|---|---|---|
| 1 | **Target config & frozen table resolution** | `target_configuration()` (`specforge/checkpoint/resolve.py`), `native.py`, and `scripts/prepare_hidden_states.py:345` only check top-level `text_config` (`codec/target.py` intentionally rejects nested `text_config`; `assembly.py::_target_text_config` is dead code). `_TARGET_KEYS` in `specforge/checkpoint/target.py` lacks `thinker.*` / `llm.*` prefixes. | Composite checkpoints nest text config deeper (Qwen3-Omni: `thinker_config.text_config`, `thinker.model.embed_tokens.weight`; Fun-ASR-Nano: `llm_conf` / `llm.*`). `target_text_config_path` must also be threaded through loading, export, and provenance. |
| 2 | **Modality × Algorithm coupling** | `FeatureContract`, `OfflineDataProvider`, and `ServerStreamingProvider` are keyed by `(mode, modality)`, and `assembly.py` hard-rejects `input_modality != "text"` unless each algorithm registers its own `ServerInputAdapter`. `planning.py` hardcodes `input_modality != "text"` for `compact_teacher`. | Supporting $M$ modalities × $N$ algorithms causes $O(M \times N)$ duplication. Modalities should be decoupled from algorithm registrations, while incompatible draft families (EAGLE-3/MTP) are gated by an explicit capability flag. |
| 3 | **Single-writer server expansion** | `SGLangServerCaptureAdapter._spec_capture_payload()` sends static client-length `input_ids` / `loss_mask` passthrough; `plugins/sglang-spec-capture/specforge_sglang_capture/{capture,sink}.py` has no server-side mask expansion; `server_capture.py` computes `num_tokens` and `valid_anchor_count` from client `task.payload`. | Audio frames expand dynamically on the server. Moreover, SGLang's `pad_mm_tokens()` overwrites media spans in `req.origin_input_ids` with **out-of-vocabulary RadixCache hash IDs**; real-vocab expanded IDs live in `req.origin_input_ids_unpadded` with exact spans in `req.multimodal_inputs.mm_items[].offsets`. |
| 4 | **Dynamic length scheduling & filtering** | Online producer publishes `_online_schedule_payload(num_prompts=len(prompts))` before capture. Right-truncating an over-length expanded sample can drop all assistant tokens, crashing a single consumer rank in `normalize_sample()`. `scripts/prepare_hidden_states.py::_generate_shared_vocab_mapping()` runs before capture on `eagle3_dataset`. | Server-expanded samples must be validated against `max_length` and `loss_mask_filter` **before** publishing a `SampleRef`; online runs need explicit `training.max_steps` / `total_steps` plus structured `skipped_too_long` accounting; vocab mapping needs a well-defined pre-capture token source. |
| 5 | **Offline capture text hardcoding** | `scripts/prepare_hidden_states.py` directly calls `load_tokenizer()`, `build_eagle3_dataset()`, and `OfflineCaptureClient.capture_rows(input_ids, ...)`. | Offline preparation cannot reuse multimodal prompt preparation or server-side expansion. |

### External SGLang Prerequisites
Before end-to-end training of Qwen3-Omni or Qwen3-ASR on SGLang:
- Current SGLang exposes `set_eagle3_layers_to_capture` / `capture_aux_hidden_states` on `qwen3_vl.py`, whereas top-level `Qwen3OmniMoeForConditionalGeneration` (`qwen3_omni_moe.py`) and `Qwen3ASRForConditionalGeneration` (`qwen3_asr.py`) must expose/forward those hooks to their inner Thinker/LLM decoder.
- Disaggregated deployments must ensure local media file paths referenced in `PromptTask` are accessible from remote capture-server nodes (e.g., shared filesystem mount or HTTP/object-store URI).

---

## 4. Core Design Decisions & Boundaries

### 4.1 Single-Writer Server Expansion (`plugins/sglang-spec-capture/` + `server_capture.py`)
Rather than having the Producer read back tensors or write `loss_mask` after capture, **`plugins/sglang-spec-capture` performs lockstep mask expansion and writes every tensor atomically in one `SpecCaptureSink` batch**:

1. **Client side (`SGLangServerCaptureAdapter`)**:
   - Owns SGLang `/generate` wire serialization: converts canonical `PromptTask` into `text` + `audio_data` / `image_data` / `video_data`.
   - Attaches a small JSON `expand_mask` spec inside `custom_params["spec_capture"]`:
     `{unexpanded_input_ids, unexpanded_loss_mask, media_placeholder_token_ids, expected_media_items, max_length, min_loss_tokens}`.
2. **Server side (`plugins/sglang-spec-capture/specforge_sglang_capture/{capture,sink}.py`)**:
   - Advertises `"spec_capture_server_expansion": true` in `/server_info` so clients fail fast against older plugin builds.
   - In `CaptureHostOutput`, reads **`req.origin_input_ids_unpadded`** (never `req.origin_input_ids`, which contains out-of-vocab RadixCache hash IDs) and **`req.multimodal_inputs.mm_items[].offsets`**.
   - Verifies `len(mm_items) == expected_media_items` (fails loudly if SGLang silently dropped media).
   - Walks `origin_input_ids_unpadded` against `unexpanded_input_ids` in lockstep: verifies exact non-media token parity and expands each placeholder's `0` in `unexpanded_loss_mask` to `(end - start + 1)` zeros.
   - Enforces `expanded_len <= max_length` and `min_loss_tokens` / consecutive supervised token checks **before** publishing. If violated, returns a structured non-fatal skip reason (`skipped_too_long` / `insufficient_loss_tokens`) without writing a `SampleRef`.
   - Atomically writes `{aux, (last_hidden), (mtp_hidden), input_ids, loss_mask}` to `SpecCaptureSink` (works identically across TCP, RDMA, and `NvlinkArena`).
   - Returns authoritative `num_tokens` and `valid_anchor_count` in `meta_info["spec_capture"]`, which `SGLangServerCaptureAdapter._ref_from_result()` uses directly instead of reading `task.payload`.

### 4.2 Online Scheduling, Truncation Guardrails, and Vocab Mapping
- **Online step budget**: For `expansion_authority="server"` runs, `planning.py` requires explicit `training.max_steps` (or `training.total_steps`) rather than relying on pre-capture `len(prompts)` in `_online_schedule_payload()`.
- **Structured skips & fail-loud guard**: Over-length or post-expansion empty-mask samples are retired cleanly by the producer with visible `skipped_too_long` metrics; if the skip ratio exceeds a configurable threshold, the producer fails loudly so a misconfigured `max_length` is never silently masked.
- **Offline vocab mapping**: In `scripts/prepare_hidden_states.py`, `_generate_shared_vocab_mapping()` counts strictly over `unexpanded_loss_mask == 1` tokens (or `unexpanded_input_ids` excluding `media_placeholder_token_ids`) so it remains deterministic before server expansion.

### 4.3 Backend-Agnostic Modality Layer & `FeatureContract` De-Modalization
- **No layer inversion**: `specforge/data/modalities/` is strictly backend-agnostic. It never knows about SGLang `/generate` or vLLM wire formats. It outputs canonical `PromptTask` payloads (`prompt_text`, `unexpanded_input_ids`, `unexpanded_loss_mask`, `media: {"audio": [...], "image": [...], "video": [...]}`). Transport serialization lives exclusively in `SGLangServerCaptureAdapter` (and Phase 2 vLLM client).
- **Minimal concrete adapters (no premature 3-tier plugin framework)**:
  - Phase 1 ships **two concrete adapters**: `TextInputAdapter` (`expansion_authority="client"`) and `MultimodalInputAdapter` (`expansion_authority="server"`).
  - Inside `MultimodalInputAdapter`, media-specific URI validation and normalization are cleanly isolated in three small stateless helper modules (`specforge/data/modalities/media/{image,audio,video}.py`, with `audio.py` also normalizing flat ASR `{"audio", "transcript"}` rows) without introducing a `register_preset` or `specforge/plugins.py` framework (`specforge/plugins.py` is reserved for CLI platform plugins such as TPU).
  - **Mandatory 1:1 placeholder check**: `prepare_prompts()` asserts that the rendered prompt's media placeholder token counts match `len(media[kind])` 1-to-1 before dispatching, preventing silent media drops in SGLang.
  - **Streaming / sharded prompt preparation**: `prepare_prompts()` yields/streams sharded prompt records cleanly to align with PR #1378 rather than requiring a monolithic in-memory `list[dict]`.
- **`FeatureContract` de-modalization & algorithm gating**:
  - Remove the `modality` key from `FeatureContract`, `OfflineDataProvider`, and `ServerStreamingProvider` (key by `FeatureMode` + capability flags; update `planning.py`'s `compact_teacher` check).
  - Add an explicit capability flag on `AlgorithmCapabilities` (e.g., `supports_multimodal_placeholder_ids: bool = False`), set `True` for DFlash/DFlash2/DSpark/Domino and `False` for EAGLE-3/P-EAGLE/MTP/DMTP so unsupported combinations fail loudly in `planning.py`.

### 4.4 Unified `TargetTextLayout` Plumbing
- Centralize nested text-config extraction in `resolve_target_text_config(raw_config, *, text_config_path=None)` (`specforge/checkpoint/resolve.py`), remove dead `assembly.py::_target_text_config`, and replace duplicate lookups in `native.py` and `scripts/prepare_hidden_states.py:345`.
- **Ancestor-chain precedence for `tie_word_embeddings`**: Walk strictly along the resolved path (`root -> thinker_config -> text_config`); leaf overrides win over parents, and sibling branches (e.g., `talker_config`) are never consulted.
- **Full plumbing**: Thread `model.target_text_config_path` through `target_configuration`, `read_target_config`, `TargetWeights`, `specforge/loading.py` (`read_draft`/`load_draft`), `specforge/checkpoint/formats/native/writer.py`, `scripts/prepare_hidden_states.py`, and `specforge/training/provenance.py` (`model_resume_provenance`).
- Extend `_TARGET_KEYS` in `specforge/checkpoint/target.py` with `thinker.*` and `llm.*` prefixes while preserving `model.embedding_key` / `model.lm_head_key` overrides.

---

## 5. Key Classes & Function Interfaces

This section specifies only the **public classes, attributes, function signatures, and responsibilities** (implementation details are omitted).

### 5.1 Target Metadata & Frozen Tables (`specforge/checkpoint/`)

```python
# specforge/checkpoint/resolve.py
def resolve_target_text_config(
    raw_config: Mapping[str, Any],
    *,
    text_config_path: str | None = None,
) -> dict[str, Any]:
    """Resolve the LLM text sub-config along the ancestor chain
    (explicit dotted path > thinker_config.text_config > text_config > root)
    with deterministic tie_word_embeddings inheritance."""
    ...
```

- **`specforge/checkpoint/target.py` (`_TARGET_KEYS`)**: Add `thinker.model.embed_tokens.weight`, `llm.model.embed_tokens.weight`, `thinker.lm_head.weight`, and `llm.lm_head.weight`.

---

### 5.2 Backend-Agnostic Modality Layer (`specforge/data/modalities/`)

```python
# specforge/data/modalities/protocol.py
class ModalityInputAdapter(Protocol):
    """Backend-agnostic input boundary shared by Online Producer and Offline Preparation."""

    name: str                                         # "text" | "audio" | "vision" | "omni"
    expansion_authority: Literal["client", "server"]  # who owns final expanded sequence length

    def load_input_tools(self, cfg: Config) -> Any:
        """Load lightweight tokenizer / chat-template tooling (never target weights)."""
        ...

    def prepare_prompts(
        self, cfg: Config, input_tools: Any, *, draft_config: Any
    ) -> Iterable[dict[str, Any]]:
        """Stream/shard JSON-safe canonical PromptTask payloads (assert_no_tensors)
        and enforce 1:1 media placeholder parity."""
        ...
```

- **Concrete adapters & media helpers**:
  - `TextInputAdapter` (`text.py`): `expansion_authority = "client"`; preserves existing zero-overhead text path.
  - `MultimodalInputAdapter` (`multimodal.py`): `expansion_authority = "server"`; attribute `enabled_media: frozenset[Literal["image", "audio", "video"]]`; emits canonical `{prompt_text, unexpanded_input_ids, unexpanded_loss_mask, media_placeholder_token_ids, media}` payloads.
  - Stateless helpers `media/{image,audio,video}.py`: each exposes `normalize_media_item(item, cfg) -> str` (URI/path validation; `audio.py` also adapts flat ASR `{"audio", "transcript"}` rows).
  - `resolve_modality_adapter(input_modality: str) -> ModalityInputAdapter` (`specforge/data/modalities/__init__.py`): maps `"text"` → `TextInputAdapter`, `"audio"` / `"vision"` / `"omni"` → `MultimodalInputAdapter(enabled_media=...)`.

---

### 5.3 Capture Transport & Server Plugin (`specforge/inference/`, `plugins/sglang-spec-capture/`)

```python
# specforge/inference/adapters/server_capture.py
@dataclass(frozen=True)
class ServerCaptureSchema:
    aux_feature: str | None
    last_hidden_feature: str | None
    passthrough: tuple[tuple[str, str, tuple[int, ...]], ...]
    attention_mask_feature: str | None = None
    mtp_hidden_feature: str | None = None
    expansion_authority: Literal["client", "server"] = "client"  # NEW
    expanded_input_ids_feature: str | None = None                # NEW: server-written input_ids key
    expanded_loss_mask_feature: str | None = None                # NEW: server-written loss_mask key
```

- **`SGLangServerCaptureAdapter`** (`specforge/inference/adapters/server_capture.py`):
  - `_request_inputs(tasks) -> dict`: serializes canonical `PromptTask` (`prompt_text` + `media`) into SGLang `/generate` fields (`text`, `audio_data`, `image_data`, `video_data`).
  - `_spec_capture_payload(task) -> dict`: attaches `expand_mask` JSON spec when `expansion_authority == "server"` (or existing static `passthrough` for `"client"`).
  - `_resolve_server_capture()`: verifies `/server_info` advertises `"spec_capture_server_expansion": true` when `expansion_authority == "server"`.
  - `_ref_from_result(task, result, capture) -> SampleRef`: consumes server-reported `num_tokens` and `valid_anchor_count` and handles structured `skipped_too_long` / `insufficient_loss_tokens` statuses.
- **`plugins/sglang-spec-capture/specforge_sglang_capture/{capture,sink}.py`**:
  - `expand_and_validate_loss_mask(origin_input_ids_unpadded, mm_items, expand_mask_spec) -> tuple[Tensor, Tensor, int]`: lockstep expansion & validation returning `(expanded_input_ids, expanded_loss_mask, valid_anchor_count)`.
  - `SpecCaptureSink.write_sample(...)`: single-writer atomic write of `{aux, (last_hidden), (mtp_hidden), input_ids, loss_mask}` across TCP, RDMA, and `NvlinkArena`.
- **`OfflineCaptureClient`** (`specforge/offline_capture/client.py`):
  - `capture_tasks(tasks, *, adapter: ModalityInputAdapter)`: unified offline capture entry point delegating to `SGLangServerCaptureAdapter` (retains `capture_rows(input_ids, ...)` as a text compatibility wrapper).

---

### 5.4 Component Call Chain (Summary)

| Stage | Caller | Interface Called | Contract / Output |
|---|---|---|---|
| **Config & Weights** | `training/model_loading.py`, `loading.py`, `checkpoint/` | `resolve_target_text_config()` | Flat text config + frozen `embed_tokens` / `lm_head` |
| **Prompt Prep** | `training/disaggregated.py`, `scripts/prepare_hidden_states.py` | `resolve_modality_adapter()` → `prepare_prompts()` | Streamed JSON-safe `PromptTask` + 1:1 placeholder check |
| **Transport & Capture** | `SGLangServerCaptureAdapter`, `OfflineCaptureClient` | `_request_inputs()` + `_spec_capture_payload()` → `/generate` | SGLang runs Audio Tower + Prefill |
| **Atomic Server Write** | `plugins/sglang-spec-capture` (`CaptureHostOutput`) | `expand_and_validate_loss_mask()` → `SpecCaptureSink` | Single-writer atomic store write + `num_tokens` / `valid_anchor_count` metadata |
| **Training** | `FeatureDataLoader` → `Trainer` | *(Unchanged)* | Standard `TrainBatch` consumed by DFlash / DFlash2 / DSpark / Domino |

---

## 6. How to Onboard a New ASR or Omni Model

### Standard Onboarding Checklist
1. **Verify SGLang Target Capture Support**: Confirm the SGLang model wrapper exposes `set_eagle3_layers_to_capture` / `capture_aux_hidden_states` and runs with `specforge-sglang-capture` advertising `spec_capture_server_expansion: true`.
2. **Align Target Config & Frozen Weight Keys**: Use built-in `thinker_config.text_config` / `text_config` auto-resolution or specify `model.target_text_config_path`, `model.embedding_key`, and `model.lm_head_key` in YAML.
3. **Select Modality**: Set `model.input_modality` to `audio` (ASR), `vision` (VLM), or `omni` (mixed audio/image/video).
4. **Author Draft Preset & Verify Serving RoPE Parity**: Add `specforge/config/draft/presets/<model>-<algo>.yaml`. For 3D-TMRoPE targets using a 1D-RoPE draft (e.g., Qwen3-Omni), verify on the actual SGLang serving worker whether draft decode positions use `L_expanded` (`arange`) or `mrope_position_delta`-shifted positions to rule out silent RoPE offsets.
5. **Run Offline Preparation or Online Training & Verify**: Check `skipped_too_long` metrics and sample `loss_mask` alignment (all media placeholders = `0`, assistant transcript = `1`), then export via `specforge export`.

### Concrete Walkthrough A: `Qwen3-Omni-30B-A3B-Instruct` + DFlash (`block8`)
- Target: `AuT Audio Encoder + Thinker (30B-A3B MoE) → Talker → Code2Wav`. Accelerates Thinker text decoding (mirroring `yuekai/qwen3_omni_30b_a3b_instruct_dflash_block8`).
- **Online disaggregated run config (illustrative)**:

```yaml
mode: online
draft: specforge/config/draft/presets/qwen3-omni-30b-a3b-dflash-block8.yaml

model:
  target_model_path: Qwen/Qwen3-Omni-30B-A3B-Instruct
  target_backend: sglang
  input_modality: omni
  target_text_config_path: thinker_config.text_config
  embedding_key: thinker.model.embed_tokens.weight
  lm_head_key: thinker.lm_head.weight

data:
  train_data_path: /shared/datasets/asr_omni_train.jsonl
  max_length: 4096
  chat_template: qwen

training:
  max_steps: 20000  # required for server-authoritative online runs
```

- **Offline two-step equivalent**:
  1. `python scripts/prepare_hidden_states.py --data-path /shared/datasets/asr_omni_train.jsonl --output-path /shared/cache/qwen3_omni_dflash ...`
  2. Train with `mode: offline` and `data.hidden_states_path: /shared/cache/qwen3_omni_dflash`.

### Concrete Walkthrough B: `Fun-ASR-Nano` + DFlash (`block8`)
- ~800M end-to-end ASR model (`SenseVoiceEncoderSmall + Adaptor + Qwen3-0.6B`). Because the 0.6B target verifies very quickly, keep the DFlash drafter ultra-lightweight (few layers and optionally reduced vocab via `vocab_mapping`) so $c = T_{\text{draft}} / T_{\text{verify}}$ stays low.
- Use `model.input_modality: audio`, point `target_text_config_path` / `embedding_key` / `lm_head_key` to the `Qwen3-0.6B` decoder subtree, and feed either OpenAI-style audio conversations or flat `{"audio": "...", "transcript": "..."}` JSONL.

---

## 7. Testing Strategy and Rollout Plan

### Verification & Invariant Tests
1. **Training Boundary AST Rules**: Extend `tests/test_runtime/test_training_boundaries.py` to forbid audio/media packages and `specforge.data.modalities` inside `training/`, `algorithms/`, `modeling/draft/`, and `losses/`.
2. **Control Plane No-Tensor Guard**: Unit tests verifying `MultimodalInputAdapter` payloads pass `assert_no_tensors` and fail loudly on placeholder count mismatches.
3. **Target Layout & Provenance Tests**: Synthetic 1-, 2-, and 3-level `config.json` tests (verifying ancestor-only `tie_word_embeddings` precedence, no sibling leakage from `talker_config`, and resume provenance tracking).
4. **Single-Writer Server Expansion Tests**: Mock `CaptureHostOutput` with out-of-vocab hash IDs in `origin_input_ids` vs. real-vocab `origin_input_ids_unpadded` + `mm_items[].offsets`, verifying lockstep `loss_mask` expansion, `NvlinkArena` single-writer compliance, `skipped_too_long` retirement, and fail-loud behavior on dropped media or token mismatch.
5. **Algorithm Gating Tests**: Verify `planning.py` accepts DFlash/DFlash2/DSpark/Domino for `audio`/`omni` and rejects EAGLE-3/MTP with a clear capability error in Phase 1.

### Phased PR Breakdown

| Phase | Scope | Key Files |
|---|---|---|
| **PR 0 (This Draft PR)** | Architecture & contract design doc | `docs/asr_omni_design.md` |
| **PR 1: Target Layout Plumbing** | Unify `resolve_target_text_config`, thread `model.target_text_config_path` across loading/export/provenance, extend `_TARGET_KEYS`, delete dead `_target_text_config` | `specforge/checkpoint/{resolve,target,formats/native/writer}.py`, `specforge/loading.py`, `specforge/training/provenance.py`, `scripts/prepare_hidden_states.py` |
| **PR 2: De-Modalized Contracts & Modality Layer** | Remove `modality` from `FeatureContract`/providers, add `supports_multimodal_placeholder_ids` gating, add `TextInputAdapter` + `MultimodalInputAdapter` + `media/{image,audio,video}.py`, extend boundary AST test | `specforge/data/modalities/`, `specforge/algorithms/`, `specforge/application/planning.py`, `tests/test_runtime/test_training_boundaries.py` |
| **PR 3: Single-Writer Server Expansion** | Implement `expand_and_validate_loss_mask` & `spec_capture_server_expansion` in SGLang capture plugin; update `SGLangServerCaptureAdapter`, `OfflineCaptureClient`, `prepare_hidden_states.py`, online `max_steps` & `skipped_too_long` | `plugins/sglang-spec-capture/`, `specforge/inference/adapters/server_capture.py`, `specforge/offline_capture/client.py`, `scripts/prepare_hidden_states.py` |
| **PR 4: Presets, Serving RoPE Verification & Recipes** | Verify SGLang capture hooks & 1D-RoPE decode parity; ship `Qwen3-Omni` & `Fun-ASR-Nano` DFlash presets and recipes | `specforge/config/draft/presets/`, `docs/recipes/` |
| **Phase 2 (Follow-up)** | Multi-axis `position_ids` end-to-end (`prepare_blocks`, varlen `pack`, `rope/multiaxis.py` fix), EAGLE-3/MTP `inputs_embeds` parity, vLLM multimodal capture, Talker drafting | `specforge/algorithms/objectives/`, `specforge/modeling/draft/layers/rope/multiaxis.py`, `specforge/offline_capture/vllm_client.py` |
