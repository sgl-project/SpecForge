# ASR and Omni Model Adaptation Design

This document defines the system architecture for supporting Automatic Speech Recognition (ASR) models (such as **Fun-ASR-Nano** and **Qwen3-ASR**) and multimodal Omni models (such as **Qwen3-Omni-30B-A3B-Instruct**) in SpecForge, across all draft families (DFlash, DFlash2, EAGLE-3, DSpark, Domino, MTP, etc.).

The primary design goal is **maintainability and low-friction extensibility**: adding a new ASR or Omni target model should never require modifying the training loop, draft model definitions, objective math, or data-plane transport.

---

## 1. Motivation and Scope

### Why ASR and Omni Models Fit SpecForge
- **Low-entropy text decoding**: In ASR and audio-conditioned transcription, the speech waveform strongly constrains the target token sequence ($H(Y_t \mid X_{\text{audio}}, Y_{<t}) \approx 0$). Block-parallel drafters such as **DFlash (`block8`)** and **DFlash2** achieve high acceptance lengths with a single parallel forward pass per block.
- **Architectural alignment with SpecForge**: SpecForge already separates target execution from draft training across four planes ([`specforge/runtime/ARCHITECTURE.md`](../specforge/runtime/ARCHITECTURE.md)). Once the external capture server runs the audio tower and target LLM prefill, the resulting intermediate hidden states already encode both acoustic and linguistic context. The draft model only needs token-aligned hidden states and text token embeddings.

### Scope (Phase 1)
- Accelerate **text / Thinker decoding** conditioned on audio (and optional image/video/text) prompts for ASR and Omni targets.
- Support both **offline capture** (`scripts/prepare_hidden_states.py` + `LocalFeatureStore`) and **online disaggregated training** (`SGLangServerCaptureAdapter` + Mooncake).
- Support both **SGLang capture plugin** and **vLLM `extract_hidden_states`** backends where the algorithm's required taps are available.

### Explicit Non-Goals (Phase 1)
- **No in-process target or audio-tower execution** inside the SpecForge trainer or producer. Target inference, audio feature extraction, and tensor/expert parallelism remain strictly on external capture servers.
- **No Talker / audio codec token drafting** (e.g., Qwen3-Omni's `Talker -> Code2Wav` stage). Phase 1 accelerates the `Thinker` / LLM decoder only; Talker drafting can be layered later as a separate target stage.
- **No tensors in the control plane**. `PromptTask` and `SampleRef` remain strictly metadata-only under `assert_no_tensors` ([`specforge/runtime/contracts.py`](../specforge/runtime/contracts.py)).

---

## 2. Architecture Overview

SpecForge's four-plane architecture requires **zero modality awareness in the data plane, training plane, and draft models**. Modality handling is strictly isolated at the **ingestion / capture boundary** and **target metadata/table resolution**.

```mermaid
flowchart LR
  subgraph CFG["Target Metadata & Frozen Tables (specforge/checkpoint)"]
    TL["TargetTextLayout Resolver<br/>(text_config / thinker_config / custom path)"]
    TW["TargetWeights<br/>(embed_tokens & lm_head)"]
  end

  subgraph INGEST["Modality Boundary (NEW thin composable layer)"]
    MR["ModalityRegistry<br/>(text | composable MultimodalInputAdapter)"]
    MH["MediaHandlers<br/>(image | audio | video)"]
    MR --> MH
  end

  subgraph CTRL["Control Plane (UNCHANGED, no tensors)"]
    PT["PromptTask<br/>(audio URI/path + messages)"]
    SR["SampleRef<br/>(expanded num_tokens + FeatureSpecs)"]
  end

  subgraph INF["Inference / Capture Plane (External Server)"]
    SRV["SGLang / vLLM Capture Server<br/>(Audio Tower + Target LLM Prefill)"]
    EXP["Server-Authoritative Expansion<br/>(expanded input_ids + loss_mask align)"]
    SRV --> EXP
  end

  subgraph DATA["Data Plane (UNCHANGED)"]
    FS["FeatureStore (Local / Mooncake)"]
    FDL["FeatureDataLoader -> TrainBatch"]
    FS --> FDL
  end

  subgraph TRAIN["Training Plane & Draft Models (UNCHANGED)"]
    TR["Trainer -> DataParallelRunner -> ObjectiveModel -> DraftModel"]
  end

  MH --> PT --> SRV
  EXP -->|hidden_states + expanded input_ids + loss_mask| FS
  EXP -->|metadata only| SR --> FDL
  TL --> TR
  TW --> TR
  FDL --> TR
```

### Load-Bearing Invariants Preserved
1. **Training boundary rules** (`tests/test_runtime/test_training_boundaries.py`): `training/`, `algorithms/`, `modeling/draft/`, and `losses/` never import audio libraries (`torchaudio`, `librosa`, `soundfile`) or modality-specific branching.
2. **No-tensor control plane** (`assert_no_tensors`): `PromptTask.payload` stores only JSON-safe media references (file path, URI, sample-rate metadata, or conversation dict), never decoded waveform arrays or mel spectrograms.
3. **Single training path**: Offline and online runs converge on the exact same `FeatureDataLoader -> TrainerController -> frame -> DataParallelRunner` pipeline.

---

## 3. Gap Analysis Against Current `main`

Inspection of the current codebase reveals that most of the scaffolding (`model.input_modality`, `FeatureContract(mode, modality)`, `ServerInputAdapter`, `model.embedding_key`, `model.lm_head_key`, `rope/multiaxis.py`) already exists. Only **five targeted gaps** prevent clean ASR and Omni onboarding:

| # | Area | Current Codebase State | Why ASR / Omni Breaks Today |
|---|---|---|---|
| 1 | **Target config & frozen table resolution** | `target_configuration()` in `specforge/checkpoint/resolve.py`, `specforge/checkpoint/native.py`, `specforge/config/draft/codec/target.py`, and `specforge/training/assembly.py` each independently check only top-level `config.get("text_config")`. `_TARGET_KEYS` in `specforge/checkpoint/target.py` lacks `thinker.*` / `llm.*` prefixes. | Composite Omni/ASR checkpoints nest LLM metadata deeper (e.g., Qwen3-Omni uses `thinker_config.text_config` and `thinker.model.embed_tokens.weight`; Fun-ASR-Nano wraps `SenseVoiceEncoderSmall` + `Adaptor` + `Qwen3-0.6B`). |
| 2 | **Modality × Algorithm coupling** | `AlgorithmSpec.feature_contracts` and `AlgorithmProviders` bind `(mode, modality)` and `ServerInputAdapter` inside each algorithm's registration. `_load_text_tokenizer()` and `_prepare_prompts()` in `specforge/training/assembly.py` hard-reject `input_modality != "text"` unless every algorithm registers its own adapter. | Supporting $M$ modalities (`text`, `audio`, `vision`, `omni`) × $N$ algorithms (`dflash`, `dflash2`, `eagle3`, `dspark`, ...) would cause $O(M \times N)$ boilerplate duplication. |
| 3 | **Dynamic audio placeholder expansion** | `SGLangServerCaptureAdapter._spec_capture_payload()` (`specforge/inference/adapters/server_capture.py`) requires `task.payload["input_ids"]` up front and enforces `len(passthrough) == len(input_ids)`. | Audio frames compress dynamically inside the server's audio tower. The client does not reliably know the expanded sequence length $L_{\text{expanded}}$ before server-side audio preprocessing, causing `input_ids`, `hidden_states`, and `loss_mask` length mismatches. |
| 4 | **Offline capture hardcodes text** | `scripts/prepare_hidden_states.py` directly calls `load_tokenizer()`, `build_eagle3_dataset()`, and `OfflineCaptureClient.capture_rows(input_ids, ...)` instead of going through the modality input adapter. | Offline preparation cannot reuse the online modality input adapter or send audio/omni payloads to SGLang/vLLM servers. |
| 5 | **Multi-axis RoPE `position_ids`** | `specforge/config/draft/rope/multiaxis.py` exists for draft configs, but capture schemas and `FeatureContract` do not yet declare an optional `position_ids` tensor flow from capture server to draft forward. | Models using 3D/multimodal RoPE (e.g., Qwen3-Omni Thinker TMRoPE) may require either explicit `position_ids` capture or an explicit 1D-RoPE compatibility contract on the draft side. |

---

## 4. Where to Abstract (and Where Not to)

To keep the codebase small, testable, and easy to extend, we introduce **four thin abstractions** and explicitly forbid abstractions everywhere else.

### Abstraction 1: Orthogonal `ModalityRegistry` + Composable `MediaHandler`s (Decouple $M \times N \to M + N$)

**Location**: `specforge/data/modalities/` (new lightweight package: `protocol.py`, `registry.py`, `text.py`, `multimodal.py`, plus composable `media/{image,audio,video}.py`).

**Problem solved**:
1. Algorithms (`dflash`, `dflash2`, `eagle3`, `dspark`, `mtp`, ...) only care about **what token-aligned tensors exist** (`input_ids`, `aux_hidden_states`, `last_hidden_states`, `loss_mask`, optional `position_ids`). They do not care whether the prompt came from text, image, audio, or video.
2. Mutually exclusive modality adapters (`text | image | audio | video`) cannot represent Omni samples that mix `video + audio + text` in one turn, while a monolithic `omni.py` mixes unrelated media validation rules.

**Design (Two Skeleton Paths + Composable Media Handlers)**:
- Promote `ServerInputAdapter` (currently in `specforge/algorithms/common/providers.py`) into a shared **`ModalityInputAdapter`** protocol registered in `MODALITY_REGISTRY`, orthogonal to `AlgorithmRegistry`.
- Keep exactly **two skeleton implementations**:
  1. **`TextInputAdapter`** (`expansion_authority="client"`): zero-overhead fast path for pure text.
  2. **`MultimodalInputAdapter`** (`expansion_authority="server"`): single shared engine for server-authoritative expansion, request assembly, and `loss_mask` alignment across both Online Producer and Offline `scripts/prepare_hidden_states.py`.
- Split media-specific concerns into small, independent **`MediaHandler`** components composed by `MultimodalInputAdapter`:
  - `media/image.py` (`ImageMediaHandler`): image URI/path validation & `image_data` field mapping.
  - `media/audio.py` (`AudioMediaHandler`): audio URI/path validation, flat ASR dataset normalization (`{"audio", "transcript"}`), & `audio_data` field mapping.
  - `media/video.py` (`VideoMediaHandler`): video URI/frame-list validation & `video_data` field mapping.
- Config presets map cleanly to handler sets (backward-compatible with `model.input_modality` and extensible to explicit lists):
  - `text` → `TextInputAdapter`
  - `audio` (`[text, audio]`) → `MultimodalInputAdapter(handlers=[audio])` (ASR: Fun-ASR-Nano, Qwen3-ASR)
  - `vision` (`[text, image]`) → `MultimodalInputAdapter(handlers=[image])` (VLM: Qwen3-VL)
  - `omni` (`[text, image, audio, video]`) → `MultimodalInputAdapter(handlers=[image, audio, video])` (Omni: Qwen3-Omni)

```python
class MediaHandler(Protocol):
    media_type: Literal["image", "audio", "video"]

    def validate_and_normalize(self, item: Mapping[str, Any], cfg: Config) -> dict[str, Any]: ...
    def attach_request_fields(
        self, payload: dict[str, Any], media_items: Sequence[dict[str, Any]], *, backend: Literal["sglang", "vllm"]
    ) -> None: ...


class ModalityInputAdapter(Protocol):
    name: str
    # "client": client supplies final input_ids & loss_mask up front (text default)
    # "server": capture server expands media placeholders and returns authoritative input_ids
    expansion_authority: Literal["client", "server"]

    def load_input_tools(self, cfg: Config) -> Any: ...
    def prepare_prompts(
        self, cfg: Config, input_tools: Any, *, draft_config: Any
    ) -> list[dict[str, Any]]: ...
    def build_request_inputs(
        self, tasks: Sequence[PromptTask], *, backend: Literal["sglang", "vllm"]
    ) -> Mapping[str, Any]: ...
    def align_loss_mask(
        self,
        expanded_input_ids: Sequence[int],
        task: PromptTask,
        input_tools: Any,
    ) -> list[int]: ...
```

**Why this is maintainable**:
- Adding a new draft algorithm automatically works for `text`, `audio`, `vision`, and `omni`.
- `image`, `audio`, and `video` logic stay isolated in small, independently unit-tested handlers without duplicating server-expansion or `loss_mask` alignment code.
- Any multimodal combination (`audio + image`, `video + audio`, full `omni`) is pure composition with zero new adapter classes.
- External plugins (`specforge/plugins.py`) can register a custom `MediaHandler` or `ModalityInputAdapter` via entry points without touching SpecForge core.

---

### Abstraction 2: Single `TargetTextLayout` Resolver

**Location**: `specforge/checkpoint/resolve.py` and `specforge/checkpoint/target.py`.

**Problem solved**: Currently four separate files re-implement `config.get("text_config")`, and `_TARGET_KEYS` assumes flat or `language_model.*` prefixes.

**Design**:
1. Centralize nested text-config extraction into one helper `resolve_target_text_config(raw_config, *, text_config_path=None)` in `specforge/checkpoint/resolve.py`, and replace all duplicate lookups in `native.py`, `config/draft/codec/target.py`, and `training/assembly.py` with calls to it.
2. Default resolution order (explicit override wins, then deterministic probe):
   - Explicit `model.target_text_config_path` in run config (dotted path, e.g., `"thinker_config.text_config"` or `"llm_conf"`).
   - `raw_config["thinker_config"]["text_config"]` (Qwen3-Omni / Omni Thinker-Talker family).
   - `raw_config["text_config"]` (standard VLMs such as Qwen2.5-VL / Qwen3-VL).
   - `raw_config` itself (standard text LLMs).
3. Extend `_TARGET_KEYS` in `specforge/checkpoint/target.py` with common composite prefixes while keeping `model.embedding_key` and `model.lm_head_key` as the escape hatch for arbitrary custom checkpoints:
   - `embed_tokens`: add `"thinker.model.embed_tokens.weight"`, `"llm.model.embed_tokens.weight"`.
   - `lm_head`: add `"thinker.lm_head.weight"`, `"llm.lm_head.weight"`.
4. Add an explicit validation check: if a checkpoint's `tie_word_embeddings` is declared on a parent composite config (such as `thinker_config` or root), propagate it deterministically into the resolved text config.

**Why this is maintainable**:
- Zero model-name `if/elif` chains. Any future composite checkpoint works out of the box if it follows standard nesting, or via 3 YAML fields (`target_text_config_path`, `embedding_key`, `lm_head_key`) with zero Python edits.

---

### Abstraction 3: Server-Authoritative Expansion Capture Contract

**Location**: `specforge/inference/adapters/server_capture.py`, `specforge/offline_capture/client.py`, `specforge/offline_capture/vllm_client.py`, and `scripts/prepare_hidden_states.py`.

**Problem solved**: Audio placeholder expansion is dynamic and server-owned. Client-side length estimation is brittle and silently corrupts `loss_mask` alignment whenever audio framing/padding rules differ by even 1 frame.

**Design**:
Extend `ServerCaptureSchema` and capture clients with an explicit `expansion_authority` contract:

1. **Client-Authoritative Mode (`expansion_authority="client"`, existing text path — 100% backward compatible)**:
   - Client sends `input_ids` and passthrough `loss_mask` of identical length $L$.
   - Existing `SGLangServerCaptureAdapter` behavior is untouched.

2. **Server-Authoritative Mode (`expansion_authority="server"`, default for `audio` and `omni`)**:
   - **Request**: `ModalityInputAdapter.build_request_inputs()` sends multimodal inputs (e.g., `audio_data` / `image_data` + `text` or chat `messages` + media URIs) without requiring pre-expanded `input_ids`.
   - **Server Capture**: The capture server (SGLang capture plugin or vLLM `extract_hidden_states`) runs the audio tower, expands media placeholders to length $L_{\text{expanded}}$, runs target prefill, and writes:
     - `aux_hidden_states` (and/or `last_hidden_states`) of shape `[1, L_expanded, ...]`
     - **`input_ids`** (server-expanded authoritative token IDs) of shape `[1, L_expanded]`
     - Optional `position_ids` when requested by the draft's RoPE config.
   - **Metadata & Alignment**:
     - The capture response reports `num_tokens = L_expanded` and either (a) server-computed `loss_mask` written directly to the store (using assistant turn markers), or (b) the expanded `input_ids` / assistant token span so the client computes `loss_mask = adapter.align_loss_mask(...)` and stores it.
     - **Strict invariant check** (`verify_capture_specs` + offline writer): fail loudly if `aux_hidden_states.shape[1] != len(input_ids)` or `len(loss_mask) != len(input_ids)` or `sum(loss_mask) < min_loss_tokens`.
     - Audio/media placeholder tokens are **guaranteed to have `loss_mask == 0`**.

3. **Unified Offline & Online Input Path**:
   - Refactor `OfflineCaptureClient` and `VllmOfflineCaptureClient` to accept `Sequence[PromptTask]` + `ModalityInputAdapter` (retaining `capture_rows(input_ids, ...)` as a thin wrapper for text compatibility).
   - `scripts/prepare_hidden_states.py` resolves `MODALITY_REGISTRY.get(cfg.model.input_modality)` so offline preparation and online disaggregated producers share identical prompt preparation, request formatting, and `loss_mask` alignment code.

---

### Abstraction 4: Optional Multi-Axis `position_ids` Feature Flow

**Location**: `specforge/algorithms/contracts.py`, `specforge/inference/adapters/server_capture.py`, `specforge/modeling/draft/models/`.

**Design**:
- Add `"position_ids"` to `FeatureContract.optional_tensors`.
- Most ASR models (e.g., Fun-ASR-Nano with Qwen3-0.6B backbone, Qwen3-ASR) use standard 1D RoPE and **do not need `position_ids` captured** (zero overhead).
- For Omni models using 3D/multimodal RoPE (e.g., Qwen3-Omni Thinker TMRoPE):
  - **Default (simple & serving-friendly)**: Train the draft with standard 1D RoPE over the expanded sequence (which matches how lightweight DFlash drafters such as `qwen3_omni_30b_a3b_instruct_dflash_block8` are served when only 1D decode positions are tracked during speculative verification).
  - **Opt-in multi-axis**: If a draft preset configures `specforge/config/draft/rope/multiaxis.py`, `resolve_server_capture_layout()` adds `position_ids` to the capture schema and the draft forward consumes `batch.tensors["position_ids"]`.

---

### Where NOT to Abstract (Anti-Patterns to Avoid)

| Temptation | Why We Reject It |
|---|---|
| Loading HF `AutoModel` / Audio Tower inside SpecForge trainer | Breaks SpecForge's core decoupled architecture, drags heavy audio/vision model code and TP/EP complexity into the trainer, and duplicates SGLang/vLLM serving logic. |
| Adding `AudioDraftModel` or `if modality == "audio"` inside `DFlash` / `EAGLE3` | Draft models only see hidden states and text token embeddings. Modality branches inside modeling code destroy composability. |
| Storing raw `.wav` bytes or mel spectrograms in `PromptTask` / `SampleRef` | Violates `assert_no_tensors`, bloats SQLite ledgers and ref channels, and breaks control-plane unit tests. |
| One unified "Universal Audio Preprocessor" inside SpecForge | Different ASR/Omni models (Fun-ASR, Qwen3-Omni, Whisper-LLM, Granite-Speech) have incompatible audio frontends; the capture server already owns the authoritative processor. |

---

## 5. Key Class & Function Pseudocode

The pseudocode below specifies the exact classes, function signatures, and invariants to be introduced across PR 1–PR 4. Existing training-plane and control-plane types are referenced without modification.

### 5.1 Unified Target Text Layout (`specforge/checkpoint/resolve.py`, `target.py`)

```python
# specforge/checkpoint/resolve.py
def resolve_target_text_config(
    raw_config: Mapping[str, Any],
    *,
    text_config_path: Optional[str] = None,
) -> dict[str, Any]:
    """Extract the LLM text sub-config from flat or composite target checkpoints."""
    node: Any = raw_config
    tie_override = (
        raw_config["tie_word_embeddings"]
        if isinstance(raw_config.get("tie_word_embeddings"), bool)
        else None
    )

    if text_config_path:
        for part in text_config_path.split("."):
            if not isinstance(node, Mapping) or part not in node:
                raise KeyError(
                    f"target_text_config_path {text_config_path!r} missing segment {part!r}"
                )
            if isinstance(node.get("tie_word_embeddings"), bool):
                tie_override = node["tie_word_embeddings"]
            node = node[part]
    elif isinstance(raw_config.get("thinker_config"), Mapping) and isinstance(
        raw_config["thinker_config"].get("text_config"), Mapping
    ):
        thinker = raw_config["thinker_config"]
        if isinstance(thinker.get("tie_word_embeddings"), bool):
            tie_override = thinker["tie_word_embeddings"]
        node = thinker["text_config"]
    elif isinstance(raw_config.get("text_config"), Mapping):
        node = raw_config["text_config"]

    text = dict(node)
    if tie_override is not None and "tie_word_embeddings" not in text:
        text["tie_word_embeddings"] = tie_override
    if "num_hidden_layers" not in text and "num_layers" in text:
        text["num_hidden_layers"] = text["num_layers"]
    return text
```

```python
# specforge/checkpoint/target.py (extending _TARGET_KEYS)
_TARGET_KEYS = {
    "embed_tokens": (
        "thinker.model.embed_tokens.weight",
        "llm.model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        # ... existing keys ...
    ),
    "lm_head": (
        "thinker.lm_head.weight",
        "llm.lm_head.weight",
        "language_model.lm_head.weight",
        # ... existing keys ...
    ),
}
```

---

### 5.2 Composable Media Handlers & `ModalityRegistry` (`specforge/data/modalities/`)

```python
# specforge/data/modalities/registry.py
class ModalityRegistry:
    """Orthogonal registry mapping modality names/lists to ModalityInputAdapter."""

    def __init__(self) -> None:
        self._handlers: dict[str, MediaHandler] = {}
        self._presets: dict[str, tuple[str, ...]] = {
            "audio": ("audio",),
            "vision": ("image",),
            "omni": ("image", "audio", "video"),
        }
        self._custom_adapters: dict[str, Callable[[], ModalityInputAdapter]] = {}

    def register_media_handler(self, handler: MediaHandler) -> None:
        self._handlers[handler.media_type] = handler

    def register_preset(self, name: str, media_types: Sequence[str]) -> None:
        self._presets[name] = tuple(media_types)

    def resolve(self, input_modality: str | Sequence[str]) -> ModalityInputAdapter:
        if input_modality == "text":
            return TextInputAdapter()
        if isinstance(input_modality, str) and input_modality in self._custom_adapters:
            return self._custom_adapters[input_modality]()

        media_types = (
            self._presets[input_modality]
            if isinstance(input_modality, str) and input_modality in self._presets
            else tuple(t for t in input_modality if t != "text")
        )
        handlers = {m: self._handlers[m] for m in media_types}
        return MultimodalInputAdapter(name=str(input_modality), handlers=handlers)
```

```python
# specforge/data/modalities/media/audio.py (example MediaHandler)
class AudioMediaHandler:
    media_type: Literal["audio"] = "audio"

    def validate_and_normalize(
        self, item: Mapping[str, Any], cfg: Config
    ) -> dict[str, Any]:
        # Accept OpenAI audio block or flat ASR {"audio": path_or_url}.
        uri = item.get("audio") or item.get("audio_url") or item.get("path")
        if not isinstance(uri, str) or not uri:
            raise ValueError("audio media item must carry a non-empty path or URI")
        # JSON-safe metadata only (never load waveform tensors here).
        return {"type": "audio", "uri": uri}

    def attach_request_fields(
        self,
        request_body: dict[str, Any],
        batch_media: Sequence[list[dict[str, Any]]],
        *,
        backend: Literal["sglang", "vllm"],
    ) -> None:
        if backend == "sglang":
            request_body["audio_data"] = [[m["uri"] for m in row] for row in batch_media]
        # For vLLM /v1/chat/completions, audio blocks stay inline in messages.
```

---

### 5.3 Unified `MultimodalInputAdapter` (`specforge/data/modalities/multimodal.py`)

```python
# specforge/data/modalities/multimodal.py
class MultimodalInputAdapter:
    """Single shared engine for ASR, VLM, and Omni (Online + Offline)."""

    expansion_authority: Literal["server"] = "server"

    def __init__(self, name: str, handlers: Mapping[str, MediaHandler]) -> None:
        self.name = name
        self.handlers = dict(handlers)

    def load_input_tools(self, cfg: Config) -> Any:
        # Lightweight tokenizer / chat-template tooling only; never loads model weights.
        return load_tokenizer(cfg.model.target_model_path, trust_remote_code=cfg.model.trust_remote_code)

    def prepare_prompts(
        self, cfg: Config, tokenizer: Any, *, draft_config: Any
    ) -> list[dict[str, Any]]:
        prompts: list[dict[str, Any]] = []
        for row in iter_dataset_rows(cfg.data.train_data_path):
            messages = normalize_to_conversations(row)  # handles flat ASR {"audio", "transcript"} too
            media_by_type: dict[str, list[dict[str, Any]]] = {k: [] for k in self.handlers}
            for msg in messages:
                for block in iter_content_blocks(msg):
                    btype = block.get("type")
                    if btype in self.handlers:
                        media_by_type[btype].append(
                            self.handlers[btype].validate_and_normalize(block, cfg)
                        )
            # Strictly JSON-safe: passes assert_no_tensors on PromptTask.
            prompts.append({
                "messages": messages,
                "media": media_by_type,
                "chat_template": cfg.data.chat_template,
            })
        return prompts

    def build_request_inputs(
        self, tasks: Sequence[PromptTask], *, backend: Literal["sglang", "vllm"]
    ) -> dict[str, Any]:
        request_body: dict[str, Any] = {}
        if backend == "sglang":
            request_body["text"] = [render_chat_text(t.payload["messages"]) for t in tasks]
            for mtype, handler in self.handlers.items():
                batch_media = [t.payload["media"].get(mtype, []) for t in tasks]
                if any(batch_media):
                    handler.attach_request_fields(request_body, batch_media, backend="sglang")
        elif backend == "vllm":
            request_body["messages"] = [t.payload["messages"] for t in tasks]
        return request_body

    def align_loss_mask(
        self,
        expanded_input_ids: Sequence[int],
        task: PromptTask,
        tokenizer: Any,
    ) -> list[int]:
        """Compute loss_mask strictly over server-expanded token IDs."""
        mask = [0] * len(expanded_input_ids)
        # Locate assistant turn spans on expanded_input_ids using template header/EOS token IDs.
        for start, end in find_assistant_token_spans(expanded_input_ids, tokenizer, task):
            for idx in range(start, end):
                mask[idx] = 1
        # Hard safety guard: media placeholder tokens are never supervised.
        media_token_ids = get_media_placeholder_ids(tokenizer)
        for idx, tok_id in enumerate(expanded_input_ids):
            if tok_id in media_token_ids:
                mask[idx] = 0
        return mask
```

---

### 5.4 Server-Authoritative Expansion in Capture Transport (`server_capture.py` & `offline_capture/client.py`)

```python
# specforge/inference/adapters/server_capture.py
@dataclass(frozen=True)
class ServerCaptureSchema:
    aux_feature: Optional[str]
    last_hidden_feature: Optional[str]
    passthrough: Tuple[Tuple[str, str, Tuple[int, ...]], ...]
    attention_mask_feature: Optional[str] = None
    mtp_hidden_feature: Optional[str] = None
    # NEW:
    expansion_authority: Literal["client", "server"] = "client"
    expanded_input_ids_feature: Optional[str] = None  # e.g. "input_ids" when server-expanded
    position_ids_feature: Optional[str] = None        # opt-in for multi-axis RoPE
```

```python
# Inside SGLangServerCaptureAdapter._spec_capture_payload(task):
def _spec_capture_payload(self, task: PromptTask) -> Dict[str, Any]:
    features = self._base_feature_map()
    if self.schema.expansion_authority == "server":
        # Server owns audio-tower expansion and writes authoritative input_ids.
        if self.schema.expanded_input_ids_feature:
            features["input_ids"] = self.schema.expanded_input_ids_feature
        if self.schema.position_ids_feature:
            features["position_ids"] = self.schema.position_ids_feature
        # Do NOT pass pre-expanded input_ids / loss_mask from client.
        passthrough = []
    else:
        # Existing client-authoritative text path (100% unchanged).
        passthrough = self._build_client_passthrough(task)
    return {
        "store_id": self.store.store_id,
        "sample_id": self._sample_id(task),
        "gen": 1,
        "replace": int(task.attempt) > 0,
        "features": features,
        "passthrough": passthrough,
    }
```

```python
# Inside OfflineCaptureClient (specforge/offline_capture/client.py):
@contextmanager
def capture_tasks(
    self,
    tasks: Sequence[PromptTask],
    *,
    input_adapter: ModalityInputAdapter,
    input_tools: Any,
):
    """Unified offline capture supporting both text and server-expanded multimodal tasks."""
    # 1. Dispatch tasks via adapter.build_request_inputs(tasks, backend="sglang")
    # 2. Read server-written aux_hidden_states (+ expanded input_ids if server-authoritative)
    # 3. Compute/verify loss_mask = input_adapter.align_loss_mask(expanded_input_ids, task, input_tools)
    # 4. Enforce strict shape invariant before yielding to prepare_hidden_states.py:
    #      assert len(input_ids) == aux_hidden_states.shape[1] == len(loss_mask)
    ...
```

---

## 6. How to Onboard a New ASR or Omni Model

### Standard Onboarding Checklist

Use this 5-step checklist to add any new ASR or Omni target model:

1. **Verify External Capture Server Support**
   - Confirm the target model runs in SGLang (with `specforge-sglang-capture` plugin) or vLLM (with `extract_hidden_states` for pure aux-hidden algorithms like DFlash/DFlash2).
   - Verify the server accepts audio inputs and returns expanded `input_ids` + requested `aux_hidden_states` (and `last_hidden_states` if training EAGLE-3 / DSpark / KL loss).

2. **Check Target Config & Frozen Weight Keys**
   - Inspect the target's `config.json` and safetensors index:
     - If text config is under `text_config` or `thinker_config.text_config`, no code change is needed.
     - Otherwise, set `model.target_text_config_path` in the run YAML.
     - If `embed_tokens` / `lm_head` keys are non-standard, set `model.embedding_key` and `model.lm_head_key` in the run YAML (or add common prefixes to `_TARGET_KEYS` in `specforge/checkpoint/target.py`).

3. **Select Composable Media Handlers or Register a Custom One**
   - **Standard OpenAI-style audio/vision/omni chat format**: Reuse built-in `model.input_modality: audio` (`[text, audio]`), `vision` (`[text, image]`), or `omni` (`[text, image, audio, video]`) — all powered by the single `MultimodalInputAdapter` (zero Python code).
   - **Custom dataset schema or media field**: Implement a small `MediaHandler` (~30–60 lines) and register it without duplicating expansion or `loss_mask` logic.

4. **Author a Draft Preset YAML**
   - Add a canonical draft preset under `specforge/config/draft/presets/<model>-<algo>.yaml` (matching target `hidden_size`, `vocab_size`, `target_layer_ids`, and `block_size`).
   - Remember: for small ASR targets (like 0.6B–1B decoders), keep draft depth and head cost minimal so draft-to-verify ratio $c = T_{\text{draft}} / T_{\text{verify}}$ stays low.

5. **Run Offline Preparation or Online Disaggregated Training & Verify**
   - Run `scripts/prepare_hidden_states.py` (offline) or `specforge train` (online).
   - Verify `loss_mask` alignment on a handful of samples (confirming all audio placeholder tokens have `loss_mask == 0` and only target transcript tokens have `loss_mask == 1`).
   - Export with `specforge export` and benchmark lossless acceptance length on the target serving engine.

---

### Concrete Walkthrough A: `Qwen3-Omni-30B-A3B-Instruct` + DFlash (`block8`)

**Target characteristics**:
- Composite `Thinker -> Talker -> Code2Wav` MoE architecture (30B total / 3B active in Thinker).
- Target text config lives at `thinker_config.text_config`.
- Frozen tables live at `thinker.model.embed_tokens.weight` and `thinker.lm_head.weight`.
- Draft target: accelerate Thinker text decoding with a lightweight DFlash (`block_size: 8`) drafter (mirroring community checkpoints such as `yuekai/qwen3_omni_30b_a3b_instruct_dflash_block8`).

**What is needed**:
- **Code changes**: None beyond the shared abstractions in Section 4 (`thinker_config.text_config` + `thinker.*` keys + built-in `omni` modality adapter).
- **Run config (illustrative)**:

```yaml
mode: offline # or online (disaggregated)
draft: specforge/config/draft/presets/qwen3-omni-30b-a3b-dflash-block8.yaml

model:
  target_model_path: Qwen/Qwen3-Omni-30B-A3B-Instruct
  target_backend: sglang
  input_modality: omni
  target_text_config_path: thinker_config.text_config
  embedding_key: thinker.model.embed_tokens.weight
  lm_head_key: thinker.lm_head.weight

data:
  train_data_path: /datasets/asr_omni_train.jsonl
  max_length: 4096
  chat_template: qwen
```

- **Dataset row format (JSON-safe, `assert_no_tensors`-compliant)**:

```json
{
  "id": "utt_0001",
  "conversations": [
    {
      "role": "user",
      "content": [
        {"type": "audio", "audio": "/data/wavs/utt_0001.wav"},
        {"type": "text", "text": "Transcribe the speech accurately."}
      ]
    },
    {
      "role": "assistant",
      "content": "SpecForge decouples target capture from draft training."
    }
  ]
}
```

---

### Concrete Walkthrough B: `Fun-ASR-Nano` + DFlash (`block8`)

**Target characteristics**:
- ~800M end-to-end ASR model combining `SenseVoiceEncoderSmall` + `Audio Adaptor` + `Qwen3-0.6B` decoder.
- Non-standard checkpoint layout (not a standard HF `AutoModelForCausalLM`).
- Target verification is very fast because the LLM decoder is 0.6B; therefore the DFlash drafter must be ultra-lightweight (few layers and optionally pruned/reduced draft vocabulary via `vocab_mapping`) to preserve end-to-end wall-time speedup.

**What is needed**:
1. **Serving / Capture side**: Run Fun-ASR-Nano on a capture-capable server (e.g., SGLang-Omni / vLLM speech plugin) that exposes expanded `input_ids` and auxiliary layers of the `Qwen3-0.6B` decoder (e.g., layers `[2, 14, 25]` of 28).
2. **SpecForge config**:
   - Set `model.input_modality: audio`.
   - Point `model.target_text_config_path`, `model.embedding_key`, and `model.lm_head_key` to the `Qwen3-0.6B` decoder subtree inside the Fun-ASR-Nano checkpoint.
   - Use a lightweight `fun-asr-nano-dflash-block8.yaml` draft preset.
3. **Offline bridge option**: If Fun-ASR-Nano is initially captured via a custom offline extractor script before native SGLang/vLLM plugin support lands, the extractor simply writes standard SpecForge offline `.ckpt` records (`input_ids`, `aux_hidden_states`, `loss_mask`) matching `OfflineStorageContract` — **the entire SpecForge training, evaluation, and export pipeline runs unmodified**.

---

## 7. Testing Strategy and Rollout Plan

### Verification & Invariant Tests
Every implementation PR must preserve existing boundary tests and add targeted coverage:
1. **Boundary & Contract Guardrails**:
   - `tests/test_runtime/test_training_boundaries.py` remains green (no audio/modality imports leaking into `training/`, `algorithms/`, `modeling/draft/`).
   - `assert_no_tensors` tests verify that `audio`/`omni` `PromptTask` and `SampleRef` records contain only JSON-safe metadata.
2. **Target Layout Unit Tests**:
   - Synthetic `config.json` and safetensors index tests for flat LLMs, `text_config` VLMs, `thinker_config.text_config` Omni models, and explicit `target_text_config_path` / `embedding_key` / `lm_head_key` overrides.
3. **Server-Authoritative Expansion & Mask Alignment Tests**:
   - Mocked capture server returning dynamically expanded `input_ids` (e.g., 1 audio placeholder expanded to $K$ audio tokens) and matching `aux_hidden_states`.
   - Verify `loss_mask` is `0` on all expanded audio positions and `1` strictly on assistant transcript spans.
   - Verify loud failure (`CaptureMismatchError` / `ValueError`) on any length mismatch between `expanded_input_ids`, `hidden_states`, and `loss_mask`.
4. **Offline / Online Parity Test**:
   - Same audio `PromptTask` routed through `ModalityInputAdapter` in both `OfflineCaptureClient` and `SGLangServerCaptureAdapter` produces identical request payloads and aligned `loss_mask`.

### Phased PR Breakdown

Keeping implementation incremental ensures every PR is small, reviewable, and independently testable:

| Phase | Scope | Key Files |
|---|---|---|
| **PR 0 (This Draft PR)** | Architecture & extensibility design doc + interactive HTML diagram | `docs/asr_omni_design.md`, `docs/asr_omni_design.html` |
| **PR 1: Target Layout Resolver** | Unify `resolve_target_text_config`, add `model.target_text_config_path`, extend `_TARGET_KEYS` for `thinker.*` / `llm.*` | `specforge/checkpoint/resolve.py`, `specforge/checkpoint/target.py`, `specforge/config/schema.py` |
| **PR 2: Orthogonal `ModalityRegistry` + `MultimodalInputAdapter`** | Extract `ModalityInputAdapter` out of per-algorithm registration; unify online producer & `scripts/prepare_hidden_states.py` | `specforge/data/modalities/`, `specforge/application/`, `specforge/training/assembly.py`, `scripts/prepare_hidden_states.py` |
| **PR 3: Server-Authoritative Expansion** | Support `expansion_authority="server"` in `SGLangServerCaptureAdapter`, `OfflineCaptureClient`, and `VllmOfflineCaptureClient`, plus aligned `loss_mask` & optional `position_ids` | `specforge/inference/adapters/server_capture.py`, `specforge/offline_capture/`, `specforge/inference/capture.py` |
| **PR 4: Composable `MediaHandler`s (`image`/`audio`/`video`) & Presets** | Ship `media/{image,audio,video}.py`, presets & recipes for `Qwen3-Omni-30B-A3B-Instruct` and `Fun-ASR-Nano` | `specforge/data/modalities/media/`, `specforge/config/draft/presets/`, `docs/recipes/` |
