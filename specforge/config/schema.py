# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""The typed run config behind the single ``specforge train`` entry point.

The schema intentionally describes a *run*, not a legacy Python script.  Model
assembly, prompt preparation, topology and the strategy-specific objective live
behind this one validated contract.  YAML or JSON on disk and dotted CLI
overrides both re-validate through the same schema.
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Literal, Mapping, Optional
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from specforge.runtime.contracts import consumer_dispatch_quantum

from .removed_fields import reject_removed_fields, reject_removed_loss_fields

# SGLang reserves one generated-token slot plus five internal slots, and its
# request validator rejects ``input_len >= context_len - 6``.  Accepting a
# prompt whose length is exactly ``data.max_length`` therefore needs 7 slots.
SGLANG_CAPTURE_CONTEXT_HEADROOM = 7

#: SGLang flags the managed-local launcher renders for every capture server,
#: mapped to the setting that owns them. Passthrough arguments must not repeat
#: them.
SGLANG_LAUNCHER_OWNED_FLAGS: Mapping[str, str] = {
    "--model-path": "model.target_model_path",
    "--dtype": "model.torch_dtype",
    "--trust-remote-code": "model.trust_remote_code",
    "--skip-tokenizer-init": "the capture launcher",
    "--tp-size": "capture_servers[].tp_size",
    "--chunked-prefill-size": "the capture launcher (complete prefills)",
    "--speculative-algorithm": "the algorithm's capture contract (plugin backend)",
    "--enable-return-aux-hidden-states": "the algorithm's capture contract",
    "--return-aux-hidden-state-layer-ids": "the algorithm's capture contract",
    "--return-aux-hidden-state-source": "the algorithm's capture contract",
    "--enable-return-mtp-hidden-states": "the algorithm's capture contract",
    "--return-hidden-states-mode": "the capture launcher (full prefill capture)",
    "--enable-return-hidden-states": "the capture launcher (full prefill capture)",
    "--host": "the capture launcher (loopback)",
    "--port": "capture_servers[].port",
    "--context-length": "model.sglang_context_length",
}
#: Passthrough flags a managed-local capture server must not receive, and why.
_SGLANG_UNSUPPORTED_FLAGS: Mapping[str, str] = {
    # /health stays open under --api-key, so the stack would start and then
    # fail every unauthenticated capture /generate.
    "--api-key": "the capture adapter sends no API key to its /generate calls",
    "--enable-dp-attention": (
        "managed_local capture servers do not support SGLang DP options"
    ),
    "--enable-dp-lm-head": (
        "managed_local capture servers do not support SGLang DP options"
    ),
    "--config": "SGLang merges that file unchecked; list its flags instead",
}
#: Flags the managed-local launcher renders for every SGLang-Omni capture server.
OMNI_LAUNCHER_OWNED_FLAGS: Mapping[str, str] = {
    "--layer-ids": "the algorithm's capture contract",
    "--method": "the algorithm's capture contract",
    "--model-path": "model.target_model_path",
    "--host": "the capture launcher (loopback)",
    "--port": "capture_servers[].port",
    "--mem-fraction-static": (
        "capture_servers[].mem_fraction_static or model.sglang_mem_fraction_static"
    ),
    "--mps": "the capture launcher (--mps off)",
}
_OMNI_UNSUPPORTED_FLAGS: Mapping[str, str] = {
    "--api-key": "the capture adapter authenticates with SGLANG_OMNI_ADMIN_KEY only",
    "--config": "SGLang-Omni merges that file unchecked; list its flags instead",
}
_OMNI_REPEATABLE_FLAGS = frozenset({"--allowed-media-domain"})
#: Pinned SGLang CLI spellings that write the same option, checked against its
#: parser in tests. Positive/negative boolean flags belong to one group too:
#: they conflict under the no-overrides rule, but their argv is never rewritten.
_SGLANG_FLAG_ALIASES: Mapping[str, tuple] = {
    "--model-path": ("--model",),
    "--dist-init-addr": ("--nccl-init-addr",),
    "--tp-size": ("--tensor-parallel-size",),
    "--dcp-size": ("--decode-context-parallel-size",),
    "--pp-size": ("--pipeline-parallel-size",),
    "--ep-size": ("--expert-parallel-size", "--ep"),
    "--dp-size": ("--data-parallel-size",),
    "--attn-cp-size": ("--attention-context-parallel-size",),
    "--moe-dp-size": ("--moe-data-parallel-size",),
    "--dcp-replicate-q-proj": ("--no-dcp-replicate-q-proj",),
    "--enable-tp-lm-head-all-to-all": ("--no-enable-tp-lm-head-all-to-all",),
    "--enable-flashmla-prefill-token-packing": (
        "--no-enable-flashmla-prefill-token-packing",
    ),
    "--allow-local-media-files": ("--no-allow-local-media-files",),
    "--speculative-draft-model-path": ("--speculative-draft-model",),
    "--hisparse-config": ("--hierarchical-sparse-attention-extra-config",),
    "--experts-shared-outer-loras": ("--no-experts-shared-outer-loras",),
    "--lora-strict-loading": ("--no-lora-strict-loading",),
    "--dllm-fdfo": ("--no-dllm-fdfo",),
    "--enable-tf32-matmul": ("--no-enable-tf32-matmul",),
    "--attn-dp-size": ("--attention-data-parallel-size",),
    "--cuda-graph-prefill-max-context": ("--context-bucket",),
    "--enable-fused-qk-norm-rope": ("--no-enable-fused-qk-norm-rope",),
    "--speculative-enable-w4a4-mxfp4-megamoe": (
        "--no-speculative-enable-w4a4-mxfp4-megamoe",
    ),
    "--enable-hierarchical-cache": ("--enable-hicache",),
    "--mm-enable-dp-encoder": ("--no-mm-enable-dp-encoder",),
    "--ple-offload-embedding": ("--no-ple-offload-embedding",),
    "--enable-decoder-swa-bounded-replay": ("--no-enable-decoder-swa-bounded-replay",),
    "--enable-megamoe-for-layernorm-sp": ("--no-enable-megamoe-for-layernorm-sp",),
    "--enable-dsa-fused-indexer": ("--no-enable-dsa-fused-indexer",),
}
#: Complete pinned SGLang CLI options that are also prefixes of other options.
#: argparse matches these exactly instead of expanding them. Keep this small
#: table in sync with the installed parser (covered by the launch-plan tests),
#: without importing SGLang/PyTorch during configuration validation.
_SGLANG_EXACT_PREFIX_FLAGS = frozenset(
    {
        "--disable-cuda-graph",
        "--dllm-algorithm",
        "--enable-dp-attention",
        "--enable-linear-replayssm",
        "--enable-lora",
        "--enable-metrics",
        "--enable-torch-compile",
        "--ep",
        "--export-metrics-to-file",
        "--hicache-storage-backend",
        "--kv-canary",
        "--log-level",
        "--log-requests",
        "--model",
        "--prefill-decode-interval",
        "--quantization",
        "--radix-eviction-policy",
        "--sidecar",
        "--speculative-adaptive",
        "--speculative-draft-model",
        "--ssl-keyfile",
    }
)
#: Secret-valued SGLang options must be spelled out; plan rendering also
#: recognizes their prefixes so even an unvalidated command stays redacted.
SGLANG_SECRET_FLAGS = ("--api-key", "--admin-api-key")


#: ``sglang_*`` fields whose SGLang flag does not follow the
#: ``sglang_foo_bar`` -> ``--foo-bar`` convention.
_SGLANG_FLAG_NAMES: Mapping[str, str] = {
    "sglang_fp4_gemm_runner_backend": "--fp4-gemm-backend",
}
#: ``sglang_*`` fields that carry raw argv tokens instead of one flag.
SGLANG_PASSTHROUGH_FIELDS = frozenset({"sglang_extra_args"})
#: Capture-server environment the managed-local launcher sets itself.
_OWNED_SERVER_ENV_PREFIXES = ("MOONCAKE_", "DISAGG_")
_OWNED_SERVER_ENV = {
    "CUDA_VISIBLE_DEVICES": "capture_servers[].cuda_visible_devices",
    "ASCEND_RT_VISIBLE_DEVICES": "capture_servers[].cuda_visible_devices",
    "ASCEND_VISIBLE_DEVICES": "capture_servers[].cuda_visible_devices",
    "MUSA_VISIBLE_DEVICES": "capture_servers[].cuda_visible_devices",
    "HIP_VISIBLE_DEVICES": "capture_servers[].cuda_visible_devices",
    "ROCR_VISIBLE_DEVICES": "capture_servers[].cuda_visible_devices",
    "SGLANG_SPEC_CAPTURE_GPU_PUT": "capture_servers[].gpu_put",
    "SGLANG_SPEC_CAPTURE_PREFIX_CACHE_BYTES": ("capture_servers[].prefix_cache_bytes"),
    "SPECFORGE_SPEC_CAPTURE": "deployment.disaggregated.server_capture",
    "SGLANG_SPEC_CAPTURE_ARENA_BYTES": "mooncake.arena_bytes",
    "FLASHINFER_DISABLE_VERSION_CHECK": "the capture launcher",
}
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_SGLANG_CANONICAL_FLAGS = {
    alias: flag for flag, aliases in _SGLANG_FLAG_ALIASES.items() for alias in aliases
}


def sglang_field_flag(name: str) -> str:
    """The SGLang CLI flag rendered for the ``ModelConfig`` field *name*."""
    return _SGLANG_FLAG_NAMES.get(
        name, "--" + name.removeprefix("sglang_").replace("_", "-")
    )


def _with_aliases(flags: Mapping[str, str]) -> Dict[str, str]:
    """Extend *flags* with every other SGLang spelling of the same options."""
    expanded = dict(flags)
    for flag, owner in flags.items():
        canonical = _SGLANG_CANONICAL_FLAGS.get(flag, flag)
        for spelling in (canonical, *_SGLANG_FLAG_ALIASES.get(canonical, ())):
            expanded.setdefault(spelling, owner)
    return expanded


def _as_string_tokens(value, *, field_name: str):
    """Accept unquoted YAML numbers where SGLang expects a string token."""
    if isinstance(value, bool):
        raise ValueError(
            f"{field_name} must hold strings; quote boolean-looking values"
        )
    if isinstance(value, (int, float)):
        return str(value)
    return value


def _validate_extra_args_tokens(tokens: List[str], *, field_name: str) -> None:
    """Check backend-agnostic CLI token shape before backend-specific flag rules."""
    if tokens and not tokens[0].startswith("--"):
        raise ValueError(f"{field_name} must start with a --flag, got {tokens[0]!r}")
    for token in tokens:
        if not token.startswith("--"):
            continue
        flag = token.split("=", 1)[0]
        if flag == "--" or any(character.isspace() for character in flag):
            raise ValueError(
                f"{field_name} entry {token!r} is not a single flag; list each "
                "flag and each value as its own item"
            )


def _canonical_omni_flag(flag: str) -> str:
    if "." in flag:
        return flag
    return "--" + flag[2:].replace("_", "-")


def _validate_omni_extra_args(tokens: List[str], *, field_name: str) -> None:
    """Validate passthrough CLI flags for ``sgl-omni serve``.

    Unlike SGLang's ``argparse``, SGLang-Omni uses Typer/Click with dotted stage
    overrides (``--asr.engine.max_running_requests``) and repeatable options
    (``--allowed-media-domain``), and does not expand abbreviated flag prefixes.
    """
    _validate_extra_args_tokens(tokens, field_name=field_name)
    seen = set()
    for token in tokens:
        if token.startswith("-") and not token.startswith("--"):
            if len(token) > 1 and token[1].isalpha():
                raise ValueError(f"{field_name} must use long --flags, got {token!r}")
            continue
        if not token.startswith("--"):
            continue
        flag = token.split("=", 1)[0]
        canonical = _canonical_omni_flag(flag)
        if canonical in OMNI_LAUNCHER_OWNED_FLAGS:
            raise ValueError(
                f"{field_name} must not set {flag}; it is rendered from "
                f"{OMNI_LAUNCHER_OWNED_FLAGS[canonical]}"
            )
        if canonical in _OMNI_UNSUPPORTED_FLAGS:
            raise ValueError(
                f"{field_name} must not set {flag}; {_OMNI_UNSUPPORTED_FLAGS[canonical]}"
            )
        if canonical not in _OMNI_REPEATABLE_FLAGS and canonical in seen:
            raise ValueError(f"{field_name} repeats {flag}")
        seen.add(canonical)


def _validate_sglang_extra_args(
    tokens: List[str],
    *,
    field_name: str,
    reserved: Mapping[str, str],
) -> None:
    """Reject passthrough tokens that repeat or split a rendered SGLang flag.

    *reserved* maps every flag spelling already on the server command line to
    the setting that owns it. Flags are the ``--``-prefixed tokens; the rest
    are their values, so the list must open with a flag. SGLang's parser also
    expands unambiguous prefixes, so abbreviations of reserved, supplied,
    unsupported, or secret flags are rejected too. Exact options that happen
    to be prefixes remain valid.
    """
    _validate_extra_args_tokens(tokens, field_name=field_name)
    supplied = _with_aliases(
        {
            token.split("=", 1)[0]: field_name
            for token in tokens
            if token.startswith("--")
        }
    )
    spellings = sorted(
        set(reserved)
        | set(supplied)
        | set(_SGLANG_UNSUPPORTED_FLAGS)
        | set(SGLANG_SECRET_FLAGS)
    )
    seen = set()
    for token in tokens:
        if not token.startswith("--"):
            continue
        flag = token.split("=", 1)[0]
        if flag == "--" or any(character.isspace() for character in flag):
            raise ValueError(
                f"{field_name} entry {token!r} is not a single flag; list each "
                "flag and each value as its own item"
            )
        if flag in reserved:
            raise ValueError(
                f"{field_name} must not set {flag}; it is rendered from "
                f"{reserved[flag]}"
            )
        if flag in _SGLANG_UNSUPPORTED_FLAGS:
            raise ValueError(
                f"{field_name} must not set {flag}; {_SGLANG_UNSUPPORTED_FLAGS[flag]}"
            )
        for other in spellings:
            # Compare both directions: a global abbreviation can precede a
            # full per-server flag, or the abbreviation can come second.
            short, full = sorted((flag, other), key=len)
            if (
                short != full
                and short not in _SGLANG_EXACT_PREFIX_FLAGS
                and full.startswith(short)
            ):
                owner = reserved.get(other, field_name)
                raise ValueError(
                    f"{field_name} entry {flag} conflicts with {other} from {owner}: "
                    f"{short} is a prefix of {full}; spell out the full flag"
                )
        canonical = _SGLANG_CANONICAL_FLAGS.get(flag, flag)
        if canonical in seen:
            raise ValueError(f"{field_name} repeats {flag}")
        seen.add(canonical)


class StrictConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelConfig(StrictConfigModel):
    @model_validator(mode="before")
    @classmethod
    def _reject_removed_fields(cls, value):
        if isinstance(value, dict):
            reject_removed_fields("model", value)
        return value

    target_model_path: str
    #: Online capture always runs on an external SGLang server; the in-process
    #: HF/custom target backends were removed with the server-only cutover, so
    #: configs naming them fail at load instead of being silently ignored.
    #: ``sglang_omni`` captures a speech recognition model from an SGLang-Omni
    #: server, which builds the prompts itself.
    target_backend: Literal["sglang", "sglang_omni"] = "sglang"
    #: Retained for offline/config migration only. The server-only online path
    #: transports complete feature records and does not shard target outputs in
    #: the trainer.
    shard_target_output: bool = False
    #: Input family consumed by the capture provider. Built-in algorithms support
    #: text only; unsupported modalities fail during application resolution.
    input_modality: str = "text"
    trust_remote_code: bool = False
    #: Liger kernels for RMSNorm and SwiGLU. ``None`` (auto) uses them on a
    #: CUDA/ROCm trainer when the objective declares ``liger_by_default`` and
    #: the draft's dense FFNs use silu/swish; ``true`` uses them for any
    #: objective and fails when the trainer device or the activation cannot
    #: run them; ``false`` keeps the PyTorch modules.
    use_liger_kernel: Optional[bool] = None
    #: Triton kernel for grouped causal convolutions (DFlash2). ``None`` (auto)
    #: uses it when the draft has such a convolution and the trainer supports
    #: it (CUDA/ROCm, FP16/BF16/FP32, power-of-two group size up to 1024);
    #: ``true`` fails when it cannot be used; ``false`` keeps the eager one.
    use_fused_conv: Optional[bool] = None
    #: Triton kernel fusing head-wise RMSNorm, full-head non-interleaved RoPE,
    #: and layout transpose in GQA/MHA attention. On by default: ``None`` (auto)
    #: uses it on CUDA/ROCm/NPU FP16/BF16 attentions that support it; ``true`` fails
    #: when unsupported; ``false`` keeps the eager path. It differs from eager
    #: at rounding level (about one bf16 ULP); set ``false`` for main's exact
    #: numerics. On resume, unset follows the checkpoint.
    use_fused_qknorm_rope: Optional[bool] = None
    #: Auto-select Triton weighted RMSNorm and residual Add+RMSNorm on supported
    #: devices. True requires support, False disables fusion, and None follows
    #: the saved choice on resume.
    use_fused_rmsnorm: Optional[bool] = None
    #: Split block attention into a context-only FlexAttention pass and a
    #: Triton intra-block merge. On by default: ``None`` (auto) uses it when
    #: ``training.attention_backend`` is ``flex_attention``, ``flex_flash`` or
    #: ``usp`` with a Flex local backend on CUDA/ROCm, or ``auto`` selecting Flex
    #: on NVIDIA CUDA; ``true`` requires such a
    #: backend; ``false`` keeps the joint mask. It differs from the joint mask
    #: at rounding level (about one bf16 ULP); set ``false`` for main's exact
    #: numerics. On resume, unset follows the checkpoint.
    use_split_context_attention: Optional[bool] = None
    #: Opt-in delayed-scale single-pass FP8 GEMMs for draft backbone attention,
    #: dense FFN (including fused SwiGLU->FP8), and target-feature fusion
    #: projections. Preserves exact ``nn.Linear`` parameter names and checkpoint
    #: ``state_dict`` keys. Requires CUDA sm>=8.9, Triton, FP16/BF16, and
    #: 16-aligned dimensions; fails loudly if unsupported.
    fp8_backbone: bool = False
    embedding_key: str = "model.embed_tokens.weight"
    lm_head_key: str = "lm_head.weight"
    #: t2d/d2t vocab-mapping tensor file for the draft ("" = model has none).
    vocab_mapping_path: str = ""
    #: copy the frozen target embedding into the draft before training.
    load_target_embedding: bool = True
    torch_dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    cache_dir: Optional[str] = None
    #: DFlash-family and P-EAGLE mask token. ``None`` resolves it from the
    #: draft config, then the target tokenizer.
    #: Explicit tokenizer padding ID for released targets whose tokenizer
    #: metadata omits it or whose padding row is outside the unpadded vocab.
    tokenizer_pad_token_id: Optional[int] = Field(default=None, ge=0)
    #: SGLang target-engine tuning. Ignored by hf/custom backends.
    sglang_attention_backend: str = "flashinfer"
    sglang_mem_fraction_static: float = Field(default=0.4, gt=0.0, le=1.0)
    #: Keep the historical managed-local behavior by default. Hybrid targets
    #: such as Inkling require the radix tree and can opt back in explicitly.
    #: Disabling it is also required for hybrid linear-attention/Mamba targets
    #: on ROCm, whose mamba radix-cache ``extra_buffer`` strategy asserts
    #: CUDA/MUSA/NPU (FLA) at server init.
    sglang_disable_radix_cache: bool = True
    sglang_context_length: Optional[int] = Field(default=None, gt=0)
    sglang_enable_nccl_nvls: bool = False
    sglang_enable_symm_mem: bool = False
    sglang_enable_torch_compile: bool = False
    sglang_enable_dp_attention: bool = False
    sglang_enable_dp_lm_head: bool = False
    sglang_ep_size: int = Field(default=1, gt=0)
    sglang_max_running_requests: Optional[int] = Field(default=None, gt=0)
    sglang_max_total_tokens: Optional[int] = Field(default=None, gt=0)
    sglang_dp_size: Optional[int] = Field(default=None, gt=0)
    sglang_moe_a2a_backend: Optional[str] = None
    sglang_moe_runner_backend: Optional[str] = None
    sglang_page_size: Optional[int] = Field(default=None, gt=0)
    sglang_quantization: Optional[str] = None
    sglang_fp4_gemm_runner_backend: Optional[str] = None
    sglang_mamba_radix_cache_strategy: Optional[str] = None
    sglang_max_mamba_cache_size: Optional[int] = Field(default=None, gt=0)
    sglang_swa_full_tokens_ratio: Optional[float] = Field(
        default=None,
        gt=0.0,
        le=1.0,
    )
    sglang_mamba_full_memory_ratio: Optional[float] = Field(
        default=None,
        gt=0.0,
        le=1.0,
    )
    #: Positive token budget of one SGLang prefill batch.
    sglang_max_prefill_tokens: Optional[int] = Field(default=None, gt=0)
    #: Kernel backend for linear-attention (GDN/KDA) prefill in hybrid targets.
    sglang_linear_attn_prefill_backend: Optional[str] = None
    #: Blockwise FP8 GEMM runner, rendered as ``--fp8-gemm-backend``.
    sglang_fp8_gemm_backend: Optional[str] = None
    #: Pass SGLang's ``--disable-cuda-graph`` (decode and prefill graphs).
    sglang_disable_cuda_graph: bool = False
    #: Further SGLang CLI tokens appended to every managed-local capture
    #: server, one flag or value per item. Flags the launcher or another
    #: ``sglang_*`` field already renders are rejected.
    sglang_extra_args: List[str] = Field(default_factory=list)

    @field_validator("sglang_extra_args", mode="before")
    @classmethod
    def _string_extra_args(cls, value):
        if not isinstance(value, list):
            return value
        return [
            _as_string_tokens(item, field_name="model.sglang_extra_args")
            for item in value
        ]

    def rendered_sglang_flags(self) -> Dict[str, str]:
        """Every flag spelling the managed capture command derives from this model.

        Maps each flag, including SGLang aliases, to the setting that owns it.
        """
        rendered = dict(SGLANG_LAUNCHER_OWNED_FLAGS)
        if self.cache_dir:
            rendered["--download-dir"] = "model.cache_dir"
        for name in type(self).model_fields:
            if not name.startswith("sglang_") or name in SGLANG_PASSTHROUGH_FIELDS:
                continue
            value = getattr(self, name)
            if value is not None and value is not False:
                rendered.setdefault(sglang_field_flag(name), f"model.{name}")
        return _with_aliases(rendered)

    @model_validator(mode="after")
    def _check_sglang_extra_args(self):
        if self.target_backend == "sglang_omni":
            if self.sglang_extra_args:
                raise ValueError(
                    "model.sglang_extra_args configures SGLang and would be "
                    "ignored by SGLang-Omni; pass sgl-omni options in "
                    "capture_servers[].extra_args instead"
                )
            return self
        _validate_sglang_extra_args(
            self.sglang_extra_args,
            field_name="model.sglang_extra_args",
            reserved=self.rendered_sglang_flags(),
        )
        return self

    @model_validator(mode="after")
    def _validate_input_modality(self):
        if (
            not self.input_modality
            or self.input_modality.strip() != self.input_modality
            or any(character.isspace() for character in self.input_modality)
        ):
            raise ValueError(
                "model.input_modality must be a non-empty plugin identifier "
                "without whitespace"
            )
        return self


class DataConfig(StrictConfigModel):
    #: online mode — raw conversation JSON/JSONL.
    train_data_path: str = ""
    #: online mode — already-tokenized JSONL records.
    prompts_path: str = ""
    #: offline mode — directory of precomputed hidden-state .ckpt files.
    hidden_states_path: str = ""
    #: Reserved migration field. Online evaluation is unsupported; keep empty.
    eval_data_path: str = ""
    #: offline evaluation — directory of precomputed hidden-state .ckpt files.
    eval_hidden_states_path: str = ""
    max_length: int = Field(default=2048, gt=0)
    chat_template: str = "llama3"
    is_preformatted: bool = False
    train_only_last_turn: bool = False
    build_dataset_num_proc: int = Field(default=8, gt=0)
    #: Ordered background feature-loader workers. ``None`` uses the shared
    #: default (4) when unspecified.
    dataloader_num_workers: Optional[int] = Field(default=None, ge=0)
    cache_dir: str = "./cache"
    cache_key: Optional[str] = None
    max_prompts: Optional[int] = Field(default=None, ge=0)
    #: Media that conversations in ``train_data_path`` may contain. A row with
    #: any other media is an error. Capture servers then run with a tokenizer.
    #: ``audio`` requires ``model.target_backend: sglang_omni`` and speech rows.
    media_kinds: list[Literal["audio", "image", "video"]] = Field(default_factory=list)
    #: Speech rows only. ``target`` trains on what the target itself transcribes;
    #: ``dataset`` uses each row's transcript as the target's literal reply.
    speech_reply_source: Literal["target", "dataset"] = "target"
    #: Stop when the server skips more than this fraction of prompts, for example
    #: because their media expands past ``max_length``.
    max_skipped_fraction: float = Field(default=0.5, ge=0, le=1)

    @model_validator(mode="after")
    def _media_needs_conversations(self):
        if len(set(self.media_kinds)) != len(self.media_kinds):
            raise ValueError(f"data.media_kinds repeats a kind: {self.media_kinds}")
        if self.media_kinds and (not self.train_data_path or self.is_preformatted):
            raise ValueError(
                "data.media_kinds requires conversations in data.train_data_path; "
                "tokenized and preformatted data cannot carry media references"
            )
        return self

    @model_validator(mode="after")
    def _exactly_one_source(self):
        sources = [
            bool(self.train_data_path),
            bool(self.prompts_path),
            bool(self.hidden_states_path),
        ]
        if sum(sources) != 1:
            raise ValueError(
                "set exactly one of data.train_data_path (raw online data), "
                "data.prompts_path (pre-tokenized online data), or "
                "data.hidden_states_path (offline features)"
            )
        return self


class TrackingConfig(StrictConfigModel):
    """Optional experiment tracking behind the trainer's logger seam."""

    report_to: Literal["none", "wandb", "tensorboard", "swanlab", "mlflow"] = "none"
    wandb_project: Optional[str] = None
    wandb_name: Optional[str] = None
    wandb_key: Optional[str] = None
    wandb_offline: bool = False
    wandb_dir: Optional[str] = None
    swanlab_project: Optional[str] = None
    swanlab_name: Optional[str] = None
    swanlab_key: Optional[str] = None
    mlflow_tracking_uri: Optional[str] = None
    mlflow_experiment_name: Optional[str] = None
    mlflow_run_name: Optional[str] = None


class ProfilingConfig(StrictConfigModel):
    """Per-rank PyTorch trace window in completed optimizer steps."""

    enabled: bool = False
    start_step: int = Field(default=30, ge=0)
    num_steps: int = Field(default=4, gt=0)
    record_shapes: bool = False


def resolve_ref_watermarks(
    high: int, low: Optional[int], *, env: Optional[Mapping[str, str]] = None
) -> tuple[int, Optional[int]]:
    """Apply producer environment overrides before validating ref watermarks."""
    env = os.environ if env is None else env
    high_override = env.get("DISAGG_IN_FLIGHT_HIGH_WATERMARK")
    low_override = env.get("DISAGG_IN_FLIGHT_LOW_WATERMARK")
    high = int(high_override) if high_override is not None else high
    # The legacy high-only override resumes at the same threshold.
    low = (
        int(low_override)
        if low_override is not None
        else (None if high_override is not None else low)
    )
    resolved_low = high if low is None else low
    if high < 1 or not 0 <= resolved_low <= high:
        raise ValueError(
            "effective ref watermarks require high >= 1 and 0 <= low <= high"
        )
    return high, low


def resolve_dispatch_watermarks(
    cfg: Config, *, env: Optional[Mapping[str, str]] = None
) -> tuple[int, Optional[int]]:
    """Resolve producer watermarks that can hold a full consumer dispatch."""
    runtime = cfg.runtime
    high, low = resolve_ref_watermarks(
        runtime.in_flight_high_watermark, runtime.in_flight_low_watermark, env=env
    )
    trainer = cfg.deployment.trainer
    window = (
        trainer.nnodes
        * trainer.nproc_per_node
        * cfg.training.batch_size
        * cfg.training.accumulation_steps
    )
    required = consumer_dispatch_quantum(runtime.consumer_dispatch, window)
    for level, value in (("high", high), ("low", high if low is None else low)):
        if value < required:
            raise ValueError(
                f"{runtime.consumer_dispatch} {level} watermark {value} must cover "
                f"at least {required} samples per dispatch"
            )
    return high, low


class RuntimeConfig(StrictConfigModel):
    """Streaming bounds shared by unified disaggregated producer roles."""

    producer_lease: int = Field(default=8, gt=0)
    consumer_dispatch: Literal[
        "round_robin",
        "cost_balanced",
        "two_window_bucketed",
        "two_window_joint_balanced",
    ] = "round_robin"
    producer_concurrency: int = Field(default=1, gt=0)
    in_flight_high_watermark: int = Field(default=256, gt=0)
    in_flight_low_watermark: int = Field(default=192, ge=0)
    resident_high_watermark_bytes: Optional[int] = Field(default=None, gt=0)
    resident_low_watermark_bytes: Optional[int] = Field(default=None, ge=0)
    feature_store_max_resident_bytes: Optional[int] = Field(default=None, gt=0)
    feature_store_max_quarantined_bytes: int = Field(default=8 << 30, ge=0)

    @model_validator(mode="after")
    def _validate_watermarks(self):
        resolve_ref_watermarks(
            self.in_flight_high_watermark, self.in_flight_low_watermark
        )
        if (
            self.resident_high_watermark_bytes is None
            and self.resident_low_watermark_bytes is not None
        ):
            raise ValueError(
                "runtime.resident_low_watermark_bytes requires "
                "runtime.resident_high_watermark_bytes"
            )
        if (
            self.resident_high_watermark_bytes is not None
            and self.resident_low_watermark_bytes is not None
            and self.resident_low_watermark_bytes > self.resident_high_watermark_bytes
        ):
            raise ValueError(
                "runtime.resident_low_watermark_bytes must be <= "
                "runtime.resident_high_watermark_bytes"
            )
        if (
            self.feature_store_max_resident_bytes is not None
            and self.resident_high_watermark_bytes is not None
            and self.feature_store_max_resident_bytes
            < self.resident_high_watermark_bytes
        ):
            raise ValueError(
                "runtime.feature_store_max_resident_bytes must be >= "
                "runtime.resident_high_watermark_bytes"
            )
        return self


class TrainerDeploymentConfig(StrictConfigModel):
    """Process topology used by the unified CLI launcher."""

    nnodes: int = Field(default=1, gt=0)
    nproc_per_node: int = Field(default=1, gt=0)
    #: Node-local identity. Shared multi-node configs normally provide this
    #: through ``specforge train --node-rank`` instead.
    node_rank: Optional[int] = Field(default=None, ge=0)
    master_addr: Optional[str] = None
    master_port: int = Field(default=29500, gt=0, le=65535)

    @model_validator(mode="after")
    def _validate_topology(self):
        if self.node_rank is not None and self.node_rank >= self.nnodes:
            raise ValueError(
                "deployment.trainer.node_rank must be smaller than "
                "deployment.trainer.nnodes"
            )
        if self.nnodes > 1 and not self.master_addr:
            raise ValueError(
                "deployment.trainer.master_addr is required when nnodes > 1"
            )
        return self


MOONCAKE_PROTOCOLS = ("tcp", "rdma", "nvlink", "nvlink_intra")
MooncakeProtocol = Literal["tcp", "rdma", "nvlink", "nvlink_intra"]
ARENA_PROTOCOLS = ("nvlink", "nvlink_intra")
ARENA_TRANSPORT_FLAGS = {
    "nvlink": ("MC_FORCE_MNNVL", "MC_INTRANODE_NVLINK"),
    "nvlink_intra": ("MC_INTRANODE_NVLINK", "MC_FORCE_MNNVL"),
}


def validate_arena_transport_env(
    protocol: str,
    env: Mapping[str, Optional[str]],
    *,
    error_cls: type[Exception] = ValueError,
    where: Optional[str] = None,
) -> None:
    """Reject Mooncake transport flags that override or conflict with an NVLink arena."""
    suffix = f" in {where}" if where else ""
    if env.get("MC_FORCE_TCP") is not None:
        raise error_cls(
            f"MOONCAKE_PROTOCOL={protocol} requires MC_FORCE_TCP to be unset{suffix}"
        )
    transport_flag, other_flag = ARENA_TRANSPORT_FLAGS[protocol]
    if env.get(transport_flag) in (None, "", "0") or env.get(other_flag) is not None:
        raise error_cls(
            f"MOONCAKE_PROTOCOL={protocol} requires {transport_flag}=1 "
            f"and requires {other_flag} to be unset{suffix}"
        )


def validate_receive_buffers(
    receive_buffers: str, protocol: str, *, sp_size: int = 1
) -> None:
    """Device receive buffers need a transport that writes device memory.

    NVLink reads only into device memory, so it also requires them. Sequence
    parallelism shards unsharded Mooncake captures on the host before H2D
    placement, so device receive buffers cannot be used when ``sp_size > 1``.
    """
    if receive_buffers == "cuda" and protocol not in ("rdma", *ARENA_PROTOCOLS):
        raise ValueError(
            "deployment.disaggregated.receive_buffers=cuda needs an RDMA or NVLink "
            f"Mooncake transport; the effective MOONCAKE_PROTOCOL is {protocol!r}"
        )
    if protocol in ARENA_PROTOCOLS and receive_buffers != "cuda":
        raise ValueError(
            f"MOONCAKE_PROTOCOL={protocol} reads into device memory; set "
            "deployment.disaggregated.receive_buffers=cuda"
        )
    if receive_buffers == "cuda" and sp_size > 1:
        raise ValueError(
            "deployment.disaggregated.receive_buffers=cuda reads unsharded "
            "features directly into GPU memory and cannot be combined with "
            "sequence parallelism (sp_size > 1); use 'pinned' or 'pageable'"
        )


def _validate_cuda_devices(devices: List[str], *, field_name: str) -> None:
    for device in devices:
        if not device or device.strip() != device or "," in device:
            raise ValueError(
                f"{field_name} entries must be non-empty CUDA device tokens "
                f"without whitespace or commas, got {device!r}"
            )
    if len(set(devices)) != len(devices):
        raise ValueError(f"{field_name} must not contain duplicate CUDA devices")


class ManagedLocalMooncakeConfig(StrictConfigModel):
    """One loopback Mooncake master owned by the local CLI supervisor."""

    rpc_port: int = Field(default=35551, gt=0, le=65535)
    metadata_port: int = Field(default=35880, gt=0, le=65535)
    metrics_port: int = Field(default=35903, gt=0, le=65535)
    local_hostname: str = "127.0.0.1"
    #: Transport for every owned Mooncake client. None is resolved once when
    #: the launch plan is built: tcp on Ascend hosts and rdma everywhere else;
    #: the launch fails when no usable HCA is found. tcp opts out of RDMA.
    protocol: Optional[MooncakeProtocol] = None
    #: Both NVLink transports keep captures in server GPU arenas.
    #: Comma-separated HCAs for rdma. None selects every usable HCA of one link
    #: layer; a listed device that is not usable is an error.
    rdma_devices: Optional[str] = None
    global_segment_size_bytes: int = Field(default=32 << 30, gt=0)
    #: Arena size: HBM each capture server reserves for capture objects.
    #: Required with either NVLink transport. Leave room below ``mem_fraction_static``.
    arena_bytes: Optional[int] = Field(default=None, gt=0)
    local_buffer_size_bytes: int = Field(default=1 << 30, gt=0)
    startup_timeout_s: float = Field(default=60.0, gt=0)
    #: Budget for one readiness probe, capped by the remaining startup timeout.
    probe_timeout_s: float = Field(default=5.0, gt=0, allow_inf_nan=False)
    #: Master key-lease TTL (ms) forwarded to ``mooncake_master
    #: --default_kv_lease_ttl``. The consumer's teardown drain allows about
    #: 19.5s for leases to settle. Keep the managed-local default at 500ms so
    #: normal shutdown does not spend several seconds waiting for an expired
    #: read lease; set null to inherit Mooncake's server default.
    default_kv_lease_ttl_ms: Optional[int] = Field(default=500, gt=0)

    @model_validator(mode="after")
    def _validate_endpoint(self):
        ports = (self.rpc_port, self.metadata_port, self.metrics_port)
        if len(set(ports)) != len(ports):
            raise ValueError("managed_local Mooncake ports must be unique")
        if (self.protocol in ARENA_PROTOCOLS) != (self.arena_bytes is not None):
            raise ValueError(
                "managed_local.mooncake.arena_bytes is required with NVLink "
                "protocols and applies only to them"
            )
        if (
            not self.local_hostname
            or self.local_hostname.strip() != self.local_hostname
        ):
            raise ValueError(
                "managed_local.mooncake.local_hostname must be non-empty and "
                "must not contain surrounding whitespace"
            )
        return self


class ManagedLocalCaptureServerConfig(StrictConfigModel):
    """One SGLang capture server owned by the local supervisor.

    ``cuda_visible_devices`` holds plain device ordinals; the launcher maps
    them to the accelerator's visibility env var.
    """

    port: int = Field(gt=0, le=65535)
    cuda_visible_devices: List[str] = Field(min_length=1)
    #: Python from a separate SGLang environment; None uses the trainer's Python.
    python_executable: Optional[str] = Field(default=None, min_length=1)
    tp_size: int = Field(default=1, gt=0)
    #: Optional server-specific override. When omitted, inherit the canonical
    #: model.sglang_mem_fraction_static setting instead of silently shadowing it.
    mem_fraction_static: Optional[float] = Field(default=None, gt=0.0, le=1.0)
    attention_backend: Optional[str] = None
    startup_timeout_s: float = Field(default=1800.0, gt=0)
    #: None selects CUDA publication in the capture worker when
    #: mooncake.protocol is rdma explicitly, and host publication when the
    #: protocol is left unset (CUDA publication also needs GPUDirect RDMA).
    gpu_put: Optional[bool] = None
    #: Device-memory byte budget for hidden-state prefix reuse on this capture
    #: server (exported as ``SGLANG_SPEC_CAPTURE_PREFIX_CACHE_BYTES``). ``None``
    #: or ``0`` leaves prefix reuse disabled with zero radix-cache hooks.
    prefix_cache_bytes: Optional[int] = Field(default=None, ge=0, strict=True)
    #: SGLang's generation-based /health waits at least one second internally.
    probe_timeout_s: float = Field(default=5.0, gt=0, allow_inf_nan=False)
    #: SGLang CLI tokens for this server only, appended after
    #: ``model.sglang_extra_args``.
    extra_args: List[str] = Field(default_factory=list)
    #: Extra environment for this server process, such as the capture
    #: plugin's ``SGLANG_SPEC_CAPTURE_*`` knobs. Keys the launcher sets
    #: (Mooncake, transport and device visibility) are rejected.
    env: Dict[str, str] = Field(default_factory=dict)

    @field_validator("extra_args", mode="before")
    @classmethod
    def _string_extra_args(cls, value):
        if not isinstance(value, list):
            return value
        return [
            _as_string_tokens(
                item, field_name="managed_local.capture_servers[].extra_args"
            )
            for item in value
        ]

    @field_validator("env", mode="before")
    @classmethod
    def _string_env_values(cls, value):
        if not isinstance(value, dict):
            return value
        return {
            name: _as_string_tokens(
                item, field_name="managed_local.capture_servers[].env"
            )
            for name, item in value.items()
        }

    @model_validator(mode="after")
    def _validate_devices(self):
        _validate_cuda_devices(
            self.cuda_visible_devices,
            field_name="managed_local.capture_servers[].cuda_visible_devices",
        )
        if len(self.cuda_visible_devices) != self.tp_size:
            raise ValueError(
                "managed_local capture server tp_size must equal the number of "
                "cuda_visible_devices"
            )
        return self

    @model_validator(mode="after")
    def _validate_passthrough(self):
        # Backend-specific flag ownership is checked by Config, which sees target_backend.
        _validate_extra_args_tokens(
            self.extra_args,
            field_name="managed_local.capture_servers[].extra_args",
        )
        for name in self.env:
            if not _ENV_NAME.fullmatch(name):
                raise ValueError(
                    "managed_local.capture_servers[].env keys must be "
                    f"environment variable names, got {name!r}"
                )
            owner = _OWNED_SERVER_ENV.get(name) or (
                "the managed Mooncake/transport settings"
                if name.startswith(_OWNED_SERVER_ENV_PREFIXES)
                else None
            )
            if owner is not None:
                raise ValueError(
                    f"managed_local.capture_servers[].env must not set {name}; "
                    f"it is set from {owner}"
                )
        return self


class ManagedLocalStackConfig(StrictConfigModel):
    """Opt-in ownership of a complete single-node online capture stack.

    ``trainer_cuda_visible_devices`` holds plain device ordinals; the
    launcher maps them to the accelerator's visibility env var.
    """

    trainer_cuda_visible_devices: List[str] = Field(min_length=1)
    mooncake: ManagedLocalMooncakeConfig = Field(
        default_factory=ManagedLocalMooncakeConfig
    )
    capture_servers: List[ManagedLocalCaptureServerConfig] = Field(min_length=1)
    shutdown_grace_s: float = Field(default=30.0, gt=0)

    @model_validator(mode="after")
    def _validate_local_resources(self):
        _validate_cuda_devices(
            self.trainer_cuda_visible_devices,
            field_name="managed_local.trainer_cuda_visible_devices",
        )
        mooncake_ports = {
            self.mooncake.rpc_port,
            self.mooncake.metadata_port,
            self.mooncake.metrics_port,
        }
        capture_ports = [server.port for server in self.capture_servers]
        if len(set(capture_ports)) != len(capture_ports):
            raise ValueError("managed_local capture server ports must be unique")
        # An unset protocol can still resolve to tcp; the launch plan repeats
        # this check after resolving it.
        if any(server.gpu_put for server in self.capture_servers) and (
            self.mooncake.protocol == "tcp"
        ):
            raise ValueError(
                "managed_local capture_servers[].gpu_put needs mooncake.protocol "
                "'rdma', 'nvlink' or 'nvlink_intra'; "
                f"the {self.mooncake.protocol!r} transport cannot read device memory"
            )
        if self.mooncake.protocol in ARENA_PROTOCOLS and any(
            server.gpu_put is False for server in self.capture_servers
        ):
            raise ValueError(
                f"managed_local mooncake.protocol {self.mooncake.protocol!r} publishes device "
                "memory; capture_servers[].gpu_put cannot be false"
            )
        if self.mooncake.protocol not in ARENA_PROTOCOLS:
            overlap = mooncake_ports.intersection(capture_ports)
            if overlap:
                raise ValueError(
                    "managed_local capture and Mooncake ports must not overlap: "
                    f"{sorted(overlap)}"
                )

        server_devices = [
            device
            for server in self.capture_servers
            for device in server.cuda_visible_devices
        ]
        if len(set(server_devices)) != len(server_devices):
            raise ValueError(
                "managed_local capture servers must not share CUDA devices"
            )
        overlap_devices = set(server_devices).intersection(
            self.trainer_cuda_visible_devices
        )
        if overlap_devices:
            raise ValueError(
                "managed_local capture and trainer CUDA devices must be disjoint: "
                f"{sorted(overlap_devices)}"
            )
        return self


class DisaggregatedDeploymentConfig(StrictConfigModel):
    """Shared, non-secret topology for producer/consumer launch planning."""

    #: Attempt-scoped shared directory. The launcher derives refs, manifest,
    #: and lifecycle markers beneath it.
    control_dir: str
    #: Optional node-local root for the online consumer SQLite/WAL. When
    #: omitted, the historical control_dir-derived path remains in use.
    consumer_state_dir: Optional[str] = None
    #: Optional rank-0 HTTP relay for per-rank online inboxes.  This removes the
    #: shared-filesystem requirement between trainer nodes while keeping the
    #: authority-owned source channel and SQLite/WAL on trainer node 0.
    inbox_server_url: Optional[str] = None
    backend: Literal["shared_dir", "mooncake"]
    store_root: Optional[str] = None
    store_id: Optional[str] = None
    server_urls: List[str] = Field(default_factory=list)
    #: SGLang capture uses the
    #: ``specforge-sglang-capture`` plugin on an SGLang build with forward
    #: observers, deferred outputs and ``--enable-return-aux-hidden-states``.
    #: ``auto`` takes ``DISAGG_SERVER_CAPTURE`` when set, else detects the
    #: backend: managed_local probes each capture server's interpreter while
    #: planning; the producer reads an external server's ``/server_info``.
    server_capture: Literal["auto", "plugin"] = "auto"
    #: Estimate radix-prefix reuse from prepared text prompts by default.
    server_capture_prefix_cache: bool | Literal["auto"] = "auto"
    mooncake_metadata_server: Optional[str] = None
    mooncake_master_server_addr: Optional[str] = None
    mooncake_local_hostname: Optional[str] = None
    mooncake_protocol: Optional[MooncakeProtocol] = None
    mooncake_rdma_devices: Optional[str] = None
    #: Offline Mooncake producers own ingested feature objects until the
    #: consumer acknowledges them, so they require a positive segment. Online
    #: capture remains server-owned and the launcher forces client segments to
    #: zero for both SpecForge roles.
    producer_segment_size: Optional[int] = Field(default=None, gt=0)
    client_buffer_size: int = Field(default=256 << 20, gt=0)
    #: Consumer receive buffers for Mooncake ``get_into``: ``pageable`` allocates
    #: a fresh host tensor per feature (registered and unregistered around each
    #: read, then copied to the device on the training stream); ``pinned`` keeps
    #: a bounded pool of page-locked, once-registered host buffers and copies to
    #: the device on a side stream; ``cuda`` keeps the pool on the trainer device
    #: for device reads (Mooncake 0.3.x stages these through its client buffer).
    receive_buffers: Literal["pageable", "pinned", "cuda"] = "pinned"
    #: Retained receive-pool budget per rank; excludes output copies and overflow.
    receive_pool_bytes: int = Field(default=8 << 30, gt=0)
    idle_timeout_s: Optional[float] = Field(default=None, gt=0)
    peer_wait_timeout_s: Optional[float] = Field(default=None, gt=0)
    producer_hold_s: Optional[float] = Field(default=None, gt=0)
    #: Online consumer: run each optimizer boundary's durable ack (ledger
    #: commit, feature removes, DP ack collectives over a dedicated Gloo group)
    #: on a background thread while the next step computes. The durable marker
    #: lags by at most one optimizer step and is flushed before every
    #: checkpoint. Exported as ``DISAGG_ASYNC_ACK``; an explicit env value wins.
    #: Off keeps acks synchronous on the default group (no Gloo group).
    async_ack: bool = True
    #: SIGTERM-to-SIGKILL grace for a plain (non-managed) supervisor teardown.
    #: Workers translate SIGTERM into cleanup (Mooncake drains, checkpoint
    #: flush, failure sentinels), so this window must cover that work.
    #: managed_local supervisors use managed_local.shutdown_grace_s instead.
    shutdown_grace_s: float = Field(default=30.0, gt=0)
    managed_local: Optional[ManagedLocalStackConfig] = None

    @model_validator(mode="after")
    def _validate_store(self):
        if not self.control_dir:
            raise ValueError("deployment.disaggregated.control_dir must not be empty")
        if self.managed_local is not None:
            # External deployments resolve environment overrides in the launch
            # plan. An unset managed protocol is checked after resolution.
            if self.managed_local.mooncake.protocol is not None:
                validate_receive_buffers(
                    self.receive_buffers, self.managed_local.mooncake.protocol
                )
        if self.consumer_state_dir is not None and (
            not self.consumer_state_dir
            or self.consumer_state_dir.strip() != self.consumer_state_dir
        ):
            raise ValueError(
                "deployment.disaggregated.consumer_state_dir must be non-empty "
                "and must not contain surrounding whitespace"
            )
        if self.inbox_server_url is not None:
            parsed = urlparse(self.inbox_server_url)
            if (
                parsed.scheme != "http"
                or not parsed.hostname
                or parsed.port is None
                or parsed.username is not None
                or parsed.password is not None
                or parsed.path not in ("", "/")
                or parsed.params
                or parsed.query
                or parsed.fragment
            ):
                raise ValueError(
                    "deployment.disaggregated.inbox_server_url must be an "
                    "http://host:port origin without credentials, path, query, "
                    "or fragment"
                )
        if self.backend == "shared_dir" and not self.store_root:
            raise ValueError(
                "deployment.disaggregated.store_root is required for shared_dir"
            )
        if self.managed_local is not None:
            if self.backend != "mooncake":
                raise ValueError("managed_local requires backend=mooncake")
            if self.server_capture_prefix_cache is True and any(
                (server.prefix_cache_bytes or 0) <= 0
                for server in self.managed_local.capture_servers
            ):
                raise ValueError(
                    "deployment.disaggregated.server_capture_prefix_cache=true "
                    "with managed_local requires a positive "
                    "capture_servers[].prefix_cache_bytes on every capture server"
                )
            if self.store_root:
                raise ValueError("managed_local does not use store_root")
            if self.server_urls:
                raise ValueError(
                    "managed_local derives capture server URLs; do not set "
                    "deployment.disaggregated.server_urls"
                )
            configured_endpoints = {
                "mooncake_metadata_server": self.mooncake_metadata_server,
                "mooncake_master_server_addr": self.mooncake_master_server_addr,
                "mooncake_local_hostname": self.mooncake_local_hostname,
                "mooncake_protocol": self.mooncake_protocol,
                "mooncake_rdma_devices": self.mooncake_rdma_devices,
            }
            explicit = [name for name, value in configured_endpoints.items() if value]
            if explicit:
                raise ValueError(
                    f"managed_local derives Mooncake endpoints; do not set {explicit}"
                )
            if self.producer_segment_size is not None:
                raise ValueError(
                    "managed_local online capture is server-owned; do not set "
                    "producer_segment_size"
                )
        return self


class DeploymentConfig(StrictConfigModel):
    """User-facing launch topology for ``specforge train``."""

    mode: Literal["local_colocated", "disaggregated"] = "local_colocated"
    trainer: TrainerDeploymentConfig = Field(default_factory=TrainerDeploymentConfig)
    disaggregated: Optional[DisaggregatedDeploymentConfig] = None

    @model_validator(mode="after")
    def _validate_mode(self):
        if self.mode == "disaggregated" and self.disaggregated is None:
            raise ValueError(
                "deployment.disaggregated is required when "
                "deployment.mode=disaggregated"
            )
        if self.mode != "disaggregated" and self.disaggregated is not None:
            raise ValueError(
                "deployment.disaggregated requires deployment.mode=disaggregated"
            )
        return self


class WeightsFromConfig(StrictConfigModel):
    checkpoint: str
    mapping: Optional[dict] = None
    allow_new: List[str] = Field(default_factory=list)


class InitializationConfig(StrictConfigModel):
    @model_validator(mode="before")
    @classmethod
    def _reject_removed_fields(cls, value):
        if isinstance(value, dict):
            reject_removed_fields("initialization", value)
        return value

    checkpoint: Optional[str] = None
    weights_from: Optional[WeightsFromConfig] = None
    from_target: Optional[dict] = None
    adapter: Optional[str] = None

    @model_validator(mode="after")
    def _exclusive_sources(self):
        if self.checkpoint and (self.weights_from or self.from_target):
            raise ValueError(
                "initialization.checkpoint excludes weights_from/from_target"
            )
        if self.adapter and not self.checkpoint:
            raise ValueError("adapter requires initialization.checkpoint")
        return self


class LossTermConfig(StrictConfigModel):
    """User-selected formula and coefficient; defaults belong to the protocol."""

    kind: str = Field(default="default", strict=True)
    options: dict[str, object] = Field(default_factory=dict)
    coefficient: float = Field(default=1.0, strict=True, ge=0, allow_inf_nan=False)


class LossExecutionConfig(StrictConfigModel):
    """Projection chunking and recomputation, independent of the formula."""

    chunk_size: int | None = Field(default=None, strict=True, ge=0)
    checkpoint: bool = Field(default=True, strict=True)
    trim: bool = Field(default=False, strict=True)
    teacher_chunk_size: int | None = Field(default=None, strict=True, gt=0)
    #: Opt-in quantized frozen LM-head CE projection ("none", "fp8",
    #: "nvfp4_fwd", or "nvfp4"). Default "none" preserves BF16/FP16/FP32.
    frozen_head_precision: Literal["none", "fp8", "nvfp4_fwd", "nvfp4"] = "none"


class LossConfig(StrictConfigModel):
    """Shared syntax for run files and programmatic objective construction."""

    terms: dict[str, LossTermConfig] = Field(default_factory=dict)
    #: ``None`` (auto) uses a default-enabled optimized implementation where
    #: one applies and the reference formula otherwise; ``true`` requires
    #: optimized execution and fails where it cannot run; ``false`` always
    #: evaluates the reference.
    fused: bool | None = Field(default=None, strict=True)
    execution: LossExecutionConfig = Field(default_factory=LossExecutionConfig)


class TrainingConfig(StrictConfigModel):
    objective: Optional[str] = None
    objective_options: dict = Field(default_factory=dict)
    loss: dict = Field(
        default_factory=dict
    )  # Named terms, shared fusion switch and scheduling.
    weighting: Optional[dict] = None
    frozen: List[str] = Field(default_factory=list)

    num_epochs: int = Field(default=1, gt=0)
    max_steps: Optional[int] = Field(default=None, gt=0)
    total_steps: Optional[int] = Field(default=None, gt=0)
    batch_size: int = Field(default=1, gt=0)
    batching: Literal["padded", "varlen"] = "padded"
    accumulation_steps: int = Field(default=1, gt=0)
    fsdp_sharding: Literal["SHARD_GRAD_OP", "FULL_SHARD", "NO_SHARD"] = "SHARD_GRAD_OP"
    #: The data-parallel runtime; ``None`` takes the default, ``fsdp2``, which
    #: stores the trainable draft in fp32 (the masters), computes in
    #: ``model.torch_dtype``, and accumulates and reduces gradients in fp32 by
    #: default (or ``model.torch_dtype`` via ``training.gradient_dtype``),
    #: driving registry-built optimizers directly. ``fsdp`` (DDP for
    #: ``NO_SHARD``, FSDP1 otherwise) is the previous runtime: it stores the
    #: trainable draft in ``model.torch_dtype``, accumulates and reduces
    #: gradients in it, and keeps fp32 masters in the optimizer. A run that
    #: resumes an ``fsdp`` checkpoint has to name one of the two.
    runtime: Optional[Literal["fsdp", "fsdp2"]] = None
    #: Optional gradient accumulation and reduction dtype override. ``None``
    #: follows the runtime default (``model.torch_dtype`` for ``fsdp``,
    #: ``float32`` for ``fsdp2``). Under ``fsdp2``, setting this to
    #: ``model.torch_dtype`` (e.g. ``bfloat16``) avoids 2x unsharded fp32
    #: gradient buffers across micro-batches and gives FSDP1 parity.
    gradient_dtype: Optional[Literal["bfloat16", "float16", "float32"]] = None
    ddp_bucket_cap_mb: Optional[float] = Field(default=None, gt=0)
    #: ``fsdp2`` with ``NO_SHARD`` only: every that many optimizer steps, stop
    #: the run when the ranks' copies of a trainable parameter differ. ``NO_SHARD``
    #: never resynchronizes the copies, so they stay equal only while every rank
    #: computes bit-identical updates. 0 never checks.
    replica_check_interval: int = Field(default=0, ge=0)
    optimizer: str = Field(default="adamw", min_length=1)
    optimizer_options: dict = Field(default_factory=dict)
    param_group_policy: str = Field(default="default", min_length=1)
    learning_rate: float = Field(default=1e-4, gt=0.0)
    weight_decay: float = Field(default=0.0, ge=0.0)
    lr_scheduler: str = Field(default="cosine", min_length=1)
    lr_scheduler_options: dict = Field(default_factory=dict)
    warmup_ratio: float = Field(default=0.015, ge=0.0, le=1.0)
    min_lr_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    max_grad_norm: float = Field(default=0.5, gt=0.0)
    #: Keep FP32 Adam masters and moments on CPU while the trainable draft
    #: remains on the accelerator.
    optimizer_cpu_offload: bool = False
    #: Recompute draft backbone activations in backward, independently of
    #: the projection and loss checkpoint in training.loss.execution.
    draft_gradient_checkpointing: bool = False
    attention_backend: Literal[
        "eager",
        "sdpa",
        "ascend",
        "auto",
        "flex_attention",
        "flex_flash",
        "fa",
        "usp",
    ] = "flex_attention"
    #: Trainer tensor parallelism. The unified runtime currently requires one;
    #: target-model TP belongs to external or managed capture servers.
    tp_size: int = Field(default=1, gt=0)
    sp_ulysses_size: int = Field(default=1, gt=0)
    sp_ring_size: int = Field(default=1, gt=0)
    dist_timeout: int = Field(default=10, gt=0)
    save_interval: int = Field(default=0, ge=0)
    #: Run a full evaluation pass every N optimizer steps (0 = disabled).
    eval_interval: int = Field(default=0, ge=0)
    log_interval: int = Field(default=50, gt=0)
    #: CheckpointManager rotation: keep the newest N checkpoints (0 = keep all).
    max_checkpoints: int = Field(default=0, ge=0)
    #: resume target: a checkpoint dir / file:// URI / run root.
    resume_from: Optional[str] = None
    #: ``all`` is an offline colocated run. Online runs launch producer and
    #: consumer as separate ``specforge train`` processes with the same config
    #: and different roles.
    role: Literal["auto", "all", "producer", "consumer"] = "all"
    seed: int = 42
    #: Where block objectives (DFlash, DFlash2, Domino, DSpark, DSpine)
    #: draw their anchors. ``device`` samples in the forward from the global
    #: generator. ``host`` samples before the batch is placed, from ``seed``,
    #: the sample's id and the epoch, so a sample's anchors do not depend on its
    #: rank, its padding or the data-parallel size. Same sampling law; other
    #: draws, so switching changes a run's trajectory, and a resume must keep
    #: the mode and the seed (the checkpoint records both). Reproducible across
    #: launches only where sample ids are.
    anchor_sampling: Literal["device", "host"] = "device"
    #: Deterministic online prompt ordering. ``None`` preserves the historical
    #: behavior of using the run RNG seed for both model and prompt sampling.
    prompt_seed: Optional[int] = None

    @model_validator(mode="before")
    @classmethod
    def _reject_removed_fields(cls, value):
        if isinstance(value, dict):
            reject_removed_loss_fields(value)
            reject_removed_fields("training", value)
        return value

    @field_validator("loss")
    @classmethod
    def _validate_loss(cls, value):
        return LossConfig.model_validate(value).model_dump(exclude_unset=True)

    @model_validator(mode="after")
    def _validate_training_shape(self):
        sp_size = self.sp_ulysses_size * self.sp_ring_size
        if self.attention_backend == "usp":
            if self.batching == "varlen":
                raise ValueError(
                    "training.batching=varlen does not support attention_backend=usp; "
                    "use fa or flex_attention"
                )
            if self.batch_size != 1:
                raise ValueError(
                    "USP attention currently requires training.batch_size=1"
                )
            if sp_size <= 1:
                raise ValueError(
                    "USP attention requires sp_ulysses_size * sp_ring_size > 1"
                )
        elif sp_size != 1:
            raise ValueError(
                "training.sp_ulysses_size/sp_ring_size require "
                "training.attention_backend=usp"
            )
        from specforge.optimizer import optimizer_requires_fsdp2

        if optimizer_requires_fsdp2(self.optimizer) and self.runtime_name != "fsdp2":
            raise ValueError(
                f"training.optimizer={self.optimizer!r} is fsdp2-only and "
                "requires training.runtime='fsdp2'"
            )
        if self.runtime_name == "fsdp2" and self.optimizer_cpu_offload:
            raise ValueError(
                "training.runtime=fsdp2 keeps the fp32 masters in the "
                "parameters; training.optimizer_cpu_offload has no copy to "
                "move to the host. Set training.runtime=fsdp to keep the offload."
            )
        if self.replica_check_interval and not (
            self.runtime_name == "fsdp2" and self.fsdp_sharding == "NO_SHARD"
        ):
            raise ValueError(
                "training.replica_check_interval compares the copies that "
                "training.runtime=fsdp2 keeps on every rank under "
                "training.fsdp_sharding=NO_SHARD; this run keeps none to compare"
            )
        return self

    @property
    def runtime_name(self) -> str:
        """The runtime in effect: the one named, else the default."""
        return self.runtime or "fsdp2"


class Config(StrictConfigModel):
    draft: Optional[dict | str] = None
    initialization: Optional[InitializationConfig] = None
    resume: Optional[str] = None
    model: ModelConfig
    data: DataConfig
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    profiling: ProfilingConfig = Field(default_factory=ProfilingConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    deployment: DeploymentConfig = Field(default_factory=DeploymentConfig)
    run_id: str = "specforge-run"
    output_dir: str = "./output"

    @model_validator(mode="before")
    @classmethod
    def _default_role_for_deployment(cls, values):
        """Resolve the process-role default from the canonical topology."""
        if not isinstance(values, dict):
            return values
        raw = dict(values)
        deployment = dict(raw.get("deployment") or {})
        training = dict(raw.get("training") or {})
        mode = deployment.get("mode", "local_colocated")
        training.setdefault("role", "auto" if mode == "disaggregated" else "all")
        raw["training"] = training
        return raw

    @property
    def resume_path(self) -> Optional[str]:
        return self.resume or self.training.resume_from

    @model_validator(mode="after")
    def _validate_run_structure(self):
        """Validate topology and cross-field shape without resolving algorithms."""
        if self.resume:
            if self.training.resume_from and self.training.resume_from != self.resume:
                raise ValueError("resume and training.resume_from disagree")
        if self.initialization is not None and self.resume_path:
            raise ValueError("initialization and resume are mutually exclusive")
        if self.draft is None and not (
            self.resume_path or (self.initialization and self.initialization.checkpoint)
        ):
            raise ValueError(
                "Training requires draft, initialization.checkpoint or resume"
            )
        mode = self.mode
        deployment = self.deployment.mode
        role = self.training.role

        if self.runtime.consumer_dispatch in (
            "two_window_bucketed",
            "two_window_joint_balanced",
        ):
            resolve_dispatch_watermarks(self)

        if mode == "online" and deployment != "disaggregated":
            raise ValueError(
                "online training requires deployment.mode=disaggregated; "
                "colocated online training is no longer supported"
            )
        if role != "all" and deployment != "disaggregated":
            raise ValueError(
                "training.role=auto/producer/consumer requires "
                "deployment.mode=disaggregated"
            )
        if deployment == "disaggregated" and role == "all":
            raise ValueError(
                "deployment.mode=disaggregated requires "
                "training.role=auto, producer, or consumer"
            )

        if self.training.role == "producer" and self.profiling.enabled:
            raise ValueError(
                "profiling.enabled applies to trainer roles, not a capture-only "
                "producer"
            )
        if self.training.gradient_dtype is not None:
            if (
                self.training.runtime_name == "fsdp"
                and self.training.gradient_dtype != self.model.torch_dtype
            ):
                raise ValueError(
                    "training.runtime=fsdp accumulates and reduces gradients in "
                    f"model.torch_dtype ({self.model.torch_dtype}); got "
                    f"training.gradient_dtype={self.training.gradient_dtype}"
                )
            if (
                self.training.runtime_name == "fsdp2"
                and self.training.gradient_dtype
                not in ("float32", self.model.torch_dtype)
            ):
                raise ValueError(
                    "training.runtime=fsdp2 supports training.gradient_dtype in "
                    f"('float32', {self.model.torch_dtype!r}); got "
                    f"{self.training.gradient_dtype!r}"
                )
        if self.data.eval_data_path:
            raise ValueError(
                "data.eval_data_path is unsupported; online evaluation is not "
                "supported by the server-only capture path"
            )
        has_eval_source = bool(self.data.eval_hidden_states_path)
        has_eval_interval = self.training.eval_interval > 0
        if has_eval_source != has_eval_interval:
            raise ValueError(
                "an eval data source and training.eval_interval must be "
                "configured together"
            )
        if self.data.eval_hidden_states_path and mode != "offline":
            raise ValueError(
                "data.eval_hidden_states_path requires an offline training data source"
            )
        if (
            mode == "online"
            and deployment == "disaggregated"
            and self.deployment.disaggregated is not None
            and self.deployment.disaggregated.backend != "mooncake"
        ):
            raise ValueError(
                "online disaggregated training requires "
                "deployment.disaggregated.backend=mooncake"
            )
        managed_local = (
            self.deployment.disaggregated.managed_local
            if self.deployment.disaggregated is not None
            else None
        )
        consumer_state_dir = (
            self.deployment.disaggregated.consumer_state_dir
            if self.deployment.disaggregated is not None
            else None
        )
        inbox_server_url = (
            self.deployment.disaggregated.inbox_server_url
            if self.deployment.disaggregated is not None
            else None
        )
        if consumer_state_dir is not None:
            if mode != "online" or deployment != "disaggregated":
                raise ValueError(
                    "deployment.disaggregated.consumer_state_dir is valid only "
                    "for online disaggregated training"
                )
        if inbox_server_url is not None:
            if mode != "online" or deployment != "disaggregated":
                raise ValueError(
                    "deployment.disaggregated.inbox_server_url is valid only "
                    "for online disaggregated training"
                )
            if self.deployment.trainer.nnodes < 2:
                raise ValueError(
                    "deployment.disaggregated.inbox_server_url requires a "
                    "multi-node trainer"
                )
        if (
            mode == "online"
            and deployment == "disaggregated"
            and managed_local is None
            and self.deployment.trainer.nnodes > 1
            and consumer_state_dir is None
        ):
            raise ValueError(
                "multi-node online consumers require an explicit node-local "
                "deployment.disaggregated.consumer_state_dir for SQLite/WAL"
            )
        if managed_local is not None:
            if mode != "online":
                raise ValueError("managed_local supports online capture only")
            if self.deployment.trainer.nnodes != 1:
                raise ValueError("managed_local requires deployment.trainer.nnodes=1")
            if self.training.role != "auto":
                raise ValueError(
                    "managed_local requires the persisted training role to be auto"
                )
            if self.resume_path is not None:
                raise ValueError("managed_local does not support resume")
            mooncake = managed_local.mooncake
            if mooncake.protocol in ARENA_PROTOCOLS:
                arenas = mooncake.arena_bytes * len(managed_local.capture_servers)
                watermark = self.runtime.resident_high_watermark_bytes
                if watermark is None or watermark > arenas:
                    raise ValueError(
                        f"NVLink capture keeps objects in {arenas} bytes of "
                        "capture-server HBM (arena_bytes per server); set "
                        "runtime.resident_high_watermark_bytes no higher"
                    )
            if (
                len(managed_local.trainer_cuda_visible_devices)
                != self.deployment.trainer.nproc_per_node
            ):
                raise ValueError(
                    "managed_local trainer_cuda_visible_devices count must equal "
                    "deployment.trainer.nproc_per_node"
                )
            if self.model.target_backend == "sglang_omni":
                for index, server in enumerate(managed_local.capture_servers):
                    _validate_omni_extra_args(
                        server.extra_args,
                        field_name=f"managed_local.capture_servers[{index}].extra_args",
                    )
            else:
                if (
                    self.deployment.disaggregated.server_capture_prefix_cache is True
                    or any(
                        (server.prefix_cache_bytes or 0) > 0
                        for server in managed_local.capture_servers
                    )
                ) and self.model.sglang_disable_radix_cache:
                    raise ValueError(
                        "managed_local prefix caching requires "
                        "model.sglang_disable_radix_cache=false"
                    )
                minimum_context_length = (
                    self.data.max_length + SGLANG_CAPTURE_CONTEXT_HEADROOM
                )
                if (
                    self.model.sglang_context_length is not None
                    and self.model.sglang_context_length < minimum_context_length
                ):
                    raise ValueError(
                        "managed_local model.sglang_context_length must be at least "
                        "data.max_length + "
                        f"{SGLANG_CAPTURE_CONTEXT_HEADROOM} for SGLang capture "
                        "request headroom "
                        f"({minimum_context_length})"
                    )
                unsupported_dp_options = [
                    name
                    for name in (
                        "sglang_enable_dp_attention",
                        "sglang_enable_dp_lm_head",
                    )
                    if getattr(self.model, name)
                ]
                if unsupported_dp_options:
                    raise ValueError(
                        "managed_local capture servers do not support SGLang DP "
                        f"options: {unsupported_dp_options}"
                    )
                ep_size = self.model.sglang_ep_size
                incompatible_tp_sizes = sorted(
                    {
                        server.tp_size
                        for server in managed_local.capture_servers
                        if ep_size > server.tp_size or server.tp_size % ep_size
                    }
                )
                if incompatible_tp_sizes:
                    raise ValueError(
                        "model.sglang_ep_size must be no larger than and evenly "
                        "divide every managed capture-server tp_size; incompatible "
                        f"tp sizes: {incompatible_tp_sizes}"
                    )
                # A flag is set in exactly one place on each server command line.
                rendered = self.model.rendered_sglang_flags()
                reserved = dict(rendered)
                global_flags = {
                    token.split("=", 1)[0]: "model.sglang_extra_args"
                    for token in self.model.sglang_extra_args
                    if token.startswith("--")
                }
                for flag, owner in _with_aliases(global_flags).items():
                    reserved.setdefault(flag, owner)
                for index, server in enumerate(managed_local.capture_servers):
                    _validate_sglang_extra_args(
                        server.extra_args,
                        field_name=f"managed_local.capture_servers[{index}].extra_args",
                        reserved=reserved,
                    )
        sp_size = self.training.sp_ulysses_size * self.training.sp_ring_size
        if (
            self.deployment.disaggregated is not None
            and self.deployment.disaggregated.backend == "mooncake"
            and sp_size > 1
        ):
            disagg = self.deployment.disaggregated
            effective_protocol = (
                disagg.managed_local.mooncake.protocol
                if disagg.managed_local is not None
                and disagg.managed_local.mooncake.protocol is not None
                else (disagg.mooncake_protocol or "tcp")
            )
            validate_receive_buffers(
                disagg.receive_buffers, effective_protocol, sp_size=sp_size
            )
        if self.training.role == "producer" and self.resume_path is not None:
            raise ValueError("training.resume_from is valid only for a trainer role")
        if mode == "offline" and self.training.tp_size != 1:
            raise ValueError(
                "offline feature consumers do not implement trainer tensor "
                "parallelism; keep training.tp_size=1 so every non-SP rank "
                "receives its own data shard"
            )
        if (
            mode == "online"
            and deployment == "disaggregated"
            and self.training.tp_size != 1
        ):
            raise ValueError(
                "the disaggregated online consumer does not implement trainer "
                "tensor parallelism; configure target TP on the external server "
                "and keep training.tp_size=1"
            )
        return self

    @property
    def mode(self) -> str:
        return "offline" if self.data.hidden_states_path else "online"

    def validate_world_size(self, world_size: int) -> None:
        if world_size < 1:
            raise ValueError(f"world_size must be positive, got {world_size}")
        tp_size = self.training.tp_size
        sp_size = self.training.sp_ulysses_size * self.training.sp_ring_size
        if world_size % tp_size:
            raise ValueError(
                f"world_size={world_size} must be divisible by "
                f"training.tp_size={tp_size}"
            )
        if world_size % sp_size:
            raise ValueError(
                f"world_size={world_size} must be divisible by draft sequence "
                f"parallel size {sp_size} "
                "(sp_ulysses_size * sp_ring_size)"
            )

    @classmethod
    def from_file(cls, path: str) -> "Config":
        with open(path, "r") as f:
            if path.endswith((".yaml", ".yml")):
                import yaml

                raw = yaml.safe_load(f)
            else:
                raw = json.load(f)
        return cls.model_validate(raw)


def apply_overrides(config: Config, overrides: List[str]) -> Config:
    """Apply dotted ``section.field=value`` overrides, re-validating the result.

    Only the file's own fields and the overridden ones count as set afterwards.
    Keys under an untyped mapping (``training.objective_options`` and the like)
    may be new, and their values are parsed as YAML. ``null`` (or ``~``) clears
    an optional field or section; a required field rejects it.
    """
    import yaml

    raw = config.model_dump(exclude_unset=True)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override {item!r} is not of the form path=value")
        path, value = item.split("=", 1)
        keys = path.split(".")
        if len(keys) > 1:
            if keys[0] == "training":
                reject_removed_loss_fields({keys[1]}, override=True)
            reject_removed_fields(keys[0], {keys[1]})
        owner, node = config, raw
        for key in keys[:-1]:
            owner = _override_field(owner, key, path)
            if not isinstance(owner, (BaseModel, dict)):
                raise ValueError(f"override path {path!r} does not exist")
            if not isinstance(node.get(key), dict):
                node[key] = (
                    owner.model_dump(exclude_unset=True)
                    if isinstance(owner, BaseModel)
                    else dict(owner)
                )
            node = node[key]
        current = _override_field(owner, keys[-1], path)
        untyped = isinstance(owner, dict)
        structured = isinstance(current, (BaseModel, dict, list)) or current is None
        if value.strip() in ("null", "~"):
            value = None
        elif untyped or (structured and value.lstrip().startswith(("[", "{"))):
            try:
                value = yaml.safe_load(value)
            except yaml.YAMLError as exc:
                raise ValueError(
                    f"override {path!r} contains an invalid structured value"
                ) from exc
        node[keys[-1]] = value  # pydantic coerces scalars on re-validation
    return Config.model_validate(raw)


def _override_field(owner, key, path):
    if isinstance(owner, BaseModel):
        if key not in type(owner).model_fields:
            raise ValueError(f"override path {path!r} does not exist")
        return getattr(owner, key)
    return owner.get(key)


def load_config(path: str, overrides: Optional[List[str]] = None) -> Config:
    config = Config.from_file(path)
    if overrides:
        config = apply_overrides(config, overrides)
    return config


__all__ = [
    "ModelConfig",
    "DataConfig",
    "TrackingConfig",
    "ProfilingConfig",
    "RuntimeConfig",
    "TrainerDeploymentConfig",
    "ManagedLocalMooncakeConfig",
    "ManagedLocalCaptureServerConfig",
    "ManagedLocalStackConfig",
    "DisaggregatedDeploymentConfig",
    "DeploymentConfig",
    "TrainingConfig",
    "Config",
    "load_config",
    "apply_overrides",
]
