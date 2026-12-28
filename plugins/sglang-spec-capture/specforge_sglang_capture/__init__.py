# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""SGLang plugin: SpecForge server-side spec capture into Mooncake.

Installed into the SGLang environment, SGLang's ``load_plugins()`` calls
:func:`register` in every process (entry point group ``sglang.srt.plugins``).
Capture is enabled only when ``SPECFORGE_SPEC_CAPTURE=1``; the server must also
run with ``--enable-return-aux-hidden-states`` (plus ``--speculative-algorithm``
naming the capture convention) and ``--return-hidden-states-mode full``
(checked when the scheduler starts). Both unchunked (``--chunked-prefill-size -1``)
and chunked prefills are supported.
"""

from __future__ import annotations

import os

TREE_EXPERIMENT_ENV = "SPECFORGE_SPECOPD_EXPERIMENTAL_TREE"

ENABLE_ENV = "SPECFORGE_SPEC_CAPTURE"

_SCHEDULER = "sglang.srt.managers.scheduler.Scheduler"


def enabled() -> bool:
    return os.environ.get(ENABLE_ENV) == "1"


def register() -> None:
    """Register the scheduler hooks; a no-op unless capture is enabled."""
    if not enabled():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        f"{_SCHEDULER}.get_output_streamer_class",
        _capture_streamer_class,
        HookType.AFTER,
    )
    HookRegistry.register(f"{_SCHEDULER}.__init__", _install, HookType.AFTER)
    HookRegistry.register(
        f"{_SCHEDULER}.get_internal_state", _capture_internal_state, HookType.AFTER
    )
    if os.environ.get(TREE_EXPERIMENT_ENV) == "1":
        HookRegistry.register(
            "sglang.srt.model_executor.forward_batch_info.ForwardBatch.init_new",
            _tree_forward_batch,
            HookType.AFTER,
        )
        HookRegistry.register(
            "sglang.srt.layers.attention.flashinfer_backend.FlashInferAttnBackend.init_forward_metadata",
            _tree_attention_plan,
            HookType.AROUND,
        )
        HookRegistry.register(
            "sglang.srt.model_executor.runner.eager_runner.EagerRunner.load_batch",
            _tree_eager_batch,
            HookType.AFTER,
        )

    from specforge_sglang_capture.capture import prefix_cache_bytes_from_env

    if prefix_cache_bytes_from_env() > 0:
        from specforge_sglang_capture.prefix_cache import register_radix_hooks

        register_radix_hooks(HookRegistry, HookType)


def _capture_streamer_class(streamer_class, scheduler, *args, **kwargs):
    from specforge_sglang_capture.capture import capture_streamer_class

    return capture_streamer_class(streamer_class)


def _install(result, scheduler, *args, **kwargs):
    from specforge_sglang_capture.capture import install

    # Raising here fails scheduler startup, unlike errors in register(), which
    # load_plugins() only logs.
    if os.environ.get(TREE_EXPERIMENT_ENV) == "1":
        from sglang.srt.runtime_context import get_exec, get_parallel

        from specforge_sglang_capture.capture import prefix_cache_bytes_from_env
        from specforge_sglang_capture.tree_attention import (
            tree_head_manifest,
            validate_tree_runtime,
        )

        if prefix_cache_bytes_from_env() > 0:
            raise RuntimeError("SpecOPD trees require prefix caching disabled")
        validate_tree_runtime(scheduler, get_exec())
        parallel = get_parallel()
        head = scheduler.tp_worker.model_runner.model.lm_head
        head_shards = tree_head_manifest(head, parallel)
    runtime = install(scheduler)
    if os.environ.get(TREE_EXPERIMENT_ENV) == "1":
        runtime.tree_head_shards = head_shards
    return result


def _tree_forward_batch(result, cls, batch, model_runner, *args, **kwargs):
    from specforge_sglang_capture.capture import request_spec
    from specforge_sglang_capture.tree_attention import attach_tree_layout

    tree_specs = [
        spec
        for req in batch.reqs
        if isinstance((spec := request_spec(req)), dict) and "specopd_tree" in spec
    ]
    previous_positions = result.positions
    try:
        result = attach_tree_layout(result, batch)
        if getattr(result, "_specopd_tree_mask", None) is not None:
            from sglang.srt.model_executor.runner import EagerRunner

            graph_runner = getattr(model_runner, "prefill_cuda_graph_runner", None)
            if graph_runner is not None and not isinstance(graph_runner, EagerRunner):
                raise RuntimeError(
                    "experimental SpecOPD tree scoring requires disabled prefill graphs"
                )
    except (ValueError, TypeError, RuntimeError) as exc:
        if not tree_specs:
            raise
        # Invalid tree requests fail through the existing capture response path,
        # rather than taking down the shared scheduler or returning causal rows.
        for spec in tree_specs:
            spec["_parse_error"] = f"invalid SpecOPD tree: {exc}"
        result.positions = previous_positions
        for name in (
            "_specopd_tree_mask",
            "_specopd_tree_digests",
            "_specopd_tree_state",
        ):
            if hasattr(result, name):
                delattr(result, name)
    return result


def _tree_attention_plan(original, backend, forward_batch, *args, **kwargs):
    from specforge_sglang_capture.tree_attention import plan_tree_attention

    return plan_tree_attention(original, backend, forward_batch, *args, **kwargs)


def _tree_eager_batch(result, runner, forward_batch, *args, **kwargs):
    from specforge_sglang_capture.tree_attention import carry_tree_state

    return carry_tree_state(result, forward_batch)


def _capture_internal_state(result, scheduler, *args, **kwargs):
    """Advertise the plugin, and the writer's cleanup endpoint, through
    SGLang's /server_info (``server_capture: auto`` detects the former)."""
    runtime = getattr(scheduler, "_specforge_capture_runtime", None)
    if runtime is not None:
        result.internal_state["spec_capture_backend"] = "plugin"
        result.internal_state["spec_capture_method"] = runtime.capture_method
        result.internal_state["spec_capture_aux_layer_ids"] = runtime.sink.aux_layer_ids
        if os.environ.get(TREE_EXPERIMENT_ENV) == "1":
            result.internal_state["specopd_tree_backend"] = (
                "flashinfer_paged_experimental_v1"
            )
            result.internal_state["specopd_tree_head_shards"] = runtime.tree_head_shards
        result.internal_state["spec_capture_expand_mask"] = True
        if runtime.prefix_capacity_tokens:
            result.internal_state["spec_capture_prefix_page_size"] = (
                runtime.prefix_cache.page_size
            )
            result.internal_state["spec_capture_prefix_capacity_tokens"] = (
                runtime.prefix_capacity_tokens
            )
        if runtime.sink.aux_hidden_source is not None:
            result.internal_state["spec_capture_aux_hidden_source"] = (
                runtime.sink.aux_hidden_source
            )
        if runtime.mtp_hidden_enabled:
            result.internal_state["spec_capture_mtp_hidden"] = True
        if runtime.is_writer:
            control = runtime.sink.control_endpoint()
            if control is not None:
                result.internal_state["spec_capture_control"] = control
    return result
