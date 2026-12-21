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
    install(scheduler)
    return result


def _capture_internal_state(result, scheduler, *args, **kwargs):
    """Advertise the plugin, and the writer's cleanup endpoint, through
    SGLang's /server_info (``server_capture: auto`` detects the former)."""
    runtime = getattr(scheduler, "_specforge_capture_runtime", None)
    if runtime is not None:
        result.internal_state["spec_capture_backend"] = "plugin"
        result.internal_state["spec_capture_method"] = runtime.capture_method
        result.internal_state["spec_capture_aux_layer_ids"] = runtime.sink.aux_layer_ids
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
