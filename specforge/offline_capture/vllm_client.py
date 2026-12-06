"""Offline preparation from a vLLM server with hidden-state extraction.

vLLM can save a target model's intermediate hidden states with its
``extract_hidden_states`` speculative method and ``ExampleHiddenStatesConnector``
(see vLLM's ``docs/features/speculative_decoding/extract_hidden_states.md``).
Each completion request then writes one safetensors file holding
``hidden_states`` ``[num_tokens, num_layers, hidden_size]`` and ``token_ids``,
and returns its path in ``kv_transfer_params["hidden_states_path"]``.

This client sends one ``max_tokens=1`` completion per sample, reads the file
from the shared storage path, and yields the same ``aux_hidden_states`` source
as :class:`~specforge.offline_capture.OfflineCaptureClient`, so
``scripts/prepare_hidden_states.py`` persists identical offline records.

Layer ids: SpecForge's ``target_layer_ids`` name the output of target layer
``k`` (SGLang captures before layer ``k + 1``). vLLM's
``eagle_aux_hidden_state_layer_ids`` name the residual stream before layer
``i``, so the server is launched with ``k + 1`` (:func:`vllm_aux_layer_ids`).

vLLM saves pre-norm states only, so algorithms that also persist the post-norm
final hidden state (EAGLE3, DSpark) are not supported here.
"""

from __future__ import annotations

import fcntl
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

__all__ = [
    "VllmOfflineCaptureClient",
    "vllm_aux_layer_ids",
    "vllm_server_args",
]


def vllm_aux_layer_ids(capture_layers):
    """vLLM aux layer ids for SpecForge capture layers (output of layer k)."""
    layers = [int(layer) for layer in capture_layers]
    if not layers or any(layer < 0 for layer in layers):
        raise ValueError(f"capture layers must be non-negative, got {layers}")
    return [layer + 1 for layer in layers]


def vllm_server_args(capture_layers, shared_storage_path, served_model_name=None):
    """``vllm serve`` arguments that capture ``capture_layers``.

    vLLM may report a resolved local path instead of a hub id in
    ``/v1/models``; ``served_model_name`` keeps the name the client checks.
    """
    speculative = {
        "method": "extract_hidden_states",
        "num_speculative_tokens": 1,
        "draft_model_config": {
            "hf_config": {
                "eagle_aux_hidden_state_layer_ids": vllm_aux_layer_ids(capture_layers)
            }
        },
    }
    transfer = {
        "kv_connector": "ExampleHiddenStatesConnector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {"shared_storage_path": shared_storage_path},
    }
    served = (
        [] if served_model_name is None else ["--served-model-name", served_model_name]
    )
    return served + [
        "--speculative-config",
        json.dumps(speculative),
        "--kv-transfer-config",
        json.dumps(transfer),
    ]


def _get_models(url, timeout):
    import requests

    response = requests.get(f"{url}/v1/models", timeout=timeout)
    response.raise_for_status()
    return response.json()


def _post(url, body, timeout):
    import requests

    response = requests.post(f"{url}/v1/completions", json=body, timeout=timeout)
    response.raise_for_status()
    return response.json()


def _load(path):
    """Read a connector file, waiting on its lock while the server writes it.

    The connector creates the lock before returning the path, unless the
    server disabled ``use_synchronization_lock``, which this client needs.
    """
    from safetensors.torch import load_file

    with open(path + ".lock") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        return load_file(path, device="cpu")


def _remove(path):
    for name in (path, path + ".lock"):
        try:
            os.remove(name)
        except FileNotFoundError:
            pass


class VllmOfflineCaptureClient:
    """Capture DFlash-style auxiliary features from vLLM servers.

    The client must see the server's ``shared_storage_path`` (same host, or a
    shared filesystem): it reads and then deletes each returned file.
    """

    def __init__(
        self,
        server_urls,
        *,
        target_model_path,
        capture_layers,
        layout,
        target_hidden_size,
        mtp_hidden_size=None,
        timeout_s=300.0,
        max_concurrency=64,
        models_fn=None,
        post_fn=None,
        load_fn=None,
        remove_fn=None,
    ):
        self.urls = tuple(url.rstrip("/") for url in server_urls)
        if not self.urls or any(not url for url in self.urls):
            raise ValueError("offline capture requires at least one server URL")
        if timeout_s <= 0:
            raise ValueError("capture timeout must be positive")
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be positive")
        unsupported = [
            name
            for name, value in (
                ("last_hidden_feature", layout.last_hidden_feature),
                ("mtp_hidden_feature", layout.mtp_hidden_feature),
            )
            if value is not None
        ]
        if unsupported or mtp_hidden_size is not None:
            raise ValueError(
                f"the vLLM capture backend only provides auxiliary hidden states; "
                f"capture method {layout.capture_method!r} also needs "
                f"{unsupported or ['mtp_hidden_feature']}. Use the SGLang capture "
                "plugin for this algorithm."
            )
        if layout.aux_feature is None:
            raise ValueError("the vLLM capture backend needs an aux_feature layout")
        self.layout = layout
        self.layers = tuple(int(layer) for layer in capture_layers)
        self.hidden_size = int(target_hidden_size)
        self.timeout_s = timeout_s
        self._post = post_fn or _post
        self._load = load_fn or _load
        self._remove = remove_fn or _remove
        models_fn = models_fn or _get_models
        self.model_names = []
        for url in self.urls:
            models = models_fn(url, timeout_s).get("data") or []
            match = [
                m for m in models if target_model_path in (m.get("root"), m.get("id"))
            ]
            if not match:
                served = [(m.get("id"), m.get("root")) for m in models]
                raise ValueError(
                    f"{url}: serves {served}, expected {target_model_path!r}; "
                    f"launch vLLM with --served-model-name {target_model_path}"
                )
            self.model_names.append(match[0]["id"])
        self._executor = ThreadPoolExecutor(
            max_workers=max_concurrency, thread_name_prefix="vllm-capture"
        )
        self._next_server = 0
        self._closed = False

    def _capture_one(self, server, ids):
        url, model = self.urls[server], self.model_names[server]
        body = {
            "model": model,
            "prompt": list(ids),
            "max_tokens": 1,
            "temperature": 0.0,
        }
        response = self._post(url, body, self.timeout_s)
        path = (response.get("kv_transfer_params") or {}).get("hidden_states_path")
        if not path:
            raise RuntimeError(
                f"{url}: response has no kv_transfer_params.hidden_states_path; "
                "launch vLLM with the extract_hidden_states speculative method and "
                "ExampleHiddenStatesConnector (see vllm_server_args)"
            )
        return path

    def _features(self, url, path, ids):
        data = self._load(path)
        token_ids = data["token_ids"].reshape(-1).tolist()
        if token_ids != list(ids):
            raise RuntimeError(
                f"{url}: {path} holds {len(token_ids)} tokens that differ from "
                f"the {len(ids)} requested"
            )
        hidden = data["hidden_states"]
        expected = (len(ids), len(self.layers), self.hidden_size)
        if tuple(hidden.shape) != expected:
            raise RuntimeError(
                f"{url}: hidden_states shape {tuple(hidden.shape)}, expected "
                f"{expected}; launch vLLM with eagle_aux_hidden_state_layer_ids="
                f"{vllm_aux_layer_ids(self.layers)}"
            )
        # [T, layers, H] -> [1, T, layers * H], layers in capture order.
        return {"aux_hidden_states": hidden.reshape(1, len(ids), -1).contiguous()}

    @contextmanager
    def capture_rows(self, input_ids, *, sample_ids):
        """Yield one feature dict per row; files are deleted after reading."""
        if self._closed:
            raise RuntimeError("offline capture client is closed")
        if len(input_ids) != len(sample_ids) or len(set(sample_ids)) != len(sample_ids):
            raise ValueError("capture rows require distinct, aligned sample IDs")
        if not input_ids:
            yield []
            return
        if any(not row for row in input_ids):
            raise ValueError("capture rows must contain at least one token")
        server = self._next_server % len(self.urls)
        self._next_server += 1
        futures = [
            self._executor.submit(self._capture_one, server, ids) for ids in input_ids
        ]
        paths, errors = [], []
        for future in futures:
            try:
                paths.append(future.result())
            except Exception as exc:  # collect all, then clean up what exists
                paths.append(None)
                errors.append(exc)
        try:
            if errors:
                raise RuntimeError(
                    f"vLLM capture failed for {len(errors)} of {len(input_ids)} "
                    f"rows: {errors[0]!r}"
                ) from errors[0]
            rows = [
                self._features(self.urls[server], path, ids)
                for path, ids in zip(paths, input_ids)
            ]
            yield rows
        finally:
            for path in paths:
                if path is not None:
                    self._remove(path)

    def close(self):
        if not self._closed:
            self._executor.shutdown(wait=True)
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
