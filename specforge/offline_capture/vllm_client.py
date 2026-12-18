"""Offline preparation from a vLLM server with hidden-state extraction.

vLLM can save a target model's intermediate hidden states with its
``extract_hidden_states`` speculative method and ``ExampleHiddenStatesConnector``
(see vLLM's ``docs/features/speculative_decoding/extract_hidden_states.md``).
Each completion request writes one safetensors file holding ``hidden_states``
``[num_tokens, num_layers, hidden_size]`` and ``token_ids``, and returns its
path in ``kv_transfer_params["hidden_states_path"]``.

This client sends one ``max_tokens=1`` completion per sample, reads the file
from the shared storage path, and yields the same ``aux_hidden_states`` source
as :class:`~specforge.offline_capture.OfflineCaptureClient`, so
``scripts/prepare_hidden_states.py`` persists identical offline records.

Layer ids: SpecForge's ``target_layer_ids`` name the output of target layer
``k`` (SGLang captures before layer ``k + 1``). vLLM's
``eagle_aux_hidden_state_layer_ids`` name the residual stream before layer
``i``, so the server is launched with ``k + 1`` (:func:`vllm_aux_layer_ids`).

Supported scenarios: offline preparation of pure pre-norm auxiliary-feature
drafts (standard DFlash, DFlash2, Domino, and DSpine with
``hidden_source=None`` and without MTP conditioning or last-hidden losses).
Algorithms requiring post-norm final hidden states (EAGLE3, EAGLE4, P-EAGLE,
DSpark, or KL loss), native MTP states (MTP, DMTP), or hyper-connection
``hidden_source`` taps require the SGLang capture plugin.
"""

from __future__ import annotations

import fcntl
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

__all__ = [
    "VllmOfflineCaptureClient",
    "validate_vllm_capture_support",
    "vllm_aux_layer_ids",
    "vllm_server_args",
]


def vllm_aux_layer_ids(capture_layers):
    """vLLM aux layer ids for SpecForge capture layers (output of layer k)."""
    layers = [int(layer) for layer in capture_layers]
    if not layers or any(layer < 0 for layer in layers):
        raise ValueError(f"capture layers must be non-negative, got {layers}")
    if any(a >= b for a, b in zip(layers, layers[1:])):
        raise ValueError(f"capture layers must be strictly increasing, got {layers}")
    return [layer + 1 for layer in layers]


def validate_vllm_capture_support(
    layout,
    *,
    capture_layers,
    mtp_hidden_size=None,
    target_hidden_source=None,
):
    """Validate that an offline capture plan is supported by the vLLM backend."""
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
            "the vLLM capture backend only provides auxiliary hidden states, "
            f"while capture method {layout.capture_method!r} also needs "
            f"{unsupported or ['mtp_hidden_feature']}. Use the SGLang capture "
            "plugin for this algorithm."
        )
    if target_hidden_source is not None:
        raise ValueError(
            "the vLLM capture backend only captures standard pre-layer "
            "residual states (hidden_source=None), got "
            f"target_hidden_source={target_hidden_source!r}. Use the SGLang "
            "capture plugin for hyper-connection hidden sources."
        )
    if layout.aux_feature is None:
        raise ValueError("the vLLM capture backend needs an aux_feature layout")
    vllm_aux_layer_ids(capture_layers)
    return tuple(int(layer) for layer in capture_layers)


def vllm_server_args(capture_layers, shared_storage_path, served_model_name=None):
    """``vllm serve`` arguments that capture ``capture_layers``.

    vLLM may report a resolved local path instead of a hub id in
    ``/v1/models``. ``served_model_name`` keeps the name the client checks.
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


class _SessionPost:
    """One keep-alive ``requests.Session`` per worker thread."""

    def __init__(self) -> None:
        self._local = threading.local()
        self._sessions: list = []
        self._lock = threading.Lock()

    def __call__(self, url, body, timeout):
        if "session" not in self._local.__dict__:
            import requests

            session = requests.Session()
            self._local.session = session
            with self._lock:
                self._sessions.append(session)
        response = self._local.session.post(
            f"{url}/v1/completions", json=body, timeout=timeout
        )
        response.raise_for_status()
        return response.json()

    def close(self) -> None:
        with self._lock:
            sessions, self._sessions = self._sessions, []
        for session in sessions:
            session.close()


def _load(path):
    """Read a connector file, waiting on its lock while the server writes it.

    The connector creates the lock before returning the path, unless the
    server disabled ``use_synchronization_lock``, which this client needs.
    """
    from safetensors.torch import load_file

    lock_path = path + ".lock"
    try:
        with open(lock_path) as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            return load_file(path, device="cpu")
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"cannot open {exc.filename or lock_path!r} returned by vLLM. "
            "Ensure the client shares the server's shared_storage_path mount "
            "and keep ExampleHiddenStatesConnector's default "
            "use_synchronization_lock=True."
        ) from exc


def _remove(path):
    """Delete a connector file and its lock after waiting for any active writer."""
    lock_path = path + ".lock"
    try:
        with open(lock_path) as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            try:
                os.remove(lock_path)
            except FileNotFoundError:
                pass
            return
    except FileNotFoundError:
        pass
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


class VllmOfflineCaptureClient:
    """Capture DFlash-style auxiliary features from external ``vllm serve`` servers.

    The client must see the server's ``shared_storage_path`` (same host, or a
    shared filesystem). Each returned file is read and then deleted.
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
        target_hidden_source=None,
        max_input_length=None,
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
        if int(target_hidden_size) <= 0:
            raise ValueError("target_hidden_size must be positive")
        if max_input_length is not None and int(max_input_length) <= 0:
            raise ValueError("max_input_length must be positive")
        self.max_input_length = (
            None if max_input_length is None else int(max_input_length)
        )
        self.layers = validate_vllm_capture_support(
            layout,
            capture_layers=capture_layers,
            mtp_hidden_size=mtp_hidden_size,
            target_hidden_source=target_hidden_source,
        )
        self.layout = layout
        self.hidden_size = int(target_hidden_size)
        self.timeout_s = timeout_s
        if post_fn is None:
            self._session_post = _SessionPost()
            self._post = self._session_post
        else:
            self._session_post = None
            self._post = post_fn
        self._load = load_fn or _load
        self._remove = remove_fn or _remove
        models_fn = models_fn or _get_models
        self.model_names = []
        self.max_model_lens = []
        for url in self.urls:
            models = models_fn(url, timeout_s).get("data") or []
            match = [
                m for m in models if target_model_path in (m.get("root"), m.get("id"))
            ]
            if not match:
                served = [(m.get("id"), m.get("root")) for m in models]
                raise ValueError(
                    f"{url}: serves {served}, expected {target_model_path!r}. "
                    f"Launch vLLM with --served-model-name {target_model_path}"
                )
            card = match[0]
            raw_max_len = card.get("max_model_len")
            server_max_len = None if raw_max_len is None else int(raw_max_len)
            if (
                self.max_input_length is not None
                and server_max_len is not None
                and server_max_len <= self.max_input_length
            ):
                raise ValueError(
                    f"{url}: max_model_len={server_max_len} cannot fit "
                    f"max_length={self.max_input_length} with max_tokens=1. "
                    "Launch vLLM with --max-model-len at least "
                    f"{self.max_input_length + 2}."
                )
            self.model_names.append(card["id"])
            self.max_model_lens.append(server_max_len)
        self._executor = ThreadPoolExecutor(
            max_workers=max_concurrency, thread_name_prefix="vllm-capture"
        )
        self._next_server = 0
        self._closed = False

    def _capture_one(self, server, ids):
        url, model = self.urls[server], self.model_names[server]
        limit = self.max_model_lens[server]
        if limit is not None and len(ids) >= limit:
            raise ValueError(
                f"{url}: prompt length {len(ids)} requires max_model_len > "
                f"{len(ids)} for max_tokens=1, got max_model_len={limit}"
            )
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
                f"{url}: response has no kv_transfer_params.hidden_states_path. "
                "Launch vLLM with the extract_hidden_states speculative method and "
                "ExampleHiddenStatesConnector (see vllm_server_args)."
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
                f"{expected}. Launch vLLM with eagle_aux_hidden_state_layer_ids="
                f"{vllm_aux_layer_ids(self.layers)}"
            )
        # [T, layers, H] -> [1, T, layers * H], layers in capture order.
        return {"aux_hidden_states": hidden.reshape(1, len(ids), -1).contiguous()}

    @contextmanager
    def capture_rows(self, input_ids, *, sample_ids):
        """Yield one feature dict per row and remove temporary files afterwards."""
        if self._closed:
            raise RuntimeError("offline capture client is closed")
        if len(input_ids) != len(sample_ids) or len(set(sample_ids)) != len(sample_ids):
            raise ValueError("capture rows require distinct, aligned sample IDs")
        if not input_ids:
            yield []
            return
        if any(not row for row in input_ids):
            raise ValueError("capture rows must contain at least one token")
        base = self._next_server
        servers = [(base + idx) % len(self.urls) for idx in range(len(input_ids))]
        self._next_server = (base + len(input_ids)) % len(self.urls)
        futures = []
        try:
            for server, ids in zip(servers, input_ids):
                futures.append(self._executor.submit(self._capture_one, server, ids))
            paths, errors = [], []
            for future in futures:
                try:
                    paths.append(future.result())
                except Exception as exc:  # collect all, then clean up what exists
                    paths.append(None)
                    errors.append(exc)
            if errors:
                raise RuntimeError(
                    f"vLLM capture failed for {len(errors)} of {len(input_ids)} "
                    f"rows: {errors[0]!r}"
                ) from errors[0]
            rows = [
                self._features(self.urls[server], path, ids)
                for server, path, ids in zip(servers, paths, input_ids)
            ]
            yield rows
        finally:
            for future in futures:
                future.cancel()
            active = [f for f in futures if not f.cancelled()]
            for future in sorted(active, key=lambda f: not f.done()):
                if future.exception() is not None:
                    continue
                path = future.result()
                if path is not None:
                    self._remove(path)

    def close(self):
        if not self._closed:
            self._executor.shutdown(wait=True)
            if self._session_post is not None:
                self._session_post.close()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
