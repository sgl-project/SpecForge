# coding=utf-8
"""Server-capture gate: a LIVE SGLang plugin server writes features into a
LIVE Mooncake store; the data plane consumes them zero-copy and trains.

What is pinned here:
- the whole zero-copy transport end-to-end: ``/generate`` with ``spec_capture``
  -> engine-side sink put (SpecForge key layout) -> ``SampleRef`` from
  ``meta_info`` only -> ``MooncakeFeatureStore.get`` reads the server-written
  bytes -> one real eagle3 train step (``target_repr="hidden_state"``, the
  frozen target ``lm_head`` loaded via ``TargetWeights`` recomputes logits);
- extraction correctness: the server-captured aux hidden states match an
  independent HF ``output_hidden_states=True`` forward at the configured
  layers, and ``lm_head(last_hidden)`` matches the HF logits (norm-placement
  agnostic), within the documented bf16 tolerance;
- strategy-agnosticism: the same server serves eagle3 (aux + last_hidden) and
  dflash (aux + last_hidden, or aux only with
  a loss that does not require teacher logits) requests, named per strategy by
  the client schema; an unrequested artifact is never written.
- cache isolation: radix cache stays enabled and sequential identical prompts
  still capture every token because each request attempt has a fresh
  ``extra_key`` namespace.

The PR workflow runs this gate explicitly on its GPU runner. Local runs need a
GPU, the ``mooncake`` package, a reachable/spawnable ``mooncake_master``, and a
capture-capable SGLang with the SpecForge plugin and its required extension APIs.
A separate server interpreter can be set with
``SPECFORGE_CAPTURE_GATE_SERVER_PYTHON`` and ``SPECFORGE_SERVER_CAPTURE=plugin``.
"""

import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

import torch

from tests.utils import terminate_process_trees

CUDA = torch.cuda.is_available()
ENABLED = os.environ.get("SPECFORGE_RUN_SERVER_CAPTURE_TESTS") == "1"
PORT = int(os.environ.get("SPECFORGE_CAPTURE_GATE_PORT", "30989"))
AUX_LAYER_IDS = [1, 3, 4]
H, TOL = 64, 2e-2  # fixture hidden size; documented bf16 tolerance
CHUNKED_PREFILL_SIZE = 16  # the chunked-prefill server splits prompts at this size


def _capture_schema(algorithm: str, *, teacher_metrics: bool = True):
    from specforge.algorithms.common.providers import resolve_server_capture_layout
    from specforge.inference.adapters.server_capture import ServerCaptureSchema
    from tests.test_algorithms.fixtures import builtin_algorithm_registry

    registration = builtin_algorithm_registry(teacher_metrics=teacher_metrics).resolve(
        algorithm
    )
    layout = resolve_server_capture_layout(registration, None, modality="text")
    return ServerCaptureSchema(
        aux_feature=layout.aux_feature,
        last_hidden_feature=layout.last_hidden_feature,
        passthrough=layout.passthrough,
        attention_mask_feature=layout.attention_mask_feature,
    )


def _capture_plugin() -> bool:
    return all(
        importlib.util.find_spec(name) is not None
        for name in (
            "specforge_sglang_capture",
            "sglang.srt.model_executor.forward_observer",
        )
    )


def _server_capture_backend():
    requested = os.environ.get("SPECFORGE_SERVER_CAPTURE")
    if requested:
        if requested != "plugin":
            raise ValueError("SPECFORGE_SERVER_CAPTURE must be plugin")
        return requested
    if os.environ.get("SPECFORGE_CAPTURE_GATE_SERVER_PYTHON"):
        raise ValueError(
            "Set SPECFORGE_SERVER_CAPTURE=plugin when using "
            "SPECFORGE_CAPTURE_GATE_SERVER_PYTHON"
        )
    if _capture_plugin():
        return "plugin"
    return None


SERVER_CAPTURE = _server_capture_backend()


def _capture_server_flags():
    layer_ids = [str(i) for i in AUX_LAYER_IDS]
    return [
        "--speculative-algorithm",
        "EAGLE3",
        "--enable-return-aux-hidden-states",
        "--return-aux-hidden-state-layer-ids",
        *layer_ids,
        "--return-hidden-states-mode",
        "full",
    ]


def _mooncake_available() -> bool:
    return importlib.util.find_spec("mooncake.store") is not None


def _log_tail(path, lines=80):
    """Last lines of a subprocess log, so CI shows why the process died."""
    try:
        with open(path, errors="replace") as f:
            return "".join(f.readlines()[-lines:])
    except OSError as exc:
        return f"<could not read {path}: {exc}>"


@unittest.skipUnless(
    CUDA and ENABLED,
    "server-capture gate: set SPECFORGE_RUN_SERVER_CAPTURE_TESTS=1 (GPU)",
)
class TestServerCaptureGate(unittest.TestCase):
    server = None
    master = None
    workdir = None
    target_dir = None

    @classmethod
    def setUpClass(cls):
        if SERVER_CAPTURE is None:
            raise unittest.SkipTest(
                "installed sglang has no spec capture — install the "
                "specforge-sglang-capture plugin on an SGLang build with "
                "forward observers"
            )
        if not _mooncake_available():
            raise unittest.SkipTest("mooncake package not installed")

        from transformers import LlamaConfig, LlamaForCausalLM

        cls.workdir = os.environ.get("SPECFORGE_CAPTURE_GATE_WORKDIR")
        if cls.workdir:
            os.makedirs(cls.workdir, exist_ok=True)
            if os.path.exists(os.path.join(cls.workdir, "target")):
                raise RuntimeError(
                    f"capture gate target already exists in {cls.workdir}"
                )
        else:
            cls.workdir = tempfile.mkdtemp(prefix="spec_capture_gate_")
            cls.addClassCleanup(shutil.rmtree, cls.workdir, True)
        # Class cleanups still run when setUpClass raises. Register process
        # cleanup last so it runs before the temporary log directory is removed.
        cls.addClassCleanup(cls._cleanup_processes)
        cfg = LlamaConfig(
            hidden_size=H,
            intermediate_size=128,
            num_hidden_layers=8,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=256,
            max_position_embeddings=512,
            rms_norm_eps=1e-5,
            tie_word_embeddings=False,
        )
        torch.manual_seed(1234)
        model = LlamaForCausalLM(cfg).to(torch.bfloat16)
        cls.target_dir = os.path.join(cls.workdir, "target")
        model.save_pretrained(cls.target_dir)

        cls._ensure_mooncake_master()

        cls.server = cls._spawn_server(PORT, -1, "server.log")
        cls._wait_healthy(cls.server, PORT, "server.log")

    @classmethod
    def _spawn_server(
        cls,
        port,
        chunked_prefill_size,
        log_name,
        *,
        mem_fraction_static=0.2,
        extra_args=(),
        extra_env=None,
    ):
        env = dict(
            os.environ,
            FLASHINFER_DISABLE_VERSION_CHECK="1",
            MOONCAKE_LOCAL_HOSTNAME=os.environ.get(
                "MOONCAKE_LOCAL_HOSTNAME", "127.0.0.1"
            ),
        )
        if extra_env:
            env.update(extra_env)
        if SERVER_CAPTURE == "plugin":
            env["SPECFORGE_SPEC_CAPTURE"] = "1"
        server_python = os.environ.get("SPECFORGE_CAPTURE_GATE_SERVER_PYTHON")
        if server_python:
            server_bin = os.path.dirname(
                os.path.abspath(shutil.which(server_python) or server_python)
            )
            env["PATH"] = server_bin + os.pathsep + env.get("PATH", "")
            env.pop("PYTHONPATH", None)
            env.pop("VIRTUAL_ENV", None)
        return subprocess.Popen(
            [
                server_python or sys.executable,
                "-m",
                "sglang.launch_server",
                "--model-path",
                cls.target_dir,
                "--skip-tokenizer-init",
                "--attention-backend",
                "triton",
                "--mem-fraction-static",
                str(mem_fraction_static),
                "--max-total-tokens",
                "4096",
                (
                    "--cuda-graph-max-bs-decode"
                    if SERVER_CAPTURE == "plugin"
                    else "--cuda-graph-max-bs"
                ),
                "4",
                "--chunked-prefill-size",
                str(chunked_prefill_size),
                "--tp-size",
                os.environ.get("SPECFORGE_CAPTURE_GATE_TP_SIZE", "1"),
                *_capture_server_flags(),
                *extra_args,
                "--port",
                str(port),
            ],
            stdout=open(os.path.join(cls.workdir, log_name), "w"),
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )

    @classmethod
    def _wait_healthy(cls, server, port, log_name):
        import requests

        deadline = time.time() + 300
        while time.time() < deadline:
            try:
                if requests.get(f"http://localhost:{port}/health", timeout=5).ok:
                    return
            except requests.RequestException:
                pass
            if server.poll() is not None:
                break
            time.sleep(5)
        raise RuntimeError(
            "sglang server did not become healthy "
            f"(exit code {server.poll()}); tail of {cls.workdir}/{log_name}:\n"
            + _log_tail(os.path.join(cls.workdir, log_name))
        )

    @classmethod
    def _ensure_mooncake_master(cls):
        """Use an externally provided master, else spawn one locally."""
        if os.environ.get("MOONCAKE_MASTER_SERVER_ADDR"):
            return
        binary = shutil.which("mooncake_master")
        if binary is None:
            raise unittest.SkipTest(
                "no MOONCAKE_MASTER_SERVER_ADDR in env and no mooncake_master "
                "binary on PATH"
            )
        cls.master = subprocess.Popen(
            [binary, "--enable-http-metadata-server=true"],
            stdout=open(os.path.join(cls.workdir, "mooncake_master.log"), "w"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        time.sleep(3)
        if cls.master.poll() is not None:
            raise unittest.SkipTest(
                f"mooncake_master exited at startup; see "
                f"{cls.workdir}/mooncake_master.log"
            )
        os.environ.setdefault("MOONCAKE_MASTER_SERVER_ADDR", "127.0.0.1:50051")
        os.environ.setdefault(
            "MOONCAKE_METADATA_SERVER", "http://127.0.0.1:8080/metadata"
        )
        os.environ.setdefault("MOONCAKE_LOCAL_HOSTNAME", "127.0.0.1")
        os.environ.setdefault("MOONCAKE_PROTOCOL", "tcp")

    @classmethod
    def _cleanup_processes(cls):
        terminate_process_trees(cls.server, cls.master, grace_s=30)

    # -- helpers ---------------------------------------------------------------
    def _store(self, store_id):
        from specforge.runtime.data_plane.mooncake_store import MooncakeFeatureStore

        return MooncakeFeatureStore(
            store_id=store_id,
            setup_kwargs={
                "local_hostname": os.environ["MOONCAKE_LOCAL_HOSTNAME"],
                "metadata_server": os.environ["MOONCAKE_METADATA_SERVER"],
                "global_segment_size": 1 << 28,
                "local_buffer_size": 1 << 28,
                "protocol": os.environ.get("MOONCAKE_PROTOCOL", "tcp"),
                "rdma_devices": "",
                "master_server_addr": os.environ["MOONCAKE_MASTER_SERVER_ADDR"],
            },
        )

    def _tasks(self, rows):
        from specforge.runtime.contracts import PromptTask

        return [
            PromptTask(
                task_id=f"t{i}",
                run_id="gate0",
                source_id="gate",
                payload={
                    "input_ids": list(r),
                    "loss_mask": [0] + [1] * (len(r) - 2) + [0],
                },
                max_length=len(r),
            )
            for i, r in enumerate(rows)
        ]

    def _hf_reference(self, rows):
        """Independent HF forward: per-row aux cat + full logits."""
        from transformers import AutoModelForCausalLM

        model = (
            AutoModelForCausalLM.from_pretrained(
                self.target_dir, torch_dtype=torch.bfloat16
            )
            .cuda()
            .eval()
        )
        aux, logits = [], []
        with torch.no_grad():
            for r in rows:
                ids = torch.tensor([r], dtype=torch.long, device="cuda")
                out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
                # hidden_states[0]=embeddings; [k]=output of layer k-1, so
                # "capture layer id L" (sglang convention) == hidden_states[L+1]
                aux.append(
                    torch.cat(
                        [out.hidden_states[i + 1] for i in AUX_LAYER_IDS], dim=-1
                    ).cpu()
                )
                logits.append(out.logits.cpu())
        del model
        torch.cuda.empty_cache()
        return aux, logits

    # -- tests -------------------------------------------------------------------
    def test_offline_plugin_to_files_matches_reference_and_resumes(self):
        from pathlib import Path

        from scripts.prepare_hidden_states import HiddenStatesGenerator
        from specforge.offline_capture import OfflineCaptureClient
        from tests.test_algorithms.fixtures import builtin_algorithm_registry

        layout = (
            builtin_algorithm_registry()
            .resolve("eagle3")
            .providers.offline_for("text")
            .capture_layout
        )
        tokens = [[5, 6, 7, 8, 9, 10], [11, 12, 13]]
        rows = [
            {
                "input_ids": row,
                "attention_mask": [1] * len(row),
                "loss_mask": [1] * len(row),
            }
            for row in tokens
        ]
        with tempfile.TemporaryDirectory(dir=self.workdir) as directory:
            with (
                OfflineCaptureClient(
                    [f"http://localhost:{PORT}"],
                    target_model_path=self.target_dir,
                    capture_layers=AUX_LAYER_IDS,
                    layout=layout,
                    target_hidden_size=H,
                ) as client,
                HiddenStatesGenerator(client, layout) as generator,
            ):
                generator.generate([rows], directory)
                files = sorted(Path(directory).rglob("*.ckpt"))
                self.assertEqual(len(files), len(rows))
                mtimes = [path.stat().st_mtime_ns for path in files]
                generator.generate([rows], directory)
                self.assertEqual(mtimes, [path.stat().st_mtime_ns for path in files])
            for row, path in zip(tokens, files):
                aux, _ = self._hf_reference([row])
                record = torch.load(path, weights_only=True)
                self.assertEqual(set(record), set(layout.output_names))
                self.assertEqual(record["input_ids"].tolist(), row)
                torch.testing.assert_close(
                    record[layout.aux_feature].float(),
                    aux[0].float(),
                    rtol=TOL,
                    atol=TOL,
                )

    def test_chunked_prefill_capture_matches_reference(self):
        """A prompt prefilled in several chunks captures the same rows as the
        HF reference: the plugin assembles every chunk before publication."""
        from specforge.offline_capture import OfflineCaptureClient
        from tests.test_algorithms.fixtures import builtin_algorithm_registry

        port = PORT + 1
        server = self._spawn_server(port, CHUNKED_PREFILL_SIZE, "server_chunked.log")
        # The server mounts a store segment that later tests may write into, so it
        # stays up until the class tears down.
        type(self).addClassCleanup(terminate_process_trees, server, grace_s=30)
        self._wait_healthy(server, port, "server_chunked.log")
        layout = (
            builtin_algorithm_registry()
            .resolve("eagle3")
            .providers.offline_for("text")
            .capture_layout
        )
        # Four prefill chunks, the last one partial.
        row = [(7 * i + 3) % 256 for i in range(3 * CHUNKED_PREFILL_SIZE + 5)]
        log_path = os.path.join(self.workdir, "server_chunked.log")
        log_start = os.path.getsize(log_path)
        with OfflineCaptureClient(
            [f"http://localhost:{port}"],
            target_model_path=self.target_dir,
            capture_layers=AUX_LAYER_IDS,
            layout=layout,
            target_hidden_size=H,
        ) as client:
            with client.capture_rows([row], sample_ids=["chunked"]) as rows:
                aux = rows[0]["aux_hidden_states"].float().reshape(len(row), -1)
                last_hidden = rows[0]["last_hidden_states"].clone()
        # The scheduler logs one line per prefill batch; this row is the only
        # request since the server became healthy.
        with open(log_path, errors="replace") as f:
            f.seek(log_start)
            chunks = [
                int(n)
                for n in re.findall(
                    r"Prefill batch[^,]*, .*?#new-token: (\d+)", f.read()
                )
            ]
        self.assertEqual(
            chunks,
            [CHUNKED_PREFILL_SIZE] * 3 + [5],
            f"expected four prefill chunks; tail of {log_path}:\n"
            + _log_tail(log_path),
        )
        aux_ref, logits_ref = self._hf_reference([row])
        torch.testing.assert_close(
            aux, aux_ref[0].float().reshape(len(row), -1), rtol=TOL, atol=TOL
        )
        from tests.test_runtime import _fixtures as fx

        head = fx.load_target_head(self.target_dir)
        with torch.no_grad():
            recomputed = head(last_hidden.cuda()).cpu().float()
        torch.testing.assert_close(
            recomputed.reshape(len(row), -1),
            logits_ref[0].float().reshape(len(row), -1),
            rtol=TOL,
            atol=TOL,
        )

    def test_eagle3_zero_copy_end_to_end(self):
        from specforge.inference.adapters.server_capture import (
            SGLangServerCaptureAdapter,
        )
        from specforge.inference.capture import CaptureConfig
        from specforge.runtime.contracts import SampleRef

        rows = [[5, 6, 7, 8, 9, 10], [5, 6, 7, 8, 9, 10]]
        store = self._store("gate-eagle3")
        adapter = SGLangServerCaptureAdapter(
            f"http://localhost:{PORT}",
            store,
            run_id="gate0",
            algorithm="eagle3",
            schema=_capture_schema("eagle3"),
            server_capture=SERVER_CAPTURE,
        )
        contract = CaptureConfig.from_strategy(
            required_features={
                "input_ids",
                "loss_mask",
                "hidden_states",
                "target_last_hidden_states",
            },
            aux_hidden_state_layer_ids=tuple(AUX_LAYER_IDS),
            target_repr="hidden_state",
            target_hidden_size=H,
        )
        # Submit sequentially so the second identical prompt would hit the
        # first request's radix entry if the adapter did not isolate attempts.
        refs = []
        for task in self._tasks(rows):
            refs.extend(adapter.produce_refs([task], capture=contract))
        for ref in refs:
            self.assertIsInstance(ref, SampleRef, f"expected a ref, got failure: {ref}")

        aux_ref, logits_ref = self._hf_reference(rows)
        from tests.test_runtime import _fixtures as fx

        head = fx.load_target_head(self.target_dir)

        fetched = []
        for i, ref in enumerate(refs):
            out, handle = store.get(ref)
            fetched.append(out)
            length = len(rows[i])
            self.assertEqual(
                out["hidden_states"].shape, (1, length, len(AUX_LAYER_IDS) * H)
            )
            self.assertEqual(out["target_last_hidden_states"].shape, (1, length, H))
            self.assertEqual(out["input_ids"].tolist(), [rows[i]])
            self.assertEqual(out["loss_mask"].shape, (1, length))
            # extraction correctness vs the independent HF forward
            torch.testing.assert_close(
                out["hidden_states"].float(),
                aux_ref[i].float(),
                rtol=TOL,
                atol=TOL,
            )
            with torch.no_grad():
                recomputed = head(out["target_last_hidden_states"].cuda()).cpu().float()
            torch.testing.assert_close(
                recomputed, logits_ref[i].float(), rtol=TOL, atol=TOL
            )
            store.release(handle)

        # one real train step from the server-captured features
        self._train_step(fetched)

    def _train_step(self, fetched):
        from specforge.optimizer import BF16Optimizer
        from specforge.runtime.contracts import TrainBatch
        from specforge.training.backend import FSDPTrainingBackend, ParallelConfig
        from tests.test_runtime import _fixtures as fx

        topology = fx.build_single_rank_distributed(
            port=os.environ.get("SPECFORGE_CAPTURE_GATE_TRAIN_PORT", "29576")
        )
        torch.manual_seed(0)
        config_path = fx.write_draft_config(os.path.join(self.workdir, "draft.json"))
        vocab_path = fx.write_vocab_mapping(os.path.join(self.workdir, "vm.pt"))
        model = fx.load_eagle3(config_path, self.target_dir, vocab_path, ttt=3)
        dm = model.draft_model
        backend = FSDPTrainingBackend(ParallelConfig.from_topology(topology))
        backend.prepare_model(model, wrap=False)
        backend.set_optimizer(
            BF16Optimizer(
                dm, lr=1e-3, max_grad_norm=0.5, warmup_ratio=0.0, total_steps=10
            )
        )
        runner = fx.build_runner(model, backend)
        # batch_size=1 batches (ragged lengths), one step each
        for i, out in enumerate(fetched):
            batch = TrainBatch(
                sample_ids=[f"s{i}"],
                strategy="eagle3",
                tensors={
                    "input_ids": out["input_ids"].cuda(),
                    "loss_mask": out["loss_mask"].cuda(),
                    "target_last_hidden_states": out[
                        "target_last_hidden_states"
                    ].cuda(),
                    "hidden_states": out["hidden_states"].cuda(),
                },
                metadata={"target_repr": "hidden_state", "ttt_length": 3},
            )
            metrics = fx.train_window(runner, [batch])
            self.assertTrue(torch.isfinite(torch.tensor(metrics.loss)))

    def test_dflash_capture_same_server(self):
        from specforge.inference.adapters.server_capture import (
            SGLangServerCaptureAdapter,
        )
        from specforge.inference.capture import CaptureConfig
        from specforge.runtime.contracts import SampleRef

        rows = [[3, 1, 4, 1, 5]]
        store = self._store("gate-dflash")
        adapter = SGLangServerCaptureAdapter(
            f"http://localhost:{PORT}",
            store,
            run_id="gate1",
            algorithm="dflash",
            schema=_capture_schema("dflash"),
            server_capture=SERVER_CAPTURE,
        )
        contract = CaptureConfig.from_strategy(
            required_features={"input_ids", "hidden_states", "loss_mask"},
            aux_hidden_state_layer_ids=tuple(AUX_LAYER_IDS),
            target_repr="hidden_state",
            target_hidden_size=H,
        )
        (ref,) = adapter.produce_refs(self._tasks(rows), capture=contract)
        self.assertIsInstance(ref, SampleRef, f"expected a ref, got: {ref}")
        out, handle = store.get(ref)
        self.assertEqual(
            sorted(out),
            [
                "hidden_states",
                "input_ids",
                "loss_mask",
                "target_last_hidden_states",
            ],
        )
        self.assertEqual(out["hidden_states"].shape, (1, 5, len(AUX_LAYER_IDS) * H))
        self.assertEqual(out["target_last_hidden_states"].shape, (1, 5, H))
        aux_ref, _ = self._hf_reference(rows)
        torch.testing.assert_close(
            out["hidden_states"].float(), aux_ref[0].float(), rtol=TOL, atol=TOL
        )
        store.release(handle)

    def test_dflash_capture_without_teacher_metrics_skips_last_hidden(self):
        from specforge.inference.adapters.server_capture import (
            SGLangServerCaptureAdapter,
        )
        from specforge.inference.capture import CaptureConfig
        from specforge.runtime.contracts import SampleRef

        rows = [[3, 1, 4, 1, 5], [2, 7, 1, 8, 2, 8]]
        store = self._store("gate-dflash-noteacher")
        adapter = SGLangServerCaptureAdapter(
            f"http://localhost:{PORT}",
            store,
            run_id="gate2",
            algorithm="dflash",
            schema=_capture_schema("dflash", teacher_metrics=False),
            server_capture=SERVER_CAPTURE,
        )
        contract = CaptureConfig.from_strategy(
            required_features={"input_ids", "hidden_states", "loss_mask"},
            aux_hidden_state_layer_ids=tuple(AUX_LAYER_IDS),
            target_repr="hidden_state",
            target_hidden_size=H,
        )
        refs = adapter.produce_refs(self._tasks(rows), capture=contract)
        aux_ref, _ = self._hf_reference(rows)
        for i, ref in enumerate(refs):
            self.assertIsInstance(ref, SampleRef, f"expected a ref, got: {ref}")
            self.assertEqual(
                ["hidden_states", "input_ids", "loss_mask"], sorted(ref.feature_specs)
            )
            # The sink wrote no object under the teacher feature's key.
            generation = int(ref.metadata["generation"])
            self.assertFalse(
                store._store_exists(
                    store._tkey(ref.sample_id, generation, "target_last_hidden_states")
                )
            )
            self.assertTrue(
                store._store_exists(
                    store._tkey(ref.sample_id, generation, "hidden_states")
                )
            )
            out, handle = store.get(ref)
            self.assertEqual(["hidden_states", "input_ids", "loss_mask"], sorted(out))
            torch.testing.assert_close(
                out["hidden_states"].float(), aux_ref[i].float(), rtol=TOL, atol=TOL
            )
            store.release(handle)

    def test_prefix_cache_reuse_eviction_and_flush_match_reference(self):
        """Live UnifiedRadixCache prefix reuse, hidden-budget eviction, /flush_cache
        reset, and aux-only prefix caching all match the independent HF reference."""
        import requests

        from specforge.inference.adapters.server_capture import (
            SGLangServerCaptureAdapter,
        )
        from specforge.inference.capture import CaptureConfig
        from specforge.runtime.contracts import SampleRef
        from tests.test_runtime import _fixtures as fx

        default_info = requests.get(
            f"http://localhost:{PORT}/server_info", timeout=10
        ).json()
        default_state = default_info["internal_states"][0]
        self.assertNotIn("spec_capture_prefix_page_size", default_state)
        self.assertNotIn("spec_capture_prefix_capacity_tokens", default_state)

        page_size = 16
        # Exact budget for 2 pages (32 tokens) of bf16 aux + last_hidden.
        budget_bytes = 2 * page_size * (len(AUX_LAYER_IDS) + 1) * H * 2
        port = PORT + 2
        server = self._spawn_server(
            port,
            -1,
            "server_prefix.log",
            extra_args=("--page-size", str(page_size)),
            extra_env={"SGLANG_SPEC_CAPTURE_PREFIX_CACHE_BYTES": str(budget_bytes)},
        )
        type(self).addClassCleanup(terminate_process_trees, server, grace_s=30)
        self._wait_healthy(server, port, "server_prefix.log")

        prefix_info = requests.get(
            f"http://localhost:{port}/server_info", timeout=10
        ).json()
        prefix_state = prefix_info["internal_states"][0]
        self.assertEqual(prefix_state["spec_capture_prefix_page_size"], page_size)
        self.assertEqual(
            prefix_state["spec_capture_prefix_capacity_tokens"], 2 * page_size
        )

        log_path = os.path.join(self.workdir, "server_prefix.log")

        def prefill_new_tokens(start_offset: int) -> list[int]:
            with open(log_path, errors="replace") as f:
                f.seek(start_offset)
                return [
                    int(n)
                    for n in re.findall(
                        r"Prefill batch[^,]*, .*?#new-token: (\d+)", f.read()
                    )
                ]

        from specforge.runtime.contracts import PromptTask

        def single_task(name, row):
            return [
                PromptTask(
                    task_id=name,
                    run_id="gate0",
                    source_id="gate",
                    payload={
                        "input_ids": list(row),
                        "loss_mask": [0] + [1] * (len(row) - 2) + [0],
                    },
                    max_length=len(row),
                )
            ]

        head = fx.load_target_head(self.target_dir)

        def verify_eagle3_ref(store, ref, row):
            self.assertIsInstance(ref, SampleRef, f"expected SampleRef, got: {ref}")
            out, handle = store.get(ref)
            aux_ref, logits_ref = self._hf_reference([row])
            torch.testing.assert_close(
                out["hidden_states"].float(), aux_ref[0].float(), rtol=TOL, atol=TOL
            )
            with torch.no_grad():
                recomputed = head(out["target_last_hidden_states"].cuda()).cpu().float()
            torch.testing.assert_close(
                recomputed, logits_ref[0].float(), rtol=TOL, atol=TOL
            )
            store.release(handle)

        shared_a = [(3 * i + 5) % 240 + 2 for i in range(2 * page_size)]
        prompt_a1 = shared_a + [11, 12, 13, 14, 15]
        prompt_a2 = shared_a + [21, 22, 23, 24, 25, 26, 27]
        prompt_a3 = shared_a + [51, 52, 53]

        shared_b = [(5 * i + 97) % 240 + 2 for i in range(2 * page_size)]
        self.assertNotEqual(shared_a[0], shared_b[0])
        prompt_b1 = shared_b + [31, 32, 33, 34, 35, 36]
        prompt_b2 = shared_b + [41, 42, 43, 44]

        store = self._store("gate-prefix-eagle3")
        adapter = SGLangServerCaptureAdapter(
            f"http://localhost:{port}",
            store,
            run_id="gate_pf1",
            algorithm="eagle3",
            schema=_capture_schema("eagle3"),
            server_capture="auto",
            prefix_cache=True,
        )
        eagle3_contract = CaptureConfig.from_strategy(
            required_features={
                "input_ids",
                "hidden_states",
                "target_last_hidden_states",
                "loss_mask",
            },
            aux_hidden_state_layer_ids=tuple(AUX_LAYER_IDS),
            target_repr="hidden_state",
            target_hidden_size=H,
        )

        # 1. Cold warmup populates 2 pages (32 tokens); follow-up prefills only 7 tokens.
        mark = os.path.getsize(log_path)
        (ref_a1,) = adapter.produce_refs(
            single_task("a1", prompt_a1), capture=eagle3_contract
        )
        self.assertEqual(prefill_new_tokens(mark), [len(prompt_a1)])
        verify_eagle3_ref(store, ref_a1, prompt_a1)

        mark = os.path.getsize(log_path)
        (ref_a2,) = adapter.produce_refs(
            single_task("a2", prompt_a2), capture=eagle3_contract
        )
        self.assertEqual(
            prefill_new_tokens(mark),
            [len(prompt_a2) - 2 * page_size],
            f"expected 32-token prefix hit; tail:\n{_log_tail(log_path)}",
        )
        verify_eagle3_ref(store, ref_a2, prompt_a2)

        # 2. Hidden-budget eviction: shared_b evicts shared_a's 2 pages cleanly.
        mark = os.path.getsize(log_path)
        (ref_b1,) = adapter.produce_refs(
            single_task("b1", prompt_b1), capture=eagle3_contract
        )
        self.assertEqual(prefill_new_tokens(mark), [len(prompt_b1)])
        verify_eagle3_ref(store, ref_b1, prompt_b1)

        mark = os.path.getsize(log_path)
        (ref_b2,) = adapter.produce_refs(
            single_task("b2", prompt_b2), capture=eagle3_contract
        )
        self.assertEqual(prefill_new_tokens(mark), [len(prompt_b2) - 2 * page_size])
        verify_eagle3_ref(store, ref_b2, prompt_b2)

        mark = os.path.getsize(log_path)
        (ref_a3,) = adapter.produce_refs(
            single_task("a3", prompt_a3), capture=eagle3_contract
        )
        self.assertEqual(prefill_new_tokens(mark), [len(prompt_a3)])
        verify_eagle3_ref(store, ref_a3, prompt_a3)

        # 3. /flush_cache triggers UnifiedRadixCache.reset and allows aux-only reuse.
        flush_resp = requests.post(f"http://localhost:{port}/flush_cache", timeout=10)
        self.assertTrue(flush_resp.ok)

        store_aux = self._store("gate-prefix-dflash-aux")
        aux_adapter = SGLangServerCaptureAdapter(
            f"http://localhost:{port}",
            store_aux,
            run_id="gate_pf2",
            algorithm="dflash",
            schema=_capture_schema("dflash", teacher_metrics=False),
            server_capture="auto",
            prefix_cache=True,
        )
        dflash_aux_contract = CaptureConfig.from_strategy(
            required_features={"input_ids", "hidden_states", "loss_mask"},
            aux_hidden_state_layer_ids=tuple(AUX_LAYER_IDS),
            target_repr="hidden_state",
            target_hidden_size=H,
        )
        mark = os.path.getsize(log_path)
        (ref_aux1,) = aux_adapter.produce_refs(
            single_task("aux_b1", prompt_b1), capture=dflash_aux_contract
        )
        self.assertEqual(prefill_new_tokens(mark), [len(prompt_b1)])

        mark = os.path.getsize(log_path)
        (ref_aux2,) = aux_adapter.produce_refs(
            single_task("aux_b2", prompt_b2), capture=dflash_aux_contract
        )
        self.assertEqual(prefill_new_tokens(mark), [len(prompt_b2) - 2 * page_size])

        for ref, row in ((ref_aux1, prompt_b1), (ref_aux2, prompt_b2)):
            self.assertIsInstance(ref, SampleRef)
            generation = int(ref.metadata["generation"])
            self.assertFalse(
                store_aux._store_exists(
                    store_aux._tkey(
                        ref.sample_id, generation, "target_last_hidden_states"
                    )
                )
            )
            out, handle = store_aux.get(ref)
            self.assertEqual(["hidden_states", "input_ids", "loss_mask"], sorted(out))
            aux_ref, _ = self._hf_reference([row])
            torch.testing.assert_close(
                out["hidden_states"].float(), aux_ref[0].float(), rtol=TOL, atol=TOL
            )
            store_aux.release(handle)


if __name__ == "__main__":
    unittest.main(verbosity=2)
