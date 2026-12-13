"""Opt-in Qwen3.6 native-weight capture -> Mooncake -> canonical DMTP step.

Run with SPECFORGE_DMTP_MODEL=/path/to/Qwen3.6-27B and the plugin on PYTHONPATH.
Uses GPU 1 for the target and GPU 2 for the trainer unless overridden. All
services are isolated on ephemeral ports and cleaned up after the test.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import torch

from tests.utils import terminate_process_trees


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@unittest.skipUnless(
    os.environ.get("SPECFORGE_DMTP_MODEL"),
    "set SPECFORGE_DMTP_MODEL for the native GPU test",
)
class DMTPLiveTest(unittest.TestCase):
    def test_capture_and_train(self):
        import requests

        from specforge.algorithms.objectives import build_objective_model
        from specforge.config.draft import DraftConfig
        from specforge.config.draft.architecture import DFlash2Spec, MTPConditioningSpec
        from specforge.config.draft.architecture.block import AnchoredBlockSpec
        from specforge.config.draft.architecture.features import TargetFeatureSpec
        from specforge.config.draft.attention import GQASpec
        from specforge.config.draft.layer import LayerSpec
        from specforge.config.draft.mlp import DenseFFNSpec
        from specforge.config.draft.norm import RMSNormSpec
        from specforge.config.draft.residual import StandardResidualSpec
        from specforge.config.draft.rope import DefaultRoPESpec
        from specforge.inference.adapters.server_capture import (
            ServerCaptureSchema,
            SGLangServerCaptureAdapter,
        )
        from specforge.inference.capture import CaptureConfig
        from specforge.modeling.draft.models import build_draft_model
        from specforge.runtime.contracts import PromptTask, SampleRef
        from specforge.runtime.data_plane.mooncake_store import MooncakeFeatureStore

        model_path = os.environ["SPECFORGE_DMTP_MODEL"]
        work = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="dmtp-live-")))
        rpc, metadata, metrics, port = [free_port() for _ in range(4)]
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=os.environ.get("SPECFORGE_DMTP_SERVER_GPU", "1"),
            SGLANG_PLUGINS="specforge_spec_capture",
            SPECFORGE_SPEC_CAPTURE="1",
            SGLANG_SPEC_CAPTURE_GPU_PUT="0",
            SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND="python",
            MOONCAKE_MASTER_SERVER_ADDR=f"127.0.0.1:{rpc}",
            MOONCAKE_METADATA_SERVER=f"http://127.0.0.1:{metadata}/metadata",
            MOONCAKE_LOCAL_HOSTNAME="127.0.0.1",
            MOONCAKE_PROTOCOL="tcp",
            NO_PROXY="localhost,127.0.0.1",
            no_proxy="localhost,127.0.0.1",
        )
        master_log = self.enterContext((work / "master.log").open("w"))
        server_log = self.enterContext((work / "server.log").open("w"))
        master = subprocess.Popen(
            [
                "mooncake_master",
                f"--rpc_port={rpc}",
                "--enable_http_metadata_server=true",
                f"--http_metadata_server_port={metadata}",
                f"--metrics_port={metrics}",
            ],
            stdout=master_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self.addCleanup(terminate_process_trees, master, grace_s=5)
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "sglang.launch_server",
                "--model-path",
                model_path,
                "--skip-tokenizer-init",
                "--attention-backend",
                "triton",
                "--mem-fraction-static",
                "0.8",
                "--max-total-tokens",
                "1024",
                "--context-length",
                "1024",
                "--max-running-requests",
                "4",
                "--disable-cuda-graph",
                "--chunked-prefill-size",
                "-1",
                "--speculative-algorithm",
                "DFLASH",
                "--enable-return-aux-hidden-states",
                "--return-aux-hidden-state-layer-ids",
                "1",
                "--enable-return-mtp-hidden-states",
                "--disable-radix-cache",
                "--return-hidden-states-mode",
                "full",
                "--port",
                str(port),
            ],
            env=env,
            stdout=server_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self.addCleanup(terminate_process_trees, server, grace_s=10)
        url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 300
        info = None
        while time.monotonic() < deadline:
            if server.poll() is not None:
                self.fail((work / "server.log").read_text()[-4000:])
            try:
                resp = requests.get(f"{url}/server_info", timeout=2)
                if resp.ok:
                    info = resp.json()
                    break
            except requests.RequestException:
                pass
            time.sleep(2)
        self.assertIsNotNone(info, "server did not become ready")
        states = info.get("internal_states") or []
        self.assertTrue(any(s.get("spec_capture_mtp_hidden") is True for s in states))

        store = MooncakeFeatureStore(
            store_id="dmtp-live",
            setup_kwargs={
                "local_hostname": "127.0.0.1",
                "metadata_server": f"http://127.0.0.1:{metadata}/metadata",
                "master_server_addr": f"127.0.0.1:{rpc}",
                "protocol": "tcp",
                "global_segment_size": 0,
                "local_buffer_size": 0,
            },
            receive_buffers="pageable",
            retain_on_release=False,
        )
        self.addCleanup(store.close)
        schema = ServerCaptureSchema(
            aux_feature="hidden_states",
            last_hidden_feature="target_last_hidden_states",
            passthrough=(
                ("input_ids", "input_ids", ()),
                ("loss_mask", "loss_mask", ()),
            ),
            mtp_hidden_feature="mtp_hidden_states",
        )
        capture = CaptureConfig.from_strategy(
            required_features=(
                "input_ids",
                "loss_mask",
                "hidden_states",
                "target_last_hidden_states",
                "mtp_hidden_states",
            ),
            aux_hidden_state_layer_ids=(1,),
            target_repr="hidden_state",
            target_hidden_size=5120,
            mtp_hidden_size=5120,
        )
        adapter = SGLangServerCaptureAdapter(
            url, store, run_id="live", algorithm="dflash", schema=schema
        )
        tasks = [
            PromptTask(
                task_id="t0",
                run_id="live",
                source_id="live",
                payload={
                    "input_ids": [1, 2, 3, 4, 5, 6],
                    "loss_mask": [0, 1, 1, 1, 1, 1],
                },
                max_length=6,
            )
        ]
        refs = adapter.produce_refs(tasks, capture=capture)
        self.assertIsInstance(refs[0], SampleRef)
        tensors, handle = store.get(refs[0], device="cpu")
        self.addCleanup(store.release, handle, reason="done")

        device = "cuda:" + os.environ.get("SPECFORGE_DMTP_TRAIN_GPU", "2")
        actual = tensors["mtp_hidden_states"][0]
        self.assertEqual(tuple(actual.shape), (6, 5120))
        self.assertTrue(torch.all(actual[0] == 0))
        self.assertTrue(torch.isfinite(actual).all())
        self.assertGreater(actual[1:].abs().max().item(), 0.0)

        draft_cfg = DraftConfig(
            architecture="DFlash2DraftModel",
            hidden_size=5120,
            vocab_size=248320,
            draft_vocab_size=248320,
            max_position_embeddings=262144,
            initializer_range=0.02,
            tie_word_embeddings=False,
            attention_configs={
                "full_attention": GQASpec(
                    num_attention_heads=8,
                    num_key_value_heads=2,
                    head_dim=64,
                    qk_norm=True,
                    is_causal=False,
                )
            },
            mlp_configs={
                "default": DenseFFNSpec(intermediate_size=1024, hidden_act="silu")
            },
            conv_configs={},
            layer_configs={
                "full_attention": LayerSpec(attention="full_attention", mlp="default")
            },
            layer_types=("full_attention",),
            norm_config=RMSNormSpec(eps=1e-6),
            residual_config=StandardResidualSpec(),
            rope_parameters=DefaultRoPESpec(rope_theta=10000000.0),
            spec_config=DFlash2Spec(
                block=AnchoredBlockSpec(block_size=4, shift_label=False),
                target_features=TargetFeatureSpec(
                    hidden_size=5120,
                    mask_token_id=248070,
                    target_layer_ids=(1,),
                    hidden_source=None,
                ),
                mtp=MTPConditioningSpec(
                    hidden_size=5120,
                    conditioning="residual_lowrank",
                    residual_rank=256,
                    residual_eps=1e-6,
                    drop_anchor=False,
                ),
                selector_rank=256,
                selector_top_k=16,
                output_multiplier=1.0,
                final_logit_softcapping=None,
            ),
            target_bindings=(),
            target_logit_transform=None,
        )
        draft = build_draft_model(
            draft_cfg, backend="sdpa", device=device, dtype=torch.bfloat16
        )
        runtime = build_objective_model(draft, options={"num_anchors": 2})
        batch = {
            k: v.to(device)
            for k, v in tensors.items()
            if k != "target_last_hidden_states"
        }
        out = runtime(batch, step=0, total_steps=1)
        out.loss.backward()
        self.assertTrue(torch.isfinite(out.loss))
        self.assertGreater(draft.mtp_fusion.up.weight.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
