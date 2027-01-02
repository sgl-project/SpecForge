"""``specforge eval`` scores a checkpoint as evaluation during training does."""

import contextlib
import io
import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import torch.distributed as dist
import yaml
from safetensors.torch import save_file

from specforge.cli import main
from specforge.config import load_config
from specforge.modeling import build_draft_model
from specforge.modeling.draft.hf_config import SpecForgeDraftConfig
from specforge.training.evaluation import (
    evaluation_config,
    load_evaluation_config,
    resolve_evaluation_run,
)
from tests.test_modeling.test_canonical_domino import model_config as domino_config
from tests.test_modeling.test_canonical_eagle3 import model_config as eagle_config
from tests.test_runtime.test_canonical_end_to_end import (
    DISTRIBUTED_ENV,
    STEPS,
    checkpoint_dir,
    current_topology,
    draft_config,
    drafts,
    write_features,
    write_run,
)


def run_cli(*args):
    """Run one command as a fresh process would, returning (status, stdout, stderr).

    A default process group that another test left up is reused and left up.
    """
    env = {k: v for k, v in os.environ.items() if k not in DISTRIBUTED_ENV}
    stdout, stderr = io.StringIO(), io.StringIO()
    reuse = contextlib.nullcontext()
    if dist.is_initialized():
        reuse = patch.multiple(
            "specforge.distributed",
            init_distributed=lambda **_: current_topology(),
            destroy_distributed=lambda *_, **__: True,
        )
    with (
        reuse,
        patch.dict(os.environ, env, clear=True),
        contextlib.redirect_stdout(stdout),
        contextlib.redirect_stderr(stderr),
    ):
        status = main([str(arg) for arg in args])
    return status, stdout.getvalue(), stderr.getvalue()


def _cuda_fused_dflash_draft():
    """16-dim heads and 32-dim linears so fused QK-Norm+RoPE, block merge and FP8 run."""
    base = draft_config()
    attn = replace(
        base.attention_configs["full"],
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
    )
    return replace(base, attention_configs={"full": attn})


class EvalCommandTest(unittest.TestCase):
    def test_metrics_equal_the_training_runs_own_evaluation(self):
        for draft in drafts():
            with (
                self.subTest(architecture=draft.architecture),
                TemporaryDirectory() as temp,
            ):
                root = Path(temp)
                config = write_run(root, draft)
                # Three rows at the default batch size, then a second set.
                for name, rows in (("held", 3), ("other", 2)):
                    write_features(root / name, draft, rows)
                logged = []
                with patch(
                    "specforge.training.assembly._logger",
                    lambda metrics, step: logged.append((step, metrics)),
                ):
                    status, _, _ = run_cli(
                        "train",
                        "--config",
                        config,
                        f"data.eval_hidden_states_path={root / 'held'}",
                        f"training.eval_interval={STEPS}",
                    )
                self.assertEqual(status, 0)
                expected = [
                    {k: v for k, v in metrics.items() if k.startswith("eval/")}
                    for step, metrics in logged
                    if step == STEPS and "eval/avg_loss" in metrics
                ]
                output = root / "reference"
                files = sorted(output.rglob("*"))
                report = root / "report.json"

                status, stdout, _ = run_cli(
                    "eval",
                    "--config",
                    config,
                    "--checkpoint",
                    checkpoint_dir(output, STEPS),
                    "--hidden-states",
                    root / "held",
                    "--hidden-states",
                    root / "other",
                    "--output-json",
                    report,
                )

                self.assertEqual(status, 0)
                written = json.loads(report.read_text())
                self.assertEqual(json.loads(stdout.splitlines()[-1]), written)
                results = written["results"]
                self.assertEqual(
                    list(results), [str(root / "held"), str(root / "other")]
                )
                self.assertEqual([results[str(root / "held")]], expected)
                self.assertNotEqual(*results.values())
                self.assertEqual(sorted(output.rglob("*")), files)

    def test_online_and_minimal_configs_need_no_training_source_or_draft(self):
        draft = drafts()[0]
        with TemporaryDirectory() as temp:
            root = Path(temp)
            config = write_run(root, draft)
            self.assertEqual(run_cli("train", "--config", config)[0], 0)
            raw = yaml.safe_load(config.read_text())
            features = raw["data"].pop("hidden_states_path")

            # 1. Online disaggregated config with unreachable services and
            #    training-only optimizer/step fields that do not apply to eval.
            online_raw = json.loads(json.dumps(raw))
            online_raw["data"]["train_data_path"] = "/absent/train.jsonl"
            online_raw["training"].update(
                replica_check_interval=5,
                gradient_dtype="float32",
            )
            online_raw["deployment"] = {
                "mode": "disaggregated",
                "trainer": {"nproc_per_node": 4},
                "disaggregated": {
                    "control_dir": str(root / "control"),
                    "backend": "mooncake",
                    "server_urls": ["http://capture.invalid:30000"],
                    "mooncake_metadata_server": "http://metadata.invalid:35880/metadata",
                    "mooncake_master_server_addr": "master.invalid:35551",
                    "mooncake_protocol": "tcp",
                },
            }
            online = root / "online.yaml"
            online.write_text(yaml.safe_dump(online_raw))
            checkpoint = str(root / "reference")

            cfg = evaluation_config(load_config(str(online)), checkpoint, [features])
            self.assertEqual((cfg.mode, cfg.training.role), ("offline", "all"))
            status, stdout, stderr = run_cli(
                "eval",
                "--config",
                online,
                "--checkpoint",
                checkpoint,
                "--hidden-states",
                features,
                "training.fsdp_sharding=SHARD_GRAD_OP",
            )
            self.assertEqual(status, 0, stderr)
            online_metrics = json.loads(stdout.splitlines()[-1])["results"][features]
            self.assertIn("eval/avg_loss", online_metrics)

            # 2. Minimal eval YAML omitting both ``draft`` and any training data source,
            # plus an ``initialization.adapter`` CLI override.
            minimal_raw = {
                "model": raw["model"],
                "data": {"max_length": 128, "dataloader_num_workers": 0},
                "training": raw["training"],
            }
            minimal = root / "minimal.yaml"
            minimal.write_text(yaml.safe_dump(minimal_raw))
            status, stdout, stderr = run_cli(
                "eval",
                "--config",
                minimal,
                "--checkpoint",
                checkpoint,
                "--hidden-states",
                features,
                "initialization.adapter=canonical",
            )
            self.assertEqual(status, 0, stderr)
            self.assertEqual(
                json.loads(stdout.splitlines()[-1])["results"][features],
                online_metrics,
            )

    def test_exported_model_directory_scores_without_training_state(self):
        # Domino requires total_steps for its base-loss schedule; an exported
        # directory carries no training_state.pt and must fall back to the run config.
        draft = domino_config(bound=True)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            config = write_run(root, draft)
            write_features(root / "held", draft, 2)
            self.assertEqual(run_cli("train", "--config", config)[0], 0)
            ckpt = checkpoint_dir(root / "reference", STEPS)
            exported = root / "exported"
            status, _, stderr = run_cli(
                "export",
                "--checkpoint",
                ckpt,
                "--target-model",
                root / "target",
                "--output-dir",
                exported,
            )
            self.assertEqual(status, 0, stderr)
            self.assertFalse((exported / "training_state.pt").exists())

            status, stdout, stderr = run_cli(
                "eval",
                "--config",
                config,
                "--checkpoint",
                exported,
                "--hidden-states",
                root / "held",
            )
            self.assertEqual(status, 0, stderr)
            metrics = json.loads(stdout.splitlines()[-1])["results"][str(root / "held")]
            self.assertIn("eval/avg_loss", metrics)
            self.assertIn("eval/simulated_acc_len", metrics)

    def test_invalid_checkpoints_and_cli_arguments_are_refused(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            eagle = eagle_config(bound=True, target_width=32)
            config = write_run(root, eagle)
            features = root / "features"

            # 1. Weights directory without config.json.
            weights = root / "weights"
            weights.mkdir()
            torch.save({}, weights / "pytorch_model.bin")
            status, _, stderr = run_cli(
                "eval",
                "--config",
                config,
                "--checkpoint",
                weights,
                "--hidden-states",
                features,
            )
            self.assertEqual(status, 2)
            self.assertIn("holds weights but no config.json", stderr)

            # 2. Canonical EAGLE3 directory without a populated vocabulary mapping.
            unmapped = root / "unmapped_eagle"
            unmapped.mkdir()
            payload = SpecForgeDraftConfig(draft=eagle).to_dict() | {
                "specforge_artifact": {"format": "specforge", "version": 1}
            }
            (unmapped / "config.json").write_text(json.dumps(payload))
            model = build_draft_model(eagle, device="cpu", dtype=torch.float32)
            tensors = {
                k: v.contiguous()
                for k, v in model.state_dict().items()
                if not k.startswith("embed_tokens.")
            }
            save_file(tensors, str(unmapped / "model.safetensors"))
            status, _, stderr = run_cli(
                "eval",
                "--config",
                config,
                "--checkpoint",
                unmapped,
                "--hidden-states",
                features,
            )
            self.assertEqual(status, 2)
            self.assertIn("no draft vocabulary mapping", stderr)

            # 3. Duplicate --hidden-states directories.
            status, _, stderr = run_cli(
                "eval",
                "--config",
                config,
                "--checkpoint",
                unmapped,
                "--hidden-states",
                features,
                "--hidden-states",
                features,
            )
            self.assertEqual(status, 2)
            self.assertIn("duplicate --hidden-states", stderr)

            # 4. Nonexistent --output-json parent directory fails before evaluation.
            status, _, stderr = run_cli(
                "eval",
                "--config",
                config,
                "--checkpoint",
                unmapped,
                "--hidden-states",
                features,
                "--output-json",
                root / "missing_dir" / "out.json",
            )
            self.assertEqual(status, 2)
            self.assertIn("--output-json parent directory does not exist", stderr)

            # 5. Incompatible world_size (USP sp_ulysses_size=2 in single process) is a UsageError.
            status, _, stderr = run_cli(
                "eval",
                "--config",
                config,
                "--checkpoint",
                unmapped,
                "--hidden-states",
                features,
                "training.attention_backend=usp",
                "training.sp_ulysses_size=2",
            )
            self.assertEqual(status, 2)
            self.assertIn("must be divisible by draft sequence parallel size 2", stderr)

    def test_minimal_config_inherits_recorded_loss_weighting_and_anchor_sampling(self):
        draft = drafts()[0]
        with TemporaryDirectory() as temp:
            root = Path(temp)
            config = write_run(root, draft)
            write_features(root / "held", draft, 3)

            raw = yaml.safe_load(config.read_text())
            raw["training"].update(
                seed=77,
                anchor_sampling="host",
                objective_options={"num_anchors": 2, "loss_decay_gamma": 0.65},
                loss={
                    "terms": {"token": {"kind": "ce", "coefficient": 2.5}},
                    "fused": False,
                    "execution": {"chunk_size": 2, "trim": True},
                },
            )
            custom_cfg = root / "custom.yaml"
            custom_cfg.write_text(yaml.safe_dump(raw))

            logged = []
            with patch(
                "specforge.training.assembly._logger",
                lambda metrics, step: logged.append((step, metrics)),
            ):
                status, _, stderr = run_cli(
                    "train",
                    "--config",
                    custom_cfg,
                    f"data.eval_hidden_states_path={root / 'held'}",
                    f"training.eval_interval={STEPS}",
                )
            self.assertEqual(status, 0, stderr)
            expected = [
                {k: v for k, v in m.items() if k.startswith("eval/")}
                for step, m in logged
                if step == STEPS and "eval/avg_loss" in m
            ]
            ckpt = checkpoint_dir(root / "reference", STEPS)

            # Minimal config omitting torch_dtype, draft, objective, loss, weighting
            # and anchor_sampling: all recorded checkpoint settings are inherited.
            bare = root / "bare.yaml"
            bare.write_text(
                yaml.safe_dump(
                    {
                        "model": {
                            "target_model_path": raw["model"]["target_model_path"],
                        },
                        "data": {"dataloader_num_workers": 0},
                        "training": {
                            "attention_backend": "eager",
                            "fsdp_sharding": "NO_SHARD",
                        },
                    }
                )
            )
            status, stdout, stderr = run_cli(
                "eval",
                "--config",
                bare,
                "--checkpoint",
                ckpt,
                "--hidden-states",
                root / "held",
            )
            self.assertEqual(status, 0, stderr)
            inherited = json.loads(stdout.splitlines()[-1])["results"][
                str(root / "held")
            ]
            self.assertEqual([inherited], expected)

            held = [str(root / "held")]
            for overrides, mode, seed in (
                (["training.anchor_sampling=host"], "host", 77),
                (["training.anchor_sampling=host", "training.seed=0"], "host", 0),
                (["training.seed=0"], "host", 0),
                (["training.anchor_sampling=device"], "device", 42),
            ):
                with self.subTest(overrides=overrides):
                    cfg = load_evaluation_config(str(bare), str(ckpt), held, overrides)
                    training = resolve_evaluation_run(cfg, held).config.training
                    self.assertEqual(training.anchor_sampling, mode)
                    self.assertEqual(training.seed, seed)

            # Explicit CLI overrides still take precedence over recorded checkpoint settings.
            status, stdout, stderr = run_cli(
                "eval",
                "--config",
                bare,
                "--checkpoint",
                ckpt,
                "--hidden-states",
                root / "held",
                "training.loss={terms: {token: {kind: ce, coefficient: 1.0}}}",
                "training.weighting={kind: uniform}",
            )
            self.assertEqual(status, 0, stderr)
            overridden = json.loads(stdout.splitlines()[-1])["results"][
                str(root / "held")
            ]
            self.assertNotAlmostEqual(
                overridden["eval/avg_loss"], inherited["eval/avg_loss"]
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_checkpoint_kernel_and_fp8_scale_parity(self):
        draft = _cuda_fused_dflash_draft()
        with TemporaryDirectory() as temp:
            root = Path(temp)
            config = write_run(root, draft)
            write_features(root / "held", draft, 3)

            # Train in BF16 FlexAttention with eager attention/loss kernels and
            # opt-in fused RMSNorm, then evaluate with a bare config that leaves
            # dtype, kernel and loss switches unset: evaluation must honor every
            # recorded choice from training_state.pt.
            raw = yaml.safe_load(config.read_text())
            raw["model"].update(
                torch_dtype="bfloat16",
                use_fused_qknorm_rope=False,
                use_split_context_attention=False,
                use_fused_rmsnorm=True,
            )
            raw["training"].update(
                attention_backend="flex_attention",
                loss={"fused": False},
            )
            eager_cfg = root / "eager_cuda.yaml"
            eager_cfg.write_text(yaml.safe_dump(raw))

            logged = []
            with patch(
                "specforge.training.assembly._logger",
                lambda metrics, step: logged.append((step, metrics)),
            ):
                status, _, stderr = run_cli(
                    "train",
                    "--config",
                    eager_cfg,
                    f"data.eval_hidden_states_path={root / 'held'}",
                    f"training.eval_interval={STEPS}",
                )
            self.assertEqual(status, 0, stderr)
            expected = [
                {k: v for k, v in m.items() if k.startswith("eval/")}
                for step, m in logged
                if step == STEPS and "eval/avg_loss" in m
            ]
            ckpt = checkpoint_dir(root / "reference", STEPS)

            auto_eval_cfg = root / "auto_eval.yaml"
            auto_eval_cfg.write_text(
                yaml.safe_dump(
                    {
                        "model": {
                            "target_model_path": raw["model"]["target_model_path"],
                        },
                        "data": {"dataloader_num_workers": 0},
                        "training": {
                            "attention_backend": "flex_attention",
                            "fsdp_sharding": "NO_SHARD",
                        },
                    }
                )
            )
            status, stdout, stderr = run_cli(
                "eval",
                "--config",
                auto_eval_cfg,
                "--checkpoint",
                ckpt,
                "--hidden-states",
                root / "held",
            )
            self.assertEqual(status, 0, stderr)
            got = json.loads(stdout.splitlines()[-1])["results"][str(root / "held")]
            self.assertEqual([got], expected)

            # Delayed-scale FP8 backbone + FP8 frozen-head CE parity on Ada/Hopper/Blackwell
            # (sm >= 8.9), evaluated with a bare config that omits fp8_backbone and loss.
            if torch.cuda.get_device_capability() >= (8, 9):
                fp8_root = root / "fp8_out"
                fp8_raw = json.loads(json.dumps(raw))
                fp8_raw["model"]["fp8_backbone"] = True
                fp8_raw["training"]["loss"] = {
                    "execution": {
                        "frozen_head_precision": "fp8",
                        "chunk_size": 2,
                        "trim": True,
                    }
                }
                fp8_raw["output_dir"] = str(fp8_root)
                fp8_cfg = root / "fp8_cuda.yaml"
                fp8_cfg.write_text(yaml.safe_dump(fp8_raw))

                fp8_logged = []
                with patch(
                    "specforge.training.assembly._logger",
                    lambda metrics, step: fp8_logged.append((step, metrics)),
                ):
                    status, _, stderr = run_cli(
                        "train",
                        "--config",
                        fp8_cfg,
                        f"data.eval_hidden_states_path={root / 'held'}",
                        f"training.eval_interval={STEPS}",
                    )
                self.assertEqual(status, 0, stderr)
                fp8_expected = [
                    {k: v for k, v in m.items() if k.startswith("eval/")}
                    for step, m in fp8_logged
                    if step == STEPS and "eval/avg_loss" in m
                ]
                fp8_ckpt = checkpoint_dir(fp8_root, STEPS)
                status, stdout, stderr = run_cli(
                    "eval",
                    "--config",
                    auto_eval_cfg,
                    "--checkpoint",
                    fp8_ckpt,
                    "--hidden-states",
                    root / "held",
                )
                self.assertEqual(status, 0, stderr)
                fp8_got = json.loads(stdout.splitlines()[-1])["results"][
                    str(root / "held")
                ]
                self.assertEqual([fp8_got], fp8_expected)

                # Explicit CLI overrides can still turn off recorded FP8 settings.
                status, stdout, stderr = run_cli(
                    "eval",
                    "--config",
                    auto_eval_cfg,
                    "--checkpoint",
                    fp8_ckpt,
                    "--hidden-states",
                    root / "held",
                    "model.fp8_backbone=false",
                    "training.loss={execution: {frozen_head_precision: none}}",
                )
                self.assertEqual(status, 0, stderr)
                bf16_got = json.loads(stdout.splitlines()[-1])["results"][
                    str(root / "held")
                ]
                self.assertNotAlmostEqual(
                    bf16_got["eval/avg_loss"], fp8_got["eval/avg_loss"]
                )


if __name__ == "__main__":
    unittest.main()
