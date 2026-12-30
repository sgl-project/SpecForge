"""Exercise canonical loading, data ports, trainer checkpoints and replay."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen3Config

from specforge.algorithms.objectives.moe_balance import BALANCING_OPTIONS
from specforge.application.composition import build_application_run, resolve_run
from specforge.config import Config
from specforge.config.draft.codec import encode_config
from specforge.config.draft.layer import LayerSpec
from specforge.config.draft.mlp import DenseFFNSpec
from specforge.distributed import Topology
from specforge.loading import load_draft
from specforge.modeling.draft.layers.mlp import MoEFFN
from specforge.runtime.contracts import TrainBatch
from specforge.training.assembly import build_model_bundle
from specforge.training.contracts import StepContext
from tests.test_algorithms.test_objectives import configurations, training_batch
from tests.test_config.draft_fixtures import draft_config
from tests.test_modeling.test_canonical_eagle3 import model_config as eagle_config
from tests.test_modeling.test_canonical_peagle import model_config as peagle_config
from tests.test_modeling.test_draft_moe_ffn import expert_spec, moe_spec, router_spec


def target_directory(root):
    target = root / "target"
    Qwen3Config(
        hidden_size=32,
        vocab_size=64,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
    ).save_pretrained(target)
    save_file(
        {
            "model.embed_tokens.weight": torch.randn(64, 32),
            "lm_head.weight": torch.randn(64, 32),
        },
        target / "model.safetensors",
    )
    return target


def run_config(target, draft, **updates):
    raw = dict(
        model={"target_model_path": str(target), "torch_dtype": "float32"},
        data={
            "hidden_states_path": str(target.parent / "features"),
            "dataloader_num_workers": 0,
        },
        training={"attention_backend": "eager", "max_steps": 1},
        draft=encode_config(draft),
        output_dir=str(target.parent / "output"),
    )
    raw.update(updates)
    return Config.model_validate(raw)


def write_features(root, draft):
    torch.manual_seed(0)
    features = root / "features"
    features.mkdir()
    for index in range(2):
        batch = training_batch(draft)
        torch.save(
            {
                key: batch[key][0].detach()
                for key in (
                    "input_ids",
                    "loss_mask",
                    "hidden_states",
                    "target_last_hidden_states",
                )
            },
            features / f"{index}.ckpt",
        )


def moe_draft_config(intermediate_size=16, *, expert_bias=True):
    node = moe_spec(
        experts=expert_spec(intermediate_size),
        shared_expert=expert_spec(16),
        shared_expert_gate=True,
        router=router_spec(expert_bias=expert_bias),
    )
    return draft_config(
        mlp_configs={
            "dense": DenseFFNSpec(intermediate_size=64, hidden_act="silu"),
            "moe": node,
        },
        layer_configs={
            "full_dense": LayerSpec(attention="full", mlp="dense"),
            "full_moe": LayerSpec(attention="full", mlp="moe"),
        },
        layer_types=("full_dense", "full_moe"),
    )


def moe_run_config(target, draft, bias_update_rate=0.0, aux_loss_coef=0.0):
    training = {
        "attention_backend": "eager",
        "max_steps": 1,
        "total_steps": 2,
        "save_interval": 1,
        "log_interval": 1,
        "objective_options": {
            "num_anchors": 2,
            "bias_update_rate": bias_update_rate,
        },
    }
    if aux_loss_coef:
        training["loss"] = {"terms": {"moe_balance": {"coefficient": aux_loss_coef}}}
    return run_config(
        target,
        draft,
        model={
            "target_model_path": str(target),
            "torch_dtype": "float32",
        },
        training=training,
    )


class CanonicalTrainingTest(unittest.TestCase):
    def _init_group(self, root):
        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group(
                "nccl" if torch.cuda.is_available() else "gloo",
                init_method=f"file://{root / 'rendezvous'}",
                rank=0,
                world_size=1,
            )
            self.addCleanup(torch.distributed.destroy_process_group)
        return Topology(world_group=torch.distributed.group.WORLD)

    def test_draft_checkpointing_is_independent_of_loss_checkpointing(self):
        from specforge.config import apply_overrides
        from tests.test_modeling.test_canonical_eagle3 import install_mapping

        draft = eagle_config(target_width=32)
        with (
            TemporaryDirectory() as temp,
            patch(
                "specforge.training.assembly._device", return_value=torch.device("cpu")
            ),
        ):
            target = target_directory(Path(temp))
            results = []
            for enabled, checkpoint_loss in (
                (False, True),
                (True, True),
                (True, False),
                (False, False),
            ):
                training = {
                    "attention_backend": "eager",
                    "objective_options": {"ttt_length": 2},
                    "loss": {
                        "execution": {"chunk_size": 2, "checkpoint": checkpoint_loss}
                    },
                }
                cfg = run_config(target, draft, training=training)
                if enabled:
                    cfg = apply_overrides(
                        cfg, ["training.draft_gradient_checkpointing=true"]
                    )
                cfg.model.use_liger_kernel = False
                run = resolve_run(cfg)
                torch.manual_seed(0)
                bundle = build_model_bundle(
                    run.config, algorithm=run.algorithm, topology=Topology()
                )
                self.assertEqual(bundle.model.execution.checkpoint, checkpoint_loss)
                self.assertIs(
                    bundle.strategy_kwargs.resume_contract[
                        "canonical_draft_gradient_checkpointing"
                    ],
                    enabled,
                )
                install_mapping(bundle.draft_model)
                batch = training_batch(draft)
                visits = []
                layer = bundle.draft_model.backbone.layers[0]
                with layer.register_forward_pre_hook(lambda *_: visits.append(1)):
                    loss = bundle.model(batch, step=1, total_steps=10).loss
                    forwards = len(visits)
                    loss.backward()
                self.assertGreater(forwards, 0)
                self.assertEqual(len(visits), 2 * forwards if enabled else forwards)
                grads = [
                    p.grad for p in bundle.draft_model.parameters() if p.requires_grad
                ]
                self.assertTrue(grads and all(g is not None for g in grads))
                results.append((loss.detach(), grads))
            for result in results[1:]:
                torch.testing.assert_close(result, results[0], rtol=0, atol=0)

    def test_loss_execution_reaches_runtime_and_resume_contract(self):
        with TemporaryDirectory() as temp:
            target = target_directory(Path(temp))
            cfg = run_config(
                target,
                draft_config(),
                training={
                    "attention_backend": "eager",
                    "loss": {
                        "execution": {
                            "chunk_size": 2,
                            "checkpoint": False,
                            "trim": True,
                        }
                    },
                },
            )
            resolved = resolve_run(cfg)
            bundle = build_model_bundle(
                resolved.config, algorithm=resolved.algorithm, topology=Topology()
            )
            self.assertEqual(bundle.model.execution.chunk_size, 2)
            self.assertFalse(bundle.model.execution.checkpoint)
            contract = bundle.strategy_kwargs.resume_contract[
                "canonical_loss_execution"
            ]
            self.assertTrue(contract["trim"])
            self.assertEqual(contract["chunk_size"], 2)

    def test_anchor_sampling_reaches_the_model_and_the_resume_contract(self):
        with TemporaryDirectory() as temp:
            target = target_directory(Path(temp))
            for sampling, recorded in (("device", "device"), ("host", ("host", 7))):
                cfg = run_config(
                    target,
                    draft_config(),
                    training={
                        "attention_backend": "eager",
                        "anchor_sampling": sampling,
                        "seed": 7,
                    },
                )
                resolved = resolve_run(cfg)
                bundle = build_model_bundle(
                    resolved.config, algorithm=resolved.algorithm, topology=Topology()
                )
                self.assertEqual(bundle.model.anchor_sampling, sampling)
                self.assertEqual(
                    bundle.strategy_kwargs.resume_contract["canonical_anchor_sampling"],
                    recorded,
                )
            # Refused while the run is resolved, before any data is read.
            with self.assertRaisesRegex(ValueError, "block objectives only"):
                resolve_run(
                    run_config(
                        target,
                        eagle_config(target_width=32),
                        training={"anchor_sampling": "host"},
                    )
                )

    def test_named_loss_settings_reach_capture_and_resume_contract(self):
        with TemporaryDirectory() as temp:
            target = target_directory(Path(temp))
            cfg = run_config(
                target,
                draft_config(),
                training={
                    "attention_backend": "eager",
                    "loss": {
                        "terms": {"token": {"kind": "kl"}},
                        "execution": {"chunk_size": 2},
                    },
                },
            )
            resolved = resolve_run(cfg)
            bundle = build_model_bundle(
                resolved.config, algorithm=resolved.algorithm, topology=Topology()
            )
            self.assertIsNotNone(bundle.model.target_head)
            term = bundle.model.loss_configuration.terms["token"]
            self.assertEqual(term.loss.kind, "kl")
            self.assertFalse(bundle.model.execution.fused)
            saved = bundle.strategy_kwargs.resume_contract
            self.assertEqual(saved["canonical_loss"]["terms"]["token"]["kind"], "kl")
            self.assertEqual(saved["canonical_loss_execution"]["chunk_size"], 2)

    def test_mtp_training_requires_explicit_initialization(self):
        from tests.test_modeling.test_mtp_sdpa_chunking import owned_mtp_config

        with TemporaryDirectory() as tmp:
            target = target_directory(Path(tmp))
            cfg = run_config(target, owned_mtp_config())
            resolved = resolve_run(cfg)  # Capture planning does not initialize weights.
            with self.assertRaisesRegex(ValueError, "initialization: {}"):
                build_model_bundle(
                    resolved.config, algorithm=resolved.algorithm, topology=Topology()
                )
            raw = cfg.model_dump()
            raw["initialization"] = {}
            resolved = resolve_run(Config.model_validate(raw))
            bundle = build_model_bundle(
                resolved.config, algorithm=resolved.algorithm, topology=Topology()
            )
            self.assertIsNotNone(bundle.draft_model)

    def test_target_tables_are_reused_and_owned_embedding_is_initialized(self):
        from safetensors.torch import load_file

        from specforge.checkpoint.tensors import TensorStore

        with TemporaryDirectory() as temp:
            target = target_directory(Path(temp))
            original = TensorStore.read
            reads = []

            def read(store, key, region=None):
                reads.append(key)
                return original(store, key, region)

            resolved = resolve_run(
                run_config(
                    target,
                    draft_config(),
                    training={
                        "attention_backend": "eager",
                        "loss": {"terms": {"token": {"kind": "kl"}}},
                    },
                )
            )
            with patch.object(TensorStore, "read", read):
                bundle = build_model_bundle(
                    resolved.config,
                    algorithm=resolved.algorithm,
                    topology=Topology(),
                )
            self.assertIs(bundle.target_head, bundle.draft_model.lm_head)
            self.assertEqual(reads.count("lm_head.weight"), 1)
            draft = peagle_config(target_width=32)
            resolved = resolve_run(run_config(target, draft))
            bundle = build_model_bundle(
                resolved.config, algorithm=resolved.algorithm, topology=Topology()
            )
            expected = load_file(target / "model.safetensors")[
                "model.embed_tokens.weight"
            ]
            torch.testing.assert_close(
                bundle.draft_model.embed_tokens.weight.cpu(), expected, rtol=0, atol=0
            )

    def test_target_aliases_survive_config_roundtrip(self):
        with TemporaryDirectory() as temp:
            target = target_directory(Path(temp))
            save_file(
                {"embed_tokens.weight": torch.randn(64, 32)},
                target / "model.safetensors",
            )
            payload = json.loads((target / "config.json").read_text())
            payload["tie_word_embeddings"] = True
            (target / "config.json").write_text(json.dumps(payload))
            cfg = Config.model_validate(run_config(target, draft_config()).model_dump())
            resolved = resolve_run(cfg)
            bundle = build_model_bundle(
                resolved.config, algorithm=resolved.algorithm, topology=Topology()
            )
            torch.testing.assert_close(
                bundle.draft_model.embed_tokens.weight,
                bundle.draft_model.lm_head.weight,
            )

    @unittest.skipUnless(torch.cuda.is_available(), "Liger requires CUDA")
    def test_liger_training_kernels_preserve_forward_and_gradients(self):
        import copy

        from specforge.config.draft.mlp import DenseFFNSpec
        from specforge.config.draft.norm import RMSNormSpec
        from specforge.modeling.draft.layers.kernels import configure_kernels
        from specforge.modeling.draft.layers.mlp.dense import DenseFFN
        from specforge.modeling.draft.layers.norm.rms import RMSNorm

        for dtype in (torch.float32, torch.bfloat16):
            for offset in (0, 1):
                reference = torch.nn.Sequential(
                    RMSNorm(
                        RMSNormSpec(has_weight=True, eps=1e-6, weight_offset=offset),
                        hidden_size=32,
                    ),
                    DenseFFN(
                        DenseFFNSpec(hidden_act="silu", intermediate_size=64),
                        hidden_size=32,
                    ),
                ).to(device="cuda", dtype=dtype)
                fused = copy.deepcopy(reference)
                configure_kernels(fused, use_liger=True)
                x = torch.randn(
                    2, 8, 32, device="cuda", dtype=dtype, requires_grad=True
                )
                y = x.detach().clone().requires_grad_()
                expected, actual = reference(x), fused(y)
                expected.float().square().mean().backward()
                actual.float().square().mean().backward()
                tolerance = 1e-5 if dtype == torch.float32 else 1e-2
                torch.testing.assert_close(
                    actual, expected, rtol=tolerance, atol=tolerance
                )
                torch.testing.assert_close(
                    x.grad, y.grad, rtol=tolerance, atol=tolerance
                )
                for p, q in zip(reference.parameters(), fused.parameters()):
                    torch.testing.assert_close(
                        p.grad, q.grad, rtol=tolerance, atol=tolerance
                    )
                self.assertEqual(
                    reference.state_dict().keys(), fused.state_dict().keys()
                )

    def test_training_parses_with_target_before_building_the_model(self):
        from unittest.mock import patch

        from specforge.training.model_loading import training_target_config

        with TemporaryDirectory() as temp:
            target = target_directory(Path(temp))
            config = json.loads((target / "config.json").read_text())
            config["logits_mup_width_multiplier"] = 8
            (target / "config.json").write_text(json.dumps(config))
            cfg = run_config(
                target,
                draft_config(),
                training={
                    "attention_backend": "eager",
                    "loss": {"terms": {"token": {"kind": "kl"}}},
                },
            )
            del cfg.draft["target_logit_transform"]
            resolved = resolve_run(cfg, target_config=training_target_config(cfg))
            self.assertEqual(
                resolved.config.draft["target_logit_transform"],
                {"type": "mup", "multiplier": 8},
            )
            bundle = build_model_bundle(
                resolved.config, algorithm=resolved.algorithm, topology=Topology()
            )
            self.assertEqual(bundle.draft_config.target_logit_transform.multiplier, 8)
            from safetensors.torch import load_file

            expected = load_file(target / "model.safetensors")["lm_head.weight"] / 8
            torch.testing.assert_close(
                bundle.target_head.weight.cpu(), expected, rtol=0, atol=0
            )
            resolved.config.draft["spec_config"]["target_features"][
                "target_layer_ids"
            ] = [99]
            with patch("specforge.loading.initialize_draft") as initialize:
                with self.assertRaisesRegex(ValueError, "target_layer_ids"):
                    build_model_bundle(
                        resolved.config,
                        algorithm=resolved.algorithm,
                        topology=Topology(),
                    )
                initialize.assert_not_called()

    def test_all_architectures_resolve_and_assemble(self):
        with TemporaryDirectory() as temp:
            target = target_directory(Path(temp))
            configs = configurations()[:-2] + [
                eagle_config(target_width=32),
                peagle_config(target_width=32),
            ]
            for draft in configs:
                with self.subTest(architecture=draft.architecture):
                    cfg = run_config(target, draft, initialization={})
                    resolved = resolve_run(cfg)
                    bundle = build_model_bundle(
                        resolved.config,
                        algorithm=resolved.algorithm,
                        topology=Topology(),
                    )
                    self.assertEqual(bundle.draft_config, draft)
                    self.assertIs(bundle.model.draft_model, bundle.draft_model)
                    layout = resolved.algorithm.providers.offline_for(
                        "text"
                    ).capture_layout
                    self.assertIsNotNone(layout)
                    self.assertEqual(
                        layout.mtp_hidden_feature == "mtp_hidden_states",
                        draft.spec_config.mtp_conditioning is not None,
                    )
                    server_layout = resolved.algorithm.providers.server_streaming_for(
                        "text"
                    ).layout
                    self.assertEqual(
                        server_layout.mtp_hidden_feature == "mtp_hidden_states",
                        draft.spec_config.mtp_conditioning is not None,
                    )
                    self.assertEqual(
                        bundle.strategy_kwargs.resume_contract["canonical_objective"],
                        bundle.model.objective_name,
                    )

    def test_loss_selection_drives_capture_head_and_resume_contract(self):
        from specforge.algorithms.objectives import resolve_objective

        with TemporaryDirectory() as temp:
            target = target_directory(Path(temp))
            for kind, weighting in (
                ("ce", "dpace"),
                ("kl", "dpace"),
                ("lk_lambda", "dpace"),
                ("ce", "dpal"),
                ("renyi_half", "dpal"),
                ("lk", "e2e_tv"),
                ("tv", "e2e_tv"),
            ):
                with self.subTest(loss=kind, weighting=weighting):
                    loss = {"kind": kind}
                    if kind == "lk_lambda":
                        loss["options"] = {"target": "teacher", "kl_scale": 0.7}
                    cfg = run_config(
                        target,
                        draft_config(),
                        training={
                            "attention_backend": "eager",
                            "loss": {"terms": {"token": loss}},
                            "weighting": {"kind": weighting, "alpha": 0.3},
                        },
                    )
                    resolved = resolve_run(cfg)
                    bundle = build_model_bundle(
                        resolved.config,
                        algorithm=resolved.algorithm,
                        topology=Topology(),
                    )
                    needs_teacher = kind != "ce" or weighting in ("dpal", "e2e_tv")
                    layout = resolved.algorithm.providers.offline_for(
                        "text"
                    ).capture_layout
                    self.assertEqual(
                        layout.last_hidden_feature is not None, needs_teacher
                    )
                    self.assertEqual(bundle.target_head is not None, needs_teacher)
                    self.assertEqual(
                        "target_last_hidden_states" in bundle.model.registration.inputs,
                        needs_teacher,
                    )
                    contract = bundle.strategy_kwargs.resume_contract
                    self.assertEqual(
                        contract["canonical_loss"]["terms"]["token"]["kind"], kind
                    )
                    self.assertEqual(contract["canonical_weighting"]["kind"], weighting)
                    self.assertEqual(contract["canonical_weighting"]["alpha"], 0.3)
                    if bundle.target_head is not None:
                        self.assertFalse(
                            any(
                                p.requires_grad for p in bundle.target_head.parameters()
                            )
                        )
            # MTP consumes final states but CE needs no teacher projection; EAGLE
            # still needs a teacher for vocabulary mapping when selecting CE.
            self.assertFalse(resolve_objective("MTPDraftModel").requires_teacher)
            self.assertTrue(
                resolve_objective(
                    "Eagle3DraftModel", loss={"terms": {"token": {"kind": "ce"}}}
                ).requires_teacher
            )
            for changes in (
                {"loss": {"terms": {"token": {"kind": "unknown"}}}},
                {"weighting": {"kind": "dpace", "alpha": 2}},
            ):
                cfg = run_config(
                    target,
                    draft_config(),
                    training={"attention_backend": "eager", **changes},
                )
                with patch("specforge.loading.initialize_draft") as initialize:
                    with self.assertRaises(ValueError):
                        resolve_run(cfg)
                    initialize.assert_not_called()
            raw = run_config(target, draft_config()).model_dump()
            raw["draft"] = None
            raw["training"]["loss"] = {"kind": "kl"}
            with self.assertRaisesRegex(ValueError, "training.loss"):
                Config.model_validate(raw)

    @unittest.skipUnless(torch.cuda.is_available(), "FSDP integration requires CUDA")
    def test_existing_trainer_saves_loadable_model_and_resumes(self):
        for tied in (False, True):
            with self.subTest(tied=tied):
                self._train_and_resume(tied)

    @unittest.skipUnless(torch.cuda.is_available(), "FSDP integration requires CUDA")
    def test_mtp_native_copy_sdpa_chunking_and_resume(self):
        self._train_and_resume(False, mtp=True)

    def _train_and_resume(self, tied, mtp=False, *, fsdp_sharding="SHARD_GRAD_OP"):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            topology = self._init_group(root)
            target = target_directory(root)
            draft = draft_config(
                tie_word_embeddings=tied,
                **(
                    {"target_bindings": (), "target_logit_transform": None}
                    if tied
                    else {}
                ),
            )
            if mtp:
                from specforge.checkpoint.formats.sglang.converters import (
                    serving_weights,
                )
                from specforge.modeling import build_draft_model
                from tests.test_checkpoint.test_native_presets import (
                    NATIVE_MAPPING,
                    native_configs,
                )

                draft = next(native_configs(small=True))
                original = build_draft_model(draft)
                native = {
                    "mtp." + k: v
                    for k, v in serving_weights(draft, original.state_dict()).items()
                }
                tables = load_file(target / "model.safetensors")
                save_file(tables | native, target / "model.safetensors")
            write_features(root, draft)
            cfg = run_config(
                target,
                draft,
                training={
                    "attention_backend": "sdpa" if mtp else "eager",
                    "fsdp_sharding": fsdp_sharding,
                    "max_steps": 1,
                    "total_steps": 2,
                    "save_interval": 1,
                    "log_interval": 1,
                    "objective_options": (
                        {"objective_chunk_size": 2} if mtp else {"num_anchors": 2}
                    ),
                    "loss": {"terms": {"token": {"kind": "ce" if mtp else "kl"}}},
                    "weighting": (
                        {"kind": "uniform"} if mtp else {"kind": "dpace", "alpha": 0.3}
                    ),
                },
            )
            cfg.model.use_liger_kernel = tied
            if mtp:
                raw = cfg.model_dump()
                raw["initialization"] = {"from_target": NATIVE_MAPPING}
                cfg = Config.model_validate(raw)
            first = build_application_run(cfg, topology=topology)
            first.run()
            checkpoint = root / "output" / "specforge-run-step1"
            self.assertTrue((checkpoint / "config.json").exists())
            payload = json.loads((checkpoint / "config.json").read_text())
            self.assertEqual(
                payload["specforge_artifact"], {"format": "specforge", "version": 1}
            )
            self.assertFalse((checkpoint / "artifact.json").exists())
            model = load_draft(checkpoint, target=target, dtype=torch.float32)
            before = {
                name: tensor.clone() for name, tensor in model.state_dict().items()
            }
            saved = torch.load(checkpoint / "training_state.pt", weights_only=True)
            self.assertIn("canonical_loss_execution", saved)
            self.assertFalse(saved["canonical_use_fused_conv"])
            raw = cfg.model_dump()
            raw.update(draft=None, initialization=None, resume=str(checkpoint))
            raw["training"]["max_steps"] = 2
            token = saved["canonical_loss"]["terms"]["token"]
            old = {
                **saved,
                "canonical_loss": {key: token[key] for key in ("kind", "options")},
            }
            torch.save(old, checkpoint / "training_state.pt")
            with self.assertRaisesRegex(ValueError, "canonical_loss"):
                build_application_run(Config.model_validate(raw), topology=topology)
            # A checkpoint from before fused had an unset (auto) setting records
            # False. A run that leaves fused unset continues it as it was written.
            self.assertIsNone(saved["canonical_loss_execution"]["fused"])
            saved = {
                **saved,
                "canonical_loss_execution": {
                    **saved["canonical_loss_execution"],
                    "fused": False,
                },
            }
            torch.save(saved, checkpoint / "training_state.pt")
            second = build_application_run(
                Config.model_validate(raw), topology=topology
            )
            second.run()
            final = root / "output" / "specforge-run-step2"
            state = torch.load(
                final / "training_state.pt", map_location="cpu", weights_only=True
            )
            self.assertEqual(state["global_step"], 2)
            self.assertIs(state["canonical_loss_execution"]["fused"], False)
            self.assertEqual(
                state["canonical_loss"]["terms"]["token"]["kind"], "ce" if mtp else "kl"
            )
            if mtp:
                self.assertEqual(state["canonical_weighting"]["kind"], "uniform")
            else:
                self.assertEqual(state["canonical_weighting"]["alpha"], 0.3)
            if tied:
                self.assertNotIn("lm_head.weight", state["draft_state_dict"])
                self.assertIs(model.embed_tokens.weight, model.lm_head.weight)
            self.assertTrue(
                any(
                    not torch.equal(before[name], tensor)
                    for name, tensor in state["draft_state_dict"].items()
                )
            )
            changes = [
                ("loss", {"terms": {"token": {"kind": "tv"}}}),
                ("loss", {**saved["canonical_loss"], "execution": {"chunk_size": 1}}),
                # An explicit fused is this run's own request and must match.
                ("loss", {**saved["canonical_loss"], "fused": True}),
            ]
            if not mtp:
                changes.append(("weighting", {"kind": "uniform"}))
            for key, changed in changes:
                with self.subTest(changed=key):
                    incompatible = Config.model_validate(raw)
                    setattr(incompatible.training, key, changed)
                    with self.assertRaisesRegex(ValueError, f"canonical_{key}"):
                        build_application_run(incompatible, topology=topology)
            raw["draft"] = encode_config(
                draft_config(hidden_size=32, layer_types=("full_dense",))
            )
            with self.assertRaisesRegex(ValueError, "exactly match"):
                resolve_run(Config.model_validate(raw))

    def _train_and_resume_moe(self, root, bias_update_rate=0.0, aux_loss_coef=0.0):
        topology = self._init_group(root)
        target = target_directory(root)
        draft = moe_draft_config()
        write_features(root, draft)
        cfg = moe_run_config(target, draft, bias_update_rate, aux_loss_coef)
        build_application_run(cfg, topology=topology).run()
        checkpoint = root / "output" / "specforge-run-step1"
        model = load_draft(checkpoint, target=target, dtype=torch.float32)
        (layer,) = [m for m in model.modules() if isinstance(m, MoEFFN)]
        bias = layer.gate.expert_bias
        self.assertEqual(bias.dtype, torch.float32)
        if bias_update_rate:
            # One zero-mean sign step moved and saved the bias (at most 1.5 x rate).
            self.assertGreater(torch.count_nonzero(bias).item(), 0)
            self.assertLessEqual(bias.abs().max().item(), 1.5 * bias_update_rate + 1e-9)
            torch.testing.assert_close(bias.sum(), torch.zeros(()), atol=1e-6, rtol=0)
        else:
            self.assertEqual(torch.count_nonzero(bias).item(), 0)
        before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
        raw = cfg.model_dump()
        raw.update(draft=None, resume=str(checkpoint))
        raw["training"]["max_steps"] = 2
        build_application_run(Config.model_validate(raw), topology=topology).run()
        final = root / "output" / "specforge-run-step2"
        state = torch.load(
            final / "training_state.pt", map_location="cpu", weights_only=True
        )
        self.assertEqual(state["global_step"], 2)
        trained = state["draft_state_dict"]
        for suffix in ("gate.weight", "experts.gate_up_proj", "experts.down_proj"):
            name = next(key for key in trained if key.endswith(suffix))
            self.assertFalse(torch.equal(before[name], trained[name]), name)
            self.assertTrue(torch.isfinite(trained[name]).all(), name)
        bias_key = next(key for key in trained if key.endswith("gate.expert_bias"))
        if bias_update_rate:
            # The resumed step moved the restored bias again.
            self.assertFalse(torch.equal(before[bias_key], trained[bias_key]))
            self.assertEqual(trained[bias_key].dtype, torch.float32)
        else:
            self.assertEqual(torch.count_nonzero(trained[bias_key]).item(), 0)
        raw["training"]["max_steps"] = 3
        # Balancing joins the contract only while on; switching it either way is a change.
        raw["training"]["objective_options"]["bias_update_rate"] = (
            0.0 if bias_update_rate else 0.001
        )
        with self.assertRaisesRegex(ValueError, "canonical_objective_options"):
            build_application_run(Config.model_validate(raw), topology=topology).run()
        raw["training"]["objective_options"]["bias_update_rate"] = bias_update_rate
        raw["training"]["loss"] = {
            "terms": {"moe_balance": {"coefficient": 0.0 if aux_loss_coef else 0.01}}
        }
        with self.assertRaisesRegex(ValueError, "canonical_loss"):
            build_application_run(Config.model_validate(raw), topology=topology).run()

    def test_resolve_run_keeps_balancing_options_out_of_dense_defaults(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            target = target_directory(root)
            dense_cfg = run_config(target, draft_config())
            resolved_dense = resolve_run(dense_cfg)
            self.assertNotIn(
                "bias_update_rate", resolved_dense.config.training.objective_options
            )
            dense_bundle = build_model_bundle(
                resolved_dense.config,
                algorithm=resolved_dense.algorithm,
                topology=Topology(),
            )
            dense_contract = dense_bundle.strategy_kwargs.resume_contract
            self.assertNotIn("moe_balance", dense_contract["canonical_loss"]["terms"])
            self.assertNotIn(
                "bias_update_rate", dense_contract["canonical_objective_options"]
            )
            # Early draft validation refuses incompatible balancing before startup.
            for bad_cfg, pattern in (
                (
                    moe_run_config(target, draft_config(), bias_update_rate=0.001),
                    "MoE layers",
                ),
                (
                    moe_run_config(target, draft_config(), aux_loss_coef=0.01),
                    "MoE layers",
                ),
                (
                    moe_run_config(
                        target,
                        moe_draft_config(expert_bias=False),
                        bias_update_rate=0.001,
                    ),
                    "expert_bias",
                ),
            ):
                with self.assertRaisesRegex(ValueError, pattern):
                    resolve_run(bad_cfg)
            # Aux-only works without expert_bias and joins canonical_loss only.
            aux_only = resolve_run(
                moe_run_config(
                    target, moe_draft_config(expert_bias=False), aux_loss_coef=0.01
                )
            )
            aux_contract = build_model_bundle(
                aux_only.config, algorithm=aux_only.algorithm, topology=Topology()
            ).strategy_kwargs.resume_contract
            self.assertEqual(
                aux_contract["canonical_loss"]["terms"]["moe_balance"]["coefficient"],
                0.01,
            )
            self.assertNotIn(
                "bias_update_rate", aux_contract["canonical_objective_options"]
            )
            # Both enabled: each records under its own resume-contract key.
            both = resolve_run(
                moe_run_config(
                    target,
                    moe_draft_config(),
                    bias_update_rate=0.001,
                    aux_loss_coef=0.01,
                )
            )
            self.assertEqual(
                both.config.training.objective_options["bias_update_rate"], 0.001
            )
            both_contract = build_model_bundle(
                both.config, algorithm=both.algorithm, topology=Topology()
            ).strategy_kwargs.resume_contract
            self.assertEqual(
                both_contract["canonical_objective_options"]["bias_update_rate"], 0.001
            )
            self.assertEqual(
                both_contract["canonical_loss"]["terms"]["moe_balance"]["coefficient"],
                0.01,
            )

    @unittest.skipUnless(torch.cuda.is_available(), "FSDP integration requires CUDA")
    def test_dense_checkpoints_from_before_the_moe_options_still_resume(self):
        """A dense run's contract is what pre-MoE runs wrote: off balancing adds nothing, and older records resume."""
        with TemporaryDirectory() as temp:
            root = Path(temp)
            topology = self._init_group(root)
            target = target_directory(root)
            draft = draft_config()
            write_features(root, draft)
            cfg = run_config(
                target,
                draft,
                model={"target_model_path": str(target), "torch_dtype": "float32"},
                training={
                    "attention_backend": "eager",
                    "max_steps": 1,
                    "total_steps": 2,
                    "save_interval": 1,
                    "log_interval": 1,
                    "objective_options": {"num_anchors": 2},
                },
            )
            build_application_run(cfg, topology=topology).run()
            checkpoint = root / "output" / "specforge-run-step1"
            state = torch.load(
                checkpoint / "training_state.pt", map_location="cpu", weights_only=True
            )
            self.assertTrue(
                set(BALANCING_OPTIONS).isdisjoint(state["canonical_objective_options"])
            )
            self.assertNotIn("moe_balance", state["canonical_loss"]["terms"])
            raw = cfg.model_dump()
            raw.update(draft=None, resume=str(checkpoint))
            raw["training"]["max_steps"] = 2
            raw["training"]["objective_options"].update(bias_update_rate=0.0)
            build_application_run(Config.model_validate(raw), topology=topology).run()
            final = torch.load(
                root / "output" / "specforge-run-step2" / "training_state.pt",
                map_location="cpu",
                weights_only=True,
            )
            self.assertEqual(final["global_step"], 2)

    @unittest.skipUnless(torch.cuda.is_available(), "FSDP integration requires CUDA")
    def test_moe_draft_trains_saves_and_resumes(self):
        # The bias moves, aux loss trains the gate, and resume restores both contracts.
        with TemporaryDirectory() as temp:
            self._train_and_resume_moe(
                Path(temp), bias_update_rate=0.001, aux_loss_coef=0.01
            )

    def test_dspine_replay_uses_window_ce_and_restores_rng(self):
        from specforge.algorithms.objectives import build_objective_model
        from specforge.training.backend import FSDPTrainingBackend, ParallelConfig
        from specforge.training.frame import run_window
        from specforge.training.program import program_spec
        from specforge.training.runner import DataParallelRunner
        from tests.test_modeling.test_canonical_dspine import initialized_model

        model = initialized_model()
        runtime = build_objective_model(
            model,
            options={"num_anchors": 2, "alignment_warmup_steps": 0},
            target_head=torch.nn.Linear(32, 64, bias=False),
        )

        class Runner(DataParallelRunner):
            """Pools to fixed sums and keeps what each replayed forward returned."""

            pooled = []
            replayed = []

            def reduce_sum(self, values):
                if values.numel() == 2:
                    self.pooled.append(torch.get_rng_state().clone())
                    # A fractional denominator must remain exact.
                    return torch.tensor([0.1, 0.2])
                return values

            def _forward(self, batch, ctx, **replay):
                result = super()._forward(batch, ctx, **replay)
                if replay["alignment_ce"] is not None and not replay.get("prepass"):
                    self.replayed.append(result)
                return result

        backend = FSDPTrainingBackend(ParallelConfig())
        backend.prepare_model(runtime, wrap=False)
        backend.set_optimizer(torch.optim.SGD(model.parameters(), lr=0.0))
        runner = Runner(runtime, backend, program_spec(runtime))
        batch = TrainBatch(["a"], "dspine", training_batch(model.config.draft))
        for accumulation in (1, 2):
            with self.subTest(accumulation=accumulation):
                runner.replayed.clear()
                runner.pooled.clear()
                model.zero_grad(set_to_none=True)
                initial_rng = torch.get_rng_state().clone()
                ctx = StepContext(
                    global_step=1, total_steps=10, accumulation_steps=accumulation
                )
                run_window(runner, [batch] * accumulation, ctx)
                # One reduction for the window, after its prepasses; the replay
                # leaves the generator where they left it.
                self.assertEqual(len(runner.pooled), 1)
                torch.testing.assert_close(runner.pooled[0], torch.get_rng_state())
                self.assertEqual(len(runner.replayed), accumulation)
                with torch.random.fork_rng():
                    torch.set_rng_state(initial_rng)
                    expected = runtime(
                        batch.tensors,
                        step=1,
                        total_steps=10,
                        alignment_ce=torch.tensor(0.5),
                    )
                torch.testing.assert_close(runner.replayed[0].loss, expected.loss)
                self.assertTrue(
                    all(
                        p.grad is not None
                        for p in model.parameters()
                        if p.requires_grad
                    )
                )
        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.all_reduce") as reduce,
            runner.evaluation(),
        ):
            self.assertFalse(runtime.training)
            evaluated = runner.evaluate(batch, StepContext(global_step=1))
        self.assertEqual(evaluated.statistics, {})
        reduce.assert_not_called()

    def test_dspine_replay_ratio_is_formed_before_a_wrapper_casts(self):
        """A wrapper that casts the forward's inputs rounds the ratio, not its sums.

        FSDP's mixed precision did cast them until the backend turned the root
        cast off; ``test_fsdp_hands_the_program_its_inputs_uncast`` checks that.
        """
        from unittest.mock import Mock

        from specforge.algorithms.objectives import build_objective_model
        from specforge.training.backend import FSDPTrainingBackend, ParallelConfig
        from specforge.training.frame import run_window
        from specforge.training.program import program_spec
        from specforge.training.runner import DataParallelRunner
        from tests.test_modeling.test_canonical_dspine import initialized_model

        model = initialized_model()
        runtime = build_objective_model(
            model,
            options={"num_anchors": 2, "alignment_warmup_steps": 0},
            target_head=torch.nn.Linear(32, 64, bias=False),
        )

        class Casting(torch.nn.Module):
            """Casts floating keyword tensors to bfloat16, nested ones included."""

            def __init__(self, module):
                super().__init__()
                self.module = module

            def __getattr__(self, name):
                try:
                    return super().__getattr__(name)
                except AttributeError:
                    return getattr(self.module, name)

            def cast(self, value):
                if isinstance(value, dict):
                    return {name: self.cast(item) for name, item in value.items()}
                if torch.is_tensor(value) and value.is_floating_point():
                    return value.to(torch.bfloat16)
                return value

            def forward(self, tensors, **keywords):
                return self.module(tensors, **self.cast(keywords))

        class Runner(DataParallelRunner):
            def reduce_sum(self, values):
                # Sums whose ratio is not the ratio of their bfloat16 values:
                # 257 rounds to 256 there.
                return torch.tensor([768.0, 257.0]) if values.numel() == 2 else values

        backend = FSDPTrainingBackend(ParallelConfig())
        backend.prepare_model(runtime, wrap=False)
        backend.set_optimizer(torch.optim.SGD(model.parameters(), lr=0.0))
        runner = Runner(Casting(runtime), backend, program_spec(runtime))
        objective = runtime.objective
        runtime.objective = Mock(wraps=objective)
        batch = TrainBatch(["a"], "dspine", training_batch(model.config.draft))
        run_window(runner, [batch], StepContext(global_step=1, total_steps=10))
        prepass, replay = (
            call.kwargs["alignment_ce"] for call in runtime.objective.call_args_list
        )
        # Both pass through the casting wrapper.
        self.assertEqual((prepass.item(), prepass.dtype), (0.0, torch.bfloat16))
        self.assertEqual(replay.dtype, torch.bfloat16)
        # 768 / 257 in fp32, then cast; the cast sums would give exactly 3.
        self.assertEqual(replay.item(), 2.984375)

    def test_fsdp_hands_the_program_its_inputs_uncast(self):
        """The sharding wrapper casts parameters for compute, not the program's tensors."""
        from unittest.mock import Mock

        import torch.distributed as dist
        from torch.distributed.fsdp import FullyShardedDataParallel

        from specforge.algorithms.objectives import build_objective_model
        from specforge.training.backend import FSDPTrainingBackend, ParallelConfig
        from specforge.training.frame import run_window
        from specforge.training.program import program_spec
        from specforge.training.runner import DataParallelRunner
        from tests.test_modeling.test_canonical_dspine import initialized_model
        from tests.test_runtime._fixtures import reference_runtime

        if not (dist.is_available() and dist.is_gloo_available()):
            self.skipTest("needs gloo")
        original = FullyShardedDataParallel.__init__

        def on_host(self, module, *args, **kwargs):
            kwargs.setdefault("device_id", torch.device("cpu"))
            original(self, module, *args, **kwargs)

        class Runner(DataParallelRunner):
            def reduce_sum(self, values):
                # Sums whose ratio is not the ratio of their bfloat16 values.
                return torch.tensor([768.0, 257.0]) if values.numel() == 2 else values

        with TemporaryDirectory() as directory:
            dist.init_process_group(
                "gloo",
                init_method=f"file://{Path(directory) / 'store'}",
                rank=0,
                world_size=1,
            )
            try:
                model = initialized_model(dtype=torch.bfloat16)
                head = torch.nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
                runtime = build_objective_model(
                    model,
                    options={"num_anchors": 2, "alignment_warmup_steps": 0},
                    target_head=head,
                    frozen_modules=[model.embed_tokens, model.lm_head, head],
                )
                spec = program_spec(runtime)
                backend = FSDPTrainingBackend(
                    ParallelConfig(
                        sharding_strategy="SHARD_GRAD_OP",
                        fsdp_process_group=dist.group.WORLD,
                    ),
                    optimizer_factory=lambda module: torch.optim.SGD(
                        module.parameters(), lr=0.0
                    ),
                    precision=reference_runtime(
                        torch.bfloat16, master_dtype=None
                    ).precision,
                )
                with patch.object(FullyShardedDataParallel, "__init__", on_host):
                    wrapped = backend.prepare_model(
                        runtime,
                        optimizer_target=runtime.draft_model,
                        frozen_modules=runtime.frozen_modules,
                        blocks=spec.partition.blocks,
                    )
                features = []
                runtime.draft_model.register_forward_pre_hook(
                    lambda _module, args: features.append(args[1].dtype)
                )
                runtime.objective = Mock(wraps=runtime.objective)
                batch = TrainBatch(["a"], "dspine", training_batch(model.config.draft))
                run_window(
                    Runner(wrapped, backend, spec),
                    [batch],
                    StepContext(global_step=1, total_steps=10),
                )
            finally:
                dist.destroy_process_group()
        replay = runtime.objective.call_args_list[-1].kwargs["alignment_ce"]
        self.assertEqual(replay.dtype, torch.float32)
        self.assertEqual(
            replay.item(), (torch.tensor(768.0) / torch.tensor(257.0)).item()
        )
        # The draft still computes in bfloat16: the program casts its features.
        self.assertTrue(features)
        self.assertEqual(set(features), {torch.bfloat16})

    def test_eagle3_sdpa_is_selectable_and_matches_eager_loss(self):
        """EAGLE3 declares SDPA; switching backends must not change its loss."""
        from torch import nn

        from specforge.algorithms.objectives import build_objective_model
        from specforge.modeling import build_draft_model
        from tests.test_modeling.test_canonical_eagle3 import install_mapping

        draft = eagle_config(target_width=32)
        with TemporaryDirectory() as temp:
            target = target_directory(Path(temp))
            resolve_run(
                run_config(target, draft, training={"attention_backend": "sdpa"})
            )
        torch.manual_seed(0)
        eager = build_draft_model(draft, backend="eager")
        sdpa = build_draft_model(draft, backend="sdpa")
        sdpa.load_state_dict(eager.state_dict())
        head = nn.Linear(32, draft.vocab_size, bias=False)
        batch = training_batch(draft)
        losses = []
        for model in (eager, sdpa):
            install_mapping(model)
            runtime = build_objective_model(
                model, options={"ttt_length": 2}, target_head=head
            )
            losses.append(runtime(batch, step=1, total_steps=10).loss)
        torch.testing.assert_close(losses[1], losses[0])

    def test_reject_mixed_sources_and_backend(self):
        draft = draft_config()
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            run_config(
                Path("target"), draft, initialization={"checkpoint": "a"}, resume="b"
            )
        cfg = run_config(Path("target"), draft, training={"attention_backend": "fa"})
        with self.assertRaisesRegex(ValueError, "attention_backend"):
            resolve_run(cfg)
