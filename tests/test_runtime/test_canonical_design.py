"""Canonical composition must not depend on legacy providers or HF defaults."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from specforge.algorithms.objectives import (
    TrainingRequirements,
    register_protocol,
    registry,
)
from specforge.algorithms.objectives.protocols.dflash import DFlashObjective
from specforge.application.composition import resolve_run
from specforge.checkpoint.resolve import read_target_config
from specforge.config.schema import Config
from specforge.distributed import Topology
from specforge.loading import initialize_draft
from specforge.modeling.draft.layers.attention.backends import resolve_attention_backend
from specforge.modeling.draft.layers.attention.gqa import GQAAttention
from specforge.training.assembly import build_model_bundle
from specforge.training.capture_contract import resolve_server_capture_contract
from specforge.training.model_loading import training_target_config
from tests.test_runtime.test_canonical_training import (
    draft_config,
    run_config,
    target_directory,
)


class CanonicalDesignTest(unittest.TestCase):
    def test_custom_objective_does_not_resolve_legacy_registry(self):
        def supervised_last_token(mask):
            return bool(mask[-1])

        with patch.dict(registry._PROTOCOLS), patch.dict(registry._DEFAULTS):
            register_protocol(
                "custom",
                architectures=("DFlashDraftModel",),
                inputs=("input_ids", "hidden_states", "loss_mask"),
                provides=("logits", "labels", "chain_positions"),
                trains=("backbone", "fusion"),
                training=TrainingRequirements(
                    capture_method="dflash",
                    attention_backends=frozenset({"sdpa"}),
                    loss_mask_filter=supervised_last_token,
                ),
                default=False,
            )(DFlashObjective)
            cfg = run_config(
                Path("target"),
                draft_config(),
                training={"attention_backend": "sdpa", "objective": "custom"},
            )
            resolved = resolve_run(cfg)
            self.assertEqual(resolved.algorithm.name, "custom")
            self.assertEqual(
                resolved.algorithm.spec.capabilities.attention_backends,
                frozenset({"sdpa"}),
            )
            self.assertIs(
                resolved.algorithm.providers.model.loss_mask_filter,
                supervised_last_token,
            )
            self.assertTrue(resolved.algorithm.providers.model.loss_mask_filter([0, 1]))
            cfg.training.attention_backend = "eager"
            with self.assertRaisesRegex(ValueError, "attention_backend"):
                resolve_run(cfg)
            self.assertEqual(
                resolved.algorithm.providers.server_streaming_for(
                    "text"
                ).capture_method,
                "dflash",
            )

    def test_worker_defaults_and_legacy_identifiers(self):
        from specforge.training.assembly import _dataloader_num_workers
        from tests.test_algorithms.test_objectives import configurations

        for draft in configurations():
            with self.subTest(architecture=draft.architecture):
                cfg = run_config(Path("target"), draft)
                cfg.data.dataloader_num_workers = None
                run = resolve_run(cfg)
                # the block objectives keep the loader default they were tuned with
                expected = (
                    8
                    if draft.architecture
                    in (
                        "DFlashDraftModel",
                        "DFlash2DraftModel",
                        "DSparkDraftModel",
                        "DominoDraftModel",
                        "DSpineDraftModel",
                    )
                    else 4
                )
                self.assertEqual(
                    _dataloader_num_workers(run.config, run.algorithm), expected
                )
                for workers in (0, 8):
                    run.config.data.dataloader_num_workers = workers
                    self.assertEqual(
                        _dataloader_num_workers(run.config, run.algorithm), workers
                    )
                if draft.architecture == "DFlash2DraftModel":
                    self.assertEqual(run.algorithm.name, "dflash")
                    self.assertEqual(run.config.training.objective, "dflash2")

    def test_target_metadata_is_raw_and_shared_with_capture(self):
        with TemporaryDirectory() as temp:
            target = target_directory(Path(temp))
            metadata = json.loads((target / "config.json").read_text())
            metadata["model_type"] = "unregistered_target"
            (target / "config.json").write_text(json.dumps({"text_config": metadata}))
            cfg = run_config(target, draft_config())
            self.assertEqual(training_target_config(cfg), read_target_config(target))
            # a target that names its depth num_layers still has one for tap checks
            depth = metadata.pop("num_hidden_layers")
            (target / "config.json").write_text(
                json.dumps({**metadata, "num_layers": depth})
            )
            self.assertEqual(read_target_config(target)["num_hidden_layers"], depth)
            with patch(
                "transformers.AutoConfig.from_pretrained",
                side_effect=AssertionError("HF defaults used"),
            ):
                run = resolve_run(cfg, target_config=training_target_config(cfg))
                bundle = build_model_bundle(
                    run.config, algorithm=run.algorithm, topology=Topology()
                )
                capture = resolve_server_capture_contract(
                    run.config, algorithm=run.algorithm
                )
            self.assertEqual(capture.target_hidden_size, bundle.target_hidden_size)
            self.assertEqual(capture.aux_layer_ids, tuple(bundle.capture_layers))

    def test_frozen_parameters_require_actual_sources(self):
        with TemporaryDirectory() as temp:
            target = target_directory(Path(temp))
            cfg = run_config(
                target,
                draft_config(),
                training={"attention_backend": "eager", "frozen": ["fusion"]},
            )
            run = resolve_run(cfg)
            with self.assertRaisesRegex(
                ValueError, "Frozen parameters require loaded weights"
            ):
                build_model_bundle(
                    run.config, algorithm=run.algorithm, topology=Topology()
                )
            # Binding is a source even though it is absent from state_dict.
            initialize_draft(draft_config(), target=target, require_loaded=("lm_head",))
            original = initialize_draft(draft_config(), target=target)
            checkpoint = Path(temp) / "draft"
            original.save_pretrained(checkpoint)
            restored = initialize_draft(
                draft_config(),
                target=target,
                weights_from=checkpoint,
                require_loaded=("fusion",),
            )
            torch.testing.assert_close(
                restored.fusion.state_dict(), original.fusion.state_dict()
            )
            missing = tuple(
                key for key in original.state_dict() if key.startswith("fusion.")
            )
            with self.assertRaisesRegex(
                ValueError, "Frozen parameters require loaded weights"
            ):
                initialize_draft(
                    draft_config(),
                    target=target,
                    weights_from=checkpoint,
                    mapping={
                        key: key for key in original.state_dict() if key not in missing
                    },
                    allow_new=missing,
                    require_loaded=("fusion",),
                )

    def test_objective_frozen_parameters_are_checked(self):
        from tests.test_modeling.test_canonical_dflash2 import dflash2_config

        with TemporaryDirectory() as temp:
            target = target_directory(Path(temp))
            cfg = run_config(
                target,
                dflash2_config(),
                training={
                    "attention_backend": "eager",
                    "loss": {"terms": {"selector": {"coefficient": 0}}},
                },
            )
            run = resolve_run(cfg)
            with self.assertRaisesRegex(
                ValueError,
                "Frozen parameters require loaded weights.*candidate_selector",
            ):
                build_model_bundle(
                    run.config, algorithm=run.algorithm, topology=Topology()
                )


class KernelChoiceTest(unittest.TestCase):
    """Unset kernel choices resolve once in build_bundle, following a resume."""

    @staticmethod
    def _bundle(target, *, device_type="cpu", resume=None, training=None, **model):
        model.setdefault("use_liger_kernel", False)
        raw = run_config(
            target,
            draft_config(),
            training={"attention_backend": "flex_attention", **(training or {})},
        ).model_dump()
        raw["model"].update(model)
        if resume is not None:
            raw.update(draft=None, initialization=None, resume=str(resume))
        run = resolve_run(Config.model_validate(raw))
        with patch(
            "specforge.training.assembly._device",
            return_value=torch.device(device_type),
        ):
            return build_model_bundle(
                run.config,
                algorithm=run.algorithm,
                topology=Topology(device_type=device_type),
            )

    @staticmethod
    def _choices(bundle):
        contract = bundle.strategy_kwargs.resume_contract
        backends = {
            module.backend
            for module in bundle.draft_model.modules()
            if isinstance(module, GQAAttention)
        }
        (backend,) = backends
        return (
            contract["canonical_use_fused_qknorm_rope"],
            contract["canonical_use_split_context_attention"],
            backend.split_context_blocks,
        )

    def test_split_context_attention_requires_a_flex_backend(self):
        with TemporaryDirectory() as temp:
            target = target_directory(Path(temp))
            with self.assertRaisesRegex(ValueError, "use_split_context_attention"):
                self._bundle(
                    target,
                    training={"attention_backend": "eager"},
                    use_split_context_attention=True,
                )

    def test_split_context_attention_is_cuda_only_and_auto_off_on_cpu(self):
        with TemporaryDirectory() as temp:
            target = target_directory(Path(temp))
            with self.assertRaisesRegex(ValueError, "requires a CUDA/ROCm trainer"):
                self._bundle(target, use_split_context_attention=True)
            # Auto turns it on only on a CUDA/ROCm trainer.
            self.assertEqual(self._choices(self._bundle(target))[1:], (False, False))
            # The shared named backend keeps main's joint mask.
            self.assertFalse(
                resolve_attention_backend("flex_attention").split_context_blocks
            )

    def test_rmsnorm_resume_uses_resolved_choice(self):
        def enabled(bundle):
            return bundle.strategy_kwargs.resume_contract["canonical_use_fused_rmsnorm"]

        with (
            TemporaryDirectory() as temp,
            patch(
                "specforge.modeling.draft.layers.kernels.fused_rmsnorm_unsupported",
                return_value=None,
            ),
        ):
            target = target_directory(Path(temp))
            checkpoint = Path(temp) / "checkpoint"
            initialize_draft(draft_config(), target=target).save_pretrained(checkpoint)
            state = checkpoint / "training_state.pt"
            self.assertIs(enabled(self._bundle(target)), True)
            torch.save({}, state)
            self.assertIs(enabled(self._bundle(target, resume=checkpoint)), False)
            torch.save({"canonical_use_fused_rmsnorm": True}, state)
            self.assertIs(enabled(self._bundle(target, resume=checkpoint)), True)
            bundle = self._bundle(target, resume=checkpoint, use_fused_rmsnorm=False)
            self.assertIs(enabled(bundle), False)

    def test_unset_kernel_choices_follow_the_resumed_checkpoint(self):
        with (
            TemporaryDirectory() as temp,
            patch(
                "specforge.modeling.draft.layers.kernels.fused_qknorm_rope_unsupported",
                return_value=None,
            ),
        ):
            target = target_directory(Path(temp))
            checkpoint = Path(temp) / "checkpoint"
            initialize_draft(draft_config(), target=target).save_pretrained(checkpoint)
            state = checkpoint / "training_state.pt"
            # Auto enables the supported fused QK-Norm+RoPE on a fresh run.
            self.assertEqual(self._choices(self._bundle(target))[0], True)
            # A checkpoint that predates the kernels ran without them.
            torch.save({}, state)
            self.assertEqual(
                self._choices(self._bundle(target, resume=checkpoint)),
                (False, False, False),
            )
            torch.save(
                {
                    "canonical_use_fused_qknorm_rope": True,
                    "canonical_use_split_context_attention": False,
                },
                state,
            )
            self.assertEqual(
                self._choices(self._bundle(target, resume=checkpoint)),
                (True, False, False),
            )
            # A recorded split cannot silently become the joint mask here.
            torch.save({"canonical_use_split_context_attention": True}, state)
            with self.assertRaisesRegex(ValueError, "recorded by the resumed"):
                self._bundle(target, resume=checkpoint)
            # An explicit choice is kept; the trainer compares it strictly.
            self.assertEqual(
                self._choices(
                    self._bundle(
                        target,
                        resume=checkpoint,
                        use_fused_qknorm_rope=False,
                        use_split_context_attention=False,
                    )
                ),
                (False, False, False),
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_split_context_attention_auto_enables_and_resumes_on_cuda(self):
        with (
            TemporaryDirectory() as temp,
            patch(
                "specforge.modeling.draft.layers.kernels.fused_qknorm_rope_unsupported",
                return_value=None,
            ),
        ):
            target = target_directory(Path(temp))
            self.assertEqual(
                self._choices(self._bundle(target, device_type="cuda")),
                (True, True, True),
            )
            if torch.version.hip is None:
                auto = self._bundle(
                    target, device_type="cuda", training={"attention_backend": "auto"}
                )
                self.assertEqual(self._choices(auto), (True, True, True))
            checkpoint = Path(temp) / "checkpoint"
            initialize_draft(draft_config(), target=target).save_pretrained(checkpoint)
            torch.save(
                {"canonical_use_split_context_attention": True},
                checkpoint / "training_state.pt",
            )
            self.assertEqual(
                self._choices(
                    self._bundle(target, device_type="cuda", resume=checkpoint)
                ),
                (False, True, True),
            )
