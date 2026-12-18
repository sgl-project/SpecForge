# coding=utf-8
"""CPU-only lifecycle gates for the single public SpecForge entry point."""

import contextlib
import io
import os
import signal
import sys
import types
import unittest
from unittest import mock

from specforge.application import bind_run
from specforge.cli import (
    _bootstrap_single_process_env,
    _train,
    _validate_world_size,
    _worker_signal_unwind,
    _WorkerTermination,
    main,
)
from specforge.config import Config
from specforge.config.draft.codec import encode_config
from specforge.distributed import Topology
from specforge.training.assembly import TrainingRun
from specforge.training.disaggregated import (
    _ONLINE_CONTROL_SUFFIXES,
    _build_online,
    _claim_fresh_control_path,
    _mooncake_store,
    build_disaggregated_run,
)
from tests.test_algorithms.fixtures import builtin_algorithm_registry
from tests.test_config.draft_fixtures import draft_config
from tests.test_runtime._fixtures import reference_runtime

ALGORITHM = builtin_algorithm_registry().resolve("dflash")


def _disaggregated_deployment(control_dir, *, server_urls=()):
    return {
        "mode": "disaggregated",
        "disaggregated": {
            "control_dir": control_dir,
            "backend": "mooncake",
            "server_urls": list(server_urls),
        },
    }


class _FakeTrainer:
    def __init__(self, *, fit_step=3, error=None, events=None):
        self.fit_step = fit_step
        self.error = error
        self.events = events
        self.fit_calls = 0

    def fit(self):
        self.fit_calls += 1
        if self.events is not None:
            self.events.append("fit")
        if self.error is not None:
            raise self.error
        return self.fit_step


class TestTrainingRunLifecycle(unittest.TestCase):
    def test_online_consumer_closes_its_store_after_fit_on_success_and_failure(self):
        cfg = Config.model_validate(
            {
                "model": {"target_model_path": "t"},
                "draft": encode_config(draft_config()),
                "data": {"prompts_path": "prompts.jsonl"},
                "training": {"role": "consumer", "max_steps": 1},
                "deployment": _disaggregated_deployment(
                    "/shared/close-test", server_urls=["http://capture:30000"]
                ),
            }
        )
        for error in (None, RuntimeError("fit failed")):
            with self.subTest(error=error):
                events = []
                store = mock.Mock()
                store.close.side_effect = lambda: events.append("store.close")
                trainer = _FakeTrainer(error=error, events=events)
                bundle = types.SimpleNamespace(
                    model=types.SimpleNamespace(
                        objective=types.SimpleNamespace(num_anchors=512)
                    ),
                    target_head=None,
                    strategy_kwargs={},
                )
                preflight = mock.Mock(
                    side_effect=lambda _cfg: events.append("preflight")
                )

                def open_store(*_args, **_kwargs):
                    events.append("store.open")
                    return store

                with (
                    mock.patch.dict(os.environ, {"DISAGG_REF_CHANNEL": "/shared/refs"}),
                    mock.patch(
                        "specforge.runtime.data_plane.streaming_ref_channel."
                        "StreamingRefChannel"
                    ),
                    mock.patch(
                        "specforge.training.disaggregated._mooncake_store",
                        side_effect=open_store,
                    ),
                    mock.patch(
                        "specforge.launch.build_disagg_online_consumer",
                        return_value=trainer,
                    ),
                ):
                    run = _build_online(
                        cfg,
                        algorithm=ALGORITHM,
                        topology=Topology(),
                        build_model_bundle=lambda _cfg: bundle,
                        prepare_prompts=mock.Mock(),
                        optimizer_factory=mock.Mock(),
                        training_runtime=lambda _cfg: reference_runtime(),
                        logger=None,
                        preflight_model_bundle=preflight,
                    )
                    if error is None:
                        self.assertEqual(run.run(), 3)
                    else:
                        with self.assertRaisesRegex(RuntimeError, "fit failed"):
                            run.run()
                preflight.assert_called_once_with(cfg)
                self.assertEqual(
                    events, ["preflight", "store.open", "fit", "store.close"]
                )

    def test_online_producer_requests_the_config_selected_capture_layout(self):
        import tempfile

        for teacher_metrics, last_hidden, prefix_mode in (
            (True, "target_last_hidden_states", "auto"),
            (False, None, False),
        ):
            with self.subTest(dflash_teacher_metrics=teacher_metrics):
                root = tempfile.mkdtemp(prefix="producer_layout_")
                cfg = Config.model_validate(
                    {
                        "model": {"target_model_path": "t"},
                        "draft": encode_config(draft_config()),
                        "data": {"prompts_path": "prompts.jsonl"},
                        "training": {
                            "role": "producer",
                            "max_steps": 1,
                            "loss": {
                                "terms": {
                                    "token": {"kind": "lk" if teacher_metrics else "ce"}
                                }
                            },
                        },
                        "deployment": _disaggregated_deployment(
                            root, server_urls=["http://capture:30000"]
                        ),
                    }
                )
                from specforge.application import resolve_run

                cfg.deployment.disaggregated.server_capture_prefix_cache = prefix_mode
                resolved = resolve_run(cfg)
                prompt = {"task_id": "p0", "payload": {"input_ids": [1, 2, 3]}}
                preflight = mock.Mock(side_effect=AssertionError("consumer-only check"))
                with (
                    mock.patch.dict(
                        os.environ,
                        {"DISAGG_REF_CHANNEL": os.path.join(root, "refs.jsonl")},
                    ),
                    mock.patch(
                        "specforge.runtime.data_plane.streaming_ref_channel."
                        "StreamingRefChannel"
                    ),
                    mock.patch("specforge.training.disaggregated._mooncake_store"),
                    mock.patch("specforge.training.assembly._load_input_tools"),
                    mock.patch("specforge.training.model_loading.resolve_draft_config"),
                    mock.patch(
                        "specforge.training.disaggregated._producer_capture_metadata",
                        return_value=([1, 2], 8, 32, 32, None, None),
                    ),
                    mock.patch(
                        "specforge.inference.adapters.server_capture."
                        "SGLangServerCaptureAdapter"
                    ) as adapter_cls,
                    mock.patch(
                        "specforge.launch.build_disagg_online_producer",
                        return_value=([], mock.Mock()),
                    ),
                ):
                    _build_online(
                        cfg,
                        algorithm=resolved.algorithm,
                        topology=None,
                        build_model_bundle=mock.Mock(),
                        prepare_prompts=lambda *_args, **_kwargs: [prompt],
                        optimizer_factory=mock.Mock(),
                        training_runtime=lambda _cfg: reference_runtime(),
                        logger=None,
                        preflight_model_bundle=preflight,
                    )
                preflight.assert_not_called()
                schema = adapter_cls.call_args.kwargs["schema"]
                self.assertEqual("hidden_states", schema.aux_feature)
                self.assertEqual(last_hidden, schema.last_hidden_feature)
                self.assertEqual(
                    adapter_cls.call_args.kwargs["prefix_cache"], prefix_mode
                )
                plan = adapter_cls.call_args.kwargs["prefix_auto_plan"]
                if prefix_mode == "auto":
                    self.assertEqual(plan.sampled_token_ids, ((1, 2, 3),))
                    self.assertEqual(plan.endpoint, 0)
                    self.assertEqual(plan.num_endpoints, 1)
                else:
                    self.assertIsNone(plan)

    def test_online_producer_closes_its_store_on_success_and_failure(self):
        import tempfile

        from specforge.application import resolve_run

        for drive_error in (None, RuntimeError("drive exploded")):
            with self.subTest(error=drive_error):
                root = tempfile.mkdtemp(prefix="producer_close_")
                channel_path = os.path.join(root, "refs.jsonl")
                cfg = Config.model_validate(
                    {
                        "model": {"target_model_path": "t"},
                        "draft": encode_config(draft_config()),
                        "data": {"prompts_path": "prompts.jsonl"},
                        "training": {"role": "producer", "max_steps": 1},
                        "deployment": _disaggregated_deployment(
                            root, server_urls=["http://capture:30000"]
                        ),
                    }
                )
                resolved = resolve_run(cfg)
                prompt = {"task_id": "p0", "payload": {"input_ids": [1, 2, 3]}}
                store = mock.Mock()
                store.discard_external_attempts.return_value = 0

                def fake_drive(*_args, **_kwargs):
                    if drive_error is not None:
                        raise drive_error
                    with open(channel_path + ".consumer_done", "w", encoding="utf-8"):
                        pass
                    return 2

                with (
                    mock.patch.dict(os.environ, {"DISAGG_REF_CHANNEL": channel_path}),
                    mock.patch(
                        "specforge.training.disaggregated._mooncake_store",
                        return_value=store,
                    ),
                    mock.patch("specforge.training.assembly._load_input_tools"),
                    mock.patch("specforge.training.model_loading.resolve_draft_config"),
                    mock.patch(
                        "specforge.training.disaggregated._producer_capture_metadata",
                        return_value=([1, 2], 8, 32, 32, None, None),
                    ),
                    mock.patch(
                        "specforge.inference.adapters.server_capture."
                        "SGLangServerCaptureAdapter"
                    ),
                    mock.patch(
                        "specforge.launch.build_disagg_online_producer",
                        return_value=([], fake_drive),
                    ),
                    mock.patch(
                        "specforge.runtime.data_plane.feature_store."
                        "drain_feature_store_removals"
                    ),
                ):
                    run = _build_online(
                        cfg,
                        algorithm=resolved.algorithm,
                        topology=None,
                        build_model_bundle=mock.Mock(),
                        prepare_prompts=lambda *_args, **_kwargs: [prompt],
                        optimizer_factory=mock.Mock(),
                        training_runtime=lambda _cfg: reference_runtime(),
                        logger=None,
                    )
                    if drive_error is None:
                        self.assertEqual(run.run(), 2)
                    else:
                        with self.assertRaisesRegex(RuntimeError, "drive exploded"):
                            run.run()
                store.close.assert_called_once_with()

    def test_online_usp_consumer_scales_accumulation_and_wires_sample_transform(self):
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace

        from specforge.application import resolve_run

        resolved = resolve_run(
            Config.model_validate(
                {
                    "draft": "specforge/config/draft/presets/qwen3-8b-dspark.yaml",
                    "model": {"target_model_path": "target"},
                    "data": {"train_data_path": "prompts.jsonl", "max_length": 64},
                    "training": {
                        "role": "consumer",
                        "max_steps": 3,
                        "batch_size": 1,
                        "accumulation_steps": 2,
                        "attention_backend": "usp",
                        "sp_ulysses_size": 4,
                        "sp_ring_size": 1,
                    },
                    "deployment": {
                        "mode": "disaggregated",
                        "trainer": {"nnodes": 1, "nproc_per_node": 4},
                        "disaggregated": {
                            "control_dir": "/tmp/online-usp/control",
                            "backend": "mooncake",
                            "server_urls": ["http://127.0.0.1:30000"],
                        },
                    },
                }
            )
        )
        topology = Topology(
            rank=2,
            world_size=4,
            local_rank=2,
            tp_size=1,
            sp_ulysses_size=4,
            sp_ring_size=1,
        )
        store = mock.Mock()
        bundle = SimpleNamespace(model=object(), target_head=None, strategy_kwargs={})
        fake_trainer = _FakeTrainer(fit_step=3)
        with (
            mock.patch.dict(
                os.environ, {"DISAGG_REF_CHANNEL": "/tmp/online-usp/refs.jsonl"}
            ),
            mock.patch(
                "specforge.training.disaggregated._mooncake_store", return_value=store
            ),
            mock.patch(
                "specforge.launch.build_disagg_online_consumer",
                return_value=fake_trainer,
            ) as consumer_builder,
        ):
            run = _build_online(
                resolved.config,
                algorithm=resolved.algorithm,
                topology=topology,
                build_model_bundle=lambda _cfg: bundle,
                prepare_prompts=mock.Mock(),
                optimizer_factory=mock.Mock(),
                training_runtime=lambda _cfg: reference_runtime(),
                logger=None,
            )
            self.assertEqual(run.run(), 3)
        store.close.assert_called_once_with()
        consumer_kw = consumer_builder.call_args.kwargs
        self.assertEqual(consumer_kw["accumulation_steps"], 8)
        self.assertTrue(callable(consumer_kw["per_sample_transform"]))

        from specforge.training.disaggregated import _mooncake_store

        with (
            mock.patch.dict(
                os.environ,
                {"MOONCAKE_PROTOCOL": "rdma", "DISAGG_RECEIVE_BUFFERS": "cuda"},
            ),
            self.assertRaisesRegex(
                ValueError, "receive_buffers=cuda.*sequence parallelism"
            ),
        ):
            _mooncake_store(resolved.config, retain_on_release=True)

        with TemporaryDirectory() as tmpdir:
            channel_path = os.path.join(tmpdir, "refs.jsonl")
            bad_producer = resolve_run(
                Config.model_validate(
                    {
                        "draft": "specforge/config/draft/presets/qwen3-8b-dspark.yaml",
                        "model": {"target_model_path": "target"},
                        "data": {"train_data_path": "prompts.jsonl", "max_length": 64},
                        "training": {
                            "role": "producer",
                            "max_steps": 4,
                            "batch_size": 1,
                            "attention_backend": "usp",
                            "sp_ulysses_size": 4,
                            "sp_ring_size": 1,
                        },
                        "deployment": {
                            "mode": "disaggregated",
                            "trainer": {"nnodes": 1, "nproc_per_node": 1},
                            "disaggregated": {
                                "control_dir": tmpdir,
                                "backend": "mooncake",
                                "server_urls": ["http://127.0.0.1:30000"],
                            },
                        },
                    }
                )
            )
            with (
                mock.patch.dict(os.environ, {"DISAGG_REF_CHANNEL": channel_path}),
                mock.patch(
                    "specforge.training.disaggregated._mooncake_store"
                ) as store_fn,
                self.assertRaisesRegex(
                    ValueError, "divisible by draft sequence parallel"
                ),
            ):
                _build_online(
                    bad_producer.config,
                    algorithm=bad_producer.algorithm,
                    topology=None,
                    build_model_bundle=mock.Mock(),
                    prepare_prompts=mock.Mock(),
                    optimizer_factory=mock.Mock(),
                    training_runtime=lambda _cfg: reference_runtime(),
                    logger=None,
                )
            store_fn.assert_not_called()
            self.assertFalse(os.path.exists(channel_path + ".producer_claim"))

    def test_training_run_delegates_to_the_one_trainer_entry(self):
        trainer = _FakeTrainer(fit_step=3)
        self.assertEqual(TrainingRun(trainer=trainer).run(), 3)
        self.assertEqual(trainer.fit_calls, 1)

    def test_trainer_cannot_be_bypassed_by_an_executor(self):
        trainer = _FakeTrainer(fit_step=4)
        with self.assertRaisesRegex(ValueError, "exactly one trainer or executor"):
            TrainingRun(trainer=trainer, execute=lambda: 4)

    def test_consumer_hooks_wrap_the_one_trainer_entry_in_order(self):
        events = []
        trainer = _FakeTrainer(fit_step=4, events=events)
        run = TrainingRun(
            trainer=trainer,
            on_success=lambda step: events.append(f"success:{step}"),
            on_failure=lambda exc: events.append(f"failure:{exc}"),
            on_finally=lambda: events.append("finally"),
        )
        self.assertEqual(run.run(), 4)
        self.assertEqual(events, ["fit", "success:4", "finally"])

    def test_consumer_failure_hook_precedes_cleanup(self):
        events = []
        error = RuntimeError("fit failed")
        trainer = _FakeTrainer(error=error, events=events)
        run = TrainingRun(
            trainer=trainer,
            on_success=lambda step: events.append(f"success:{step}"),
            on_failure=lambda exc: events.append(f"failure:{exc}"),
            on_finally=lambda: events.append("finally"),
        )
        with self.assertRaises(RuntimeError) as raised:
            run.run()
        self.assertIs(raised.exception, error)
        self.assertEqual(events, ["fit", "failure:fit failed", "finally"])

    def test_producer_result_does_not_require_a_trainer(self):
        self.assertEqual(TrainingRun(execute=lambda: 7).run(), 7)

    def test_missing_lifecycle_fails_loudly(self):
        with self.assertRaisesRegex(ValueError, "exactly one trainer or executor"):
            TrainingRun()

    def test_producer_executor_cannot_take_trainer_hooks(self):
        with self.assertRaisesRegex(ValueError, "hooks belong to trainer-bearing"):
            TrainingRun(execute=lambda: 1, on_finally=lambda: None)

    def test_mooncake_quarantine_budget_comes_from_typed_runtime(self):
        cfg = Config.model_validate(
            {
                "model": {"target_model_path": "t"},
                "draft": encode_config(draft_config()),
                "data": {"hidden_states_path": "/features"},
                "runtime": {"feature_store_max_quarantined_bytes": 1234},
            }
        )
        feature_store = object()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "MOONCAKE_METADATA_SERVER": "http://metadata",
                    "MOONCAKE_MASTER_SERVER_ADDR": "127.0.0.1:50051",
                },
                clear=False,
            ),
            mock.patch(
                "specforge.runtime.data_plane.mooncake_store.MooncakeFeatureStore",
                return_value=feature_store,
            ) as constructor,
        ):
            self.assertIs(_mooncake_store(cfg), feature_store)

        self.assertEqual(constructor.call_args.kwargs["max_quarantined_bytes"], 1234)

    def test_disaggregated_producer_requires_fresh_attempt_path(self):
        import tempfile

        path = os.path.join(tempfile.mkdtemp(prefix="attempt_"), "refs.jsonl")
        _claim_fresh_control_path(path, (".closed", ".failed"))
        with self.assertRaisesRegex(ValueError, "new attempt-specific path"):
            _claim_fresh_control_path(path, (".closed", ".failed"))

    def test_online_fresh_attempt_rejects_stale_control_records(self):
        import tempfile

        for suffix, value in (
            (".consumer_quantum", "8"),
            (".schedule.json", '{"total_steps": 8}'),
        ):
            with self.subTest(suffix=suffix):
                path = os.path.join(
                    tempfile.mkdtemp(prefix="attempt_control_"),
                    "refs.jsonl",
                )
                with open(path + suffix, "w", encoding="utf-8") as stream:
                    stream.write(value)
                with self.assertRaisesRegex(ValueError, suffix.removeprefix(".")):
                    _claim_fresh_control_path(path, _ONLINE_CONTROL_SUFFIXES)

    def test_disaggregated_assembly_failure_notifies_the_peer(self):
        import tempfile

        for role, suffix in (
            ("producer", ".failed"),
            ("consumer", ".consumer_failed"),
        ):
            with self.subTest(role=role):
                root = tempfile.mkdtemp(prefix=f"assembly_{role}_")
                channel = os.path.join(root, "refs.jsonl")
                cfg = Config.model_validate(
                    {
                        "draft": "specforge/config/draft/presets/qwen3-8b-eagle3.yaml",
                        "model": {
                            "target_model_path": "t",
                        },
                        "data": {"prompts_path": "/prompts.jsonl"},
                        "training": {
                            "role": role,
                            "max_steps": 1,
                        },
                        "deployment": _disaggregated_deployment(root),
                    }
                )

                def fail_during_assembly(*_args, claim_token=None, **_kwargs):
                    if role == "producer":
                        _claim_fresh_control_path(
                            channel, (".failed",), claim_token=claim_token
                        )
                    raise RuntimeError("assembly exploded")

                with (
                    mock.patch.dict(
                        os.environ, {"DISAGG_REF_CHANNEL": channel}, clear=False
                    ),
                    mock.patch(
                        "specforge.training.disaggregated._build_online",
                        side_effect=fail_during_assembly,
                    ),
                ):
                    with self.assertRaisesRegex(RuntimeError, "assembly exploded"):
                        build_disaggregated_run(
                            cfg,
                            algorithm=ALGORITHM,
                            topology=None if role == "producer" else Topology(),
                            build_model_bundle=mock.Mock(),
                            prepare_prompts=mock.Mock(),
                            optimizer_factory=mock.Mock(),
                            training_runtime=lambda _cfg: reference_runtime(),
                            logger=mock.Mock(),
                        )

                with open(channel + suffix, encoding="utf-8") as stream:
                    self.assertIn("RuntimeError: assembly exploded", stream.read())

    def test_consumer_preflight_fails_before_opening_store_or_waiting(self):
        import tempfile

        for mode in ("offline", "online"):
            with self.subTest(mode=mode):
                root = tempfile.mkdtemp(prefix=f"preflight_{mode}_")
                control = os.path.join(root, "control")
                cfg = Config.model_validate(
                    {
                        "model": {"target_model_path": "t"},
                        "draft": encode_config(draft_config()),
                        "data": (
                            {"hidden_states_path": "/features"}
                            if mode == "offline"
                            else {"prompts_path": "/prompts.jsonl"}
                        ),
                        "training": {"role": "consumer"},
                        "deployment": _disaggregated_deployment(root),
                    }
                )
                env_name = (
                    "DISAGG_MANIFEST" if mode == "offline" else "DISAGG_REF_CHANNEL"
                )
                build_model_bundle = mock.Mock()
                preflight = mock.Mock(side_effect=ImportError("liger missing"))
                with (
                    mock.patch.dict(os.environ, {env_name: control}),
                    mock.patch(
                        "specforge.training.disaggregated._mooncake_store"
                    ) as store,
                    mock.patch(
                        "specforge.runtime.data_plane.streaming_ref_channel."
                        "StreamingRefChannel"
                    ) as channel,
                    mock.patch("specforge.training.disaggregated._wait_for") as wait,
                    mock.patch(
                        "specforge.training.disaggregated._read_online_total_steps"
                    ) as read_total_steps,
                    self.assertRaisesRegex(ImportError, "liger missing"),
                ):
                    build_disaggregated_run(
                        cfg,
                        algorithm=ALGORITHM,
                        topology=Topology(),
                        build_model_bundle=build_model_bundle,
                        prepare_prompts=mock.Mock(),
                        optimizer_factory=mock.Mock(),
                        training_runtime=lambda _cfg: reference_runtime(),
                        logger=mock.Mock(),
                        preflight_model_bundle=preflight,
                    )
                preflight.assert_called_once_with(cfg)
                store.assert_not_called()
                channel.assert_not_called()
                wait.assert_not_called()
                read_total_steps.assert_not_called()
                build_model_bundle.assert_not_called()
                with open(control + ".consumer_failed", encoding="utf-8") as stream:
                    self.assertIn("ImportError: liger missing", stream.read())

    def test_disaggregated_run_preflights_the_resolved_draft_kernels(self):
        cfg = Config.model_validate(
            {
                "model": {"target_model_path": "t"},
                "draft": encode_config(draft_config()),
                "data": {"hidden_states_path": "/features"},
                "training": {"role": "consumer"},
                "deployment": _disaggregated_deployment("/shared/attempt"),
            }
        )
        with (
            mock.patch(
                "specforge.training.disaggregated.build_disaggregated_run"
            ) as build,
            mock.patch(
                "specforge.training.model_loading.preflight_draft_kernels"
            ) as preflight,
        ):
            from specforge.training.assembly import build_training_run

            build_training_run(cfg, algorithm=ALGORITHM, topology=Topology())
            build.call_args.kwargs["preflight_model_bundle"](cfg)
        preflight.assert_called_once_with(cfg, algorithm=ALGORITHM)

    def test_training_without_a_topology_is_refused(self):
        from specforge.training.assembly import build_training_run

        cfg = Config.model_validate(
            {
                "model": {"target_model_path": "t"},
                "draft": encode_config(draft_config()),
                "data": {"hidden_states_path": "/features"},
            }
        )
        with self.assertRaisesRegex(ValueError, "topology"):
            build_training_run(cfg, algorithm=ALGORITHM)

    def test_a_topology_that_disagrees_with_the_recipe_is_refused(self):
        from specforge.distributed import Topology
        from specforge.training.assembly import build_training_run

        cfg = Config.model_validate(
            {
                "model": {"target_model_path": "t"},
                "draft": encode_config(draft_config()),
                "data": {"hidden_states_path": "/features"},
            }
        )
        # Four ranks laid out for Ulysses 2, for a recipe that asks for none.
        with self.assertRaisesRegex(ValueError, "configures"):
            build_training_run(
                cfg,
                algorithm=ALGORITHM,
                topology=Topology(world_size=4, sp_ulysses_size=2),
            )

    def test_failed_claim_does_not_poison_an_existing_attempt(self):
        import tempfile

        root = tempfile.mkdtemp(prefix="assembly_foreign_")
        channel = os.path.join(root, "refs.jsonl")
        with open(channel + ".producer_claim", "w", encoding="utf-8") as stream:
            stream.write("pid=999999\n")
        cfg = Config.model_validate(
            {
                "model": {"target_model_path": "t"},
                "draft": encode_config(draft_config()),
                "data": {"prompts_path": "/prompts.jsonl"},
                "training": {
                    "role": "producer",
                    "max_steps": 1,
                },
                "deployment": _disaggregated_deployment(root),
            }
        )
        with (
            mock.patch.dict(os.environ, {"DISAGG_REF_CHANNEL": channel}, clear=False),
            mock.patch(
                "specforge.training.disaggregated._build_online",
                side_effect=RuntimeError("claim rejected"),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "claim rejected"):
                build_disaggregated_run(
                    cfg,
                    algorithm=ALGORITHM,
                    topology=None,
                    build_model_bundle=mock.Mock(),
                    prepare_prompts=mock.Mock(),
                    optimizer_factory=mock.Mock(),
                    training_runtime=lambda _cfg: reference_runtime(),
                    logger=mock.Mock(),
                )
        self.assertFalse(os.path.exists(channel + ".failed"))

    def test_same_pid_container_cannot_poison_live_producer_channel(self):
        import tempfile

        root = tempfile.mkdtemp(prefix="assembly_same_pid_")
        channel = os.path.join(root, "refs.jsonl")
        # Live container A holds the claim with the same PID as container B.
        _claim_fresh_control_path(channel, _ONLINE_CONTROL_SUFFIXES)
        cfg = Config.model_validate(
            {
                "model": {"target_model_path": "t"},
                "draft": encode_config(draft_config()),
                "data": {"prompts_path": "/prompts.jsonl"},
                "training": {"role": "producer", "max_steps": 1},
                "deployment": _disaggregated_deployment(root),
            }
        )
        with mock.patch.dict(os.environ, {"DISAGG_REF_CHANNEL": channel}, clear=False):
            with self.assertRaisesRegex(ValueError, "existing attempt"):
                build_disaggregated_run(
                    cfg,
                    algorithm=ALGORITHM,
                    topology=None,
                    build_model_bundle=mock.Mock(),
                    prepare_prompts=mock.Mock(),
                    optimizer_factory=mock.Mock(),
                    training_runtime=lambda _cfg: reference_runtime(),
                    logger=mock.Mock(),
                )
        self.assertFalse(os.path.exists(channel + ".failed"))

    def test_interrupted_producer_claim_leaves_no_empty_claim(self):
        import tempfile

        root = tempfile.mkdtemp(prefix="claim_atomic_")
        channel = os.path.join(root, "refs.jsonl")
        with (
            mock.patch(
                "specforge.training.disaggregated.os.fsync",
                side_effect=KeyboardInterrupt("sigterm during claim"),
            ),
            self.assertRaises(KeyboardInterrupt),
        ):
            _claim_fresh_control_path(channel, _ONLINE_CONTROL_SUFFIXES)
        self.assertEqual(os.listdir(root), [])
        # A replacement producer can immediately claim the path cleanly.
        token = _claim_fresh_control_path(channel, _ONLINE_CONTROL_SUFFIXES)
        with open(channel + ".producer_claim", encoding="utf-8") as stream:
            self.assertEqual(stream.read().strip(), token)

    def test_online_assembly_failure_closes_acquired_feature_store(self):
        import tempfile

        root = tempfile.mkdtemp(prefix="online_assembly_close_")
        channel = os.path.join(root, "refs.jsonl")
        cfg = Config.model_validate(
            {
                "model": {"target_model_path": "t"},
                "draft": encode_config(draft_config()),
                "data": {"prompts_path": "/prompts.jsonl"},
                "training": {"role": "producer", "max_steps": 1},
                "deployment": _disaggregated_deployment(root),
            }
        )
        fake_store = mock.Mock()
        with (
            mock.patch.dict(os.environ, {"DISAGG_REF_CHANNEL": channel}, clear=False),
            mock.patch(
                "specforge.training.disaggregated._mooncake_store",
                return_value=fake_store,
            ),
            mock.patch(
                "specforge.training.assembly._load_input_tools",
                return_value=mock.Mock(),
            ),
            mock.patch(
                "specforge.training.model_loading.resolve_draft_config",
                return_value=draft_config(),
            ),
            self.assertRaisesRegex(ValueError, "no prompts satisfy"),
        ):
            build_disaggregated_run(
                cfg,
                algorithm=ALGORITHM,
                topology=None,
                build_model_bundle=mock.Mock(),
                prepare_prompts=mock.Mock(return_value=[]),
                optimizer_factory=mock.Mock(),
                training_runtime=lambda _cfg: reference_runtime(),
                logger=mock.Mock(),
            )
        fake_store.close.assert_called_once_with()
        with open(channel + ".failed", encoding="utf-8") as stream:
            self.assertIn("no prompts satisfy", stream.read())


class TestCliLifecycle(unittest.TestCase):
    def test_worker_sigterm_unwinds_cleanup_before_restoring_handlers(self):
        managed = [signal.SIGINT, signal.SIGTERM]
        if hasattr(signal, "SIGHUP"):
            managed.append(signal.SIGHUP)
        originals = {signum: object() for signum in managed}
        current = dict(originals)
        cleanup_observations = []

        def set_signal(signum, handler):
            previous = current[signum]
            current[signum] = handler
            return previous

        with (
            mock.patch("specforge.cli.signal.signal", side_effect=set_signal),
            self.assertRaises(_WorkerTermination) as raised,
        ):
            with _worker_signal_unwind():
                try:
                    current[signal.SIGTERM](signal.SIGTERM, None)
                finally:
                    cleanup_observations.append(dict(current))

        self.assertEqual(signal.SIGTERM, raised.exception.signum)
        self.assertEqual(
            {signum: signal.SIG_IGN for signum in managed},
            cleanup_observations[0],
        )
        self.assertEqual(originals, current)

    def test_capture_only_producer_does_not_import_distributed_cuda_runtime(self):
        cfg = Config.model_validate(
            {
                "draft": "specforge/config/draft/presets/qwen3-8b-eagle3.yaml",
                "model": {
                    "target_model_path": "target",
                    "target_backend": "sglang",
                },
                "data": {"train_data_path": "train.jsonl"},
                "training": {
                    "role": "producer",
                    "total_steps": 1,
                },
                "deployment": _disaggregated_deployment(
                    "/shared/attempt",
                    server_urls=("http://capture",),
                ),
            }
        )
        run = mock.Mock()
        run.run.return_value = 3
        assembly = types.ModuleType("specforge.training.assembly")
        assembly.build_training_run = mock.Mock(return_value=run)
        accelerate = types.ModuleType("accelerate")
        accelerate_utils = types.ModuleType("accelerate.utils")
        accelerate_utils.set_seed = mock.Mock()
        accelerate.utils = accelerate_utils

        with mock.patch.dict(
            sys.modules,
            {
                "accelerate": accelerate,
                "accelerate.utils": accelerate_utils,
                "specforge.distributed": None,
                "specforge.training.assembly": assembly,
            },
        ):
            self.assertEqual(_train(bind_run(cfg, ALGORITHM)), 3)

        assembly.build_training_run.assert_called_once_with(
            cfg,
            algorithm=ALGORITHM,
            topology=None,
        )
        run.run.assert_called_once_with()

    def test_world_size_matches_the_configured_parallel_topology(self):
        local = Config.model_validate(
            {
                "model": {"target_model_path": "t"},
                "draft": encode_config(draft_config()),
                "data": {"hidden_states_path": "/features"},
                "training": {
                    "attention_backend": "usp",
                    "batch_size": 1,
                    "sp_ulysses_size": 2,
                },
            }
        )
        _validate_world_size(local, 2)
        with self.assertRaisesRegex(ValueError, "divisible"):
            _validate_world_size(local, 3)

        consumer = Config.model_validate(
            {
                "model": {"target_model_path": "t"},
                "draft": encode_config(draft_config()),
                "data": {"prompts_path": "/prompts.jsonl"},
                "training": {
                    "role": "consumer",
                    "total_steps": 10,
                },
                "deployment": _disaggregated_deployment("/shared/attempt"),
            }
        )
        _validate_world_size(consumer, 8)

    def test_direct_invocation_bootstraps_one_process_rendezvous(self):
        rendezvous = mock.MagicMock()
        rendezvous.__enter__.return_value.getsockname.return_value = (
            "127.0.0.1",
            32123,
        )
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch("specforge.cli.socket.socket", return_value=rendezvous),
        ):
            _bootstrap_single_process_env()
            self.assertEqual(os.environ["RANK"], "0")
            self.assertEqual(os.environ["WORLD_SIZE"], "1")
            self.assertEqual(os.environ["LOCAL_RANK"], "0")
            self.assertEqual(os.environ["MASTER_ADDR"], "127.0.0.1")
            self.assertEqual(os.environ["MASTER_PORT"], "32123")

    def test_partial_distributed_environment_fails_loudly(self):
        with mock.patch.dict(os.environ, {"RANK": "0"}, clear=True):
            with self.assertRaisesRegex(ValueError, "environment is incomplete"):
                _bootstrap_single_process_env()

    def test_export_dispatches_through_shared_cli(self):
        with mock.patch("specforge.export.model.export_draft") as export:
            status = main(
                [
                    "export",
                    "--checkpoint",
                    "checkpoint",
                    "--output-dir",
                    "exported",
                    "--target-model",
                    "target",
                ]
            )
        self.assertEqual(status, 0)
        self.assertEqual(export.call_args.args, ("checkpoint", "exported"))
        self.assertEqual(export.call_args.kwargs["target_model"], "target")

    def test_retired_export_options_are_usage_errors(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            status = main(
                [
                    "export",
                    "--to",
                    "hf",
                    "--checkpoint",
                    "checkpoint",
                    "--output-dir",
                    "exported",
                ]
            )
        self.assertEqual(status, 2)
        self.assertIn("No such option", stderr.getvalue())

    def test_main_returns_usage_status_instead_of_exiting(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            self.assertEqual(main(["train"]), 2)
        self.assertIn("--config", stderr.getvalue())

        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            self.assertEqual(main(["-h"]), 0)
        for command in ("train", "export", "benchmark"):
            self.assertIn(command, stdout.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
