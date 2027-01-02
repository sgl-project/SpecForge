# coding=utf-8
"""Prompt lifecycle and pending-queue invariants for DataFlowController."""

import unittest

from specforge.runtime.contracts import FeatureSpec, SampleRef
from specforge.runtime.control_plane import DataFlowController


def _sample_ref(sample_id: str, source_task_id: str) -> SampleRef:
    return SampleRef(
        sample_id=sample_id,
        run_id="run",
        source_task_id=source_task_id,
        feature_store_uri=f"mem://store/{sample_id}",
        feature_keys={"input_ids": f"{sample_id}/input_ids"},
        feature_specs={"input_ids": FeatureSpec("input_ids", (1, 4), "int64")},
        strategy="eagle3",
    )


class TestControllerPromptLifecycle(unittest.TestCase):
    def test_fail_prompt_tasks_ignores_unleased_task_after_retry(self):
        """A follow-up failure on an already-requeued task must not orphan it."""
        ctrl = DataFlowController("run", max_prompt_attempts=2)
        ctrl.ingest_prompts(
            [
                {"task_id": "t0", "payload": {"text": "a"}},
                {"task_id": "t1", "payload": {"text": "b"}},
            ]
        )
        ctrl.lease_prompt_tasks("w0", 2)

        # First failure releases t0 back to _prompt_pending with attempt=1.
        ctrl.fail_prompt_tasks("w0", ["t0"], reason="transient", retryable=True)
        # A subsequent batch-level terminal failure (e.g., RolloutWorker seeing
        # a malformed record later in the same results list) must skip t0.
        ctrl.fail_prompt_tasks("w0", ["t0", "t1"], reason="bad_record", retryable=False)

        status = ctrl.status()
        self.assertEqual(status["prompts"], 1)
        self.assertEqual(status["prompts_pending"], 1)
        self.assertEqual(status["prompts_leased"], 0)
        self.assertEqual(status["prompts_failed"], 1)

        [replayed] = ctrl.lease_prompt_tasks("w1", 2)
        self.assertEqual(replayed.task_id, "t0")
        self.assertEqual(replayed.attempt, 1)

    def test_duplicate_retryable_failure_does_not_exhaust_or_orphan_task(self):
        ctrl = DataFlowController("run", max_prompt_attempts=2)
        ctrl.ingest_prompts([{"task_id": "t0", "payload": {"text": "a"}}])
        ctrl.lease_prompt_tasks("w0", 1)

        ctrl.fail_prompt_tasks("w0", ["t0", "t0"], reason="transient", retryable=True)

        status = ctrl.status()
        self.assertEqual(status["prompts"], 1)
        self.assertEqual(status["prompts_pending"], 1)
        self.assertEqual(status["prompts_leased"], 0)
        self.assertEqual(status["prompts_failed"], 0)

        [replayed] = ctrl.lease_prompt_tasks("w1", 1)
        self.assertEqual(replayed.task_id, "t0")
        self.assertEqual(replayed.attempt, 1)

    def test_commit_pending_source_task_removes_pending_entry(self):
        """A late commit for a requeued task must not leave a dangling queue id."""
        ctrl = DataFlowController("run")
        ctrl.ingest_prompts([{"task_id": "t0", "payload": {"text": "a"}}])
        ctrl.lease_prompt_tasks("w0", 1)
        ctrl.fail_prompt_tasks("w0", ["t0"], reason="timeout", retryable=True)

        ref = _sample_ref("s0", "t0")
        self.assertEqual(ctrl.commit_samples("w0", [ref]), [ref])

        status = ctrl.status()
        self.assertEqual(status["prompts"], 0)
        self.assertEqual(status["prompts_pending"], 0)
        self.assertEqual(status["prompts_leased"], 0)
        self.assertEqual(status["prompts_completed"], 1)
        self.assertEqual(ctrl.lease_prompt_tasks("w1", 1), [])

    def test_fail_prompt_tasks_ignores_other_workers_lease(self):
        ctrl = DataFlowController("run")
        ctrl.ingest_prompts([{"task_id": "t0", "payload": {"text": "a"}}])
        ctrl.lease_prompt_tasks("w0", 1)

        ctrl.fail_prompt_tasks("w1", ["t0"], reason="stale", retryable=False)

        status = ctrl.status()
        self.assertEqual(status["prompts"], 1)
        self.assertEqual(status["prompts_leased"], 1)
        self.assertEqual(status["prompts_failed"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
