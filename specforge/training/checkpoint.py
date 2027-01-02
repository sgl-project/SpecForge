# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""On-disk checkpoint lifecycle: layout, rotation, best tracking, resume reads.

A checkpoint is ``{run_id}-step{N}/`` under ``output_dir``: ``training_state.pt``
(rank0 shared payload) plus ``training_state_rank{r}.pt`` per rank. FSDP optimizer
and all RNG state are rank-local; replicated DDP optimizer state is stored once
in the shared payload. Run-scoped ``{run_id}-latest``/``{run_id}-best`` links and
``{run_id}.best_meta.json`` sit beside them; multi-rank runs need a shared fs.
"""

from __future__ import annotations

import contextlib
import glob
import json
import logging
import os
import re
import shutil
from typing import Any, Callable, Dict, Iterator, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

STATE_FILE = "training_state.pt"


def unnamed_migration(resume_from: str) -> ValueError:
    """The refusal of an ``fsdp`` checkpoint by a run that names no runtime."""
    return ValueError(
        f"checkpoint {resume_from} was written by training.runtime=fsdp and this "
        "config leaves training.runtime to its default, fsdp2. Set "
        "training.runtime=fsdp to continue on the runtime that wrote it, or "
        "training.runtime=fsdp2 to migrate it: fsdp cannot resume an fsdp2 "
        "checkpoint."
    )


class CheckpointManager:
    def __init__(
        self,
        output_dir: str,
        run_id: str,
        *,
        max_checkpoints: int = 0,
        best_metric: str = "eval/simulated_acc_len",
        best_min_delta: float = 0.0,
    ) -> None:
        self.output_dir = output_dir
        self.run_id = run_id
        self.max_checkpoints = max_checkpoints
        self.best_metric = best_metric
        self.best_min_delta = best_min_delta
        self.best_score: Optional[float] = None
        self.best_step: Optional[int] = None
        self._load_best_meta()

    # -- layout ------------------------------------------------------------
    def checkpoint_dir(self, step: int) -> str:
        return os.path.join(self.output_dir, f"{self.run_id}-step{step}")

    def _state_path(self, ckpt_dir: str) -> str:
        return os.path.join(ckpt_dir, STATE_FILE)

    @staticmethod
    def _rank_file(rank: int) -> str:
        return f"training_state_rank{rank}.pt"

    @property
    def _best_meta_path(self) -> str:
        return os.path.join(self.output_dir, f"{self.run_id}.best_meta.json")

    # -- save --------------------------------------------------------------
    def save(
        self,
        state: Optional[Dict[str, Any]],
        step: int,
        *,
        rank_state: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Write ``step``'s checkpoint atomically across ranks.

        Order of phases (each agreed across ranks via :meth:`_all_ok`):

        1. Rank 0 deletes any on-disk steps >= ``step`` (fork/rollback semantics).
        2. Every rank atomically writes its own ``training_state_rank{r}.pt``.
        3. Only after every rank's shard is durable, rank 0 atomically writes
           ``config.json`` (when present) and ``training_state.pt`` (the sole
           completeness marker readers inspect), then updates
           ``{run_id}-latest`` and rotates old checkpoints.

        Collective: any rank's failure in any phase raises on all ranks, and a
        failed rank shard never leaves ``training_state.pt`` visible to readers.
        """
        ckpt_dir = self.checkpoint_dir(step)

        # Phase 1: rewind stale >= step dirs before any rank recreates them.
        err = ""
        try:
            if self.is_rank0():
                self._rewind(step)
        except Exception as exc:
            err = f"rewind failed: {type(exc).__name__}: {exc}"
        self._all_ok(err)

        # Phase 2: write every rank's shard before rank 0 publishes the commit
        # marker, so a shard failure never exposes a partial checkpoint.
        err = ""
        try:
            os.makedirs(ckpt_dir, exist_ok=True)
            if rank_state is not None:
                self._atomic_save(
                    rank_state,
                    os.path.join(ckpt_dir, self._rank_file(self._rank())),
                )
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        self._all_ok(err)

        # Phase 3 (commit point): every rank's shard is durable; rank 0 writes
        # config.json and training_state.pt, then repoints latest and rotates.
        err = ""
        try:
            if self.is_rank0():
                if state is not None:
                    if "canonical_draft_config" in state:
                        self._atomic_json(
                            state["canonical_draft_config"]
                            | {
                                "specforge_artifact": {
                                    "format": "specforge",
                                    "version": 1,
                                }
                            },
                            os.path.join(ckpt_dir, "config.json"),
                        )
                    # training_state.pt marks a complete checkpoint to readers.
                    self._atomic_save(state, self._state_path(ckpt_dir))
                self._point(f"{self.run_id}-latest", ckpt_dir)
                self._rotate(keep_step=step)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        self._all_ok(err)
        return ckpt_dir

    def _rewind(self, step: int) -> None:
        # Fork semantics: saving step S invalidates on-disk steps >= S, including
        # a best record inside the deleted range.
        stale = sorted(path for s, path in self._step_dirs() if s >= step)
        if stale:
            logger.warning(
                "rewinding checkpoint timeline at step %d: deleting %s",
                step,
                ", ".join(stale),
            )
            for path in stale:
                shutil.rmtree(path)
        if self.best_step is not None and self.best_step >= step:
            self.best_score = None
            self.best_step = None
            best_link = os.path.join(self.output_dir, f"{self.run_id}-best")
            for path in (self._best_meta_path, best_link):
                try:
                    os.remove(path)
                except OSError:
                    pass  # best-effort: reload ignores meta whose step dir is gone

    def _all_ok(self, err: str) -> None:
        # Barrier replacement: every rank learns every rank's outcome, so one
        # rank's FS failure raises everywhere instead of stranding the group.
        if torch.distributed.is_initialized():
            errs = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(errs, err)
        else:
            errs = [err]
        failures = [(r, e) for r, e in enumerate(errs) if e]
        if failures:
            raise RuntimeError(
                "checkpoint save failed: "
                + "; ".join(f"rank {r}: {e}" for r, e in failures)
            )

    # -- best tracking -----------------------------------------------------
    def score(self, eval_metrics: Optional[Dict[str, Any]]) -> Optional[float]:
        """Best-tracking score from an eval-metrics dict; None when absent."""
        s = (eval_metrics or {}).get(self.best_metric)
        return float(s) if s is not None else None

    def is_better(self, eval_metrics: Optional[Dict[str, Any]]) -> bool:
        """Rank-agreed verdict: do these metrics beat the tracked best (higher
        wins, by more than ``best_min_delta``)? False for empty metrics.
        Collective: rank0 decides and broadcasts, so every rank must call it.
        """
        verdict = False
        if self.is_rank0():
            s = self.score(eval_metrics)
            verdict = s is not None and (
                self.best_score is None or s > self.best_score + self.best_min_delta
            )
        return self._bcast_flag(verdict)

    def update_best(self, step: int, eval_metrics: Dict[str, Any]) -> None:
        """Collectively record the best checkpoint after callers gate with ``is_better``."""
        local_error = None
        try:
            score = self.score(eval_metrics)
            if self.is_rank0():
                self._atomic_json(
                    {
                        "run_id": self.run_id,
                        "step": step,
                        "score": score,
                        "metric": self.best_metric,
                        "metrics": eval_metrics,
                    },
                    self._best_meta_path,
                )
                self._point(f"{self.run_id}-best", self.checkpoint_dir(step))
        except BaseException as exc:
            local_error = exc

        world = (
            torch.distributed.get_world_size()
            if torch.distributed.is_initialized()
            else 1
        )
        if world > 1:
            self._sync_rank_error(
                world,
                local_error,
                (
                    None
                    if local_error is None
                    else f"{type(local_error).__name__}: {local_error}"
                ),
                failure_prefix="best checkpoint publication failed",
            )
        elif local_error is not None:
            raise local_error
        self.best_score = score
        self.best_step = step

    def _load_best_meta(self) -> None:
        # Rehydrate so a restart neither rotates away the on-disk best nor lets
        # a worse score overwrite it.
        try:
            with open(self._best_meta_path) as fh:
                meta = json.load(fh)
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            logger.warning(
                "ignoring unreadable best meta %s: %s", self._best_meta_path, exc
            )
            return
        step = meta.get("step")
        score = meta.get("score")
        if (
            meta.get("run_id") != self.run_id
            or meta.get("metric") != self.best_metric
            or not isinstance(step, int)
            or not isinstance(score, (int, float))
            or not os.path.isfile(self._state_path(self.checkpoint_dir(step)))
        ):
            logger.warning(
                "ignoring best meta %s: run_id/metric mismatch, malformed, or its "
                "checkpoint is gone",
                self._best_meta_path,
            )
            return
        self.best_score, self.best_step = float(score), int(step)

    # -- load --------------------------------------------------------------
    def load(self, step: Optional[int] = None, *, map_location="cpu") -> Dict[str, Any]:
        """Load a checkpoint's shared state dict (``latest`` when ``step`` is None)."""
        target = self.checkpoint_dir(step) if step is not None else self.latest_dir()
        if target is None:
            raise FileNotFoundError(f"no checkpoint to load under {self.output_dir}")
        return torch.load(
            self._state_path(target), map_location=map_location, weights_only=False
        )

    @staticmethod
    def _sync_rank_error(
        world: int,
        local_error: Optional[BaseException],
        payload: Any,
        *,
        failure_prefix: str,
        extract_error: Callable[[Any], Optional[str]] = lambda item: item,
    ) -> list[Any]:
        gathered = [None] * world
        torch.distributed.all_gather_object(gathered, payload)
        if local_error is not None and not isinstance(local_error, Exception):
            raise local_error
        failures = [
            (rank, err)
            for rank, item in enumerate(gathered)
            if (err := extract_error(item)) is not None
        ]
        if failures:
            raise RuntimeError(
                f"{failure_prefix}: "
                + "; ".join(f"rank {rank}: {err}" for rank, err in failures)
            ) from local_error
        return gathered

    @classmethod
    def read_resume_state(
        cls,
        path: str,
        *,
        map_location="cpu",
        require_full_state: bool = True,
    ) -> Dict[str, Any]:
        """Read a checkpoint into this rank's resume dict: the shared payload plus
        ``'backend'`` = this rank's ``training_state_rank{r}.pt`` content, passed
        through untouched (``{}`` when absent and ``require_full_state`` is False).
        Accepts a checkpoint dir, its ``training_state.pt``, a ``file://`` URI,
        or an output/run root containing exactly one checkpoint lineage.
        """
        initialized = torch.distributed.is_initialized()
        original_path = path
        local_error: Optional[BaseException] = None
        state = None
        try:
            path = cls.resolve_resume_dir(path)
            loaded = torch.load(
                os.path.join(path, STATE_FILE),
                map_location=map_location,
                weights_only=False,
            )
            if not isinstance(loaded, dict):
                raise ValueError(
                    f"checkpoint {path} shared state must be a dict, got "
                    f"{type(loaded).__name__}"
                )
            state = loaded
        except BaseException as exc:
            local_error = exc

        world = torch.distributed.get_world_size() if initialized else 1
        if initialized and world > 1:
            descriptor = (
                {
                    "error": f"{type(local_error).__name__}: {local_error}",
                    "checkpoint": None,
                    "run_id": None,
                    "global_step": None,
                    "strategy": None,
                }
                if local_error is not None
                else {
                    "error": None,
                    "checkpoint": os.path.basename(path),
                    "run_id": state.get("run_id"),
                    "global_step": state.get("global_step"),
                    "strategy": state.get("strategy"),
                }
            )
            descriptors = cls._sync_rank_error(
                world,
                local_error,
                descriptor,
                failure_prefix=(
                    f"resume checkpoint {original_path!r} is not readable on every rank"
                ),
                extract_error=lambda item: item["error"],
            )
            identities = [
                (
                    item["checkpoint"],
                    item["run_id"],
                    item["global_step"],
                    item["strategy"],
                )
                for item in descriptors
            ]
            if any(identity != identities[0] for identity in identities[1:]):
                raise ValueError(
                    f"resume checkpoint {original_path!r} resolves to different "
                    f"training states across ranks: {descriptors}"
                )
        elif local_error is not None:
            raise local_error
        assert state is not None

        rank = torch.distributed.get_rank() if initialized else 0
        saved_world = state.get("world_size")
        rank_path = os.path.join(path, cls._rank_file(rank))
        rank_error: Optional[BaseException] = None
        try:
            need_full_state = (
                require_full_state and int(state.get("global_step") or 0) > 0
            )
            if os.path.exists(rank_path) and (
                saved_world is None or saved_world == world
            ):
                backend_state = torch.load(
                    rank_path, map_location=map_location, weights_only=False
                )
                if not isinstance(backend_state, dict):
                    raise ValueError(
                        f"checkpoint {path} per-rank state for rank {rank} "
                        f"must be a dict, got {type(backend_state).__name__}"
                    )
                if (
                    backend_state.get("optimizer") is None
                    and "replicated_optimizer_state" in state
                ):
                    backend_state["optimizer"] = state["replicated_optimizer_state"]
                if need_full_state:
                    missing = [
                        field
                        for field in ("optimizer", "rng")
                        if not isinstance(backend_state.get(field), dict)
                    ]
                    if missing:
                        raise ValueError(
                            f"checkpoint {path} per-rank state for rank {rank} "
                            f"is missing required full-state field(s): "
                            f"{', '.join(missing)}"
                        )
                state["backend"] = backend_state
            else:
                state["backend"] = {}
                # step-0 checkpoints may be weights-only without rank shards
                if need_full_state:
                    raise ValueError(
                        f"checkpoint {path} has no usable per-rank state for rank {rank} at "
                        f"world_size={world} (written at world_size={saved_world}): resuming "
                        f"training needs each rank's optimizer/RNG shard — resume at the "
                        f"original world size, or pass require_full_state=False to restore "
                        f"weights and counters only"
                    )
        except BaseException as exc:
            rank_error = exc

        if initialized and world > 1:
            cls._sync_rank_error(
                world,
                rank_error,
                (
                    None
                    if rank_error is None
                    else f"{type(rank_error).__name__}: {rank_error}"
                ),
                failure_prefix=(
                    f"resume checkpoint {original_path!r} could not load "
                    "per-rank state on every rank"
                ),
            )
        elif rank_error is not None:
            raise rank_error
        return state

    @classmethod
    def recorded_runtime(cls, path: str) -> Optional[str]:
        """The runtime that wrote a checkpoint; its tensors stay on disk."""
        state = torch.load(
            os.path.join(cls.resolve_resume_dir(path), STATE_FILE),
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )
        return state.get("runtime")

    @classmethod
    def recorded_state(cls, path: str) -> Dict[str, Any]:
        """The shared payload a checkpoint records; its tensors stay on disk."""
        return torch.load(
            os.path.join(cls.resolve_resume_dir(path), STATE_FILE),
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )

    @classmethod
    def resolve_resume_dir(cls, path: str) -> str:
        from specforge.checkpoint.resolve import resolve_run_directory

        # Pin direct *-latest paths before reading the shared state and rank shard.
        return os.path.realpath(resolve_run_directory(path), strict=True)

    def latest_dir(self) -> Optional[str]:
        """Directory of the newest complete checkpoint, or None."""
        link = os.path.join(self.output_dir, f"{self.run_id}-latest")
        if os.path.islink(link):
            target = os.path.realpath(link)
            if os.path.isfile(self._state_path(target)):
                return target
        step = self._max_step_on_disk()
        return self.checkpoint_dir(step) if step is not None else None

    # -- internals ---------------------------------------------------------
    @staticmethod
    def is_rank0() -> bool:
        return (
            not torch.distributed.is_initialized()
        ) or torch.distributed.get_rank() == 0

    @staticmethod
    def _rank() -> int:
        return torch.distributed.get_rank() if torch.distributed.is_initialized() else 0

    @staticmethod
    def _bcast_flag(flag: bool) -> bool:
        if (
            not torch.distributed.is_available()
            or not torch.distributed.is_initialized()
            or torch.distributed.get_world_size() == 1
        ):
            return bool(flag)
        box = [bool(flag)]
        torch.distributed.broadcast_object_list(box, src=0)
        return bool(box[0])

    @staticmethod
    def _atomic_save(obj: Any, path: str) -> None:
        tmp = path + ".tmp"
        try:
            torch.save(obj, tmp)
            os.replace(tmp, path)
        except BaseException:
            # Best effort: the write's own error is the one to report.
            with contextlib.suppress(OSError):
                os.remove(tmp)
            raise

    @staticmethod
    def _atomic_json(obj: Dict[str, Any], path: str) -> None:
        tmp = path + ".tmp"
        try:
            with open(tmp, "w") as fh:
                json.dump(obj, fh, indent=2)
            os.replace(tmp, path)
        except BaseException:
            # Best effort: the write's own error is the one to report.
            with contextlib.suppress(OSError):
                os.remove(tmp)
            raise

    def _point(self, name: str, ckpt_dir: str) -> None:
        link = os.path.join(self.output_dir, name)
        try:
            if os.path.islink(link):
                os.remove(link)
            elif os.path.isdir(link):
                logger.warning("removing non-symlink %s shadowing checkpoints", link)
                shutil.rmtree(link)
            elif os.path.exists(link):
                logger.warning("removing non-symlink %s shadowing checkpoints", link)
                os.remove(link)
            # Relative target survives relocating output_dir to another mount.
            os.symlink(os.path.basename(ckpt_dir), link)
        except OSError:
            return  # no symlink support: step dirs + best meta stay authoritative

    def _rotate(self, keep_step: int) -> None:
        if self.max_checkpoints <= 0:
            return
        dirs = sorted(self._all_checkpoints())
        for step, path in dirs[: -self.max_checkpoints]:
            if step == self.best_step or step == keep_step:
                continue
            try:
                shutil.rmtree(path)
            except OSError as exc:
                # Never raise between collectives; a leftover dir is harmless.
                logger.warning("rotation could not remove %s: %s", path, exc)

    def _step_dirs(self) -> Iterator[Tuple[int, str]]:
        # Raw {run_id}-step{N} dirs, complete or not (rewind must see both).
        pat = re.compile(rf"^{re.escape(self.run_id)}-step(\d+)$")
        pattern = os.path.join(
            glob.escape(self.output_dir), f"{glob.escape(self.run_id)}-step*"
        )
        for path in glob.glob(pattern):
            m = pat.match(os.path.basename(path))
            if m and os.path.isdir(path):
                yield int(m.group(1)), path

    def _all_checkpoints(self) -> Iterator[Tuple[int, str]]:
        # Only dirs holding STATE_FILE count: a truncated save is never a target.
        for step, path in self._step_dirs():
            if os.path.isfile(self._state_path(path)):
                yield step, path

    def _max_step_on_disk(self) -> Optional[int]:
        steps = [step for step, _ in self._all_checkpoints()]
        return max(steps) if steps else None


__all__ = ["CheckpointManager"]
