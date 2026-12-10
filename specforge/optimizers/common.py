# coding=utf-8
# Copyright 2024 The SpecForge team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Shared helpers used by both :mod:`specforge.optimizer` and concrete optimizers."""

from __future__ import annotations

from typing import Any

from torch.distributed.tensor import DTensor


def local_tensor(tensor: Any) -> Any:
    """Return this rank's local shard of a DTensor, or ``tensor`` itself otherwise."""
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def is_no_decay_1d(name: str, ndim: int) -> bool:
    """Return True for ``<2-D`` tensors and bias parameters."""
    return ndim < 2 or name.endswith(".bias") or name == "bias"
