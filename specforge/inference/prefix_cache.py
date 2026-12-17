"""Bounded deterministic estimate for radix reuse in online text capture."""

from __future__ import annotations

import logging
import random
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import takewhile
from typing import Any

logger = logging.getLogger(__name__)

_SAMPLE_COUNT = 512
_HISTORY_TOKENS = 64 * 1024
_MIN_REUSE_FRACTION = 0.05


@dataclass(frozen=True)
class PrefixCacheAutoPlan:
    """Sampled prompt token sequences and routing layout for one endpoint."""

    sampled_token_ids: tuple[tuple[int, ...], ...]
    endpoint: int
    num_endpoints: int
    lease: int

    def __post_init__(self) -> None:
        if self.num_endpoints < 1 or not 0 <= self.endpoint < self.num_endpoints:
            raise ValueError(
                f"invalid endpoint {self.endpoint} for {self.num_endpoints} endpoints"
            )
        if self.lease < 1:
            raise ValueError(f"lease must be >= 1, got {self.lease}")


def sample_prompt_token_ids(
    prompts: Sequence[Mapping[str, Any]], *, seed: int
) -> tuple[tuple[int, ...], ...]:
    """Sample at most 512 prompt token sequences without replacement."""
    total = len(prompts)
    if not total:
        return ()
    indices = random.Random(seed).sample(range(total), min(_SAMPLE_COUNT, total))
    return tuple(tuple(prompts[index]["payload"]["input_ids"]) for index in indices)


def server_prefix_geometry(info: object) -> tuple[int, int, int]:
    """Extract ``(page_size, num_schedulers, capacity_tokens)`` from ``/server_info``."""
    states = info.get("internal_states") if isinstance(info, Mapping) else None
    if not isinstance(states, list) or not states:
        return 0, 1, 0
    if any(not isinstance(state, Mapping) for state in states):
        return 0, len(states), 0
    sizes = [state.get("spec_capture_prefix_page_size") for state in states]
    capacities = [state.get("spec_capture_prefix_capacity_tokens") for state in states]
    page_size = sizes[0]
    if (
        type(page_size) is not int
        or page_size < 1
        or any(size != page_size for size in sizes)
        or any(type(cap) is not int or cap < page_size for cap in capacities)
    ):
        return 0, len(states), 0
    return page_size, len(states), min(capacities)


def resolve_auto_prefix_cache(
    url: str, info: object, plan: PrefixCacheAutoPlan
) -> bool:
    """Decide whether ``url`` should enable prefix reuse from its ``/server_info``."""
    page_size, replicas, capacity = server_prefix_geometry(info)
    if not page_size:
        return False

    history_limit = min(capacity, _HISTORY_TOKENS)
    history: dict[int, deque[tuple[tuple[int, ...], ...]]] = defaultdict(deque)
    tokens_in_history: dict[int, int] = defaultdict(int)
    tokens = 0
    hit_tokens = 0
    lease = plan.lease
    for i, ids in enumerate(plan.sampled_token_ids):
        round_index, endpoint = divmod(i // lease, plan.num_endpoints)
        if endpoint != plan.endpoint:
            continue
        tokens += len(ids)
        # Prefill keeps the last token outside a radix hit.
        page_count = min(max(len(ids) - 1, 0), history_limit) // page_size
        if not page_count:
            continue
        pages = tuple(
            ids[start : start + page_size]
            for start in range(0, page_count * page_size, page_size)
        )
        scheduler_idx = (round_index * lease + i % lease) % replicas
        previous = history[scheduler_idx]
        shared_pages = max(
            (
                sum(
                    1
                    for _ in takewhile(
                        lambda pair: pair[0] == pair[1], zip(pages, other)
                    )
                )
                for other in previous
            ),
            default=0,
        )
        hit_tokens += shared_pages * page_size
        previous.append(pages)
        tokens_in_history[scheduler_idx] += page_count * page_size
        while tokens_in_history[scheduler_idx] > history_limit:
            tokens_in_history[scheduler_idx] -= len(previous.popleft()) * page_size

    fraction = hit_tokens / tokens if tokens else 0.0
    enabled = fraction >= _MIN_REUSE_FRACTION
    logger.info(
        "Prefix cache auto for %s: %s (page size %d, schedulers %d, "
        "estimated reuse %.2f%%, sampled tokens %d)",
        url,
        "enabled" if enabled else "disabled",
        page_size,
        replicas,
        fraction * 100,
        tokens,
    )
    return enabled


def auto_prefix_cache_modes(
    prompts: Sequence[Mapping[str, Any]],
    server_infos: Sequence[object],
    *,
    lease: int,
    seed: int,
    server_urls: Sequence[str] | None = None,
) -> list[bool]:
    """Evaluate ``resolve_auto_prefix_cache`` across all endpoints."""
    urls = (
        list(server_urls)
        if server_urls is not None
        else [f"endpoint-{i}" for i in range(len(server_infos))]
    )
    if len(urls) != len(server_infos):
        raise ValueError("server_urls and server_infos must have the same length")
    if not server_infos:
        return []
    sampled = (
        sample_prompt_token_ids(prompts, seed=seed)
        if any(server_prefix_geometry(info)[0] for info in server_infos)
        else ()
    )
    return [
        resolve_auto_prefix_cache(
            url,
            info,
            PrefixCacheAutoPlan(
                sampled_token_ids=sampled,
                endpoint=idx,
                num_endpoints=len(server_infos),
                lease=lease,
            ),
        )
        for idx, (url, info) in enumerate(zip(urls, server_infos, strict=True))
    ]
