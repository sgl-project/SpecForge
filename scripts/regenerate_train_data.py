"""
Regenerate assistant turns in a JSONL dataset using one or more SGLang servers.

For an output path of train.jsonl, errors and skipped rows go to train_error.jsonl
and train_skipped.jsonl. The sibling train_checkpoint.sqlite3 database stages
out-of-order completed results awaiting earlier rows.

Architecture:
1. Domain & single-sample generation (``OutputPaths``, ``RegenOutcome``,
   ``call_sglang``): pure request construction, response validation, and
   immutable per-row outcomes.
2. ``ServerPool``: per-endpoint HTTP client reuse, concurrency enforcement, and
   fair least-loaded request scheduling.
3. ``OrderedCheckpointWriter`` & ``RegenerationStats``: in-order direct JSONL
   streaming, out-of-order SQLite staging, input-dataset fingerprint checking on
   ``--resume``, and space reclamation.

Usage:
1. Set up one or more SGLang servers for the target model.

python3 -m sglang.launch_server \
    --model-path Qwen/Qwen3.5-35B-A3B \
    --mem-fraction-static 0.7 \
    --tp 1 \
    --trust-remote-code \
    --cuda-graph-max-bs-decode 128 \
    --host 0.0.0.0 \
    --port 30000 \
    --dtype bfloat16 \
    --reasoning-parser qwen3

2. Regenerate the dataset using the `regenerate_train_data.py` script.

python scripts/regenerate_train_data.py \
    --model Qwen/Qwen3.5-35B-A3B \
    --concurrency 128 \
    --max-tokens 4096 \
    --server-address localhost:30000 localhost:30010 \
    --temperature 0.8 \
    --input-file-path ./cache/dataset/sharegpt_train.jsonl \
    --output-file-path ./cache/dataset/sharegpt_train_regen.jsonl \
    --resume \
    --reasoning save
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sqlite3
import threading
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Tuple

from tqdm import tqdm

try:
    from openai import OpenAI
except ModuleNotFoundError as exc:
    OpenAI = None
    _OPENAI_IMPORT_ERROR = exc
else:
    _OPENAI_IMPORT_ERROR = None

try:
    from scripts.conversation_validation import has_think_marker, validate_conversation
except ModuleNotFoundError:
    from conversation_validation import has_think_marker, validate_conversation

RegenStatus = Literal["success", "error", "skipped"]
_VALID_STATUSES: frozenset[str] = frozenset(("success", "error", "skipped"))
_FINGERPRINT_WINDOW_BYTES = 1024 * 1024

_CLIENT_CACHE_LOCK = threading.Lock()
_ACTIVE_CLIENT_CACHE: Dict[str, Any] | None = None


@dataclass(frozen=True)
class OutputPaths:
    """Resolved primary, error, skipped, and checkpoint paths for one run."""

    output: Path
    error: Path
    skipped: Path
    checkpoint: Path

    def __iter__(self) -> Iterator[Path]:
        yield self.output
        yield self.error
        yield self.skipped
        yield self.checkpoint


@dataclass(frozen=True)
class RegenOutcome:
    """Immutable result of processing a single input dataset row."""

    status: RegenStatus
    record: Dict[str, Any]

    @classmethod
    def from_record(cls, record: Dict[str, Any]) -> RegenOutcome:
        status = record["status"]
        if status not in _VALID_STATUSES:
            raise ValueError(
                f"Regeneration record status must be one of {sorted(_VALID_STATUSES)}, "
                f"got {status!r}"
            )
        return cls(status=status, record=record)

    def to_json(self) -> str:
        return json.dumps(self.record, ensure_ascii=False)

    @classmethod
    def from_json(cls, payload: str) -> RegenOutcome:
        return cls.from_record(json.loads(payload))


@dataclass
class RegenerationStats:
    """Aggregated outcome counters and token-length metrics for a run."""

    skip_lines: int = 0
    success_samples: int = 0
    error_samples: int = 0
    skipped_samples: int = 0
    context_token_sum: int = 0
    context_token_min: int | None = None
    context_token_max: int = 0

    @property
    def newly_processed(self) -> int:
        return self.success_samples + self.error_samples + self.skipped_samples

    def record(self, outcome: RegenOutcome) -> None:
        if outcome.status == "error":
            self.error_samples += 1
        elif outcome.status == "skipped":
            self.skipped_samples += 1
        else:
            conversations = outcome.record["conversations"]
            ctx_len = compute_context_length(conversations)
            self.context_token_sum += ctx_len
            if self.context_token_min is None:
                self.context_token_min = ctx_len
            else:
                self.context_token_min = min(self.context_token_min, ctx_len)
            self.context_token_max = max(self.context_token_max, ctx_len)
            self.success_samples += 1

    def print_summary(self) -> None:
        """Report newly written results separately from previously flushed rows."""
        print("\nProcessing completed!")
        if self.success_samples > 0:
            avg_len = self.context_token_sum / self.success_samples
            print("Context length statistics (token count over conversations):")
            print(f"Number of successful examples: {self.success_samples}")
            print(f"Shortest context length: {self.context_token_min}")
            print(f"Longest context length: {self.context_token_max}")
            print(f"Average context length: {avg_len:.2f}")
        else:
            print("No successful examples to compute context length statistics.")

        total_new = self.newly_processed
        if self.skip_lines > 0:
            print("\nResume processing completed!")
            print(f"  Previously processed: {self.skip_lines}")
            print(
                f"  Newly processed: {total_new} "
                f"({self.success_samples} success, {self.error_samples} failed, "
                f"{self.skipped_samples} skipped)"
            )
            print(f"  Total: {self.skip_lines + total_new}")
        else:
            print(
                f"\nProcessing completed! {self.success_samples} samples regenerated, "
                f"{self.error_samples} samples failed, "
                f"{self.skipped_samples} samples skipped."
            )


def validate_regen_input(data: Any) -> str | None:
    """Return why a ShareGPT row cannot be regenerated, or ``None``."""
    if not isinstance(data, dict):
        return "Expected a JSON object"

    return validate_conversation(
        data.get("conversations"),
        error_style="regeneration",
    )


def set_skipped(data: Any, error: str) -> Dict[str, Any]:
    """Build a skipped record from a dictionary or wrap a non-object row."""
    if not isinstance(data, dict):
        return {"status": "skipped", "error": error, "data": data}
    return {**data, "status": "skipped", "error": error}


def resolve_output_paths(source: Path, output: Path) -> OutputPaths:
    """Derive sibling files from the output stem and reject any path collisions."""
    source = Path(source)
    output = Path(output)
    if output.suffix != ".jsonl":
        raise ValueError(f"--output-file-path must end with '.jsonl', got {output}")

    resolved = OutputPaths(
        output=output,
        error=output.with_name(f"{output.stem}_error.jsonl"),
        skipped=output.with_name(f"{output.stem}_skipped.jsonl"),
        checkpoint=output.with_name(f"{output.stem}_checkpoint.sqlite3"),
    )
    paths = tuple(resolved)

    src_resolved = source.resolve()
    source_exists = source.exists()
    for index, path in enumerate(paths):
        path_resolved = path.resolve()
        if path_resolved == src_resolved or (
            source_exists and path.exists() and path.samefile(source)
        ):
            raise ValueError(
                f"Cannot write output '{path}' because it points to the same file "
                f"as source '{src_resolved}'. Choose a different --output-file-path."
            )
        for other in paths[:index]:
            if path_resolved == other.resolve() or (
                path.exists() and other.exists() and path.samefile(other)
            ):
                raise ValueError(
                    f"Cannot write output '{path}' because it points to the same file "
                    f"as another output '{other}'. Choose a different --output-file-path."
                )
    return resolved


def count_lines(path: Path) -> int:
    """Count lines without loading the dataset into memory."""
    with open(path, encoding="utf-8") as handle:
        return sum(1 for _ in handle)


def compute_dataset_fingerprint(path: Path) -> str:
    """Compute a bounded-I/O content SHA-256 fingerprint for ``--resume`` checks."""
    size = path.stat().st_size
    hasher = hashlib.sha256()
    hasher.update(f"v1;size={size}\0".encode("ascii"))
    window = _FINGERPRINT_WINDOW_BYTES
    with path.open("rb") as stream:
        if size <= 3 * window:
            while chunk := stream.read(window):
                hasher.update(chunk)
        else:
            for offset in (0, (size - window) // 2, size - window):
                stream.seek(offset)
                sample = stream.read(window)
                hasher.update(f"@{offset}:{len(sample)}\0".encode("ascii"))
                hasher.update(sample)
    return hasher.hexdigest()


def verify_source_fingerprint(db: sqlite3.Connection, source_fingerprint: str) -> None:
    """Check the recorded input, allowing legacy checkpoints without metadata."""
    if not db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='checkpoint_meta'"
    ).fetchone():
        return
    row = db.execute(
        "SELECT value FROM checkpoint_meta WHERE key = 'source_fingerprint'"
    ).fetchone()
    if row is not None and row[0] != source_fingerprint:
        raise ValueError(
            "Input file content changed across --resume; start a fresh run "
            "without --resume or restore the original input file."
        )


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Re-generate training data using sglang model server"
    )

    model_group = parser.add_argument_group("model")
    model_group.add_argument("--model", type=str, required=True)
    model_group.add_argument(
        "--reasoning",
        choices=["none", "save", "disable"],
        default="none",
        help=(
            "Reasoning mode: 'none' for standard models, 'save' to store "
            "reasoning_content, or 'disable' to disable thinking via extra_body"
        ),
    )
    model_group.add_argument(
        "--is-gpt-oss",
        action="store_true",
        help="Whether the model is a GPT-OSS model",
    )

    sampling_params_group = parser.add_argument_group("sampling parameters")
    sampling_params_group.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Temperature for sglang model server",
    )
    sampling_params_group.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Nucleus sampling top_p",
    )
    sampling_params_group.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Top-k sampling value sent via extra_body",
    )
    sampling_params_group.add_argument(
        "--repetition-penalty",
        type=float,
        default=None,
        help=(
            "Multiplicative repetition penalty (1.0 = none), sent via extra_body "
            "as the server's repetition_penalty sampling parameter"
        ),
    )
    sampling_params_group.add_argument(
        "--presence-penalty",
        type=float,
        default=None,
        help="Additive OpenAI presence_penalty (0.0 = none)",
    )
    sampling_params_group.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="Maximum number of tokens (default: 4096)",
    )

    optimization_group = parser.add_argument_group("optimization")
    optimization_group.add_argument(
        "--concurrency",
        type=int,
        default=64,
        help=(
            "The number of requests to send to a single server concurrently, the "
            "total number of concurrent requests is concurrency * number of "
            "server addresses"
        ),
    )

    data_group = parser.add_argument_group("data")
    data_group.add_argument(
        "--input-file-path", type=Path, required=True, help="Path to the input file"
    )
    data_group.add_argument(
        "--output-file-path",
        type=Path,
        required=True,
        help="Path to the regenerated .jsonl file",
    )
    data_group.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help=(
            "The number of samples to regenerate, if not provided, all samples "
            "will be regenerated"
        ),
    )
    data_group.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing output file, skip already processed samples",
    )

    server_group = parser.add_argument_group("sglang server")
    server_group.add_argument(
        "--server-address",
        type=str,
        nargs="+",
        help="Server address and port for sglang model server",
    )
    return parser.parse_args()


def get_random_reasoning_effort() -> str:
    """Get a random reasoning effort level for the model with weighted probabilities."""
    # usage example: https://huggingface.co/openai/gpt-oss-20b/discussions/28
    reasoning_efforts = ["low", "medium", "high"]
    weights = [4, 4, 2]
    return random.choices(reasoning_efforts, weights=weights, k=1)[0]


def compute_context_length(conversations: List[Dict[str, Any]]) -> int:
    """Estimate context length by counting whitespace-separated words in text parts."""
    length = 0
    for message in conversations:
        content = message.get("content")
        if isinstance(content, str):
            length += len(content.split())
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    text = part.get("text")
                    if isinstance(text, str):
                        length += len(text.split())
    return length


def build_query_kwargs(args, messages, max_tokens=None) -> Dict[str, Any]:
    """Build chat completion arguments without modifying the saved conversation."""
    effective_max_tokens = max_tokens if max_tokens is not None else args.max_tokens

    query_messages = messages
    if args.reasoning == "save":
        # Keep reasoning in the output but omit it from later turns sent to the model.
        query_messages = []
        for message in messages:
            query_message = dict(message)
            if query_message.get("role") == "assistant":
                query_message.pop("reasoning_content", None)
            query_messages.append(query_message)

    query_kwargs: Dict[str, Any] = dict(
        model=args.model,
        messages=query_messages,
        max_tokens=effective_max_tokens,
        temperature=args.temperature,
        stream=False,
    )
    if args.top_p is not None:
        query_kwargs["top_p"] = args.top_p
    if args.presence_penalty is not None:
        query_kwargs["presence_penalty"] = args.presence_penalty
    extra_body: Dict[str, Any] = {}
    if args.top_k is not None:
        extra_body["top_k"] = args.top_k
    if args.repetition_penalty is not None:
        # Not an OpenAI field; SGLang and vLLM read it from the request body.
        extra_body["repetition_penalty"] = args.repetition_penalty
    if args.reasoning in ("disable", "save"):
        # Most chat templates read enable_thinking; SGLang's DeepSeek-V4.1 renderer reads thinking.
        thinking = args.reasoning == "save"
        extra_body["chat_template_kwargs"] = {
            "enable_thinking": thinking,
            "thinking": thinking,
        }
    if extra_body:
        query_kwargs["extra_body"] = extra_body
    if args.is_gpt_oss:
        query_kwargs["reasoning_effort"] = get_random_reasoning_effort()
    return query_kwargs


class OpenAIClientPool:
    """Thread-safe per-endpoint ``OpenAI`` client pool for one regeneration run."""

    @classmethod
    @contextmanager
    def activate(cls) -> Iterator[OpenAIClientPool]:
        global _ACTIVE_CLIENT_CACHE
        pool = cls()
        with _CLIENT_CACHE_LOCK:
            previous = _ACTIVE_CLIENT_CACHE
            _ACTIVE_CLIENT_CACHE = pool._clients
        try:
            yield pool
        finally:
            with _CLIENT_CACHE_LOCK:
                _ACTIVE_CLIENT_CACHE = previous
            pool.close()

    def __init__(self) -> None:
        self._clients: Dict[str, Any] = {}

    def close(self) -> None:
        for client in self._clients.values():
            client.close()
        self._clients.clear()


def _get_openai_client(server_address: str):
    if OpenAI is None:
        raise ModuleNotFoundError(
            "dataset regeneration requires the OpenAI client; install "
            "SpecForge's data extra with `pip install 'specforge[data]'`"
        ) from _OPENAI_IMPORT_ERROR
    with _CLIENT_CACHE_LOCK:
        cache = _ACTIVE_CLIENT_CACHE
        if cache is None:
            return OpenAI(base_url=f"http://{server_address}/v1", api_key="None")
        client = cache.get(server_address)
        if client is None:
            client = OpenAI(base_url=f"http://{server_address}/v1", api_key="None")
            cache[server_address] = client
        return client


def call_sglang(
    args,
    server_address: str,
    data: Dict[str, Any],
    max_tokens: int | None = None,
) -> Dict[str, Any]:
    """Regenerate one conversation and return a new row dict with its status.

    Each user turn receives a new reply based on the regenerated history.
    Original assistant turns are ignored.
    """
    client = _get_openai_client(server_address)
    result = dict(data)
    messages = result["conversations"]
    regenerated_messages: List[Dict[str, Any]] = []

    if messages[0]["role"] == "assistant":
        result["status"] = "error"
        result["error"] = "Data starts with an assistant message"
        return result

    for message in messages:
        role = message["role"]
        if role == "system":
            regenerated_messages.append(message)
        elif role == "assistant":
            continue
        elif role == "user":
            regenerated_messages.append(message)
            query_kwargs = build_query_kwargs(args, regenerated_messages, max_tokens)

            try:
                resp = client.chat.completions.create(**query_kwargs)
                if not resp.choices:
                    result["status"] = "error"
                    result["error"] = "Server returned no completion choices"
                    return result
                response_message = resp.choices[0].message
            except Exception as exc:
                result["status"] = "error"
                result["error"] = str(exc)
                return result

            response_text = response_message.content
            if args.reasoning == "disable" and (
                not isinstance(response_text, str)
                or not response_text.strip()
                or has_think_marker(response_text)
            ):
                return set_skipped(
                    result,
                    "Non-reasoning assistant response is empty or contains a thinking marker",
                )
            resp_msg: Dict[str, Any] = {
                "role": "assistant",
                "content": response_text,
            }
            if args.reasoning == "save":
                reasoning_content = getattr(response_message, "reasoning_content", None)
                if reasoning_content is None:
                    model_extra = getattr(response_message, "model_extra", None)
                    if isinstance(model_extra, dict):
                        reasoning_content = model_extra.get("reasoning_content")
                if max_tokens is None and (
                    not isinstance(response_text, str)
                    or not response_text.strip()
                    or not isinstance(reasoning_content, str)
                    or not reasoning_content.strip()
                ):
                    result["status"] = "error"
                    result["error"] = (
                        "Reasoning generation requires non-empty assistant content "
                        "and reasoning_content"
                    )
                    return result
                if max_tokens is None and (
                    has_think_marker(response_text)
                    or has_think_marker(reasoning_content)
                ):
                    return set_skipped(
                        result,
                        "Reasoning response contains a residual thinking marker",
                    )
                resp_msg["reasoning_content"] = reasoning_content
            regenerated_messages.append(resp_msg)
        else:
            result["status"] = "error"
            result["error"] = f"Invalid message role: {role}"
            return result

    result["conversations"] = regenerated_messages
    result["status"] = "success"
    return result


class ServerPool:
    """Manage worker threads and least-loaded request scheduling across servers.

    Completely decoupled from SQLite and output files so scheduling policies,
    client pooling, and concurrency enforcement can evolve and be tested in
    isolation.
    """

    @classmethod
    @contextmanager
    def open(
        cls,
        addresses: Sequence[str],
        *,
        per_server_concurrency: int,
        worker: Callable[[str, Dict[str, Any]], RegenOutcome],
    ) -> Iterator[ServerPool]:
        pool = cls(
            addresses,
            per_server_concurrency=per_server_concurrency,
            worker=worker,
        )
        try:
            yield pool
        finally:
            pool.close()

    def __init__(
        self,
        addresses: Sequence[str],
        *,
        per_server_concurrency: int,
        worker: Callable[[str, Dict[str, Any]], RegenOutcome],
    ) -> None:
        unique_addresses = tuple(dict.fromkeys(addresses))
        if not unique_addresses:
            raise ValueError("ServerPool requires at least one server address")
        if per_server_concurrency <= 0:
            raise ValueError(
                f"per_server_concurrency must be positive, got {per_server_concurrency}"
            )
        self.addresses = unique_addresses
        self.per_server_concurrency = per_server_concurrency
        self._worker = worker
        self._in_flight: Dict[str, Dict[Future[RegenOutcome], int]] = {
            address: {} for address in unique_addresses
        }
        self._cursor = 0
        self._executor = ThreadPoolExecutor(
            max_workers=per_server_concurrency * len(unique_addresses)
        )

    def has_capacity(self) -> bool:
        return any(
            len(active) < self.per_server_concurrency
            for active in self._in_flight.values()
        )

    def has_in_flight(self) -> bool:
        return any(self._in_flight.values())

    def in_flight_count(self, address: str) -> int:
        return len(self._in_flight[address])

    def select_server(self) -> str:
        """Select the server with fewest active requests, rotating ties fairly."""
        count = len(self.addresses)
        ordered = [
            self.addresses[(self._cursor + offset) % count] for offset in range(count)
        ]
        chosen = min(ordered, key=lambda addr: len(self._in_flight[addr]))
        if len(self._in_flight[chosen]) >= self.per_server_concurrency:
            raise RuntimeError("No server has free concurrency capacity")
        self._cursor = (self.addresses.index(chosen) + 1) % count
        return chosen

    def submit(self, index: int, row: Dict[str, Any]) -> str:
        address = self.select_server()
        future = self._executor.submit(self._worker, address, row)
        self._in_flight[address][future] = index
        return address

    def collect_done(self, *, block: bool = False) -> List[Tuple[int, RegenOutcome]]:
        """Harvest completed futures, optionally blocking until at least one finishes."""
        if block and self.has_in_flight():
            wait(
                [future for active in self._in_flight.values() for future in active],
                return_when=FIRST_COMPLETED,
            )
        completed: List[Tuple[int, RegenOutcome]] = []
        for active in self._in_flight.values():
            for future in list(active):
                if future.done():
                    outcome = future.result()
                    index = active.pop(future)
                    completed.append((index, outcome))
        return completed

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


class OrderedCheckpointWriter:
    """Persist regeneration outcomes in strict input order with SQLite staging.

    In-order completions stream directly to JSONL with zero SQLite writes.
    Out-of-order completions waiting behind an unfinished earlier row are
    staged in SQLite so interrupted runs preserve completed work.
    """

    @classmethod
    @contextmanager
    def open(
        cls,
        paths: OutputPaths,
        *,
        resume: bool,
        skip_lines: int,
        source_fingerprint: str | None = None,
        on_progress: Callable[[int], None] | None = None,
    ) -> Iterator[OrderedCheckpointWriter]:
        paths.output.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if resume and skip_lines > 0 else "w"
        print(f"File open mode: {mode} ({'append' if mode == 'a' else 'overwrite'})")
        with (
            closing(sqlite3.connect(paths.checkpoint)) as db,
            paths.output.open(mode, encoding="utf-8") as successes,
            paths.error.open(mode, encoding="utf-8") as failures,
            paths.skipped.open(mode, encoding="utf-8") as skips,
        ):
            writer = cls(
                db=db,
                output_handle=successes,
                error_handle=failures,
                skipped_handle=skips,
                resume=resume,
                skip_lines=skip_lines,
                source_fingerprint=source_fingerprint,
                on_progress=on_progress,
            )
            yield writer
            writer.finalize()

    def __init__(
        self,
        *,
        db: sqlite3.Connection,
        output_handle,
        error_handle,
        skipped_handle,
        resume: bool,
        skip_lines: int,
        source_fingerprint: str | None = None,
        on_progress: Callable[[int], None] | None = None,
    ) -> None:
        self.db = db
        self._handles = {
            "success": output_handle,
            "error": error_handle,
            "skipped": skipped_handle,
        }
        self.resume = resume
        self.stats = RegenerationStats(skip_lines=skip_lines)
        self.next_write = skip_lines
        self.submitted_end = skip_lines
        self._on_progress = on_progress
        self._had_staged_deletes = False

        self.db.execute("PRAGMA journal_mode=TRUNCATE")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS pending "
            "(idx INTEGER PRIMARY KEY, result TEXT NOT NULL)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS checkpoint_meta "
            "(key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        with self.db:
            if resume:
                if source_fingerprint is not None:
                    verify_source_fingerprint(self.db, source_fingerprint)
                deleted = self.db.execute(
                    "DELETE FROM pending WHERE idx < ?", (skip_lines,)
                ).rowcount
                if deleted > 0:
                    self._had_staged_deletes = True
            else:
                deleted = self.db.execute("DELETE FROM pending").rowcount
                if deleted > 0:
                    self._had_staged_deletes = True
                self.db.execute("DELETE FROM checkpoint_meta")
            if source_fingerprint is not None:
                self.db.execute(
                    "INSERT OR IGNORE INTO checkpoint_meta VALUES ('source_fingerprint', ?)",
                    (source_fingerprint,),
                )

        self._staged_count: int = self.db.execute(
            "SELECT COUNT(*) FROM pending"
        ).fetchone()[0]

    def is_cached(self, index: int) -> bool:
        if not self.resume or self._staged_count == 0:
            return False
        return (
            self.db.execute("SELECT 1 FROM pending WHERE idx = ?", (index,)).fetchone()
            is not None
        )

    def advance_submitted(self, end_index: int) -> None:
        if end_index > self.submitted_end:
            self.submitted_end = end_index

    def mark_reused(self, index: int) -> None:
        """Advance past a row already staged in SQLite from an interrupted run."""
        self.advance_submitted(index + 1)
        self.record_completed(())
        if self._on_progress is not None:
            self._on_progress(1)

    def record_completed(
        self,
        items: Sequence[Tuple[int, RegenOutcome]],
        *,
        submitted_end: int | None = None,
    ) -> None:
        """Write contiguous ready rows directly and stage only out-of-order rows."""
        if submitted_end is not None:
            self.advance_submitted(submitted_end)

        batch_by_idx: Dict[int, RegenOutcome] = {idx: outcome for idx, outcome in items}
        flushed_from_db = 0

        while self.next_write < self.submitted_end:
            in_memory = batch_by_idx.pop(self.next_write, None)
            if in_memory is not None:
                self._write_outcome(in_memory, in_memory.to_json())
                self.next_write += 1
                continue
            if self._staged_count == 0:
                break
            row = self.db.execute(
                "SELECT result FROM pending WHERE idx = ?", (self.next_write,)
            ).fetchone()
            if row is None:
                break
            payload = row[0]
            self._write_outcome(RegenOutcome.from_json(payload), payload)
            self.next_write += 1
            self._staged_count -= 1
            flushed_from_db += 1

        if flushed_from_db > 0 or batch_by_idx:
            with self.db:
                if flushed_from_db > 0:
                    self.db.execute(
                        "DELETE FROM pending WHERE idx < ?", (self.next_write,)
                    )
                    self._had_staged_deletes = True
                if batch_by_idx:
                    self.db.executemany(
                        "INSERT INTO pending VALUES (?, ?)",
                        [
                            (idx, outcome.to_json())
                            for idx, outcome in sorted(batch_by_idx.items())
                        ],
                    )
                    self._staged_count += len(batch_by_idx)

        if items and self._on_progress is not None:
            self._on_progress(len(items))

    def finalize(self) -> None:
        """Flush remaining contiguous rows and reclaim SQLite disk space when clean."""
        self.record_completed(())
        if self.next_write == self.submitted_end and self._staged_count > 0:
            # Drop stale rows beyond this run's --num-samples cap after completion.
            with self.db:
                self.db.execute("DELETE FROM pending")
            self._staged_count = 0
            self._had_staged_deletes = True
        if self._staged_count == 0 and self._had_staged_deletes:
            self.db.execute("VACUUM")
            self._had_staged_deletes = False

    def _write_outcome(self, outcome: RegenOutcome, payload: str) -> None:
        self.stats.record(outcome)
        handle = self._handles[outcome.status]
        handle.write(payload + "\n")
        handle.flush()


def _probe_servers(args) -> List[str]:
    valid_server_addresses: List[str] = []
    for server_address in dict.fromkeys(args.server_address):
        dummy_data = {
            "conversations": [{"role": "user", "content": "Hello, how are you?"}]
        }
        result = call_sglang(args, server_address, dummy_data, max_tokens=1)
        if result["status"] == "success":
            valid_server_addresses.append(server_address)
        else:
            print(f"Server {server_address} is not available")
    if not valid_server_addresses:
        raise ValueError("No server address is available")
    return valid_server_addresses


def main() -> None:
    """Dispatch conversations concurrently and write results in input order."""
    args = parse_arguments()

    if not (0.0 <= args.temperature <= 1.0):
        raise ValueError("Temperature must be between 0.0 and 1.0")
    if args.max_tokens <= 0:
        raise ValueError("Max tokens must be greater than 0")
    if args.repetition_penalty is not None and args.repetition_penalty <= 0:
        raise ValueError("Repetition penalty must be greater than 0 (1.0 = none)")
    if args.num_samples is not None and args.num_samples <= 0:
        raise ValueError("--num-samples must be greater than 0")
    if args.concurrency <= 0:
        raise ValueError("--concurrency must be greater than 0")

    paths = resolve_output_paths(args.input_file_path, args.output_file_path)

    print("Configuration:")
    print(f"  Model path: {args.model}")
    print(f"  Max tokens: {args.max_tokens}")
    print(f"  Concurrency: {args.concurrency}")
    print(f"  Temperature: {args.temperature}")
    print(f"  API URL: {args.server_address}")
    print(f"  Input file: {args.input_file_path}")
    print(f"  Output file: {paths.output}")
    print(f"  Checkpoint: {paths.checkpoint}")
    print(f"  Resume mode: {args.resume}")
    print("-" * 50)

    total_lines = count_lines(args.input_file_path)
    source_fingerprint = compute_dataset_fingerprint(args.input_file_path)

    skip_lines = 0
    submitted_samples = 0
    if args.resume and any(
        p.exists() for p in (paths.output, paths.error, paths.skipped)
    ):
        existing_success = count_lines(paths.output) if paths.output.exists() else 0
        existing_error = count_lines(paths.error) if paths.error.exists() else 0
        submitted_samples = existing_success + existing_error
        existing_skipped = 0
        if paths.skipped.exists():
            with paths.skipped.open(encoding="utf-8") as skipped:
                for line in skipped:
                    existing_skipped += 1
                    # Rejected responses retain the valid input that consumed a sample.
                    if (
                        args.num_samples is not None
                        and validate_regen_input(json.loads(line)) is None
                    ):
                        submitted_samples += 1
        skip_lines = existing_success + existing_error + existing_skipped
        print("Resume mode enabled:")
        print(f"  Found {existing_success} successful samples in output file")
        print(f"  Found {existing_error} error samples in error file")
        print(f"  Found {existing_skipped} skipped samples in skipped file")
        print(f"  Skipping first {skip_lines} input samples")
        print("-" * 50)

        if skip_lines >= total_lines or (
            args.num_samples is not None and submitted_samples >= args.num_samples
        ):
            if paths.checkpoint.exists():
                uri = paths.checkpoint.absolute().as_uri() + "?mode=ro"
                with closing(sqlite3.connect(uri, uri=True)) as db:
                    verify_source_fingerprint(db, source_fingerprint)
            print(
                f"Target samples already processed (flushed={skip_lines}). Nothing to do."
            )
            return

    def run_single(address: str, row: Dict[str, Any]) -> RegenOutcome:
        return RegenOutcome.from_record(call_sglang(args, address, row))

    with OpenAIClientPool.activate():
        valid_server_addresses = _probe_servers(args)
        print(
            f"Using {len(valid_server_addresses)} server addresses: "
            f"{valid_server_addresses}"
        )
        print("-" * 50)

        with (
            args.input_file_path.open(encoding="utf-8") as input_file,
            closing(
                tqdm(total=total_lines, desc="Processing", initial=skip_lines)
            ) as pbar,
            OrderedCheckpointWriter.open(
                paths,
                resume=args.resume,
                skip_lines=skip_lines,
                source_fingerprint=source_fingerprint,
                on_progress=pbar.update,
            ) as writer,
            ServerPool.open(
                valid_server_addresses,
                per_server_concurrency=args.concurrency,
                worker=run_single,
            ) as pool,
        ):
            if skip_lines > 0:
                print(f"Skipping {skip_lines} already processed samples...")
                for _ in range(skip_lines):
                    next(input_file, None)
                print(f"Resuming from sample {skip_lines + 1}")

            for index, line in enumerate(input_file, start=skip_lines):
                if (
                    args.num_samples is not None
                    and submitted_samples >= args.num_samples
                ):
                    break

                data = json.loads(line)
                invalid_reason = validate_regen_input(data)
                if invalid_reason is None:
                    submitted_samples += 1

                if writer.is_cached(index):
                    writer.mark_reused(index)
                    writer.record_completed(pool.collect_done(block=False))
                    continue

                if invalid_reason is not None:
                    skipped_outcome = RegenOutcome.from_record(
                        set_skipped(data, invalid_reason)
                    )
                    writer.record_completed(
                        [(index, skipped_outcome)], submitted_end=index + 1
                    )
                    writer.record_completed(pool.collect_done(block=False))
                    continue

                while not pool.has_capacity():
                    writer.record_completed(pool.collect_done(block=True))
                pool.submit(index, data)
                writer.advance_submitted(index + 1)
                writer.record_completed(pool.collect_done(block=False))

            while pool.has_in_flight():
                writer.record_completed(pool.collect_done(block=True))

    writer.stats.print_summary()


if __name__ == "__main__":
    main()
