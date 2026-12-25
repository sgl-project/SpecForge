"""
Regenerate assistant turns in a JSONL dataset using one or more SGLang servers.

For an output path of train.jsonl, errors and skipped rows go to train_error.jsonl
and train_skipped.jsonl. The sibling train_checkpoint.sqlite3 database holds
completed results awaiting earlier rows.

Resume with the same input order and generation settings. Checkpoints identify
rows by zero-based line number. A fresh run overwrites the outputs and clears
pending results.

Usage:
1. Set up one or more SGLang servers for the target model.

python3 -m sglang.launch_server \
	--model Qwen/Qwen3.5-35B-A3B \
	--mem-fraction-static 0.7 \
	--tp 1 \
	--trust-remote-code \
    --cuda-graph-max-bs 128 \
	--host 0.0.0.0 \
	--port 30000 \
	--dtype bfloat16 \
    --reasoning-parser qwen3


2. Regenerate the dataset using the `regenerate_train_data.py` script.
python scripts/regenerate_train_data.py \
    --model Qwen/Qwen3.5-35B-A3B \
    --concurrency 128 \
    --max-tokens 4096 \
    --server-address localhost:30000 localhost:30010 localhost:30020 localhost:30030 localhost:30040 localhost:30050 localhost:30060 localhost:30070 \
    --temperature 0.8 \
    --input-file-path /data/jiapingW/pr/SpecForge/cache/dataset/opc_train_first_turn.jsonl \
    --output-file-path ./cache/dataset/opc_train_regen_first_turn.jsonl \
    --resume \
    --reasoning save
"""

import argparse
import json
import os
import random
import sqlite3
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Dict, List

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


def validate_regen_input(data: Any) -> str | None:
    """Return why a ShareGPT row cannot be regenerated, or ``None``."""
    if not isinstance(data, dict):
        return "Expected a JSON object"

    return validate_conversation(
        data.get("conversations"),
        error_style="regeneration",
    )


def set_skipped(data: Any, error: str) -> Dict[str, Any]:
    """Mark a dictionary in place or wrap a non-object row for the skipped log."""
    if not isinstance(data, dict):
        return {"status": "skipped", "error": error, "data": data}
    data["status"] = "skipped"
    data["error"] = error
    return data


def resolve_output_paths(source: Path, output: Path):
    """Derive sibling files from the output stem and check for path conflicts."""
    if output.suffix != ".jsonl":
        raise ValueError(f"--output-file-path must end with '.jsonl', got {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    paths = (
        output,
        output.with_name(f"{output.stem}_error.jsonl"),
        output.with_name(f"{output.stem}_skipped.jsonl"),
        output.with_name(f"{output.stem}_checkpoint.sqlite3"),
    )

    # samefile detects hard links, while resolve also handles symlinks to
    # output files that have not yet been created.
    src_path = source.resolve()
    for index, path in enumerate(paths):
        if path.exists() and path.samefile(src_path):
            raise ValueError(
                f"Cannot write output '{path}' because it points to the same file "
                f"as source '{src_path}'. Choose a different --output-file-path."
            )
        for other in paths[:index]:
            if path.resolve() == other.resolve() or (
                path.exists() and other.exists() and path.samefile(other)
            ):
                raise ValueError(
                    f"Cannot write output '{path}' because it points to the same file "
                    f"as another output '{other}'. Choose a different --output-file-path."
                )
    return paths


def count_lines(path: Path) -> int:
    """Count lines without loading the dataset into memory."""
    with open(path, encoding="utf-8") as handle:
        return sum(1 for _ in handle)


def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Re-generate training data using sglang model server"
    )

    # model related arguments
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

    # sampling params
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

    # optimization
    optimization_group = parser.add_argument_group("optimization")
    optimization_group.add_argument(
        "--concurrency",
        type=int,
        default=64,
        help="The number of requests to send to a single server concurrently, the total number of concurrent requests is concurrency * number of server addresses",
    )

    # data related arguments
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
        help="The number of samples to regenerate, if not provided, all samples will be regenerated",
    )
    data_group.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing output file, skip already processed samples",
    )

    # sglang server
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
    # Reasoning effort levels with weights: LOW(4), MEDIUM(4), HIGH(2)
    reasoning_efforts = [
        "low",
        "medium",
        "high",
    ]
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


def build_query_kwargs(args, messages, max_tokens=None):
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

    query_kwargs = dict(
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
    extra_body = {}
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


def call_sglang(
    args,
    server_address: str,
    data: List[Dict[str, Any]],
    max_tokens=None,
) -> str:
    """Regenerate one conversation and return the updated row with its status.

    Each user turn receives a new reply based on the regenerated history.
    Original assistant turns are ignored.
    """
    if OpenAI is None:
        raise ModuleNotFoundError(
            "dataset regeneration requires the OpenAI client; install "
            "SpecForge's data extra with `pip install 'specforge[data]'`"
        ) from _OPENAI_IMPORT_ERROR
    client = OpenAI(base_url=f"http://{server_address}/v1", api_key="None")

    messages = data["conversations"]
    regenerated_messages = []

    if messages[0]["role"] == "assistant":
        data["status"] = "error"
        data["error"] = "Data starts with an assistant message"
        return data

    for message in messages:
        if message["role"] == "system":
            regenerated_messages.append(message)
        elif message["role"] == "assistant":
            continue
        elif message["role"] == "user":
            regenerated_messages.append(message)

            query_kwargs = build_query_kwargs(args, regenerated_messages, max_tokens)

            try:
                resp = client.chat.completions.create(**query_kwargs)
            except Exception as e:
                data["status"] = "error"
                data["error"] = str(e)
                return data
            response_text = resp.choices[0].message.content
            if args.reasoning == "disable" and (
                not isinstance(response_text, str)
                or not response_text.strip()
                or has_think_marker(response_text)
            ):
                return set_skipped(
                    data,
                    "Non-reasoning assistant response is empty or contains a thinking marker",
                )
            resp_msg = {
                "role": "assistant",
                "content": response_text,
            }
            if args.reasoning == "save":
                response_message = resp.choices[0].message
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
                    data["status"] = "error"
                    data["error"] = (
                        "Reasoning generation requires non-empty assistant content "
                        "and reasoning_content"
                    )
                    return data
                if max_tokens is None and (
                    has_think_marker(response_text)
                    or has_think_marker(reasoning_content)
                ):
                    return set_skipped(
                        data,
                        "Reasoning response contains a residual thinking marker",
                    )
                resp_msg["reasoning_content"] = reasoning_content
            regenerated_messages.append(resp_msg)
        else:
            data["status"] = "error"
            data["error"] = f"Invalid message role: {message['role']}"
            return data
    data["conversations"] = regenerated_messages
    data["status"] = "success"
    return data


class ProgressManager:
    """Track requests and persist completed rows in input order.

    Only the dispatch thread uses SQLite and the output streams. Workers
    return results through futures, so slow rows do not block other servers.
    """

    @classmethod
    @contextmanager
    def open(cls, args, addresses, paths, skip_lines):
        """Open the run's files and cancel queued requests on interruption."""
        output, errors, skipped, checkpoint = paths
        mode = "a" if args.resume and skip_lines else "w"
        print(f"File open mode: {mode} ({'append' if mode == 'a' else 'overwrite'})")
        with (
            closing(sqlite3.connect(checkpoint)) as db,
            output.open(mode, encoding="utf-8") as successes,
            errors.open(mode, encoding="utf-8") as failures,
            skipped.open(mode, encoding="utf-8") as skips,
        ):
            manager = cls(args, addresses, db, successes, failures, skips, skip_lines)
            try:
                yield manager
                manager.finish()
            finally:
                manager.executor.shutdown(wait=False, cancel_futures=True)

    def __init__(self, args, addresses, db, successes, failures, skips, skip_lines):
        self.skip_lines = skip_lines
        self.args = args
        self.db = db
        self.output_file_handle = successes
        self.error_file_handle = failures
        self.skipped_file_handle = skips
        self.in_flight = {address: {} for address in addresses}
        self.context_token_sum = 0
        self.context_token_min = None
        self.context_token_max = 0
        self.success_samples = 0
        self.error_samples = 0
        self.skipped_samples = 0
        self.submitted_samples = 0

        # Reuse the rollback journal instead of creating a file per transaction.
        self.db.execute("PRAGMA journal_mode=TRUNCATE")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS pending (idx INTEGER PRIMARY KEY, result TEXT NOT NULL)"
        )
        with self.db:
            if args.resume:
                # An interruption can occur after a JSONL flush but before SQLite cleanup.
                self.db.execute("DELETE FROM pending WHERE idx < ?", (skip_lines,))
            else:
                self.db.execute("DELETE FROM pending")
        self.next_write = skip_lines
        self.submitted_end = skip_lines

        self.executor = ThreadPoolExecutor(
            max_workers=args.concurrency * len(addresses)
        )

    def process(self, index, data):
        """Account for one input row, reusing a pending result when available."""
        invalid_reason = validate_regen_input(data)
        if invalid_reason is None:
            self.submitted_samples += 1
        if not self._is_cached(index):
            if invalid_reason is not None:
                self._stage(index, set_skipped(data, invalid_reason))
            else:
                self._submit(index, data)
        self.submitted_end = index + 1
        self._collect_results()

    def _is_cached(self, index):
        return (
            self.args.resume
            and self.db.execute(
                "SELECT 1 FROM pending WHERE idx = ?", (index,)
            ).fetchone()
            is not None
        )

    def _submit(self, index, data):
        """Refill the least busy server without exceeding its concurrency limit."""
        while all(
            len(active) >= self.args.concurrency for active in self.in_flight.values()
        ):
            self._collect_results(block=True)
        address = min(self.in_flight, key=lambda key: len(self.in_flight[key]))
        future = self.executor.submit(call_sglang, self.args, address, data)
        self.in_flight[address][future] = index

    def finish(self):
        """Drain all outstanding requests before closing the output files."""
        while any(self.in_flight.values()):
            self._collect_results(block=True)

    def _stage(self, index, result):
        """Queue one result in the current transaction for the next collection pass."""
        self.db.execute(
            "INSERT INTO pending VALUES (?, ?)",
            (index, json.dumps(result, ensure_ascii=False)),
        )

    def _collect_results(self, block=False):
        """Checkpoint completed requests, then write consecutive rows up to the first gap.

        When all servers are busy, block=True waits for any request to finish
        so a slow early row cannot prevent other servers from taking work.
        """
        if block:
            wait(
                [f for active in self.in_flight.values() for f in active],
                return_when=FIRST_COMPLETED,
            )
        for active in self.in_flight.values():
            for future in list(active):
                if future.done():
                    self._stage(active.pop(future), future.result())
        self.db.commit()

        self._write_ready_rows()

    def _write_ready_rows(self):
        """Stop at the first missing row so resume can use the combined line count."""
        start = self.next_write
        # A resumed checkpoint can contain rows beyond this run’s sample limit.
        while self.next_write < self.submitted_end:
            row = self.db.execute(
                "SELECT result FROM pending WHERE idx = ?", (self.next_write,)
            ).fetchone()
            if row is None:
                break
            self._write_result(row[0])
            self.next_write += 1
        if self.next_write > start:
            with self.db:
                self.db.execute("DELETE FROM pending WHERE idx < ?", (self.next_write,))

    def _write_result(self, payload):
        """Route one JSON row and update statistics for this run."""
        regen_data = json.loads(payload)
        if regen_data["status"] == "error":
            file_handle = self.error_file_handle
            self.error_samples += 1
        elif regen_data["status"] == "skipped":
            file_handle = self.skipped_file_handle
            self.skipped_samples += 1
        else:
            ctx_len = compute_context_length(regen_data.get("conversations", []))
            self.context_token_sum += ctx_len
            if self.context_token_min is None:
                self.context_token_min = ctx_len
            else:
                self.context_token_min = min(self.context_token_min, ctx_len)
            self.context_token_max = max(self.context_token_max, ctx_len)
            file_handle = self.output_file_handle
            self.success_samples += 1
        file_handle.write(payload + "\n")
        # Flush before deleting the checkpoint so resume can count this row.
        file_handle.flush()

    def print_summary(self):
        """Report new results separately from previously written rows."""
        skip_lines = self.skip_lines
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

        total_processed = (
            self.success_samples + self.error_samples + self.skipped_samples
        )
        if skip_lines > 0:
            print(f"\nResume processing completed!")
            print(f"  Previously processed: {skip_lines}")
            print(
                f"  Newly processed: {total_processed} "
                f"({self.success_samples} success, {self.error_samples} failed, "
                f"{self.skipped_samples} skipped)"
            )
            print(f"  Total: {skip_lines + total_processed}")
        else:
            print(
                f"\nProcessing completed! {self.success_samples} samples regenerated, "
                f"{self.error_samples} samples failed, {self.skipped_samples} samples skipped."
            )


def main():
    """Dispatch conversations concurrently and write results in input order."""
    args = parse_arguments()

    # Validate parameters
    if not (0.0 <= args.temperature <= 1.0):
        raise ValueError("Temperature must be between 0.0 and 1.0")

    if args.max_tokens <= 0:
        raise ValueError("Max tokens must be greater than 0")

    if args.repetition_penalty is not None and args.repetition_penalty <= 0:
        raise ValueError("Repetition penalty must be greater than 0 (1.0 = none)")

    paths = resolve_output_paths(args.input_file_path, args.output_file_path)
    output_file_path, error_file_path, skipped_file_path, checkpoint = paths

    print(f"Configuration:")
    print(f"  Model path: {args.model}")
    print(f"  Max tokens: {args.max_tokens}")
    print(f"  Concurrency: {args.concurrency}")
    print(f"  Temperature: {args.temperature}")
    print(f"  API URL: {args.server_address}")
    print(f"  Input file: {args.input_file_path}")
    print(f"  Output file: {output_file_path}")
    print(f"  Checkpoint: {checkpoint}")
    print(f"  Resume mode: {args.resume}")
    print("-" * 50)
    total_lines = count_lines(args.input_file_path)

    skip_lines = 0

    if args.resume and os.path.exists(output_file_path):
        existing_success = count_lines(output_file_path)
        existing_error = 0
        if os.path.exists(error_file_path):
            existing_error = count_lines(error_file_path)
        existing_skipped = 0
        if os.path.exists(skipped_file_path):
            existing_skipped = count_lines(skipped_file_path)
        # Each processed input row appears in exactly one of the three files.
        # Ordered writes make their combined line count the next input index.
        skip_lines = existing_success + existing_error + existing_skipped
        print(f"Resume mode enabled:")
        print(f"  Found {existing_success} successful samples in output file")
        print(f"  Found {existing_error} error samples in error file")
        print(f"  Found {existing_skipped} skipped samples in skipped file")
        print(f"  Skipping first {skip_lines} input samples")
        print("-" * 50)

        if skip_lines >= total_lines:
            print(f"All {total_lines} samples already processed. Nothing to do.")
            return

    # test all server addresses
    valid_server_addresses = []
    for server_address in args.server_address:
        dummy_data = dict(
            conversations=[{"role": "user", "content": "Hello, how are you?"}]
        )
        result = call_sglang(
            args,
            server_address,
            dummy_data,
            max_tokens=1,
        )
        if result is not None and result.get("status") == "success":
            valid_server_addresses.append(server_address)
        else:
            print(f"Server {server_address} is not available")

    if len(valid_server_addresses) == 0:
        raise ValueError("No server address is available")
    print(
        f"Using {len(valid_server_addresses)} server addresses: {valid_server_addresses}"
    )
    print("-" * 50)

    with (
        args.input_file_path.open(encoding="utf-8") as input_file,
        ProgressManager.open(
            args, valid_server_addresses, paths, skip_lines
        ) as progress,
        closing(tqdm(total=total_lines, desc="Processing", initial=skip_lines)) as pbar,
    ):
        if skip_lines > 0:
            print(f"Skipping {skip_lines} already processed samples...")
            for _ in range(skip_lines):
                next(input_file, None)
            print(f"Resuming from sample {skip_lines + 1}")

        for index, line in enumerate(input_file, start=skip_lines):
            if (
                args.num_samples is not None
                and progress.submitted_samples >= args.num_samples
            ):
                break
            progress.process(index, json.loads(line))
            pbar.update(1)

    progress.print_summary()


if __name__ == "__main__":
    main()
