# coding=utf-8
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in HuggingFace Transformers.
# Portions of this code are adapted from:
#   - https://github.com/EleutherAI/gpt-neox (Apache License 2.0)
#   - https://github.com/huggingface/transformers (Apache License 2.0)
#   - https://github.com/SafeAILab/EAGLE (Apache License 2.0)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import hashlib
import json
import os
import sys
import tempfile
import threading
import uuid
import warnings
from collections import Counter
from collections.abc import Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from numbers import Integral
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
from datasets import Dataset as HFDataset
from datasets import Features
from datasets import Sequence as HFSequence
from datasets import Value
from tqdm import tqdm
from transformers import PreTrainedTokenizer

from .cache import tokenizer_chat_template_hash
from .jsonl import JsonShard, iter_json_shard_records, plan_json_shards
from .loss_mask import normalize_loss_mask_1d
from .parse import (
    DeepSeekV4Parser,
    GeneralParser,
    GLMParser,
    HarmonyParser,
    MuseParser,
    Qwen4Parser,
    ThinkingParser,
    require_right_truncation,
)
from .template import TEMPLATE_REGISTRY, ChatTemplate

# define a type called conversation
Conversation = List[Dict[str, str]]

TOKENIZED_DATASET_FEATURES = Features(
    {
        "input_ids": HFSequence(HFSequence(Value("int64"))),
        "loss_mask": HFSequence(HFSequence(Value("int8"))),
        "attention_mask": HFSequence(HFSequence(Value("int8"))),
    }
)

_PARSER_CLASSES = {
    "general": GeneralParser,
    "thinking": ThinkingParser,
    "deepseek-v4": DeepSeekV4Parser,
    "glm": GLMParser,
    "openai-harmony": HarmonyParser,
    "muse": MuseParser,
    "qwen4": Qwen4Parser,
}


def _resolve_parser_class(chat_template: ChatTemplate):
    parser_cls = _PARSER_CLASSES.get(chat_template.parser_type)
    if parser_cls is None:
        raise ValueError(f"Invalid parser type: {chat_template.parser_type}")
    return parser_cls


def _accepted_dataset_columns(chat_template: ChatTemplate) -> Tuple[str, ...]:
    """Return accepted extra columns as a sorted tuple for deterministic HF closure hashing."""
    return tuple(sorted(_resolve_parser_class(chat_template).accepted_dataset_columns))


def _resolve_dataset_template(
    tokenizer: PreTrainedTokenizer,
    chat_template: Optional[str],
    minimum_valid_tokens: Optional[int],
    loss_mask_filter: Optional[Callable[[Sequence[int]], bool]],
) -> Tuple[ChatTemplate, Tuple[str, ...]]:
    require_right_truncation(tokenizer)
    if minimum_valid_tokens is not None and minimum_valid_tokens < 0:
        raise ValueError("minimum_valid_tokens must be >= 0")
    if loss_mask_filter is not None and not callable(loss_mask_filter):
        raise TypeError("loss_mask_filter must be callable or None")
    if chat_template is None:
        raise ValueError("chat_template must be provided for all dataset types")
    if chat_template not in TEMPLATE_REGISTRY.get_all_template_names():
        raise ValueError(
            f"Chat template {chat_template} not found in TEMPLATE_REGISTRY, "
            "you may need to register it first"
        )
    template: ChatTemplate = TEMPLATE_REGISTRY.get(chat_template)
    return template, _accepted_dataset_columns(template)


def _parse_tools_field(tool_item) -> List[Dict]:
    if tool_item is None:
        return []
    if isinstance(tool_item, list):
        return tool_item
    if isinstance(tool_item, str):
        try:
            parsed = json.loads(tool_item)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON in 'tools' field: {tool_item[:100]!r}"
            ) from exc
        if not isinstance(parsed, list):
            raise ValueError(
                f"'tools' JSON must decode to a list, got {type(parsed).__name__}"
            )
        return parsed
    raise ValueError(
        f"'tools' must be a list or JSON-encoded list, got {type(tool_item).__name__}"
    )


# A tuple: set order would change the dataset cache fingerprint between processes.
_MEDIA_PART_KEYS = (
    "audio",
    "audio_url",
    "image",
    "image_url",
    "input_audio",
    "input_image",
    "video",
    "video_url",
)


def _reject_media_parts(conversation: Conversation) -> Conversation:
    """Refuse media parts and strip Arrow's ``None`` keys from list content.

    Multimodal Jinja templates such as Qwen-VL test ``'image' in content``
    before ``'text' in content``, so leaving Arrow's ``None``-padded media keys
    on a text part would drop its text and render a media placeholder.
    """
    cleaned_messages: Optional[List[Dict[str, Any]]] = None
    for index, message in enumerate(conversation):
        field = "content" if message.get("content") else "value"
        content = message.get(field)
        if not isinstance(content, list):
            if cleaned_messages is not None:
                cleaned_messages.append(message)
            continue
        cleaned_parts: Optional[List[Any]] = None
        for part_idx, part in enumerate(content):
            if not isinstance(part, dict):
                if cleaned_parts is not None:
                    cleaned_parts.append(part)
                continue
            for key in _MEDIA_PART_KEYS:
                # Arrow fills keys that only other rows set with None
                if part.get("type") == key or part.get(key) is not None:
                    raise ValueError(
                        f"message {index} contains {key!r} content, but prompt "
                        "preparation is text-only and would train on its placeholder "
                        "without the media. Remove rows with media from the dataset. "
                        f"Content part: {str(part)[:100]}"
                    )
            if any(value is None for value in part.values()):
                if cleaned_parts is None:
                    cleaned_parts = list(content[:part_idx])
                cleaned_parts.append({k: v for k, v in part.items() if v is not None})
            elif cleaned_parts is not None:
                cleaned_parts.append(part)
        if cleaned_parts is not None:
            if cleaned_messages is None:
                cleaned_messages = list(conversation[:index])
            cleaned_messages.append({**message, field: cleaned_parts})
        elif cleaned_messages is not None:
            cleaned_messages.append(message)
    return conversation if cleaned_messages is None else cleaned_messages


def _resolve_cache_config(
    cache_dir: Optional[Union[str, os.PathLike[str]]],
    cache_key: Optional[str],
) -> bool:
    if cache_dir and cache_key:
        os.makedirs(cache_dir, exist_ok=True)
        return True
    if cache_dir is None and cache_key is None:
        return False
    warnings.warn(
        "cache_dir and cache_key must be provided together to make caching work"
    )
    return False


def _require_int(
    value, message: str, *, min_value: int = 0, max_value: Optional[int] = None
) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or value < min_value
        or (max_value is not None and value >= max_value)
    ):
        raise ValueError(message)
    return int(value)


# ==============================
# This file is for preprocessing the data
# ==============================


# Copied from https://github.com/SafeAILab/EAGLE/blob/main/eagle/traineagle3/cnets.py
def preprocess_conversations(
    tokenizer: PreTrainedTokenizer,
    conversations: Union[List[Conversation], List[str]],
    chat_template: ChatTemplate,
    max_length: int = 2048,
    is_preformatted: bool = False,
    train_only_last_turn: bool = False,
    tools: Optional[List[List[Dict]]] = None,
    **kwargs,
) -> Dict[str, List[torch.Tensor]]:
    """
    Preprocess a batch of ShareGPT style conversations or pre-formatted text.

    Args:
        tokenizer: The tokenizer to use for tokenization.
        conversations: A list of conversations (if is_preformatted=False) or
                      a list of pre-formatted text strings (if is_preformatted=True).
        chat_template: The chat template to use for formatting/identifying spans.
        max_length: The maximum length of the tokenized input.
        is_preformatted: Whether the input is already formatted text strings.
        train_only_last_turn: If True, only the last assistant turn contributes to the loss.
        tools: Optional list of tools information corresponding to each conversation, used for tool-use conversations.

    Returns:
        A dictionary containing:
            - input_ids: List of tokenized input IDs.
            - loss_mask: List of loss masks indicating which tokens should contribute to the loss.
            - attention_mask: List of attention masks.
    """
    results = {"input_ids": [], "loss_mask": [], "attention_mask": []}
    parser = _resolve_parser_class(chat_template)(tokenizer, chat_template)
    if tools is None:
        tools = [[] for _ in range(len(conversations))]
    elif len(tools) != len(conversations):
        raise ValueError(
            f"tools length ({len(tools)}) must match conversations length ({len(conversations)})"
        )
    kwargs_list = [{} for _ in range(len(conversations))]
    for key, value_list in kwargs.items():
        if len(value_list) != len(conversations):
            raise ValueError(
                f"keyword argument {key!r} length ({len(value_list)}) must match "
                f"conversations length ({len(conversations)})"
            )
        for i, value in enumerate(value_list):
            # null: the row never set this column, so the template default applies
            if value is not None:
                kwargs_list[i][key] = value
    for source, tool, kwargs_item in zip(conversations, tools, kwargs_list):
        if not source:
            continue
        if not is_preformatted:
            source = _reject_media_parts(source)
        parsed = parser.parse(
            source,
            max_length,
            preformatted=is_preformatted,
            train_only_last_turn=train_only_last_turn,
            tool=tool,
            **kwargs_item,
        )
        if parsed is None:
            continue
        input_ids, loss_mask = parsed
        results["input_ids"].append(input_ids[None, :])
        results["loss_mask"].append(loss_mask[None, :])
        results["attention_mask"].append(torch.ones_like(loss_mask)[None, :])
    return results


def _tokenize_record(
    record: dict,
    parser,
    *,
    accepted_columns: Tuple[str, ...],
    max_length: int,
    is_preformatted: bool,
    train_only_last_turn: bool,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if is_preformatted:
        if "text" not in record:
            raise ValueError(
                f"Expected 'text' column for is_preformatted=True, but found columns: {list(record.keys())}"
            )
        source = record["text"]
        if not source:
            return None
        return parser.parse(
            source,
            max_length,
            preformatted=True,
            train_only_last_turn=train_only_last_turn,
            tool=[],
        )

    if "conversations" not in record:
        raise ValueError(
            f"Expected 'conversations' column for is_preformatted=False, but found columns: {list(record.keys())}"
        )
    source = record["conversations"]
    if not source:
        return None
    if not isinstance(source, list):
        raise ValueError(
            f"'conversations' must be a list of message dicts, got {type(source).__name__}"
        )
    source = _reject_media_parts(source)
    tool = _parse_tools_field(record.get("tools"))
    template_kwargs = {
        key: record[key]
        for key in accepted_columns
        if key in record and record[key] is not None
    }
    return parser.parse(
        source,
        max_length,
        preformatted=False,
        train_only_last_turn=train_only_last_turn,
        tool=tool,
        **template_kwargs,
    )


@dataclass
class _TokenizerSlotEntry:
    tokenizer: Any
    refcount: int = 0
    payload_path: Optional[str] = None


_FORK_TOKENIZER_STORE: Dict[str, Any] = {}
_TOKENIZER_SLOT_REGISTRY: Dict[str, _TokenizerSlotEntry] = {}
_TOKENIZER_BIND_LOCK = threading.Lock()
_SPAWN_TOKENIZER_ENV_PREFIX = "SPECFORGE_WORKER_TOKENIZER_"


def _uses_fork_multiprocessing() -> bool:
    import multiprocess

    return multiprocess.get_context().get_start_method() == "fork"


def _tokenizer_slot_digest(
    tokenizer: Any, *, cache_key: Optional[str], deterministic: bool
) -> str:
    vocab_size = getattr(tokenizer, "vocab_size", None)
    identity: Dict[str, Any] = {
        "cache_key": cache_key,
        "class": f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}",
        "name_or_path": getattr(tokenizer, "name_or_path", None),
        "vocab_size": vocab_size if isinstance(vocab_size, int) else None,
        "chat_template_hash": tokenizer_chat_template_hash(tokenizer),
    }
    if not deterministic:
        identity["instance_id"] = id(tokenizer)
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode("utf-8")
    ).hexdigest()


@contextmanager
def _bind_worker_tokenizer(
    tokenizer: PreTrainedTokenizer,
    *,
    slot_key: str,
    needs_spawn_file: bool,
):
    """Share ``tokenizer`` with workers without embedding multi-MiB blobs in ``gen_kwargs``.

    On ``fork`` (or single-process execution), workers read the live instance directly
    from ``_FORK_TOKENIZER_STORE`` via copy-on-write memory. On ``spawn`` / ``forkserver``
    cold misses with ``effective_num_proc > 1``, the tokenizer is serialized once to a
    temporary file referenced via environment variable so ``gen_kwargs`` always carries
    only the deterministic ``slot_key`` string—preserving identical cache fingerprints
    across ``num_proc`` values and start methods while skipping ``dill.dump`` on warm
    cache hits. Reference counting under ``_TOKENIZER_BIND_LOCK`` keeps concurrent
    in-process callers sharing ``slot_key`` thread-safe.
    """
    env_key = f"{_SPAWN_TOKENIZER_ENV_PREFIX}{slot_key}"
    with _TOKENIZER_BIND_LOCK:
        entry = _TOKENIZER_SLOT_REGISTRY.get(slot_key)
        if entry is None:
            entry = _TokenizerSlotEntry(tokenizer=tokenizer)
            _TOKENIZER_SLOT_REGISTRY[slot_key] = entry
            _FORK_TOKENIZER_STORE[slot_key] = tokenizer
        entry.refcount += 1
        try:
            if needs_spawn_file and entry.payload_path is None:
                import dill

                fd, payload_path = tempfile.mkstemp(
                    prefix="specforge_tok_", suffix=".dill"
                )
                try:
                    with os.fdopen(fd, "wb") as handle:
                        dill.dump(tokenizer, handle)
                except BaseException:
                    if os.path.exists(payload_path):
                        os.unlink(payload_path)
                    raise
                entry.payload_path = payload_path
                os.environ[env_key] = payload_path
        except BaseException:
            entry.refcount -= 1
            if entry.refcount == 0:
                _TOKENIZER_SLOT_REGISTRY.pop(slot_key, None)
                _FORK_TOKENIZER_STORE.pop(slot_key, None)
            raise

    try:
        yield slot_key
    finally:
        with _TOKENIZER_BIND_LOCK:
            entry.refcount -= 1
            if entry.refcount == 0:
                _TOKENIZER_SLOT_REGISTRY.pop(slot_key, None)
                _FORK_TOKENIZER_STORE.pop(slot_key, None)
                os.environ.pop(env_key, None)
                if entry.payload_path is not None and os.path.exists(
                    entry.payload_path
                ):
                    os.unlink(entry.payload_path)


def _tokenize_json_shards_generator(
    shards: List[JsonShard],
    tokenizer_slot: str,
    chat_template_name: str,
    max_length: int,
    is_preformatted: bool,
    train_only_last_turn: bool,
    minimum_valid_tokens: Optional[int],
    loss_mask_filter: Optional[Callable[[Sequence[int]], bool]],
    cache_key: Optional[str],
):
    del cache_key
    store = sys.modules[__name__].__dict__["_FORK_TOKENIZER_STORE"]
    tokenizer = store.get(tokenizer_slot)
    if tokenizer is None:
        import dill

        payload_path = os.environ[f"{_SPAWN_TOKENIZER_ENV_PREFIX}{tokenizer_slot}"]
        with open(payload_path, "rb") as handle:
            tokenizer = dill.load(handle)
        store[tokenizer_slot] = tokenizer

    template: ChatTemplate = TEMPLATE_REGISTRY.get(chat_template_name)
    accepted_columns = _accepted_dataset_columns(template)
    parser = _resolve_parser_class(template)(tokenizer, template)

    for shard in shards:
        for record in iter_json_shard_records(shard):
            parsed = _tokenize_record(
                record,
                parser,
                accepted_columns=accepted_columns,
                max_length=max_length,
                is_preformatted=is_preformatted,
                train_only_last_turn=train_only_last_turn,
            )
            if parsed is None:
                continue
            input_ids, loss_mask = parsed
            mask_list = loss_mask.tolist()
            if (
                minimum_valid_tokens is not None
                and sum(mask_list) < minimum_valid_tokens
            ):
                continue
            if loss_mask_filter is not None and not loss_mask_filter(mask_list):
                continue
            ids_list = input_ids.tolist()
            yield {
                "input_ids": [ids_list],
                "loss_mask": [mask_list],
                "attention_mask": [[1] * len(mask_list)],
            }


def build_eagle3_dataset_from_jsonl(
    data_path: Union[str, os.PathLike[str]],
    tokenizer: PreTrainedTokenizer,
    chat_template: Optional[str] = None,
    max_length: int = 2048,
    shuffle_seed: Optional[int] = 42,
    num_proc: Optional[int] = 8,
    cache_dir: Optional[Union[str, os.PathLike[str]]] = None,
    cache_key: Optional[str] = None,
    is_preformatted: bool = False,
    train_only_last_turn: bool = False,
    minimum_valid_tokens: Optional[int] = None,
    loss_mask_filter: Optional[Callable[[Sequence[int]], bool]] = None,
    max_records: Optional[int] = None,
) -> HFDataset:
    """Read, parse, tokenize, and filter a conversation JSONL/JSON file in one sharded pass.

    Raw JSON records stay as native Python dicts inside each worker process and
    are never materialized as an intermediate Arrow struct table, avoiding both
    PyArrow cross-chunk schema conflicts on heterogeneous ``tools`` / ``tool_calls``
    and redundant intermediate disk writes.

    Per-record filtering is fused into shard generation before
    ``Dataset.shuffle(seed=shuffle_seed)`` runs on the surviving table, matching
    the post-filter shuffle ordering of :func:`build_eagle3_dataset`.

    Args:
        data_path: Path to a ``.jsonl`` or top-level JSON-array file.
        tokenizer: The tokenizer to use for tokenization.
        chat_template: Registered chat template name used for formatting and
            assistant loss-mask span detection.
        max_length: Maximum tokenized sequence length.
        shuffle_seed: Optional seed applied after filtering via ``Dataset.shuffle``.
        num_proc: Number of worker processes used across byte-range shards.
        cache_dir: Optional directory for persistent Arrow caching (requires ``cache_key``).
        cache_key: Optional deterministic cache key covering data fingerprint and options.
        is_preformatted: If True, reads ready-to-tokenize ``"text"`` strings rather than
            ShareGPT ``"conversations"`` lists.
        train_only_last_turn: If True, supervises only the final assistant turn.
        minimum_valid_tokens: If set, drops samples with fewer trainable tokens.
        loss_mask_filter: Optional algorithm-owned predicate applied after truncation.
        max_records: Optional cap on raw input records read from ``data_path``.

    Returns:
        The tokenized HuggingFace ``Dataset`` formatted as PyTorch tensors.
    """
    from datasets import config as datasets_config
    from datasets import is_caching_enabled
    from datasets.io.generator import GeneratorDatasetInputStream

    _resolve_dataset_template(
        tokenizer, chat_template, minimum_valid_tokens, loss_mask_filter
    )
    use_disk_cache = _resolve_cache_config(cache_dir, cache_key)
    shards = plan_json_shards(data_path, max_records=max_records)
    if not shards:
        empty = HFDataset.from_dict(
            {"input_ids": [], "loss_mask": [], "attention_mask": []},
            features=TOKENIZED_DATASET_FEATURES,
        )
        empty.set_format(type="torch")
        return empty

    effective_num_proc = (
        min(num_proc, len(shards))
        if (num_proc is not None and num_proc > 1 and len(shards) > 1)
        else None
    )
    if effective_num_proc is not None and effective_num_proc > 1:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

    if use_disk_cache:
        print(f"dataset is cached at {os.fspath(cache_dir)} (key={cache_key})")
    else:
        print("dataset is not cached")

    tokenizer_slot = _tokenizer_slot_digest(
        tokenizer,
        cache_key=cache_key if use_disk_cache else None,
        deterministic=use_disk_cache,
    )
    gen_kwargs = {
        "shards": shards,
        "tokenizer_slot": tokenizer_slot,
        "chat_template_name": chat_template,
        "max_length": max_length,
        "is_preformatted": bool(is_preformatted),
        "train_only_last_turn": bool(train_only_last_turn),
        "minimum_valid_tokens": minimum_valid_tokens,
        "loss_mask_filter": loss_mask_filter,
        "cache_key": cache_key if use_disk_cache else None,
    }

    with ExitStack() as stack:
        if use_disk_cache:
            resolved_cache_dir = os.fspath(cache_dir)
        else:
            # Isolate uncached builds in a disposable directory so HF datasets
            # neither leaks Arrow tables into ~/.cache/huggingface/datasets nor
            # serves stale cached rows after equal-length in-place file rewrites.
            resolved_cache_dir = stack.enter_context(
                tempfile.TemporaryDirectory(prefix="specforge_hf_gen_")
            )

        stream = GeneratorDatasetInputStream(
            generator=_tokenize_json_shards_generator,
            gen_kwargs=gen_kwargs,
            features=TOKENIZED_DATASET_FEATURES,
            cache_dir=resolved_cache_dir,
            keep_in_memory=not use_disk_cache,
            num_proc=effective_num_proc,
        )
        warm_cache_hit = (
            use_disk_cache
            and is_caching_enabled()
            and os.path.isfile(
                os.path.join(
                    stream.builder.cache_dir, datasets_config.DATASET_INFO_FILENAME
                )
            )
        )
        needs_spawn_file = (
            not warm_cache_hit
            and effective_num_proc is not None
            and effective_num_proc > 1
            and not _uses_fork_multiprocessing()
        )
        stack.enter_context(
            _bind_worker_tokenizer(
                tokenizer,
                slot_key=tokenizer_slot,
                needs_spawn_file=needs_spawn_file,
            )
        )
        dataset = stream.read()
        if shuffle_seed is not None and len(dataset) > 1:
            dataset = dataset.shuffle(
                seed=shuffle_seed,
                keep_in_memory=not use_disk_cache,
            )

    dataset.set_format(type="torch")
    return dataset


def build_eagle3_dataset(
    dataset: HFDataset,
    tokenizer: PreTrainedTokenizer,
    chat_template: Optional[str] = None,
    max_length: Optional[int] = 2048,
    shuffle_seed: Optional[int] = 42,
    num_proc: Optional[int] = 8,
    cache_dir: Optional[str] = None,
    cache_key: Optional[str] = None,
    is_preformatted: Optional[bool] = False,
    train_only_last_turn: Optional[bool] = False,
    minimum_valid_tokens: Optional[int] = None,
    loss_mask_filter: Optional[Callable[[Sequence[int]], bool]] = None,
) -> HFDataset:
    """
    Build eagle3 dataset from an in-memory or pre-loaded HuggingFace Dataset.

    Args:
        dataset: HF dataset to process.
        tokenizer: The tokenizer to use for tokenization.
        chat_template: The chat template to use for formatting conversations.
                        This includes the system prompt and user/assistant tokens
                        required to delineate different parts of the conversation
                        for loss mask generation.
        max_length: The maximum length of the tokenized input.
        shuffle_seed: The seed for shuffling the dataset.
        num_proc: The number of processes to use for multiprocessing.
        cache_dir: The directory to use for caching the processed dataset.
        cache_key: The key to use for caching the processed dataset.
        is_preformatted: Whether the dataset contains preformatted text of the conversation
                        (e.g. includes system prompt, user and assistant start and end tokens)
                        and doesn't need to have the chat template applied.
                        Note that the chat_template still needs to be specified to determine
                        the assistant spans for loss mask generation.
                        If True, expects "text" column with ready-to-train text.
                        If False, expects "conversations" column with ShareGPT format.
        train_only_last_turn: If True, only the last assistant turn contributes to the loss.
                             Useful for thinking models where history may not contain thoughts.
        minimum_valid_tokens: If set, drops samples with fewer trainable tokens.
        loss_mask_filter: Optional algorithm-owned predicate applied after
                          tokenization and truncation.

    Returns:
        The processed HF dataset.
    """
    template, accepted_columns = _resolve_dataset_template(
        tokenizer, chat_template, minimum_valid_tokens, loss_mask_filter
    )
    original_cols = dataset.column_names

    def preprocess_function(examples):
        if is_preformatted:
            if "text" not in examples:
                raise ValueError(
                    f"Expected 'text' column for is_preformatted=True, but found columns: {list(examples.keys())}"
                )
            processed = preprocess_conversations(
                tokenizer,
                examples["text"],
                template,
                max_length,
                is_preformatted=True,
                train_only_last_turn=train_only_last_turn,
                tools=[[] for _ in range(len(examples["text"]))],
            )
        else:
            if "conversations" not in examples:
                raise ValueError(
                    f"Expected 'conversations' column for is_preformatted=False, but found columns: {list(examples.keys())}"
                )
            conversations = examples["conversations"]
            if "tools" in examples:
                tools = [_parse_tools_field(item) for item in examples["tools"]]
            else:
                tools = [[] for _ in range(len(conversations))]
            # Probe accepted keys before indexing so HF lazy batches never decode
            # unused columns such as Image or Audio features.
            template_kwargs = {
                key: examples[key] for key in accepted_columns if key in examples
            }
            processed = preprocess_conversations(
                tokenizer,
                conversations,
                template,
                max_length,
                is_preformatted=False,
                train_only_last_turn=train_only_last_turn,
                tools=tools,
                **template_kwargs,
            )

        return processed

    use_disk_cache = _resolve_cache_config(cache_dir, cache_key)
    if use_disk_cache:
        load_from_cache_file = True
        cache_file_name = os.path.join(cache_dir, f"{cache_key}.pkl")
        print(f"dataset is cached at {cache_file_name}")
    else:
        load_from_cache_file = False
        cache_file_name = None
        if cache_dir is None and cache_key is None:
            print("dataset is not cached")

    if num_proc is not None and num_proc > 1:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

    dataset = dataset.map(
        preprocess_function,
        batched=True,
        num_proc=num_proc,
        batch_size=1000,
        remove_columns=original_cols,
        load_from_cache_file=load_from_cache_file,
        cache_file_name=cache_file_name,
    )

    if minimum_valid_tokens is not None:
        before_filter = len(dataset)

        def has_minimum_valid_tokens(example):
            loss_mask = example["loss_mask"]
            if isinstance(loss_mask, torch.Tensor):
                valid_tokens = int(loss_mask.sum().item())
            else:
                valid_tokens = sum(
                    int(token)
                    for row in loss_mask
                    for token in (row if isinstance(row, list) else [row])
                )
            return valid_tokens >= minimum_valid_tokens

        dataset = dataset.filter(
            has_minimum_valid_tokens,
            num_proc=num_proc,
            desc=f"Filtering samples with >= {minimum_valid_tokens} trainable tokens",
        )
        print(
            f"Filtered dataset by trainable tokens: {before_filter} -> {len(dataset)}"
        )

    if loss_mask_filter is not None:
        before_filter = len(dataset)

        def has_eligible_loss_mask(example):
            return bool(loss_mask_filter(normalize_loss_mask_1d(example["loss_mask"])))

        dataset = dataset.filter(
            has_eligible_loss_mask,
            num_proc=num_proc,
            desc="Filtering samples by algorithm loss-mask eligibility",
        )
        print(
            f"Filtered dataset by loss-mask eligibility: {before_filter} -> {len(dataset)}"
        )

    if shuffle_seed is not None and len(dataset) > 1:
        dataset = dataset.shuffle(
            seed=shuffle_seed,
            keep_in_memory=not use_disk_cache,
        )

    dataset.set_format(type="torch")
    return dataset


# ==============================
# Vocab Mapping
# ==============================
def _validate_vocab_sizes(
    draft_vocab_size: int,
    target_vocab_size: int,
) -> Tuple[int, int]:
    draft_vocab_size = _require_int(
        draft_vocab_size,
        f"draft_vocab_size must be a positive integer, got {draft_vocab_size!r}",
        min_value=1,
    )
    target_vocab_size = _require_int(
        target_vocab_size,
        f"target_vocab_size must be a positive integer, got {target_vocab_size!r}",
        min_value=1,
    )
    if draft_vocab_size > target_vocab_size:
        raise ValueError(
            f"draft_vocab_size ({draft_vocab_size}) cannot exceed "
            f"target_vocab_size ({target_vocab_size})"
        )
    return draft_vocab_size, target_vocab_size


def resolve_vocab_mapping_cache_path(
    cache_dir: str,
    cache_key: str,
    *,
    target_vocab_size: int,
    draft_vocab_size: int,
) -> Tuple[str, int, int]:
    """Validate vocabulary sizes once and derive the canonical cache path."""
    draft_vocab_size, target_vocab_size = _validate_vocab_sizes(
        draft_vocab_size, target_vocab_size
    )
    return (
        os.path.join(cache_dir, f"{cache_key}.pt"),
        draft_vocab_size,
        target_vocab_size,
    )


def save_vocab_mapping_atomic(
    path: str,
    d2t: torch.Tensor,
    t2d: torch.Tensor,
) -> None:
    """Persist a vocab mapping atomically and remove temp files on failure."""
    cache_dir = os.path.dirname(os.path.abspath(path))
    filename = os.path.basename(path)
    os.makedirs(cache_dir, exist_ok=True)
    temporary_path = os.path.join(
        cache_dir,
        f".{filename}.{os.getpid()}.{uuid.uuid4().hex}.tmp",
    )
    try:
        torch.save({"d2t": d2t, "t2d": t2d}, temporary_path)
        os.replace(temporary_path, path)
    except BaseException:
        if os.path.exists(temporary_path):
            try:
                os.remove(temporary_path)
            except OSError:
                pass
        raise


def _chat_template_text(tokenizer) -> str:
    """Return all chat-template strings attached to a tokenizer."""
    template = getattr(tokenizer, "chat_template", None)
    if isinstance(template, str):
        return template
    if isinstance(template, dict):
        return "\n".join(value for value in template.values() if isinstance(value, str))
    if isinstance(template, list):
        return "\n".join(
            item["template"]
            for item in template
            if isinstance(item, dict) and isinstance(item.get("template"), str)
        )
    return ""


def _valid_token_id(value, target_vocab_size: int) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, Integral):
        return None
    token_id = int(value)
    return token_id if 0 <= token_id < target_vocab_size else None


def get_reserved_token_ids(tokenizer, target_vocab_size: int) -> List[int]:
    """Return special and chat-template added token IDs inside the target vocab.

    ``all_special_ids`` misses control tokens that tokenizers register with
    ``special=False`` (for example Qwen3's ``<tool_call>`` and ``<think>``).
    Include added tokens that actually appear in the chat template, while
    avoiding unused reserved placeholder slots and unrelated added tokens.
    """
    target_vocab_size = _require_int(
        target_vocab_size,
        f"target_vocab_size must be a positive integer, got {target_vocab_size!r}",
        min_value=1,
    )
    reserved = set()
    special_ids = getattr(tokenizer, "all_special_ids", None)
    if special_ids is not None:
        for token_id in special_ids:
            valid_id = _valid_token_id(token_id, target_vocab_size)
            if valid_id is not None:
                reserved.add(valid_id)

    template_text = _chat_template_text(tokenizer)
    added_tokens = getattr(tokenizer, "added_tokens_decoder", None)
    if template_text and isinstance(added_tokens, dict):
        for token_id, token in added_tokens.items():
            valid_id = _valid_token_id(token_id, target_vocab_size)
            if valid_id is None:
                continue
            content = (
                token if isinstance(token, str) else getattr(token, "content", None)
            )
            if (
                isinstance(content, str)
                and len(content) > 1
                and not content.isspace()
                and content in template_text
            ):
                reserved.add(valid_id)
    return sorted(reserved)


def _normalize_reserved_token_ids(
    reserved_token_ids: Optional[Sequence[int]],
    draft_vocab_size: int,
    target_vocab_size: int,
) -> List[int]:
    if reserved_token_ids is None:
        return []
    reserved = set()
    for token_id in reserved_token_ids:
        reserved.add(
            _require_int(
                token_id,
                f"reserved token ID outside [0, {target_vocab_size}): {token_id!r}",
                max_value=target_vocab_size,
            )
        )
    if len(reserved) > draft_vocab_size:
        raise ValueError(
            f"number of unique reserved tokens ({len(reserved)}) exceeds "
            f"draft_vocab_size ({draft_vocab_size})"
        )
    return sorted(reserved)


def _vocab_mapping_is_valid(
    mapping: Any,
    draft_vocab_size: int,
    target_vocab_size: int,
    reserved_token_ids: Sequence[int],
) -> bool:
    if not isinstance(mapping, dict):
        return False
    d2t = mapping.get("d2t")
    t2d = mapping.get("t2d")
    if (
        not isinstance(d2t, torch.Tensor)
        or not isinstance(t2d, torch.Tensor)
        or d2t.ndim != 1
        or t2d.ndim != 1
        or tuple(d2t.shape) != (draft_vocab_size,)
        or tuple(t2d.shape) != (target_vocab_size,)
        or t2d.dtype != torch.bool
    ):
        return False
    selected = t2d.nonzero(as_tuple=False).flatten()
    if selected.numel() != draft_vocab_size:
        return False
    if not torch.equal(
        torch.arange(draft_vocab_size, dtype=torch.long) + d2t.to(torch.long),
        selected,
    ):
        return False
    return all(bool(t2d[token_id]) for token_id in reserved_token_ids)


def _build_mappings_from_counts(
    token_dict: Counter,
    draft_vocab_size: int,
    target_vocab_size: int,
    reserved_token_ids: Optional[Sequence[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build ``(d2t, t2d)`` from already-validated vocabulary sizes."""
    token_counts: Counter = Counter()
    for token, count in token_dict.items():
        token_id = _require_int(
            token,
            f"token_dict contains token ID outside [0, {target_vocab_size}): {token!r}",
            max_value=target_vocab_size,
        )
        token_counts[token_id] = _require_int(
            count,
            f"token_dict contains invalid count for token {token_id}: {count!r} "
            "(expected a non-negative integer)",
        )

    reserved = _normalize_reserved_token_ids(
        reserved_token_ids,
        draft_vocab_size,
        target_vocab_size,
    )
    for token in reserved:
        token_counts.setdefault(token, 0)

    ranked_tokens = sorted(
        (token for token in token_counts if token not in reserved),
        key=lambda token: (-token_counts[token], token),
    )
    remaining = draft_vocab_size - len(reserved)
    selected_tokens = list(reserved) + ranked_tokens[:remaining]
    if len(selected_tokens) < draft_vocab_size:
        current = set(selected_tokens)
        for token in range(target_vocab_size):
            if token not in current:
                selected_tokens.append(token)
                current.add(token)
                if len(selected_tokens) >= draft_vocab_size:
                    break

    print(f"Added missing tokens to reach draft vocab size: {draft_vocab_size}")
    print(f"Total tokens after addition: {len(token_counts)}")
    total_frequency = sum(token_counts.values())
    top_N_frequency_sum = sum(token_counts[token] for token in selected_tokens)
    if total_frequency == 0:
        print(
            "Warning: Total token frequency is zero. All tokens will have zero ratio."
        )
        top_N_ratio = 0.0
    else:
        top_N_ratio = top_N_frequency_sum / total_frequency

    print(f"top {draft_vocab_size} token frequency ratio: {top_N_ratio:.2%}")
    used_tokens = sorted(selected_tokens)
    used = torch.tensor(used_tokens, dtype=torch.long)
    d2t = used - torch.arange(len(used_tokens), dtype=torch.long)
    t2d = torch.zeros(target_vocab_size, dtype=torch.bool)
    t2d[used] = True

    return d2t, t2d


def generate_vocab_mapping_file(
    dataset: HFDataset,
    target_vocab_size: int,
    draft_vocab_size: int,
    cache_dir: str = "./cache/vocab_mapping",
    cache_key: str = "vocab_mapping",
    reserved_token_ids: Optional[Sequence[int]] = None,
) -> str:
    """
    Generate a vocab mapping file for the dataset.

    Args:
        dataset: The dataset to process.
        target_vocab_size: The target vocabulary size.
        draft_vocab_size: The draft vocabulary size.
        cache_dir: The directory to use for caching the vocab mapping file.
        cache_key: The key to use for caching the vocab mapping file.
        reserved_token_ids: Target token IDs to keep regardless of frequency.

    Returns:
        The path to the vocab mapping file.
    """
    vocab_mapping_path, draft_vocab_size, target_vocab_size = (
        resolve_vocab_mapping_cache_path(
            cache_dir,
            cache_key,
            target_vocab_size=target_vocab_size,
            draft_vocab_size=draft_vocab_size,
        )
    )
    reserved_token_ids = _normalize_reserved_token_ids(
        reserved_token_ids,
        draft_vocab_size,
        target_vocab_size,
    )

    if os.path.exists(vocab_mapping_path):
        if not reserved_token_ids:
            print(
                f"Loading vocab mapping from the cached file at: {vocab_mapping_path}"
            )
            return vocab_mapping_path
        try:
            cached_mapping = torch.load(
                vocab_mapping_path, map_location="cpu", weights_only=True
            )
        except Exception:
            cached_mapping = None
        if _vocab_mapping_is_valid(
            cached_mapping,
            draft_vocab_size,
            target_vocab_size,
            reserved_token_ids,
        ):
            print(
                f"Loading vocab mapping from the cached file at: {vocab_mapping_path}"
            )
            return vocab_mapping_path
        print(
            "Cached vocab mapping is stale or misses reserved tokens; regenerating: "
            f"{vocab_mapping_path}"
        )

    # we first count the frequency of effective tokens in the dataset
    token_dict = Counter()
    for input_ids, loss_mask in tqdm(
        zip(dataset["input_ids"], dataset["loss_mask"]),
        total=len(dataset),
        desc="Counting tokens for vocab mapping",
    ):
        masked_ids = input_ids[loss_mask == 1]
        unique_ids, counts = masked_ids.unique(return_counts=True)
        batch_token_dict = dict(zip(unique_ids.tolist(), counts.tolist()))
        token_dict.update(batch_token_dict)

    d2t, t2d = _build_mappings_from_counts(
        token_dict,
        draft_vocab_size,
        target_vocab_size,
        reserved_token_ids=reserved_token_ids,
    )

    save_vocab_mapping_atomic(vocab_mapping_path, d2t, t2d)
    print(f"Saved vocab mapping to: {vocab_mapping_path}")
    return vocab_mapping_path


def get_or_build_vocab_mapping_from_counts(
    token_dict: Counter,
    *,
    target_vocab_size: int,
    draft_vocab_size: int,
    cache_dir: str,
    cache_key: str,
    save: bool = True,
    reserved_token_ids: Optional[Sequence[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load a cached vocab mapping or build (and optionally persist) it once."""
    vocab_mapping_path, draft_vocab_size, target_vocab_size = (
        resolve_vocab_mapping_cache_path(
            cache_dir,
            cache_key,
            target_vocab_size=target_vocab_size,
            draft_vocab_size=draft_vocab_size,
        )
    )
    reserved_token_ids = _normalize_reserved_token_ids(
        reserved_token_ids,
        draft_vocab_size,
        target_vocab_size,
    )
    if os.path.exists(vocab_mapping_path):
        mapping = torch.load(vocab_mapping_path, map_location="cpu", weights_only=True)
        if not reserved_token_ids or _vocab_mapping_is_valid(
            mapping,
            draft_vocab_size,
            target_vocab_size,
            reserved_token_ids,
        ):
            return mapping["d2t"], mapping["t2d"]

    d2t, t2d = _build_mappings_from_counts(
        token_dict,
        draft_vocab_size,
        target_vocab_size,
        reserved_token_ids=reserved_token_ids,
    )
    if save:
        save_vocab_mapping_atomic(vocab_mapping_path, d2t, t2d)
    return d2t, t2d


def process_token_dict_to_mappings(
    token_dict: Counter,
    draft_vocab_size: int,
    target_vocab_size: int,
    reserved_token_ids: Optional[Sequence[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Process token_dict to create d2t and t2d mappings.

    Args:
        token_dict: A Counter object mapping token ids to their frequencies.
        draft_vocab_size: The size of the draft vocabulary.
        target_vocab_size: The size of the target vocabulary.
        reserved_token_ids: Target token IDs to keep regardless of frequency.

    Returns:
        A tuple containing:
            - d2t: A tensor mapping draft token ids to target token ids.
            - t2d: A tensor mapping target token ids to draft token ids.
    """
    draft_vocab_size, target_vocab_size = _validate_vocab_sizes(
        draft_vocab_size, target_vocab_size
    )
    return _build_mappings_from_counts(
        token_dict,
        draft_vocab_size,
        target_vocab_size,
        reserved_token_ids=reserved_token_ids,
    )
