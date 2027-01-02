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
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple, Union

import torch
from datasets import Dataset as HFDataset
from datasets import Features
from datasets import Sequence as HFSequence
from datasets import Value
from tqdm import tqdm
from transformers import PreTrainedTokenizer

from .cache import tokenizer_chat_template_hash
from .jsonl import (
    JsonShard,
    iter_json_shard_records,
    peek_first_json_record,
    plan_json_shards,
)
from .loss_mask import normalize_loss_mask_1d
from .media import MediaSupport, PlaceholderMismatchError, bind_media, take_media
from .parse import (
    DeepSeekV3Parser,
    DeepSeekV4Parser,
    GeneralParser,
    GLMParser,
    HarmonyParser,
    MuseParser,
    Parser,
    Qwen4Parser,
    ThinkingParser,
    require_right_truncation,
)
from .pretokenized import (
    is_pretokenized_record,
    normalize_pretokenized_record,
    validate_pretokenized_options,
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
#: Runs that accept media also keep the rendered text and the bound slots.
#: Text-only rows of such a run have ``text=None`` and no slots. A row with a
#: ``skip_reason`` has no tokens and is kept only to be counted as skipped.
MEDIA_DATASET_FEATURES = Features(
    {
        **TOKENIZED_DATASET_FEATURES,
        "text": Value("string"),
        "slots": [
            {
                "kind": Value("string"),
                "ref": Value("string"),
                "start": Value("int64"),
                "end": Value("int64"),
            }
        ],
        "skip_reason": Value("string"),
    }
)

_PARSER_CLASSES = {
    "general": GeneralParser,
    "thinking": ThinkingParser,
    "deepseek-v3": DeepSeekV3Parser,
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


def build_parser(tokenizer: PreTrainedTokenizer, chat_template: str):
    """Build the parser of a registered chat template."""
    template = TEMPLATE_REGISTRY.get(chat_template)
    return _resolve_parser_class(template)(tokenizer, template)


def _accepted_dataset_columns(chat_template: ChatTemplate) -> Tuple[str, ...]:
    """Return accepted extra columns as a sorted tuple for deterministic HF closure hashing."""
    return tuple(sorted(_resolve_parser_class(chat_template).accepted_dataset_columns))


def _validate_dataset_filter_options(
    minimum_valid_tokens: Optional[int],
    loss_mask_filter: Optional[Callable[[Sequence[int]], bool]],
) -> None:
    if minimum_valid_tokens is not None and (
        isinstance(minimum_valid_tokens, bool)
        or not isinstance(minimum_valid_tokens, Integral)
        or minimum_valid_tokens < 0
    ):
        raise ValueError("minimum_valid_tokens must be >= 0")
    if loss_mask_filter is not None and not callable(loss_mask_filter):
        raise TypeError("loss_mask_filter must be callable or None")


def _resolve_dataset_template(
    tokenizer: Optional[PreTrainedTokenizer],
    chat_template: Optional[str],
    minimum_valid_tokens: Optional[int],
    loss_mask_filter: Optional[Callable[[Sequence[int]], bool]],
    *,
    is_preformatted: bool = False,
    media_support: Optional[MediaSupport] = None,
) -> Tuple[ChatTemplate, Tuple[str, ...]]:
    if tokenizer is None:
        raise ValueError("tokenizer must be provided when tokenizing text records")
    require_right_truncation(tokenizer)
    _validate_dataset_filter_options(minimum_valid_tokens, loss_mask_filter)
    if chat_template is None:
        raise ValueError("chat_template must be provided for all dataset types")
    if chat_template not in TEMPLATE_REGISTRY.get_all_template_names():
        raise ValueError(
            f"Chat template {chat_template} not found in TEMPLATE_REGISTRY, "
            "you may need to register it first"
        )
    template: ChatTemplate = TEMPLATE_REGISTRY.get(chat_template)
    parser_cls = _resolve_parser_class(template)
    if media_support is not None and parser_cls.render is Parser.render:
        raise ValueError(
            f"data.media_kinds is not supported: {parser_cls.__name__} "
            "does not build one rendered string"
        )
    parser_cls(tokenizer, template).validate_tokenizer(
        preformatted=bool(is_preformatted)
    )
    return template, tuple(sorted(parser_cls.accepted_dataset_columns))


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
        if is_preformatted or type(parser).render is Parser.render:
            if not is_preformatted:
                source, _ = take_media(source, kinds=())
            parsed = parser.parse(
                source,
                max_length,
                preformatted=is_preformatted,
                train_only_last_turn=train_only_last_turn,
                tool=tool,
                **kwargs_item,
            )
        else:
            trimmed = parser.trim_conversation(source)
            messages, _ = take_media(trimmed, kinds=())
            rendered = parser.render_with_boundaries(
                messages, tool=tool, trimmed=True, **kwargs_item
            )
            parsed = (
                None
                if rendered is None
                else parser.tokenize_rendered(
                    rendered[0],
                    max_length,
                    train_only_last_turn=train_only_last_turn,
                    boundaries=rendered[1],
                )
            )
        if parsed is None:
            continue
        input_ids, loss_mask = parsed
        results["input_ids"].append(input_ids[None, :])
        results["loss_mask"].append(loss_mask[None, :])
        results["attention_mask"].append(torch.ones_like(loss_mask)[None, :])
    return results


class _TokenizedRecord(NamedTuple):
    input_ids: torch.Tensor
    loss_mask: torch.Tensor
    text: Optional[str] = None
    slots: Sequence[Dict] = ()
    skip_reason: Optional[str] = None


def _skipped_record(reason: str) -> _TokenizedRecord:
    """``reason`` starts with a category and a colon; the producer counts by it."""
    no_tokens = torch.empty(0, dtype=torch.long)
    return _TokenizedRecord(no_tokens, no_tokens, skip_reason=reason)


def _tokenize_record(
    record: dict,
    parser,
    *,
    accepted_columns: Tuple[str, ...],
    max_length: int,
    is_preformatted: bool,
    train_only_last_turn: bool,
    media_support: Optional[MediaSupport] = None,
) -> Optional[_TokenizedRecord]:
    if is_preformatted:
        if "text" not in record:
            raise ValueError(
                f"Expected 'text' column for is_preformatted=True, but found columns: {list(record.keys())}"
            )
        source = record["text"]
        if not source:
            return None
        return _TokenizedRecord(
            *parser.parse(
                source,
                max_length,
                preformatted=True,
                train_only_last_turn=train_only_last_turn,
                tool=[],
            )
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
    tool = _parse_tools_field(record.get("tools"))
    template_kwargs = {
        key: record[key]
        for key in accepted_columns
        if key in record and record[key] is not None
    }
    if media_support is None and type(parser).render is Parser.render:
        messages, _ = take_media(source, ())
        parsed = parser.parse(
            messages,
            max_length,
            preformatted=False,
            train_only_last_turn=train_only_last_turn,
            tool=tool,
            **template_kwargs,
        )
        return None if parsed is None else _TokenizedRecord(*parsed)

    trimmed = parser.trim_conversation(source)
    messages, media = take_media(
        trimmed, media_support.kinds if media_support is not None else ()
    )
    rendered = parser.render_with_boundaries(
        messages, tool=tool, trimmed=True, **template_kwargs
    )
    if rendered is None:
        return None
    text, boundaries = rendered
    if not media:
        parsed = parser.tokenize_rendered(
            text,
            max_length,
            train_only_last_turn=train_only_last_turn,
            boundaries=boundaries,
        )
        return _TokenizedRecord(*parsed)

    # The server receives the full text, so the IDs must not be truncated.
    input_ids, loss_mask = parser.tokenize_rendered(
        text,
        None,
        train_only_last_turn=train_only_last_turn,
        boundaries=boundaries,
    )
    if len(input_ids) > max_length:
        return _skipped_record(
            f"too long: {len(input_ids)} tokens before media expansion exceed max_length "
            f"{max_length}"
        )
    try:
        slots = bind_media(input_ids.tolist(), loss_mask.tolist(), media, media_support)
    except PlaceholderMismatchError as exc:
        return _skipped_record(f"mismatched placeholders: {exc}")
    return _TokenizedRecord(input_ids, loss_mask, text, slots)


@dataclass
class _TokenizerSlotEntry:
    tokenizer: Any
    refcount: int = 0
    payload_path: Optional[str] = None


_FORK_TOKENIZER_STORE: Dict[str, Any] = {}
_TOKENIZER_SLOT_REGISTRY: Dict[str, _TokenizerSlotEntry] = {}
_TOKENIZER_BIND_LOCK = threading.Lock()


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
    temporary file. Yield its path for dispatch to workers, since a persistent
    forkserver does not inherit later changes to the parent environment.
    Reference counting keeps the file alive across concurrent callers.
    """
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
        except BaseException:
            entry.refcount -= 1
            if entry.refcount == 0:
                _TOKENIZER_SLOT_REGISTRY.pop(slot_key, None)
                _FORK_TOKENIZER_STORE.pop(slot_key, None)
            raise

    try:
        yield entry.payload_path if needs_spawn_file else None
    finally:
        with _TOKENIZER_BIND_LOCK:
            entry.refcount -= 1
            if entry.refcount == 0:
                _TOKENIZER_SLOT_REGISTRY.pop(slot_key, None)
                _FORK_TOKENIZER_STORE.pop(slot_key, None)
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
    payload_path: Optional[str] = None,
    media_support: Optional[MediaSupport] = None,
):
    del cache_key
    store = sys.modules[__name__].__dict__["_FORK_TOKENIZER_STORE"]
    tokenizer = store.get(tokenizer_slot)
    if tokenizer is None:
        import dill

        if payload_path is None:
            raise RuntimeError(f"Missing tokenizer payload for slot {tokenizer_slot}")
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
                media_support=media_support,
            )
            if parsed is None:
                continue
            mask_list = parsed.loss_mask.tolist()
            if parsed.skip_reason is None:
                num_loss_tokens = sum(mask_list)
                if (
                    minimum_valid_tokens is not None
                    and num_loss_tokens < minimum_valid_tokens
                ):
                    if not parsed.slots:
                        continue
                    parsed = _skipped_record(
                        f"too little supervision: {num_loss_tokens} supervised "
                        f"tokens, fewer than {minimum_valid_tokens}"
                    )
                    mask_list = []
                elif loss_mask_filter is not None and not loss_mask_filter(mask_list):
                    if not parsed.slots:
                        continue
                    # Media expansion only inserts unsupervised tokens at slots,
                    # shifting later replies right by at most the remaining budget.
                    first_slot = parsed.slots[0]["start"]
                    max_shifted = (
                        mask_list[:first_slot]
                        + [0] * (max_length - len(mask_list))
                        + mask_list[first_slot:]
                    )
                    if not loss_mask_filter(max_shifted):
                        parsed = _skipped_record(
                            "too little supervision: no eligible supervised span "
                            f"({num_loss_tokens} supervised tokens)"
                        )
                        mask_list = []
            row = {
                "input_ids": [parsed.input_ids.tolist()],
                "loss_mask": [mask_list],
                "attention_mask": [[1] * len(mask_list)],
            }
            if media_support is not None:
                row.update(
                    text=parsed.text,
                    slots=list(parsed.slots),
                    skip_reason=parsed.skip_reason,
                )
            yield row


def _pretokenized_json_shards_generator(
    shards: List[JsonShard],
    max_length: int,
    min_loss_tokens: int,
    loss_mask_filter: Optional[Callable[[Sequence[int]], bool]],
    vocab_size: Optional[int],
    cache_key: Optional[str],
):
    del cache_key
    for shard in shards:
        for source, record in iter_json_shard_records(shard, with_source=True):
            sample = normalize_pretokenized_record(
                record,
                source=source,
                max_length=max_length,
                min_loss_tokens=min_loss_tokens,
                vocab_size=vocab_size,
            )
            if sample is None:
                continue
            if loss_mask_filter is not None and not loss_mask_filter(sample.loss_mask):
                continue
            yield {
                "input_ids": [sample.input_ids],
                "loss_mask": [sample.loss_mask],
                "attention_mask": [[1] * len(sample.loss_mask)],
            }


def build_eagle3_dataset_from_jsonl(
    data_path: Union[str, os.PathLike[str]],
    tokenizer: Optional[PreTrainedTokenizer] = None,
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
    vocab_size: Optional[int] = None,
    is_pretokenized: Optional[bool] = None,
    media_support: Optional[MediaSupport] = None,
) -> HFDataset:
    """Read, parse, tokenize, and filter a JSONL/JSON dataset file in one sharded pass.

    If the first record has ``input_ids`` and ``loss_mask``, every record is
    ingested directly as pre-tokenized token IDs without requiring a tokenizer
    or registered ``chat_template``: nothing is rendered or tokenized, token IDs
    are validated against ``[0, vocab_size)`` (or ``>= 0`` when ``vocab_size``
    is unset), and rows without sufficient trainable tokens are dropped.

    Raw JSON records stay as native Python dicts inside each worker process and
    are never materialized as an intermediate Arrow struct table, avoiding both
    PyArrow cross-chunk schema conflicts on heterogeneous ``tools`` / ``tool_calls``
    and redundant intermediate disk writes.

    Per-record filtering is fused into shard generation before
    ``Dataset.shuffle(seed=shuffle_seed)`` runs on the surviving table, matching
    the post-filter shuffle ordering of :func:`build_eagle3_dataset`.

    Args:
        data_path: Path to a ``.jsonl`` or top-level JSON-array file.
        tokenizer: The tokenizer to use for raw text tokenization (unused for
            pre-tokenized files).
        chat_template: Registered chat template name used for formatting and
            assistant loss-mask span detection on raw text records (unused for
            pre-tokenized files).
        max_length: Maximum sequence length after right-truncation.
        shuffle_seed: Optional seed applied after filtering via ``Dataset.shuffle``.
        num_proc: Number of worker processes used across byte-range shards.
        cache_dir: Optional directory for persistent Arrow caching (requires ``cache_key``).
        cache_key: Optional deterministic cache key covering data fingerprint and options.
        is_preformatted: If True, reads ready-to-tokenize ``"text"`` strings rather than
            ShareGPT ``"conversations"`` lists on raw text files.
        train_only_last_turn: If True, supervises only the final assistant turn on raw
            conversation files.
        minimum_valid_tokens: If set, drops samples with fewer trainable tokens
            (defaults to ``1`` on pre-tokenized files).
        loss_mask_filter: Optional algorithm-owned predicate applied after truncation.
        max_records: Optional cap on raw input records read from ``data_path``.
        vocab_size: Optional upper bound enforcing ``0 <= token_id < vocab_size``
            on pre-tokenized ``input_ids``.
        is_pretokenized: Optional pre-probed format decision from the caller to
            avoid peeking the first record twice.
        media_support: Media kinds to accept for online prompt preparation.
            Rows then also carry ``text``, ``slots`` and ``skip_reason``.
            Ineligible media rows (e.g. exceeding ``max_length`` before
            expansion, placeholder mismatch, or insufficient supervision) are
            retained as empty-token sentinel rows with ``skip_reason`` set so
            the online producer can count them. ``None`` rejects rows with media.

    Returns:
        The tokenized HuggingFace ``Dataset`` formatted as PyTorch tensors.
    """
    from datasets import config as datasets_config
    from datasets import is_caching_enabled
    from datasets.io.generator import GeneratorDatasetInputStream

    _validate_dataset_filter_options(minimum_valid_tokens, loss_mask_filter)
    resolved_vocab_size = validate_pretokenized_options(
        max_length=max_length,
        min_loss_tokens=1 if minimum_valid_tokens is None else minimum_valid_tokens,
        vocab_size=vocab_size,
    )
    if media_support is not None and is_preformatted:
        raise ValueError("preformatted text cannot carry media references")
    features = (
        TOKENIZED_DATASET_FEATURES if media_support is None else MEDIA_DATASET_FEATURES
    )
    use_disk_cache = _resolve_cache_config(cache_dir, cache_key)

    if is_pretokenized is None:
        first_record = peek_first_json_record(data_path)
        pretokenized = first_record is not None and is_pretokenized_record(
            first_record, os.fspath(data_path)
        )
    else:
        if not isinstance(is_pretokenized, bool):
            raise TypeError("is_pretokenized must be a bool or None")
        pretokenized = is_pretokenized

    if pretokenized:
        if media_support is not None:
            raise ValueError("pre-tokenized prompts cannot carry media references")
    else:
        _resolve_dataset_template(
            tokenizer,
            chat_template,
            minimum_valid_tokens,
            loss_mask_filter,
            is_preformatted=is_preformatted,
            media_support=media_support,
        )

    shards = plan_json_shards(data_path, max_records=max_records)
    if not shards:
        empty = HFDataset.from_dict(
            {name: [] for name in features},
            features=features,
        )
        empty.set_format(type="torch")
        return empty

    effective_num_proc = (
        min(num_proc, len(shards))
        if (num_proc is not None and num_proc > 1 and len(shards) > 1)
        else None
    )
    if not pretokenized and effective_num_proc is not None and effective_num_proc > 1:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

    if use_disk_cache:
        print(f"dataset is cached at {os.fspath(cache_dir)} (key={cache_key})")
    else:
        print("dataset is not cached")

    if pretokenized:
        generator = _pretokenized_json_shards_generator
        gen_kwargs = {
            "shards": shards,
            "max_length": int(max_length),
            "min_loss_tokens": (
                1 if minimum_valid_tokens is None else int(minimum_valid_tokens)
            ),
            "loss_mask_filter": loss_mask_filter,
            "vocab_size": resolved_vocab_size,
            "cache_key": cache_key if use_disk_cache else None,
        }
        tokenizer_slot = None
    else:
        tokenizer_slot = _tokenizer_slot_digest(
            tokenizer,
            cache_key=cache_key if use_disk_cache else None,
            deterministic=use_disk_cache,
        )
        generator = _tokenize_json_shards_generator
        gen_kwargs = {
            "shards": shards,
            "tokenizer_slot": tokenizer_slot,
            "chat_template_name": chat_template,
            "max_length": int(max_length),
            "is_preformatted": bool(is_preformatted),
            "train_only_last_turn": bool(train_only_last_turn),
            "minimum_valid_tokens": minimum_valid_tokens,
            "loss_mask_filter": loss_mask_filter,
            "cache_key": cache_key if use_disk_cache else None,
        }
        if media_support is not None:
            # left out otherwise, so text-only runs keep their cache fingerprints
            gen_kwargs["media_support"] = media_support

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
            generator=generator,
            gen_kwargs=gen_kwargs,
            features=features,
            cache_dir=resolved_cache_dir,
            keep_in_memory=not use_disk_cache,
            num_proc=effective_num_proc,
        )
        if not pretokenized:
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
            payload_path = stack.enter_context(
                _bind_worker_tokenizer(
                    tokenizer,
                    slot_key=tokenizer_slot,
                    needs_spawn_file=needs_spawn_file,
                )
            )
            if payload_path is not None:
                # Generator fingerprints gen_kwargs during construction; attach the
                # ephemeral payload path directly to builder.config afterward so
                # shard dispatch receives it even if datasets copies gen_kwargs.
                stream.builder.config.gen_kwargs = {
                    **stream.builder.config.gen_kwargs,
                    "payload_path": payload_path,
                }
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
        tokenizer,
        chat_template,
        minimum_valid_tokens,
        loss_mask_filter,
        is_preformatted=is_preformatted,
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


def _build_mappings_from_counts(
    token_dict: Counter,
    draft_vocab_size: int,
    target_vocab_size: int,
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

    if len(token_counts) < draft_vocab_size:
        for token in range(draft_vocab_size):
            if token not in token_counts:
                token_counts[token] = 0
                if len(token_counts) >= draft_vocab_size:
                    break
    print(f"Added missing tokens to reach draft vocab size: {draft_vocab_size}")
    print(f"Total tokens after addition: {len(token_counts)}")
    total_frequency = sum(token_counts.values())
    top_N = token_counts.most_common(draft_vocab_size)
    top_N_frequency_sum = sum(freq for key, freq in top_N)

    if total_frequency == 0:
        print(
            "Warning: Total token frequency is zero. All tokens will have zero ratio."
        )
        top_N_ratio = 0.0
    else:
        top_N_ratio = top_N_frequency_sum / total_frequency

    print(f"top {draft_vocab_size} token frequency ratio: {top_N_ratio:.2%}")
    used_tokens = [key for key, freq in top_N]
    used_tokens.sort()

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
) -> str:
    """
    Generate a vocab mapping file for the dataset.

    Args:
        dataset: The dataset to process.
        target_vocab_size: The target vocabulary size.
        draft_vocab_size: The draft vocabulary size.
        cache_dir: The directory to use for caching the vocab mapping file.
        cache_key: The key to use for caching the vocab mapping file.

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

    if os.path.exists(vocab_mapping_path):
        print(f"Loading vocab mapping from the cached file at: {vocab_mapping_path}")
        return vocab_mapping_path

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
    if os.path.exists(vocab_mapping_path):
        mapping = torch.load(vocab_mapping_path, map_location="cpu", weights_only=True)
        return mapping["d2t"], mapping["t2d"]

    d2t, t2d = _build_mappings_from_counts(
        token_dict,
        draft_vocab_size,
        target_vocab_size,
    )
    if save:
        save_vocab_mapping_atomic(vocab_mapping_path, d2t, t2d)
    return d2t, t2d


def process_token_dict_to_mappings(
    token_dict: Counter,
    draft_vocab_size: int,
    target_vocab_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Process token_dict to create d2t and t2d mappings.

    Args:
        token_dict: A Counter object mapping token ids to their frequencies.
        draft_vocab_size: The size of the draft vocabulary.
        target_vocab_size: The size of the target vocabulary.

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
    )
