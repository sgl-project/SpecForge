import bisect
import importlib
import json
import re
import sys
import warnings
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import (
    PreTrainedTokenizer,
    PreTrainedTokenizerBase,
    PreTrainedTokenizerFast,
)

from .encoders.deepseek_v32 import encode_messages as encode_deepseek_v32_messages
from .encoders.deepseek_v4 import encode_messages as encode_deepseek_v4_messages
from .template import ChatTemplate

Conversation = List[Dict[str, Any]]

__all__ = [
    "DeepSeekV32Parser",
    "DeepSeekV4Parser",
    "GeneralParser",
    "GLMParser",
    "HarmonyParser",
    "MuseParser",
    "Qwen4Parser",
    "ThinkingParser",
    "require_right_truncation",
]


def _split_inline_think(content: str) -> Tuple[Optional[str], str]:
    """Extract an inline ``<think>...</think>`` block from assistant text."""
    if "</think>" not in content:
        return None, content
    head, body = content.split("</think>", 1)
    if "<think>" in head:
        head = head.split("<think>", 1)[1]
    return head, body


def _render_kimi_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    parts = []
    for item in content:
        if isinstance(item, dict):
            if (
                item.get("type") == "image"
                or "image" in item
                or "image_url" in item
            ):
                parts.append(
                    "<|media_start|>image<|media_content|><|media_pad|><|media_end|>"
                )
            else:
                parts.append(str(item.get("text", "")))
    return "".join(parts)


def require_right_truncation(tokenizer: PreTrainedTokenizer) -> None:
    side = getattr(tokenizer, "truncation_side", None)
    if side is None:
        side = "right"
    if side != "right":
        raise ValueError(
            f"Training preprocessing requires tokenizer.truncation_side='right', got {side!r}."
        )


class PrefixTokenCounter:
    """Token count of ``conversation[:char]`` without re-tokenizing the whole prefix.

    Counts tokens under ``add_special_tokens=False`` and right truncation (matching
    ``_tokenize_and_mask_text``). Loss-mask spans are placed with
    ``len(tokenizer.encode(conversation[:c]))``; doing that literally re-tokenizes
    the prefix for every span edge, so a conversation with many turns (two edges per
    assistant turn, plus one span per ignore token) costs O(turns x length).

    Here the conversation is tokenized once without truncation (with ``verbose=False``
    so rows longer than ``tokenizer.model_max_length`` do not emit false warnings
    before ``max_length`` slicing) so added-token boundaries past ``max_length`` can
    short-circuit truncated tails in O(1). Unnormalized added tokens (role headers,
    end of turn, ``<think>``...) are split out before normalization and
    pre-tokenization:

    * a safe edge of an added token maps directly to the token count from offsets;
    * any position past the first safe added-token edge at or beyond ``max_length``
      saturates at ``max_length`` without re-encoding;
    * any other position re-encodes only from the last safe added token before it
      (keeping that added token at the front so the tail sees the same context as
      in the full string) and adds the tokens before it.

    A plain token edge is not enough: byte-level pre-tokenizers look ahead, so
    ``"\n\n"`` before ``"def"`` is two tokens while a prefix ending in ``"\n\n"`` is
    one. Fast tokenizers with ``lstrip``/``rstrip`` added tokens or ``trim_offsets``
    post-processors only use edges where no stripped whitespace was hidden. Non-fast
    tokenizers, tokenizers without added tokens, and positions before the first
    usable added token fall back to the full prefix encode.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        conversation: str,
        *,
        max_length: Optional[int] = None,
    ):
        require_right_truncation(tokenizer)
        if max_length is not None and max_length <= 0:
            raise ValueError(f"max_length must be positive, got {max_length}")
        self.tokenizer = tokenizer
        self.conversation = conversation
        self.limit = max_length
        self.encode_kwargs = (
            dict(max_length=max_length, truncation=True, add_special_tokens=False)
            if max_length is not None
            else dict(truncation=False, add_special_tokens=False)
        )
        self.ids: Optional[List[int]] = None

        added_decoder = (
            tokenizer.added_tokens_decoder
            if isinstance(tokenizer, PreTrainedTokenizerFast)
            else None
        )
        if not added_decoder:
            self.input_ids = tokenizer(
                conversation, return_tensors="pt", **self.encode_kwargs
            ).input_ids[0]
            return

        has_normalizer = tokenizer.backend_tokenizer.normalizer is not None
        enc = tokenizer(
            conversation,
            return_offsets_mapping=True,
            return_attention_mask=False,
            return_token_type_ids=False,
            truncation=False,
            add_special_tokens=False,
            verbose=False,
        )
        full_ids = enc.input_ids
        full_offsets = enc.offset_mapping

        kept = full_ids[: self.limit] if self.limit is not None else list(full_ids)
        self.input_ids = torch.tensor(kept, dtype=torch.long)

        starts: List[int] = []
        ends: List[int] = []
        added: List[int] = []
        added_ends: List[int] = []
        safe_left_set = set()
        safe_right_set = set()
        self.cutoff_char: Optional[int] = None

        # Scan tokens up to the first safe added-token boundary at or past `self.limit`.
        # The text check skips ids that also come out of the model (e.g. ``<unk>``),
        # and `has_normalizer` skips `normalized=True` added tokens that are split
        # after context-dependent normalizers (such as SentencePiece `Prepend("▁")`).
        for k, (tok_id, (s, e)) in enumerate(zip(full_ids, full_offsets)):
            within_limit = self.limit is None or k < self.limit
            if within_limit:
                starts.append(s)
                ends.append(e)

            tok_def = added_decoder.get(tok_id)
            if tok_def is None or not tok_def.content:
                continue
            if has_normalizer and tok_def.normalized:
                continue
            raw = conversation[s:e]
            check = raw.lstrip() if tok_def.lstrip else raw
            check = check.rstrip() if tok_def.rstrip else check
            if check != tok_def.content:
                continue

            left_ok = (not tok_def.lstrip) or (
                raw.startswith(tok_def.content)
                and (s == 0 or not conversation[s - 1].isspace())
            )
            right_ok = (not tok_def.rstrip) or (
                e == len(conversation) or not conversation[e].isspace()
            )

            if not within_limit:
                if left_ok:
                    self.cutoff_char = s
                    break
                if right_ok:
                    self.cutoff_char = e
                    break
                continue

            if right_ok:
                added.append(k)
                added_ends.append(e)
                safe_right_set.add(k)
            if left_ok:
                safe_left_set.add(k)

        self.ids = kept
        self.starts = starts
        self.ends = ends
        self.added = added
        self.added_ends = added_ends
        self.safe_left_set = safe_left_set
        self.safe_right_set = safe_right_set

    def _encode_len(self, char: int) -> int:
        kwargs = (
            {**self.encode_kwargs, "verbose": False}
            if isinstance(self.tokenizer, PreTrainedTokenizerBase)
            else self.encode_kwargs
        )
        return len(self.tokenizer.encode(self.conversation[:char], **kwargs))

    def __call__(self, char: int) -> int:
        if char <= 0:
            return 0
        if char >= len(self.conversation):
            return len(self.input_ids)
        if self.ids is None:
            return self._encode_len(char)
        if self.cutoff_char is not None and char >= self.cutoff_char:
            return len(self.input_ids)
        n = len(self.ends)
        k = bisect.bisect_right(self.ends, char)
        if k > 0 and self.ends[k - 1] == char and (k - 1) in self.safe_right_set:
            return k
        if k < n and self.starts[k] == char and k in self.safe_left_set:
            if k == 0 or self.ends[k - 1] <= char:
                return k
        a = bisect.bisect_right(self.added_ends, char)
        if a == 0:
            return self._encode_len(char)
        j = self.added[a - 1]
        tail = self.tokenizer.encode(
            self.conversation[self.starts[j] : char],
            truncation=False,
            add_special_tokens=False,
            verbose=False,
        )
        total = j + len(tail)
        return min(total, self.limit) if self.limit is not None else total


def _render_with_boundaries(render, markers, messages, *payloads):
    """Return canonical text and an aligned view for finding template delimiters.

    A literal delimiter in a field is indistinguishable from a template delimiter
    after rendering. Only for such rows, render again with one character of each
    literal hidden. Never tokenize the second view or trust unaligned offsets.
    """
    text = render(messages, *payloads)
    restore = {}

    def unused_characters():
        occupied = set(text).union(*markers)
        # Prefer printable ASCII so tool arguments survive JSON serialization.
        yield from (ch for ch in "~^@#%+=!?" if ch not in occupied)
        # Search the private-use area only if the ASCII candidates run out.
        for codepoint in range(0xE000, 0xF900):
            ch = chr(codepoint)
            if ch not in occupied:
                yield ch

    unused = unused_characters()
    replacements = {}

    def protect(value):
        if isinstance(value, str):
            for marker in markers:
                if marker not in value:
                    continue
                if marker not in replacements:
                    # Preserve surrounding whitespace and escapes such as Muse's
                    # replacement of "<|" with "< |".
                    i = next((i for i, c in enumerate(marker) if c.isalnum()), 0)
                    ch = next(unused, None)
                    if ch is None:
                        raise ValueError("Cannot disambiguate literal chat delimiters")
                    restore[ord(ch)] = marker[i]
                    replacements[marker] = marker[:i] + ch + marker[i + 1 :]
                while marker in value:
                    value = value.replace(marker, replacements[marker])
        elif isinstance(value, list):
            parts = [protect(v) for v in value]
            # Templates can concatenate content blocks without a separator.
            # Keep their structure, but catch tags spanning multiple blocks.
            blocks = [
                part
                for part in parts
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ]
            if len(blocks) > 1:
                joined = protect("".join(part["text"] for part in blocks))
                start = 0
                for part in blocks:
                    end = start + len(part["text"])
                    part["text"] = joined[start:end]
                    start = end
            return parts
        elif isinstance(value, dict):
            return {k: protect(v) for k, v in value.items()}
        return value

    masked_messages = [
        {k: (v if k == "role" else protect(v)) for k, v in message.items()}
        for message in messages
    ]
    masked_payloads = [protect(payload) for payload in payloads]
    if not replacements:
        return text, text
    boundaries = render(masked_messages, *masked_payloads)
    if boundaries.translate(restore) != text:
        raise ValueError("Chat template changed the layout of a literal delimiter")
    return text, boundaries


def _tokenize_and_mask_text(
    tokenizer: PreTrainedTokenizer,
    conversation: str,
    assistant_pattern: str,
    *,
    max_length: int,
    train_only_last_turn: bool = False,
    ignore_tokens: Optional[Sequence[str]] = None,
    select_matches=None,
    boundaries: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Tokenize a rendered conversation string and mask regex-matched assistant spans."""
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.unk_token_id

    prefix_len = PrefixTokenCounter(tokenizer, conversation, max_length=max_length)
    input_ids = prefix_len.input_ids
    loss_mask = torch.zeros(len(input_ids), dtype=torch.long)

    def set_loss_span(start_char: int, end_char: int, value: int) -> None:
        start = prefix_len(start_char)
        if start < len(input_ids):
            end = prefix_len(end_char)
            loss_mask[start:end] = value

    if boundaries is None:
        boundaries = conversation
    matches = list(re.finditer(assistant_pattern, boundaries, re.DOTALL))
    if select_matches is not None:
        matches = select_matches(matches, boundaries, train_only_last_turn)
    elif train_only_last_turn and matches:
        matches = [matches[-1]]
    for match in matches:
        set_loss_span(match.start(1), match.end(1), 1)

    for token in ignore_tokens or ():
        start = 0
        while True:
            idx = boundaries.find(token, start)
            if idx == -1:
                break
            start = idx + len(token)
            set_loss_span(idx, start, 0)

    return input_ids, loss_mask


class Parser(ABC):

    accepted_dataset_columns: frozenset[str] = frozenset()

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        chat_template: ChatTemplate,
    ):
        require_right_truncation(tokenizer)
        self.tokenizer = tokenizer
        self.chat_template = chat_template
        self.standard_keys = {"role", "content", "tool_calls"}

    def validate_tokenizer(self, *, preformatted: bool = False) -> None:
        """Validate tokenizer capabilities required before dataset sharding."""

    @abstractmethod
    def parse(
        self, conversation: "Conversation", max_length: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parse the conversation into a list of tensors.

        Args:
            conversation: The conversation to parse.

        Returns:
            A list of tensors: [input_ids, loss_mask]
        """

    def trim_conversation(self, conversation: "Conversation") -> List[dict]:
        """Return the normalized message prefix that ``render`` formats."""
        raise NotImplementedError(
            f"{type(self).__name__} does not build one rendered string"
        )

    def render_with_boundaries(
        self,
        conversation: "Conversation",
        tool: Optional[List[Dict]] = None,
        **kwargs,
    ) -> Optional[Tuple[str, str]]:
        """Render ``(text, boundaries)`` for ``tokenize_rendered``, or None without a user turn."""
        raise NotImplementedError(
            f"{type(self).__name__} does not build one rendered string"
        )

    def render(
        self,
        conversation: "Conversation",
        tool: Optional[List[Dict]] = None,
        **kwargs,
    ) -> Optional[str]:
        """Render the exact text that ``parse`` tokenizes, or None without a user turn."""
        raise NotImplementedError(
            f"{type(self).__name__} does not build one rendered string"
        )

    def tokenize_rendered(
        self,
        text: str,
        max_length: Optional[int],
        *,
        train_only_last_turn: bool = False,
        boundaries: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Tokenize a rendered prompt string and compute its assistant loss mask."""
        raise NotImplementedError(
            f"{type(self).__name__} does not build one rendered string"
        )

    def _sanitize_message(self, message: dict) -> dict:
        """
        Clean up individual messages, handling the following issues:
        1. `tool_calls` is a string → Parse as a list
        2. `tool_calls[].function.arguments` is a string → Parse as a dictionary
        3. Non-standard fields (extra, etc.) in `tool_calls[]` → Remove
        """
        cleaned = {k: v for k, v in message.items() if k in self.standard_keys}

        # ===== handle tool_calls =====
        if "tool_calls" in cleaned:
            tool_calls = cleaned["tool_calls"]

            # tool_calls is a string → Parsing
            if isinstance(tool_calls, str):
                try:
                    tool_calls = json.loads(tool_calls)
                except json.JSONDecodeError:
                    warnings.warn(
                        "Failed to parse tool_calls JSON string, removing tool_calls"
                    )
                    cleaned.pop("tool_calls", None)
                    return cleaned

            # Clean each tool_call
            if isinstance(tool_calls, list):
                sanitized_tool_calls = []

                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        continue

                    # Only retain the standard fields: id, type, function
                    clean_tc = {
                        "id": tc.get("id", ""),
                        "type": tc.get("type", "function"),
                    }

                    # handle function
                    func = tc.get("function", {})
                    if isinstance(func, dict):
                        clean_func = {
                            "name": func.get("name", ""),
                        }

                        arguments = func.get("arguments", {})
                        if isinstance(arguments, str):
                            try:
                                arguments = json.loads(arguments)
                            except json.JSONDecodeError:
                                warnings.warn(
                                    f"Failed to parse arguments for tool '{clean_func['name']}': "
                                    f"{arguments[:100]}..."
                                )
                                arguments = {}

                        clean_func["arguments"] = arguments
                        clean_tc["function"] = clean_func

                    sanitized_tool_calls.append(clean_tc)

                cleaned["tool_calls"] = sanitized_tool_calls

        return cleaned

    def _normalize_message(self, message: dict) -> dict:
        role = message.get("role", message.get("from", ""))
        content = message.get("content") or message.get("value") or ""

        if role in ("human", "user"):
            role = "user"
        elif role in ("gpt", "assistant"):
            role = "assistant"

        normalized = {**message, "role": role, "content": content}
        normalized.pop("from", None)
        normalized.pop("value", None)
        return normalized


class GeneralParser(Parser):

    allow_chat_template_fallback = True
    accepted_dataset_columns: frozenset[str] = frozenset(
        {"enable_thinking", "reasoning_effort", "clear_thinking"}
    )
    _LONGCAT_ROUND_PREFIX = "[Round "
    _GLM_NEXT_ROLE_TOKENS = ("<|assistant|>", "<|system|>", "<|observation|>")
    _INKLING_TERMINATORS = (
        "<|message_user|>",
        "<|message_tool|>",
        "<|message_system|>",
    )

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        chat_template: ChatTemplate,
    ):
        super().__init__(tokenizer, chat_template)
        self.system_prompt = chat_template.system_prompt
        self.assistant_message_separator = f"{chat_template.assistant_header}"
        self._select_plain_think_turns: Optional[bool] = None
        self._skip_empty_leading_think: bool = False
        self.set_assistant_pattern(chat_template)
        self._markers = self._boundary_markers(chat_template)

    def _boundary_markers(self, template: ChatTemplate) -> Tuple[str, ...]:
        # Match the protocol tag itself, even if its trailing newline comes
        # from the renderer rather than the message.
        header = (template.assistant_header or "").strip()
        if header.startswith("<") and ">" in header:
            header = header[: header.index(">") + 1]
        stops = {
            "longcat": (self._LONGCAT_ROUND_PREFIX,),
            "glm": (template.end_of_turn_token, *self._GLM_NEXT_ROLE_TOKENS),
            "inkling": self._INKLING_TERMINATORS,
        }.get(template.assistant_pattern_type, (template.end_of_turn_token,))
        return tuple(dict.fromkeys(m.rstrip() or m for m in (header, *stops) if m))

    def apply_chat_template(self, messages, tool, **kwargs) -> str:
        conversation = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            tools=tool if tool else None,
            **kwargs,
        )
        return conversation

    def _sanitize_message(self, message: dict) -> dict:
        cleaned = super()._sanitize_message(message)
        if (
            self.chat_template.assistant_pattern_type
            in ("deepseek_v3", "deepseek_r1_distill")
            and cleaned.get("role") == "assistant"
            and cleaned.get("tool_calls")
        ):
            for tc in cleaned["tool_calls"]:
                func = tc.get("function")
                if isinstance(func, dict) and not isinstance(
                    func.get("arguments"), str
                ):
                    func["arguments"] = json.dumps(
                        func.get("arguments", {}), ensure_ascii=False
                    )
            if not cleaned.get("content"):
                cleaned["content"] = None
        return cleaned

    @staticmethod
    def _prepare_system_message(message: dict) -> dict:
        return {"role": "system", "content": message["content"]}

    def set_assistant_pattern(self, chat_template: ChatTemplate):
        self._select_plain_think_turns: Optional[bool] = None
        self._skip_empty_leading_think: bool = False
        if chat_template.assistant_pattern_type == "longcat":
            self.assistant_pattern = (
                re.escape(self.assistant_message_separator)
                + r"([\s\S]*?(?:"
                + re.escape(self._LONGCAT_ROUND_PREFIX)
                + r"\d+"
                + re.escape("] USER:")
                + "|$))"
            )
        elif chat_template.assistant_pattern_type == "inkling":
            terminators = "|".join(
                re.escape(token) for token in self._INKLING_TERMINATORS
            )
            self.assistant_pattern = (
                re.escape(self.assistant_message_separator)
                + r"([\s\S]*?(?:"
                + terminators
                + "|$))"
            )
        elif chat_template.assistant_pattern_type == "glm":
            # Stop before any next role, leaving assistant headers for the next match.
            glm_stops = "|".join(
                re.escape(token)
                for token in (self._end_of_turn_token(), *self._GLM_NEXT_ROLE_TOKENS)
            )
            self.assistant_pattern = (
                re.escape(self.assistant_message_separator)
                + r"(?:</think>)?"
                + rf"([\s\S]*?)(?={glm_stops}|$)"
            )
        elif chat_template.assistant_pattern_type == "think_prefix":
            header = self.assistant_message_separator or ""
            if header.endswith("<think></think>"):
                role_header = header[: -len("<think></think>")]
                self._select_plain_think_turns = True
            elif header.endswith("<think>"):
                role_header = header[: -len("<think>")]
                self._select_plain_think_turns = False
            else:
                role_header = ""
            if not role_header:
                raise ValueError(
                    "assistant_pattern_type='think_prefix' requires a non-empty "
                    "role prefix before '<think>' or '<think></think>'"
                )
            plain = re.escape(role_header) + r"<think>\s*</think>"
            thinking = re.escape(role_header) + r"<think>"
            end = re.escape(self._end_of_turn_token())
            # Match empty/whitespace think blocks first so they stay in the prompt.
            self.assistant_pattern = rf"(?:{plain}|{thinking})([\s\S]*?(?:{end}|$))"
        elif chat_template.assistant_pattern_type == "kimi_k2_thinking":
            self._skip_empty_leading_think = True
            self.assistant_pattern = (
                re.escape(self.assistant_message_separator)
                + r"([\s\S]*?(?:"
                + re.escape(self._end_of_turn_token())
                + "|$))"
            )
        elif chat_template.assistant_pattern_type == "deepseek_v3":
            header = re.escape(self.assistant_message_separator)
            tool_end = re.escape("<｜tool▁outputs▁end｜>")
            user = re.escape(chat_template.user_header or "<｜User｜>")
            end = re.escape(self._end_of_turn_token())
            self.assistant_pattern = (
                rf"(?:{header}|{tool_end}(?!{user}|$))([\s\S]*?(?:{end}|$))"
            )
        elif chat_template.assistant_pattern_type == "deepseek_r1_distill":
            header = re.escape(self.assistant_message_separator)
            tool_call_head = (
                re.escape("<｜Assistant｜>")
                + r"(?="
                + re.escape("<｜tool▁calls▁begin｜>")
                + r")"
            )
            tool_end = re.escape("<｜tool▁outputs▁end｜>")
            user = re.escape(chat_template.user_header or "<｜User｜>")
            end = re.escape(self._end_of_turn_token())
            self.assistant_pattern = (
                rf"(?:{header}|{tool_call_head}|{tool_end}(?!{user}|$))"
                rf"([\s\S]*?(?:{end}|$))"
            )
        elif chat_template.assistant_pattern_type == "general":
            self.assistant_pattern = (
                re.escape(self.assistant_message_separator)
                + r"([\s\S]*?(?:"
                + re.escape(self._end_of_turn_token())
                + "|$))"
            )
        else:
            raise ValueError(
                f"Unsupported assistant_pattern_type: "
                f"{chat_template.assistant_pattern_type!r}"
            )

    def _select_matches(self, matches, conversation, train_only_last_turn):
        if train_only_last_turn and matches:
            matches = [matches[-1]]
        if self._select_plain_think_turns is not None:
            want_plain = self._select_plain_think_turns
            return [
                m
                for m in matches
                if conversation[m.start() : m.start(1)].endswith("</think>")
                == want_plain
            ]
        if self._skip_empty_leading_think:
            return [
                m for m in matches if not re.match(r"<think>\s*</think>", m.group(1))
            ]
        return matches

    def _end_of_turn_token(self) -> str:
        end_of_turn_token = self.chat_template.end_of_turn_token
        if not end_of_turn_token:
            pattern_type = self.chat_template.assistant_pattern_type
            raise ValueError(
                f"assistant_pattern_type={pattern_type!r} needs the chat "
                "template's end_of_turn_token to end each supervised "
                "assistant turn"
            )
        return end_of_turn_token

    def _tokenizer_lacks_chat_template(self, **kwargs) -> bool:
        if kwargs.get("chat_template") is not None:
            return False
        if getattr(self.tokenizer, "chat_template", None) is not None:
            return False
        apply_fn = getattr(self.tokenizer, "apply_chat_template", None)
        if apply_fn is None:
            return True
        # Custom HF tokenizers can override or bind apply_chat_template or
        # get_chat_template while leaving chat_template=None (e.g. XTML/Python).
        if isinstance(self.tokenizer, PreTrainedTokenizerBase):
            uses_base_apply = (
                getattr(apply_fn, "__func__", None)
                is PreTrainedTokenizerBase.apply_chat_template
            )
            get_template_fn = getattr(self.tokenizer, "get_chat_template", None)
            uses_base_resolver = (
                getattr(get_template_fn, "__func__", None)
                is PreTrainedTokenizerBase.get_chat_template
            )
            return uses_base_apply and uses_base_resolver
        return False

    def _render_fallback_conversation(self, messages, tool, raw_messages) -> str:
        prefix = (
            "Tokenizer has no chat_template and fallback rendering does not support"
        )
        if self.chat_template.assistant_pattern_type in (
            "think_prefix",
            "kimi_k2_thinking",
            "deepseek_r1_distill",
        ):
            raise ValueError(
                f"{prefix} assistant_pattern_type="
                f"{self.chat_template.assistant_pattern_type!r}."
            )
        if tool:
            raise ValueError(f"{prefix} tools.")
        for msg, raw_msg in zip(messages, raw_messages):
            role = msg["role"]
            if role not in ("system", "user", "assistant"):
                raise ValueError(f"{prefix} role {role!r}.")
            for field, source in (
                ("tools", raw_msg),
                ("tool_calls", msg),
                ("reasoning_content", raw_msg),
            ):
                if source.get(field):
                    raise ValueError(f"{prefix} {field}.")

        warnings.warn(
            "Tokenizer does not have a chat_template, using fallback rendering."
        )
        parts = []
        bos_token = getattr(self.tokenizer, "bos_token", None)
        user_header = self.chat_template.user_header or ""
        assistant_header = self.chat_template.assistant_header or ""
        end_of_turn = self.chat_template.end_of_turn_token or ""

        if bos_token:
            parts.append(bos_token)

        for msg in messages:
            if msg["role"] == "system":
                parts.append(msg["content"])
            elif msg["role"] == "user":
                parts.append(f"{user_header}{msg['content']}")
            elif msg["role"] == "assistant":
                parts.append(f"{assistant_header}{msg['content']}{end_of_turn}")
        return "".join(parts)

    def trim_conversation(self, conversation: "Conversation") -> List[dict]:
        conversation = [self._normalize_message(message) for message in conversation]
        trimmed: List[dict] = []

        if conversation and conversation[0]["role"] == "system":
            warnings.warn(
                "The first message is from system, we will use the system prompt from the data and ignore the system prompt from the template"
            )
            trimmed.append(conversation[0])
            conversation = conversation[1:]

        while conversation and conversation[0]["role"] != "user":
            warnings.warn(
                f"Dropping leading '{conversation[0]['role']}' message before the first user turn."
            )
            conversation = conversation[1:]

        for j, sentence in enumerate(conversation):
            role = sentence["role"]
            if j > 0:
                prev_role = conversation[j - 1]["role"]
                if role == "tool" and prev_role not in ["assistant", "tool"]:
                    warnings.warn(
                        f"A 'tool' message must follow an 'assistant' or 'tool' message, but was preceded by '{prev_role}'. Conversation truncated."
                    )
                    break
                if role == "assistant" and prev_role not in ["user", "tool"]:
                    warnings.warn(
                        f"An 'assistant' message must follow a 'user' or 'tool' message, but was preceded by '{prev_role}'. Conversation truncated."
                    )
                    break
            trimmed.append(sentence)
        return trimmed

    def render_with_boundaries(
        self,
        conversation: "Conversation",
        tool: Optional[List[Dict]] = None,
        *,
        trimmed: bool = False,
        **kwargs,
    ) -> Optional[Tuple[str, str]]:
        if not trimmed:
            conversation = self.trim_conversation(conversation)
        messages = []
        raw_messages = []

        if conversation and conversation[0]["role"] == "system":
            raw_messages.append(conversation[0])
            messages.append(self._prepare_system_message(conversation[0]))
            conversation = conversation[1:]
        elif self.system_prompt:
            system_message = {"role": "system", "content": self.system_prompt}
            raw_messages.append(system_message)
            messages.append(system_message)

        for sentence in conversation:
            raw_messages.append(sentence)
            messages.append(self._sanitize_message(sentence))
        if not messages:
            warnings.warn(
                "Skipping conversation with no 'user' turn: nothing to render."
            )
            return None
        fallback = (
            self.allow_chat_template_fallback
            and self._tokenizer_lacks_chat_template(**kwargs)
        )

        payload_kwargs = {
            k: v for k, v in kwargs.items() if k in self.accepted_dataset_columns
        }
        control_kwargs = {
            k: v for k, v in kwargs.items() if k not in self.accepted_dataset_columns
        }

        def render_fn(rows, tools, row_options):
            if fallback:
                return self._render_fallback_conversation(
                    rows, tool=tools, raw_messages=raw_messages
                )
            return self.apply_chat_template(
                rows, tool=tools, **{**control_kwargs, **row_options}
            )

        return _render_with_boundaries(
            render_fn, self._markers, messages, tool, payload_kwargs
        )

    def render(
        self,
        conversation: "Conversation",
        tool: Optional[List[Dict]] = None,
        **kwargs,
    ) -> Optional[str]:
        rendered = self.render_with_boundaries(conversation, tool=tool, **kwargs)
        return None if rendered is None else rendered[0]

    def tokenize_rendered(
        self,
        text: str,
        max_length: Optional[int],
        *,
        train_only_last_turn: bool = False,
        boundaries: Optional[str] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return _tokenize_and_mask_text(
            self.tokenizer,
            text,
            self.assistant_pattern,
            max_length=max_length,
            train_only_last_turn=train_only_last_turn,
            ignore_tokens=self.chat_template.ignore_token,
            select_matches=self._select_matches,
            boundaries=boundaries,
        )

    def parse(
        self,
        conversation: "Conversation",
        max_length: int,
        preformatted: bool = False,
        train_only_last_turn: bool = False,
        tool: Optional[List[Dict]] = None,
        **kwargs,
    ) -> Dict[str, List[torch.Tensor]]:
        boundaries = None
        if not preformatted:
            rendered = self.render_with_boundaries(conversation, tool=tool, **kwargs)
            if rendered is None:
                return None
            conversation, boundaries = rendered
        return self.tokenize_rendered(
            conversation,
            max_length,
            train_only_last_turn=train_only_last_turn,
            boundaries=boundaries,
        )


class HarmonyParser(Parser):
    def __init__(self, tokenizer: PreTrainedTokenizer, chat_template: ChatTemplate):
        super().__init__(tokenizer, chat_template)
        self.default_reasoning_level = "low"

    def build_single_turn_prompt(
        self,
        prompt_text: str,
        role: str,
        content: str,
    ) -> str:
        """Embed user message into the required prompt template."""
        if role == "system":
            prompt_text = f"<|start|>system<|message|>{content}<|end|>"
        elif role == "assistant_reasoning_effort":
            prompt_text = f"<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: 2025-06-28\n\nReasoning: {content.lower()}\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>"
        elif role == "user":
            prompt_text += f"<|start|>user<|message|>{content}<|end|>"
        elif role == "assistant_analysis":
            prompt_text += (
                f"<|start|>assistant<|channel|>analysis<|message|>{content}<|end|>"
            )
        elif role == "assistant_commentary":
            prompt_text += (
                f"<|start|>assistant<|channel|>commentary<|message|>{content}<|end|>"
            )
        elif role == "assistant_final":
            prompt_text += (
                f"<|start|>assistant<|channel|>final<|message|>{content}<|end|>"
            )
        else:
            raise ValueError(f"Unknown role: {role}")
        return prompt_text

    def _render(self, conversation):
        prompt_text = ""
        for j, message in enumerate(conversation):
            if j == 0 and (
                message["role"] != "system"
                and message["role"] != "assistant_reasoning_effort"
            ):
                prompt_text = self.build_single_turn_prompt(
                    prompt_text,
                    "assistant_reasoning_effort",
                    self.default_reasoning_level,
                )
            prompt_text = self.build_single_turn_prompt(
                prompt_text, message["role"], message["content"]
            )
        return prompt_text

    def parse(
        self,
        conversation: "Conversation",
        max_length: int,
        preformatted: bool = False,
        train_only_last_turn: bool = False,
        tool: Optional[List[Dict]] = None,
        **kwargs,
    ) -> List[torch.Tensor]:
        if preformatted:
            boundaries = conversation
        else:
            conversation, boundaries = _render_with_boundaries(
                self._render, ("<|start|>",), conversation
            )

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.unk_token_id

        encoding = self.tokenizer(
            conversation,
            return_offsets_mapping=True,
            max_length=max_length,
            truncation=True,
            return_tensors="pt",
            add_special_tokens=False,
        )
        input_ids = encoding.input_ids[0]
        offsets = encoding.offset_mapping[0]
        loss_mask = torch.zeros(len(input_ids), dtype=torch.long)

        # Find spans of assistant responses using regex
        # We match `<|start|>assistant` and only extract the content following it.
        # This continues until `<|start|>user<|message|>` appears, or until the end of the string.
        pattern = re.compile(
            r"<\|start\|>assistant([\s\S]*?)(?=<\|start\|>user<\|message\|>|$)"
        )

        # Find all matching segments
        matches = list(pattern.finditer(boundaries))
        if train_only_last_turn and matches:
            matches = [matches[-1]]  # Only keep the last match

        for match in matches:
            # match.start(0) is the start index of the full match (including `<|start|>assistant`)
            # match.start(1) is the start index of the first capture group (excluding `<|start|>assistant`)
            # match.end(1) is the end index of the content
            start_char = match.start(1)
            end_char = match.end(1)

            # Map character indices to token indices
            for idx, (ts, te) in enumerate(offsets):
                # Set mask to 1 only if the token's character range falls entirely within the "content area"
                if ts >= start_char and te <= end_char:
                    loss_mask[idx] = 1

        return input_ids, loss_mask


class ThinkingParser(GeneralParser):
    """
    Parser for thinking/reasoning models.

    This parser processes the entire conversation (not just the last turn).
    It handles reasoning_content and tool_calls in assistant messages.
    The loss mask covers from assistant_header to end_of_turn_token (inclusive).
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        chat_template: ChatTemplate,
    ):
        super().__init__(tokenizer, chat_template)
        self.standard_keys = {
            "role",
            "content",
            "tool_calls",
            "reasoning_content",
            "name",
            "tool_call_id",
        }

    def _sanitize_message(self, message: dict) -> dict:
        cleaned = super()._sanitize_message(message)
        reasoning = cleaned.get("reasoning_content")
        if reasoning is None or (
            self._select_plain_think_turns is not None
            and isinstance(reasoning, str)
            and not reasoning.strip()
        ):
            cleaned.pop("reasoning_content", None)
        return cleaned

    def apply_chat_template(self, messages, tool, **kwargs) -> str:
        """Apply chat template to all messages, handling reasoning_content and tool_calls."""
        pattern_type = self.chat_template.assistant_pattern_type
        tools_arg = tool if tool else None

        if pattern_type == "kimi_k2_thinking":
            prepared = []
            for msg in messages:
                item = dict(msg)
                if (
                    item.get("role") == "assistant"
                    and item.get("reasoning_content") is None
                    and isinstance(item.get("content"), str)
                ):
                    inline_rc, body = _split_inline_think(item["content"])
                    if inline_rc is not None:
                        item["reasoning_content"] = inline_rc
                        item["content"] = body
                prepared.append(item)
            if (
                prepared
                and prepared[-1]["role"] == "assistant"
                and not prepared[-1].get("tool_calls")
            ):
                last = prepared[-1]
                prefix = self.tokenizer.apply_chat_template(
                    prepared[:-1],
                    tokenize=False,
                    add_generation_prompt=True,
                    add_special_tokens=False,
                    tools=tools_arg,
                    **kwargs,
                )
                role_name = last.get("name") or "assistant"
                default_hdr = "<|im_assistant|>assistant<|im_middle|>"
                if role_name != "assistant" and prefix.endswith(default_hdr):
                    prefix = (
                        prefix[: -len(default_hdr)]
                        + f"<|im_assistant|>{role_name}<|im_middle|>"
                    )
                rc = last.get("reasoning_content") or ""
                body = _render_kimi_content(last.get("content"))
                return f"{prefix}<think>{rc}</think>{body}{self._end_of_turn_token()}"
            messages = prepared

        elif (
            pattern_type == "deepseek_r1_distill"
            and messages
            and messages[-1]["role"] == "assistant"
            and not messages[-1].get("tool_calls")
        ):
            last = messages[-1]
            prefix = self.tokenizer.apply_chat_template(
                messages[:-1],
                tokenize=False,
                add_generation_prompt=True,
                add_special_tokens=False,
                tools=tools_arg,
                **kwargs,
            )
            raw_content = last.get("content") or ""
            rc = last.get("reasoning_content")
            if rc is None and isinstance(raw_content, str):
                rc, body = _split_inline_think(raw_content)
            else:
                body = raw_content
            eos = self._end_of_turn_token()
            if prefix.endswith(self.assistant_message_separator):
                thought = rc.lstrip("\n") if isinstance(rc, str) and rc else ""
                return f"{prefix}{thought}</think>{body}{eos}"
            if prefix.endswith("<｜tool▁outputs▁end｜>"):
                if isinstance(rc, str) and rc:
                    return f"{prefix}<think>\n{rc.lstrip(chr(10))}</think>{body}{eos}"
                return f"{prefix}{body}{eos}"

        # See GeneralParser.apply_chat_template: pass `None` rather than an empty
        # list so templates don't enter tool-use mode when there are no tools.
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            add_special_tokens=False,
            tools=tools_arg,
            **kwargs,
        )

    def render_with_boundaries(
        self,
        conversation: "Conversation",
        tool: Optional[List[Dict]] = None,
        *,
        trimmed: bool = False,
        **kwargs,
    ) -> Optional[Tuple[str, str]]:
        if self.chat_template.enable_thinking is not None:
            kwargs["enable_thinking"] = self.chat_template.enable_thinking
        return super().render_with_boundaries(
            conversation, tool=tool, trimmed=trimmed, **kwargs
        )


class DeepSeekV4Parser(ThinkingParser):
    """Render DeepSeek-V4 conversations with its official Python encoder."""

    allow_chat_template_fallback = False
    accepted_dataset_columns: frozenset[str] = frozenset(
        {
            "enable_thinking",
            "context",
            "drop_thinking",
            "add_default_bos_token",
            "reasoning_effort",
        }
    )

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        chat_template: ChatTemplate,
    ):
        super().__init__(tokenizer, chat_template)
        self.standard_keys.update(
            {
                "content_blocks",
                "mask",
                "response_format",
                "task",
                "tools",
                "wo_eos",
            }
        )

    def _sanitize_message(self, message: dict) -> dict:
        cleaned = {k: v for k, v in message.items() if k in self.standard_keys}
        tool_calls = cleaned.get("tool_calls")
        if isinstance(tool_calls, str):
            try:
                tool_calls = json.loads(tool_calls)
            except json.JSONDecodeError:
                warnings.warn(
                    "Failed to parse tool_calls JSON string, removing tool_calls"
                )
                cleaned.pop("tool_calls", None)
                return cleaned

        if isinstance(tool_calls, list):
            sanitized_tool_calls = []
            for tool_call in tool_calls:
                if not isinstance(tool_call, dict):
                    continue
                function = tool_call.get("function")
                if not isinstance(function, dict):
                    continue
                arguments = function.get("arguments", "{}")
                # The DSML renderer decodes JSON before inserting argument
                # values. Expose escaped delimiters to the same boundary check.
                if isinstance(arguments, str) and "\\u" in arguments:
                    try:
                        decoded = json.loads(arguments)
                    except json.JSONDecodeError:
                        pass  # Preserve the encoder's raw-string fallback.
                    else:
                        if isinstance(decoded, dict):
                            arguments = decoded
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments, ensure_ascii=False)
                sanitized_tool_calls.append(
                    {
                        "id": tool_call.get("id", ""),
                        "type": tool_call.get("type", "function"),
                        "function": {
                            "name": function.get("name", ""),
                            "arguments": arguments,
                        },
                    }
                )
            cleaned["tool_calls"] = sanitized_tool_calls

        return cleaned

    def _prepare_system_message(self, message: dict) -> dict:
        return self._sanitize_message(message)

    def apply_chat_template(self, messages, tool, **kwargs) -> str:
        messages = [dict(message) for message in messages]
        if tool:
            for message in messages:
                if message["role"] in ("system", "developer"):
                    message.setdefault("tools", tool)
                    break
            else:
                messages.insert(0, {"role": "system", "content": "", "tools": tool})

        enable_thinking = kwargs.pop("enable_thinking", False)
        return encode_deepseek_v4_messages(
            messages,
            thinking_mode="thinking" if enable_thinking else "chat",
            context=kwargs.pop("context", None),
            drop_thinking=kwargs.pop("drop_thinking", True),
            add_default_bos_token=kwargs.pop("add_default_bos_token", True),
            reasoning_effort=kwargs.pop("reasoning_effort", None),
        )


class DeepSeekV32Parser(DeepSeekV4Parser):
    """Render DeepSeek-V3.2 conversations with its official Python encoder."""

    accepted_dataset_columns: frozenset[str] = frozenset(
        {
            "enable_thinking",
            "context",
            "drop_thinking",
            "add_default_bos_token",
        }
    )

    def set_assistant_pattern(self, chat_template: ChatTemplate):
        raw_header = self.assistant_message_separator or ""
        header = re.escape(raw_header)
        end = re.escape(self._end_of_turn_token())
        if raw_header.endswith("<think>"):
            tool_resume = re.escape("</function_results>\n\n<think>")
        elif raw_header.endswith("</think>"):
            tool_resume = re.escape("</function_results>\n\n</think>")
        else:
            raise ValueError(
                "DeepSeekV32Parser requires assistant_header ending with "
                "'<think>' or '</think>'"
            )
        self.assistant_pattern = rf"(?:{header}|{tool_resume})([\s\S]*?(?:{end}|$))"

    def apply_chat_template(self, messages, tool, **kwargs) -> str:
        prepared = []
        for message in messages:
            item = dict(message)
            if (
                item.get("role") == "assistant"
                and item.get("reasoning_content") is None
                and isinstance(item.get("content"), str)
            ):
                inline_rc, body = _split_inline_think(item["content"])
                if inline_rc is not None:
                    item["reasoning_content"] = inline_rc
                    item["content"] = body
            prepared.append(item)
        if tool:
            for item in prepared:
                if item["role"] in ("system", "developer"):
                    item.setdefault("tools", tool)
                    break
            else:
                prepared.insert(0, {"role": "system", "content": "", "tools": tool})

        enable_thinking = kwargs.pop("enable_thinking", False)
        return encode_deepseek_v32_messages(
            prepared,
            thinking_mode="thinking" if enable_thinking else "chat",
            context=kwargs.pop("context", None),
            drop_thinking=kwargs.pop("drop_thinking", True),
            add_default_bos_token=kwargs.pop("add_default_bos_token", True),
        )


class MuseParser(ThinkingParser):
    """Loss mask for Muse Spark's rendered Harmony messages.

    Rendering stays on ``tokenizer.apply_chat_template``. This parser does not
    build the text and does not pass ``enable_thinking``. The checkpoint emits
    one assistant message per span, so a single header and end token cannot
    describe them:

    - ``to=self`` reasoning, closed by ``<|eom|>``
    - ``to=commentary`` intermediate text, closed by ``<|eom|>``
    - ``to=<tool name>`` tool-call arguments, closed by ``<|eom|>`` or ``<|eot|>``
    - ``to=user`` final answer, closed by ``<|eot|>``

    Each of those interiors is supervised, and so is its closing token. A
    final span cut off by the generation length cap has no closing token; it
    is supervised up to the end of the text, and no closer is added. The
    ``<|start|>assistant to=…<|message|>`` prefix is not. System, user, and
    tool-result turns stay unsupervised.

    ``train_only_last_turn`` keeps every span of the last assistant turn.
    Reasoning and the answer are separate spans of that turn. A user, tool,
    or system message ends the previous turn and leaves it as context.
    """

    allow_chat_template_fallback = False
    accepted_dataset_columns: frozenset[str] = frozenset(
        {"reasoning_effort", "current_date", "cutoff_date"}
    )

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        chat_template: ChatTemplate,
    ):
        super().__init__(tokenizer, chat_template)
        self.standard_keys.update({"recipient", "end_turn"})

    def _sanitize_message(self, message: dict) -> dict:
        # Keep arguments as objects. The Muse Jinja rejects argument strings.
        return Parser._sanitize_message(self, message)

    def set_assistant_pattern(self, chat_template: ChatTemplate):
        del chat_template
        self.assistant_pattern = r"<\|start\|>assistant to=.*?<\|message\|>([\s\S]*?(?:<\|eom\|>|<\|eot\|>|$))"

    def _boundary_markers(self, template: ChatTemplate) -> Tuple[str, ...]:
        del template
        return ("<|start|>", "<|eom|>", "<|eot|>", "<|message|>")

    def _select_matches(self, matches, conversation, train_only_last_turn):
        if not train_only_last_turn or not matches:
            return matches
        # One Muse assistant turn renders as several spans. Keep the whole
        # trailing run; the next user, tool, or system message starts a new one.
        start = 0
        boundary = re.compile(
            r"<\|start\|>(?:user|system|developer)<\|message\|>|<\|start\|>tool "
        )
        for index in range(1, len(matches)):
            between = conversation[matches[index - 1].end() : matches[index].start()]
            if boundary.search(between):
                start = index
        return matches[start:]


class GLMParser(ThinkingParser):
    """Render GLM templates while preserving reasoning and tool-result identity."""

    def apply_chat_template(self, messages, tool, **kwargs) -> str:
        kwargs.setdefault("enable_thinking", False)
        return super().apply_chat_template(messages, tool, **kwargs)


class Qwen4Parser(Parser):
    """Parser for Qwen4's segment-based ``Qwen4ChatEncoder`` protocol.

    Encodes each ``EncodeSegment`` directly via ``tokenizer.tokenize_segment``
    with its exact ``allow_special`` and ``trainable`` flags so data segments
    preserve anti-injection boundaries and loss masks match Qwen4's supervision
    contract without flattening to a string.
    """

    accepted_dataset_columns: frozenset[str] = frozenset(
        {"enable_thinking", "reasoning_effort", "preserve_thinking"}
    )
    _OFF_HEADER = "<|im_start|>system\nReasoning effort is set to off."

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        chat_template: ChatTemplate,
    ):
        super().__init__(tokenizer, chat_template)
        self.standard_keys = {
            "role",
            "content",
            "tool_calls",
            "reasoning_content",
            "name",
            "tool_call_id",
            "id",
        }
        self._encoder = None

    def _normalize_message(self, message: dict) -> dict:
        normalized = super()._normalize_message(message)
        if normalized["role"] == "developer":
            normalized["role"] = "system"
        if normalized.get("reasoning_content") is None and "reasoning" in normalized:
            normalized["reasoning_content"] = normalized.pop("reasoning")
        return normalized

    def _sanitize_message(self, message: dict) -> dict:
        cleaned = {k: v for k, v in message.items() if k in self.standard_keys}
        tool_calls = cleaned.get("tool_calls")
        if isinstance(tool_calls, str):
            try:
                parsed = json.loads(tool_calls)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"tool_calls is not valid JSON: {tool_calls!r}"
                ) from exc
            if not isinstance(parsed, list):
                raise ValueError(
                    f"tool_calls JSON must decode to a list, got {type(parsed).__name__}"
                )
            cleaned["tool_calls"] = parsed
        return cleaned

    def _prepare_messages(self, conversation: "Conversation") -> Optional[List[dict]]:
        normalized = [self._normalize_message(message) for message in conversation]
        messages: List[dict] = []

        idx = 0
        while idx < len(normalized) and normalized[idx]["role"] == "system":
            if idx == 0 and self.chat_template.system_prompt:
                warnings.warn(
                    "The first message is from system, we will use the system "
                    "prompt from the data and ignore the system prompt from "
                    "the template"
                )
            messages.append(self._sanitize_message(normalized[idx]))
            idx += 1

        if idx == 0 and self.chat_template.system_prompt:
            messages.append(
                {"role": "system", "content": self.chat_template.system_prompt}
            )

        rest = normalized[idx:]
        while rest and rest[0]["role"] != "user":
            warnings.warn(
                f"Dropping leading '{rest[0]['role']}' message before the first user turn."
            )
            rest = rest[1:]

        if not rest:
            warnings.warn(
                "Skipping conversation with no 'user' turn: nothing to render."
            )
            return None

        for j, sentence in enumerate(rest):
            role = sentence["role"]
            if j > 0:
                prev_role = rest[j - 1]["role"]
                if role == "tool" and prev_role not in ("assistant", "tool"):
                    warnings.warn(
                        f"A 'tool' message must follow an 'assistant' or 'tool' "
                        f"message, but was preceded by '{prev_role}'. "
                        "Conversation truncated."
                    )
                    break
                if role == "assistant" and prev_role not in ("user", "tool"):
                    warnings.warn(
                        f"An 'assistant' message must follow a 'user' or 'tool' "
                        f"message, but was preceded by '{prev_role}'. "
                        "Conversation truncated."
                    )
                    break
            messages.append(self._sanitize_message(sentence))

        return messages

    def _load_encoder_class(self):
        seen_siblings = set()
        for cls in type(self.tokenizer).__mro__:
            module = sys.modules.get(cls.__module__)
            encoder_cls = getattr(module, "Qwen4ChatEncoder", None)
            if callable(encoder_cls):
                return encoder_cls
            if "." in cls.__module__:
                sibling_name = f"{cls.__module__.rsplit('.', 1)[0]}.encoding_qwen4"
                if sibling_name in seen_siblings:
                    continue
                seen_siblings.add(sibling_name)
                sibling = sys.modules.get(sibling_name)
                if sibling is None:
                    try:
                        sibling = importlib.import_module(sibling_name)
                    except ImportError:
                        continue
                encoder_cls = getattr(sibling, "Qwen4ChatEncoder", None)
                if callable(encoder_cls):
                    return encoder_cls
        return None

    def validate_tokenizer(self, *, preformatted: bool = False) -> None:
        if not preformatted:
            self._get_encoder()

    def _get_encoder(self):
        if self._encoder is not None:
            return self._encoder
        if not callable(getattr(self.tokenizer, "tokenize_segment", None)):
            raise ValueError(
                "Qwen4Parser requires a Qwen4Tokenizer providing 'tokenize_segment', "
                f"got {type(self.tokenizer).__name__}. Load the target tokenizer with "
                "trust_remote_code=True (or pass --trust-remote-code)."
            )
        encoder_cls = self._load_encoder_class()
        if encoder_cls is None:
            raise ValueError(
                "Qwen4Parser could not resolve Qwen4ChatEncoder from the tokenizer's "
                "module or sibling 'encoding_qwen4' module."
            )
        self._encoder = encoder_cls(self.tokenizer)
        return self._encoder

    def _encode_segments(
        self,
        segments,
        *,
        max_length: int,
        train_only_last_turn: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        min_trainable_idx = 0
        if train_only_last_turn:
            turn_starts = [
                idx
                for idx, seg in enumerate(segments)
                if seg.allow_special
                and seg.tag == "asst/role"
                and seg.text == "<|im_start|>assistant\n"
            ]
            if turn_starts:
                min_trainable_idx = turn_starts[-1]

        ids: List[int] = []
        mask: List[int] = []
        for idx, segment in enumerate(segments):
            if not segment.text:
                continue
            toks = self.tokenizer.tokenize_segment(
                segment.text, allow_special=segment.allow_special
            )
            ids.extend(toks)
            trainable = bool(segment.trainable) and idx >= min_trainable_idx
            mask.extend([1 if trainable else 0] * len(toks))
            if max_length is not None and len(ids) >= max_length:
                break

        if max_length is not None:
            ids = ids[:max_length]
            mask = mask[:max_length]

        return (
            torch.tensor(ids, dtype=torch.long),
            torch.tensor(mask, dtype=torch.long),
        )

    def _preformatted_pattern(self, text: str) -> str:
        header = re.escape(self.chat_template.assistant_header)
        eot = re.escape(self.chat_template.end_of_turn_token)
        if self.chat_template.enable_thinking is False or text.startswith(
            self._OFF_HEADER
        ):
            return header + r"(?:</think>)?([\s\S]*?(?:" + eot + "|$))"
        return header + r"([\s\S]*?(?:" + eot + "|$))"

    def parse(
        self,
        conversation: "Conversation",
        max_length: int,
        preformatted: bool = False,
        train_only_last_turn: bool = False,
        tool: Optional[List[Dict]] = None,
        **kwargs,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if preformatted:
            return _tokenize_and_mask_text(
                self.tokenizer,
                conversation,
                self._preformatted_pattern(conversation),
                max_length=max_length,
                train_only_last_turn=train_only_last_turn,
                ignore_tokens=self.chat_template.ignore_token,
            )

        messages = self._prepare_messages(conversation)
        if messages is None:
            return None
        if self.chat_template.enable_thinking is not None:
            kwargs["enable_thinking"] = self.chat_template.enable_thinking
        enable_thinking = kwargs.pop("enable_thinking", None)
        reasoning_effort = kwargs.pop("reasoning_effort", None)
        preserve_thinking = kwargs.pop("preserve_thinking", True)
        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise ValueError(f"Unsupported Qwen4 chat template arguments: {unknown}")

        segments = self._get_encoder().encode(
            messages,
            tools=tool if tool else None,
            add_generation_prompt=False,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            preserve_thinking=preserve_thinking,
        )
        return self._encode_segments(
            segments,
            max_length=max_length,
            train_only_last_turn=train_only_last_turn,
        )
