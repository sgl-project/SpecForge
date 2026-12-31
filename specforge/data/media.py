"""Bind a conversation's media references to placeholder tokens of its prompt.

The text parser renders and masks a prompt without knowing about media. This
module takes the references out of the messages, finds the placeholder each one
belongs to, and declares what the target's processor may expand it into. It
loads no media and builds no server request.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .parse import Parser

#: Content-part keys, and ``type`` values, that carry media.
_KIND_BY_PART_KEY = {
    "audio": "audio",
    "audio_url": "audio",
    "image": "image",
    "image_url": "image",
    "input_audio": "audio",
    "input_image": "image",
    "video": "video",
    "video_url": "video",
}
_REPLY_ROLES = ("assistant", "gpt")
_SYSTEM_ROLES = ("system", "developer")
_REF_PREFIXES = ("/", "file://", "http://", "https://")
#: Inline base64 would put media bytes on the control plane.
_MAX_REF_CHARS = 4096
#: SGLang samples and resizes media with server-wide settings and ignores these.
_PER_INPUT_SETTINGS = (
    "audio_end",
    "audio_start",
    "detail",
    "fps",
    "max_frames",
    "max_pixels",
    "min_pixels",
    "nframes",
    "resized_height",
    "resized_width",
    "total_pixels",
    "video_end",
    "video_start",
)

#: ``{"placeholder_ids", "prefix", "between", "suffix"}``, the wire format of
#: the capture plugin's ``ExpansionRule``.
ExpansionRule = dict[str, Any]


class PlaceholderMismatchError(ValueError):
    """A prompt's placeholders and its conversation's media do not pair up."""


@dataclass(frozen=True)
class MediaSupport:
    """The media one run accepts, and how its target expands each kind.

    ``placeholder_ids`` covers every kind the target has, so a stray placeholder
    of a disabled kind is found too. Tuples keep dataset fingerprints stable.
    """

    kinds: tuple[str, ...]
    placeholder_ids: tuple[tuple[str, int], ...]

    def __post_init__(self) -> None:
        if len(set(self.kinds)) != len(self.kinds):
            raise ValueError(f"kinds repeats a media kind: {self.kinds!r}")
        ids = [token_id for _, token_id in self.placeholder_ids]
        if len(set(ids)) != len(ids):
            raise ValueError(
                "placeholder_ids must map each media kind to a distinct "
                f"token ID, got {self.placeholder_ids!r}"
            )

    @property
    def kind_by_placeholder_id(self) -> dict[int, str]:
        return {token_id: kind for kind, token_id in self.placeholder_ids}


def _find_media_key(part: Mapping[str, Any]) -> str | None:
    for key in _KIND_BY_PART_KEY:
        # Arrow fills keys that only other rows set with None
        if part.get("type") == key or part.get(key) is not None:
            return key
    return None


def read_media_ref(part: Mapping[str, Any], key: str, *, where: str) -> str:
    """Return the reference under ``key``, which the capture server will open."""
    value = next(
        (part[name] for name in (key, "url", "path") if part.get(name) is not None),
        None,
    )
    nested = value if isinstance(value, Mapping) else {}
    settings = [
        name
        for name in _PER_INPUT_SETTINGS
        if part.get(name) is not None or nested.get(name) is not None
    ]
    if settings:
        raise ValueError(
            f"{where} sets {settings}, which the capture server would ignore. Set "
            "sampling and resizing for all inputs with SGLang's --mm-process-config, "
            "cut clips beforehand, and remove these keys from the dataset."
        )
    if nested:
        value = nested.get("url")
    return validate_media_ref(value, where=where)


def validate_media_ref(value: Any, *, where: str) -> str:
    """Check that ``value`` is a path or URL reference rather than inline bytes."""
    if (
        not isinstance(value, str)
        or not value.startswith(_REF_PREFIXES)
        or len(value) > _MAX_REF_CHARS
    ):
        raise ValueError(
            f"{where} needs an absolute path or an http(s) or file URL that the "
            f"capture server can read, got {str(value)[:100]!r}"
        )
    return value


def take_media(
    conversation: Sequence[Mapping[str, Any]], kinds: Sequence[str]
) -> tuple[list[dict[str, Any]], list[tuple[str, str]]]:
    """Split off media: return template-ready messages and ordered ``(kind, ref)``.

    Raises for a kind outside ``kinds``. The chat template would render its
    placeholder and the draft would train without the media.
    """
    messages: list[dict[str, Any]] = []
    media: list[tuple[str, str]] = []
    for index, message in enumerate(conversation):
        content = (
            message["content"]
            if message.get("content") is not None
            else message.get("value")
        )
        if not isinstance(content, list):
            messages.append(dict(message))
            continue
        role = message.get("role") or message.get("from")
        parts = []
        for part in content:
            key = _find_media_key(part) if isinstance(part, Mapping) else None
            if key is None:
                if isinstance(part, Mapping) and any(
                    value is None for value in part.values()
                ):
                    part = {k: v for k, v in part.items() if v is not None}
                parts.append(part)
                continue
            kind = _KIND_BY_PART_KEY[key]
            if kind not in kinds:
                enabled = f"accepts only {list(kinds)}" if kinds else "is text-only"
                raise ValueError(
                    f"message {index} contains {key!r} content, but this run "
                    f"{enabled} and would train on its placeholder without the "
                    "media. Enable the kind with data.media_kinds, or remove rows "
                    f"with it from the dataset. Content part: {str(part)[:100]}"
                )
            if role in _REPLY_ROLES:
                raise ValueError(
                    f"message {index} is an assistant reply and contains {key!r} "
                    "content; media is supported in prompts only"
                )
            if role in _SYSTEM_ROLES:
                raise ValueError(
                    f"message {index} is a system message and contains {key!r} "
                    "content; system messages cannot contain media"
                )
            ref = read_media_ref(part, key, where=f"message {index} {kind}")
            media.append((kind, ref))
            parts.append({"type": kind})
        rewritten = {k: v for k, v in message.items() if k != "value"}
        rewritten["content"] = parts
        messages.append(rewritten)
    return messages, media


def bind_media(
    input_ids: Sequence[int],
    loss_mask: Sequence[int],
    media: Sequence[tuple[str, str]],
    support: MediaSupport,
) -> list[dict[str, Any]]:
    """Return one ``{kind, ref, start, end}`` slot per reference, in prompt order."""
    kind_by_placeholder_id = support.kind_by_placeholder_id
    placeholders = [
        (position, kind_by_placeholder_id[token_id])
        for position, token_id in enumerate(input_ids)
        if token_id in kind_by_placeholder_id
    ]
    if [kind for _, kind in placeholders] != [kind for kind, _ in media]:
        raise PlaceholderMismatchError(
            f"the rendered prompt has placeholders for "
            f"{[kind for _, kind in placeholders]}, but the conversation has media "
            f"{[kind for kind, _ in media]}. Text must not contain a literal media "
            "placeholder, and the chat template must render every media part."
        )
    slots = []
    for (position, kind), (_, ref) in zip(placeholders, media, strict=True):
        if loss_mask[position]:
            raise ValueError(
                f"the {kind} placeholder at token {position} is inside a supervised "
                "reply; media is supported in prompts only"
            )
        slots.append({"kind": kind, "ref": ref, "start": position, "end": position + 1})
    return slots


_QWEN3_VL_SPECIAL_TOKENS = (
    "<|image_pad|>",
    "<|video_pad|>",
    "<|vision_start|>",
    "<|vision_end|>",
)


def _require_special_token_ids(
    tokenizer: Any, tokens: Sequence[str], *, model_type: str
) -> list[int]:
    ids = tokenizer.convert_tokens_to_ids(list(tokens))
    unk_id = getattr(tokenizer, "unk_token_id", None)
    missing = [
        token
        for token, token_id in zip(tokens, ids, strict=True)
        if token_id is None
        or isinstance(token_id, bool)
        or not isinstance(token_id, Integral)
        or token_id < 0
        or (unk_id is not None and token_id == unk_id)
        or tokenizer.encode(token, add_special_tokens=False) != [int(token_id)]
    ]
    if missing:
        raise ValueError(
            f"tokenizer is missing special media tokens {missing} required by "
            f"target model_type {model_type!r}"
        )
    resolved = [int(token_id) for token_id in ids]
    if len(set(resolved)) != len(resolved):
        raise ValueError(
            f"tokenizer maps special media tokens {list(tokens)} to duplicate "
            f"IDs {resolved} for target model_type {model_type!r}"
        )
    return resolved


def _build_qwen3_vl_rules(tokenizer: Any, model_type: str) -> dict[str, ExpansionRule]:
    """Qwen3-VL and Qwen3.5 write a timestamp before each group of video frames."""
    image, video, start, end = _require_special_token_ids(
        tokenizer, _QWEN3_VL_SPECIAL_TOKENS, model_type=model_type
    )
    timestamp_ids = sorted(
        {
            token_id
            for digit in range(10)
            for token_id in tokenizer.encode(
                f"<{digit}{digit}.{digit} seconds>", add_special_tokens=False
            )
        }
    )
    return {
        "image": {
            "placeholder_ids": [image],
            "prefix": [],
            "between": None,
            "suffix": [],
        },
        "video": {
            "placeholder_ids": [video],
            "prefix": [timestamp_ids, start],
            "between": [end, timestamp_ids, start],
            "suffix": [end],
        },
    }


_RULE_BUILDER_BY_MODEL_TYPE: Mapping[
    str, Callable[[Any, str], dict[str, ExpansionRule]]
] = {
    "qwen3_vl": _build_qwen3_vl_rules,
    "qwen3_vl_moe": _build_qwen3_vl_rules,
    "qwen3_5": _build_qwen3_vl_rules,
    "qwen3_5_moe": _build_qwen3_vl_rules,
}


def resolve_media_support(
    model_type: str, tokenizer: Any, kinds: Sequence[str]
) -> tuple[MediaSupport, dict[str, ExpansionRule]]:
    """Resolve a target's placeholders, and its expansion rules for ``kinds``."""
    build_rules = _RULE_BUILDER_BY_MODEL_TYPE.get(model_type)
    if build_rules is None:
        raise ValueError(
            f"no media expansion rules for target model_type {model_type!r}; "
            f"supported: {sorted(_RULE_BUILDER_BY_MODEL_TYPE)}"
        )
    rules = build_rules(tokenizer, model_type)
    unsupported = sorted(set(kinds) - set(rules))
    if unsupported:
        raise ValueError(
            f"target model_type {model_type!r} has no expansion rule for "
            f"{unsupported}; supported kinds: {sorted(rules)}"
        )
    support = MediaSupport(
        kinds=tuple(kinds),
        placeholder_ids=tuple(
            (kind, rule["placeholder_ids"][0]) for kind, rule in rules.items()
        ),
    )
    return support, {kind: rules[kind] for kind in kinds}


def check_media_rendering(parser: Parser, support: MediaSupport) -> None:
    """Fail unless the chat template renders media and assistant turns.

    Some official templates build only an inference prompt and drop assistant
    turns. Every row would then be filtered out as unsupervised.
    """
    media = [(kind, f"/probe/{kind}") for kind in support.kinds]
    reply: dict[str, Any] = {"role": "assistant", "content": "A probe."}
    if parser.chat_template.enable_thinking:
        reply["reasoning_content"] = "A probe."
    conversation = [
        {
            "role": "user",
            "content": [
                *({"type": kind} for kind in support.kinds),
                {"type": "text", "text": "What is this?"},
            ],
        },
        reply,
    ]
    try:
        text = parser.render(conversation)
    except NotImplementedError as exc:
        raise ValueError(f"data.media_kinds is not supported: {exc}") from exc
    input_ids, loss_mask = parser.parse(text, None, preformatted=True)
    input_ids, loss_mask = input_ids.tolist(), loss_mask.tolist()
    bind_media(input_ids, loss_mask, media, support)
    if not any(loss_mask):
        raise ValueError(
            "the chat template does not render assistant turns, so nothing would "
            f"be supervised. Rendered prompt: {text!r}"
        )


__all__ = [
    "ExpansionRule",
    "MediaSupport",
    "PlaceholderMismatchError",
    "bind_media",
    "check_media_rendering",
    "read_media_ref",
    "resolve_media_support",
    "take_media",
    "validate_media_ref",
]
