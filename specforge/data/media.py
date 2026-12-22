"""Bind a conversation's media references to placeholder tokens of its prompt.

The text parser renders and masks a prompt without knowing about media. This
module takes the references out of the messages, finds the placeholder each one
belongs to, and declares what the target's processor may expand it into. It
loads no media and builds no server request.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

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
        content = message.get("content") or message.get("value")
        if not isinstance(content, list):
            messages.append(dict(message))
            continue
        parts = []
        for part in content:
            key = _find_media_key(part) if isinstance(part, Mapping) else None
            if key is None:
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
            ref = read_media_ref(part, key, where=f"message {index} {kind}")
            media.append((kind, ref))
            parts.append({"type": kind})
        messages.append({**message, "content": parts})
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


def _build_qwen3_vl_rules(tokenizer: Any) -> dict[str, ExpansionRule]:
    """Qwen3-VL and Qwen3.5 write a timestamp before each group of video frames."""
    image, video, start, end = tokenizer.convert_tokens_to_ids(
        ["<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"]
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


_RULE_BUILDER_BY_MODEL_TYPE: Mapping[str, Callable[[Any], dict[str, ExpansionRule]]] = {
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
    rules = build_rules(tokenizer)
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


def check_media_rendering(
    parser: Any, support: MediaSupport, rules: Mapping[str, ExpansionRule]
) -> None:
    """Fail unless the chat template renders media and assistant turns.

    Some official templates build only an inference prompt and drop assistant
    turns. Every row would then be filtered out as unsupervised.
    """
    media = [(kind, f"/probe/{kind}") for kind in support.kinds]
    conversation = [
        {
            "role": "user",
            "content": [
                *({"type": kind} for kind in support.kinds),
                {"type": "text", "text": "What is this?"},
            ],
        },
        {"role": "assistant", "content": "A probe."},
    ]
    try:
        text = parser.render(conversation)
    except NotImplementedError as exc:
        raise ValueError(f"data.media_kinds is not supported: {exc}") from exc
    input_ids, loss_mask = parser.parse(text, None, preformatted=True)
    input_ids, loss_mask = input_ids.tolist(), loss_mask.tolist()
    slots = bind_media(input_ids, loss_mask, media, support)
    if not any(loss_mask):
        raise ValueError(
            "the chat template does not render assistant turns, so nothing would "
            f"be supervised. Rendered prompt: {text!r}"
        )
    for slot in slots:
        rule = rules[slot["kind"]]
        # after a region's suffix, this element would start another run
        for element in (rule["between"] or [])[len(rule["suffix"]) :][:1]:
            ids = element if isinstance(element, list) else [element]
            if input_ids[slot["end"]] in ids:
                raise ValueError(
                    f"the chat template puts token {input_ids[slot['end']]} after a "
                    f"{slot['kind']} placeholder, which cannot be told apart from "
                    "the expanded media"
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
]
