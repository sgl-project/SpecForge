"""Image and video prompts for online SGLang capture."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .jsonl import iter_json_records
from .prompt_builder import PromptTaskDict, _prompt_from_record


def _media_path(value, directory: Path) -> str:
    """Resolve one media reference relative to the dataset.

    Args:
        value: A path, data URI, or OpenAI-style object with a `url` field.
        directory: Directory containing the dataset file.

    Returns:
        An absolute local path or the original data URI.
    """
    if isinstance(value, dict):
        value = value.get("url")
    if not isinstance(value, str) or not value:
        raise ValueError("expected a non-empty media path or data URI")
    if value.startswith("data:"):
        return value
    if "://" in value and not value.startswith("file://"):
        raise ValueError("use a local media path or data URI, not a remote URL")
    return str((directory / value.removeprefix("file://")).resolve(strict=True))


def _media(row, directory):
    """Collect media listed outside the conversation turns.

    Args:
        row: Dataset record with optional image and video fields.
        directory: Base directory for relative paths.

    Returns:
        Ordered lists of resolved references keyed by `image` and `video`.
    """
    if any(row.get(key) for key in ("audio", "audios", "audio_data")):
        raise ValueError("audio is not supported for multimodal capture")
    media = {}
    for kind in ("image", "video"):
        fields = [
            k for k in (kind, kind + "s", kind + "_data") if row.get(k) is not None
        ]
        if len(fields) > 1:
            raise ValueError(f"conflicting media fields: {fields}")
        values = row[fields[0]] if fields else []
        if not isinstance(values, list):
            values = [values]
        media[kind] = [_media_path(v, directory) for v in values]
    return media


def _render(row, directory, processor, parser):
    """Render an OpenAI or ShareGPT conversation with one placeholder per media item.

    Args:
        row: Conversation including the assistant response.
        directory: Base directory for relative paths.
        processor: Target processor that applies the chat template.
        parser: SpecForge parser that normalizes roles and selects template options.

    Returns:
        The rendered text and media references in placeholder order per modality.
    """
    turns = row.get("messages", row.get("conversations"))
    if not isinstance(turns, list) or not turns:
        raise ValueError("expected non-empty messages or conversations")
    pending = _media(row, directory)
    media = {"image": [], "video": []}
    messages = []
    for turn in turns:
        if not isinstance(turn, dict):
            raise TypeError("each message must be an object")
        message = parser._normalize_message(turn)
        content = message["content"]
        if isinstance(content, str) and message["role"] == "user":
            parts = re.split(r"(<image>|<video>)", content)
            if len(parts) > 1:
                content = [
                    {"type": part[1:-1]} if i % 2 else {"type": "text", "text": part}
                    for i, part in enumerate(parts)
                    if part
                ]
        if isinstance(content, list):
            blocks = []
            for part in content:
                name = part["type"]
                if name == "text":
                    blocks.append(part)
                    continue
                kind = name.removesuffix("_url")
                if kind not in media or message["role"] != "user":
                    raise ValueError(f"unsupported {name} block for {message['role']}")
                value = part.get(name, part.get("path"))
                if value is not None:
                    path = _media_path(value, directory)
                elif pending[kind]:
                    path = pending[kind].pop(0)
                else:
                    raise ValueError(f"missing source for {kind} placeholder")
                media[kind].append(path)
                blocks.append({"type": kind})
            message["content"] = blocks
        messages.append(message)
    if any(pending.values()):
        raise ValueError(
            "unmatched media: supply a placeholder for every image or video"
        )

    kwargs = {
        k: row[k] for k in parser.accepted_dataset_columns if row.get(k) is not None
    }
    if parser.chat_template.enable_thinking is not None:
        kwargs.setdefault("enable_thinking", parser.chat_template.enable_thinking)
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
        tools=row.get("tools"),
        **kwargs,
    )
    return text, media


def _process_config(config):
    """Resolve the producer's media settings and check that managed servers agree.

    Args:
        config: Run configuration with shared and per-server SGLang arguments.

    Returns:
        The shared `--mm-process-config` settings, or an empty dictionary.
    """

    def options(args):
        """Read `--mm-process-config` in either `--flag value` or `--flag=value` form.

        Args:
            args: SGLang command-line tokens for one server.

        Returns:
            The decoded JSON object, or an empty dictionary if the flag is absent.
        """
        for i, arg in enumerate(args):
            if arg == "--mm-process-config":
                return json.loads(args[i + 1])
            if arg.startswith("--mm-process-config="):
                return json.loads(arg.split("=", 1)[1])
        return {}

    common = config.model.sglang_extra_args
    managed = config.deployment.disaggregated.managed_local
    if not managed:
        return options(common)
    configs = [options([*common, *s.extra_args]) for s in managed.capture_servers]
    if any(c != configs[0] for c in configs):
        raise ValueError("all capture servers must use the same --mm-process-config")
    return configs[0]


def _media_inputs(processor, kind, paths, options):
    """Prepare one type of media for the target processor.

    Args:
        processor: Target processor that determines how to handle video frames.
        kind: `image` or `video`.
        paths: Media references in prompt order.
        options: SGLang preprocessing settings for this media type.

    Returns:
        Processor keyword arguments containing media and preprocessing options.
    """
    if kind == "image":
        from sglang.srt.multimodal.media_io import load_image

        images = [load_image(path, gpu_image_decode=False)[0] for path in paths]
        return {"images": images, "images_kwargs": options}

    from transformers import Qwen2VLVideoProcessor, Qwen3VLVideoProcessor

    video_processor = getattr(processor, "video_processor", None)
    if video_processor is None:
        raise ValueError("target processor does not support video")
    if not isinstance(video_processor, (Qwen2VLVideoProcessor, Qwen3VLVideoProcessor)):
        return {"videos": paths, "videos_kwargs": options}

    # SGLang samples Qwen videos before calling the target processor.
    from sglang.srt.multimodal.media_io import load_video
    from sglang.srt.multimodal.qwen_vl_media_processing import (
        _get_processor_video_config,
        preprocess_video_sync,
    )

    videos, metadata = [], []
    for path in paths:
        with load_video(path, use_gpu=False) as reader:
            frames, info = preprocess_video_sync(reader, video_config=options)
        videos.append(frames)
        metadata.append(info)
    kwargs = _get_processor_video_config(options, metadata)
    if isinstance(video_processor, Qwen3VLVideoProcessor):
        kwargs.update(video_metadata=metadata, do_sample_frames=False)
    return {"videos": videos, "videos_kwargs": kwargs}


def _request_text(processor, ids, media, options):
    """Restore the SGLang prompt when a pre-tokenized row omits `text`.

    Args:
        processor: Target processor used to reproduce each media expansion.
        ids: Training token IDs after media expansion.
        media: Ordered image and video references.
        options: Media preprocessing settings keyed by modality.

    Returns:
        Text with each exact expansion, including video timestamps, replaced by
        its original placeholder.
    """
    text = processor.tokenizer.decode(
        ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    for kind, paths in media.items():
        if not paths:
            continue
        token = getattr(processor, f"{kind}_token", None)
        if not token:
            raise ValueError(f"target processor has no {kind} placeholder")
        inputs = _media_inputs(processor, kind, paths, options.get(kind, {}))
        output = processor(
            text=[token * len(paths)], return_text_replacement_offsets=True, **inputs
        )
        replacements = output.get("text_replacement_offsets")
        if not replacements or len(replacements[0]) != len(paths):
            raise ValueError(
                f"cannot restore {kind} placeholders; provide rendered text"
            )
        parts = []
        for item in replacements[0]:
            before, match, text = text.partition(item["replacement"])
            if not match or token in before:
                raise ValueError(f"input_ids do not match the {kind} expansion")
            parts.extend((before, token))
        if token in text:
            raise ValueError(f"unmatched {kind} tokens in input_ids")
        text = "".join([*parts, text])
    return text


def build_multimodal_input_adapter(config, *, min_loss_tokens, loss_mask_filter):
    """Build the producer's input adapter for the selected training objective.

    Args:
        config: Run configuration containing SGLang preprocessing settings.
        min_loss_tokens: Minimum number of supervised tokens per sample.
        loss_mask_filter: Optional objective-specific check on the loss mask.

    Returns:
        A multimodal adapter with the server settings and sample filters.
    """
    return MultimodalServerInputAdapter(
        _process_config(config), min_loss_tokens, loss_mask_filter
    )


@dataclass(frozen=True)
class MultimodalServerInputAdapter:
    options: dict[str, Any]
    min_loss_tokens: int = 1
    loss_mask_filter: Callable[[Sequence[int]], bool] | None = None

    def load_input_tools(self, config):
        """Load the target processor through SGLang without loading model weights.

        Args:
            config: Run configuration specifying the target and tokenizer settings.

        Returns:
            The target processor with its tokenizer and optional padding override.
        """
        import sglang.srt.configs.all_configs  # noqa: F401
        from sglang.srt.hf_transformers.processor import get_processor

        model = config.model
        processor = get_processor(
            model.target_model_path,
            cache_dir=model.cache_dir,
            trust_remote_code=model.trust_remote_code,
        )
        if model.tokenizer_pad_token_id is not None:
            processor.tokenizer.pad_token_id = model.tokenizer_pad_token_id
        return processor

    def _tokenize(self, processor, parser, text, media, data, source):
        """Expand media placeholders before marking assistant tokens for training.

        Args:
            processor: Target processor that expands and tokenizes the prompt.
            parser: SpecForge parser that identifies assistant spans.
            text: Rendered conversation with unexpanded placeholders.
            media: Ordered image and video references.
            data: Sequence length and last-turn supervision settings.
            source: Dataset path and record number for error messages.

        Returns:
            Aligned `input_ids` and `loss_mask`, or `None` for an overlong prompt.
        """
        kwargs = {}
        for kind, paths in media.items():
            if paths:
                options = self.options.get(kind, {})
                kwargs.update(_media_inputs(processor, kind, paths, options))
        inputs = processor(text=[text], return_tensors="pt", **kwargs)
        ids = inputs["input_ids"][0].tolist()
        if len(ids) > data.max_length:
            return None
        # Parse after expansion, including video timestamps and frame delimiters.
        expanded = processor.tokenizer.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        tokens, mask = parser.parse(
            expanded,
            data.max_length,
            preformatted=True,
            train_only_last_turn=data.train_only_last_turn,
        )
        if tokens.tolist() != ids:
            raise ValueError(f"{source}: parser and processor token IDs differ")
        return {"input_ids": ids, "loss_mask": mask.tolist()}

    def prepare_prompts(
        self, config, input_tools, *, draft_config
    ) -> list[PromptTaskDict]:
        """Pair each eligible training sequence with its SGLang request inputs.

        Args:
            config: Run configuration selecting the dataset and preprocessing rules.
            input_tools: Target processor returned by `load_input_tools`.
            draft_config: Unused argument required by `ServerInputAdapter`.

        Returns:
            Tasks containing expanded token IDs, loss masks, and unexpanded
            request text with any media references.
        """
        data = config.data
        path = data.prompts_path or data.train_data_path
        directory = Path(path).parent
        tokenizer = input_tools.tokenizer
        parser = None
        if not data.prompts_path:
            from .preprocessing import _resolve_parser_class
            from .template import TEMPLATE_REGISTRY

            if data.chat_template not in TEMPLATE_REGISTRY.templates:
                raise ValueError(f"unknown chat_template: {data.chat_template}")
            template = TEMPLATE_REGISTRY.get(data.chat_template)
            parser = _resolve_parser_class(template)(tokenizer, template)
        special_ids = tokenizer.encode("", add_special_tokens=True)
        adds_bos = tokenizer.bos_token and special_ids[:1] == [tokenizer.bos_token_id]
        prompts = []
        for source, row in iter_json_records(
            path, max_records=data.max_prompts or None
        ):
            if data.prompts_path or data.is_preformatted:
                text = row.get("text")
                media = _media(row, directory)
            else:
                text, media = _render(row, directory, input_tools, parser)

            if text is not None or not data.prompts_path:
                if not isinstance(text, str) or not text:
                    raise ValueError(f"{source} requires non-empty rendered text")
                if adds_bos:
                    text = text.removeprefix(tokenizer.bos_token)

            record = row
            if not data.prompts_path:
                record = self._tokenize(input_tools, parser, text, media, data, source)
                if record is None:
                    continue
            prompt = _prompt_from_record(
                record,
                source=source,
                max_length=data.max_length,
                min_loss_tokens=self.min_loss_tokens,
                truncate=False,
            )
            if prompt is None:
                continue
            payload = prompt["payload"]
            if self.loss_mask_filter and not self.loss_mask_filter(
                payload["loss_mask"]
            ):
                continue
            if text is None:
                text = _request_text(
                    input_tools, payload["input_ids"], media, self.options
                )
                if adds_bos:
                    text = text.removeprefix(tokenizer.bos_token)
            payload["text"] = text
            for kind, paths in media.items():
                if paths:
                    payload[kind + "_data"] = paths
            prompts.append(prompt)
        return prompts

    def build_request_inputs(self, tasks: Sequence[Any]) -> dict[str, Any]:
        """Batch prompts for `/generate` while keeping media aligned with each row.

        Args:
            tasks: Prompt tasks in request order, including any text-only rows.

        Returns:
            Batched text, per-row media lists, and a flag requesting token IDs
            for validation against the training sequences.
        """
        inputs = {
            "text": [task.payload["text"] for task in tasks],
            "return_prompt_token_ids": True,
        }
        for key in ("image_data", "video_data"):
            values = [task.payload.get(key, []) for task in tasks]
            if any(values):
                inputs[key] = values
        return inputs
