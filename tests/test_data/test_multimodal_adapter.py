import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from specforge.config.schema import DataConfig
from specforge.data.multimodal import MultimodalServerInputAdapter, _process_config

_TEMPLATE = """{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' }}
{%- if m.content is string %}{{ m.content }}{% else %}
{%- for part in m.content %}{% if part.type == 'text' %}{{ part.text }}
{%- else %}{{ '<|vision_start|><|' + part.type + '_pad|><|vision_end|>' }}{% endif %}
{%- endfor %}{% endif %}{{ '<|im_end|>\\n' }}{% endfor %}"""


def _processor():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import (
        PreTrainedTokenizerFast,
        Qwen2VLImageProcessor,
        Qwen3VLProcessor,
        Qwen3VLVideoProcessor,
    )

    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        extra_special_tokens=[
            "<|im_start|>",
            "<|im_end|>",
            "<|image_pad|>",
            "<|video_pad|>",
            "<|vision_start|>",
            "<|vision_end|>",
        ],
    )
    return Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(patch_size=16),
        tokenizer=tokenizer,
        video_processor=Qwen3VLVideoProcessor(),
        chat_template=_TEMPLATE,
    )


class MultimodalAdapterTest(unittest.TestCase):
    def setUp(self):
        from PIL import Image

        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name) / "data.jsonl"
        self.image = self.path.with_name("a.png")
        Image.new("RGB", (64, 64)).save(self.image)
        self.processor = _processor()
        self.adapter = MultimodalServerInputAdapter({})
        self.row = {
            "image": "a.png",
            "conversations": [
                {"from": "human", "value": "before<image>after"},
                {"from": "gpt", "value": "one"},
            ],
        }

    def prepare(self, *rows, **options):
        self.path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        options.setdefault("chat_template", "qwen")
        if "prompts_path" not in options:
            options["train_data_path"] = str(self.path)
        config = SimpleNamespace(data=DataConfig(**options))
        tasks = self.adapter.prepare_prompts(config, self.processor, draft_config=None)
        return [task["payload"] for task in tasks]

    def test_expanded_tokens_and_exact_last_turn_mask(self):
        parts = [
            {"type": "text", "text": "before"},
            {"type": "image_url", "image_url": {"url": "a.png"}},
            {"type": "text", "text": "after"},
        ]
        messages = [
            {"role": "user", "content": parts},
            {"role": "assistant", "content": "one"},
        ]
        a, b = self.prepare(self.row, {"messages": messages})
        self.assertEqual(a, b)
        self.assertEqual(a["input_ids"].count(self.processor.image_token_id), 4)
        self.assertEqual(a["image_data"], [str(self.image)])
        messages.extend(
            [
                {"role": "user", "content": "one"},
                {"role": "assistant", "content": "two"},
            ]
        )
        for last, expected in [
            (False, "one<|im_end|>\ntwo<|im_end|>\n"),
            (True, "two<|im_end|>\n"),
        ]:
            (row,) = self.prepare(
                {"messages": messages}, train_only_last_turn=last, cache_key="same"
            )
            labels = [i for i, bit in zip(row["input_ids"], row["loss_mask"]) if bit]
            self.assertEqual(self.processor.tokenizer.decode(labels), expected)

    def test_video_passes_server_options_and_does_not_resample_frames(self):
        import torch

        video = self.path.with_name("clip.mp4")
        video.touch()
        options = {"resized_width": 64, "resized_height": 64}
        self.adapter = MultimodalServerInputAdapter({"video": options})
        frames = torch.zeros((4, 3, 64, 64), dtype=torch.uint8)
        meta = {"fps": 2.0, "total_num_frames": 4, "frames_indices": [0, 1, 2, 3]}
        row = {
            "video": video.name,
            "conversations": [
                {"from": "human", "value": "<video>what?"},
                {"from": "gpt", "value": "two"},
            ],
        }
        with (
            patch("sglang.srt.multimodal.media_io.load_video") as load,
            patch(
                "sglang.srt.multimodal.qwen_vl_media_processing.preprocess_video_sync",
                return_value=(frames, meta),
            ) as preprocess,
        ):
            (sample,) = self.prepare(row)
            preprocess.assert_called_once_with(
                load.return_value.__enter__.return_value, video_config=options
            )
            record = {k: sample[k] for k in ("input_ids", "loss_mask", "video_data")}
            self.assertEqual(
                self.prepare(record, prompts_path=str(self.path)), [sample]
            )
        self.assertEqual(sample["text"].count(self.processor.video_token), 1)
        self.assertNotIn("seconds>", sample["text"])
        self.assertIn("seconds>", self.processor.tokenizer.decode(sample["input_ids"]))
        labels = [i for i, bit in zip(sample["input_ids"], sample["loss_mask"]) if bit]
        self.assertEqual(self.processor.tokenizer.decode(labels), "two<|im_end|>\n")

    def test_video_uses_target_processor_for_non_qwen_models(self):
        import torch
        from transformers import (
            CLIPImageProcessor,
            VideoLlavaProcessor,
            VideoLlavaVideoProcessor,
        )

        video = self.path.with_name("clip.mp4")
        video.touch()
        self.processor = VideoLlavaProcessor(
            tokenizer=self.processor.tokenizer,
            image_processor=CLIPImageProcessor(),
            video_processor=VideoLlavaVideoProcessor(),
            video_token="<|video_pad|>",
            image_token="<|image_pad|>",
            chat_template=_TEMPLATE,
        )
        frames = torch.zeros((2, 3, 224, 224), dtype=torch.uint8)
        row = {
            "video": video.name,
            "conversations": [
                {"from": "human", "value": "<video>what?"},
                {"from": "gpt", "value": "two"},
            ],
        }
        with patch.object(
            self.processor.video_processor,
            "fetch_videos",
            return_value=([frames], [None]),
        ):
            (sample,) = self.prepare(row)
            record = {k: sample[k] for k in ("input_ids", "loss_mask", "video_data")}
            self.assertEqual(
                self.prepare(record, prompts_path=str(self.path)), [sample]
            )
        self.assertEqual(sample["input_ids"].count(self.processor.video_token_id), 514)

    def test_unmatched_media_and_unsupported_blocks_fail(self):
        with self.assertRaisesRegex(ValueError, "unmatched media"):
            self.prepare({**self.row, "image": ["a.png", "a.png"]})
        with self.assertRaisesRegex(ValueError, "missing source"):
            self.prepare({"conversations": self.row["conversations"]})
        with self.assertRaisesRegex(ValueError, "remote URL"):
            self.prepare({**self.row, "image": "https://example.org/a.png"})
        with self.assertRaisesRegex(ValueError, "unsupported input_audio"):
            self.prepare(
                {"messages": [{"role": "user", "content": [{"type": "input_audio"}]}]}
            )

    def test_filters_and_parser_validation(self):
        self.assertEqual(self.prepare(self.row, max_length=8, cache_key="same"), [])
        self.assertEqual(
            len(self.prepare(self.row, self.row, max_prompts=1, cache_key="same")), 1
        )
        self.assertEqual(self.prepare(self.row, chat_template="llama3"), [])
        with self.assertRaisesRegex(ValueError, "unknown chat_template"):
            self.prepare(self.row, chat_template="unknown")
        with patch.object(self.processor.tokenizer, "decode", return_value="wrong"):
            with self.assertRaisesRegex(ValueError, "token IDs differ"):
                self.prepare(self.row)
        self.adapter = MultimodalServerInputAdapter(
            {}, loss_mask_filter=lambda mask: False
        )
        self.assertEqual(self.prepare(self.row), [])

    def test_pretokenized_and_mixed_batch(self):
        row = {
            "images": ["a.png", "a.png"],
            "conversations": [
                {"from": "human", "value": "<image><image>compare"},
                {"from": "gpt", "value": "same"},
            ],
        }
        (sample,) = self.prepare(row)
        record = {k: sample[k] for k in ("input_ids", "loss_mask", "image_data")}
        plain = {
            "input_ids": self.processor.tokenizer.encode("abc"),
            "loss_mask": [0, 1, 1],
        }
        prepared = self.prepare(
            plain, record, prompts_path=str(self.path), chat_template="unused"
        )
        self.assertEqual(prepared, [{**plain, "text": "abc"}, sample])
        request = self.adapter.build_request_inputs(
            [SimpleNamespace(payload=p) for p in prepared]
        )
        self.assertTrue(request["return_prompt_token_ids"])
        self.assertEqual(request["image_data"], [[], [str(self.image)] * 2])
        self.assertEqual(request["text"], ["abc", sample["text"]])
        self.assertEqual(request["text"][1].count(self.processor.image_token), 2)
        self.assertNotIn("video_data", request)

    def test_pretokenized_never_truncates_an_expanded_prompt(self):
        row = {"input_ids": [[1, 2, 3]], "loss_mask": [[0, 1, 1]]}
        self.assertEqual(
            self.prepare(row, prompts_path=str(self.path), max_length=2), []
        )

    def test_pretokenized_wrong_media_expansion_is_rejected(self):
        (sample,) = self.prepare(self.row)
        sample.pop("text")
        ids = sample["input_ids"]
        ids[ids.index(self.processor.image_token_id) + 1] = 0
        with self.assertRaisesRegex(ValueError, "image expansion"):
            self.prepare(sample, prompts_path=str(self.path))

    def test_preformatted_and_optional_text(self):
        text = "<|im_start|>user\n<|image_pad|><|im_end|>\n<|im_start|>assistant\none<|im_end|>\n"
        record = {"text": text, "image_data": ["a.png"]}
        (sample,) = self.prepare(record, is_preformatted=True)
        self.assertEqual(
            self.prepare({**sample, "text": text}, prompts_path=str(self.path)),
            [sample],
        )
        with self.assertRaisesRegex(ValueError, "rendered text"):
            self.prepare({}, is_preformatted=True)

    def test_media_settings_must_match_across_servers(self):
        servers = [
            SimpleNamespace(
                extra_args=[
                    "--mm-process-config",
                    json.dumps({"video": {"nframes": n}}),
                ]
            )
            for n in (4, 8)
        ]
        managed = SimpleNamespace(capture_servers=servers)
        config = SimpleNamespace(
            model=SimpleNamespace(sglang_extra_args=[]),
            deployment=SimpleNamespace(
                disaggregated=SimpleNamespace(managed_local=managed)
            ),
        )
        with self.assertRaisesRegex(ValueError, "same --mm-process-config"):
            _process_config(config)
