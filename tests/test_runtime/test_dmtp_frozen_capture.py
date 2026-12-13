import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding

from specforge.inference.mtp_capture import FrozenMTPCapture, _FrozenMTPModel


def config():
    return Qwen3_5TextConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        layer_types=["full_attention"],
        max_position_embeddings=128,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [1, 1, 0],
        },
    )


class FrozenMTPCaptureTest(unittest.TestCase):
    def test_from_pretrained_loads_native_checkpoint(self):
        model = _FrozenMTPModel(config())
        for embedding_key in (
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
        ):
            with self.subTest(embedding_key=embedding_key):
                weights = {
                    key: value.detach().clone()
                    for key, value in model.state_dict().items()
                }
                weights[embedding_key] = weights.pop("embed_tokens.weight")
                with TemporaryDirectory() as directory:
                    root = Path(directory)
                    native_config = config().to_dict()
                    native_config["model_type"] = "qwen3_5_text"
                    (root / "config.json").write_text(json.dumps(native_config))
                    save_file(weights, str(root / "model.safetensors"))
                    restored = FrozenMTPCapture.from_pretrained(
                        root, device="cpu", dtype=torch.float32
                    )
                torch.testing.assert_close(
                    restored.model.embed_tokens.weight, model.embed_tokens.weight
                )

    def test_bf16_checkpoint_recomputes_rope_in_fp32(self):
        torch.manual_seed(11)
        cfg = config()
        cfg._attn_implementation = "sdpa"
        model = _FrozenMTPModel(cfg).to(dtype=torch.bfloat16)
        model.mtp.rotary_emb = Qwen3_5TextRotaryEmbedding(cfg)
        weights = {
            key: value.detach().clone() for key, value in model.state_dict().items()
        }
        weights["model.embed_tokens.weight"] = weights.pop("embed_tokens.weight")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            native_config = cfg.to_dict()
            native_config["model_type"] = "qwen3_5_text"
            (root / "config.json").write_text(json.dumps(native_config))
            save_file(weights, str(root / "model.safetensors"))
            restored = FrozenMTPCapture.from_pretrained(
                root, device="cpu", dtype=torch.bfloat16
            )
        rope = restored.model.mtp.rotary_emb
        self.assertEqual(rope.inv_freq.dtype, torch.float32)
        torch.testing.assert_close(
            rope.inv_freq,
            Qwen3_5TextRotaryEmbedding(cfg).inv_freq,
            atol=0,
            rtol=0,
        )
        ids = torch.tensor([1, 2, 3, 4, 5, 6])
        target = torch.randn(6, 16, dtype=torch.bfloat16)
        expected = FrozenMTPCapture(model)(ids, target)
        torch.testing.assert_close(restored(ids, target), expected, atol=0, rtol=0)

    def test_alignment_prefix_equivalence_and_no_future_leak(self):
        torch.manual_seed(9)
        teacher = FrozenMTPCapture(_FrozenMTPModel(config()))
        ids = torch.tensor([1, 2, 3, 4, 5, 6])
        target = torch.randn(6, 16, requires_grad=True)
        full = teacher(ids, target)
        self.assertFalse(full.requires_grad)
        self.assertEqual(full[0].abs().sum().item(), 0)
        for end in range(2, 7):
            prefix = teacher(ids[:end], target[:end])
            torch.testing.assert_close(full[end - 1], prefix[-1], atol=1e-6, rtol=1e-5)
        changed = target.detach().clone()
        changed[3:] += 100
        torch.testing.assert_close(teacher(ids, changed)[:4], full[:4])


if __name__ == "__main__":
    unittest.main()
