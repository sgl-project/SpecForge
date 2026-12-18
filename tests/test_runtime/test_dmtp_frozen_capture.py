import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5RMSNorm,
    Qwen3_5TextRotaryEmbedding,
)

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "plugins/sglang-spec-capture")
)
from specforge_sglang_capture.mtp_capture import (
    FrozenMTPCapture,
    _checkpoint_path,
    _FrozenMTPModel,
    _TensorStore,
)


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
        mtp_num_hidden_layers=1,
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

    def test_from_pretrained_loads_sharded_checkpoint(self):
        model = _FrozenMTPModel(config())
        weights = {
            key: value.detach().clone() for key, value in model.state_dict().items()
        }
        weights["model.embed_tokens.weight"] = weights.pop("embed_tokens.weight")
        shards = {}
        weight_map = {}
        for index, key in enumerate(sorted(weights)):
            filename = f"model-{index % 2 + 1:05d}-of-00002.safetensors"
            shards.setdefault(filename, {})[key] = weights[key]
            weight_map[key] = filename
        with TemporaryDirectory() as directory:
            root = Path(directory)
            native_config = config().to_dict()
            native_config["model_type"] = "qwen3_5_text"
            (root / "config.json").write_text(json.dumps(native_config))
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": weight_map})
            )
            for filename, shard in shards.items():
                save_file(shard, str(root / filename))
            restored = FrozenMTPCapture.from_pretrained(
                root, device="cpu", dtype=torch.float32
            )
        for key, value in restored.model.state_dict().items():
            torch.testing.assert_close(value, model.state_dict()[key])

    def test_indexed_checkpoint_opens_shards_on_demand(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            save_file(
                {"model.embed_tokens.weight": torch.zeros(2, 2)},
                str(root / "model-00001-of-00002.safetensors"),
            )
            save_file(
                {"unused.weight": torch.zeros(1)},
                str(root / "model-00002-of-00002.safetensors"),
            )
            (root / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                            "unused.weight": "model-00002-of-00002.safetensors",
                        }
                    }
                )
            )
            with patch(
                "specforge_sglang_capture.mtp_capture.safe_open", wraps=safe_open
            ) as open_shard:
                store = _TensorStore(root)
                open_shard.assert_not_called()
                store.validate_unquantized({"model.embed_tokens.weight"})
                self.assertEqual(open_shard.call_count, 1)
                store.read("unused.weight")
                self.assertEqual(open_shard.call_count, 2)

    def test_indexed_checkpoint_batches_reads_and_rejects_missing_shard_tensor(self):
        model = _FrozenMTPModel(config())
        weights = {
            key: value.detach().clone() for key, value in model.state_dict().items()
        }
        weights["model.embed_tokens.weight"] = weights.pop("embed_tokens.weight")
        shards = {}
        weight_map = {}
        for index, key in enumerate(sorted(weights)):
            filename = f"model-{index % 2 + 1:05d}-of-00002.safetensors"
            shards.setdefault(filename, {})[key] = weights[key]
            weight_map[key] = filename
        with TemporaryDirectory() as directory:
            root = Path(directory)
            native_config = config().to_dict()
            native_config["model_type"] = "qwen3_5_text"
            (root / "config.json").write_text(json.dumps(native_config))
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": weight_map})
            )
            for filename, shard in shards.items():
                save_file(shard, str(root / filename))
            with patch(
                "specforge_sglang_capture.mtp_capture.safe_open", wraps=safe_open
            ) as open_shard:
                FrozenMTPCapture.from_pretrained(
                    root, device="cpu", dtype=torch.float32
                )
                # 2 shards opened once for dtype validation + once for batched tensor read.
                self.assertEqual(open_shard.call_count, 4)

            broken_map = dict(
                weight_map, **{"mtp.missing.weight": "model-00001-of-00002.safetensors"}
            )
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": broken_map})
            )
            broken_store = _TensorStore(root)
            with self.assertRaisesRegex(ValueError, "missing indexed tensor"):
                broken_store.validate_unquantized({"mtp.missing.weight"})
            broken_store_read = _TensorStore(root)
            with self.assertRaisesRegex(ValueError, "missing indexed tensor"):
                broken_store_read.read_many(["mtp.missing.weight"])

    def test_hf_checkpoint_uses_custom_download_dir(self):
        with TemporaryDirectory() as directory:
            with patch(
                "huggingface_hub.snapshot_download", return_value=directory
            ) as download:
                self.assertEqual(
                    _checkpoint_path("org/target", "test-revision", "/custom/hf-cache"),
                    Path(directory),
                )
            download.assert_called_once_with(
                "org/target",
                revision="test-revision",
                cache_dir="/custom/hf-cache",
                allow_patterns=["*.safetensors", "*.safetensors.index.json"],
            )

    def test_split_config_and_weight_caches_work_offline(self):
        model = _FrozenMTPModel(config())
        weights = {
            key: value.detach().clone() for key, value in model.state_dict().items()
        }
        weights["model.embed_tokens.weight"] = weights.pop("embed_tokens.weight")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            default_home = root / "default-home"
            config_dir = (
                default_home
                / "hub"
                / "models--org--target"
                / "snapshots"
                / "default-snapshot"
            )
            config_dir.mkdir(parents=True)
            (config_dir.parent.parent / "refs").mkdir()
            (config_dir.parent.parent / "refs" / "main").write_text("default-snapshot")
            native_config = config().to_dict()
            native_config["model_type"] = "qwen3_5_text"
            (config_dir / "config.json").write_text(json.dumps(native_config))
            download_dir = root / "custom-weights"
            download_dir.mkdir()
            save_file(weights, str(download_dir / "model.safetensors"))
            with (
                patch.dict(
                    os.environ,
                    {
                        "HF_HOME": str(default_home),
                        "HF_HUB_OFFLINE": "1",
                        "TRANSFORMERS_OFFLINE": "1",
                    },
                ),
                patch("transformers.utils.hub.is_offline_mode", return_value=True),
                patch(
                    "huggingface_hub.constants.HF_HUB_CACHE",
                    str(default_home / "hub"),
                ),
                patch(
                    "huggingface_hub.snapshot_download",
                    return_value=str(download_dir),
                ) as download,
            ):
                restored = FrozenMTPCapture.from_pretrained(
                    "org/target",
                    device="cpu",
                    dtype=torch.float32,
                    download_dir=str(download_dir),
                )
            download.assert_called_once_with(
                "org/target",
                revision=None,
                cache_dir=str(download_dir),
                allow_patterns=["*.safetensors", "*.safetensors.index.json"],
            )
            torch.testing.assert_close(
                restored.model.embed_tokens.weight, model.embed_tokens.weight
            )

    def test_unified_download_dir_cache_works_offline_with_empty_default_home(self):
        model = _FrozenMTPModel(config())
        weights = {
            key: value.detach().clone() for key, value in model.state_dict().items()
        }
        weights["model.embed_tokens.weight"] = weights.pop("embed_tokens.weight")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            empty_home = root / "empty-home"
            (empty_home / "hub").mkdir(parents=True)
            download_dir = root / "custom-cache"
            snapshot_dir = (
                download_dir / "models--org--target" / "snapshots" / "custom-snapshot"
            )
            snapshot_dir.mkdir(parents=True)
            (snapshot_dir.parent.parent / "refs").mkdir()
            (snapshot_dir.parent.parent / "refs" / "main").write_text("custom-snapshot")
            native_config = config().to_dict()
            native_config["model_type"] = "qwen3_5_text"
            (snapshot_dir / "config.json").write_text(json.dumps(native_config))
            save_file(weights, str(snapshot_dir / "model.safetensors"))
            with (
                patch.dict(
                    os.environ,
                    {
                        "HF_HOME": str(empty_home),
                        "HF_HUB_OFFLINE": "1",
                        "TRANSFORMERS_OFFLINE": "1",
                    },
                ),
                patch("transformers.utils.hub.is_offline_mode", return_value=True),
                patch(
                    "huggingface_hub.constants.HF_HUB_CACHE",
                    str(empty_home / "hub"),
                ),
                patch(
                    "huggingface_hub.snapshot_download",
                    return_value=str(snapshot_dir),
                ) as download,
            ):
                restored = FrozenMTPCapture.from_pretrained(
                    "org/target",
                    device="cpu",
                    dtype=torch.float32,
                    download_dir=str(download_dir),
                )
            download.assert_called_once_with(
                "org/target",
                revision=None,
                cache_dir=str(download_dir),
                allow_patterns=["*.safetensors", "*.safetensors.index.json"],
            )
            torch.testing.assert_close(
                restored.model.embed_tokens.weight, model.embed_tokens.weight
            )

    def test_from_pretrained_expands_tilde_local_path(self):
        model = _FrozenMTPModel(config())
        weights = {
            key: value.detach().clone() for key, value in model.state_dict().items()
        }
        weights["model.embed_tokens.weight"] = weights.pop("embed_tokens.weight")
        with TemporaryDirectory() as home_dir:
            ckpt = Path(home_dir) / "local-mtp"
            ckpt.mkdir()
            native_config = config().to_dict()
            native_config["model_type"] = "qwen3_5_text"
            (ckpt / "config.json").write_text(json.dumps(native_config))
            save_file(weights, str(ckpt / "model.safetensors"))
            with patch.dict(os.environ, {"HOME": home_dir}):
                restored = FrozenMTPCapture.from_pretrained(
                    "~/local-mtp", device="cpu", dtype=torch.float32
                )
            torch.testing.assert_close(
                restored.model.embed_tokens.weight, model.embed_tokens.weight
            )

    def test_quantized_mtp_checkpoint_is_rejected(self):
        model = _FrozenMTPModel(config())
        original = {
            key: value.detach().clone() for key, value in model.state_dict().items()
        }
        for with_scale in (False, True):
            with self.subTest(with_scale=with_scale):
                weights = dict(original)
                weights["model.embed_tokens.weight"] = weights.pop(
                    "embed_tokens.weight"
                )
                if with_scale:
                    weights["mtp.fc.weight_scale"] = torch.ones(1)
                else:
                    weights["mtp.fc.weight"] = weights["mtp.fc.weight"].to(torch.int8)
                with TemporaryDirectory() as directory:
                    root = Path(directory)
                    native_config = config().to_dict()
                    native_config["model_type"] = "qwen3_5_text"
                    (root / "config.json").write_text(json.dumps(native_config))
                    save_file(weights, str(root / "model.safetensors"))
                    with self.assertRaisesRegex(ValueError, "quantized weights"):
                        FrozenMTPCapture.from_pretrained(
                            root, device="cpu", dtype=torch.float32
                        )

    def test_non_mtp_checkpoint_fails_during_config_validation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            native_config = config().to_dict()
            native_config["model_type"] = "qwen3_5_text"
            native_config.pop("mtp_num_hidden_layers")
            (root / "config.json").write_text(json.dumps(native_config))
            with self.assertRaisesRegex(ValueError, "single native MTP layer"):
                FrozenMTPCapture.from_pretrained(
                    root, device="cpu", dtype=torch.float32
                )

    def test_unsupported_checkpoint_guards(self):
        cases = (
            ({"num_experts": 1}, "dense Qwen3.5/3.6"),
            ({"mtp_use_dedicated_embeddings": True}, "dedicated MTP embeddings"),
            (
                {"rope_parameters": {"rope_type": "yarn", "factor": 4.0}},
                "default native RoPE",
            ),
        )
        for update, error in cases:
            with self.subTest(update=update):
                with TemporaryDirectory() as directory:
                    root = Path(directory)
                    native_config = config().to_dict()
                    native_config["model_type"] = "qwen3_5_text"
                    native_config.update(update)
                    (root / "config.json").write_text(json.dumps(native_config))
                    with self.assertRaisesRegex(ValueError, error):
                        FrozenMTPCapture.from_pretrained(
                            root, device="cpu", dtype=torch.float32
                        )

    def test_matches_independent_decoder_reference(self):
        torch.manual_seed(17)
        cfg = config()
        cfg._attn_implementation = "eager"
        model = _FrozenMTPModel(cfg).eval()
        reference = nn.Module()
        reference.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        reference.pre_fc_norm_embedding = Qwen3_5RMSNorm(
            cfg.hidden_size, eps=cfg.rms_norm_eps
        )
        reference.pre_fc_norm_hidden = Qwen3_5RMSNorm(
            cfg.hidden_size, eps=cfg.rms_norm_eps
        )
        reference.fc = nn.Linear(2 * cfg.hidden_size, cfg.hidden_size, bias=False)
        reference.layer = Qwen3_5DecoderLayer(cfg, layer_idx=0)
        reference.norm = Qwen3_5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        reference.rotary = Qwen3_5TextRotaryEmbedding(cfg)
        reference.embed_tokens.load_state_dict(model.embed_tokens.state_dict())
        reference.pre_fc_norm_embedding.load_state_dict(
            model.mtp.pre_fc_norm_embedding.state_dict()
        )
        reference.pre_fc_norm_hidden.load_state_dict(
            model.mtp.pre_fc_norm_hidden.state_dict()
        )
        reference.fc.load_state_dict(model.mtp.fc.state_dict())
        reference.layer.load_state_dict(model.mtp.layers[0].state_dict())
        reference.norm.load_state_dict(model.mtp.norm.state_dict())

        ids = torch.tensor([1, 2, 3, 4, 5, 6])
        target = torch.randn(6, cfg.hidden_size)
        input_ids = ids[None, 1:]
        hidden = reference.fc(
            torch.cat(
                (
                    reference.pre_fc_norm_embedding(reference.embed_tokens(input_ids)),
                    reference.pre_fc_norm_hidden(target[None, :-1]),
                ),
                dim=-1,
            )
        )
        position_ids = torch.arange(input_ids.shape[1])[None]
        position_embeddings = reference.rotary(hidden, position_ids)
        causal = torch.full(
            (input_ids.shape[1], input_ids.shape[1]), float("-inf")
        ).triu(1)
        expected = reference.layer(
            hidden,
            position_embeddings=position_embeddings,
            attention_mask=causal[None, None],
        )
        expected = reference.norm(expected)

        actual = FrozenMTPCapture(model)(ids, target)
        torch.testing.assert_close(actual[1:], expected[0], atol=0, rtol=0)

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

        single = teacher(torch.tensor([5]), target[:1])
        self.assertEqual(single.shape, (1, 16))
        self.assertEqual(single.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
