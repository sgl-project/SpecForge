"""DeepSeek-V4.1's official draft tensors convert to a canonical directory the package loads."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from safetensors.torch import save_file

from scripts.convert_deepseek_v41_draft import (
    convert_checkpoint,
    dequantize_fp4,
    dequantize_fp8,
    draft_state,
    draft_values,
    main,
)
from specforge.config.draft.codec import parse_draft
from specforge.loading import load_draft

REPO_ROOT = Path(__file__).resolve().parents[2]
PRESET = REPO_ROOT / "specforge/config/draft/presets/deepseek-v4.1-flash-dspark.yaml"
# What the draft reads from the official text_config (revision 314113f8).
OFFICIAL_TEXT = {
    "model_type": "deepseek_v41_text",
    "vocab_size": 129280,
    "hidden_size": 5120,
    "moe_intermediate_size": 2304,
    "num_hidden_layers": 40,
    "num_attention_heads": 64,
    "head_dim": 512,
    "qk_rope_head_dim": 64,
    "q_lora_rank": 1280,
    "o_lora_rank": 1024,
    "o_groups": 8,
    "hidden_act": "silu",
    "swiglu_limit": 10.0,
    "rms_norm_eps": 1e-20,
    "attention_dropout": 0.0,
    "initializer_range": 0.02,
    "tie_word_embeddings": False,
    "max_position_embeddings": 1048576,
    "rope_theta": 10000,
    "n_shared_experts": 1,
    "scoring_func": "sqrtsoftplus",
    "norm_topk_prob": True,
    "routed_scaling_factor": 1.5,
    "sliding_window": 128,
    "hc_mult": 4,
    "hc_sinkhorn_iters": 20,
    "hc_eps": 1e-06,
    "num_nextn_predict_layers": 3,
    "dspark_block_size": 5,
    "dspark_noise_token_id": 128799,
    "dspark_target_layer_ids": [37, 38, 39],
    "dspark_markov_rank": 256,
    "dspark_n_routed_experts": 128,
    "dspark_num_experts_per_tok": 3,
}
# The same draft in miniature; quantized widths stay multiples of 32.
SMALL_TEXT = OFFICIAL_TEXT | {
    "vocab_size": 96,
    "hidden_size": 64,
    "moe_intermediate_size": 32,
    "num_hidden_layers": 4,
    "num_attention_heads": 2,
    "head_dim": 32,
    "qk_rope_head_dim": 8,
    "q_lora_rank": 32,
    "o_lora_rank": 32,
    "o_groups": 2,
    "max_position_embeddings": 64,
    "sliding_window": 4,
    "num_nextn_predict_layers": 2,
    "dspark_noise_token_id": 95,
    "dspark_target_layer_ids": [1, 2, 3],
    "dspark_markov_rank": 8,
    "dspark_n_routed_experts": 4,
    "dspark_num_experts_per_tok": 2,
}
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _scales(*shape):
    """e8m0 scales: powers of two from 1/8 to 2."""
    return torch.randint(124, 129, shape, dtype=torch.uint8).view(torch.float8_e8m0fnu)


def _fp8(out, width):
    """Stored e4m3 weight and block scale, and the values they stand for."""
    weight = torch.randn(out, width).to(torch.float8_e4m3fn)
    scale = _scales(out // 32, width // 32)
    spread = scale.float().repeat_interleave(32, 0).repeat_interleave(32, 1)
    return weight, scale, weight.float() * spread


def _fp4(out, width):
    """Stored e2m1 pairs (low nibble first) and group scale, and the values they stand for."""
    codes, scale = torch.randint(0, 16, (out, width)), _scales(out, width // 32)
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8).view(torch.int8)
    magnitude = torch.tensor(E2M1)[codes & 7]
    values = torch.where(codes >= 8, -magnitude, magnitude)
    return packed, scale, values * scale.float().repeat_interleave(32, 1)


def official_tensors(text):
    """The checkpoint's mtp.* tensors for a text configuration, and the canonical values."""
    torch.manual_seed(0)
    hidden, inner = text["hidden_size"], text["moe_intermediate_size"]
    width = text["num_attention_heads"] * text["head_dim"]
    q_rank, o_rank = text["q_lora_rank"], text["o_groups"] * text["o_lora_rank"]
    streams, rank = text["hc_mult"], text["dspark_markov_rank"]
    stages, experts = text["num_nextn_predict_layers"], text["dspark_n_routed_experts"]
    stored, values = {}, {}

    def plain(official, canonical, *shape, dtype=torch.bfloat16):
        stored[official] = values[canonical] = torch.randn(*shape).to(dtype)

    def quantized(official, canonical, out, width):
        weight, scale, value = _fp8(out, width)
        stored[official + ".weight"], stored[official + ".scale"] = weight, scale
        values[canonical + ".weight"] = value

    for stage in range(stages):
        src, dst = f"mtp.{stage}.", f"backbone.layers.{stage}."
        quantized(src + "attn.wq_a", dst + "self_attn.q_a_proj", q_rank, hidden)
        quantized(src + "attn.wq_b", dst + "self_attn.q_b_proj", width, q_rank)
        quantized(src + "attn.wkv", dst + "self_attn.kv_proj", text["head_dim"], hidden)
        quantized(
            src + "attn.wo_a",
            dst + "self_attn.o_a_proj",
            o_rank,
            width // text["o_groups"],
        )
        quantized(src + "attn.wo_b", dst + "self_attn.o_b_proj", hidden, o_rank)
        plain(src + "attn.q_norm.weight", dst + "self_attn.q_a_norm.weight", q_rank)
        plain(
            src + "attn.kv_norm.weight",
            dst + "self_attn.kv_norm.weight",
            text["head_dim"],
        )
        plain(
            src + "attn.attn_sink",
            dst + "self_attn.sinks",
            text["num_attention_heads"],
            dtype=torch.float32,
        )
        plain(src + "attn_norm.weight", dst + "input_layernorm.weight", hidden)
        plain(src + "ffn_norm.weight", dst + "post_attention_layernorm.weight", hidden)
        plain(src + "ffn.gate.weight", dst + "mlp.gate.weight", experts, hidden)
        plain(
            src + "ffn.gate.bias",
            dst + "mlp.gate.expert_bias",
            experts,
            dtype=torch.float32,
        )
        stored[src + "ffn.gate.bias_vl"] = torch.randn(experts)
        shared = dst + "mlp.shared_expert."
        quantized(src + "ffn.shared_experts.w1", shared + "gate_proj", inner, hidden)
        quantized(src + "ffn.shared_experts.w3", shared + "up_proj", inner, hidden)
        quantized(src + "ffn.shared_experts.w2", shared + "down_proj", hidden, inner)
        for official, canonical in (
            ("attn", "attention_connection"),
            ("ffn", "mlp_connection"),
        ):
            mixes = streams * (streams + 2)
            for part, shape in (
                ("fn", (mixes, streams * hidden)),
                ("scale", (3,)),
                ("base", (mixes,)),
            ):
                plain(
                    f"{src}hc_{official}_{part}",
                    f"{dst}{canonical}.{part}",
                    *shape,
                    dtype=torch.float32,
                )
        routed = {"w1": [], "w2": [], "w3": []}
        for expert in range(experts):
            for part, shape in (
                ("w1", (inner, hidden)),
                ("w2", (hidden, inner)),
                ("w3", (inner, hidden)),
            ):
                name = f"{src}ffn.experts.{expert}.{part}"
                weight, scale, value = _fp4(*shape)
                stored[name + ".weight"], stored[name + ".scale"] = weight, scale
                routed[part].append(value)
        # w1 gates and w3 projects up: fused as [gate; up] per expert.
        values[dst + "mlp.experts.gate_up_proj"] = torch.stack(
            [torch.cat(pair) for pair in zip(routed["w1"], routed["w3"])]
        )
        values[dst + "mlp.experts.down_proj"] = torch.stack(routed["w2"])
    quantized("mtp.0.main_proj", "fusion.fc", hidden, 3 * hidden)
    plain("mtp.0.main_norm.weight", "fusion.hidden_norm.weight", hidden)
    last = f"mtp.{stages - 1}."
    plain(last + "norm.weight", "backbone.final_norm.weight", hidden)
    for official, canonical in (("embed", "markov_w1"), ("head", "markov_w2")):
        plain(
            f"{last}markov_head.{official}.weight",
            f"markov_head.{canonical}.weight",
            text["vocab_size"],
            rank,
        )
    plain(
        last + "confidence_head.proj.weight",
        "confidence_head.proj.weight",
        1,
        hidden + rank,
    )
    return stored, values


class ConvertDeepseekV41DraftTest(unittest.TestCase):
    def test_official_configuration_derives_the_preset(self):
        derived = parse_draft(draft_values(OFFICIAL_TEXT), target_config=OFFICIAL_TEXT)
        preset = parse_draft(yaml.safe_load(PRESET.read_text()), target_config=None)
        self.assertEqual(derived, preset)

    def test_official_draft_converts_to_a_loadable_checkpoint(self):
        stored, values = official_tensors(SMALL_TEXT)
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "official", Path(tmp) / "draft"
            source.mkdir()
            (source / "config.json").write_text(
                json.dumps({"model_type": "deepseek_v41", "text_config": SMALL_TEXT})
            )
            shards = {"model-00001-of-00003.safetensors": {}}
            for name, tensor in stored.items():
                shard = f"model-0000{2 + int(name.split('.')[1])}-of-00003.safetensors"
                shards.setdefault(shard, {})[name] = tensor
            tables = {
                name: torch.randn(96, 64).bfloat16()
                for name in ("embed.weight", "head.weight")
            }
            index = {name: "model-00001-of-00003.safetensors" for name in tables} | {
                name: shard for shard, tensors in shards.items() for name in tensors
            }
            (source / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {}, "weight_map": index})
            )
            for shard, tensors in shards.items():
                if tensors:
                    save_file(tensors, source / shard)
            # The shard without draft tensors does not exist yet: it is never opened.
            argv = ["convert", "--checkpoint", str(source), "--output-dir", str(output)]
            with patch.object(sys, "argv", argv):
                main()
            save_file(tables, source / "model-00001-of-00003.safetensors")
            model = load_draft(output, target=source, dtype=torch.bfloat16)
        state = model.state_dict()
        self.assertEqual(state.keys(), values.keys())
        for name, value in values.items():
            self.assertTrue(torch.equal(state[name], value.to(state[name].dtype)), name)
        # the routing bias keeps the checkpoint's fp32
        bias = state["backbone.layers.0.mlp.gate.expert_bias"]
        self.assertEqual(bias.dtype, torch.float32)
        self.assertEqual(
            model.config.draft,
            parse_draft(draft_values(SMALL_TEXT), target_config=None),
        )
        self.assertTrue(torch.equal(model.embed_tokens.weight, tables["embed.weight"]))

    def test_unknown_and_incomplete_tensors_are_refused(self):
        stored, _ = official_tensors(SMALL_TEXT)
        with self.assertRaisesRegex(ValueError, "unexpected DeepSeek-V4.1 draft"):
            draft_state([*stored, "mtp.0.attn.extra.weight"], stored.__getitem__)
        partial = [n for n in stored if not n.startswith("mtp.1.ffn.experts.3.w2.")]
        with self.assertRaisesRegex(ValueError, "incomplete set of routed experts"):
            draft_state(partial, stored.__getitem__)
        # a weight that its scale blocks do not tile exactly
        for dequantize, weight, scale in (
            (
                dequantize_fp8,
                torch.zeros(33, 64).to(torch.float8_e4m3fn),
                _scales(1, 2),
            ),
            (dequantize_fp4, torch.zeros(2, 17, dtype=torch.int8), _scales(2, 1)),
        ):
            with self.assertRaisesRegex(ValueError, "does not fit"):
                dequantize(weight, scale)
        # raw uint8 E8M0 scales, non-2D tensors, and wrong weight dtypes are refused
        fp8_w, fp8_s, _ = _fp8(32, 64)
        fp4_w, fp4_s, _ = _fp4(2, 32)
        for dequantize, weight, scale, message in (
            (dequantize_fp8, fp8_w, fp8_s.view(torch.uint8), "float8_e8m0fnu"),
            (dequantize_fp4, fp4_w, fp4_s.view(torch.uint8), "float8_e8m0fnu"),
            (dequantize_fp8, fp8_w, fp8_s.unsqueeze(-1), "2D"),
            (dequantize_fp4, fp4_w, fp4_s.unsqueeze(-1), "2D"),
            (dequantize_fp8, fp8_w.bfloat16(), fp8_s, "float8_e4m3fn"),
            (dequantize_fp4, fp4_w.to(torch.uint8), fp4_s, "int8"),
        ):
            with self.subTest(dequantize=dequantize.__name__, message=message):
                with self.assertRaisesRegex(ValueError, message):
                    dequantize(weight, scale)
        # an FP8 weight missing its sibling .scale cannot pass unscaled into bf16
        unscaled_fp8 = [n for n in stored if n != "mtp.0.attn.wq_a.scale"]
        with self.assertRaisesRegex(ValueError, "missing mtp.0.attn.wq_a.scale"):
            draft_state(unscaled_fp8, stored.__getitem__)

    def test_flat_config_shard_handle_reuse_and_output_guard(self):
        import scripts.convert_deepseek_v41_draft as converter

        stored, _ = official_tensors(SMALL_TEXT)
        flat_text = SMALL_TEXT | {"model_type": "deepseek_v41"}
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "official", Path(tmp) / "draft"
            source.mkdir()
            (source / "config.json").write_text(json.dumps(flat_text))
            shards = {}
            for name, tensor in stored.items():
                shard = f"model-0000{1 + int(name.split('.')[1])}-of-00002.safetensors"
                shards.setdefault(shard, {})[name] = tensor
            index = {
                name: shard for shard, tensors in shards.items() for name in tensors
            }
            (source / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {}, "weight_map": index})
            )
            for shard, tensors in shards.items():
                save_file(tensors, source / shard)
            for bad_output in (source, source / "nested"):
                with self.assertRaisesRegex(ValueError, "outside the source"):
                    convert_checkpoint(source, bad_output)
            real_safe_open = converter.safe_open
            opens = []

            def counting_open(path, *args, **kwargs):
                opens.append(Path(path).name)
                return real_safe_open(path, *args, **kwargs)

            with patch.object(converter, "safe_open", side_effect=counting_open):
                convert_checkpoint(source, output)
            self.assertEqual(sorted(opens), sorted(shards.keys()))


if __name__ == "__main__":
    unittest.main()
