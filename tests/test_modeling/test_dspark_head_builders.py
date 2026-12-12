"""Node-driven DSpark heads retain legacy initialization and explicit placement."""

import unittest

import torch

from specforge.config.draft.architecture.dspark import (
    ConfidenceHeadSpec,
    MarkovHeadSpec,
)
from specforge.modeling.draft.heads.confidence import AcceptRatePredictor
from specforge.modeling.draft.heads.markov import build_markov_head
from tests.test_modeling.test_draft_pretrained import DFlashDraftModel, model_config


class DSparkHeadBuilderTest(unittest.TestCase):
    def test_meta_materialization_and_generic_initialization(self):
        owner = DFlashDraftModel(model_config(initializer_range=0))
        for kind in ("vanilla", "gated", "rnn"):
            node = MarkovHeadSpec(type=kind, rank=4)
            head = build_markov_head(
                node, vocab_size=16, hidden_size=8, device="meta", dtype=torch.bfloat16
            )
            confidence = AcceptRatePredictor(
                ConfidenceHeadSpec(
                    with_markov=True, input="post_norm", bias=True
                ).input_width(8, node),
                device="meta",
                dtype=torch.bfloat16,
            )
            for module in (head, confidence):
                self.assertTrue(
                    all(
                        p.is_meta and p.dtype == torch.bfloat16
                        for p in module.parameters()
                    )
                )
                module.to_empty(device="cpu")
                module.apply(owner._initialize_weights)
                for parameter in module.parameters():
                    torch.testing.assert_close(
                        parameter, torch.zeros_like(parameter), rtol=0, atol=0
                    )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_cuda_placement(self):
        for kind in ("vanilla", "gated", "rnn"):
            head = build_markov_head(
                MarkovHeadSpec(type=kind, rank=4),
                vocab_size=16,
                hidden_size=8,
                device="cuda",
                dtype=torch.float16,
            )
            self.assertTrue(
                all(
                    p.device.type == "cuda" and p.dtype == torch.float16
                    for p in head.parameters()
                )
            )

    def test_confidence_bias_and_fp32_projection(self):
        torch.manual_seed(0)
        plain = AcceptRatePredictor(8)
        self.assertEqual(sorted(plain.state_dict()), ["proj.bias", "proj.weight"])
        head = AcceptRatePredictor(8, bias=False, fp32=True, dtype=torch.bfloat16)
        self.assertEqual(sorted(head.state_dict()), ["proj.weight"])
        features = 50 * torch.randn(2, 3, 8, dtype=torch.bfloat16)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            scores = head(features)
        self.assertEqual(scores.dtype, torch.float32)
        expected = features.float() @ head.proj.weight.float().squeeze(0)
        torch.testing.assert_close(scores, expected, rtol=0, atol=0)
        biased = AcceptRatePredictor(8, bias=True, fp32=True, dtype=torch.bfloat16)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            biased_scores = biased(features)
        self.assertEqual(biased_scores.dtype, torch.float32)
        expected_biased = (
            features.float() @ biased.proj.weight.float().squeeze(0)
            + biased.proj.bias.float()
        )
        torch.testing.assert_close(biased_scores, expected_biased, rtol=0, atol=0)

    def test_none_and_invalid_nodes(self):
        self.assertIsNone(build_markov_head(None, vocab_size=16, hidden_size=8))
        with self.assertRaises(TypeError):
            build_markov_head({"type": "rnn", "rank": 4}, vocab_size=16, hidden_size=8)


if __name__ == "__main__":
    unittest.main()
