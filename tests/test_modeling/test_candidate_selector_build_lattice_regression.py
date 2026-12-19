"""Regression test for CandidateSelector.build_lattice with dynamic candidate width K != self.top_k."""

import torch

from specforge.modeling.draft.heads.candidate_selector import CandidateSelector


def test_candidate_selector_build_lattice_supports_dynamic_k_and_empty_len():
    """build_lattice must use candidate_ids.shape[-1] rather than self.top_k and handle L == 0."""
    selector = CandidateSelector(
        hidden_size=4,
        vocab_size=32,
        state_rank=2,
        top_k=8,
        initializer_range=0.02,
    )
    with torch.no_grad():
        selector.successor_codebook.normal_(std=0.1)

    candidate_ids = torch.randint(0, 32, (2, 3, 4))
    unary_logits = torch.randn(2, 3, 4)
    hidden = torch.randn(2, 3, 4)
    anchors = torch.randint(0, 32, (2,))

    lattice = selector.build_lattice(
        candidate_ids=candidate_ids,
        unary_logits=unary_logits,
        hidden_states=hidden,
        anchor_token_ids=anchors,
    )
    assert lattice.shape == (2, 3, 4, 4)

    empty_lattice = selector.build_lattice(
        candidate_ids=candidate_ids[:, :0],
        unary_logits=unary_logits[:, :0],
        hidden_states=hidden[:, :0],
        anchor_token_ids=anchors,
    )
    assert empty_lattice.shape == (2, 0, 4, 4)
