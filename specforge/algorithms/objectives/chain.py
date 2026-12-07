"""Loss-local weighting for chains guaranteed to occupy whole prediction units."""

from dataclasses import dataclass, replace

import torch

from specforge.losses.position_weights import dpace_weights


@dataclass(frozen=True)
class OrderedChainWeighting:
    """Apply D-PACE credit inside units, then scale by valid anchors per sequence.

    ``scale`` is a detached ``[units, 1]`` tensor computed once over the complete
    original prediction set. Invalid units have scale zero; a valid unit in a
    sequence with ``n`` valid units has scale ``1 / n``. This makes the sum of
    unit weights and denominator contributions independent of chunk boundaries.

    Hard-target probabilities come from the CE already used by the selected loss.
    No logits, full-vocabulary softmax, chain IDs, or position IDs are read here.
    """

    alpha: float
    mode: str
    scale: torch.Tensor

    def select(self, units):
        """Select whole units while retaining the whole-set normalization scale."""
        return replace(self, scale=self.scale[units])

    @torch.no_grad()
    def weights(self, cross_entropy, mask):
        """Return detached normalized weights from raw CE and eligible supervision."""
        probability = cross_entropy.detach().neg().exp()
        supervision = mask.detach().float()
        credit = dpace_weights(
            probability,
            supervision,
            alpha=self.alpha,
            mode=self.mode,
        )
        return (credit * supervision * self.scale).detach()
