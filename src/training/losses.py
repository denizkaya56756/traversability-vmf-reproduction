"""Relative traversability preference loss L_RIZZ.

Matches Eq. (1) of Schwaiger et al. (2026), arXiv:2610.02974, and `andreschreiber/W-RIZZ/losses.py`:
    L_RIZZ = (1 / N_{!=0}) sum_{r != 0} [max(0, L - r * Delta)]^2
           + (1 / N_{=0})  sum_{r = 0}  Delta^2
where Delta = s_B - s_A, r in {-1, 0, +1}, and margin L = 0.5.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LRIZZPreferenceLoss(nn.Module):
    """Squared hinge + squared tie loss for relative traversability preference learning."""

    def __init__(self, margin: float = 0.5, weight_ineq: float = 1.0, weight_eq: float = 1.0) -> None:
        super().__init__()
        self.margin = float(margin)
        self.weight_ineq = float(weight_ineq)
        self.weight_eq = float(weight_eq)

    def forward(self, score_a: torch.Tensor, score_b: torch.Tensor, relation: torch.Tensor) -> torch.Tensor:
        """Compute L_RIZZ for endpoint scores `score_a`, `score_b` and labels `relation` in {-1, 0, +1}."""
        delta = score_b - score_a
        rel = relation.to(dtype=delta.dtype)

        ineq_mask = relation != 0
        eq_mask = relation == 0

        total_loss = torch.zeros((), device=delta.device, dtype=delta.dtype)

        n_ineq = int(ineq_mask.sum().item())
        if n_ineq > 0:
            hinge = F.relu(self.margin - rel[ineq_mask] * delta[ineq_mask])
            total_loss = total_loss + self.weight_ineq * torch.square(hinge).mean()

        n_eq = int(eq_mask.sum().item())
        if n_eq > 0:
            total_loss = total_loss + self.weight_eq * torch.square(delta[eq_mask]).mean()

        return total_loss
