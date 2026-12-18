"""von Mises-Fisher (vMF) Mixture Prototype Traversability Estimator and EMA tracker.

Implements Sec. III-B, III-C, and IV of Schwaiger et al. (2026), arXiv:2610.02974:
- K normalized prototype directions mu_k in S^(D-1) (updated unconstrained, normalized on forward)
- K bounded traversability utilities t_k = sigmoid(t_tilde_k) in (0, 1)
- Shared concentration kappa = softplus(kappa_tilde) + eps
- Responsibilities: pi_k(x; kappa) = softmax_k(kappa * mu_k^T x)
- Predicted traversability: s(x) = sum_{k=1}^K pi_k(x; kappa) * t_k
- Exponential Moving Average (EMA) parameter tracking with decay beta = 0.99
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def inverse_softplus(y: float | torch.Tensor) -> torch.Tensor:
    """Numerically stable inverse of softplus(z) = log(1 + exp(z)) for y > 0."""
    y_t = torch.as_tensor(y, dtype=torch.float64)
    y_clamped = torch.clamp(y_t, min=1e-12)
    # log(exp(y) - 1) = y + log(1 - exp(-y)) avoids overflow for large y
    return y_clamped + torch.log(-torch.expm1(-y_clamped))


class VMFPrototypeEstimator(nn.Module):
    """vMF prototype-bank traversability estimator operating on frozen VLM embeddings."""

    def __init__(
        self,
        num_prototypes: int = 16,
        embed_dim: int = 512,
        init_kappa: float = 10.0,
        eps: float = 1e-6,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.num_prototypes = int(num_prototypes)
        self.embed_dim = int(embed_dim)
        self.eps = float(eps)

        gen = torch.Generator()
        if seed is not None:
            gen.manual_seed(int(seed))
        init_dirs = torch.randn(self.num_prototypes, self.embed_dim, generator=gen, dtype=torch.float32)
        init_dirs = F.normalize(init_dirs, dim=-1)

        self.unconstrained_prototypes = nn.Parameter(init_dirs)
        self.unconstrained_utilities = nn.Parameter(torch.zeros(self.num_prototypes, dtype=torch.float32))

        kappa_tilde = inverse_softplus(max(init_kappa - self.eps, 1e-6)).to(torch.float32)
        self.unconstrained_kappa = nn.Parameter(kappa_tilde)

    @property
    def prototypes(self) -> torch.Tensor:
        """Unit-normalized prototype directions mu_k in S^(D-1), shape [K, D]."""
        return F.normalize(self.unconstrained_prototypes, dim=-1)

    @property
    def utilities(self) -> torch.Tensor:
        """Bounded traversability utilities t_k in (0, 1), shape [K]."""
        return torch.sigmoid(self.unconstrained_utilities)

    @property
    def kappa(self) -> torch.Tensor:
        """Positive shared vMF concentration parameter kappa > eps, scalar tensor."""
        return F.softplus(self.unconstrained_kappa) + self.eps

    @torch.no_grad()
    def set_prototypes(self, directions: torch.Tensor) -> None:
        if directions.shape != (self.num_prototypes, self.embed_dim):
            raise ValueError(
                f"Expected prototype shape {(self.num_prototypes, self.embed_dim)}, got {tuple(directions.shape)}"
            )
        normed = F.normalize(directions.to(device=self.unconstrained_prototypes.device, dtype=torch.float32), dim=-1)
        self.unconstrained_prototypes.copy_(normed)

    @torch.no_grad()
    def set_kappa(self, new_kappa: float) -> None:
        if new_kappa <= self.eps:
            raise ValueError(f"new_kappa={new_kappa} must exceed eps={self.eps}")
        raw = inverse_softplus(float(new_kappa) - self.eps).to(
            device=self.unconstrained_kappa.device,
            dtype=self.unconstrained_kappa.dtype,
        )
        self.unconstrained_kappa.copy_(raw)

    def set_prototypes_trainable(self, trainable: bool) -> None:
        self.unconstrained_prototypes.requires_grad_(bool(trainable))

    def set_kappa_trainable(self, trainable: bool) -> None:
        self.unconstrained_kappa.requires_grad_(bool(trainable))

    def compute_responsibilities(
        self,
        x: torch.Tensor,
        kappa_override: float | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute vMF prototype responsibilities pi(x; kappa), shape [..., K]."""
        x_norm = F.normalize(x, dim=-1)
        mu = self.prototypes
        kap = self.kappa if kappa_override is None else torch.as_tensor(kappa_override, device=x.device, dtype=x.dtype)
        logits = kap * torch.matmul(x_norm, mu.t())
        return F.softmax(logits, dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        return_responsibilities: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Predict scalar traversability score s(x) in (0, 1) for embeddings x [..., D]."""
        pi = self.compute_responsibilities(x)
        scores = torch.matmul(pi, self.utilities)
        if return_responsibilities:
            return scores, pi
        return scores

    def count_parameters(self, trainable_only: bool = False) -> int:
        params = self.parameters()
        if trainable_only:
            params = (p for p in params if p.requires_grad)
        return sum(p.numel() for p in params)

    def export_state_summary(self) -> dict[str, object]:
        """Export human-readable model diagnostics."""
        with torch.no_grad():
            t = self.utilities.detach().cpu()
            kap = float(self.kappa.detach().cpu().item())
            return {
                "num_prototypes": self.num_prototypes,
                "embed_dim": self.embed_dim,
                "total_parameters": self.count_parameters(trainable_only=False),
                "trainable_parameters": self.count_parameters(trainable_only=True),
                "kappa": kap,
                "utility_min": float(t.min().item()),
                "utility_max": float(t.max().item()),
                "utility_mean": float(t.mean().item()),
                "utilities": [float(v) for v in t.tolist()],
            }


class EMATracker:
    """Exponential Moving Average tracker for estimator parameters (Sec. IV: beta = 0.99)."""

    def __init__(self, model: VMFPrototypeEstimator, decay: float = 0.99) -> None:
        if not (0.0 <= decay < 1.0):
            raise ValueError(f"EMA decay must lie in [0, 1), got {decay}")
        self.decay = float(decay)
        self.shadow_model = copy.deepcopy(model).eval()
        for p in self.shadow_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: VMFPrototypeEstimator) -> None:
        for shadow_p, live_p in zip(self.shadow_model.parameters(), model.parameters()):
            shadow_p.mul_(self.decay).add_(live_p.detach(), alpha=1.0 - self.decay)
        # Keep unconstrained prototype vectors unit-normalized in shadow copy as well
        self.shadow_model.unconstrained_prototypes.copy_(
            F.normalize(self.shadow_model.unconstrained_prototypes, dim=-1)
        )

    def get_eval_model(self) -> VMFPrototypeEstimator:
        self.shadow_model.eval()
        return self.shadow_model
