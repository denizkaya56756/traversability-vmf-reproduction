"""Entropy-based concentration transfer from text concepts to unlabeled image patches.

Implements Eq. (2) of Schwaiger et al. (2026), arXiv:2610.02974 (Sec. III-B):
    E_x [ H(pi(x; kappa_img)) ] = E_i [ H(pi(e_i; kappa_text)) ]
where H(pi) = -sum_{k=1}^K pi_k log(pi_k) is the responsibility entropy.
Since mean entropy decreases monotonically with kappa > 0 for non-degenerate cosine
similarities, kappa_img is uniquely determined via bisection without any image labels.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F


@dataclass
class ConcentrationTransferResult:
    kappa_text: float
    kappa_img: float
    scale_ratio: float
    target_text_entropy: float
    img_entropy_at_kappa_text: float
    img_entropy_at_kappa_img: float
    max_possible_entropy: float
    entropy_residual: float
    iterations: int
    converged: bool
    calibration_warning: str | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@torch.no_grad()
def mean_responsibility_entropy_from_cosines(cosines: torch.Tensor, kappa: float) -> float:
    """Compute E[H(softmax(kappa * cosines))] in FP64 without 0 * log(0) NaNs."""
    logits = cosines.to(torch.float64) * float(kappa)
    log_pi = F.log_softmax(logits, dim=-1)
    pi = log_pi.exp()
    terms = torch.where(pi > 0.0, -pi * log_pi, torch.zeros_like(pi))
    entropies = terms.sum(dim=-1)
    return float(entropies.mean().item())


@torch.no_grad()
def transfer_concentration_by_entropy(
    prototypes: torch.Tensor,
    concept_embeddings: torch.Tensor,
    unlabeled_patch_embeddings: torch.Tensor,
    kappa_text: float,
    min_kappa: float = 1e-4,
    max_kappa: float = 1e4,
    tol: float = 1e-7,
    max_iter: int = 120,
) -> ConcentrationTransferResult:
    """Solve E_x H(pi(x; kappa_img)) = E_i H(pi(e_i; kappa_text)) via monotonic bisection."""
    if kappa_text <= 0.0:
        raise ValueError(f"kappa_text must be positive, got {kappa_text}")

    mu = F.normalize(prototypes.detach().to(torch.float64), dim=-1)
    e_norm = F.normalize(concept_embeddings.detach().to(device=mu.device, dtype=torch.float64), dim=-1)
    x_norm = F.normalize(unlabeled_patch_embeddings.detach().to(device=mu.device, dtype=torch.float64), dim=-1)

    k = mu.shape[0]
    max_entropy = math.log(k)

    cos_text = torch.matmul(e_norm, mu.t())  # [M, K]
    cos_img = torch.matmul(x_norm, mu.t())   # [N_patches, K]

    target_entropy = mean_responsibility_entropy_from_cosines(cos_text, kappa_text)
    img_entropy_unadjusted = mean_responsibility_entropy_from_cosines(cos_img, kappa_text)

    lo = float(min_kappa)
    hi = float(max_kappa)
    warning: str | None = None

    # Expand bracket automatically if needed (up to safe FP64 bounds)
    h_lo = mean_responsibility_entropy_from_cosines(cos_img, lo)
    expand_steps = 0
    while h_lo < target_entropy and lo > 1e-10 and expand_steps < 20:
        lo *= 0.1
        h_lo = mean_responsibility_entropy_from_cosines(cos_img, lo)
        expand_steps += 1

    h_hi = mean_responsibility_entropy_from_cosines(cos_img, hi)
    expand_steps = 0
    while h_hi > target_entropy and hi < 1e7 and expand_steps < 20:
        hi *= 2.0
        h_hi = mean_responsibility_entropy_from_cosines(cos_img, hi)
        expand_steps += 1

    # Handle boundary edge cases cleanly (feeds Proposal Sec. 8 failure taxonomy)
    if h_lo < target_entropy:
        warning = (
            f"Target entropy ({target_entropy:.6f}) exceeds patch entropy at min_kappa={lo:.2e} ({h_lo:.6f}); "
            "clamping to lower bracket."
        )
        return ConcentrationTransferResult(
            kappa_text=float(kappa_text),
            kappa_img=lo,
            scale_ratio=lo / float(kappa_text),
            target_text_entropy=target_entropy,
            img_entropy_at_kappa_text=img_entropy_unadjusted,
            img_entropy_at_kappa_img=h_lo,
            max_possible_entropy=max_entropy,
            entropy_residual=abs(h_lo - target_entropy),
            iterations=0,
            converged=False,
            calibration_warning=warning,
        )

    if h_hi > target_entropy:
        warning = (
            f"Target entropy ({target_entropy:.6f}) is below patch entropy at max_kappa={hi:.2e} ({h_hi:.6f}); "
            "clamping to upper bracket."
        )
        return ConcentrationTransferResult(
            kappa_text=float(kappa_text),
            kappa_img=hi,
            scale_ratio=hi / float(kappa_text),
            target_text_entropy=target_entropy,
            img_entropy_at_kappa_text=img_entropy_unadjusted,
            img_entropy_at_kappa_img=h_hi,
            max_possible_entropy=max_entropy,
            entropy_residual=abs(h_hi - target_entropy),
            iterations=0,
            converged=False,
            calibration_warning=warning,
        )

    mid = 0.5 * (lo + hi)
    h_mid = mean_responsibility_entropy_from_cosines(cos_img, mid)
    converged = False
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        mid = 0.5 * (lo + hi)
        h_mid = mean_responsibility_entropy_from_cosines(cos_img, mid)
        residual = h_mid - target_entropy

        rel_width = (hi - lo) / max(1.0, mid)
        if abs(residual) <= tol and rel_width <= tol * 10.0:
            converged = True
            break

        # Since H(kappa) is decreasing: if h_mid > target, we need a LARGER kappa
        if residual > 0.0:
            lo = mid
        else:
            hi = mid

    final_residual = abs(h_mid - target_entropy)
    if not converged and final_residual <= 1e-5:
        converged = True

    return ConcentrationTransferResult(
        kappa_text=float(kappa_text),
        kappa_img=float(mid),
        scale_ratio=float(mid) / float(kappa_text),
        target_text_entropy=target_entropy,
        img_entropy_at_kappa_text=img_entropy_unadjusted,
        img_entropy_at_kappa_img=h_mid,
        max_possible_entropy=max_entropy,
        entropy_residual=final_residual,
        iterations=iters,
        converged=converged,
        calibration_warning=warning,
    )
