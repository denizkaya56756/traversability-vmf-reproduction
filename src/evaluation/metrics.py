"""Human Disagreement Rate (HDR) evaluation matching `andreschreiber/W-RIZZ/metrics.py`.

Reference:
- Schreiber et al. (2024), W-RIZZ (`SparseDisagreementScore` in `metrics.py`)
- Schwaiger et al. (2026), arXiv:2610.02974, Eq. (5) & Table I
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.models.vmf_head import VMFPrototypeEstimator


@torch.no_grad()
def predict_thresholded_relation(score_a: torch.Tensor, score_b: torch.Tensor, threshold: float) -> torch.Tensor:
    """Predict ordinal relation L_tau(p_a, p_b) in {-1, 0, +1} using W-RIZZ strict inequalities."""
    diff = score_b - score_a
    pred = torch.zeros_like(diff, dtype=torch.long)
    pred[diff > float(threshold)] = 1
    pred[diff < -float(threshold)] = -1
    return pred


@torch.no_grad()
def compute_hdr_at_threshold(
    score_a: torch.Tensor,
    score_b: torch.Tensor,
    relation: torch.Tensor,
    threshold: float = 0.25,
) -> dict[str, float]:
    """Compute HDR (fraction and percentage) overall, on inequality pairs, and on equality pairs."""
    target = relation.to(dtype=torch.long)
    pred = predict_thresholded_relation(score_a, score_b, threshold=threshold)
    disagree = (pred != target).to(torch.float64)

    overall = float(disagree.mean().item()) if disagree.numel() > 0 else float("nan")

    neq_mask = target != 0
    eq_mask = target == 0
    neq_hdr = float(disagree[neq_mask].mean().item()) if int(neq_mask.sum().item()) > 0 else float("nan")
    eq_hdr = float(disagree[eq_mask].mean().item()) if int(eq_mask.sum().item()) > 0 else float("nan")

    return {
        "threshold": float(threshold),
        "hdr": overall,
        "hdr_pct": overall * 100.0,
        "hdr_neq": neq_hdr,
        "hdr_neq_pct": neq_hdr * 100.0,
        "hdr_eq": eq_hdr,
        "hdr_eq_pct": eq_hdr * 100.0,
        "num_total": int(target.numel()),
        "num_disagreements": int(disagree.sum().item()),
    }


@torch.no_grad()
def evaluate_estimator_hdr(
    estimator: VMFPrototypeEstimator,
    x_a: torch.Tensor,
    x_b: torch.Tensor,
    relation: torch.Tensor,
    thresholds: list[float] | tuple[float, ...] = (0.1, 0.25, 0.5),
    batch_size: int = 2048,
) -> dict[str, dict[str, float]]:
    """Evaluate a VMFPrototypeEstimator across multiple HDR thresholds on cached pairs."""
    estimator.eval()
    device = next(estimator.parameters()).device

    scores_a_list: list[torch.Tensor] = []
    scores_b_list: list[torch.Tensor] = []
    n = x_a.shape[0]
    for start in range(0, n, batch_size):
        sa = estimator(x_a[start : start + batch_size].to(device=device, dtype=torch.float32))
        sb = estimator(x_b[start : start + batch_size].to(device=device, dtype=torch.float32))
        scores_a_list.append(sa.cpu())
        scores_b_list.append(sb.cpu())

    score_a = torch.cat(scores_a_list, dim=0)
    score_b = torch.cat(scores_b_list, dim=0)
    rel_cpu = relation.cpu()

    results: dict[str, dict[str, float]] = {}
    for tau in thresholds:
        key = f"hdr_{tau:g}"
        results[key] = compute_hdr_at_threshold(score_a, score_b, rel_cpu, threshold=float(tau))
    return results


@torch.no_grad()
def evaluate_static_prompt_baseline(
    x_a: torch.Tensor,
    x_b: torch.Tensor,
    relation: torch.Tensor,
    static_prompt_embed: torch.Tensor,
    vocab_embeds: torch.Tensor | None = None,
    static_prompt_vocab_idx: int | None = None,
    thresholds: list[float] | tuple[float, ...] = (0.1, 0.25, 0.5),
    softmax_temperature: float = 0.05,
) -> dict[str, dict[str, dict[str, float]]]:
    """Zero-shot pipeline sanity check against Table I(a) ('VLM + Static Prompt': 'tarmac').

    Reports both:
    1. `rescaled_cosine`: min-max / affine normalized cosine similarity `(cos + 1)/2` and `[min, max] -> [0, 1]`.
    2. `vocab_softmax` (when `vocab_embeds` provided): temperature-scaled softmax probability of the
       target static prompt competing against the open-language concept vocabulary (Sec. IV Baselines).
    """
    xa = F.normalize(x_a.to(torch.float32), dim=-1)
    xb = F.normalize(x_b.to(torch.float32), dim=-1)
    p = F.normalize(static_prompt_embed.to(torch.float32), dim=-1)

    cos_a = torch.matmul(xa, p)
    cos_b = torch.matmul(xb, p)

    all_cos = torch.cat([cos_a, cos_b], dim=0)
    c_min, c_max = float(all_cos.min().item()), float(all_cos.max().item())
    span = max(c_max - c_min, 1e-8)
    minmax_a = (cos_a - c_min) / span
    minmax_b = (cos_b - c_min) / span

    out: dict[str, dict[str, dict[str, float]]] = {
        "minmax_normalized_cosine": {
            f"hdr_{tau:g}": compute_hdr_at_threshold(minmax_a, minmax_b, relation, threshold=float(tau))
            for tau in thresholds
        },
    }

    if vocab_embeds is not None and static_prompt_vocab_idx is not None:
        v = F.normalize(vocab_embeds.to(torch.float32), dim=-1)
        probs_a = F.softmax(torch.matmul(xa, v.t()) / float(softmax_temperature), dim=-1)[:, static_prompt_vocab_idx]
        probs_b = F.softmax(torch.matmul(xb, v.t()) / float(softmax_temperature), dim=-1)[:, static_prompt_vocab_idx]
        out["vocab_temperature_softmax"] = {
            f"hdr_{tau:g}": compute_hdr_at_threshold(probs_a, probs_b, relation, threshold=float(tau))
            for tau in thresholds
        }

    return out
