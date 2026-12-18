"""5-Category Failure Taxonomy Analyzer specified in Proposal Sec. 8.

Classifies validation errors and model diagnostics into the five proposal categories:
1. Incorrect ordering of annotated inequality pairs (sign reversal vs. collapsed tie margin)
2. Incorrect treatment of equality or near-equality pairs (false preference separation |Delta| > tau)
3. Numerical instability or degenerate prototype assignments (NaNs, single-prototype collapse, or flat uniform collapse)
4. Concentration-transfer calibration failure (non-convergence, bracket clamping, or large entropy residual)
5. Inconsistent reproduction results across seeds (high cross-seed HDR standard deviation)
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from src.evaluation.metrics import predict_thresholded_relation
from src.models.entropy_transfer import ConcentrationTransferResult
from src.models.vmf_head import VMFPrototypeEstimator


@torch.no_grad()
def analyze_single_run_failures(
    estimator: VMFPrototypeEstimator,
    x_a: torch.Tensor,
    x_b: torch.Tensor,
    relation: torch.Tensor,
    threshold: float = 0.25,
    batch_size: int = 2048,
) -> dict[str, Any]:
    """Classify validation errors and prototype assignment health for one trained estimator."""
    estimator.eval()
    device = next(estimator.parameters()).device
    k = estimator.num_prototypes
    max_ent = math.log(k)

    sa_chunks: list[torch.Tensor] = []
    sb_chunks: list[torch.Tensor] = []
    pia_chunks: list[torch.Tensor] = []
    pib_chunks: list[torch.Tensor] = []

    for start in range(0, x_a.shape[0], batch_size):
        xa_b = x_a[start : start + batch_size].to(device=device, dtype=torch.float32)
        xb_b = x_b[start : start + batch_size].to(device=device, dtype=torch.float32)
        sa_b, pia_b = estimator(xa_b, return_responsibilities=True)
        sb_b, pib_b = estimator(xb_b, return_responsibilities=True)
        sa_chunks.append(sa_b.cpu())
        sb_chunks.append(sb_b.cpu())
        pia_chunks.append(pia_b.cpu())
        pib_chunks.append(pib_b.cpu())

    sa = torch.cat(sa_chunks, dim=0)
    sb = torch.cat(sb_chunks, dim=0)
    pi_all = torch.cat(pia_chunks + pib_chunks, dim=0)
    rel = relation.cpu().to(torch.long)

    has_nan_or_inf = bool(
        torch.isnan(sa).any()
        or torch.isnan(sb).any()
        or torch.isinf(sa).any()
        or torch.isinf(sb).any()
        or any(torch.isnan(p).any() or torch.isinf(p).any() for p in estimator.parameters())
    )

    pred = predict_thresholded_relation(sa, sb, threshold=threshold)
    disagree = pred != rel

    # Category 1: Inequality ordering errors
    ineq_mask = rel != 0
    ineq_err = disagree & ineq_mask
    ineq_sign_reversal = ineq_mask & (pred == -rel)
    ineq_false_tie = ineq_mask & (pred == 0)

    # Category 2: Equality treatment errors
    eq_mask = rel == 0
    eq_err = disagree & eq_mask
    diff = (sb - sa).abs()
    eq_near_threshold_err = eq_err & (diff <= (threshold + 0.10))
    eq_large_margin_err = eq_err & (diff > (threshold + 0.10))

    # Category 3: Prototype assignment degeneracy
    safe_pi = torch.clamp(pi_all.to(torch.float64), min=1e-15)
    entropies = -(safe_pi * torch.log(safe_pi)).sum(dim=-1)
    mean_ent = float(entropies.mean().item())
    hard_assign = pi_all.argmax(dim=-1)
    counts = torch.bincount(hard_assign, minlength=k).to(torch.float64)
    dominant_frac = float((counts.max() / max(1, pi_all.shape[0])).item())
    active_prototypes = int((counts > 0).sum().item())

    single_proto_collapse = dominant_frac > 0.90 and mean_ent < 0.05
    uniform_collapse = mean_ent > 0.98 * max_ent
    degenerate_flag = bool(has_nan_or_inf or single_proto_collapse or uniform_collapse)

    n_total = max(1, int(rel.numel()))
    n_disagree = int(disagree.sum().item())
    denom_err = max(1, n_disagree)

    return {
        "threshold": float(threshold),
        "total_pairs": int(rel.numel()),
        "total_disagreements": n_disagree,
        "hdr_pct": 100.0 * n_disagree / n_total,
        "category_1_inequality_ordering": {
            "total_inequality_pairs": int(ineq_mask.sum().item()),
            "inequality_errors": int(ineq_err.sum().item()),
            "sign_reversals": int(ineq_sign_reversal.sum().item()),
            "collapsed_to_tie": int(ineq_false_tie.sum().item()),
            "share_of_all_errors_pct": 100.0 * int(ineq_err.sum().item()) / denom_err,
        },
        "category_2_equality_treatment": {
            "total_equality_pairs": int(eq_mask.sum().item()),
            "equality_errors": int(eq_err.sum().item()),
            "near_threshold_errors": int(eq_near_threshold_err.sum().item()),
            "large_margin_errors": int(eq_large_margin_err.sum().item()),
            "share_of_all_errors_pct": 100.0 * int(eq_err.sum().item()) / denom_err,
        },
        "category_3_numerical_or_degeneracy": {
            "flagged": degenerate_flag,
            "has_nan_or_inf": has_nan_or_inf,
            "single_prototype_collapse": single_proto_collapse,
            "uniform_responsibility_collapse": uniform_collapse,
            "mean_responsibility_entropy": mean_ent,
            "normalized_entropy_ratio": mean_ent / max(max_ent, 1e-12),
            "dominant_prototype_fraction": dominant_frac,
            "active_prototypes_count": active_prototypes,
        },
    }


def summarize_suite_failure_taxonomy(
    per_run_taxonomies: list[dict[str, Any]],
    aggregated_stats: dict[str, dict[int, dict[str, Any]]],
    transfer_result: ConcentrationTransferResult | None,
    primary_threshold: float = 0.25,
    high_seed_std_threshold_pct: float = 3.0,
) -> dict[str, Any]:
    """Build complete 5-category failure report across the entire experimental suite."""
    t_key = f"hdr_{primary_threshold:g}"

    # Category 4: Concentration-transfer calibration health
    if transfer_result is None:
        cat4 = {"evaluated": False, "flagged": False}
    else:
        cal_failed = bool(
            (not transfer_result.converged)
            or (transfer_result.calibration_warning is not None)
            or (transfer_result.entropy_residual > 1e-3)
        )
        cat4 = {
            "evaluated": True,
            "flagged": cal_failed,
            "converged": transfer_result.converged,
            "entropy_residual": transfer_result.entropy_residual,
            "kappa_text": transfer_result.kappa_text,
            "kappa_img": transfer_result.kappa_img,
            "warning": transfer_result.calibration_warning,
        }

    # Category 5: Cross-seed inconsistency across (condition, budget)
    high_variance_cells: list[dict[str, Any]] = []
    for cond, by_budget in aggregated_stats.items():
        for budget, cell in by_budget.items():
            overall = cell[t_key]["overall_pct"]
            std_pct = float(overall["std"])
            spread_pct = float(overall["max"] - overall["min"])
            if std_pct > high_seed_std_threshold_pct:
                high_variance_cells.append(
                    {
                        "condition": cond,
                        "image_budget": budget,
                        "num_comparisons": cell["num_comparisons"],
                        "std_pct": std_pct,
                        "range_pct": spread_pct,
                    }
                )

    any_degeneracy = sum(
        1 for item in per_run_taxonomies if item["taxonomy"]["category_3_numerical_or_degeneracy"]["flagged"]
    )
    mean_ineq_share = (
        sum(
            float(item["taxonomy"]["category_1_inequality_ordering"]["share_of_all_errors_pct"])
            for item in per_run_taxonomies
        )
        / max(1, len(per_run_taxonomies))
    )
    mean_eq_share = (
        sum(
            float(item["taxonomy"]["category_2_equality_treatment"]["share_of_all_errors_pct"])
            for item in per_run_taxonomies
        )
        / max(1, len(per_run_taxonomies))
    )

    return {
        "num_runs_analyzed": len(per_run_taxonomies),
        "mean_error_share_category_1_inequality_pct": mean_ineq_share,
        "mean_error_share_category_2_equality_pct": mean_eq_share,
        "runs_flagged_category_3_degeneracy": any_degeneracy,
        "category_4_concentration_transfer_calibration": cat4,
        "category_5_cross_seed_inconsistency": {
            "std_threshold_pct": high_seed_std_threshold_pct,
            "num_high_variance_cells": len(high_variance_cells),
            "high_variance_cells": high_variance_cells,
        },
    }
