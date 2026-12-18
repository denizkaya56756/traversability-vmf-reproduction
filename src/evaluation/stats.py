"""Statistical aggregation across matched random seeds and paired hypothesis testing.

Implements Proposal Sec. 3 & Sec. 8 reporting requirements:
- Per-budget mean, sample standard deviation, standard error, and 95% Student-t CI
- Paired seed-wise concentration-transfer differences:
      Delta_s = HDR_0.25(transfer_off, seed=s) - HDR_0.25(transfer_on, seed=s)
  (positive Delta indicates concentration transfer reduced human disagreement rate)
- Automated evaluation of the pre-registered hypothesis across {24, 48, 96} comparisons
  ({16, 32, 64} images): lower mean HDR_0.25 in >= 2 of the 3 budgets.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats


def summarize_sample(values: list[float], confidence: float = 0.95) -> dict[str, float]:
    """Compute mean, SD, SEM, min, max, and Student-t confidence interval for a list of floats."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "sem": float("nan"),
            "ci_half_width": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }
    mean = float(arr.mean())
    if n == 1:
        return {
            "n": 1,
            "mean": mean,
            "std": 0.0,
            "sem": 0.0,
            "ci_half_width": 0.0,
            "ci_low": mean,
            "ci_high": mean,
            "min": mean,
            "max": mean,
        }
    std = float(arr.std(ddof=1))
    sem = std / math.sqrt(n)
    alpha = 1.0 - float(confidence)
    t_crit = float(stats.t.ppf(1.0 - 0.5 * alpha, df=n - 1))
    half = t_crit * sem
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "sem": sem,
        "ci_half_width": half,
        "ci_low": mean - half,
        "ci_high": mean + half,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def aggregate_condition_budget_metrics(
    run_records: list[dict[str, Any]],
    thresholds: list[float] = [0.1, 0.25, 0.5],
    confidence: float = 0.95,
) -> dict[str, dict[int, dict[str, Any]]]:
    """Group per-seed run records by `condition -> image_budget` and summarize HDR metrics (%)."""
    grouped: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for rec in run_records:
        cond = str(rec["condition"])
        budget = int(rec["image_budget"])
        grouped.setdefault(cond, {}).setdefault(budget, []).append(rec)

    summary: dict[str, dict[int, dict[str, Any]]] = {}
    for cond, by_budget in grouped.items():
        summary[cond] = {}
        for budget in sorted(by_budget.keys()):
            recs = sorted(by_budget[budget], key=lambda r: int(r["seed"]))
            entry: dict[str, Any] = {
                "condition": cond,
                "image_budget": budget,
                "num_comparisons": int(recs[0]["num_comparisons"]),
                "seeds": [int(r["seed"]) for r in recs],
                "final_ema_kappa": summarize_sample([float(r["final_ema_kappa"]) for r in recs], confidence),
            }
            for tau in thresholds:
                t_key = f"hdr_{tau:g}"
                vals_pct = [float(r["metrics"][t_key]["hdr_pct"]) for r in recs]
                neq_pct = [float(r["metrics"][t_key]["hdr_neq_pct"]) for r in recs]
                eq_pct = [float(r["metrics"][t_key]["hdr_eq_pct"]) for r in recs]
                entry[t_key] = {
                    "overall_pct": summarize_sample(vals_pct, confidence),
                    "neq_pct": summarize_sample(neq_pct, confidence),
                    "eq_pct": summarize_sample(eq_pct, confidence),
                    "per_seed_pct": vals_pct,
                }
            summary[cond][budget] = entry
    return summary


def evaluate_concentration_transfer_hypothesis(
    run_records: list[dict[str, Any]],
    hypothesis_image_budgets: list[int] = [16, 32, 64],
    primary_threshold: float = 0.25,
    cond_on: str = "lang_prior_transfer_on",
    cond_off: str = "lang_prior_transfer_off",
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compute paired seed-wise differences (OFF - ON) and test Proposal Sec. 3 hypothesis."""
    t_key = f"hdr_{primary_threshold:g}"
    idx_map: dict[tuple[str, int, int], dict[str, Any]] = {}
    all_budgets: set[int] = set()
    for rec in run_records:
        c = str(rec["condition"])
        b = int(rec["image_budget"])
        s = int(rec["seed"])
        idx_map[(c, b, s)] = rec
        if c in (cond_on, cond_off):
            all_budgets.add(b)

    paired_by_budget: dict[int, dict[str, Any]] = {}
    for budget in sorted(all_budgets):
        seeds_on = {s for (c, b, s) in idx_map if c == cond_on and b == budget}
        seeds_off = {s for (c, b, s) in idx_map if c == cond_off and b == budget}
        common_seeds = sorted(seeds_on & seeds_off)
        if not common_seeds:
            continue

        on_vals = [float(idx_map[(cond_on, budget, s)]["metrics"][t_key]["hdr_pct"]) for s in common_seeds]
        off_vals = [float(idx_map[(cond_off, budget, s)]["metrics"][t_key]["hdr_pct"]) for s in common_seeds]
        # Positive delta => transfer_on achieved LOWER HDR than transfer_off
        deltas = [off - on for on, off in zip(on_vals, off_vals)]

        delta_summary = summarize_sample(deltas, confidence=confidence)
        on_summary = summarize_sample(on_vals, confidence=confidence)
        off_summary = summarize_sample(off_vals, confidence=confidence)

        if len(deltas) >= 2 and float(np.std(deltas, ddof=1)) > 1e-12:
            t_res = stats.ttest_rel(off_vals, on_vals)
            t_stat = float(t_res.statistic)
            p_two_sided = float(t_res.pvalue)
        else:
            t_stat = 0.0
            p_two_sided = 1.0

        num_comp = int(idx_map[(cond_on, budget, common_seeds[0])]["num_comparisons"])
        paired_by_budget[budget] = {
            "image_budget": budget,
            "num_comparisons": num_comp,
            "seeds": common_seeds,
            "transfer_on_mean_pct": on_summary["mean"],
            "transfer_on_std_pct": on_summary["std"],
            "transfer_off_mean_pct": off_summary["mean"],
            "transfer_off_std_pct": off_summary["std"],
            "paired_delta_off_minus_on_pct": delta_summary,
            "per_seed_deltas_pct": deltas,
            "transfer_improves_mean": bool(on_summary["mean"] < off_summary["mean"]),
            "paired_t_stat": t_stat,
            "paired_p_two_sided": p_two_sided,
        }

    hypothesis_checks = [
        paired_by_budget[b] for b in hypothesis_image_budgets if b in paired_by_budget
    ]
    wins = sum(1 for item in hypothesis_checks if item["transfer_improves_mean"])

    return {
        "primary_metric": f"HDR_{primary_threshold:g} (%)",
        "hypothesis_image_budgets": hypothesis_image_budgets,
        "hypothesis_comparison_budgets": [item["num_comparisons"] for item in hypothesis_checks],
        "budgets_where_transfer_lowered_mean_hdr": wins,
        "required_wins_for_hypothesis": 2,
        "hypothesis_supported": bool(len(hypothesis_checks) >= 2 and wins >= 2),
        "paired_results_by_image_budget": paired_by_budget,
    }
