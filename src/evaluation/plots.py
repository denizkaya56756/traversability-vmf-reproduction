"""Publication-ready figure and table generation for Experiment A and Experiment B.

Generates:
1. `fig3_sample_efficiency.png` & `.pdf`: 3-panel (HDR_0.1, HDR_0.25, HDR_0.5) log2 sample-efficiency
   plot reproducing Fig. 3 of arXiv:2610.02974 + concentration-transfer ablation curve.
2. `fig_concentration_transfer_and_prototypes.png`: Left panel showing monotonic patch responsibility
   entropy H(kappa) calibration (kappa_text -> kappa_img); right panel showing prototype utilities t_k
   labeled by nearest language concept (mirroring Paper Fig. 5).
3. `ablation_summary.csv` and `ablation_tables.md`: Markdown + CSV tables isolating the pre-registered
   {24, 48, 96}-comparison hypothesis test alongside the full 7-budget curve.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.models.entropy_transfer import (
    ConcentrationTransferResult,
    mean_responsibility_entropy_from_cosines,
)
from src.models.vmf_head import VMFPrototypeEstimator

CONDITION_STYLES: dict[str, dict[str, Any]] = {
    "lang_prior_transfer_on": {
        "label": "Ours: Language Prior + Entropy Transfer (κ_img)",
        "color": "#1f77b4",
        "marker": "o",
        "linestyle": "-",
    },
    "lang_prior_transfer_off": {
        "label": "Ablation: Language Prior, No Transfer (κ_text)",
        "color": "#d62728",
        "marker": "s",
        "linestyle": "-.",
    },
    "random_init": {
        "label": "Baseline: Random Prototype Init",
        "color": "#ff7f0e",
        "marker": "^",
        "linestyle": "--",
    },
}


def plot_fig3_sample_efficiency(
    aggregated_stats: dict[str, dict[int, dict[str, Any]]],
    zero_shot_metrics: dict[str, dict[str, float]] | None,
    output_dir: str | Path,
    thresholds: list[float] = [0.1, 0.25, 0.5],
    hypothesis_budgets: list[int] = [16, 32, 64],
) -> Path:
    """Plot log2 sample-efficiency curves across HDR thresholds (Paper Fig. 3 style)."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, len(thresholds), figsize=(5.4 * len(thresholds), 4.6), sharey=False)
    if len(thresholds) == 1:
        axes = [axes]

    for ax_idx, tau in enumerate(thresholds):
        ax = axes[ax_idx]
        t_key = f"hdr_{tau:g}"

        # Highlight the pre-registered low-annotation hypothesis window [16, 64] images ([24, 96] comparisons)
        if hypothesis_budgets:
            ax.axvspan(
                min(hypothesis_budgets) * 0.88,
                max(hypothesis_budgets) * 1.14,
                color="#e8f1fa",
                alpha=0.55,
                zorder=0,
                label="Hypothesis Window (24–96 comps)" if ax_idx == 0 else None,
            )

        if zero_shot_metrics is not None and t_key in zero_shot_metrics:
            zs_val = float(zero_shot_metrics[t_key]["hdr_pct"])
            ax.axhline(
                zs_val,
                color="#1f77b4",
                linestyle=":",
                linewidth=1.6,
                alpha=0.85,
                label="Zero-Shot Language Prior (κ_img)" if ax_idx == 0 else None,
            )

        all_budgets_seen: set[int] = set()
        for cond in ["lang_prior_transfer_on", "lang_prior_transfer_off", "random_init"]:
            if cond not in aggregated_stats:
                continue
            style = CONDITION_STYLES.get(
                cond,
                {"label": cond, "color": "#333333", "marker": "o", "linestyle": "-"},
            )
            by_budget = aggregated_stats[cond]
            budgets = sorted(by_budget.keys())
            all_budgets_seen.update(budgets)

            means = np.array([by_budget[b][t_key]["overall_pct"]["mean"] for b in budgets], dtype=np.float64)
            ci_low = np.array([by_budget[b][t_key]["overall_pct"]["ci_low"] for b in budgets], dtype=np.float64)
            ci_high = np.array([by_budget[b][t_key]["overall_pct"]["ci_high"] for b in budgets], dtype=np.float64)

            ax.plot(
                budgets,
                means,
                label=style["label"] if ax_idx == 0 else None,
                color=style["color"],
                marker=style["marker"],
                linestyle=style["linestyle"],
                linewidth=2.0,
                markersize=5.5,
            )
            ax.fill_between(budgets, ci_low, ci_high, color=style["color"], alpha=0.16)

        ax.set_xscale("log", base=2)
        sorted_b = sorted(all_budgets_seen)
        if sorted_b:
            ax.set_xticks(sorted_b)
            ax.set_xticklabels([str(b) for b in sorted_b], rotation=35, fontsize=8.5)

        ax.set_title(f"HDR$_{{{tau:g}}}$ (↓ better)", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Labeled Training Images (log₂ scale; comps = 1.5×N)", fontsize=9.5)
        if ax_idx == 0:
            ax.set_ylabel("WayFAST Validation HDR (%) ↓", fontsize=10.5)
        ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.5)

    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=min(3, len(handles)),
            frameon=True,
            fontsize=9.0,
            bbox_to_anchor=(0.5, -0.08),
        )

    fig.tight_layout()
    png_file = out_path / "fig3_sample_efficiency.png"
    pdf_file = out_path / "fig3_sample_efficiency.pdf"
    fig.savefig(png_file, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_file, bbox_inches="tight")
    plt.close(fig)
    return png_file


@torch.no_grad()
def plot_entropy_transfer_and_prototypes(
    stage1_model: VMFPrototypeEstimator,
    fine_tuned_model: VMFPrototypeEstimator | None,
    concepts: list[str],
    concept_embeds: torch.Tensor,
    unlabeled_patches: torch.Tensor,
    transfer_result: ConcentrationTransferResult,
    output_dir: str | Path,
) -> Path:
    """Plot (Left) H(kappa) bisection calibration curve and (Right) prototype utilities t_k & semantics."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left: Entropy curve H(kappa) on image patches vs text concepts
    mu = F.normalize(stage1_model.prototypes.detach().cpu().to(torch.float64), dim=-1)
    e_norm = F.normalize(concept_embeds.detach().cpu().to(torch.float64), dim=-1)
    x_sub = unlabeled_patches[: min(8192, unlabeled_patches.shape[0])].detach().cpu().to(torch.float64)
    x_norm = F.normalize(x_sub, dim=-1)

    cos_text = e_norm @ mu.t()
    cos_img = x_norm @ mu.t()

    k_min = max(1e-2, min(transfer_result.kappa_text, transfer_result.kappa_img) * 0.2)
    k_max = max(transfer_result.kappa_text, transfer_result.kappa_img) * 3.0
    kappas = np.geomspace(k_min, k_max, num=60)
    h_text_curve = [mean_responsibility_entropy_from_cosines(cos_text, float(kv)) for kv in kappas]
    h_img_curve = [mean_responsibility_entropy_from_cosines(cos_img, float(kv)) for kv in kappas]

    ax1.plot(kappas, h_img_curve, color="#1f77b4", linewidth=2.2, label="Image Patch Entropy E_x[H(π(x; κ))]")
    ax1.plot(kappas, h_text_curve, color="#7f7f7f", linestyle="--", linewidth=1.7, label="Text Concept Entropy E_i[H(π(e_i; κ))]")
    ax1.axhline(
        transfer_result.target_text_entropy,
        color="#2ca02c",
        linestyle=":",
        linewidth=1.5,
        label=f"Target Entropy H* = {transfer_result.target_text_entropy:.3f}",
    )
    ax1.scatter(
        [transfer_result.kappa_text],
        [transfer_result.img_entropy_at_kappa_text],
        color="#d62728",
        zorder=5,
        s=55,
        label=f"Unadjusted κ_text = {transfer_result.kappa_text:.2f}",
    )
    ax1.scatter(
        [transfer_result.kappa_img],
        [transfer_result.img_entropy_at_kappa_img],
        color="#1f77b4",
        zorder=5,
        s=55,
        label=f"Transferred κ_img = {transfer_result.kappa_img:.2f}",
    )
    ax1.set_xscale("log")
    ax1.set_xlabel("Concentration Parameter κ (log scale)")
    ax1.set_ylabel("Mean Responsibility Entropy H(π) [nats]")
    ax1.set_title("Entropy-Based Concentration Transfer (Eq. 2)", fontweight="bold")
    ax1.grid(True, which="both", linestyle="--", alpha=0.45)
    ax1.legend(fontsize=8.3)

    # Right: Prototype utilities t_k sorted by Stage 1 text prior utility (Paper Fig. 5 style)
    t_prior = stage1_model.utilities.detach().cpu().numpy()
    nearest_prior_idx = cos_text.argmax(dim=0).numpy()
    order = np.argsort(t_prior)
    y_pos = np.arange(len(order))

    ax2.scatter(t_prior[order], y_pos, color="#7f7f7f", s=50, label="Stage 1 Text Prior (t_k)", zorder=3)
    labels_y: list[str] = []
    if fine_tuned_model is not None:
        mu_ft = F.normalize(fine_tuned_model.prototypes.detach().cpu().to(torch.float64), dim=-1)
        t_ft = fine_tuned_model.utilities.detach().cpu().numpy()
        nearest_ft_idx = (e_norm @ mu_ft.t()).argmax(dim=0).numpy()
        ax2.scatter(t_ft[order], y_pos, color="#1f77b4", marker="s", s=50, label="Stage 2 Fine-Tuned (t_k)", zorder=4)
        for idx in order:
            ax2.plot([t_prior[idx], t_ft[idx]], [len(labels_y), len(labels_y)], color="#bbbbbb", linewidth=1.1, zorder=2)
            labels_y.append(f"P{idx+1:02d}: {concepts[nearest_prior_idx[idx]]} → {concepts[nearest_ft_idx[idx]]}")
    else:
        for idx in order:
            labels_y.append(f"P{idx+1:02d}: {concepts[nearest_prior_idx[idx]]}")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels_y, fontsize=8.0)
    ax2.set_xlim(-0.03, 1.03)
    ax2.set_xlabel("Learned Prototype Traversability Utility t_k ∈ (0, 1)")
    ax2.set_title("Prototype Semantics & Traversability Utilities", fontweight="bold")
    ax2.grid(True, axis="x", linestyle="--", alpha=0.45)
    ax2.legend(fontsize=8.5, loc="lower right")

    fig.tight_layout()
    out_file = out_path / "fig_concentration_transfer_and_prototypes.png"
    fig.savefig(out_file, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_file


def export_summary_tables(
    aggregated_stats: dict[str, dict[int, dict[str, Any]]],
    hypothesis_report: dict[str, Any],
    zero_shot_report: dict[str, Any],
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Write CSV and Markdown summary tables separating the 3-budget hypothesis test and 7-budget curve."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for cond, by_budget in aggregated_stats.items():
        for budget, cell in sorted(by_budget.items()):
            rows.append(
                {
                    "condition": cond,
                    "image_budget": budget,
                    "num_comparisons": cell["num_comparisons"],
                    "num_seeds": cell["hdr_0.25"]["overall_pct"]["n"],
                    "hdr_0.1_mean": round(cell["hdr_0.1"]["overall_pct"]["mean"], 3),
                    "hdr_0.1_std": round(cell["hdr_0.1"]["overall_pct"]["std"], 3),
                    "hdr_0.25_mean": round(cell["hdr_0.25"]["overall_pct"]["mean"], 3),
                    "hdr_0.25_std": round(cell["hdr_0.25"]["overall_pct"]["std"], 3),
                    "hdr_0.25_ci95_half": round(cell["hdr_0.25"]["overall_pct"]["ci_half_width"], 3),
                    "hdr_0.5_mean": round(cell["hdr_0.5"]["overall_pct"]["mean"], 3),
                    "hdr_0.5_std": round(cell["hdr_0.5"]["overall_pct"]["std"], 3),
                    "final_kappa_mean": round(cell["final_ema_kappa"]["mean"], 3),
                }
            )

    df = pd.DataFrame(rows)
    csv_path = out_path / "ablation_summary.csv"
    df.to_csv(csv_path, index=False)

    md_lines = [
        "# Experimental Results Summary",
        "",
        "## 1. Zero-Shot Baselines & Concentration Transfer (Before Stage 2 Fine-Tuning)",
        "",
        "| Zero-Shot Configuration | κ | HDR_0.1 (%) ↓ | HDR_0.25 (%) ↓ | HDR_0.5 (%) ↓ |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for name, info in zero_shot_report.items():
        m = info["metrics"]
        kap_str = f"{info['kappa']:.2f}" if isinstance(info.get("kappa"), (int, float)) else "—"
        md_lines.append(
            f"| {name} | {kap_str} | {m['hdr_0.1']['hdr_pct']:.2f} | "
            f"**{m['hdr_0.25']['hdr_pct']:.2f}** | {m['hdr_0.5']['hdr_pct']:.2f} |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Experiment B — Pre-Registered Concentration-Transfer Hypothesis Test (`HDR_0.25`)",
            "",
            f"- **Hypothesis outcome:** `{hypothesis_report['budgets_where_transfer_lowered_mean_hdr']}` / "
            f"`{len(hypothesis_report['hypothesis_image_budgets'])}` core budgets improved "
            f"(Supported = **`{hypothesis_report['hypothesis_supported']}`**).",
            "",
            "| Images (N) | Comparisons (3N/2) | Transfer ON (κ_img) Mean ± SD | Transfer OFF (κ_text) Mean ± SD | Paired Δ (OFF − ON) ± CI95 | Paired p-value |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    paired_map = hypothesis_report["paired_results_by_image_budget"]
    for b in hypothesis_report["hypothesis_image_budgets"]:
        if b not in paired_map:
            continue
        p = paired_map[b]
        d = p["paired_delta_off_minus_on_pct"]
        md_lines.append(
            f"| {b} | {p['num_comparisons']} | {p['transfer_on_mean_pct']:.2f} ± {p['transfer_on_std_pct']:.2f} | "
            f"{p['transfer_off_mean_pct']:.2f} ± {p['transfer_off_std_pct']:.2f} | "
            f"{d['mean']:+.2f} ± {d['ci_half_width']:.2f} | {p['paired_p_two_sided']:.4f} |"
        )

    md_lines.extend(
        [
            "",
            "## 3. Experiment A & B — Full 7-Budget Sample-Efficiency Table (`HDR_0.25` % ↓)",
            "",
            "| Images (N) | Comparisons | Lang Prior + Transfer ON | Lang Prior + Transfer OFF | Random Init |",
            "| :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    all_budgets = sorted({int(r["image_budget"]) for r in rows})
    for b in all_budgets:
        comp_n = next((r["num_comparisons"] for r in rows if r["image_budget"] == b), 3 * b // 2)
        cells: list[str] = []
        for cond in ["lang_prior_transfer_on", "lang_prior_transfer_off", "random_init"]:
            if cond in aggregated_stats and b in aggregated_stats[cond]:
                st = aggregated_stats[cond][b]["hdr_0.25"]["overall_pct"]
                cells.append(f"{st['mean']:.2f} ± {st['std']:.2f}")
            else:
                cells.append("—")
        md_lines.append(f"| {b} | {comp_n} | {cells[0]} | {cells[1]} | {cells[2]} |")

    md_path = out_path / "ablation_tables.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return csv_path, md_path
