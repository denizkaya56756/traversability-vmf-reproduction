"""Worked-example dense traversability map inference and multi-condition visualization.

Implements dense pixel-level traversability estimation (arXiv:2610.02974, Sec. III-D & Fig. 4)
on arbitrary user-supplied RGB photos (with automatic smartphone EXIF orientation correction):
1. Extracts frozen ReSiReg Mini dense patch features (`apply_resireg_lite=False`, `[1, 512, H_p, W_p]`).
2. Evaluates saved vMF prototype checkpoints across conditions on every patch token to obtain
   patch traversability `s(x) in (0, 1)` and responsibility entropy `H(pi(x))`, then bilinearly
   upsamples to native image resolution on a shared fixed `[0, 1]` scale (no per-image min-max
   stretching, preserving score contraction diagnostics).
3. Renders side-by-side comparison grids for:
   - Experiment B ("both conditions"): Concentration Transfer OFF (kappa_text) vs. Transfer ON (kappa_img)
     (both Few-Shot Fine-Tuned and Zero-Shot before image adaptation)
   - Experiment A ("both conditions"): Random Prototype Init vs. Language-Prior Prototype Init
   plus per-photo diagnostic cards and Markdown/CSV quantitative summaries.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from src.models.vmf_head import VMFPrototypeEstimator
from src.vlm.cache_features import load_resireg_mini

SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class DensePredictionMap:
    score_map: np.ndarray          # [H, W], float32 in (0, 1)
    entropy_map: np.ndarray        # [H, W], float32 in [0, log K]
    mean_score: float
    std_score: float
    p95_minus_p05: float
    mean_entropy: float
    kappa: float
    top_prototypes: list[dict[str, Any]]


def discover_input_images(images_dir: Path | None, explicit_images: list[Path] | None = None) -> list[Path]:
    """Collect and deterministically sort valid RGB image files from explicit paths and/or a folder."""
    found: list[Path] = []
    if explicit_images:
        for p in explicit_images:
            if not p.exists():
                raise FileNotFoundError(f"Specified example image does not exist: {p}")
            found.append(p)
    if images_dir is not None and images_dir.exists():
        for p in sorted(images_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
                found.append(p)
    # Deduplicate while preserving order
    unique: list[Path] = []
    seen: set[Path] = set()
    for p in found:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


def load_oriented_rgb_image(image_path: Path, max_side: int = 1280) -> Image.Image:
    """Load an image, apply EXIF orientation transpose (crucial for phone photos), and cap max side."""
    with Image.open(image_path) as im:
        oriented = ImageOps.exif_transpose(im).convert("RGB")
    w, h = oriented.size
    longest = max(w, h)
    if max_side > 0 and longest > max_side:
        scale = max_side / float(longest)
        new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
        oriented = oriented.resize(new_size, Image.Resampling.BICUBIC)
    return oriented


def load_estimator_checkpoint(
    ckpt_path: Path,
    num_prototypes: int = 16,
    embed_dim: int = 512,
    eps: float = 1e-6,
    device: str | torch.device = "cpu",
) -> VMFPrototypeEstimator:
    """Instantiate a VMFPrototypeEstimator and load saved state_dict weights."""
    estimator = VMFPrototypeEstimator(
        num_prototypes=num_prototypes,
        embed_dim=embed_dim,
        eps=eps,
    )
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    estimator.load_state_dict(state)
    return estimator.to(device=device, dtype=torch.float32).eval()


@torch.no_grad()
def extract_dense_feature_map(
    pil_img: Image.Image,
    vlm_model: Any,
    image_processor: Any,
    device: str | torch.device,
    apply_resireg_lite: bool = False,
) -> torch.Tensor:
    """Encode a single RGB PIL image into unit-normalized dense VLM patch map `[D, H_p, W_p]`."""
    pixel_values = image_processor(images=[pil_img], return_tensors="pt")["pixel_values"].to(
        device=device,
        dtype=torch.float32,
    )
    out = vlm_model(pixel_values=pixel_values, apply_resireg_lite=apply_resireg_lite)
    dense = out.dense_embeds_resireg_lite if apply_resireg_lite else out.dense_embeds
    return F.normalize(dense[0].to(torch.float32), dim=0)  # [D, H_p, W_p]


@torch.no_grad()
def predict_dense_traversability_from_features(
    dense_fmap: torch.Tensor,
    target_hw: tuple[int, int],
    estimator: VMFPrototypeEstimator,
    concepts: list[str] | None = None,
    concept_embeds: torch.Tensor | None = None,
) -> DensePredictionMap:
    """Apply a vMF estimator to every patch in `[D, H_p, W_p]` and bilinearly upsample to `target_hw`."""
    estimator.eval()
    dev = next(estimator.parameters()).device
    d, h_p, w_p = dense_fmap.shape
    flat_patches = F.normalize(dense_fmap.to(device=dev, dtype=torch.float32).permute(1, 2, 0).reshape(-1, d), dim=-1)

    scores_flat, pi_flat = estimator(flat_patches, return_responsibilities=True)  # [N_p], [N_p, K]

    safe_pi = torch.clamp(pi_flat.to(torch.float64), min=1e-15)
    ent_flat = -(safe_pi * torch.log(safe_pi)).sum(dim=-1).to(torch.float32)

    score_grid = scores_flat.reshape(1, 1, h_p, w_p)
    ent_grid = ent_flat.reshape(1, 1, h_p, w_p)

    score_up = F.interpolate(score_grid, size=target_hw, mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    ent_up = F.interpolate(ent_grid, size=target_hw, mode="bilinear", align_corners=False)[0, 0].cpu().numpy()

    p95, p05 = np.percentile(score_up, [95.0, 5.0])

    # Identify top-3 most heavily weighted prototypes across the scene for interpretability
    mean_resp = pi_flat.mean(dim=0).cpu()  # [K]
    utils = estimator.utilities.detach().cpu()
    top_k_idx = torch.argsort(mean_resp, descending=True)[:3].tolist()

    nearest_names: list[str] | None = None
    if concepts is not None and concept_embeds is not None:
        mu_cpu = F.normalize(estimator.prototypes.detach().cpu().to(torch.float32), dim=-1)
        ce_cpu = F.normalize(concept_embeds.detach().cpu().to(torch.float32), dim=-1)
        nearest_idx = (ce_cpu @ mu_cpu.t()).argmax(dim=0).tolist()
        nearest_names = [concepts[i] for i in nearest_idx]

    top_protos: list[dict[str, Any]] = []
    for k_idx in top_k_idx:
        top_protos.append(
            {
                "prototype_id": int(k_idx + 1),
                "mean_responsibility": float(mean_resp[k_idx].item()),
                "utility": float(utils[k_idx].item()),
                "nearest_concept": nearest_names[k_idx] if nearest_names is not None else f"proto_{k_idx+1}",
            }
        )

    return DensePredictionMap(
        score_map=score_up.astype(np.float32),
        entropy_map=ent_up.astype(np.float32),
        mean_score=float(score_up.mean()),
        std_score=float(score_up.std()),
        p95_minus_p05=float(p95 - p05),
        mean_entropy=float(ent_up.mean()),
        kappa=float(estimator.kappa.detach().cpu().item()),
        top_prototypes=top_protos,
    )


def _render_condition_pair_grid(
    photos: list[tuple[str, Image.Image]],
    maps_cond_a: list[DensePredictionMap],
    maps_cond_b: list[DensePredictionMap],
    title_cond_a: str,
    title_cond_b: str,
    diff_title: str,
    suptitle: str,
    out_png: Path,
    out_pdf: Path | None = None,
    cmap_trav: str = "viridis",
) -> None:
    """Render N-photo x 4-column comparison grid on a shared fixed [0, 1] traversability scale."""
    n_rows = len(photos)
    fig, axes = plt.subplots(
        n_rows,
        4,
        figsize=(15.5, 3.6 * n_rows + 0.7),
        squeeze=False,
    )

    im_trav_handle = None
    im_diff_handle = None

    for r, ((name, pil_img), pred_a, pred_b) in enumerate(zip(photos, maps_cond_a, maps_cond_b)):
        rgb_np = np.asarray(pil_img)
        ax_rgb, ax_a, ax_b, ax_diff = axes[r]

        ax_rgb.imshow(rgb_np)
        ax_rgb.set_title(f"{name}\nInput Photo ({pil_img.width}×{pil_img.height})", fontsize=9.5, fontweight="bold")
        ax_rgb.axis("off")

        im_trav_handle = ax_a.imshow(pred_a.score_map, cmap=cmap_trav, vmin=0.0, vmax=1.0)
        ax_a.set_title(
            f"{title_cond_a}\nμ={pred_a.mean_score:.2f} | Δ₉₅₋₀₅={pred_a.p95_minus_p05:.2f} | κ={pred_a.kappa:.1f}",
            fontsize=9.0,
        )
        ax_a.axis("off")

        im_trav_handle = ax_b.imshow(pred_b.score_map, cmap=cmap_trav, vmin=0.0, vmax=1.0)
        ax_b.set_title(
            f"{title_cond_b}\nμ={pred_b.mean_score:.2f} | Δ₉₅₋₀₅={pred_b.p95_minus_p05:.2f} | κ={pred_b.kappa:.1f}",
            fontsize=9.0,
        )
        ax_b.axis("off")

        diff = pred_b.score_map - pred_a.score_map
        im_diff_handle = ax_diff.imshow(diff, cmap="coolwarm", vmin=-0.35, vmax=0.35)
        ax_diff.set_title(
            f"{diff_title}\nmax|Δ|={ float(np.abs(diff).max()):.2f} | mean|Δ|={float(np.abs(diff).mean()):.2f}",
            fontsize=9.0,
        )
        ax_diff.axis("off")

    fig.suptitle(suptitle, fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.97))

    if im_trav_handle is not None:
        cax1 = fig.add_axes([0.16, 0.022, 0.34, 0.018])
        cb1 = fig.colorbar(im_trav_handle, cax=cax1, orientation="horizontal")
        cb1.set_label("Estimated Traversability s(x) ∈ [0, 1] (fixed scale; higher = more traversable)", fontsize=9.0)

    if im_diff_handle is not None:
        cax2 = fig.add_axes([0.58, 0.022, 0.30, 0.018])
        cb2 = fig.colorbar(im_diff_handle, cax=cax2, orientation="horizontal")
        cb2.set_label(f"Score Difference ({diff_title})", fontsize=9.0)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    if out_pdf is not None:
        fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def _render_single_photo_diagnostic_card(
    photo_name: str,
    pil_img: Image.Image,
    preds_by_key: dict[str, DensePredictionMap],
    budget_images: int,
    out_png: Path,
) -> None:
    """Save a 2x3 detailed inspection card for a single photo (RGB, Overlay, Exp B pair, Random Init, Entropy)."""
    rgb_np = np.asarray(pil_img)
    p_on = preds_by_key["lang_prior_transfer_on"]
    p_off = preds_by_key["lang_prior_transfer_off"]
    p_rand = preds_by_key["random_init"]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))

    # (0, 0): Original RGB
    axes[0, 0].imshow(rgb_np)
    axes[0, 0].set_title(f"Input Photo: {photo_name}", fontweight="bold")
    axes[0, 0].axis("off")

    # (0, 1): Blended Overlay (Transfer ON)
    axes[0, 1].imshow(rgb_np)
    axes[0, 1].imshow(p_on.score_map, cmap="viridis", vmin=0.0, vmax=1.0, alpha=0.52)
    top_str = ", ".join(f"{ d['nearest_concept'] }({d['utility']:.2f})" for d in p_on.top_prototypes[:2])
    axes[0, 1].set_title(f"Overlay (Transfer ON)\nTop concepts: {top_str}", fontsize=9.5)
    axes[0, 1].axis("off")

    # (0, 2): Responsibility Entropy H(pi(x))
    im_ent = axes[0, 2].imshow(p_on.entropy_map, cmap="magma")
    axes[0, 2].set_title(f"Assignment Entropy H(π(x))\nMean H = {p_on.mean_entropy:.3f} nats", fontsize=9.5)
    axes[0, 2].axis("off")
    plt.colorbar(im_ent, ax=axes[0, 2], fraction=0.046, pad=0.03)

    # (1, 0): Few-Shot Transfer OFF
    im_t = axes[1, 0].imshow(p_off.score_map, cmap="viridis", vmin=0.0, vmax=1.0)
    axes[1, 0].set_title(
        f"Exp B: Transfer OFF (κ_init=κ_text, κ={p_off.kappa:.1f})\n"
        f"mean={p_off.mean_score:.2f} | Δ₉₅₋₀₅={p_off.p95_minus_p05:.2f}",
        fontsize=9.5,
    )
    axes[1, 0].axis("off")

    # (1, 1): Few-Shot Transfer ON
    axes[1, 1].imshow(p_on.score_map, cmap="viridis", vmin=0.0, vmax=1.0)
    axes[1, 1].set_title(
        f"Exp B: Transfer ON (κ_init=κ_img, κ={p_on.kappa:.1f})\n"
        f"mean={p_on.mean_score:.2f} | Δ₉₅₋₀₅={p_on.p95_minus_p05:.2f}",
        fontsize=9.5,
    )
    axes[1, 1].axis("off")

    # (1, 2): Exp A Random Init
    axes[1, 2].imshow(p_rand.score_map, cmap="viridis", vmin=0.0, vmax=1.0)
    axes[1, 2].set_title(
        f"Exp A: Random Init ({3 * budget_images // 2} comps, κ={p_rand.kappa:.1f})\n"
        f"mean={p_rand.mean_score:.2f} | Δ₉₅₋₀₅={p_rand.p95_minus_p05:.2f}",
        fontsize=9.5,
    )
    axes[1, 2].axis("off")
    plt.colorbar(im_t, ax=axes[1, 2], fraction=0.046, pad=0.03, label="Traversability [0, 1]")

    fig.suptitle(
        f"Worked Example Diagnostic — {photo_name} (Adapted Budget: {budget_images} images = {3 * budget_images // 2} comparisons)",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def evaluate_worked_examples(
    checkpoints_dir: Path,
    image_paths: list[Path],
    output_dir: Path,
    image_budget: int = 32,
    use_frozen_kappa_checkpoints: bool = False,
    device: str = "cuda",
    max_image_side: int = 1280,
    precomputed_dense_maps: list[torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Run dense traversability evaluation across all conditions on a list of example photos."""
    if not image_paths:
        raise ValueError("No input example images provided to evaluate_worked_examples.")

    manifest_path = checkpoints_dir / "checkpoint_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing checkpoint_manifest.json in {checkpoints_dir}. Run `run_reproduction.py` first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    resolved_device = device if (not device.startswith("cuda") or torch.cuda.is_available()) else "cpu"
    num_prototypes = int(manifest["num_prototypes"])
    embed_dim = int(manifest["embed_dim"])
    eps = float(manifest.get("eps", 1e-6))

    # Load optional concept bank for prototype semantic labels
    concepts: list[str] | None = None
    concept_embeds: torch.Tensor | None = None
    concept_bank_path = checkpoints_dir / "concept_bank.pt"
    if concept_bank_path.exists():
        cb = torch.load(concept_bank_path, map_location="cpu", weights_only=False)
        concepts = list(cb["concepts"])
        concept_embeds = cb["concept_embeds"]

    # Resolve requested budget (fallback to closest available budget if exact budget wasn't run)
    stage2_map: dict[str, dict[str, str]] = manifest["stage2_checkpoints"]
    avail_budgets = sorted(int(b) for b in stage2_map["lang_prior_transfer_on"].keys())
    if image_budget not in avail_budgets:
        chosen_budget = min(avail_budgets, key=lambda b: abs(b - image_budget))
        print(f"[WARN] Requested budget={image_budget} not in saved budgets {avail_budgets}; using {chosen_budget}.")
    else:
        chosen_budget = image_budget
    b_key = str(chosen_budget)
    num_comps = (3 * chosen_budget) // 2

    prefix = "frozen_kappa_" if (use_frozen_kappa_checkpoints and f"frozen_kappa_lang_prior_transfer_on" in stage2_map) else ""
    estimators: dict[str, VMFPrototypeEstimator] = {
        "zero_shot_transfer_off": load_estimator_checkpoint(
            checkpoints_dir / manifest["zero_shot_checkpoints"]["transfer_off"],
            num_prototypes=num_prototypes,
            embed_dim=embed_dim,
            eps=eps,
            device=resolved_device,
        ),
        "zero_shot_transfer_on": load_estimator_checkpoint(
            checkpoints_dir / manifest["zero_shot_checkpoints"]["transfer_on"],
            num_prototypes=num_prototypes,
            embed_dim=embed_dim,
            eps=eps,
            device=resolved_device,
        ),
        "lang_prior_transfer_off": load_estimator_checkpoint(
            checkpoints_dir / stage2_map[f"{prefix}lang_prior_transfer_off"][b_key],
            num_prototypes=num_prototypes,
            embed_dim=embed_dim,
            eps=eps,
            device=resolved_device,
        ),
        "lang_prior_transfer_on": load_estimator_checkpoint(
            checkpoints_dir / stage2_map[f"{prefix}lang_prior_transfer_on"][b_key],
            num_prototypes=num_prototypes,
            embed_dim=embed_dim,
            eps=eps,
            device=resolved_device,
        ),
        "random_init": load_estimator_checkpoint(
            checkpoints_dir / stage2_map["random_init"][b_key],
            num_prototypes=num_prototypes,
            embed_dim=embed_dim,
            eps=eps,
            device=resolved_device,
        ),
    }

    # Load frozen ReSiReg Mini unless precomputed dense feature maps were passed (e.g., unit tests)
    vlm_model = None
    image_processor = None
    if precomputed_dense_maps is None:
        vlm_model, _, image_processor = load_resireg_mini(
            model_id=str(manifest["model_id"]),
            device=resolved_device,
        )

    photos: list[tuple[str, Image.Image]] = []
    preds_per_model: dict[str, list[DensePredictionMap]] = {k: [] for k in estimators}
    metric_rows: list[dict[str, Any]] = []

    output_dir.mkdir(parents=True, exist_ok=True)
    per_photo_dir = output_dir / "per_photo"

    for idx, img_path in enumerate(image_paths):
        pil_img = load_oriented_rgb_image(img_path, max_side=max_image_side)
        photo_label = img_path.name
        photos.append((photo_label, pil_img))

        if precomputed_dense_maps is not None:
            dense_fmap = precomputed_dense_maps[idx]
        else:
            dense_fmap = extract_dense_feature_map(
                pil_img=pil_img,
                vlm_model=vlm_model,
                image_processor=image_processor,
                device=resolved_device,
                apply_resireg_lite=bool(manifest.get("apply_resireg_lite", False)),
            )

        target_hw = (pil_img.height, pil_img.width)
        single_photo_preds: dict[str, DensePredictionMap] = {}
        for m_key, est in estimators.items():
            pred = predict_dense_traversability_from_features(
                dense_fmap=dense_fmap,
                target_hw=target_hw,
                estimator=est,
                concepts=concepts,
                concept_embeds=concept_embeds,
            )
            preds_per_model[m_key].append(pred)
            single_photo_preds[m_key] = pred
            metric_rows.append(
                {
                    "photo": photo_label,
                    "width": pil_img.width,
                    "height": pil_img.height,
                    "model_condition": m_key,
                    "image_budget": 0 if m_key.startswith("zero_shot") else chosen_budget,
                    "num_comparisons": 0 if m_key.startswith("zero_shot") else num_comps,
                    "kappa": round(pred.kappa, 4),
                    "mean_traversability": round(pred.mean_score, 4),
                    "std_traversability": round(pred.std_score, 4),
                    "p95_minus_p05_contrast": round(pred.p95_minus_p05, 4),
                    "mean_responsibility_entropy": round(pred.mean_entropy, 4),
                    "top_prototype_concepts": "; ".join(
                        f"{d['nearest_concept']}(t={d['utility']:.2f}, π={d['mean_responsibility']:.2f})"
                        for d in pred.top_prototypes
                    ),
                }
            )

        _render_single_photo_diagnostic_card(
            photo_name=photo_label,
            pil_img=pil_img,
            preds_by_key=single_photo_preds,
            budget_images=chosen_budget,
            out_png=per_photo_dir / f"{img_path.stem}_diagnostic.png",
        )

    # 1. Experiment B (Few-Shot Fine-Tuned): Transfer OFF vs. Transfer ON
    expb_ft_png = output_dir / f"worked_example_expB_fewshot_budget{chosen_budget}.png"
    expb_ft_pdf = output_dir / f"worked_example_expB_fewshot_budget{chosen_budget}.pdf"
    _render_condition_pair_grid(
        photos=photos,
        maps_cond_a=preds_per_model["lang_prior_transfer_off"],
        maps_cond_b=preds_per_model["lang_prior_transfer_on"],
        title_cond_a=f"Transfer OFF (κ_init = κ_text)",
        title_cond_b=f"Transfer ON (κ_init = κ_img)",
        diff_title="Transfer ON − Transfer OFF",
        suptitle=(
            f"Worked Example — Experiment B Both Conditions (Few-Shot Adapted: "
            f"{chosen_budget} Images / {num_comps} Preference Comparisons)"
        ),
        out_png=expb_ft_png,
        out_pdf=expb_ft_pdf,
    )

    # 2. Experiment B (Zero-Shot Pre-Adaptation): Transfer OFF (kappa_text) vs. Transfer ON (kappa_img)
    expb_zs_png = output_dir / "worked_example_expB_zeroshot_transfer.png"
    expb_zs_pdf = output_dir / "worked_example_expB_zeroshot_transfer.pdf"
    _render_condition_pair_grid(
        photos=photos,
        maps_cond_a=preds_per_model["zero_shot_transfer_off"],
        maps_cond_b=preds_per_model["zero_shot_transfer_on"],
        title_cond_a="Zero-Shot Transfer OFF (κ_text)",
        title_cond_b="Zero-Shot Transfer ON (κ_img)",
        diff_title="Transfer ON − Transfer OFF",
        suptitle="Worked Example — Zero-Shot Concentration Transfer Effect (Before Image Fine-Tuning)",
        out_png=expb_zs_png,
        out_pdf=expb_zs_pdf,
    )

    # 3. Experiment A (Few-Shot Reproduction): Random Init vs. Language-Prior Init
    expa_png = output_dir / f"worked_example_expA_init_budget{chosen_budget}.png"
    expa_pdf = output_dir / f"worked_example_expA_init_budget{chosen_budget}.pdf"
    _render_condition_pair_grid(
        photos=photos,
        maps_cond_a=preds_per_model["random_init"],
        maps_cond_b=preds_per_model["lang_prior_transfer_on"],
        title_cond_a="Random Prototype Init",
        title_cond_b="Language-Prior Prototype Init",
        diff_title="Language Prior − Random Init",
        suptitle=(
            f"Worked Example — Experiment A Both Conditions (Few-Shot Adapted: "
            f"{chosen_budget} Images / {num_comps} Preference Comparisons)"
        ),
        out_png=expa_png,
        out_pdf=expa_pdf,
    )

    df = pd.DataFrame(metric_rows)
    csv_file = output_dir / "worked_examples_metrics.csv"
    df.to_csv(csv_file, index=False)

    md_lines = [
        "# Worked Example: Dense Traversability Maps on Example Photos",
        "",
        f"- **Evaluated Few-Shot Budget:** `{chosen_budget}` training images (`{num_comps}` pairwise comparisons)",
        f"- **Number of Example Photos:** `{len(photos)}`",
        f"- **Stage 1 κ_text:** `{manifest['kappa_text']:.3f}` → **Entropy-Transferred κ_img:** `{manifest['kappa_img']:.3f}`",
        "",
        "| Photo | Condition | κ | Mean Score | Spatial Contrast (P95−P05) | Mean Entropy H(π) | Top Activated Prototype Concepts |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :--- |",
    ]
    for row in metric_rows:
        md_lines.append(
            f"| `{row['photo']}` | `{row['model_condition']}` | {row['kappa']:.2f} | "
            f"{row['mean_traversability']:.3f} | {row['p95_minus_p05_contrast']:.3f} | "
            f"{row['mean_responsibility_entropy']:.3f} | {row['top_prototype_concepts']} |"
        )

    md_file = output_dir / "worked_examples_summary.md"
    md_file.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "num_photos": len(photos),
        "chosen_image_budget": chosen_budget,
        "num_comparisons": num_comps,
        "expB_fewshot_figure": str(expb_ft_png),
        "expB_zeroshot_figure": str(expb_zs_png),
        "expA_fewshot_figure": str(expa_png),
        "metrics_csv": str(csv_file),
        "summary_markdown": str(md_file),
        "per_photo_dir": str(per_photo_dir),
    }
