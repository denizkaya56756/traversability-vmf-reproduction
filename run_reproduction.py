#!/usr/bin/env python3
"""Single-command reproduction and concentration-transfer ablation runner.

Matches Proposal Sec. 9 command specification:
    python run_reproduction.py --config configs/wayfast_ablation.yaml --seeds 5 --device cuda

Pipeline stages executed end-to-end:
1. Load cached frozen ReSiReg Mini embeddings (or automatically extract them if missing and WayFAST RGBs exist).
2. Zero-Shot Static Prompt Gate ('tarmac') checked against Anchor Paper Table I(a).
3. Stage 1 Language-Prior Pretraining (spherical k-means K=16 + frozen-mu L_RIZZ fit on 73 concepts / 307 pairs).
4. Stage 1.5 Entropy-Based Concentration Transfer via bisection on unlabeled WayFAST training patches.
5. Zero-Shot Language-Prior Evaluation before vs. after concentration transfer (Table I(a) & Table III check).
6. Stage 2 Controlled Experiments A & B across matched random seeds and nested disjoint image-pair budgets
   (plus optional frozen-kappa diagnostic sub-ablation on the core hypothesis budgets).
7. Multi-seed statistical aggregation, paired hypothesis test, 5-category failure taxonomy, reproducibility
   manifest logging, and publication-quality figure/table generation.
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml

from src.data.subsets import (
    build_nested_subset,
    generate_epoch_minibatch_schedule,
    generate_minibatch_index_stream,
)
from src.evaluation.failure_taxonomy import (
    analyze_single_run_failures,
    summarize_suite_failure_taxonomy,
)
from src.evaluation.metrics import (
    evaluate_estimator_hdr,
    evaluate_static_prompt_baseline,
)
from src.evaluation.plots import (
    export_summary_tables,
    plot_entropy_transfer_and_prototypes,
    plot_fig3_sample_efficiency,
)
from src.evaluation.stats import (
    aggregate_condition_budget_metrics,
    evaluate_concentration_transfer_hypothesis,
)
from src.models.entropy_transfer import transfer_concentration_by_entropy
from src.training.trainer import (
    build_stage2_initial_estimator,
    train_stage1_language_prior,
    train_stage2_image_adaptation,
)
from src.vlm.cache_features import extract_and_save_all_caches


def _resolve_device(requested: str) -> str:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print(f"[WARN] Requested device '{requested}' but CUDA is unavailable; falling back to 'cpu'.")
        return "cpu"
    return requested


def _collect_environment_metadata(device: str) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "device_used": device,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        meta["cuda_version"] = torch.version.cuda
        meta["gpu_name"] = torch.cuda.get_device_name(0)
    for pkg in ("numpy", "scipy", "pandas", "matplotlib", "transformers"):
        try:
            mod = __import__(pkg)
            meta[f"{pkg}_version"] = getattr(mod, "__version__", "installed")
        except ImportError:
            meta[f"{pkg}_version"] = None
    return meta


def _ensure_caches_exist(cfg: dict[str, Any], lp_cfg: dict[str, Any], cache_dir: Path, device: str) -> None:
    lang_file = cache_dir / "language_prior_cache.pt"
    train_file = cache_dir / "wayfast_train_cache.pt"
    valid_file = cache_dir / "wayfast_valid_cache.pt"
    if lang_file.exists() and train_file.exists() and valid_file.exists():
        return

    rgb_dir = Path(cfg["paths"]["wayfast_rgb_dir"])
    train_csv = Path(cfg["paths"]["train_csv"])
    valid_csv = Path(cfg["paths"]["valid_csv"])
    if not (rgb_dir.exists() and train_csv.exists() and valid_csv.exists()):
        raise FileNotFoundError(
            f"Cached VLM features were not found in '{cache_dir}', and raw WayFAST files were not found at "
            f"'{rgb_dir}' / '{train_csv}'. Run `python scripts/download_wayfast.py` and "
            f"`python scripts/extract_wayfast_cache.py` (or pass `--cache-dir` pointing to extracted `.pt` caches)."
        )

    print(f"[INFO] Cache missing in {cache_dir}; starting one-time ReSiReg Mini feature extraction...")
    extract_and_save_all_caches(
        wayfast_rgb_dir=rgb_dir,
        train_csv_path=train_csv,
        valid_csv_path=valid_csv,
        concepts_json_path=Path(lp_cfg["vocabulary"]["concepts_path"]),
        comparisons_csv_path=Path(lp_cfg["vocabulary"]["comparisons_path"]),
        cache_dir=cache_dir,
        model_id=str(cfg["vlm"]["model_id"]),
        apply_resireg_lite=bool(cfg["vlm"].get("apply_resireg_lite", False)),
        static_baseline_prompt=str(lp_cfg["vocabulary"].get("static_baseline_prompt", "tarmac")),
        image_batch_size=int(cfg["vlm"].get("image_batch_size", 32)),
        patches_per_image=int(cfg["vlm"].get("unlabeled_patch_sample_per_image", 8)),
        max_unlabeled_patches=int(cfg["vlm"].get("max_unlabeled_patches", 65536)),
        device=device,
    )


def run_pipeline(
    config_path: Path,
    num_seeds_override: int | None = None,
    device_str: str = "cuda",
    cache_dir_override: Path | None = None,
    output_dir_override: Path | None = None,
    budgets_override: list[int] | None = None,
    epochs_override: int | None = None,
    iters_override: int | None = None,
    iteration_schedule_override: str | None = None,
) -> dict[str, Any]:
    suite_start = time.perf_counter()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    lp_cfg_path = Path(cfg["paths"]["language_prior_config"])
    lp_cfg = yaml.safe_load(lp_cfg_path.read_text(encoding="utf-8"))

    device = _resolve_device(device_str)
    cache_dir = cache_dir_override or Path(cfg["paths"]["cache_dir"])
    output_dir = output_dir_override or Path(cfg["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    _ensure_caches_exist(cfg, lp_cfg, cache_dir=cache_dir, device=device)

    print(f"[1/6] Loading cached VLM embeddings from {cache_dir} ...")
    lang_cache = torch.load(cache_dir / "language_prior_cache.pt", map_location="cpu", weights_only=False)
    train_cache = torch.load(cache_dir / "wayfast_train_cache.pt", map_location="cpu", weights_only=False)
    valid_cache = torch.load(cache_dir / "wayfast_valid_cache.pt", map_location="cpu", weights_only=False)

    thresholds = [float(t) for t in cfg["evaluation"]["thresholds"]]
    primary_tau = float(cfg["evaluation"]["primary_threshold"])
    confidence = float(cfg["evaluation"].get("confidence_level", 0.95))

    # 2. Zero-Shot Static Prompt Sanity Gate ('tarmac', Table I(a))
    print("[2/6] Evaluating Zero-Shot Static Prompt Sanity Gate ('tarmac') ...")
    concepts_list: list[str] = list(lang_cache["concepts"])
    static_prompt_str = str(lang_cache.get("static_prompt", "tarmac"))
    static_vocab_idx = concepts_list.index(static_prompt_str) if static_prompt_str in concepts_list else None
    static_gate = evaluate_static_prompt_baseline(
        x_a=valid_cache["x_a"],
        x_b=valid_cache["x_b"],
        relation=valid_cache["relation"],
        static_prompt_embed=lang_cache["static_prompt_embed"],
        vocab_embeds=lang_cache["concept_embeds"],
        static_prompt_vocab_idx=static_vocab_idx,
        thresholds=thresholds,
    )
    mm_m = static_gate["minmax_normalized_cosine"]
    print(
        f"      Static '{static_prompt_str}' (min-max cos): "
        f"HDR_0.1={mm_m['hdr_0.1']['hdr_pct']:.2f}% | "
        f"HDR_0.25={mm_m['hdr_0.25']['hdr_pct']:.2f}% | "
        f"HDR_0.5={mm_m['hdr_0.5']['hdr_pct']:.2f}%"
    )
    if "vocab_temperature_softmax" in static_gate:
        vs_m = static_gate["vocab_temperature_softmax"]
        print(
            f"      Static '{static_prompt_str}' (vocab softmax): "
            f"HDR_0.1={vs_m['hdr_0.1']['hdr_pct']:.2f}% | "
            f"HDR_0.25={vs_m['hdr_0.25']['hdr_pct']:.2f}% | "
            f"HDR_0.5={vs_m['hdr_0.5']['hdr_pct']:.2f}%"
        )

    # 3. Stage 1: Language-Prior Pretraining
    s1_cfg = lp_cfg["stage1_training"]
    s1_epochs = int(epochs_override or s1_cfg["epochs"])
    s1_iters = int(iters_override or s1_cfg["iterations_per_epoch"])
    print(f"[3/6] Training Stage 1 Language Prior ({s1_epochs} epochs x {s1_iters} iters, frozen mu_k) ...")
    stage1_res = train_stage1_language_prior(
        concept_embeds=lang_cache["concept_embeds"],
        concept_a_idx=lang_cache["concept_a_idx"],
        concept_b_idx=lang_cache["concept_b_idx"],
        relation=lang_cache["relation"],
        num_prototypes=int(s1_cfg["num_prototypes"]),
        kmeans_restarts=int(s1_cfg.get("spherical_kmeans_restarts", 32)),
        kmeans_max_iter=int(s1_cfg.get("spherical_kmeans_max_iter", 150)),
        kmeans_seed=int(s1_cfg.get("spherical_kmeans_seed", 42)),
        lr=float(s1_cfg["lr"]),
        batch_size=int(s1_cfg["batch_size"]),
        epochs=s1_epochs,
        iterations_per_epoch=s1_iters,
        loss_margin=float(s1_cfg["loss_margin"]),
        init_kappa=float(s1_cfg.get("init_kappa", 10.0)),
        eps=float(s1_cfg.get("eps", 1e-6)),
        seed=int(s1_cfg.get("seed", 42)),
        device=device,
    )
    kappa_text = float(stage1_res.model.kappa.detach().cpu().item())
    print(
        f"      Stage 1 complete in {stage1_res.elapsed_seconds:.1f}s | "
        f"k-means mean cosine={stage1_res.kmeans_result.mean_cosine:.4f} | kappa_text={kappa_text:.3f}"
    )

    # 4. Stage 1.5: Entropy-Based Concentration Transfer (Bisection)
    ct_cfg = cfg["concentration_transfer"]
    print("[4/6] Running Entropy-Based Concentration Transfer (Bisection on unlabeled train patches) ...")
    transfer_res = transfer_concentration_by_entropy(
        prototypes=stage1_res.model.prototypes,
        concept_embeddings=lang_cache["concept_embeds"],
        unlabeled_patch_embeddings=train_cache["unlabeled_patches"],
        kappa_text=kappa_text,
        min_kappa=float(ct_cfg.get("min_kappa", 1e-4)),
        max_kappa=float(ct_cfg.get("max_kappa", 1e4)),
        tol=float(ct_cfg.get("tol", 1e-7)),
        max_iter=int(ct_cfg.get("max_iter", 120)),
    )
    print(
        f"      Transfer converged={transfer_res.converged} ({transfer_res.iterations} iters) | "
        f"kappa_text={transfer_res.kappa_text:.3f} -> kappa_img={transfer_res.kappa_img:.3f} "
        f"(H*={transfer_res.target_text_entropy:.4f}, H_unadj={transfer_res.img_entropy_at_kappa_text:.4f})"
    )

    # Zero-shot evaluations before vs. after concentration transfer
    zs_unadjusted_model = copy.deepcopy(stage1_res.model).to(device)
    zs_transferred_model = copy.deepcopy(stage1_res.model).to(device)
    zs_transferred_model.set_kappa(transfer_res.kappa_img)

    zs_metrics_unadj = evaluate_estimator_hdr(
        zs_unadjusted_model,
        valid_cache["x_a"],
        valid_cache["x_b"],
        valid_cache["relation"],
        thresholds=thresholds,
    )
    zs_metrics_trans = evaluate_estimator_hdr(
        zs_transferred_model,
        valid_cache["x_a"],
        valid_cache["x_b"],
        valid_cache["relation"],
        thresholds=thresholds,
    )
    print(
        f"      Zero-Shot Stage 1 (Transfer OFF, κ_text={kappa_text:.3f}): "
        f"HDR_0.1={zs_metrics_unadj['hdr_0.1']['hdr_pct']:.2f}% | "
        f"HDR_0.25={zs_metrics_unadj['hdr_0.25']['hdr_pct']:.2f}% | "
        f"HDR_0.5={zs_metrics_unadj['hdr_0.5']['hdr_pct']:.2f}%"
    )
    print(
        f"      Zero-Shot Stage 1 (Transfer ON,  κ_img ={transfer_res.kappa_img:.3f}): "
        f"HDR_0.1={zs_metrics_trans['hdr_0.1']['hdr_pct']:.2f}% | "
        f"HDR_0.25={zs_metrics_trans['hdr_0.25']['hdr_pct']:.2f}% | "
        f"HDR_0.5={zs_metrics_trans['hdr_0.5']['hdr_pct']:.2f}%"
    )
    zero_shot_report: dict[str, Any] = {
        f"VLM + Static Prompt ('{static_prompt_str}', min-max cos)": {
            "kappa": None,
            "metrics": static_gate["minmax_normalized_cosine"],
        },
        "Stage 1 Language Prior (Transfer OFF, κ_text)": {
            "kappa": kappa_text,
            "metrics": zs_metrics_unadj,
        },
        "Stage 1 Language Prior (Transfer ON, κ_img)": {
            "kappa": transfer_res.kappa_img,
            "metrics": zs_metrics_trans,
        },
    }
    if "vocab_temperature_softmax" in static_gate:
        zero_shot_report[f"VLM + Static Prompt ('{static_prompt_str}', vocab softmax)"] = {
            "kappa": None,
            "metrics": static_gate["vocab_temperature_softmax"],
        }

    # 5. Stage 2: Controlled Experiments A & B
    cfg_seeds: list[int] = [int(s) for s in cfg["seeds"]]
    if num_seeds_override is not None:
        seeds = cfg_seeds[:num_seeds_override] if num_seeds_override <= len(cfg_seeds) else list(range(num_seeds_override))
    else:
        seeds = cfg_seeds

    all_budgets = [int(b) for b in (budgets_override or cfg["budgets"]["all_image_budgets"])]
    hyp_budgets = [int(b) for b in cfg["budgets"]["hypothesis_image_budgets"] if int(b) in all_budgets]
    if not hyp_budgets:
        hyp_budgets = list(all_budgets)

    conditions: list[str] = list(cfg["conditions"])
    s2_cfg = cfg["stage2_training"]
    s2_epochs = int(epochs_override or s2_cfg["epochs"])
    s2_iters = int(iters_override or s2_cfg["iterations_per_epoch"])
    s2_batch = int(s2_cfg["batch_size"])
    s2_schedule_mode = str(iteration_schedule_override or s2_cfg.get("iteration_schedule", "epoch_pass"))
    if s2_schedule_mode not in {"epoch_pass", "fixed_iters"}:
        raise ValueError(
            f"Unsupported iteration_schedule={s2_schedule_mode!r}; expected 'epoch_pass' or 'fixed_iters'."
        )
    total_s2_steps = s2_epochs * s2_iters

    row_to_comp: list[list[int]] = train_cache["row_to_comparison_indices"]
    embed_dim = int(train_cache["x_a"].shape[-1])

    schedule_desc = (
        f"epoch_pass, cap {s2_iters}/epoch" if s2_schedule_mode == "epoch_pass" else f"fixed_iters, {s2_iters}/epoch"
    )
    print(
        f"[5/6] Running Stage 2 Suite: {len(seeds)} seeds x {len(all_budgets)} budgets x "
        f"{len(conditions)} conditions ({s2_epochs} epochs, {schedule_desc}) ..."
    )

    run_records: list[dict[str, Any]] = []
    subset_manifests: list[dict[str, Any]] = []
    per_run_taxonomies: list[dict[str, Any]] = []
    exemplar_finetuned_model = None

    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    saved_stage2_ckpts: dict[str, dict[int, str]] = {}

    for budget in all_budgets:
        for seed in seeds:
            subset = build_nested_subset(row_to_comp, image_budget=budget, seed=seed)
            subset_manifests.append(
                {
                    "seed": seed,
                    "requested_image_budget": subset.requested_image_budget,
                    "effective_image_count": subset.effective_image_count,
                    "num_image_pair_rows": subset.num_image_pair_rows,
                    "num_comparisons": subset.num_comparisons,
                    "selected_row_indices": subset.selected_row_indices,
                }
            )
            comp_idx_t = torch.tensor(subset.selected_comparison_indices, dtype=torch.long)
            xa_sub = train_cache["x_a"][comp_idx_t]
            xb_sub = train_cache["x_b"][comp_idx_t]
            rel_sub = train_cache["relation"][comp_idx_t]

            # Shared minibatch order across all compared conditions for (seed, budget)
            stream_seed = seed * 1009 + budget
            if s2_schedule_mode == "epoch_pass":
                epoch_batches = generate_epoch_minibatch_schedule(
                    num_samples=xa_sub.shape[0],
                    batch_size=s2_batch,
                    epochs=s2_epochs,
                    seed=stream_seed,
                    max_iterations_per_epoch=s2_iters,
                )
                batch_stream = None
            else:
                epoch_batches = None
                batch_stream = generate_minibatch_index_stream(
                    num_samples=xa_sub.shape[0],
                    batch_size=s2_batch,
                    total_iterations=total_s2_steps,
                    seed=stream_seed,
                )

            for cond in conditions:
                init_model = build_stage2_initial_estimator(
                    condition=cond,
                    seed=seed,
                    embed_dim=embed_dim,
                    num_prototypes=int(s2_cfg["num_prototypes"]),
                    language_prior_model=stage1_res.model,
                    transferred_kappa_img=transfer_res.kappa_img,
                    random_init_kappa=float(s2_cfg.get("random_init_kappa", 10.0)),
                    eps=float(s2_cfg.get("eps", 1e-6)),
                    kappa_trainable=True,
                )
                s2_res = train_stage2_image_adaptation(
                    initial_model=init_model,
                    x_a_subset=xa_sub,
                    x_b_subset=xb_sub,
                    relation_subset=rel_sub,
                    minibatch_stream=batch_stream,
                    lr=float(s2_cfg["lr"]),
                    epochs=s2_epochs,
                    iterations_per_epoch=s2_iters,
                    loss_margin=float(s2_cfg["loss_margin"]),
                    ema_decay=float(s2_cfg["ema_decay"]),
                    device=device,
                    epoch_batches=epoch_batches,
                )
                metrics = evaluate_estimator_hdr(
                    s2_res.eval_model,
                    valid_cache["x_a"],
                    valid_cache["x_b"],
                    valid_cache["relation"],
                    thresholds=thresholds,
                )
                taxonomy = analyze_single_run_failures(
                    s2_res.eval_model,
                    valid_cache["x_a"],
                    valid_cache["x_b"],
                    valid_cache["relation"],
                    threshold=primary_tau,
                )

                if seed == seeds[0]:
                    ckpt_name = f"{cond}_budget_{budget}_seed_{seed}.pt"
                    torch.save(copy.deepcopy(s2_res.eval_model).cpu().state_dict(), ckpt_dir / ckpt_name)
                    saved_stage2_ckpts.setdefault(cond, {})[int(budget)] = ckpt_name

                if cond == "lang_prior_transfer_on" and budget == max(all_budgets) and seed == seeds[0]:
                    exemplar_finetuned_model = copy.deepcopy(s2_res.eval_model).cpu()

                rec = {
                    "condition": cond,
                    "seed": seed,
                    "image_budget": budget,
                    "effective_image_count": subset.effective_image_count,
                    "num_comparisons": subset.num_comparisons,
                    "iteration_schedule": s2_schedule_mode,
                    "total_steps": s2_res.total_steps,
                    "initial_kappa": s2_res.initial_kappa,
                    "final_ema_kappa": s2_res.final_ema_kappa,
                    "final_train_loss": s2_res.epoch_losses[-1] if s2_res.epoch_losses else None,
                    "elapsed_seconds": s2_res.elapsed_seconds,
                    "metrics": metrics,
                }
                run_records.append(rec)
                per_run_taxonomies.append(
                    {
                        "condition": cond,
                        "seed": seed,
                        "image_budget": budget,
                        "taxonomy": taxonomy,
                    }
                )
                print(
                    f"      [budget={budget:5d} imgs ({subset.num_comparisons:5d} comps) | seed={seed} | {cond:23s}] "
                    f"steps={s2_res.total_steps:4d} | HDR_0.25={metrics['hdr_0.25']['hdr_pct']:5.2f}% | "
                    f"κ: {s2_res.initial_kappa:.2f}->{s2_res.final_ema_kappa:.2f} ({s2_res.elapsed_seconds:.1f}s)"
                )

        # Persist incremental Stage 2 progress after each budget so long runs survive disconnects
        partial_payload = {
            "iteration_schedule": s2_schedule_mode,
            "completed_budgets": [b for b in all_budgets if b <= budget],
            "num_records": len(run_records),
            "run_records": run_records,
        }
        (output_dir / "stage2_progress_partial.json").write_text(
            json.dumps(partial_payload, indent=2) + "\n",
            encoding="utf-8",
        )

    # Optional diagnostic sub-ablation: frozen kappa during Stage 2 on hypothesis budgets
    frozen_kappa_records: list[dict[str, Any]] = []
    if bool(cfg.get("diagnostics", {}).get("run_frozen_kappa_subablation", False)):
        print("[5b/6] Running Diagnostic Sub-Ablation (Frozen κ during Stage 2 on hypothesis budgets) ...")
        for budget in hyp_budgets:
            for seed in seeds:
                subset = build_nested_subset(row_to_comp, image_budget=budget, seed=seed)
                comp_idx_t = torch.tensor(subset.selected_comparison_indices, dtype=torch.long)
                xa_sub = train_cache["x_a"][comp_idx_t]
                xb_sub = train_cache["x_b"][comp_idx_t]
                rel_sub = train_cache["relation"][comp_idx_t]
                stream_seed = seed * 1009 + budget
                if s2_schedule_mode == "epoch_pass":
                    epoch_batches = generate_epoch_minibatch_schedule(
                        num_samples=xa_sub.shape[0],
                        batch_size=s2_batch,
                        epochs=s2_epochs,
                        seed=stream_seed,
                        max_iterations_per_epoch=s2_iters,
                    )
                    batch_stream = None
                else:
                    epoch_batches = None
                    batch_stream = generate_minibatch_index_stream(
                        num_samples=xa_sub.shape[0],
                        batch_size=s2_batch,
                        total_iterations=total_s2_steps,
                        seed=stream_seed,
                    )
                for cond in ("lang_prior_transfer_on", "lang_prior_transfer_off"):
                    init_model = build_stage2_initial_estimator(
                        condition=cond,
                        seed=seed,
                        embed_dim=embed_dim,
                        num_prototypes=int(s2_cfg["num_prototypes"]),
                        language_prior_model=stage1_res.model,
                        transferred_kappa_img=transfer_res.kappa_img,
                        eps=float(s2_cfg.get("eps", 1e-6)),
                        kappa_trainable=False,
                    )
                    s2_res = train_stage2_image_adaptation(
                        initial_model=init_model,
                        x_a_subset=xa_sub,
                        x_b_subset=xb_sub,
                        relation_subset=rel_sub,
                        minibatch_stream=batch_stream,
                        lr=float(s2_cfg["lr"]),
                        epochs=s2_epochs,
                        iterations_per_epoch=s2_iters,
                        loss_margin=float(s2_cfg["loss_margin"]),
                        ema_decay=float(s2_cfg["ema_decay"]),
                        device=device,
                        epoch_batches=epoch_batches,
                    )
                    metrics = evaluate_estimator_hdr(
                        s2_res.eval_model,
                        valid_cache["x_a"],
                        valid_cache["x_b"],
                        valid_cache["relation"],
                        thresholds=thresholds,
                    )
                    frozen_kappa_records.append(
                        {
                            "condition": cond,
                            "seed": seed,
                            "image_budget": budget,
                            "num_comparisons": subset.num_comparisons,
                            "iteration_schedule": s2_schedule_mode,
                            "total_steps": s2_res.total_steps,
                            "initial_kappa": s2_res.initial_kappa,
                            "final_ema_kappa": s2_res.final_ema_kappa,
                            "metrics": metrics,
                        }
                    )
                    if seed == seeds[0]:
                        fk_name = f"frozen_kappa_{cond}_budget_{budget}_seed_{seed}.pt"
                        torch.save(copy.deepcopy(s2_res.eval_model).cpu().state_dict(), ckpt_dir / fk_name)
                        saved_stage2_ckpts.setdefault(f"frozen_kappa_{cond}", {})[int(budget)] = fk_name

    # 6. Statistical Aggregation, Failure Taxonomy, Plots & Reproducibility Artifacts
    print("[6/6] Computing paired statistics, failure taxonomy, tables, and plots ...")
    aggregated = aggregate_condition_budget_metrics(run_records, thresholds=thresholds, confidence=confidence)
    hypothesis_report = evaluate_concentration_transfer_hypothesis(
        run_records,
        hypothesis_image_budgets=hyp_budgets,
        primary_threshold=primary_tau,
        confidence=confidence,
    )
    frozen_kappa_hypothesis = (
        evaluate_concentration_transfer_hypothesis(
            frozen_kappa_records,
            hypothesis_image_budgets=hyp_budgets,
            primary_threshold=primary_tau,
            confidence=confidence,
        )
        if frozen_kappa_records
        else None
    )
    taxonomy_summary = summarize_suite_failure_taxonomy(
        per_run_taxonomies=per_run_taxonomies,
        aggregated_stats=aggregated,
        transfer_result=transfer_res,
        primary_threshold=primary_tau,
    )

    fig3_path = plot_fig3_sample_efficiency(
        aggregated_stats=aggregated,
        zero_shot_metrics=zs_metrics_trans,
        output_dir=output_dir,
        thresholds=thresholds,
        hypothesis_budgets=hyp_budgets,
    )
    proto_fig_path = plot_entropy_transfer_and_prototypes(
        stage1_model=stage1_res.model,
        fine_tuned_model=exemplar_finetuned_model,
        concepts=concepts_list,
        concept_embeds=lang_cache["concept_embeds"],
        unlabeled_patches=train_cache["unlabeled_patches"],
        transfer_result=transfer_res,
        output_dir=output_dir,
    )
    csv_table_path, md_table_path = export_summary_tables(
        aggregated_stats=aggregated,
        hypothesis_report=hypothesis_report,
        zero_shot_report=zero_shot_report,
        output_dir=output_dir,
    )

    # Save checkpoints and manifest for worked-example dense image inference (Proposal Sec. 9)
    torch.save(copy.deepcopy(stage1_res.model).cpu().state_dict(), ckpt_dir / "stage1_language_prior.pt")
    torch.save(copy.deepcopy(zs_unadjusted_model).cpu().state_dict(), ckpt_dir / "zero_shot_transfer_off.pt")
    torch.save(copy.deepcopy(zs_transferred_model).cpu().state_dict(), ckpt_dir / "zero_shot_transfer_on.pt")
    torch.save(
        {
            "concepts": concepts_list,
            "concept_embeds": lang_cache["concept_embeds"].cpu(),
        },
        ckpt_dir / "concept_bank.pt",
    )
    if exemplar_finetuned_model is not None:
        torch.save(exemplar_finetuned_model.state_dict(), ckpt_dir / "stage2_exemplar_finetuned.pt")

    ckpt_manifest = {
        "model_id": str(cfg["vlm"]["model_id"]),
        "apply_resireg_lite": bool(cfg["vlm"].get("apply_resireg_lite", False)),
        "num_prototypes": int(s2_cfg["num_prototypes"]),
        "embed_dim": embed_dim,
        "eps": float(s2_cfg.get("eps", 1e-6)),
        "exemplar_seed": int(seeds[0]),
        "kappa_text": kappa_text,
        "kappa_img": transfer_res.kappa_img,
        "hypothesis_image_budgets": hyp_budgets,
        "all_image_budgets": all_budgets,
        "zero_shot_checkpoints": {
            "transfer_off": "zero_shot_transfer_off.pt",
            "transfer_on": "zero_shot_transfer_on.pt",
        },
        "stage2_checkpoints": {
            cond_k: {str(b_k): fname for b_k, fname in sorted(b_map.items())}
            for cond_k, b_map in saved_stage2_ckpts.items()
        },
    }
    (ckpt_dir / "checkpoint_manifest.json").write_text(json.dumps(ckpt_manifest, indent=2) + "\n", encoding="utf-8")

    full_results = {
        "environment": _collect_environment_metadata(device),
        "config": cfg,
        "language_prior_config": lp_cfg,
        "stage1_summary": {
            "kmeans_mean_cosine": stage1_res.kmeans_result.mean_cosine,
            "kmeans_iterations": stage1_res.kmeans_result.iterations,
            "final_loss": stage1_res.epoch_losses[-1] if stage1_res.epoch_losses else None,
            "kappa_text": kappa_text,
            "model_summary": stage1_res.model.export_state_summary(),
        },
        "concentration_transfer": transfer_res.to_dict(),
        "zero_shot_report": zero_shot_report,
        "hypothesis_report_trainable_kappa": hypothesis_report,
        "hypothesis_report_frozen_kappa_diagnostic": frozen_kappa_hypothesis,
        "aggregated_stats": aggregated,
        "failure_taxonomy_summary": taxonomy_summary,
        "run_records": run_records,
        "total_elapsed_seconds": time.perf_counter() - suite_start,
        "artifacts": {
            "fig3_plot": str(fig3_path),
            "prototype_and_entropy_plot": str(proto_fig_path),
            "summary_csv": str(csv_table_path),
            "summary_markdown": str(md_table_path),
        },
    }

    (output_dir / "results_full.json").write_text(json.dumps(full_results, indent=2) + "\n", encoding="utf-8")
    (output_dir / "subset_manifests.json").write_text(json.dumps(subset_manifests, indent=2) + "\n", encoding="utf-8")
    (output_dir / "failure_taxonomy_runs.json").write_text(
        json.dumps(per_run_taxonomies, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"\n[DONE] Suite completed in {full_results['total_elapsed_seconds']:.1f}s.")
    print(f"       Tables:  {md_table_path}")
    print(f"       Figures: {fig3_path}, {proto_fig_path}")
    return full_results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CMP 728 Reproduction & Concentration-Transfer Ablation Runner"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/wayfast_ablation.yaml"),
        help="Path to experiment YAML config",
    )
    parser.add_argument("--seeds", type=int, default=None, help="Number of matched random seeds to run (e.g., 5)")
    parser.add_argument("--device", type=str, default="cuda", help="Torch device (cuda or cpu)")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Override directory containing VLM .pt caches")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override directory for results and plots")
    parser.add_argument(
        "--budgets",
        type=int,
        nargs="+",
        default=None,
        help="Optional override list of image budgets (e.g., --budgets 16 32 64)",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Optional override for epochs (for fast smoke tests)")
    parser.add_argument(
        "--iters-per-epoch",
        type=int,
        default=None,
        help="Optional override for iterations per epoch (for fast smoke tests)",
    )
    parser.add_argument(
        "--iteration-schedule",
        type=str,
        choices=["epoch_pass", "fixed_iters"],
        default=None,
        help="Stage 2 minibatch schedule: 'epoch_pass' (default, Fig. 3) or 'fixed_iters' (oversampled)",
    )
    args = parser.parse_args()

    run_pipeline(
        config_path=args.config,
        num_seeds_override=args.seeds,
        device_str=args.device,
        cache_dir_override=args.cache_dir,
        output_dir_override=args.output_dir,
        budgets_override=args.budgets,
        epochs_override=args.epochs,
        iters_override=args.iters_per_epoch,
        iteration_schedule_override=args.iteration_schedule,
    )


if __name__ == "__main__":
    main()
