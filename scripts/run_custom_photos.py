#!/usr/bin/env python3
"""End-to-end training and evaluation pipeline for 15-25 custom self-annotated photos.

Usage example (Colab / Google Drive):
    python scripts/run_custom_photos.py \
        --images-dir "/content/drive/MyDrive/Robot Learning Project/example_photos" \
        --train-csv "/content/drive/MyDrive/Robot Learning Project/custom_annotations/train_labels.csv" \
        --valid-csv "/content/drive/MyDrive/Robot Learning Project/custom_annotations/valid_labels.csv" \
        --cache-dir "/content/drive/MyDrive/Robot Learning Project/custom_annotations/cache" \
        --output-dir "/content/drive/MyDrive/Robot Learning Project/custom_annotations/outputs" \
        --seeds 5 --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from run_reproduction import run_pipeline
from src.data.wrizz_parser import ParsedWRIZZSplit, load_wrizz_csv
from src.evaluation.worked_examples import evaluate_worked_examples
from src.vlm.cache_features import extract_and_save_all_caches


def _collect_unique_images(split: ParsedWRIZZSplit) -> set[str]:
    names: set[str] = set()
    for comp in split.comparisons:
        names.add(comp.image_a)
        names.add(comp.image_b)
    return names


def validate_custom_splits(
    images_dir: Path,
    train_csv: Path,
    valid_csv: Path,
) -> tuple[ParsedWRIZZSplit, ParsedWRIZZSplit, list[str], list[str]]:
    """Validate disjoint train/validation image splits, file existence, and label balance."""
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory does not exist: {images_dir}")
    if not train_csv.exists():
        raise FileNotFoundError(f"Train CSV does not exist: {train_csv}")
    if not valid_csv.exists():
        raise FileNotFoundError(f"Validation CSV does not exist: {valid_csv}")

    train_split = load_wrizz_csv(train_csv)
    valid_split = load_wrizz_csv(valid_csv)

    if train_split.num_comparisons == 0:
        raise ValueError(f"Train CSV {train_csv} contains 0 comparisons.")
    if valid_split.num_comparisons == 0:
        raise ValueError(f"Validation CSV {valid_csv} contains 0 comparisons.")

    train_imgs = _collect_unique_images(train_split)
    valid_imgs = _collect_unique_images(valid_split)

    overlap = sorted(train_imgs & valid_imgs)
    if overlap:
        raise ValueError(
            f"Train/validation image leakage detected! Overlapping image(s): {overlap}. "
            "Ensure every image appears exclusively in either train_labels.csv or valid_labels.csv."
        )

    missing_files = sorted(name for name in (train_imgs | valid_imgs) if not (images_dir / name).exists())
    if missing_files:
        raise FileNotFoundError(
            f"Referenced image file(s) missing from {images_dir}: {missing_files}"
        )

    all_ties_floor = 100.0 * valid_split.num_inequalities / valid_split.num_comparisons
    print("=== Custom Dataset Split Validation (Disjointness Verified) ===")
    print(f"  Train : {train_split.num_rows:2d} rows | {len(train_imgs):2d} imgs | "
          f"{train_split.num_comparisons:3d} comps ({train_split.num_inequalities} ineq, {train_split.num_equalities} eq)")
    print(f"  Valid : {valid_split.num_rows:2d} rows | {len(valid_imgs):2d} imgs | "
          f"{valid_split.num_comparisons:3d} comps ({valid_split.num_inequalities} ineq, {valid_split.num_equalities} eq)")
    print(f"  Validation all-ties HDR floor: {all_ties_floor:.2f}%")

    if valid_split.num_inequalities == 0:
        print("[WARN] Validation split has 0 inequality comparisons; HDR cannot distinguish flat models.")
    if valid_split.num_equalities == 0:
        print("[WARN] Validation split has 0 equality/tie comparisons; HDR_eq will be NaN.")

    return train_split, valid_split, sorted(train_imgs), sorted(valid_imgs)


def compute_auto_budgets(num_train_rows: int) -> list[int]:
    """Compute nested image budgets (powers of two + full train image count) from CSV row count."""
    if num_train_rows < 1:
        raise ValueError(f"num_train_rows must be >= 1, got {num_train_rows}")
    max_imgs = 2 * int(num_train_rows)
    start_floor = 4 if max_imgs >= 6 else 2
    budgets = [b for b in (2, 4, 8, 16, 32, 64) if start_floor <= b < max_imgs]
    budgets.append(max_imgs)
    return budgets


def _cache_needs_refresh(cache_dir: Path, train_csv: Path, valid_csv: Path, force: bool) -> bool:
    if force:
        return True
    lang_pt = cache_dir / "language_prior_cache.pt"
    train_pt = cache_dir / "wayfast_train_cache.pt"
    valid_pt = cache_dir / "wayfast_valid_cache.pt"
    if not (lang_pt.exists() and train_pt.exists() and valid_pt.exists()):
        return True
    if train_csv.stat().st_mtime > train_pt.stat().st_mtime:
        print("[INFO] train_labels.csv is newer than cached features; refreshing cache.")
        return True
    if valid_csv.stat().st_mtime > valid_pt.stat().st_mtime:
        print("[INFO] valid_labels.csv is newer than cached features; refreshing cache.")
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate, cache features, train, and evaluate vMF traversability on custom annotated photos."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/custom_photos.yaml"))
    parser.add_argument("--images-dir", type=Path, default=None)
    parser.add_argument("--train-csv", type=Path, default=None)
    parser.add_argument("--valid-csv", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--budgets", type=int, nargs="+", default=None)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--refresh-cache", action="store_true", help="Force re-extraction of ReSiReg Mini features")
    parser.add_argument(
        "--skip-worked-examples",
        action="store_true",
        help="Skip rendering dense traversability maps on held-out validation photos",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    lp_cfg_path = Path(cfg["paths"]["language_prior_config"])
    lp_cfg = yaml.safe_load(lp_cfg_path.read_text(encoding="utf-8"))

    images_dir = (args.images_dir or Path(cfg["paths"]["wayfast_rgb_dir"])).expanduser()
    train_csv = (args.train_csv or Path(cfg["paths"]["train_csv"])).expanduser()
    valid_csv = (args.valid_csv or Path(cfg["paths"]["valid_csv"])).expanduser()
    cache_dir = (args.cache_dir or Path(cfg["paths"]["cache_dir"])).expanduser()
    output_dir = (args.output_dir or Path(cfg["paths"]["output_dir"])).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_split, _, _, valid_imgs = validate_custom_splits(
        images_dir=images_dir,
        train_csv=train_csv,
        valid_csv=valid_csv,
    )

    budgets = [int(b) for b in args.budgets] if args.budgets else compute_auto_budgets(train_split.num_rows)
    print(f"  Using image budgets: {budgets} | seeds: {args.seeds} | device: {args.device}")

    if _cache_needs_refresh(cache_dir, train_csv, valid_csv, force=args.refresh_cache):
        print(f"[INFO] Extracting frozen ReSiReg Mini features into {cache_dir} ...")
        manifest = extract_and_save_all_caches(
            wayfast_rgb_dir=images_dir,
            train_csv_path=train_csv,
            valid_csv_path=valid_csv,
            concepts_json_path=Path(lp_cfg["vocabulary"]["concepts_path"]),
            comparisons_csv_path=Path(lp_cfg["vocabulary"]["comparisons_path"]),
            cache_dir=cache_dir,
            model_id=str(cfg["vlm"]["model_id"]),
            apply_resireg_lite=bool(cfg["vlm"].get("apply_resireg_lite", False)),
            static_baseline_prompt=str(lp_cfg["vocabulary"].get("static_baseline_prompt", "tarmac")),
            image_batch_size=int(cfg["vlm"].get("image_batch_size", 8)),
            patches_per_image=int(cfg["vlm"].get("unlabeled_patch_sample_per_image", 256)),
            max_unlabeled_patches=int(cfg["vlm"].get("max_unlabeled_patches", 16384)),
            device=args.device,
        )
        print("Cache manifest:")
        print(json.dumps(manifest, indent=2))
    else:
        print(f"[INFO] Reusing existing fresh feature cache in {cache_dir}.")

    resolved_cfg = dict(cfg)
    resolved_cfg["paths"] = dict(cfg["paths"])
    resolved_cfg["paths"]["wayfast_rgb_dir"] = str(images_dir)
    resolved_cfg["paths"]["train_csv"] = str(train_csv)
    resolved_cfg["paths"]["valid_csv"] = str(valid_csv)
    resolved_cfg["paths"]["cache_dir"] = str(cache_dir)
    resolved_cfg["paths"]["output_dir"] = str(output_dir)
    resolved_cfg["budgets"] = {
        "all_image_budgets": budgets,
        "hypothesis_image_budgets": budgets,
    }

    resolved_cfg_path = output_dir / "resolved_custom_config.yaml"
    resolved_cfg_path.write_text(yaml.safe_dump(resolved_cfg, sort_keys=False), encoding="utf-8")

    run_pipeline(
        config_path=resolved_cfg_path,
        num_seeds_override=args.seeds,
        device_str=args.device,
        cache_dir_override=cache_dir,
        output_dir_override=output_dir,
        budgets_override=budgets,
    )

    if not args.skip_worked_examples:
        print(f"[INFO] Rendering dense traversability maps on {len(valid_imgs)} held-out validation photos ...")
        valid_paths = [images_dir / name for name in valid_imgs]
        we_out = output_dir / "worked_examples"
        evaluate_worked_examples(
            checkpoints_dir=output_dir / "checkpoints",
            image_paths=valid_paths,
            output_dir=we_out,
            image_budget=max(budgets),
            device=args.device,
        )
        print(f"[INFO] Worked examples saved to {we_out}")

    print(f"[DONE] Custom-photo pipeline complete. Results: {output_dir / 'ablation_tables.md'}")


if __name__ == "__main__":
    main()
