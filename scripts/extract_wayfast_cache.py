#!/usr/bin/env python3
"""Standalone CLI to run one-time frozen ReSiReg Mini feature extraction and caching."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.vlm.cache_features import extract_and_save_all_caches


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract and cache frozen ReSiReg Mini features for WayFAST.")
    parser.add_argument("--config", type=Path, default=Path("configs/wayfast_ablation.yaml"))
    parser.add_argument("--cache-dir", type=Path, default=None, help="Override cache output directory")
    parser.add_argument("--wayfast-rgb-dir", type=Path, default=None, help="Override WayFAST RGB folder")
    parser.add_argument("--train-csv", type=Path, default=None, help="Override train_labels.csv path")
    parser.add_argument("--valid-csv", type=Path, default=None, help="Override valid_labels.csv path")
    parser.add_argument("--batch-size", type=int, default=None, help="Override image batch size")
    parser.add_argument("--device", type=str, default="cuda", help="Device for VLM extraction (cuda or cpu)")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    lp_cfg_path = Path(cfg["paths"]["language_prior_config"])
    lp_cfg = yaml.safe_load(lp_cfg_path.read_text(encoding="utf-8"))

    manifest = extract_and_save_all_caches(
        wayfast_rgb_dir=args.wayfast_rgb_dir or Path(cfg["paths"]["wayfast_rgb_dir"]),
        train_csv_path=args.train_csv or Path(cfg["paths"]["train_csv"]),
        valid_csv_path=args.valid_csv or Path(cfg["paths"]["valid_csv"]),
        concepts_json_path=Path(lp_cfg["vocabulary"]["concepts_path"]),
        comparisons_csv_path=Path(lp_cfg["vocabulary"]["comparisons_path"]),
        cache_dir=args.cache_dir or Path(cfg["paths"]["cache_dir"]),
        model_id=str(cfg["vlm"]["model_id"]),
        apply_resireg_lite=bool(cfg["vlm"].get("apply_resireg_lite", False)),
        static_baseline_prompt=str(lp_cfg["vocabulary"].get("static_baseline_prompt", "tarmac")),
        image_batch_size=int(args.batch_size or cfg["vlm"].get("image_batch_size", 32)),
        patches_per_image=int(cfg["vlm"].get("unlabeled_patch_sample_per_image", 8)),
        max_unlabeled_patches=int(cfg["vlm"].get("max_unlabeled_patches", 65536)),
        device=args.device,
    )
    print("Feature extraction finished. Manifest:")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
