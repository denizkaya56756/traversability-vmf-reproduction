#!/usr/bin/env python3
"""CLI for generating dense traversability worked-example figures on custom photos.

Usage examples:
1. Evaluate your own photos placed in `data/example_photos/`:
    python scripts/evaluate_worked_examples.py \
        --checkpoints-dir outputs/wayfast_ablation/checkpoints \
        --images-dir data/example_photos \
        --output-dir outputs/wayfast_ablation/worked_examples \
        --budget 32 \
        --device cuda

2. Preview on 3 held-out WayFAST validation frames if you haven't uploaded custom photos yet:
    python scripts/evaluate_worked_examples.py \
        --checkpoints-dir outputs/wayfast_ablation/checkpoints \
        --fallback-wayfast-rgb data/wayfast/rgb \
        --fallback-wayfast-csv data/wayfast/valid_labels.csv \
        --fallback-count 3 \
        --budget 32 \
        --device cuda
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.worked_examples import (
    discover_input_images,
    evaluate_worked_examples,
)


def _pick_wayfast_validation_samples(rgb_dir: Path, valid_csv: Path, count: int, seed: int = 42) -> list[Path]:
    df = pd.read_csv(valid_csv)
    names = sorted(set(df["imageA_name"].astype(str)).union(set(df["imageB_name"].astype(str))))
    existing = [rgb_dir / n for n in names if (rgb_dir / n).exists()]
    if not existing:
        raise FileNotFoundError(f"No matching WayFAST validation images found in {rgb_dir}")
    rng = random.Random(seed)
    chosen = rng.sample(existing, k=min(count, len(existing)))
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate dense traversability maps on custom example photos across both conditions."
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=Path("outputs/wayfast_ablation/checkpoints"),
        help="Directory containing saved checkpoints and checkpoint_manifest.json",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("data/example_photos"),
        help="Folder containing your custom photos (.jpg, .png, .webp, .tif)",
    )
    parser.add_argument(
        "--images",
        type=Path,
        nargs="*",
        default=None,
        help="Optional explicit list of image file paths",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/wayfast_ablation/worked_examples"),
        help="Output directory for side-by-side figures and summary tables",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=32,
        help="Few-shot image budget to visualize (e.g., 16, 32, 64 -> 24, 48, 96 comparisons, or 13248 full)",
    )
    parser.add_argument(
        "--frozen-kappa",
        action="store_true",
        help="Use diagnostic Stage 2 checkpoints where kappa was held frozen during fine-tuning",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Torch device (cuda or cpu)")
    parser.add_argument("--max-side", type=int, default=1280, help="Max image dimension for display/upsampling")
    parser.add_argument(
        "--fallback-wayfast-rgb",
        type=Path,
        default=None,
        help="Optional WayFAST rgb/ directory to sample fallback images if --images-dir is empty",
    )
    parser.add_argument(
        "--fallback-wayfast-csv",
        type=Path,
        default=None,
        help="Optional valid_labels.csv path for fallback WayFAST validation samples",
    )
    parser.add_argument("--fallback-count", type=int, default=3, help="Number of fallback WayFAST samples")
    args = parser.parse_args()

    image_paths = discover_input_images(args.images_dir, args.images)
    if not image_paths and args.fallback_wayfast_rgb and args.fallback_wayfast_csv:
        if args.fallback_wayfast_rgb.exists() and args.fallback_wayfast_csv.exists():
            print(
                f"[INFO] No custom photos found in {args.images_dir}; sampling "
                f"{args.fallback_count} held-out WayFAST validation frames."
            )
            image_paths = _pick_wayfast_validation_samples(
                args.fallback_wayfast_rgb,
                args.fallback_wayfast_csv,
                count=args.fallback_count,
            )

    if not image_paths:
        raise SystemExit(
            f"No photos found in '{args.images_dir}'. Place your example photos (.jpg/.png) there "
            "or pass `--images photo1.jpg photo2.jpg`."
        )

    summary = evaluate_worked_examples(
        checkpoints_dir=args.checkpoints_dir,
        image_paths=image_paths,
        output_dir=args.output_dir,
        image_budget=args.budget,
        use_frozen_kappa_checkpoints=args.frozen_kappa,
        device=args.device,
        max_image_side=args.max_side,
    )
    print("Worked-example evaluation complete:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
