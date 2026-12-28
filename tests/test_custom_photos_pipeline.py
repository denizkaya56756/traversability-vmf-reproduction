"""Tests for the custom self-annotated photo pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from run_reproduction import run_pipeline
from scripts.run_custom_photos import compute_auto_budgets, validate_custom_splits
from src.data.wrizz_parser import load_wrizz_csv
from src.vlm.cache_features import extract_split_point_and_patch_features


class _DummyDenseOut:
    def __init__(self, dense_embeds: torch.Tensor) -> None:
        self.dense_embeds = dense_embeds
        self.dense_embeds_resireg_lite = dense_embeds


class _DummyVLM:
    def __init__(self, embed_dim: int = 16) -> None:
        self.config = type("Cfg", (), {"image_embed_dim": embed_dim})()
        self.embed_dim = embed_dim

    def __call__(self, pixel_values: torch.Tensor, apply_resireg_lite: bool = False) -> _DummyDenseOut:
        bsz = pixel_values.shape[0]
        dense = torch.ones((bsz, self.embed_dim, 4, 4), dtype=torch.float32)
        return _DummyDenseOut(dense)


class _DummyImageProcessor:
    def __call__(self, images: list[Image.Image], return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        # Record actual image shapes so we confirm EXIF transpose happened (height, width)
        self.last_sizes = [(im.height, im.width) for im in images]
        return {"pixel_values": torch.zeros((len(images), 3, 16, 16), dtype=torch.float32)}


def _save_rgb(path: Path, width: int, height: int, exif_orientation: int | None = None) -> None:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :, 0] = 120
    im = Image.fromarray(arr)
    if exif_orientation is not None:
        exif = im.getexif()
        exif[274] = exif_orientation  # Orientation tag
        im.save(path, exif=exif.tobytes())
    else:
        im.save(path)


def test_validate_custom_splits_rejects_overlap_and_handles_exif(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()

    # Save p1 as landscape on disk with EXIF Orientation=6 (90° CW -> portrait 40x60 after transpose)
    _save_rgb(img_dir / "p1.jpg", width=60, height=40, exif_orientation=6)
    _save_rgb(img_dir / "p2.jpg", width=40, height=60)
    _save_rgb(img_dir / "p3.jpg", width=40, height=60)

    train_csv = tmp_path / "train_labels.csv"
    valid_csv = tmp_path / "valid_labels.csv"

    # Overlapping split must raise ValueError
    train_csv.write_text(
        "imageA_name,imageB_name,width,height,labels\n"
        'p1.jpg,p2.jpg,40,60,"[0,10,10,1,20,30,-1]"\n',
        encoding="utf-8",
    )
    valid_csv.write_text(
        "imageA_name,imageB_name,width,height,labels\n"
        'p2.jpg,p3.jpg,40,60,"[0,5,5,1,15,25,0]"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="leakage"):
        validate_custom_splits(img_dir, train_csv, valid_csv)

    # Disjoint split passes (p3 self-pair valid row)
    valid_csv.write_text(
        "imageA_name,imageB_name,width,height,labels\n"
        'p3.jpg,p3.jpg,40,60,"[0,5,5,0,15,25,1];[0,10,20,0,20,20,0]"\n',
        encoding="utf-8",
    )
    tr_split, va_split, tr_imgs, va_imgs = validate_custom_splits(img_dir, train_csv, valid_csv)
    assert tr_split.num_rows == 1 and va_split.num_rows == 1
    assert tr_imgs == ["p1.jpg", "p2.jpg"]
    assert va_imgs == ["p3.jpg"]

    # Confirm cache_features applies ImageOps.exif_transpose (p1 becomes height=60, width=40)
    proc = _DummyImageProcessor()
    vlm = _DummyVLM(embed_dim=16)
    parsed = load_wrizz_csv(train_csv)
    bundle = extract_split_point_and_patch_features(
        split=parsed,
        rgb_dir=img_dir,
        model=vlm,
        image_processor=proc,
        device="cpu",
        sample_unlabeled_patches=True,
        patches_per_image=4,
        max_unlabeled_patches=32,
    )
    assert proc.last_sizes == [(60, 40), (60, 40)]
    assert bundle["x_a"].shape == (1, 16)
    assert bundle["unlabeled_patches"].shape == (8, 16)


def test_compute_auto_budgets() -> None:
    assert compute_auto_budgets(7) == [4, 8, 14]
    assert compute_auto_budgets(6) == [4, 8, 12]
    assert compute_auto_budgets(8) == [4, 8, 16]
    assert compute_auto_budgets(2) == [2, 4]
    assert compute_auto_budgets(1) == [2]
    with pytest.raises(ValueError):
        compute_auto_budgets(0)


def test_end_to_end_custom_photos_pipeline(tmp_path: Path) -> None:
    rng = torch.Generator().manual_seed(7)
    dim = 16

    # Language prior cache (24 concepts, 30 comparisons)
    n_concepts = 24
    concept_embeds = F.normalize(torch.randn((n_concepts, dim), generator=rng), dim=-1)
    concepts = [f"concept_{i}" for i in range(n_concepts)]
    ca = torch.arange(30) % n_concepts
    cb = (torch.arange(30) + 5) % n_concepts
    crel = torch.tensor([-1 if i % 3 == 0 else (1 if i % 3 == 1 else 0) for i in range(30)], dtype=torch.long)

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    torch.save(
        {
            "concepts": concepts,
            "concept_embeds": concept_embeds,
            "concept_a_idx": ca,
            "concept_b_idx": cb,
            "relation": crel,
            "static_prompt": "tarmac",
            "static_prompt_embed": concept_embeds[0],
            "model_id": "dummy",
            "apply_resireg_lite": False,
        },
        cache_dir / "language_prior_cache.pt",
    )

    # 14 train images = 7 rows x 4 comparisons = 28 comparisons
    n_train_rows = 7
    comps_per_row = 4
    n_tr_comp = n_train_rows * comps_per_row
    row_to_comp_tr = [list(range(r * comps_per_row, (r + 1) * comps_per_row)) for r in range(n_train_rows)]
    torch.save(
        {
            "x_a": F.normalize(torch.randn((n_tr_comp, dim), generator=rng), dim=-1),
            "x_b": F.normalize(torch.randn((n_tr_comp, dim), generator=rng), dim=-1),
            "relation": torch.tensor([-1 if i % 3 == 0 else (1 if i % 3 == 1 else 0) for i in range(n_tr_comp)]),
            "row_idx": torch.tensor([r for r in range(n_train_rows) for _ in range(comps_per_row)]),
            "row_to_comparison_indices": row_to_comp_tr,
            "num_rows": n_train_rows,
            "num_unique_images": 14,
            "unlabeled_patches": F.normalize(torch.randn((256, dim), generator=rng), dim=-1),
        },
        cache_dir / "wayfast_train_cache.pt",
    )

    # 5 valid images = 3 rows (2 pairs + 1 single self-pair) -> 12 comparisons
    n_va_comp = 12
    torch.save(
        {
            "x_a": F.normalize(torch.randn((n_va_comp, dim), generator=rng), dim=-1),
            "x_b": F.normalize(torch.randn((n_va_comp, dim), generator=rng), dim=-1),
            "relation": torch.tensor([-1 if i % 3 == 0 else (1 if i % 3 == 1 else 0) for i in range(n_va_comp)]),
            "row_idx": torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]),
            "row_to_comparison_indices": [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]],
            "num_rows": 3,
            "num_unique_images": 5,
        },
        cache_dir / "wayfast_valid_cache.pt",
    )

    lp_cfg_path = tmp_path / "lp.yaml"
    lp_cfg_path.write_text(
        yaml.safe_dump(
            {
                "vlm": {"model_id": "dummy", "apply_resireg_lite": False, "embed_dim": dim, "dtype": "float32"},
                "vocabulary": {
                    "concepts_path": "unused",
                    "comparisons_path": "unused",
                    "static_baseline_prompt": "tarmac",
                },
                "stage1_training": {
                    "num_prototypes": 4,
                    "spherical_kmeans_restarts": 4,
                    "spherical_kmeans_max_iter": 20,
                    "spherical_kmeans_seed": 42,
                    "freeze_prototypes": True,
                    "optimizer": "adam",
                    "lr": 0.01,
                    "batch_size": 16,
                    "epochs": 2,
                    "iterations_per_epoch": 5,
                    "loss_margin": 0.5,
                    "init_kappa": 10.0,
                    "eps": 1e-6,
                    "seed": 42,
                },
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    cfg_path = tmp_path / "custom.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "experiment_name": "test_custom",
                "paths": {
                    "language_prior_config": str(lp_cfg_path),
                    "wayfast_rgb_dir": str(tmp_path / "rgb"),
                    "train_csv": str(tmp_path / "train.csv"),
                    "valid_csv": str(tmp_path / "valid.csv"),
                    "cache_dir": str(cache_dir),
                    "output_dir": str(out_dir),
                },
                "vlm": {
                    "model_id": "dummy",
                    "apply_resireg_lite": False,
                    "embed_dim": dim,
                    "image_batch_size": 4,
                    "unlabeled_patch_sample_per_image": 16,
                    "max_unlabeled_patches": 256,
                },
                "concentration_transfer": {"min_kappa": 1e-4, "max_kappa": 1e4, "tol": 1e-6, "max_iter": 80},
                "budgets": {"all_image_budgets": [4, 8, 14], "hypothesis_image_budgets": [4, 8, 14]},
                "seeds": [0, 1],
                "stage2_training": {
                    "num_prototypes": 4,
                    "optimizer": "adam",
                    "lr": 0.01,
                    "batch_size": 64,
                    "epochs": 3,
                    "iteration_schedule": "epoch_pass",
                    "iterations_per_epoch": 2000,
                    "loss_margin": 0.5,
                    "ema_decay": 0.99,
                    "random_init_kappa": 10.0,
                    "eps": 1e-6,
                },
                "conditions": ["lang_prior_transfer_on", "lang_prior_transfer_off", "random_init"],
                "diagnostics": {"evaluate_zero_shot_transfer_effect": True, "run_frozen_kappa_subablation": True},
                "evaluation": {"primary_threshold": 0.25, "thresholds": [0.1, 0.25, 0.5], "confidence_level": 0.95},
            }
        ),
        encoding="utf-8",
    )

    run_pipeline(config_path=cfg_path, num_seeds_override=2, device_str="cpu")
    assert (out_dir / "ablation_tables.md").exists()
    results_file = out_dir / "results_full.json"
    assert results_file.exists()
    payload = json.loads(results_file.read_text(encoding="utf-8"))
    assert len(payload["run_records"]) == 2 * 3 * 3  # 2 seeds x 3 budgets x 3 conditions
    assert payload["concentration_transfer"]["converged"] is True
