"""End-to-end unit test for custom-photo worked-example dense traversability map generation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from run_reproduction import run_pipeline
from src.evaluation.worked_examples import (
    discover_input_images,
    evaluate_worked_examples,
)


def test_worked_examples_on_custom_photos(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    concepts_payload = json.loads((repo_root / "data/language_prior/concepts_73.json").read_text(encoding="utf-8"))
    comp_df = pd.read_csv(repo_root / "data/language_prior/comparisons_307.csv")

    d = 64
    gen = torch.Generator().manual_seed(77)
    true_axis = F.normalize(torch.randn(d, generator=gen), dim=0)

    concepts_list = [str(c["concept"]) for c in concepts_payload["concepts"]]
    tiers = torch.tensor([float(c["tier"]) / 4.0 for c in concepts_payload["concepts"]], dtype=torch.float32)
    concept_embeds = F.normalize(
        ((tiers - 0.5) * 1.5).unsqueeze(1) * true_axis.unsqueeze(0)
        + 0.55 * F.normalize(torch.randn(len(concepts_list), d, generator=gen), dim=-1),
        dim=-1,
    )

    cache_dir = tmp_path / "cache"
    out_dir = tmp_path / "outputs"
    cache_dir.mkdir(parents=True)

    torch.save(
        {
            "concepts": concepts_list,
            "concept_embeds": concept_embeds,
            "concept_a_idx": torch.tensor(comp_df["concept_a_id"].to_numpy(), dtype=torch.long),
            "concept_b_idx": torch.tensor(comp_df["concept_b_id"].to_numpy(), dtype=torch.long),
            "relation": torch.tensor(comp_df["relation"].to_numpy(), dtype=torch.long),
            "static_prompt": "tarmac",
            "static_prompt_embed": concept_embeds[concepts_list.index("tarmac")],
            "model_id": "synthetic_test",
            "apply_resireg_lite": False,
        },
        cache_dir / "language_prior_cache.pt",
    )

    def _split(n_rows: int, seed_offset: int, with_patches: bool) -> dict[str, object]:
        g = torch.Generator().manual_seed(seed_offset)
        n_c = 3 * n_rows
        ua = torch.rand(n_c, generator=g)
        ub = torch.rand(n_c, generator=g)
        rel = torch.zeros(n_c, dtype=torch.long)
        rel[(ub - ua) > 0.15] = 1
        rel[(ub - ua) < -0.15] = -1
        xa = F.normalize(0.35 * ((ua - 0.5) * 2.0).unsqueeze(1) * true_axis + 0.93 * F.normalize(torch.randn(n_c, d, generator=g), dim=-1), dim=-1)
        xb = F.normalize(0.35 * ((ub - 0.5) * 2.0).unsqueeze(1) * true_axis + 0.93 * F.normalize(torch.randn(n_c, d, generator=g), dim=-1), dim=-1)
        bundle: dict[str, object] = {
            "x_a": xa,
            "x_b": xb,
            "relation": rel,
            "row_idx": torch.tensor([r for r in range(n_rows) for _ in range(3)], dtype=torch.long),
            "row_to_comparison_indices": [[3 * r, 3 * r + 1, 3 * r + 2] for r in range(n_rows)],
            "num_rows": n_rows,
            "num_unique_images": 2 * n_rows,
        }
        if with_patches:
            bundle["unlabeled_patches"] = F.normalize(torch.randn(512, d, generator=g), dim=-1)
        return bundle

    torch.save(_split(20, 11, with_patches=True), cache_dir / "wayfast_train_cache.pt")
    torch.save(_split(12, 22, with_patches=False), cache_dir / "wayfast_valid_cache.pt")

    lp_cfg = yaml.safe_load((repo_root / "configs/language_prior.yaml").read_text(encoding="utf-8"))
    lp_cfg["vlm"]["embed_dim"] = d
    lp_cfg["vocabulary"]["concepts_path"] = str(repo_root / "data/language_prior/concepts_73.json")
    lp_cfg["vocabulary"]["comparisons_path"] = str(repo_root / "data/language_prior/comparisons_307.csv")
    lp_cfg["stage1_training"]["spherical_kmeans_restarts"] = 3
    lp_file = tmp_path / "lp.yaml"
    lp_file.write_text(yaml.safe_dump(lp_cfg), encoding="utf-8")

    wf_cfg = yaml.safe_load((repo_root / "configs/wayfast_ablation.yaml").read_text(encoding="utf-8"))
    wf_cfg["paths"]["language_prior_config"] = str(lp_file)
    wf_cfg["vlm"]["embed_dim"] = d
    wf_cfg["budgets"]["all_image_budgets"] = [16, 32]
    wf_cfg["budgets"]["hypothesis_image_budgets"] = [16, 32]
    wf_file = tmp_path / "wf.yaml"
    wf_file.write_text(yaml.safe_dump(wf_cfg), encoding="utf-8")

    run_pipeline(
        config_path=wf_file,
        num_seeds_override=1,
        device_str="cpu",
        cache_dir_override=cache_dir,
        output_dir_override=out_dir,
        epochs_override=2,
        iters_override=20,
    )

    # Create two synthetic user photos (landscape + portrait smartphone aspect ratios)
    photos_dir = tmp_path / "example_photos"
    photos_dir.mkdir()
    Image.fromarray(np.full((360, 640, 3), 120, dtype=np.uint8)).save(photos_dir / "campus_path.jpg")
    Image.fromarray(np.full((600, 420, 3), 180, dtype=np.uint8)).save(photos_dir / "park_grass.png")

    discovered = discover_input_images(photos_dir)
    assert len(discovered) == 2

    # Build structured [D, 32, 32] synthetic dense maps where bottom half is traversable (+true_axis) and top half is obstacle (-true_axis)
    dense_maps: list[torch.Tensor] = []
    for i in range(2):
        g_m = torch.Generator().manual_seed(500 + i)
        yy = torch.linspace(-1.0, 1.0, steps=32).view(1, 32, 1).expand(1, 32, 32)
        fmap = F.normalize(
            0.5 * yy * true_axis.view(d, 1, 1) + 0.85 * F.normalize(torch.randn(d, 32, 32, generator=g_m), dim=0),
            dim=0,
        )
        dense_maps.append(fmap)

    worked_dir = out_dir / "worked_examples"
    summary = evaluate_worked_examples(
        checkpoints_dir=out_dir / "checkpoints",
        image_paths=discovered,
        output_dir=worked_dir,
        image_budget=32,
        device="cpu",
        precomputed_dense_maps=dense_maps,
    )

    assert summary["num_photos"] == 2
    assert (worked_dir / "worked_example_expB_fewshot_budget32.png").exists()
    assert (worked_dir / "worked_example_expB_zeroshot_transfer.png").exists()
    assert (worked_dir / "worked_example_expA_init_budget32.png").exists()
    assert (worked_dir / "worked_examples_metrics.csv").exists()
    assert (worked_dir / "worked_examples_summary.md").exists()
    assert (worked_dir / "per_photo" / "campus_path_diagnostic.png").exists()
    assert (worked_dir / "per_photo" / "park_grass_diagnostic.png").exists()
