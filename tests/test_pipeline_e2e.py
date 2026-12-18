"""End-to-end synthetic smoke test of `run_reproduction.py` verifying full artifact generation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from run_reproduction import run_pipeline


def test_end_to_end_reproduction_pipeline(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    concepts_payload = json.loads((repo_root / "data/language_prior/concepts_73.json").read_text(encoding="utf-8"))
    comp_df = pd.read_csv(repo_root / "data/language_prior/comparisons_307.csv")

    d = 64
    gen = torch.Generator().manual_seed(99)
    true_axis = F.normalize(torch.randn(d, generator=gen), dim=0)

    # Embed 73 concepts with tier-correlated projection along `true_axis`
    concepts_list = [str(c["concept"]) for c in concepts_payload["concepts"]]
    tiers = torch.tensor([float(c["tier"]) / 4.0 for c in concepts_payload["concepts"]], dtype=torch.float32)
    centered = (tiers - 0.5) * 1.6  # [-0.8, +0.8]
    noise_t = F.normalize(torch.randn(len(concepts_list), d, generator=gen), dim=-1)
    concept_embeds = F.normalize(centered.unsqueeze(1) * true_axis.unsqueeze(0) + 0.55 * noise_t, dim=-1)

    cache_dir = tmp_path / "cache"
    out_dir = tmp_path / "outputs"
    cache_dir.mkdir(parents=True)

    tarmac_idx = concepts_list.index("tarmac")
    torch.save(
        {
            "concepts": concepts_list,
            "concept_embeds": concept_embeds,
            "concept_a_idx": torch.tensor(comp_df["concept_a_id"].to_numpy(), dtype=torch.long),
            "concept_b_idx": torch.tensor(comp_df["concept_b_id"].to_numpy(), dtype=torch.long),
            "relation": torch.tensor(comp_df["relation"].to_numpy(), dtype=torch.long),
            "static_prompt": "tarmac",
            "static_prompt_embed": concept_embeds[tarmac_idx],
            "model_id": "synthetic_test",
            "apply_resireg_lite": False,
        },
        cache_dir / "language_prior_cache.pt",
    )

    def _make_split(n_rows: int, seed_offset: int, with_patches: bool) -> dict[str, object]:
        g = torch.Generator().manual_seed(seed_offset)
        n_comp = 3 * n_rows
        u_a = torch.rand(n_comp, generator=g)
        u_b = torch.rand(n_comp, generator=g)
        # Make ~40% ties so both eq and neq metrics are exercised
        tie_mask = torch.rand(n_comp, generator=g) < 0.4
        u_b = torch.where(tie_mask, u_a + 0.02 * (torch.rand(n_comp, generator=g) - 0.5), u_b)
        rel = torch.zeros(n_comp, dtype=torch.long)
        rel[(u_b - u_a) > 0.12] = 1
        rel[(u_b - u_a) < -0.12] = -1
        rel[tie_mask] = 0

        # Contracted cosine scale in image modality (simulates VLM modality gap!)
        xa = F.normalize(0.35 * ((u_a - 0.5) * 2.0).unsqueeze(1) * true_axis + 0.93 * F.normalize(torch.randn(n_comp, d, generator=g), dim=-1), dim=-1)
        xb = F.normalize(0.35 * ((u_b - 0.5) * 2.0).unsqueeze(1) * true_axis + 0.93 * F.normalize(torch.randn(n_comp, d, generator=g), dim=-1), dim=-1)

        row_to_comp = [[3 * r, 3 * r + 1, 3 * r + 2] for r in range(n_rows)]
        row_idx = torch.tensor([r for r in range(n_rows) for _ in range(3)], dtype=torch.long)
        bundle: dict[str, object] = {
            "x_a": xa,
            "x_b": xb,
            "relation": rel,
            "row_idx": row_idx,
            "row_to_comparison_indices": row_to_comp,
            "num_rows": n_rows,
            "num_unique_images": 2 * n_rows,
        }
        if with_patches:
            u_p = torch.rand(1024, generator=g)
            patches = F.normalize(
                0.35 * ((u_p - 0.5) * 2.0).unsqueeze(1) * true_axis
                + 0.93 * F.normalize(torch.randn(1024, d, generator=g), dim=-1),
                dim=-1,
            )
            bundle["unlabeled_patches"] = patches
        return bundle

    torch.save(_make_split(40, 201, with_patches=True), cache_dir / "wayfast_train_cache.pt")
    torch.save(_make_split(30, 302, with_patches=False), cache_dir / "wayfast_valid_cache.pt")

    # Write temporary test configs pointing to repo language_prior files and d=64
    lp_cfg = yaml.safe_load((repo_root / "configs/language_prior.yaml").read_text(encoding="utf-8"))
    lp_cfg["vlm"]["embed_dim"] = d
    lp_cfg["vocabulary"]["concepts_path"] = str(repo_root / "data/language_prior/concepts_73.json")
    lp_cfg["vocabulary"]["comparisons_path"] = str(repo_root / "data/language_prior/comparisons_307.csv")
    lp_cfg["stage1_training"]["spherical_kmeans_restarts"] = 4
    lp_cfg_file = tmp_path / "lp.yaml"
    lp_cfg_file.write_text(yaml.safe_dump(lp_cfg), encoding="utf-8")

    wf_cfg = yaml.safe_load((repo_root / "configs/wayfast_ablation.yaml").read_text(encoding="utf-8"))
    wf_cfg["paths"]["language_prior_config"] = str(lp_cfg_file)
    wf_cfg["vlm"]["embed_dim"] = d
    wf_cfg["budgets"]["all_image_budgets"] = [16, 32, 64]
    wf_cfg["budgets"]["hypothesis_image_budgets"] = [16, 32, 64]
    wf_cfg_file = tmp_path / "wf.yaml"
    wf_cfg_file.write_text(yaml.safe_dump(wf_cfg), encoding="utf-8")

    results = run_pipeline(
        config_path=wf_cfg_file,
        num_seeds_override=2,
        device_str="cpu",
        cache_dir_override=cache_dir,
        output_dir_override=out_dir,
        epochs_override=3,
        iters_override=40,
    )

    assert results["concentration_transfer"]["converged"] is True
    assert results["concentration_transfer"]["kappa_img"] > results["concentration_transfer"]["kappa_text"]
    assert (out_dir / "results_full.json").exists()
    assert (out_dir / "ablation_summary.csv").exists()
    assert (out_dir / "ablation_tables.md").exists()
    assert (out_dir / "fig3_sample_efficiency.png").exists()
    assert (out_dir / "fig3_sample_efficiency.pdf").exists()
    assert (out_dir / "fig_concentration_transfer_and_prototypes.png").exists()
