"""Unit tests for spherical k-means, vMF prototype head, EMA tracker, and entropy bisection."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.models.entropy_transfer import transfer_concentration_by_entropy
from src.models.spherical_kmeans import fit_spherical_kmeans
from src.models.vmf_head import EMATracker, VMFPrototypeEstimator


def test_vmf_parameter_counts_and_kappa_roundtrip() -> None:
    model = VMFPrototypeEstimator(num_prototypes=16, embed_dim=512, init_kappa=10.0, seed=0)
    assert model.count_parameters(trainable_only=False) == 16 * 512 + 16 + 1  # 8,209 (~8.2k)

    model.set_prototypes_trainable(False)
    assert model.count_parameters(trainable_only=True) == 17  # Stage 1: 16 utilities + 1 kappa

    model.set_prototypes_trainable(True)
    assert model.count_parameters(trainable_only=True) == 8209

    for target_k in (0.05, 1.0, 12.5, 85.0, 750.0):
        model.set_kappa(target_k)
        assert abs(float(model.kappa.item()) - target_k) / target_k < 1e-5


def test_spherical_kmeans_and_ema() -> None:
    gen = torch.Generator().manual_seed(7)
    raw = F.normalize(torch.randn(73, 64, generator=gen), dim=-1)
    res = fit_spherical_kmeans(raw, num_clusters=16, num_restarts=8, max_iter=50, seed=7)
    assert res.centroids.shape == (16, 64)
    norms = torch.linalg.norm(res.centroids, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    assert res.mean_cosine > 0.35

    model = VMFPrototypeEstimator(num_prototypes=16, embed_dim=64, init_kappa=8.0, seed=1)
    ema = EMATracker(model, decay=0.9)
    with torch.no_grad():
        model.unconstrained_utilities.fill_(2.0)
    ema.update(model)
    # Shadow utilities moved 10% toward 2.0 from 0.0 => raw 0.2
    assert torch.allclose(ema.get_eval_model().unconstrained_utilities, torch.full((16,), 0.2), atol=1e-6)


def test_entropy_concentration_transfer_modality_gap() -> None:
    gen = torch.Generator().manual_seed(123)
    prototypes = F.normalize(torch.randn(16, 128, generator=gen), dim=-1)

    # Text concepts aligned strongly with prototypes (wide cosine spread)
    idx = torch.randint(0, 16, (73,), generator=gen)
    concepts = F.normalize(prototypes[idx] + 0.35 * F.normalize(torch.randn(73, 128, generator=gen), dim=-1), dim=-1)

    # Image patches have stronger modality noise / contracted cosines -> flatter responsibilities at kappa_text
    idx_img = torch.randint(0, 16, (2048,), generator=gen)
    patches = F.normalize(
        0.45 * prototypes[idx_img] + 0.89 * F.normalize(torch.randn(2048, 128, generator=gen), dim=-1),
        dim=-1,
    )

    res = transfer_concentration_by_entropy(
        prototypes=prototypes,
        concept_embeddings=concepts,
        unlabeled_patch_embeddings=patches,
        kappa_text=12.0,
        tol=1e-7,
    )
    assert res.converged
    assert res.entropy_residual < 1e-6
    # Because patch-prototype cosines are narrower than concept-prototype cosines, kappa_img > kappa_text
    assert res.kappa_img > res.kappa_text
    assert res.img_entropy_at_kappa_text > res.target_text_entropy
