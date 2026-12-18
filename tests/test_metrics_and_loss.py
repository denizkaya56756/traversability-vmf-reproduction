"""Unit tests verifying exact parity with W-RIZZ loss, HDR metric, CSV parser, and nested subsets."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from src.data.subsets import build_nested_subset
from src.data.wrizz_parser import load_wrizz_csv
from src.evaluation.metrics import compute_hdr_at_threshold
from src.training.losses import LRIZZPreferenceLoss


def _reference_wrizz_loss(pa: torch.Tensor, pb: torch.Tensor, rel: torch.Tensor, l: float = 0.5) -> torch.Tensor:
    """Direct transcription of `LRIZZLoss.forward` from `andreschreiber/W-RIZZ/losses.py`."""
    diff = pb - pa
    loss_ineq = (torch.square(F.relu(l - diff * rel)) * (rel != 0)).sum()
    loss_eq = (torch.square(diff) * (rel == 0)).sum()
    num_ineq = (rel != 0).sum()
    norm_ineq = 1.0 / num_ineq if num_ineq > 0 else 0.0
    num_eq = (rel == 0).sum()
    norm_eq = 1.0 / num_eq if num_eq > 0 else 0.0
    return norm_ineq * loss_ineq + norm_eq * loss_eq


def _reference_wrizz_hdr(pa: torch.Tensor, pb: torch.Tensor, rel: torch.Tensor, tau: float, mode: str | None = None) -> float:
    """Direct transcription of `SparseDisagreementScore.forward` from `andreschreiber/W-RIZZ/metrics.py`."""
    diff = pb - pa
    po = torch.zeros_like(rel)
    po[diff > tau] = 1
    po[diff < -tau] = -1
    mask = torch.ones_like(rel)
    if mode == "eq":
        mask[rel != 0] = 0
    elif mode == "neq":
        mask[rel == 0] = 0
    err = ((po != rel) * mask).sum().item()
    tot = mask.sum().item()
    return float(err / tot)


def test_lrizz_loss_matches_reference() -> None:
    torch.manual_seed(0)
    sa = torch.rand(128, dtype=torch.float32)
    sb = torch.rand(128, dtype=torch.float32)
    rel = torch.randint(-1, 2, (128,), dtype=torch.long)

    ours = LRIZZPreferenceLoss(margin=0.5)(sa, sb, rel)
    ref = _reference_wrizz_loss(sa, sb, rel, l=0.5)
    assert torch.allclose(ours, ref, atol=1e-6)

    # Edge cases: inequality-only batch and tie-only batch
    rel_ineq = torch.ones(16, dtype=torch.long)
    assert torch.allclose(
        LRIZZPreferenceLoss(margin=0.5)(sa[:16], sb[:16], rel_ineq),
        _reference_wrizz_loss(sa[:16], sb[:16], rel_ineq, l=0.5),
        atol=1e-6,
    )
    rel_eq = torch.zeros(16, dtype=torch.long)
    assert torch.allclose(
        LRIZZPreferenceLoss(margin=0.5)(sa[:16], sb[:16], rel_eq),
        _reference_wrizz_loss(sa[:16], sb[:16], rel_eq, l=0.5),
        atol=1e-6,
    )


def test_hdr_matches_reference_including_boundary_ties() -> None:
    # Include exact boundary differences (+0.25 and -0.25) to verify strict > / < parity
    sa = torch.tensor([0.20, 0.50, 0.10, 0.80, 0.40, 0.40], dtype=torch.float32)
    sb = torch.tensor([0.45, 0.25, 0.60, 0.20, 0.45, 0.90], dtype=torch.float32)
    rel = torch.tensor([0, 0, 1, -1, 1, 0], dtype=torch.long)

    for tau in (0.1, 0.25, 0.5):
        res = compute_hdr_at_threshold(sa, sb, rel, threshold=tau)
        assert abs(res["hdr"] - _reference_wrizz_hdr(sa, sb, rel, tau, mode=None)) < 1e-7
        assert abs(res["hdr_eq"] - _reference_wrizz_hdr(sa, sb, rel, tau, mode="eq")) < 1e-7
        assert abs(res["hdr_neq"] - _reference_wrizz_hdr(sa, sb, rel, tau, mode="neq")) < 1e-7


def test_wrizz_csv_parser_and_strict_nested_subsets(tmp_path: Path) -> None:
    csv_file = tmp_path / "sample_labels.csv"
    lines = ["imageA_name,imageB_name,width,height,labels"]
    for idx in range(40):
        lines.append(
            f"imgA_{idx}.tif,imgB_{idx}.tif,424,240,"
            f"\"[0,40,146,1,300,215,0];[0,305,206,0,165,13,-1];[1,345,39,1,416,66,1]\""
        )
    csv_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    split = load_wrizz_csv(csv_file)
    assert split.num_rows == 40
    assert split.num_unique_images == 80
    assert split.num_comparisons == 120
    assert split.num_equalities == 40
    assert split.num_inequalities == 80

    budgets = [4, 8, 16, 32, 64]
    prev_rows: set[int] = set()
    prev_comps: set[int] = set()
    for b in budgets:
        sub = build_nested_subset(split.row_to_comparison_indices, image_budget=b, seed=3)
        assert sub.effective_image_count == b
        assert sub.num_comparisons == (3 * b) // 2
        cur_rows = set(sub.selected_row_indices)
        cur_comps = set(sub.selected_comparison_indices)
        assert prev_rows.issubset(cur_rows)
        assert prev_comps.issubset(cur_comps)
        prev_rows, prev_comps = cur_rows, cur_comps
