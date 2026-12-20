"""Deterministic nested disjoint image-pair subset sampler and minibatch stream generator.

Implements Sec. IV-B of Schwaiger et al. (2026), arXiv:2610.02974:
- Each CSV row is a disjoint pair of 2 images with 3 relative comparisons.
- An N-image budget selects `n_rows = min(total_rows, N // 2)` disjoint image pairs (`3N/2` comparisons).
- For a given seed, a single permutation of CSV rows defines strictly nested subsets across all budgets:
      subset(seed, N1) subseteq subset(seed, N2)  for N1 < N2.
- All compared model conditions receive identical subsets and identical minibatch orders per (seed, budget).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class NestedSubsetSelection:
    seed: int
    requested_image_budget: int
    effective_image_count: int
    num_image_pair_rows: int
    num_comparisons: int
    selected_row_indices: list[int]
    selected_comparison_indices: list[int]


def build_nested_subset(
    row_to_comparison_indices: list[list[int]],
    image_budget: int,
    seed: int,
) -> NestedSubsetSelection:
    """Select a deterministic nested subset of disjoint image pairs for `seed` and `image_budget`."""
    total_rows = len(row_to_comparison_indices)
    if total_rows == 0:
        raise ValueError("row_to_comparison_indices cannot be empty")
    if image_budget < 2:
        raise ValueError(f"image_budget must be >= 2 (at least one 2-image pair), got {image_budget}")

    n_rows = min(total_rows, image_budget // 2)
    rng = np.random.default_rng(int(seed) + 10007)
    perm = rng.permutation(total_rows)
    chosen_rows = [int(r) for r in perm[:n_rows]]

    chosen_comparisons: list[int] = []
    for r in chosen_rows:
        chosen_comparisons.extend(int(c) for c in row_to_comparison_indices[r])

    return NestedSubsetSelection(
        seed=int(seed),
        requested_image_budget=int(image_budget),
        effective_image_count=2 * n_rows,
        num_image_pair_rows=n_rows,
        num_comparisons=len(chosen_comparisons),
        selected_row_indices=chosen_rows,
        selected_comparison_indices=chosen_comparisons,
    )


def generate_minibatch_index_stream(
    num_samples: int,
    batch_size: int,
    total_iterations: int,
    seed: int,
) -> torch.Tensor:
    """Pre-generate `[total_iterations, batch_size]` sample indices so conditions share exact batch orders."""
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")
    gen = torch.Generator()
    # Distinct deterministic offset from subset permutation seed
    gen.manual_seed(int(seed) * 100003 + 4242)
    return torch.randint(low=0, high=num_samples, size=(int(total_iterations), int(batch_size)), generator=gen)


def generate_epoch_minibatch_schedule(
    num_samples: int,
    batch_size: int,
    epochs: int,
    seed: int,
    max_iterations_per_epoch: int | None = 2000,
) -> list[list[torch.Tensor]]:
    """Pre-generate per-epoch shuffled without-replacement minibatches (`drop_last=False`).

    Produces `epochs` lists of batch index tensors covering `0..num_samples-1` once per epoch
    (capped at `max_iterations_per_epoch` batches/epoch when specified). Sharing this schedule
    across compared conditions keeps minibatch order matched per `(seed, budget)`.
    """
    n_samples = int(num_samples)
    b_size = int(batch_size)
    n_epochs = int(epochs)
    if n_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")
    if b_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if n_epochs <= 0:
        raise ValueError(f"epochs must be positive, got {epochs}")

    gen = torch.Generator()
    gen.manual_seed(int(seed) * 100003 + 4242)

    cap = int(max_iterations_per_epoch) if (max_iterations_per_epoch is not None and int(max_iterations_per_epoch) > 0) else None
    schedule: list[list[torch.Tensor]] = []
    for _ in range(n_epochs):
        perm = torch.randperm(n_samples, generator=gen, dtype=torch.long)
        chunks = list(torch.split(perm, b_size))
        if cap is not None:
            chunks = chunks[:cap]
        schedule.append(chunks)
    return schedule

