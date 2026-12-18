#!/usr/bin/env python3
"""Deterministically build and verify the 73-concept, 307-comparison language prior dataset.

Matches the specification in Schwaiger et al. (2026), arXiv:2610.02974 (Sec. III-A, IV, Table III):
- 73 unique domain-agnostic outdoor terrain / surface / hazard / obstacle descriptions
- 307 pairwise relative comparisons: 300 strict inequalities (r in {-1, +1}) + 7 ties (r = 0)
- Sign convention (Sec. III-A & W-RIZZ):
    r = +1  => concept_b is MORE traversable than concept_a
    r = -1  => concept_a is MORE traversable than concept_b
    r =  0  => concept_a and concept_b are EQUALLY traversable
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

TIERED_CONCEPTS: dict[int, dict[str, object]] = {
    4: {
        "tier_name": "smooth_paved",
        "description": "Smooth, firm, high-traction paved or constructed surfaces",
        "concepts": [
            "asphalt",
            "tarmac",
            "concrete",
            "road",
            "paved road",
            "paved path",
            "sidewalk",
            "concrete slab",
            "paved driveway",
            "bike lane",
            "brick walkway",
            "cobblestone path",
            "wooden boardwalk",
            "flat metal plate",
        ],
    },
    3: {
        "tier_name": "firm_unpaved",
        "description": "Firm, compact unpaved terrain and short ground cover",
        "concepts": [
            "gravel",
            "packed gravel",
            "compacted dirt",
            "dirt",
            "dirt road",
            "dry ground",
            "bare ground",
            "hard soil",
            "forest trail",
            "crushed stone",
            "clay path",
            "pebbles",
            "metal surface",
            "short grass",
        ],
    },
    2: {
        "tier_name": "moderate_surface",
        "description": "Moderately uneven, loose, or damp surfaces traversable with caution",
        "concepts": [
            "fallen leaves",
            "lawn grass",
            "patchy grass",
            "pine needles",
            "loose gravel",
            "sand",
            "damp soil",
            "wheel ruts",
            "shallow puddle",
            "light snow",
            "mossy ground",
            "wood chips",
            "mulch",
            "uneven turf",
            "gentle slope",
        ],
    },
    1: {
        "tier_name": "high_resistance_hazard",
        "description": "High-slip, high-sinkage, dense-vegetation, or steep terrain hazards",
        "concepts": [
            "tall grass",
            "mud",
            "deep mud",
            "soft sand",
            "snow",
            "deep snow",
            "ice",
            "standing water",
            "crops",
            "ferns",
            "underbrush",
            "fallen branches",
            "ditch",
            "steep embankment",
            "steps",
        ],
    },
    0: {
        "tier_name": "untraversable_obstacle",
        "description": "Impassable rigid obstacles, dynamic obstacles, and non-ground regions",
        "concepts": [
            "rocks",
            "boulder",
            "stone wall",
            "retaining wall",
            "building",
            "brick wall",
            "wooden fence",
            "gate",
            "tree trunk",
            "tree canopy",
            "dense bushes",
            "person",
            "parked car",
            "utility pole",
            "sky",
        ],
    },
}

EQUALITY_PAIRS: list[tuple[str, str]] = [
    ("asphalt", "tarmac"),
    ("paved path", "sidewalk"),
    ("compacted dirt", "dry ground"),
    ("gravel", "crushed stone"),
    ("fallen leaves", "pine needles"),
    ("mud", "soft sand"),
    ("stone wall", "retaining wall"),
]


def _verify_dag(comparisons: list[tuple[str, str, int]]) -> None:
    """Verify strict inequalities induce a directed acyclic graph (no preference cycles)."""
    adj: dict[str, set[str]] = defaultdict(set)
    nodes: set[str] = set()
    for a, b, r in comparisons:
        nodes.add(a)
        nodes.add(b)
        if r == 1:
            # b > a
            adj[b].add(a)
        elif r == -1:
            # a > b
            adj[a].add(b)

    state: dict[str, int] = {n: 0 for n in nodes}  # 0=unvisited, 1=visiting, 2=done

    def dfs(u: str) -> None:
        state[u] = 1
        for v in adj[u]:
            if state[v] == 1:
                raise ValueError(f"Cycle detected in strict traversability preferences involving {u} -> {v}")
            if state[v] == 0:
                dfs(v)
        state[u] = 2

    for n in sorted(nodes):
        if state[n] == 0:
            dfs(n)


def build_language_prior(output_dir: Path, seed: int = 42) -> dict[str, int]:
    rng = random.Random(seed)
    concept_records: list[dict[str, object]] = []
    concept_to_tier: dict[str, int] = {}

    for tier in sorted(TIERED_CONCEPTS.keys(), reverse=True):
        info = TIERED_CONCEPTS[tier]
        for concept in info["concepts"]:  # type: ignore[index]
            if concept in concept_to_tier:
                raise ValueError(f"Duplicate concept found: {concept}")
            concept_to_tier[concept] = tier
            concept_records.append(
                {
                    "id": len(concept_records),
                    "concept": concept,
                    "tier": tier,
                    "tier_name": info["tier_name"],
                }
            )

    if len(concept_records) != 73:
        raise AssertionError(f"Expected 73 unique concepts, got {len(concept_records)}")

    used_unordered: set[tuple[str, str]] = set()
    comparisons: list[tuple[str, str, int]] = []
    degree: Counter[str] = Counter()

    # 1. Add the 7 within-tier equality ties
    for a, b in EQUALITY_PAIRS:
        if concept_to_tier[a] != concept_to_tier[b]:
            raise ValueError(f"Equality pair ({a}, {b}) must belong to the same tier")
        key = (min(a, b), max(a, b))
        used_unordered.add(key)
        comparisons.append((a, b, 0))
        degree[a] += 1
        degree[b] += 1

    # 2. Enumerate all valid cross-tier unordered pairs
    all_concepts = [rec["concept"] for rec in concept_records]  # type: ignore[misc]
    cross_tier_candidates: list[tuple[str, str]] = []
    for i in range(len(all_concepts)):
        for j in range(i + 1, len(all_concepts)):
            ca, cb = str(all_concepts[i]), str(all_concepts[j])
            if concept_to_tier[ca] != concept_to_tier[cb]:
                cross_tier_candidates.append((ca, cb))

    rng.shuffle(cross_tier_candidates)

    # First guarantee balanced minimum degree (>= 7 comparisons per concept) before filling to 300 inequalities
    target_inequalities = 300
    min_target_degree = 7
    for min_deg in range(1, min_target_degree + 1):
        for ca, cb in cross_tier_candidates:
            if len(comparisons) - len(EQUALITY_PAIRS) >= target_inequalities:
                break
            key = (min(ca, cb), max(ca, cb))
            if key in used_unordered:
                continue
            if degree[ca] < min_deg or degree[cb] < min_deg:
                used_unordered.add(key)
                if rng.random() < 0.5:
                    a, b = ca, cb
                else:
                    a, b = cb, ca
                r = 1 if concept_to_tier[b] > concept_to_tier[a] else -1
                comparisons.append((a, b, r))
                degree[a] += 1
                degree[b] += 1

    # Fill any remaining inequalities uniformly from unused cross-tier candidates
    for ca, cb in cross_tier_candidates:
        if len(comparisons) - len(EQUALITY_PAIRS) >= target_inequalities:
            break
        key = (min(ca, cb), max(ca, cb))
        if key in used_unordered:
            continue
        used_unordered.add(key)
        if rng.random() < 0.5:
            a, b = ca, cb
        else:
            a, b = cb, ca
        r = 1 if concept_to_tier[b] > concept_to_tier[a] else -1
        comparisons.append((a, b, r))
        degree[a] += 1
        degree[b] += 1

    # Deterministic final shuffle so ties and inequalities are interleaved
    rng.shuffle(comparisons)

    n_ineq = sum(1 for _, _, r in comparisons if r != 0)
    n_eq = sum(1 for _, _, r in comparisons if r == 0)
    if len(comparisons) != 307 or n_ineq != 300 or n_eq != 7:
        raise AssertionError(f"Expected 307 total (300 ineq, 7 eq), got {len(comparisons)} ({n_ineq}, {n_eq})")
    _verify_dag(comparisons)

    output_dir.mkdir(parents=True, exist_ok=True)
    concepts_file = output_dir / "concepts_73.json"
    comparisons_file = output_dir / "comparisons_307.csv"

    payload = {
        "metadata": {
            "num_concepts": len(concept_records),
            "num_comparisons": len(comparisons),
            "num_inequalities": n_ineq,
            "num_equalities": n_eq,
            "seed": seed,
            "relation_convention": "r=+1 means concept_b > concept_a; r=-1 means concept_a > concept_b; r=0 means tie",
        },
        "concepts": concept_records,
    }
    concepts_file.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    concept_to_id = {str(rec["concept"]): int(rec["id"]) for rec in concept_records}
    with comparisons_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["pair_id", "concept_a_id", "concept_a", "concept_b_id", "concept_b", "relation"])
        for idx, (a, b, r) in enumerate(comparisons):
            writer.writerow([idx, concept_to_id[a], a, concept_to_id[b], b, r])

    return {
        "num_concepts": len(concept_records),
        "num_comparisons": len(comparisons),
        "num_inequalities": n_ineq,
        "num_equalities": n_eq,
        "min_concept_degree": min(degree.values()),
        "max_concept_degree": max(degree.values()),
    }


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[1]
    stats = build_language_prior(repo_root / "data" / "language_prior", seed=42)
    print("Built and verified language prior:", json.dumps(stats, indent=2))
