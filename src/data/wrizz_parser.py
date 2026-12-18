"""Parser for W-RIZZ / modified WayFAST relative traversability CSV annotations.

Matches `andreschreiber/W-RIZZ/dataset.py` exactly:
- Each CSV row represents a disjoint pair of 2 images (`imageA_name`, `imageB_name`)
  with native (`width`, `height`) and `labels` containing semicolon-separated tuples:
      (img_a_flag, x_a, y_a, img_b_flag, x_b, y_b, relation)
  where:
      img_flag == 0 -> imageA_name
      img_flag == 1 -> imageB_name
      x in [0, width - 1], y in [0, height - 1]
      relation in {-1, 0, +1} (+1 => point B more traversable than point A; -1 => A > B; 0 => tie)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class PointComparison:
    comparison_idx: int
    row_idx: int
    image_a: str
    x_a: int
    y_a: int
    width_a: int
    height_a: int
    image_b: str
    x_b: int
    y_b: int
    width_b: int
    height_b: int
    relation: int  # -1, 0, or +1


@dataclass
class ParsedWRIZZSplit:
    num_rows: int
    num_unique_images: int
    comparisons: list[PointComparison]
    row_to_comparison_indices: list[list[int]]

    @property
    def num_comparisons(self) -> int:
        return len(self.comparisons)

    @property
    def num_inequalities(self) -> int:
        return sum(1 for c in self.comparisons if c.relation != 0)

    @property
    def num_equalities(self) -> int:
        return sum(1 for c in self.comparisons if c.relation == 0)


def parse_label_string(label_str: str) -> list[tuple[int, int, int, int, int, int, int]]:
    """Parse W-RIZZ semicolon-delimited `[i1,x1,y1,i2,x2,y2,r];...` annotation string."""
    parsed: list[tuple[int, int, int, int, int, int, int]] = []
    for token in label_str.strip().split(";"):
        token = token.strip()
        if not token:
            continue
        token = token.strip("[]() ")
        parts = [int(p.strip()) for p in token.split(",")]
        if len(parts) != 7:
            raise ValueError(f"Expected 7 integers per W-RIZZ label tuple, got {parts} from {label_str!r}")
        img1, x1, y1, img2, x2, y2, rel = parts
        if img1 not in (0, 1) or img2 not in (0, 1):
            raise ValueError(f"Image selector flags must be 0 or 1, got ({img1}, {img2})")
        if rel not in (-1, 0, 1):
            raise ValueError(f"Relation must be in {{-1, 0, 1}}, got {rel}")
        parsed.append((img1, x1, y1, img2, x2, y2, rel))
    return parsed


def load_wrizz_csv(csv_path: str | Path) -> ParsedWRIZZSplit:
    """Load a W-RIZZ train/valid CSV and index comparisons by disjoint 2-image CSV rows."""
    path = Path(csv_path)
    df = pd.read_csv(path)
    required_cols = {"imageA_name", "imageB_name", "width", "height", "labels"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV {path} missing required columns: {sorted(missing)}")

    comparisons: list[PointComparison] = []
    row_to_comp: list[list[int]] = []
    unique_images: set[str] = set()

    for row_idx, row in enumerate(df.itertuples(index=False)):
        img_a_name = str(getattr(row, "imageA_name"))
        img_b_name = str(getattr(row, "imageB_name"))
        width = int(getattr(row, "width"))
        height = int(getattr(row, "height"))
        label_str = str(getattr(row, "labels"))

        unique_images.add(img_a_name)
        unique_images.add(img_b_name)
        pair_imgs = (img_a_name, img_b_name)

        comp_indices_for_row: list[int] = []
        for flag_1, x1, y1, flag_2, x2, y2, rel in parse_label_string(label_str):

            x1_clamped = max(0, min(x1, width - 1))
            y1_clamped = max(0, min(y1, height - 1))
            x2_clamped = max(0, min(x2, width - 1))
            y2_clamped = max(0, min(y2, height - 1))

            comp_idx = len(comparisons)
            comparisons.append(
                PointComparison(
                    comparison_idx=comp_idx,
                    row_idx=row_idx,
                    image_a=pair_imgs[flag_1],
                    x_a=x1_clamped,
                    y_a=y1_clamped,
                    width_a=width,
                    height_a=height,
                    image_b=pair_imgs[flag_2],
                    x_b=x2_clamped,
                    y_b=y2_clamped,
                    width_b=width,
                    height_b=height,
                    relation=rel,
                )
            )
            comp_indices_for_row.append(comp_idx)

        row_to_comp.append(comp_indices_for_row)

    return ParsedWRIZZSplit(
        num_rows=len(df),
        num_unique_images=len(unique_images),
        comparisons=comparisons,
        row_to_comparison_indices=row_to_comp,
    )
