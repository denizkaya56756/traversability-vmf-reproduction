#!/usr/bin/env python3
"""Automated downloader for the modified WayFAST dataset and W-RIZZ pairwise CSVs.

Official public UIUC Box sources from `andreschreiber/W-RIZZ`:
- WayFAST RGB archive (~4.39 GB): https://uofi.box.com/shared/static/wryubgcx24y0i3bt8n6cbkqpmtg8pe02
- Annotation folder: https://uofi.box.com/s/o8fxnvblf0lmx1ph2dmt5v1yq8lkkqk4
    - train_labels.csv (file_id = f_1502892656703)
    - valid_labels.csv (file_id = f_1502900046020)
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

WAYFAST_ZIP_URL = "https://uofi.box.com/shared/static/wryubgcx24y0i3bt8n6cbkqpmtg8pe02"
TRAIN_CSV_URL = (
    "https://uofi.box.com/index.php?rm=box_download_shared_file"
    "&shared_name=o8fxnvblf0lmx1ph2dmt5v1yq8lkkqk4&file_id=f_1502892656703"
)
VALID_CSV_URL = (
    "https://uofi.box.com/index.php?rm=box_download_shared_file"
    "&shared_name=o8fxnvblf0lmx1ph2dmt5v1yq8lkkqk4&file_id=f_1502900046020"
)


def _download_file(url: str, dest: Path, use_curl: bool = True) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    if use_curl and shutil.which("curl"):
        subprocess.run(
            ["curl", "-L", "--fail", "--retry", "3", url, "--output", str(tmp_dest)],
            check=True,
        )
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0"})
        with urllib.request.urlopen(req) as resp, tmp_dest.open("wb") as out_f:
            shutil.copyfileobj(resp, out_f, length=1024 * 1024)
    tmp_dest.replace(dest)


def download_wayfast(target_dir: Path, csv_only: bool = False, keep_zip: bool = False) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)

    train_csv = target_dir / "train_labels.csv"
    valid_csv = target_dir / "valid_labels.csv"

    if not train_csv.exists():
        print(f"Downloading {train_csv} ...")
        _download_file(TRAIN_CSV_URL, train_csv)
    else:
        print(f"Found existing {train_csv}")

    if not valid_csv.exists():
        print(f"Downloading {valid_csv} ...")
        _download_file(VALID_CSV_URL, valid_csv)
    else:
        print(f"Found existing {valid_csv}")

    # Sanity-check CSV headers
    for p in (train_csv, valid_csv):
        first_line = p.open("r", encoding="utf-8").readline().strip()
        if not first_line.startswith("imageA_name,imageB_name"):
            raise RuntimeError(f"Downloaded file {p} does not look like a W-RIZZ CSV (header: {first_line[:80]!r})")

    if csv_only:
        print("CSV-only download complete.")
        return

    rgb_dir = target_dir / "rgb"
    if rgb_dir.exists() and any(rgb_dir.iterdir()):
        print(f"Found non-empty WayFAST RGB folder at {rgb_dir}; skipping 4.4 GB archive download.")
        return

    zip_path = target_dir / "wayfast_dataset.zip"
    if not zip_path.exists():
        print(f"Downloading WayFAST RGB archive (~4.4 GB) to {zip_path} ...")
        _download_file(WAYFAST_ZIP_URL, zip_path)

    with zip_path.open("rb") as f:
        magic = f.read(4)
    if magic != b"PK\x03\x04":
        raise RuntimeError(f"Downloaded archive {zip_path} is not a valid ZIP file (magic={magic!r})")

    extract_tmp = target_dir / "_extract_tmp"
    if extract_tmp.exists():
        shutil.rmtree(extract_tmp)
    extract_tmp.mkdir(parents=True, exist_ok=True)

    print(f"Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_tmp)

    # W-RIZZ zip extracts a `data/rgb/...` directory structure; move `rgb` into `target_dir/rgb`
    candidates = list(extract_tmp.rglob("rgb"))
    if candidates and candidates[0].is_dir():
        shutil.move(str(candidates[0]), str(rgb_dir))
    else:
        # Fallback if images were directly inside `data/`
        inner_data = extract_tmp / "data"
        if inner_data.is_dir():
            shutil.move(str(inner_data), str(rgb_dir))
        else:
            raise RuntimeError(f"Could not locate `rgb/` folder inside extracted {zip_path}")

    shutil.rmtree(extract_tmp, ignore_errors=True)
    if not keep_zip and zip_path.exists():
        zip_path.unlink()
    print(f"WayFAST setup complete at {rgb_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download WayFAST RGB dataset and W-RIZZ annotation CSVs.")
    parser.add_argument("--target-dir", type=Path, default=Path("data/wayfast"), help="Output directory")
    parser.add_argument("--csv-only", action="store_true", help="Download only train_labels.csv and valid_labels.csv")
    parser.add_argument("--keep-zip", action="store_true", help="Keep wayfast_dataset.zip after extraction")
    args = parser.parse_args()
    download_wayfast(args.target_dir, csv_only=args.csv_only, keep_zip=args.keep_zip)


if __name__ == "__main__":
    main()
