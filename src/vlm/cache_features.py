"""One-time frozen ReSiReg Mini feature extraction and disk caching for WayFAST + language prior.

Key paper fidelity details (arXiv:2610.02974, Sec. III-A & Sec. IV):
1. Uses `SimonSchwaiger/resireg_mini` in FP32 with `apply_resireg_lite=False` (feature reconstruction disabled).
2. Dense patch maps `[B, 512, 32, 32]` are bilinearly upsampled to each image's native `(H, W)` resolution
   (`align_corners=False`), L2-normalized per pixel, and sampled at the annotated `(x, y)` pixel coordinates.
3. Unlabeled patch vectors for Stage 1.5 concentration transfer are sampled strictly from WayFAST training
   images (never validation images) to prevent any test/validation distribution leakage.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from tqdm import tqdm

from src.data.wrizz_parser import ParsedWRIZZSplit, load_wrizz_csv


def load_resireg_mini(model_id: str, device: str | torch.device) -> tuple[Any, Any, Any]:
    """Load frozen ReSiReg Mini model, tokenizer, and image processor in FP32 eval mode."""
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

    # `low_cpu_mem_usage=False` prevents transformers meta-device init from interfering with EUPE torch.hub.load
    try:
        model = AutoModel.from_pretrained(
            model_id,
            trust_remote_code=True,
            low_cpu_mem_usage=False,
        )
    except TypeError:
        model = AutoModel.from_pretrained(model_id, trust_remote_code=True)

    model = model.to(device=device, dtype=torch.float32).eval()
    model.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    image_processor = AutoImageProcessor.from_pretrained(model_id, trust_remote_code=True)
    return model, tokenizer, image_processor


@torch.no_grad()
def encode_texts_resireg(
    model: Any,
    tokenizer: Any,
    texts: list[str],
    device: str | torch.device,
    batch_size: int = 64,
) -> torch.Tensor:
    """Encode a list of natural-language prompts into unit-normalized `[N, 512]` FP32 vectors."""
    max_len = int(getattr(model.config, "text_max_length", 64))
    outputs: list[torch.Tensor] = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        tok = tokenizer(
            chunk,
            padding="max_length",
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        input_ids = tok["input_ids"].to(device)
        attention_mask = tok.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        out = model(input_ids=input_ids, attention_mask=attention_mask)
        emb = F.normalize(out.text_embeds.to(torch.float32), dim=-1)
        outputs.append(emb.cpu())
    return torch.cat(outputs, dim=0)


@torch.no_grad()
def extract_split_point_and_patch_features(
    split: ParsedWRIZZSplit,
    rgb_dir: Path,
    model: Any,
    image_processor: Any,
    device: str | torch.device,
    apply_resireg_lite: bool = False,
    image_batch_size: int = 32,
    sample_unlabeled_patches: bool = False,
    patches_per_image: int = 8,
    max_unlabeled_patches: int = 65536,
    patch_seed: int = 42,
    desc: str = "Extracting",
) -> dict[str, torch.Tensor]:
    """Extract `[N_comp, 512]` endpoint embeddings `(x_a, x_b)` and optional unlabeled patch pool."""
    embed_dim = int(getattr(model.config, "image_embed_dim", 512))
    n_comp = split.num_comparisons

    feat_a = torch.empty((n_comp, embed_dim), dtype=torch.float32)
    feat_b = torch.empty((n_comp, embed_dim), dtype=torch.float32)
    relations = torch.tensor([c.relation for c in split.comparisons], dtype=torch.long)
    row_indices = torch.tensor([c.row_idx for c in split.comparisons], dtype=torch.long)

    # Group endpoint requests by image filename so each image is encoded only once
    # Request tuple: (comparison_idx, is_b_endpoint, x_coord, y_coord, native_w, native_h)
    image_requests: dict[str, list[tuple[int, bool, int, int, int, int]]] = defaultdict(list)
    for comp in split.comparisons:
        image_requests[comp.image_a].append(
            (comp.comparison_idx, False, comp.x_a, comp.y_a, comp.width_a, comp.height_a)
        )
        image_requests[comp.image_b].append(
            (comp.comparison_idx, True, comp.x_b, comp.y_b, comp.width_b, comp.height_b)
        )

    unique_images = sorted(image_requests.keys())
    rng = np.random.default_rng(patch_seed)
    patch_pool: list[torch.Tensor] = []
    collected_patches = 0

    for start in tqdm(range(0, len(unique_images), image_batch_size), desc=desc):
        batch_names = unique_images[start : start + image_batch_size]
        pil_images: list[Image.Image] = []
        actual_sizes: list[tuple[int, int]] = []  # (H, W)

        for name in batch_names:
            img_path = rgb_dir / name
            if not img_path.exists():
                raise FileNotFoundError(f"Missing WayFAST RGB image: {img_path}")
            with Image.open(img_path) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                pil_images.append(rgb)
                actual_sizes.append((rgb.height, rgb.width))

        pixel_values = image_processor(images=pil_images, return_tensors="pt")["pixel_values"].to(
            device=device,
            dtype=torch.float32,
        )
        out = model(pixel_values=pixel_values, apply_resireg_lite=apply_resireg_lite)
        dense_maps = out.dense_embeds_resireg_lite if apply_resireg_lite else out.dense_embeds
        dense_maps = F.normalize(dense_maps.to(torch.float32), dim=1)  # [B, D, H_p, W_p]

        for b_idx, name in enumerate(batch_names):
            fmap = dense_maps[b_idx : b_idx + 1]  # [1, D, H_p, W_p]

            if sample_unlabeled_patches and collected_patches < max_unlabeled_patches:
                flat_patches = fmap[0].permute(1, 2, 0).reshape(-1, embed_dim)  # [H_p*W_p, D]
                k_take = min(patches_per_image, flat_patches.shape[0], max_unlabeled_patches - collected_patches)
                chosen_idx = rng.choice(flat_patches.shape[0], size=k_take, replace=False)
                patch_pool.append(flat_patches[torch.from_numpy(chosen_idx).to(flat_patches.device)].cpu())
                collected_patches += k_take

            reqs = image_requests[name]
            # Use CSV native (height, width), verifying or rescaling if image dimensions on disk differ
            img_h, img_w = actual_sizes[b_idx]
            up_map = F.interpolate(
                fmap,
                size=(img_h, img_w),
                mode="bilinear",
                align_corners=False,
            )[0]  # [D, img_h, img_w]

            for comp_idx, is_b, x_csv, y_csv, w_csv, h_csv in reqs:
                if (h_csv, w_csv) != (img_h, img_w) and w_csv > 0 and h_csv > 0:
                    x_px = max(0, min(round(x_csv * img_w / w_csv), img_w - 1))
                    y_px = max(0, min(round(y_csv * img_h / h_csv), img_h - 1))
                else:
                    x_px = max(0, min(x_csv, img_w - 1))
                    y_px = max(0, min(y_csv, img_h - 1))

                vec = F.normalize(up_map[:, y_px, x_px], dim=0).cpu()
                if is_b:
                    feat_b[comp_idx] = vec
                else:
                    feat_a[comp_idx] = vec

    bundle: dict[str, torch.Tensor] = {
        "x_a": feat_a,
        "x_b": feat_b,
        "relation": relations,
        "row_idx": row_indices,
    }
    if sample_unlabeled_patches:
        bundle["unlabeled_patches"] = (
            torch.cat(patch_pool, dim=0) if patch_pool else torch.empty((0, embed_dim), dtype=torch.float32)
        )
    return bundle


def extract_and_save_all_caches(
    wayfast_rgb_dir: str | Path,
    train_csv_path: str | Path,
    valid_csv_path: str | Path,
    concepts_json_path: str | Path,
    comparisons_csv_path: str | Path,
    cache_dir: str | Path,
    model_id: str = "SimonSchwaiger/resireg_mini",
    apply_resireg_lite: bool = False,
    static_baseline_prompt: str = "tarmac",
    image_batch_size: int = 32,
    patches_per_image: int = 8,
    max_unlabeled_patches: int = 65536,
    device: str = "cuda",
) -> dict[str, Any]:
    """Run full one-time extraction for language prior, WayFAST train, and WayFAST valid."""
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    resolved_device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
    model, tokenizer, image_processor = load_resireg_mini(model_id, device=resolved_device)

    # 1. Encode 73 language-prior concepts + static baseline prompt
    concepts_payload = json.loads(Path(concepts_json_path).read_text(encoding="utf-8"))
    concepts_list = [str(item["concept"]) for item in concepts_payload["concepts"]]
    comp_df = pd.read_csv(comparisons_csv_path)

    concept_embeds = encode_texts_resireg(model, tokenizer, concepts_list, device=resolved_device)
    static_embed = encode_texts_resireg(model, tokenizer, [static_baseline_prompt], device=resolved_device)[0]

    lang_cache = {
        "concepts": concepts_list,
        "concept_embeds": concept_embeds,
        "concept_a_idx": torch.tensor(comp_df["concept_a_id"].to_numpy(), dtype=torch.long),
        "concept_b_idx": torch.tensor(comp_df["concept_b_id"].to_numpy(), dtype=torch.long),
        "relation": torch.tensor(comp_df["relation"].to_numpy(), dtype=torch.long),
        "static_prompt": static_baseline_prompt,
        "static_prompt_embed": static_embed,
        "model_id": model_id,
        "apply_resireg_lite": apply_resireg_lite,
    }
    torch.save(lang_cache, cache_path / "language_prior_cache.pt")

    # 2. Extract WayFAST train split + unlabeled training patch pool
    train_split = load_wrizz_csv(train_csv_path)
    train_bundle = extract_split_point_and_patch_features(
        split=train_split,
        rgb_dir=Path(wayfast_rgb_dir),
        model=model,
        image_processor=image_processor,
        device=resolved_device,
        apply_resireg_lite=apply_resireg_lite,
        image_batch_size=image_batch_size,
        sample_unlabeled_patches=True,
        patches_per_image=patches_per_image,
        max_unlabeled_patches=max_unlabeled_patches,
        desc="WayFAST Train VLM Cache",
    )
    train_bundle["row_to_comparison_indices"] = train_split.row_to_comparison_indices  # type: ignore[assignment]
    train_bundle["num_rows"] = train_split.num_rows  # type: ignore[assignment]
    train_bundle["num_unique_images"] = train_split.num_unique_images  # type: ignore[assignment]
    torch.save(train_bundle, cache_path / "wayfast_train_cache.pt")

    # 3. Extract WayFAST validation split (strictly no unlabeled patch sampling from validation!)
    valid_split = load_wrizz_csv(valid_csv_path)
    valid_bundle = extract_split_point_and_patch_features(
        split=valid_split,
        rgb_dir=Path(wayfast_rgb_dir),
        model=model,
        image_processor=image_processor,
        device=resolved_device,
        apply_resireg_lite=apply_resireg_lite,
        image_batch_size=image_batch_size,
        sample_unlabeled_patches=False,
        desc="WayFAST Valid VLM Cache",
    )
    valid_bundle["row_to_comparison_indices"] = valid_split.row_to_comparison_indices  # type: ignore[assignment]
    valid_bundle["num_rows"] = valid_split.num_rows  # type: ignore[assignment]
    valid_bundle["num_unique_images"] = valid_split.num_unique_images  # type: ignore[assignment]
    torch.save(valid_bundle, cache_path / "wayfast_valid_cache.pt")

    manifest = {
        "model_id": model_id,
        "apply_resireg_lite": apply_resireg_lite,
        "device_used": str(resolved_device),
        "num_concepts": len(concepts_list),
        "num_language_comparisons": int(len(comp_df)),
        "train_rows": train_split.num_rows,
        "train_unique_images": train_split.num_unique_images,
        "train_comparisons": train_split.num_comparisons,
        "train_inequalities": train_split.num_inequalities,
        "train_equalities": train_split.num_equalities,
        "unlabeled_train_patches": int(train_bundle["unlabeled_patches"].shape[0]),
        "valid_rows": valid_split.num_rows,
        "valid_unique_images": valid_split.num_unique_images,
        "valid_comparisons": valid_split.num_comparisons,
        "valid_inequalities": valid_split.num_inequalities,
        "valid_equalities": valid_split.num_equalities,
    }
    (cache_path / "cache_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
