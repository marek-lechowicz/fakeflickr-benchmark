#!/usr/bin/env python3
"""
FakeFlickr — Full-reference metrics for inpainting (SSIM + LPIPS)
================================================================
Computes full-reference quality metrics between the image AFTER inpainting
(Flux Fill) and the base image that was fed into the inpainting step.

Pairs (inpainting -> base reference):
  - Flux Fill -> Real Rescaled   (flux_fill_real_rescaled  vs  real_rescaled)
  - Flux Fill -> FLUX.1-dev      (flux_fill_flux_1_dev      vs  flux_1_dev)
  - Flux Fill -> SD 3.5 Large    (flux_fill_sd_3_5_large    vs  sd_3_5_large)

Metrics:
  - SSIM  (higher = more similar to the base / less structural change)
  - LPIPS (lower  = perceptually closer to the base)

Additionally (COMPUTE_MASKED=True) the same metrics computed only within
the inpainting mask (its bounding box) — outside the mask the image is unchanged,
so global metrics would be dominated by the untouched background.

Output:
  image_quality_scores/results_inpaint_metrics/{dataset}_inpaint.csv  (per-image)
  image_quality_scores/results_inpaint_metrics/summary_inpaint_metrics.csv

Produces the SSIM and LPIPS columns of "Dataset quality and generation metrics"
(main paper, Table 2).
"""

import os
import torch
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from torchmetrics.functional.image import structural_similarity_index_measure as ssim_fn
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

# ─── CONFIGURATION ────────────────────────────────────────────────────────────
DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"
LPIPS_NET      = "alex"   # 'alex' (standard LPIPS), 'vgg', 'squeeze'
COMPUTE_MASKED = True     # also compute SSIM/LPIPS restricted to the mask region
MASK_PREFIX    = "mask_"  # mask files: mask_<id>.png
MIN_CROP       = 32       # minimum mask-crop side (SSIM needs an 11px window)
DEBUG          = False    # True -> only a few images per subset
TEST_ONLY      = True      # True -> restrict to the test split (as for the other metrics)

ROOT = "/absolute/path/to/FakeFlickr"

TEST_IDS_FILE  = f"{ROOT}/data/flickr30k_entities/test.txt"

# dataset -> (inpainting_dir, base_reference_dir, masks_dir)
PAIRS = {
    "flux_fill_real_rescaled": (
        f"{ROOT}/data/fake-flickr-inpaintings/flux_fill_real_rescaled/img",
        f"{ROOT}/data/for_inpaintings/real_rescaled",
        f"{ROOT}/data/masks_entities_ensemble/real_rescaled_dilated/masks",
    ),
    "flux_fill_flux_1_dev": (
        f"{ROOT}/data/fake-flickr-inpaintings/flux_fill_flux_1_dev/img",
        f"{ROOT}/data/for_segmentation/flux_1_dev",
        f"{ROOT}/data/masks_entities_ensemble/flux_1_dev_dilated/masks",
    ),
    "flux_fill_sd_3_5_large": (
        f"{ROOT}/data/fake-flickr-inpaintings/flux_fill_sd_3_5_large/img",
        f"{ROOT}/data/for_segmentation/sd_3_5_large",
        f"{ROOT}/data/masks_entities_ensemble/sd_3_5_large_dilated/masks",
    ),
}

OUTPUT_DIR = f"{ROOT}/image_quality_scores/results_inpaint_metrics"
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMG_EXTS = (".png", ".jpg", ".jpeg", ".webp")

# ─── TEST LIST ───────────────────────────────────────────────────────────────
# The other metrics (CLIP/MUSIQ/HPSv2/...) are computed on the test split only.
# With TEST_ONLY=True we restrict SSIM/LPIPS to the same IDs, so results stay comparable.
test_ids = set()
if TEST_ONLY:
    if os.path.isfile(TEST_IDS_FILE):
        with open(TEST_IDS_FILE, "r") as f:
            test_ids = set(line.strip() for line in f if line.strip())
    else:
        print(f"[WARN] Test ID list not found: {TEST_IDS_FILE} -> computing over all images.")

print(f"Using device: {DEVICE}")
print(f"LPIPS net: {LPIPS_NET} | masked metrics: {COMPUTE_MASKED}")
print(f"test-only: {TEST_ONLY} ({len(test_ids)} ids)")

# ─── LPIPS MODEL (loaded once) ───────────────────────────────────────────────
# normalize=True => expects inputs in the [0, 1] range
lpips_metric = LearnedPerceptualImagePatchSimilarity(net_type=LPIPS_NET, normalize=True).to(DEVICE)
lpips_metric.eval()


# ─── HELPER FUNCTIONS ─────────────────────────────────────────────────────────

def build_stem_map(directory: str) -> dict:
    """Map a file stem (id without extension) -> full path."""
    out = {}
    if not os.path.isdir(directory):
        return out
    for f in os.listdir(directory):
        if f.lower().endswith(IMG_EXTS):
            out[os.path.splitext(f)[0]] = os.path.join(directory, f)
    return out


def build_mask_map(directory: str) -> dict:
    """Map a stem (id, without the 'mask_' prefix) -> mask path."""
    out = {}
    if not os.path.isdir(directory):
        return out
    for f in os.listdir(directory):
        if not f.lower().endswith(IMG_EXTS):
            continue
        stem = os.path.splitext(f)[0]
        if stem.startswith(MASK_PREFIX):
            stem = stem[len(MASK_PREFIX):]
        out[stem] = os.path.join(directory, f)
    return out


def to_tensor(img: Image.Image) -> torch.Tensor:
    """PIL RGB -> tensor (1, 3, H, W) float in [0, 1] on DEVICE."""
    arr = np.asarray(img, dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return t.to(DEVICE)


@torch.no_grad()
def compute_pair(pred: torch.Tensor, target: torch.Tensor):
    """SSIM (higher better) and LPIPS (lower better) for a pair of (1,3,H,W) tensors in [0,1]."""
    ssim_val = ssim_fn(pred, target, data_range=1.0).item()
    lpips_metric.reset()
    lpips_val = lpips_metric(pred, target).item()
    return ssim_val, lpips_val


def crop_to_mask(pred: torch.Tensor, target: torch.Tensor, mask: np.ndarray):
    """
    Crop the bounding box of the mask region (mask > 0) from both tensors.
    Return (pred_crop, target_crop, coverage), or None when the mask is empty.
    If the crop is smaller than MIN_CROP, upscale it by interpolation.
    """
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        return None
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    coverage = float(mask.astype(bool).mean())

    p = pred[:, :, y0:y1, x0:x1]
    t = target[:, :, y0:y1, x0:x1]

    h, w = p.shape[-2:]
    if min(h, w) < MIN_CROP:
        scale = MIN_CROP / min(h, w)
        new_h, new_w = max(MIN_CROP, int(round(h * scale))), max(MIN_CROP, int(round(w * scale)))
        p = torch.nn.functional.interpolate(p, size=(new_h, new_w), mode="bilinear", align_corners=False)
        t = torch.nn.functional.interpolate(t, size=(new_h, new_w), mode="bilinear", align_corners=False)
    return p, t, coverage


# ─── MAIN LOOP ─────────────────────────────────────────────────────────────
summary_rows = []

for dataset, (inp_dir, ref_dir, mask_dir) in PAIRS.items():
    print(f"\n{'─' * 60}\nProcessing: {dataset}\n{'─' * 60}")
    if not os.path.isdir(inp_dir):
        print(f"  [SKIP] No inpainting directory: {inp_dir}")
        continue
    if not os.path.isdir(ref_dir):
        print(f"  [SKIP] No reference directory: {ref_dir}")
        continue

    ref_map  = build_stem_map(ref_dir)
    mask_map = build_mask_map(mask_dir) if COMPUTE_MASKED else {}

    inp_files = sorted(f for f in os.listdir(inp_dir) if f.lower().endswith(IMG_EXTS))
    if TEST_ONLY and test_ids:
        inp_files = [f for f in inp_files if os.path.splitext(f)[0] in test_ids]
    if DEBUG:
        inp_files = inp_files[:10]

    print(f"  inpaint={len(inp_files)} | reference={len(ref_map)} | masks={len(mask_map)}")

    results = []
    n_missing_ref, n_missing_mask = 0, 0

    for fname in tqdm(inp_files, desc=dataset):
        stem = os.path.splitext(fname)[0]
        ref_path = ref_map.get(stem)
        if ref_path is None:
            n_missing_ref += 1
            continue

        try:
            inp_img = Image.open(os.path.join(inp_dir, fname)).convert("RGB")
            ref_img = Image.open(ref_path).convert("RGB")
        except Exception as e:
            print(f"  [ERROR] {fname}: {e}")
            continue

        # Size alignment: reference -> inpainted image size (usually identical)
        if ref_img.size != inp_img.size:
            ref_img = ref_img.resize(inp_img.size, Image.Resampling.LANCZOS)

        pred   = to_tensor(inp_img)
        target = to_tensor(ref_img)

        ssim_val, lpips_val = compute_pair(pred, target)
        row = {"filename": fname, "ssim": ssim_val, "lpips": lpips_val}

        # ── Metrics restricted to the mask region ──
        if COMPUTE_MASKED:
            mask_path = mask_map.get(stem)
            if mask_path is None:
                n_missing_mask += 1
                row.update({"ssim_masked": np.nan, "lpips_masked": np.nan, "mask_coverage": np.nan})
            else:
                mask_img = Image.open(mask_path).convert("L")
                if mask_img.size != inp_img.size:
                    mask_img = mask_img.resize(inp_img.size, Image.Resampling.NEAREST)
                mask_arr = np.asarray(mask_img)
                cropped = crop_to_mask(pred, target, mask_arr)
                if cropped is None:
                    row.update({"ssim_masked": np.nan, "lpips_masked": np.nan, "mask_coverage": 0.0})
                else:
                    p_c, t_c, coverage = cropped
                    s_m, l_m = compute_pair(p_c, t_c)
                    row.update({"ssim_masked": s_m, "lpips_masked": l_m, "mask_coverage": coverage})

        results.append(row)

    if not results:
        print(f"  [WARN] No results for {dataset}.")
        continue

    df_res = pd.DataFrame(results)
    out_csv = os.path.join(OUTPUT_DIR, f"{dataset}_inpaint.csv")
    df_res.to_csv(out_csv, index=False)
    print(f"  -> wrote per-image: {out_csv}")
    if n_missing_ref:
        print(f"  [WARN] missing reference: {n_missing_ref}")
    if COMPUTE_MASKED and n_missing_mask:
        print(f"  [WARN] missing mask: {n_missing_mask}")

    srow = {
        "dataset":      dataset,
        "n":            len(df_res),
        "ssim_mean":    df_res["ssim"].mean(),
        "ssim_std":     df_res["ssim"].std(),
        "lpips_mean":   df_res["lpips"].mean(),
        "lpips_std":    df_res["lpips"].std(),
    }
    if COMPUTE_MASKED:
        srow.update({
            "ssim_masked_mean":  df_res["ssim_masked"].mean(),
            "lpips_masked_mean": df_res["lpips_masked"].mean(),
            "mask_coverage_mean": df_res["mask_coverage"].mean(),
        })
    summary_rows.append(srow)

# ─── SUMMARY ─────────────────────────────────────────────────────────────────
if summary_rows:
    summary_df = pd.DataFrame(summary_rows).set_index("dataset")
    out_sum = os.path.join(OUTPUT_DIR, "summary_inpaint_metrics.csv")
    summary_df.to_csv(out_sum)

    print("\n" + "=" * 70)
    print("SUMMARY — SSIM (↑) / LPIPS (↓) | inpainting vs base")
    print("=" * 70)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")
    print(summary_df.to_string())
    print(f"\n  -> wrote summary: {out_sum}")
else:
    print("\n[WARN] No data to summarise.")
