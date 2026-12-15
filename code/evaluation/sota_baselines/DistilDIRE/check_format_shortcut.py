"""Probe DistilDIRE for a file-format (extension) shortcut on FakeFlickr.

The FakeFlickr dataset has a format confound: real photos are JPEG (lossy) while
generated fakes are PNG/WebP (lossless). A detector can cheat by keying on the
compression signature ("PNG => fake") instead of on generative artifacts.

This script holds image *content* fixed and varies only the container *format* of the
real vs fake sets across four label/format assignments:

    1. all .jpg
    2. all .png
    3. real .jpg, fake .png   (matches the dataset's natural confound)
    4. real .png, fake .jpg   (inverts the confound)

If DistilDIRE were format-invariant, all four cases would score similarly. A large swing
(case3 >> case4, or all-jpg tanking F_ACC / all-png tanking R_ACC) is direct evidence of a
format shortcut. Both preprocessing protocols are run: ``distildire`` (native, no format
equalization -- can exhibit the shortcut) and ``fakeflickr`` (re-encodes non-JPEG to JPEG
q90 -- the control that should remove it).

Every image starts from decoded RGB pixels and is re-encoded to the target format, so even
the "jpg" cases are a single controlled re-encode (the native format is neutralized; only
the format under test differs).

Run with the same interpreter as the eval:
    /absolute/path/to/venv/bin/python check_format_shortcut.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from test_fake_flickr import (  # noqa: E402
    DEFAULT_CKPT_URL,
    PREPROCESSORS,
    RESCALED_REAL_GENS,
    compute_metrics,
    ensure_ckpt,
    find_image,
    load_adm,
    load_classifier,
    predict_paths,
    read_test_ids,
)

# case name -> (real variant, fake variant)
CASES = {
    "all_jpg": ("jpg", "jpg"),
    "all_png": ("png", "png"),
    "real_jpg_fake_png": ("jpg", "png"),
    "real_png_fake_jpg": ("png", "jpg"),
}


def select_ids(real_dir: Path, fake_dir: Path, test_ids: list[str], n: int) -> list[str]:
    """First n test IDs that resolve in BOTH the real source and the fake generator."""
    chosen = []
    for img_id in test_ids:
        if find_image(real_dir, img_id) is not None and find_image(fake_dir, img_id) is not None:
            chosen.append(img_id)
        if len(chosen) >= n:
            break
    if len(chosen) < n:
        raise RuntimeError(
            f"Only {len(chosen)} IDs resolve in both {real_dir} and {fake_dir} (need {n}).")
    return chosen


def materialize(src_dir: Path, ids: list[str], out_dir: Path, fmt: str,
                jpeg_quality: int) -> list[Path]:
    """Re-encode each source image (decoded RGB) to `fmt` under out_dir; return paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for img_id in ids:
        src = find_image(src_dir, img_id)
        img = Image.open(src).convert("RGB")
        dst = out_dir / f"{img_id}.{fmt}"
        if fmt == "jpg":
            img.save(dst, "JPEG", quality=jpeg_quality)
        else:
            img.save(dst, "PNG")
        paths.append(dst)
    return paths


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-root", type=Path,
                   default=Path("/absolute/path/to/FakeFlickr/data/fake-flickr"))
    p.add_argument("--test-split", type=Path,
                   default=Path("/absolute/path/to/FakeFlickr/data/flickr30k_entities/test.txt"))
    p.add_argument("--generator", default="sd_1_5", help="Fake generator subdir to probe.")
    p.add_argument("--num-samples", type=int, default=10,
                   help="Number of real and fake images each.")
    p.add_argument("--jpeg-quality", type=int, default=95)
    p.add_argument("--protocols", nargs="+", choices=list(PREPROCESSORS.keys()),
                   default=list(PREPROCESSORS.keys()))
    p.add_argument("--ckpt", type=Path,
                   default=REPO_ROOT / "models" / "imagenet-distil-dire-11e.pth")
    p.add_argument("--ckpt-url", default=DEFAULT_CKPT_URL)
    p.add_argument("--diffusion-ckpt", type=Path,
                   default=REPO_ROOT / "models" / "256x256-adm.pt")
    p.add_argument("--variant", choices=["DistilDIRE", "DistilDIREOnlyEPS"], default="DistilDIRE")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--work-dir", type=Path,
                   default=REPO_ROOT / "data" / "format_shortcut")
    p.add_argument("--results-csv", type=Path,
                   default=REPO_ROOT / "data" / "results" / "format_shortcut_distildire.csv")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.diffusion_ckpt.is_file():
        raise FileNotFoundError(f"--diffusion-ckpt not found: {args.diffusion_ckpt}")
    ensure_ckpt(args.ckpt, args.ckpt_url)

    rn = "real_rescaled" if args.generator in RESCALED_REAL_GENS else "real"
    real_dir = args.dataset_root / rn
    fake_dir = args.dataset_root / "generated" / args.generator / "img"

    test_ids = read_test_ids(args.test_split)
    ids = select_ids(real_dir, fake_dir, test_ids, args.num_samples)
    print(f"Probing generator={args.generator} (real source={rn}) on {len(ids)} paired IDs")

    # Build the 4 content-identical variant sets: real/fake x jpg/png.
    variants = {
        ("real", "jpg"): materialize(real_dir, ids, args.work_dir / "real_jpg", "jpg", args.jpeg_quality),
        ("real", "png"): materialize(real_dir, ids, args.work_dir / "real_png", "png", args.jpeg_quality),
        ("fake", "jpg"): materialize(fake_dir, ids, args.work_dir / "fake_jpg", "jpg", args.jpeg_quality),
        ("fake", "png"): materialize(fake_dir, ids, args.work_dir / "fake_png", "png", args.jpeg_quality),
    }
    print(f"Materialized 4 variant sets under {args.work_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading ADM diffusion model from {args.diffusion_ckpt}")
    adm_model, diffusion, adm_args = load_adm(args.diffusion_ckpt)
    print(f"Loading DistilDIRE classifier ({args.variant}) from {args.ckpt}")
    model = load_classifier(args.variant, args.ckpt, device)

    rows: list[dict] = []
    for protocol in args.protocols:
        preprocess = PREPROCESSORS[protocol]
        # One inference pass per variant set (reused across the 4 cases).
        probs = {
            key: predict_paths(model, adm_model, diffusion, adm_args, args.variant,
                               paths, preprocess, device, args.batch_size,
                               f"[{protocol}] {key[0]}_{key[1]}")
            for key, paths in variants.items()
        }

        print(f"\n########## protocol: {protocol} ##########")
        header = f"  {'case':<20} {'ACC':>6} {'R_ACC':>6} {'F_ACC':>6} {'AP':>6} {'p_real':>7} {'p_fake':>7}"
        print(header)
        accs = []
        for case, (rfmt, ffmt) in CASES.items():
            real_probs = probs[("real", rfmt)]
            fake_probs = probs[("fake", ffmt)]
            m = compute_metrics(real_probs, fake_probs)
            p_real = float(np.mean(real_probs))
            p_fake = float(np.mean(fake_probs))
            accs.append(m["ACC"])
            print(f"  {case:<20} {m['ACC']:>6.3f} {m['R_ACC']:>6.3f} {m['F_ACC']:>6.3f} "
                  f"{m['AP']:>6.3f} {p_real:>7.3f} {p_fake:>7.3f}")
            rows.append({
                "protocol": protocol, "case": case,
                "ACC": m["ACC"], "R_ACC": m["R_ACC"], "F_ACC": m["F_ACC"], "AP": m["AP"],
                "mean_p_real": p_real, "mean_p_fake": p_fake,
                "N_real": m["N_real"], "N_fake": m["N_fake"],
            })
        spread = max(accs) - min(accs)
        verdict = "FORMAT SHORTCUT likely" if spread >= 0.2 else "little format sensitivity"
        print(f"  -> ACC spread across cases = {spread:.3f}  ({verdict})")

    args.results_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["protocol", "case", "ACC", "R_ACC", "F_ACC", "AP",
                  "mean_p_real", "mean_p_fake", "N_real", "N_fake"]
    with args.results_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults written to {args.results_csv}")


if __name__ == "__main__":
    main()
