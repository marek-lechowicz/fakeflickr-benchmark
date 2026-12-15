"""Explain AEROBLADE's per-generator ranking on FakeFlickr via image complexity.

Companion analysis to ``test_fake_flickr.py``. For every staged *test* directory
(the resized 512x512, JPEG-q90 images the detector actually sees) it reports:

  * fine-texture statistics of the staged images: mean JPEG file size,
    Laplacian variance (variance of the 3x3 Laplacian response on grayscale),
    and mean log-magnitude of the mid (0.25-0.5 Nyquist) and high
    (0.5-1.0 Nyquist) FFT bands;
  * AEROBLADE score statistics: mean max-over-AEs score, the fraction of
    images for which each autoencoder attains the max, the Pearson correlation
    between the score and the staged file size, and per-AE average precision
    against the shared reals;
  * ACC / F_ACC joined from the evaluation CSV produced by
    ``test_fake_flickr.py`` (if present).

Reconstruction distances are read from the joblib cache populated by
``test_fake_flickr.py`` (``cache/`` is resolved relative to the repo root, so
this script chdirs there). If the cache is cold this would recompute LPIPS on
GPU; run ``test_fake_flickr.py`` first.

Key findings on FakeFlickr (see the paper appendix "AeroBlade Score Analysis"):
the JPEG/resize equalization largely erases the autoencoder-identity signal
(SD2 wins the max for ~90-100% of images in every subset, reals included), and
the residual score measures image smoothness -- corr(score, file size) is about
-0.70 -- which is why smooth FLUX.1-dev/SDXL-Turbo outputs are easy to flag
while grainy SD 1.5 outputs, matching the reals' texture level, are not.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from aeroblade.high_level_funcs import compute_distances  # noqa: E402

from test_fake_flickr import (  # noqa: E402
    DEFAULT_GENERATORS,
    DEFAULT_REPO_IDS,
    RESCALED_REAL_GENS,
)

AE_SHORT = {
    "CompVis/stable-diffusion-v1-1": "SD1",
    "sd2-community/stable-diffusion-2-base": "SD2",
    "kandinsky-community/kandinsky-2-1": "KAND",
}


def laplacian_var(gray: np.ndarray) -> float:
    """Variance of the 3x3 Laplacian response (interior pixels)."""
    c = gray[1:-1, 1:-1]
    lap = (
        gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4 * c
    )
    return float(lap.var())


def complexity_stats(dirpath: Path) -> pd.DataFrame:
    """Per-file complexity measures for one staged directory."""
    r = None
    rows = []
    for f in tqdm(sorted(dirpath.iterdir()), desc=f"  complexity {dirpath.name}",
                  leave=False):
        gray = np.asarray(Image.open(f).convert("L"), dtype=np.float64)
        if r is None:
            yy, xx = np.mgrid[: gray.shape[0], : gray.shape[1]]
            r = np.hypot(xx - gray.shape[1] // 2, yy - gray.shape[0] // 2)
            n = min(gray.shape) // 2
            mid = (r >= 0.25 * n) & (r < 0.5 * n)
            high = (r >= 0.5 * n) & (r < n)
        mag = np.fft.fftshift(np.abs(np.fft.fft2(gray)))
        rows.append(
            {
                "file": f.name,
                "size_kB": f.stat().st_size / 1024.0,
                "lapl_var": laplacian_var(gray),
                "logF_mid": float(np.log(mag[mid] + 1e-8).mean()),
                "logF_high": float(np.log(mag[high] + 1e-8).mean()),
            }
        )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--generators", nargs="+", default=DEFAULT_GENERATORS)
    p.add_argument("--work-dir", type=Path,
                   default=REPO_ROOT / "data" / "fake_flickr",
                   help="Work dir of test_fake_flickr.py (staged images + "
                        "reconstructions).")
    p.add_argument("--eval-csv", type=Path,
                   default=REPO_ROOT / "data" / "results"
                   / "fake_flickr_aeroblade_valcal.csv",
                   help="Eval CSV to join ACC/F_ACC from (optional).")
    p.add_argument("--results-csv", type=Path,
                   default=REPO_ROOT / "data" / "results"
                   / "fake_flickr_aeroblade_analysis.csv")
    p.add_argument("--repo-ids", nargs="+", default=DEFAULT_REPO_IDS)
    p.add_argument("--distance-metric", default="lpips_vgg_2")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=1)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    # The joblib cache in aeroblade.distances lives at the relative path
    # "cache", so distance lookups only hit when run from the repo root.
    os.chdir(REPO_ROOT)

    stage_root = args.work_dir / "stage"
    real_sources = {
        ("real_rescaled" if g in RESCALED_REAL_GENS else "real")
        for g in args.generators
    }
    real_dirs = {rn: stage_root / f"_shared_{rn}" for rn in sorted(real_sources)}
    fake_dirs = {g: stage_root / g for g in args.generators}
    all_dirs = {f"real ({rn})": d for rn, d in real_dirs.items()}
    all_dirs.update(fake_dirs)
    for name, d in all_dirs.items():
        if not d.is_dir():
            raise FileNotFoundError(
                f"Staged dir for {name} not found: {d} -- run test_fake_flickr.py "
                "first (staging + reconstruction cache are reused here).")

    print(f"Loading cached distances for {len(all_dirs)} staged dirs ...")
    distances = compute_distances(
        dirs=list(all_dirs.values()),
        transforms=["clean"],
        repo_ids=args.repo_ids,
        distance_metrics=[args.distance_metric],
        amount=None,
        reconstruction_root=args.work_dir / "reconstructions",
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    sel = distances[distances.distance_metric == args.distance_metric].copy()
    sel["distance"] = sel.distance.astype(float)
    sel["ae"] = sel.repo_id.map(lambda r: AE_SHORT.get(r, r))
    piv = sel.pivot_table(index=["dir", "file"], columns="ae", values="distance")
    ae_cols = [AE_SHORT.get(r, r) for r in args.repo_ids]
    piv["argmax"] = piv[ae_cols].idxmax(axis=1)

    eval_metrics = {}
    if args.eval_csv.is_file():
        with args.eval_csv.open() as f:
            for row in csv.DictReader(f):
                eval_metrics[row["generator"]] = row

    rows = []
    pooled_size, pooled_score = [], []
    for name, d in all_dirs.items():
        comp = complexity_stats(d)
        sc = piv.loc[str(d)]
        merged = comp.merge(
            sc.reset_index().rename(columns={"max": "score"}), on="file"
        )
        pooled_size += list(merged.size_kB)
        pooled_score += list(merged.score)
        row = {
            "subset": name,
            "n": len(merged),
            "size_kB": merged.size_kB.mean(),
            "lapl_var": merged.lapl_var.mean(),
            "logF_mid": merged.logF_mid.mean(),
            "logF_high": merged.logF_high.mean(),
            "score_mean": merged.score.mean(),
            "corr_size_score": np.corrcoef(merged.size_kB, merged.score)[0, 1],
        }
        for ae in ae_cols:
            row[f"win_{ae}"] = (merged.argmax == ae).mean()
        if name in fake_dirs:
            rn = "real_rescaled" if name in RESCALED_REAL_GENS else "real"
            real_sc = piv.loc[str(real_dirs[rn])]
            y = np.r_[np.zeros(len(real_sc)), np.ones(len(sc))]
            for col in ae_cols + ["max"]:
                row[f"AP_{col}"] = average_precision_score(
                    y, np.r_[real_sc[col], sc[col]]
                )
            if name in eval_metrics:
                row["ACC"] = float(eval_metrics[name]["ACC"])
                row["F_ACC"] = float(eval_metrics[name]["F_ACC"])
        rows.append(row)

    out = pd.DataFrame(rows).set_index("subset")
    pooled_corr = float(np.corrcoef(pooled_size, pooled_score)[0, 1])

    pd.set_option("display.width", 250)
    cols_main = ["n", "size_kB", "lapl_var", "score_mean", "corr_size_score",
                 "F_ACC"]
    cols_main = [c for c in cols_main if c in out.columns]
    print("\n=== Complexity vs AeroBlade score (staged test images) ===")
    print(out[cols_main].round(3).to_string())
    print(f"\npooled corr(size_kB, score) over all subsets: {pooled_corr:.3f}")
    win_ap = [c for c in out.columns if c.startswith(("win_", "AP_"))]
    print("\n=== AE win rates (share of images where AE attains the max) "
          "and per-AE AP vs shared reals ===")
    print(out[win_ap].round(3).to_string())

    args.results_csv.parent.mkdir(parents=True, exist_ok=True)
    out.round(6).to_csv(args.results_csv)
    print(f"\nFull table written to {args.results_csv}")


if __name__ == "__main__":
    main()
