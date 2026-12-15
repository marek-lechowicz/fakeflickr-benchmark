"""Sanity-check DistilDIRE against its own training domain: ImageNet reals vs.
diffusion fakes, instead of FakeFlickr's Flickr30k reals.

On FakeFlickr, DistilDIRE (imagenet-distil-dire-11e.pth) gets R_ACC ~0.001-0.03:
it calls almost every real *Flickr* photo "fake". diagnose_bias.py already showed
this isn't a threshold or format-shortcut issue (AUC~0.40, format-invariant). The
remaining hypothesis is that the checkpoint's "real" concept is specifically
ImageNet reals (its training domain), and Flickr30k photos are simply
out-of-distribution for it.

This script tests that hypothesis directly by running the exact same model /
eps-computation code (imported from test_fake_flickr.py) on a small sample of
real ImageNet validation images and diffusion-generated fakes (ADM and Stable
Diffusion v1), both drawn from the DIRE paper's own "DiffusionForensics"
benchmark -- i.e. the checkpoint's actual training-adjacent domain.

Data: data/imagenet_sanity/{real,adm,sdv1}/ -- 50 images each, extracted from the
DiffusionForensics benchmark's images/test/imagenet/{real,adm,sdv1}.tar
(fetch the benchmark with download_rec_share.py in this directory)

Run with the eval interpreter (has torch+cuda, matches what produced
data/results/fake_flickr_distildire.csv and diagnose_bias_distildire.csv):

    CUDA_VISIBLE_DEVICES=0 /absolute/path/to/venv/bin/python sanity_check_imagenet.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from test_fake_flickr import (  # noqa: E402
    load_adm, load_classifier, predict_paths, compute_metrics, preprocess_distildire,
)

CKPT = REPO_ROOT / "models" / "imagenet-distil-dire-11e.pth"
DIFFUSION_CKPT = REPO_ROOT / "models" / "256x256-adm.pt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=REPO_ROOT / "data" / "imagenet_sanity",
                   help="Directory with real/, adm/, sdv1/ subfolders (50 images each by default; "
                        "point at data/imagenet_full for the full 5000/5000/10000 pool).")
    p.add_argument("--results-csv", type=Path,
                   default=REPO_ROOT / "data" / "results" / "imagenet_sanity_distildire.csv")
    p.add_argument("--batch-size", type=int, default=8,
                   help="No speedup observed above 8 in testing (per-image diffusion compute "
                        "bound, not batching-overhead bound); raising it risks CUDA OOM on a "
                        "shared GPU.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda")
    if not args.data_root.is_dir():
        raise FileNotFoundError(f"{args.data_root} not found -- see this file's docstring for how it was built.")

    print("Loading ADM diffusion model...")
    adm_model, diffusion, adm_args = load_adm(DIFFUSION_CKPT)
    print("Loading DistilDIRE classifier...")
    model = load_classifier("DistilDIRE", CKPT, device)

    real_paths = sorted((args.data_root / "real").iterdir())
    real_probs = predict_paths(model, adm_model, diffusion, adm_args, "DistilDIRE",
                                real_paths, preprocess_distildire, device,
                                batch_size=args.batch_size, desc="reals (imagenet)")
    print(f"reals: {len(real_paths)}")

    rows = []
    for fake_name in ("adm", "sdv1"):
        fake_paths = sorted((args.data_root / fake_name).iterdir())
        fake_probs = predict_paths(model, adm_model, diffusion, adm_args, "DistilDIRE",
                                    fake_paths, preprocess_distildire, device,
                                    batch_size=args.batch_size, desc=f"fakes ({fake_name})")
        metrics = compute_metrics(real_probs, fake_probs)
        print(f"\n=== ImageNet-real vs {fake_name}-fake ===")
        for k, v in metrics.items():
            print(f"  {k}: {v}")
        rows.append({"fake_generator": fake_name, **metrics})

    args.results_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.results_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["fake_generator", "ACC", "AP", "R_ACC", "F_ACC", "N_real", "N_fake"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults written to {args.results_csv}")


if __name__ == "__main__":
    main()
