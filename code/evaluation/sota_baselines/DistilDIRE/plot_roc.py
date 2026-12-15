"""Generate ROC plots for DistilDIRE on FakeFlickr and save them to the repo.

For each preprocessing protocol (distildire / fakeflickr) this produces one figure
overlaying a ROC curve per generator (real vs fake), with AUC in the legend. Real-image
predictions are computed once per (protocol, real-source) and reused.

Run with the eval interpreter:
    /absolute/path/to/venv/bin/python plot_roc.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from test_fake_flickr import (  # noqa: E402
    DEFAULT_CKPT_URL,
    DEFAULT_GENERATORS,
    PREPROCESSORS,
    RESCALED_REAL_GENS,
    ensure_ckpt,
    list_test_images,
    load_adm,
    load_classifier,
    predict_paths,
    read_test_ids,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-root", type=Path,
                   default=Path("/absolute/path/to/FakeFlickr/data/fake-flickr"))
    p.add_argument("--test-split", type=Path,
                   default=Path("/absolute/path/to/FakeFlickr/data/flickr30k_entities/test.txt"))
    p.add_argument("--generators", nargs="+", default=DEFAULT_GENERATORS)
    p.add_argument("--num-samples", type=int, default=100,
                   help="Number of real and fake test images per generator/source.")
    p.add_argument("--protocols", nargs="+", choices=list(PREPROCESSORS.keys()),
                   default=list(PREPROCESSORS.keys()))
    p.add_argument("--ckpt", type=Path,
                   default=REPO_ROOT / "models" / "imagenet-distil-dire-11e.pth")
    p.add_argument("--ckpt-url", default=DEFAULT_CKPT_URL)
    p.add_argument("--diffusion-ckpt", type=Path,
                   default=REPO_ROOT / "models" / "256x256-adm.pt")
    p.add_argument("--variant", choices=["DistilDIRE", "DistilDIREOnlyEPS"], default="DistilDIRE")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "results" / "roc")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.diffusion_ckpt.is_file():
        raise FileNotFoundError(f"--diffusion-ckpt not found: {args.diffusion_ckpt}")
    ensure_ckpt(args.ckpt, args.ckpt_url)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    test_ids = read_test_ids(args.test_split)[: args.num_samples]
    real_sources = sorted({("real_rescaled" if g in RESCALED_REAL_GENS else "real")
                           for g in args.generators})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading ADM diffusion model from {args.diffusion_ckpt}")
    adm_model, diffusion, adm_args = load_adm(args.diffusion_ckpt)
    print(f"Loading DistilDIRE classifier ({args.variant}) from {args.ckpt}")
    model = load_classifier(args.variant, args.ckpt, device)

    def run(paths, pre, desc):
        return predict_paths(model, adm_model, diffusion, adm_args, args.variant,
                             paths, pre, device, args.batch_size, desc)

    for protocol in args.protocols:
        pre = PREPROCESSORS[protocol]
        print(f"\n########## protocol: {protocol} ##########")

        real_probs = {}
        for rn in real_sources:
            paths = list_test_images(args.dataset_root / rn, test_ids)
            real_probs[rn] = run(paths, pre, f"[{protocol}] reals/{rn}")

        fig, ax = plt.subplots(figsize=(7, 7))
        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6, label="chance")
        for gen in args.generators:
            rn = "real_rescaled" if gen in RESCALED_REAL_GENS else "real"
            paths = list_test_images(args.dataset_root / "generated" / gen / "img", test_ids)
            fake_probs = run(paths, pre, f"[{protocol}] {gen}")

            y_true = np.array([0] * len(real_probs[rn]) + [1] * len(fake_probs))
            y_prob = np.array(real_probs[rn] + fake_probs)
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            auc = roc_auc_score(y_true, y_prob)
            ax.plot(fpr, tpr, lw=1.6, label=f"{gen} (AUC={auc:.3f})")
            print(f"  {gen}: AUC={auc:.3f}")

        ax.set_xlabel("False Positive Rate (real called fake)")
        ax.set_ylabel("True Positive Rate (fake called fake)")
        ax.set_title(f"DistilDIRE ROC on FakeFlickr — {protocol} protocol\n"
                     f"({args.variant}, N={len(test_ids)}/class)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        out = args.out_dir / f"roc_{protocol}.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"  saved {out}")

    print(f"\nROC plots written to {args.out_dir}")


if __name__ == "__main__":
    main()
