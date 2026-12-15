"""Diagnose why DistilDIRE labels almost everything "fake" on FakeFlickr.

On FakeFlickr the imagenet-distil-dire checkpoint gives F_ACC~1.0 but R_ACC~0.1: it calls
real photos fake with high confidence. This script checks *why* by separating two questions:

  * Does the model rank fakes above reals at all?  -> ROC-AUC / AP (separability).
  * Is 0.5 just the wrong operating point?         -> ACC at thresholds 0.5, 0.2 (the repo's
                                                       own serving threshold), and the
                                                       Youden-optimal threshold.

If AUC > 0.5 while every probability is bunched near 1.0 and the best-threshold accuracy is
far above acc@0.5, the failure is calibration/threshold collapse under domain shift (the
public checkpoint was trained on ImageNet reals vs diffusion fakes), not a bug in the eval
pipeline (which reproduces training: img in [-1,1] + eps, no ImageNet normalization).

Run with the eval interpreter:
    /absolute/path/to/venv/bin/python diagnose_bias.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    roc_auc_score,
    roc_curve,
)

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from test_fake_flickr import (  # noqa: E402
    DEFAULT_CKPT_URL,
    PREPROCESSORS,
    RESCALED_REAL_GENS,
    ensure_ckpt,
    list_test_images,
    load_adm,
    load_classifier,
    predict_paths,
    read_test_ids,
)


def dist_stats(probs: list[float]) -> dict[str, float]:
    a = np.array(probs)
    return {
        "mean": float(a.mean()), "std": float(a.std()),
        "min": float(a.min()), "p25": float(np.percentile(a, 25)),
        "median": float(np.median(a)), "p75": float(np.percentile(a, 75)),
        "max": float(a.max()),
    }


def acc_at(y_true: np.ndarray, y_prob: np.ndarray, thr: float) -> tuple[float, float, float]:
    pred = y_prob >= thr
    acc = float(accuracy_score(y_true, pred))
    r_acc = float(accuracy_score(y_true[y_true == 0], pred[y_true == 0]))
    f_acc = float(accuracy_score(y_true[y_true == 1], pred[y_true == 1]))
    return acc, r_acc, f_acc


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-root", type=Path,
                   default=Path("/absolute/path/to/FakeFlickr/data/fake-flickr"))
    p.add_argument("--test-split", type=Path,
                   default=Path("/absolute/path/to/FakeFlickr/data/flickr30k_entities/test.txt"))
    p.add_argument("--generator", default="sd_1_5")
    p.add_argument("--num-samples", type=int, default=50)
    p.add_argument("--protocols", nargs="+", choices=list(PREPROCESSORS.keys()),
                   default=list(PREPROCESSORS.keys()))
    p.add_argument("--ckpt", type=Path,
                   default=REPO_ROOT / "models" / "imagenet-distil-dire-11e.pth")
    p.add_argument("--ckpt-url", default=DEFAULT_CKPT_URL)
    p.add_argument("--diffusion-ckpt", type=Path,
                   default=REPO_ROOT / "models" / "256x256-adm.pt")
    p.add_argument("--variant", choices=["DistilDIRE", "DistilDIREOnlyEPS"], default="DistilDIRE")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--results-csv", type=Path,
                   default=REPO_ROOT / "data" / "results" / "diagnose_bias_distildire.csv")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.diffusion_ckpt.is_file():
        raise FileNotFoundError(f"--diffusion-ckpt not found: {args.diffusion_ckpt}")
    ensure_ckpt(args.ckpt, args.ckpt_url)

    rn = "real_rescaled" if args.generator in RESCALED_REAL_GENS else "real"
    test_ids = read_test_ids(args.test_split)[: args.num_samples]
    real_paths = list_test_images(args.dataset_root / rn, test_ids)
    fake_paths = list_test_images(args.dataset_root / "generated" / args.generator / "img", test_ids)
    print(f"Diagnosing generator={args.generator} (real={rn}): "
          f"{len(real_paths)} real, {len(fake_paths)} fake")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading ADM diffusion model from {args.diffusion_ckpt}")
    adm_model, diffusion, adm_args = load_adm(args.diffusion_ckpt)
    print(f"Loading DistilDIRE classifier ({args.variant}) from {args.ckpt}")
    model = load_classifier(args.variant, args.ckpt, device)

    rows: list[dict] = []
    for protocol in args.protocols:
        pre = PREPROCESSORS[protocol]
        real_probs = predict_paths(model, adm_model, diffusion, adm_args, args.variant,
                                   real_paths, pre, device, args.batch_size, f"[{protocol}] real")
        fake_probs = predict_paths(model, adm_model, diffusion, adm_args, args.variant,
                                   fake_paths, pre, device, args.batch_size, f"[{protocol}] fake")

        y_true = np.array([0] * len(real_probs) + [1] * len(fake_probs))
        y_prob = np.array(real_probs + fake_probs)

        rstats, fstats = dist_stats(real_probs), dist_stats(fake_probs)
        auc = float(roc_auc_score(y_true, y_prob))
        ap = float(average_precision_score(y_true, y_prob))

        # Youden-optimal threshold from the ROC curve.
        fpr, tpr, thr = roc_curve(y_true, y_prob)
        best_thr = float(thr[int(np.argmax(tpr - fpr))])

        print(f"\n########## protocol: {protocol} ##########")
        print("  prob distribution (fake-probability):")
        print(f"    {'':6}{'mean':>7}{'std':>7}{'min':>7}{'p25':>7}{'med':>7}{'p75':>7}{'max':>7}")
        for name, s in (("real", rstats), ("fake", fstats)):
            print(f"    {name:6}{s['mean']:7.3f}{s['std']:7.3f}{s['min']:7.3f}"
                  f"{s['p25']:7.3f}{s['median']:7.3f}{s['p75']:7.3f}{s['max']:7.3f}")
        print(f"  separability: ROC-AUC={auc:.3f}  AP={ap:.3f}")
        print(f"  {'threshold':>18} {'ACC':>6} {'R_ACC':>6} {'F_ACC':>6}")
        for label, t in (("0.5 (eval)", 0.5), ("0.2 (serving)", 0.2), (f"{best_thr:.3f} (Youden)", best_thr)):
            acc, r_acc, f_acc = acc_at(y_true, y_prob, t)
            print(f"  {label:>18} {acc:6.3f} {r_acc:6.3f} {f_acc:6.3f}")

        acc05 = acc_at(y_true, y_prob, 0.5)[0]
        accbest = acc_at(y_true, y_prob, best_thr)[0]
        if auc < 0.55:
            verdict = f"AUC={auc:.2f} ~ chance -> little discriminative signal on this domain"
        elif accbest - acc05 >= 0.15:
            verdict = (f"AUC={auc:.2f} but median p_real={rstats['median']:.2f} -> separable yet "
                       f"MISCALIBRATED (acc {acc05:.2f}@0.5 -> {accbest:.2f}@{best_thr:.2f}): "
                       f"domain-shift threshold collapse, not an eval bug")
        else:
            verdict = f"AUC={auc:.2f}; threshold retuning gives limited gain ({acc05:.2f}->{accbest:.2f})"
        print(f"  -> {verdict}")

        for name, probs, s in (("real", real_probs, rstats), ("fake", fake_probs, fstats)):
            rows.append({
                "protocol": protocol, "class": name,
                "mean": s["mean"], "std": s["std"], "p25": s["p25"],
                "median": s["median"], "p75": s["p75"],
                "roc_auc": auc, "ap": ap,
                "acc@0.5": acc05, "acc@0.2": acc_at(y_true, y_prob, 0.2)[0],
                "best_thr": best_thr, "acc@best": accbest,
            })

    args.results_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["protocol", "class", "mean", "std", "p25", "median", "p75",
                  "roc_auc", "ap", "acc@0.5", "acc@0.2", "best_thr", "acc@best"]
    with args.results_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults written to {args.results_csv}")


if __name__ == "__main__":
    main()
