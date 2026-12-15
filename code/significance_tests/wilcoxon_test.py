"""Paired Wilcoxon signed-rank test: full-image vs. inpainting-background detection scores.

Backs the reproducibility-checklist item on significance testing (4.12) for the
specific claim in the main paper that CommFor and AeroBlade detection accuracy declines
when a generator's output is used as an inpainting background rather than shown
in full (73.1% -> 69.8% / 77.4% -> 75.7% for FLUX.1-dev, similarly for SD 3.5 Large).

For each detector and each base generator G with an inpainting counterpart
flux_fill_G, this pairs the per-image detection score of the *same underlying
photo* (same image_id) between:
  - the full-image condition:   generator == G,           label == 1 (fake)
  - the inpainting condition:   generator == flux_fill_G,  label == 1 (fake)
and runs a two-sided Wilcoxon signed-rank test on the paired differences.

Data: data/fake_flickr_{commfor,aeroblade}_per_image.csv, produced by
evaluation/sota_baselines/{Community-Forensics,aeroblade}/test_fake_flickr_paired.py;
the aggregate accuracies match the numbers reported in the paper.
"""

from __future__ import annotations

import csv
from pathlib import Path

from scipy.stats import wilcoxon

DATA_DIR = Path(__file__).resolve().parent / "data"

DETECTORS = {
    "CommFor": DATA_DIR / "fake_flickr_commfor_per_image.csv",
    "AeroBlade": DATA_DIR / "fake_flickr_aeroblade_per_image.csv",
    "AIDE": DATA_DIR / "fake_flickr_aide_per_image.csv",
    "DistilDIRE": DATA_DIR / "fake_flickr_distildire_per_image.csv",
    "FreqNet": DATA_DIR / "fake_flickr_freqnet_per_image.csv",
    "NPR": DATA_DIR / "fake_flickr_npr_per_image.csv",
    "LOTA (Trained)": DATA_DIR / "fake_flickr_lota_per_image.csv",
}

# UFD's (and the in-house ResNet50/CLIP's) per-image CSVs use an "experiment"
# column (e.g. "flux_1_dev__vs__real") rather than a plain "generator" column,
# since the same generator can be paired against different real sources --
# handled by a separate loader below.
UFD_DETECTORS = {
    "UFD zero-shot": DATA_DIR / "fake_flickr_ufd_zeroshot_per_image.csv",
    "UFD trained": DATA_DIR / "fake_flickr_ufd_trained_per_image.csv",
    "ResNet50 (in-house)": DATA_DIR / "fake_flickr_resnet50_per_image.csv",
    "CLIP (in-house)": DATA_DIR / "fake_flickr_clip_per_image.csv",
}

# (base generator, inpainting-background generator, label for report)
PAIRS = [
    ("flux_1_dev", "flux_fill_flux_1_dev", "FLUX.1-dev"),
    ("sd_3_5_large", "flux_fill_sd_3_5_large", "SD 3.5 Large"),
    ("real_rescaled", "flux_fill_real_rescaled", "Real (rescaled) [bonus: not in main claim]"),
]


def load_scores(path: Path) -> dict[str, dict[str, float]]:
    """Return {generator: {image_id: score}} for label==1 (fake) rows.

    ``real_rescaled`` is not itself an evaluated generator in these CSVs (it's a
    real-image source), so its "scores" are instead the label==0 rows scored
    under whichever generator shares that real source (here flux_fill_real_rescaled's
    own real half, since real images aren't restaged per generator name).
    """
    by_gen_fake: dict[str, dict[str, float]] = {}
    by_gen_real: dict[str, dict[str, float]] = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            gen = row["generator"]
            img_id = row["image_id"]
            score = float(row["score"])
            label = int(row["label"])
            target = by_gen_fake if label == 1 else by_gen_real
            target.setdefault(gen, {})[img_id] = score
    # Expose the shared real pool under the pseudo-generator name "real_rescaled".
    if "flux_fill_real_rescaled" in by_gen_real:
        by_gen_fake["real_rescaled"] = by_gen_real["flux_fill_real_rescaled"]
    return by_gen_fake


def load_scores_ufd(path: Path) -> dict[str, dict[str, float]]:
    """Like load_scores, but keyed by the bare generator name extracted from an
    "<generator>__vs__<real_source>" experiment column, restricted to the
    "__vs__real" (matched-real) experiments -- the same convention the other
    detectors use -- plus the real_rescaled bonus pair via
    "flux_fill_real_rescaled__vs__real_rescaled"'s own label==0 rows.
    """
    by_gen_fake: dict[str, dict[str, float]] = {}
    real_rescaled_label0: dict[str, float] = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            exp = row["experiment"]
            img_id = row["image_id"]
            score = float(row["score"])
            label = int(row["label"])
            if exp == "flux_fill_real_rescaled__vs__real_rescaled" and label == 0:
                real_rescaled_label0[img_id] = score
            if not exp.endswith("__vs__real"):
                continue
            gen = exp[: -len("__vs__real")]
            if label == 1:
                by_gen_fake.setdefault(gen, {})[img_id] = score
    if real_rescaled_label0:
        by_gen_fake["real_rescaled"] = real_rescaled_label0
    return by_gen_fake


def paired_diffs(scores: dict[str, dict[str, float]], gen_a: str, gen_b: str) -> tuple[list[str], list[float], list[float]]:
    a, b = scores.get(gen_a, {}), scores.get(gen_b, {})
    common = sorted(set(a) & set(b))
    if not common:
        return [], [], []
    return common, [a[i] for i in common], [b[i] for i in common]


def main() -> None:
    report_lines = []
    report_lines.append("# Wilcoxon signed-rank test: full-image vs. inpainting-background scores\n")

    all_detectors = [(name, path, load_scores) for name, path in DETECTORS.items()]
    all_detectors += [(name, path, load_scores_ufd) for name, path in UFD_DETECTORS.items()]

    for detector, csv_path, loader in all_detectors:
        if not csv_path.is_file():
            report_lines.append(f"## {detector}: DATA MISSING ({csv_path})\n")
            continue
        scores = loader(csv_path)
        report_lines.append(f"## {detector}\n")
        report_lines.append("| Base generator | N paired | mean score (full) | mean score (inpainted) | W | p-value (two-sided) |")
        report_lines.append("|---|---|---|---|---|---|")

        for gen_a, gen_b, label in PAIRS:
            ids, scores_a, scores_b = paired_diffs(scores, gen_a, gen_b)
            if not ids:
                report_lines.append(f"| {label} | 0 | -- | -- | -- | no matching image_ids |")
                continue
            diffs = [x - y for x, y in zip(scores_a, scores_b)]
            if all(d == 0 for d in diffs):
                report_lines.append(f"| {label} | {len(ids)} | {sum(scores_a)/len(scores_a):.4f} | "
                                     f"{sum(scores_b)/len(scores_b):.4f} | -- | all differences zero |")
                continue
            stat, p = wilcoxon(scores_a, scores_b, alternative="two-sided")
            report_lines.append(
                f"| {label} | {len(ids)} | {sum(scores_a)/len(scores_a):.4f} | "
                f"{sum(scores_b)/len(scores_b):.4f} | {stat:.1f} | {p:.3e} |"
            )
        report_lines.append("")

    report = "\n".join(report_lines)
    print(report)
    out_path = Path(__file__).resolve().parent / "results.md"
    out_path.write_text(report + "\n")
    print(f"\nWritten to {out_path}")


if __name__ == "__main__":
    main()
