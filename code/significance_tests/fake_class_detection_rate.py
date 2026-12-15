"""Fake-class detection rates: full-image vs. inpainting-background.

Backs the supplementary-material table that accompanies the Wilcoxon
signed-rank tests (wilcoxon_test.py): for every classifier detector and
each base generator with an inpainting counterpart, this reports the
share of fake images classified as fake (detection rate on the fake
class) in the full-image and the inpainting-background condition, and
the change in percentage points. Unlike the accuracies in the main
text's tables, the real class is excluded, so the sign of each change
is directly comparable with the direction of the rank test, which
operates on the same fake-image scores.

Thresholds: 0.5 for all detectors except AeroBlade, whose scores are
negative reconstruction distances compared against the global threshold
calibrated on the validation split (read from its meta.json).

Output: fake_class_detection_rates.md
"""

from __future__ import annotations

import json
from pathlib import Path

from wilcoxon_test import (
    DATA_DIR,
    DETECTORS,
    UFD_DETECTORS,
    PAIRS,
    load_scores,
    load_scores_ufd,
    paired_diffs,
)

DEFAULT_THRESHOLD = 0.5


def aeroblade_threshold() -> float:
    meta = json.loads((DATA_DIR / "fake_flickr_aeroblade_per_image.meta.json").read_text())
    return float(meta["global_threshold"])


def main() -> None:
    thresholds = {"AeroBlade": aeroblade_threshold()}
    lines = ["# Fake-class detection rate: full-image vs. inpainting-background\n"]
    lines.append("| Detector | Base generator | N paired | detection rate (full) | detection rate (inpainted) | change (pp) |")
    lines.append("|---|---|---|---|---|---|")

    all_detectors = [(name, path, load_scores) for name, path in DETECTORS.items()]
    all_detectors += [(name, path, load_scores_ufd) for name, path in UFD_DETECTORS.items()]

    for detector, csv_path, loader in all_detectors:
        if not csv_path.is_file():
            lines.append(f"| {detector} | DATA MISSING ({csv_path}) | -- | -- | -- | -- |")
            continue
        scores = loader(csv_path)
        th = thresholds.get(detector, DEFAULT_THRESHOLD)
        for gen_a, gen_b, label in PAIRS:
            if gen_a == "real_rescaled":
                # The bonus real-vs-inpainted pair has no fake full-image condition.
                continue
            ids, scores_a, scores_b = paired_diffs(scores, gen_a, gen_b)
            if not ids:
                lines.append(f"| {detector} | {label} | 0 | -- | -- | no matching image_ids |")
                continue
            rate_a = 100.0 * sum(s > th for s in scores_a) / len(ids)
            rate_b = 100.0 * sum(s > th for s in scores_b) / len(ids)
            lines.append(
                f"| {detector} | {label} | {len(ids)} | {rate_a:.1f}% | {rate_b:.1f}% | {rate_b - rate_a:+.1f} |"
            )

    out = Path(__file__).resolve().parent / "fake_class_detection_rates.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
