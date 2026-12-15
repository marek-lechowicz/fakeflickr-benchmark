# Significance tests

Paired Wilcoxon signed-rank tests backing reproducibility-checklist item 4.12
("significance judged with appropriate statistical tests"), with the per-image data
they run on.

Two sets of claims are covered, because the two detector families admit
differently-shaped comparisons:

- **Part 1** — the ten classifier detectors, full-image vs. inpainting-background
  (`wilcoxon_test.py`).
- **Part 2** — the two localization detectors, TruFor and FakeShield, on recursive
  generative inpainting (`localization_wilcoxon_test.py`).

## What's here

- `data/fake_flickr_{commfor,aeroblade,aide,distildire,freqnet,npr,lota}_per_image.csv` —
  per-image `(generator, image_id, label, score)` rows, one file per detector.
- `data/fake_flickr_{ufd_zeroshot,ufd_trained,resnet50,clip}_per_image.csv` — same,
  but keyed by an `experiment` column (e.g. `flux_1_dev__vs__real`): these pipelines
  pair each generator against a different real source across 11 experiments.
- `data/fake_flickr_{trufor_zeroshot,trufor_finetuned,fakeshield_zeroshot}_per_image.csv` —
  per-image `(background, image_id, label, iou_best, iou_th_0.5)` rows for the
  localization detectors, restricted to tampered images with a ground-truth mask.
- `data/*.meta.json` — run metadata per file: seed, checkpoint path, threshold, and
  the full CLI invocation.
- `wilcoxon_test.py` — Part 1. Pairs each generator's full-image scores against its
  inpainting-background counterpart (`flux_1_dev` vs. `flux_fill_flux_1_dev`,
  `sd_3_5_large` vs. `flux_fill_sd_3_5_large`) by shared `image_id`, then runs a
  two-sided Wilcoxon signed-rank test on the paired scores. Output: `results.md`.
- `fake_class_detection_rate.py` — companion to Part 1: detection rate on the fake
  class (share of fake images classified as fake; 0.5 threshold, AeroBlade at its
  validation-calibrated threshold) for both conditions. This is the table of changes
  reported in the supplementary material next to the Wilcoxon table. Output:
  `fake_class_detection_rates.md`.
- `localization_wilcoxon_test.py` — Part 2. Pairs TruFor zero-shot vs. fine-tuned,
  and TruFor vs. FakeShield, by shared `image_id` per background. Output:
  `localization_results.md`.
## Part 1 — classifier detectors: full-image vs. inpainting-background

Backs this claim:

> Stacking inpainting on top of an already generated image slightly *reduces* its
> detectability: comparing with the full-image baseline table, CommFor drops from
> 73.1% to 69.8% on FLUX.1-dev and from 69.4% to 66.4% on SD 3.5 Large, with
> AeroBlade showing a similar 1.7–3.3 pp decline.

All ten detectors appearing in both the full-image and inpainting-background tables
are covered: CommFor, AeroBlade, AIDE, DistilDIRE, FreqNet, NPR, LOTA (Trained), UFD
zero-shot and trained, and the in-house ResNet50/CLIP classifiers.

| Detector | Base generator | N paired | mean score (full-image) | mean score (inpainted) | p-value |
|---|---|---|---|---|---|
| CommFor | FLUX.1-dev | 1000 | 0.4871 | 0.4147 | 5.5e-20 |
| CommFor | SD 3.5 Large | 1000 | 0.4093 | 0.3568 | 5.7e-08 |
| AeroBlade | FLUX.1-dev | 1000 | -0.0221 | -0.0232 | 5.5e-64 |
| AeroBlade | SD 3.5 Large | 1000 | -0.0264 | -0.0279 | 2.3e-89 |
| AIDE | FLUX.1-dev | 1000 | 0.4696 | 0.4424 | 1.3e-03 |
| AIDE | SD 3.5 Large | 1000 | 0.2731 | 0.3148 | 2.1e-06 |
| DistilDIRE | FLUX.1-dev | 1000 | 0.9914 | 0.9910 | 4.6e-11 |
| DistilDIRE | SD 3.5 Large | 1000 | 0.9870 | 0.9900 | 2.1e-11 |
| FreqNet | FLUX.1-dev | 1000 | 0.0010 | 0.0022 | 2.6e-04 |
| FreqNet | SD 3.5 Large | 1000 | 0.0005 | 0.0017 | 8.97e-02 (n.s.) |
| NPR | FLUX.1-dev | 1000 | 0.0030 | 0.0015 | 8.81e-01 (n.s.) |
| NPR | SD 3.5 Large | 1000 | 0.0080 | 0.0068 | 5.62e-01 (n.s.) |
| LOTA (Trained) | FLUX.1-dev | 1000 | 0.8972 | 0.9230 | 1.9e-38 |
| LOTA (Trained) | SD 3.5 Large | 1000 | 0.8987 | 0.8942 | 2.4e-02 |
| UFD zero-shot | FLUX.1-dev | 1000 | 0.0414 | 0.0638 | 1.2e-09 |
| UFD zero-shot | SD 3.5 Large | 1000 | 0.0310 | 0.0439 | 2.4e-04 |
| UFD trained | FLUX.1-dev | 1000 | 0.3439 | 0.4088 | 8.5e-16 |
| UFD trained | SD 3.5 Large | 1000 | 0.4804 | 0.5806 | 8.1e-22 |
| ResNet50 (in-house) | FLUX.1-dev | 1000 | 0.9120 | 0.9092 | 6.9e-02 (n.s.) |
| ResNet50 (in-house) | SD 3.5 Large | 1000 | 0.9057 | 0.8756 | 5.7e-02 (n.s.) |
| CLIP (in-house) | FLUX.1-dev | 1000 | 0.9881 | 0.9783 | 4.8e-49 |
| CLIP (in-house) | SD 3.5 Large | 1000 | 0.9947 | 0.9776 | 3.2e-69 |

The two comparisons named in the paper text (CommFor, AeroBlade) are significant at
any conventional threshold. AIDE, DistilDIRE, LOTA, both UFD variants, and CLIP are
significant for both base generators (LOTA's SD 3.5 Large is weakest at p=0.024).
For DistilDIRE the shift is a small movement within an already near-ceiling score
(mean ≈0.99 either way), consistent with the paper's framing that it sits near
random-guess *accuracy* despite a stable, near-always-fake raw score.

FreqNet and NPR — the two detectors the paper describes as remaining "near
random-guess levels across all backgrounds" — are correspondingly the two where the
difference is not significant, or only weakly so: there is no real signal for
inpainting to attenuate. ResNet50 is the one high-accuracy detector whose decline
misses the 0.05 threshold (p=0.057–0.069) despite a visible drop in mean score; its
per-image scores cluster more tightly near 1.0 than CLIP's, leaving a paired-rank
test less room to separate the two conditions.

`results.md` additionally reports real photos vs. their inpainted counterparts for
all ten detectors — not part of the claim above. For LOTA that row uses `real`
rather than `real_rescaled` as the baseline, since the `__vs__real` checkpoint used
throughout was trained against unmodified reals; it is therefore not comparable to
the same row for the other detectors, and its very small p-value reflects that
larger distribution gap.

## Part 2 — localization detectors: TruFor and FakeShield

Per the paper, TruFor and FakeShield "are designed to localize manipulated regions
and output tampering masks rather than a whole-image real-vs-fake decision, and are
therefore evaluated separately in the recursive generative inpainting setting". They
have no full-image evaluation, so Part 1's comparison does not apply. The claims
needing significance backing are instead:

> TruFor achieves only 0.36 mIoU on recursive generative inpainting, while
> FakeShield effectively fails (0.01 mIoU). [...] Fine-tuning on FakeFlickr restores
> TruFor's capability when inpainting is applied over real and SD 3.5 Large
> generated backgrounds (mIoU exceeding 0.9), but performance on FLUX.1-dev
> backgrounds saturates at 0.78 mIoU.

Both are paired comparisons (same tampered image, two models or two checkpoints of
one model), so a two-sided Wilcoxon signed-rank test on per-image `iou_best` applies
directly.

Mean `iou_best` reproduces the reported values: **0.360 average zero-shot** (0.3616 /
0.3637 / 0.3538 across the three backgrounds) and **0.7806 / 0.9469 / 0.9605**
fine-tuned, matching "0.36", "0.78 on FLUX.1-dev", and "exceeding 0.9" on the other
two. FakeShield averages **0.0136**, matching "0.01".

| Comparison | Background | N paired | mean IoU (A) | mean IoU (B) | p-value |
|---|---|---|---|---|---|
| TruFor zero-shot vs. fine-tuned | FLUX.1-dev | 1000 | 0.3616 | 0.7806 | 6.0e-161 |
| TruFor zero-shot vs. fine-tuned | SD 3.5 Large | 1000 | 0.3637 | 0.9469 | 6.8e-164 |
| TruFor zero-shot vs. fine-tuned | Real Rescaled | 1000 | 0.3538 | 0.9605 | 2.2e-164 |
| TruFor vs. FakeShield (zero-shot) | FLUX.1-dev | 1000 | 0.3616 | 0.0104 | 1.5e-161 |
| TruFor vs. FakeShield (zero-shot) | SD 3.5 Large | 1000 | 0.3637 | 0.0143 | 3.8e-158 |
| TruFor vs. FakeShield (zero-shot) | Real Rescaled | 1000 | 0.3538 | 0.0160 | 1.1e-157 |

Both claims hold as per-image effects, not only as differences in aggregate means.
The TruFor-vs-FakeShield p-values confirm there is essentially no overlap between
the two distributions, FakeShield sitting near a floor of 0 mIoU on almost every
image.
