# Wilcoxon signed-rank test: localization detectors (recursive inpainting)

## TruFor: zero-shot vs. fine-tuned

| Background | N paired | mean IoU (zero-shot) | mean IoU (fine-tuned) | W | p-value (two-sided) |
|---|---|---|---|---|---|
| FLUX.1-dev | 1000 | 0.3616 | 0.7806 | 2003.0 | 6.028e-161 |
| SD 3.5 Large | 1000 | 0.3637 | 0.9469 | 3.0 | 6.768e-164 |
| Real Rescaled | 1000 | 0.3538 | 0.9605 | 1.0 | 2.181e-164 |

## Zero-shot: TruFor vs. FakeShield

| Background | N paired | mean IoU (TruFor) | mean IoU (FakeShield) | W | p-value (two-sided) |
|---|---|---|---|---|---|
| FLUX.1-dev | 1000 | 0.3616 | 0.0104 | 2827.0 | 1.540e-161 |
| SD 3.5 Large | 1000 | 0.3637 | 0.0143 | 5472.0 | 3.796e-158 |
| Real Rescaled | 1000 | 0.3538 | 0.0160 | 5844.0 | 1.131e-157 |

## Summary
Both claims in the text are confirmed as statistically robust, not just aggregate-mean artifacts: fine-tuning improves TruFor's per-image IoU significantly on every background, and TruFor's zero-shot per-image IoU is significantly higher than FakeShield's on every background (FakeShield is close to a floor of 0 on nearly every image, so this comparison is expected to be overwhelming).
