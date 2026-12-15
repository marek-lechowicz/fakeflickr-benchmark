# Wilcoxon signed-rank test: full-image vs. inpainting-background scores

## CommFor

| Base generator | N paired | mean score (full) | mean score (inpainted) | W | p-value (two-sided) |
|---|---|---|---|---|---|
| FLUX.1-dev | 1000 | 0.4871 | 0.4147 | 166629.5 | 5.522e-20 |
| SD 3.5 Large | 1000 | 0.4093 | 0.3568 | 200659.0 | 5.688e-08 |
| Real (rescaled) [bonus: not in main claim] | 1000 | 0.0338 | 0.0450 | 232875.0 | 5.718e-02 |

## AeroBlade

| Base generator | N paired | mean score (full) | mean score (inpainted) | W | p-value (two-sided) |
|---|---|---|---|---|---|
| FLUX.1-dev | 1000 | -0.0221 | -0.0232 | 95971.5 | 5.535e-64 |
| SD 3.5 Large | 1000 | -0.0264 | -0.0279 | 66918.0 | 2.307e-89 |
| Real (rescaled) [bonus: not in main claim] | 1000 | -0.0361 | -0.0368 | 165801.0 | 6.575e-18 |

## AIDE

| Base generator | N paired | mean score (full) | mean score (inpainted) | W | p-value (two-sided) |
|---|---|---|---|---|---|
| FLUX.1-dev | 1000 | 0.4696 | 0.4424 | 220022.0 | 1.332e-03 |
| SD 3.5 Large | 1000 | 0.2731 | 0.3148 | 206521.5 | 2.148e-06 |
| Real (rescaled) [bonus: not in main claim] | 1000 | 0.1689 | 0.1638 | 229593.5 | 3.990e-02 |

## DistilDIRE

| Base generator | N paired | mean score (full) | mean score (inpainted) | W | p-value (two-sided) |
|---|---|---|---|---|---|
| FLUX.1-dev | 1000 | 0.9914 | 0.9910 | 190118.0 | 4.636e-11 |
| SD 3.5 Large | 1000 | 0.9870 | 0.9900 | 184592.0 | 2.110e-11 |
| Real (rescaled) [bonus: not in main claim] | 1000 | 0.9906 | 0.9880 | 218448.0 | 6.002e-04 |

## FreqNet

| Base generator | N paired | mean score (full) | mean score (inpainted) | W | p-value (two-sided) |
|---|---|---|---|---|---|
| FLUX.1-dev | 1000 | 0.0010 | 0.0022 | 216898.0 | 2.614e-04 |
| SD 3.5 Large | 1000 | 0.0005 | 0.0017 | 234746.0 | 8.968e-02 |
| Real (rescaled) [bonus: not in main claim] | 1000 | 0.0017 | 0.0018 | 240706.0 | 2.962e-01 |

## NPR

| Base generator | N paired | mean score (full) | mean score (inpainted) | W | p-value (two-sided) |
|---|---|---|---|---|---|
| FLUX.1-dev | 1000 | 0.0030 | 0.0015 | 120137.0 | 8.809e-01 |
| SD 3.5 Large | 1000 | 0.0080 | 0.0068 | 167607.0 | 5.616e-01 |
| Real (rescaled) [bonus: not in main claim] | 1000 | 0.0335 | 0.0280 | 129707.5 | 1.671e-03 |

## LOTA (Trained)

| Base generator | N paired | mean score (full) | mean score (inpainted) | W | p-value (two-sided) |
|---|---|---|---|---|---|
| FLUX.1-dev | 1000 | 0.8972 | 0.9230 | 131796.5 | 1.902e-38 |
| SD 3.5 Large | 1000 | 0.8987 | 0.8942 | 229665.0 | 2.424e-02 |
| Real (rescaled) [bonus: not in main claim] | 1000 | 0.1462 | 0.8865 | 739.0 | 3.049e-164 |

## UFD zero-shot

| Base generator | N paired | mean score (full) | mean score (inpainted) | W | p-value (two-sided) |
|---|---|---|---|---|---|
| FLUX.1-dev | 1000 | 0.0414 | 0.0638 | 194687.0 | 1.186e-09 |
| SD 3.5 Large | 1000 | 0.0310 | 0.0439 | 216744.0 | 2.448e-04 |
| Real (rescaled) [bonus: not in main claim] | 1000 | 0.0451 | 0.0611 | 204777.0 | 6.438e-07 |

## UFD trained

| Base generator | N paired | mean score (full) | mean score (inpainted) | W | p-value (two-sided) |
|---|---|---|---|---|---|
| FLUX.1-dev | 1000 | 0.3439 | 0.4088 | 176733.0 | 8.461e-16 |
| SD 3.5 Large | 1000 | 0.4804 | 0.5806 | 162559.0 | 8.083e-22 |
| Real (rescaled) [bonus: not in main claim] | 1000 | 0.1127 | 0.4095 | 13880.0 | 1.319e-147 |

## ResNet50 (in-house)

| Base generator | N paired | mean score (full) | mean score (inpainted) | W | p-value (two-sided) |
|---|---|---|---|---|---|
| FLUX.1-dev | 1000 | 0.9120 | 0.9092 | 233638.0 | 6.900e-02 |
| SD 3.5 Large | 1000 | 0.9057 | 0.8756 | 232881.0 | 5.727e-02 |
| Real (rescaled) [bonus: not in main claim] | 1000 | 0.4542 | 0.6027 | 68570.0 | 5.260e-88 |

## CLIP (in-house)

| Base generator | N paired | mean score (full) | mean score (inpainted) | W | p-value (two-sided) |
|---|---|---|---|---|---|
| FLUX.1-dev | 1000 | 0.9881 | 0.9783 | 70735.5 | 4.810e-49 |
| SD 3.5 Large | 1000 | 0.9947 | 0.9776 | 66666.0 | 3.214e-69 |
| Real (rescaled) [bonus: not in main claim] | 1000 | 0.3846 | 0.8679 | 4469.0 | 1.983e-159 |

