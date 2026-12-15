# Fake-class detection rate: full-image vs. inpainting-background

| Detector | Base generator | N paired | detection rate (full) | detection rate (inpainted) | change (pp) |
|---|---|---|---|---|---|
| CommFor | FLUX.1-dev | 1000 | 47.6% | 41.0% | -6.6 |
| CommFor | SD 3.5 Large | 1000 | 40.2% | 34.2% | -6.0 |
| AeroBlade | FLUX.1-dev | 1000 | 81.9% | 78.5% | -3.4 |
| AeroBlade | SD 3.5 Large | 1000 | 64.0% | 57.5% | -6.5 |
| AIDE | FLUX.1-dev | 1000 | 43.8% | 39.5% | -4.3 |
| AIDE | SD 3.5 Large | 1000 | 16.7% | 22.1% | +5.4 |
| DistilDIRE | FLUX.1-dev | 1000 | 99.9% | 99.8% | -0.1 |
| DistilDIRE | SD 3.5 Large | 1000 | 99.8% | 99.8% | +0.0 |
| FreqNet | FLUX.1-dev | 1000 | 0.1% | 0.2% | +0.1 |
| FreqNet | SD 3.5 Large | 1000 | 0.1% | 0.2% | +0.1 |
| NPR | FLUX.1-dev | 1000 | 0.3% | 0.1% | -0.2 |
| NPR | SD 3.5 Large | 1000 | 0.8% | 0.7% | -0.1 |
| LOTA (Trained) | FLUX.1-dev | 1000 | 95.2% | 95.8% | +0.6 |
| LOTA (Trained) | SD 3.5 Large | 1000 | 95.2% | 94.9% | -0.3 |
| UFD zero-shot | FLUX.1-dev | 1000 | 2.3% | 3.9% | +1.6 |
| UFD zero-shot | SD 3.5 Large | 1000 | 1.3% | 2.4% | +1.1 |
| UFD trained | FLUX.1-dev | 1000 | 31.5% | 38.8% | +7.3 |
| UFD trained | SD 3.5 Large | 1000 | 48.2% | 59.3% | +11.1 |
| ResNet50 (in-house) | FLUX.1-dev | 1000 | 95.2% | 94.5% | -0.7 |
| ResNet50 (in-house) | SD 3.5 Large | 1000 | 95.1% | 91.6% | -3.5 |
| CLIP (in-house) | FLUX.1-dev | 1000 | 98.9% | 98.6% | -0.3 |
| CLIP (in-house) | SD 3.5 Large | 1000 | 99.7% | 98.5% | -1.2 |
