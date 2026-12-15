# FakeFlickr

Code for **FakeFlickr: A Paired Benchmark for AI-Generated Image Detection with Recursive Generative Inpainting** (AAAI-27).

Marek Lechowicz, Jacek Mańdziuk

- **Paper (arXiv):** link will be added once the preprint is online
- **Dataset:** https://huggingface.co/datasets/marek-lechowicz/FakeFlickr

> **This repository will be expanded.** It currently holds the code submitted to AAAI-27 with the paper and a quickstart example for the dataset. Cleaned-up, documented pipelines for generation and evaluation, model checkpoints, and the extended version of the paper will follow.

## Overview

FakeFlickr pairs 31,783 real Flickr30k photographs with 349,613 fully generated or locally edited images. Every synthetic image shares its scene with a real photograph (the same five Flickr30k captions), so detectors cannot rely on content to separate the classes.

| Group | Subsets |
|---|---|
| Real | `real` (original Flickr30k photos), `real_rescaled` (Lanczos-upscaled) |
| Text-to-image | `flux_1_dev`, `sd_1_5`, `sd_3_5_large`, `sdxl_turbo`, `z_image_turbo` |
| Inpainting (FLUX.1-Fill) | `flux_fill_real_rescaled`, `flux_fill_flux_1_dev`, `flux_fill_sd_3_5_large` |
| Inpainting (SDXL-Inpainting) | `sdxl_inpaint_real_rescaled`, `sdxl_inpaint_flux_1_dev`, `sdxl_inpaint_sd_3_5_large` |

Inpainted subsets edit one Flickr30k Entities phrase per image (e.g., "cards" → "dice") on a real or a fully generated base. Inpainting on a generated base (*recursive generative inpainting*) adds exactly one generative stage, and every edit can be compared with its exact unedited base. Splits follow Flickr30k Entities (29,783 train / 1,000 val / 1,000 test). The dataset card on Hugging Face describes the files, metadata, masks, and licenses in detail.

## Quickstart

The dataset is gated: accept its terms on the [dataset page](https://huggingface.co/datasets/marek-lechowicz/FakeFlickr) and log in with `hf auth login`.

```bash
pip install huggingface_hub pillow numpy pandas scikit-learn
python examples/quickstart.py --generator sdxl_turbo --editor flux_fill --base sd_3_5_large
```

The script downloads the test split of the chosen subsets (about 3 GB for the defaults), pairs images by their Flickr30k id, and evaluates a toy detector on two tasks:

```
full image: sdxl_turbo vs real                     pairs=1000  AUC=0.939  AP=0.922
edit vs base: flux_fill_sd_3_5_large vs sd_3_5_large pairs=1000  AUC=0.432  AP=0.462
```

A trivial smoothness score separates generated images from real photographs, but not an edit from its own base. Replace `score_image` in the script with your detector.

Loading a single subset with 🤗 Datasets:

```python
from datasets import load_dataset

edits = load_dataset("marek-lechowicz/FakeFlickr", "flux_fill_flux_1_dev", split="test")
print(edits[0]["__key__"], edits[0]["png"].size)   # Flickr30k id, PIL image
```

## Code submitted to AAAI-27

`code/` holds the code submitted with the paper, unchanged except for its README:

| Paper element | Where to look |
|---|---|
| Dataset construction, generation hyperparameters | `code/generation/` (`src/`, `inpainting/`, `config/generation_config.yaml`) |
| Full-image and inpainting detection baselines | `code/evaluation/detection/`, `code/evaluation/sota_baselines/` |
| Dataset quality metrics, frequency analysis | `code/evaluation/quality_assessment/` (incl. `fft_analysis/`) |
| Paired-design validation (mirror vs. distinct) | `code/evaluation/semantics/` |
| Wilcoxon significance tests in the supplement | `code/significance_tests/` (scripts, per-image data, reports) |

Every module implementing something described in the paper has a header docstring naming the relevant section or table. Input and output locations are `ALL_CAPS` constants with `/absolute/path/to/...` placeholders at the top of each script; set them to your copy of the data. `code/evaluation/sota_baselines/` contains only the files we added or modified in forks of ten published detectors; its README lists each upstream repository and base commit.

## License

- Code in this repository: MIT (see `LICENSE`), except files under `code/evaluation/sota_baselines/` taken from or based on upstream projects, which remain under the licenses of those projects.
- Dataset: generated and edited images CC BY-NC 4.0, masks and annotations CC BY 4.0, real photographs under the Flickr30k terms of use (see the dataset card).

## Citation

```bibtex
@inproceedings{lechowicz2027fakeflickr,
  title     = {FakeFlickr: A Paired Benchmark for AI-Generated Image Detection with Recursive Generative Inpainting},
  author    = {Lechowicz, Marek and Ma{\'n}dziuk, Jacek},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
