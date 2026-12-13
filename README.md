# FakeFlickr

Code for **FakeFlickr: A Paired Benchmark for AI-Generated Image Detection with Recursive Generative Inpainting** (AAAI-27).

Marek Lechowicz, Jacek Mańdziuk

- **Dataset:** https://huggingface.co/datasets/marek-lechowicz/FakeFlickr
- **Paper:** AAAI-27 (link will be added after publication)

## Overview

FakeFlickr pairs 31,783 real Flickr30k photographs with 349,613 fully generated or locally edited images. Every synthetic image shares its scene with a real photograph (the same five Flickr30k captions), so detectors cannot rely on content to separate the classes.

| Group | Subsets |
|---|---|
| Real | `real` (original Flickr30k photos), `real_rescaled` (Lanczos-upscaled) |
| Text-to-image | `flux_1_dev`, `sd_1_5`, `sd_3_5_large`, `sdxl_turbo`, `z_image_turbo` |
| Inpainting (FLUX.1-Fill) | `flux_fill_real_rescaled`, `flux_fill_flux_1_dev`, `flux_fill_sd_3_5_large` |
| Inpainting (SDXL-Inpainting) | `sdxl_inpaint_real_rescaled`, `sdxl_inpaint_flux_1_dev`, `sdxl_inpaint_sd_3_5_large` |

Inpainted subsets edit one Flickr30k Entities phrase per image (e.g., "cards" → "dice") on a real or a fully generated base. Inpainting on a generated base (*recursive generative inpainting*) adds exactly one generative stage, and every edit can be compared with its exact unedited base. Splits follow Flickr30k Entities (29,783 train / 1,000 val / 1,000 test).

## Loading the data

Images are stored as WebDataset shards, `data/<subset>/<split>-NNNNN.tar`; the key of each sample is the Flickr30k image id, which pairs images across subsets.

```python
from datasets import load_dataset

test = load_dataset("marek-lechowicz/FakeFlickr",
                    data_files={"test": "data/flux_fill_flux_1_dev/test-*.tar"},
                    split="test")
```

## Code

The generation, inpainting, and evaluation code will be added to this repository.

## License

- Code: MIT (see `LICENSE`)
- Masks and annotations: CC BY 4.0
- Generated and edited images: CC BY-NC 4.0
- Real photographs: Flickr30k terms of use (non-commercial research and educational use)

## Citation

```bibtex
@inproceedings{lechowicz2027fakeflickr,
  title     = {FakeFlickr: A Paired Benchmark for AI-Generated Image Detection with Recursive Generative Inpainting},
  author    = {Lechowicz, Marek and Ma{\'n}dziuk, Jacek},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
