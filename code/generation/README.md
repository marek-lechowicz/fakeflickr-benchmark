# Generation

Code used to build the FakeFlickr dataset from Flickr30k source images.

- **`src/`** — core generation pipeline: `generators.py` (per-model text-to-image and FLUX.1-Fill
  inpainting wrappers), `main.py` (batch orchestration), `utils.py`. Driven by `config/generation_config.yaml`,
  which sets per-model steps/guidance/resolution and generation seeds (random base seed + image index,
  logged per image).
- **`config/generation_config.yaml`** — generation hyperparameters per model.
- **`tests/`** — unit tests for the generation pipeline (batch context, utils).
- **`inpainting/`** — the recursive/text-guided inpainting pipeline used for the localized-forgery subset:
  Flickr30k-Entities phrase selection and captioning (`select_phrases_complement.py`,
  `generate_captions_edits.py`), and segmentation mask generation via SAM (`get_segmentation_masks.py`,
  `get_segmentation_masks_ensemble.py`). The FLUX.1-Fill inpainting step itself lives in
  `src/generators.py` (`FluxFillGenerator`).
- **`data_prep/`** — dataset assembly and QA: mask dilation and empty-mask checks (`dilate_masks.py`,
  `find_empty_masks.py`, `check_empty_masks.py`), generation-log checking and deduplication
  (`check_generation_logs.py`, `deduplicate_logs.py`, `deduplicate_new_phrases.py`), caption
  preparation (`prepare_captions.py`), the rescaled-real variant used as an inpainting background
  (`rescale_real_images.py`), and output validation/visual sampling (`validate_generated.sh`,
  `visualize_comparison.py`, `copy_visual_sample.py`).
- **`conda_environment.yaml`, `requirements.txt`** — environment used for generation and for the
  in-house detector code under `evaluation/`.

The SLURM submission and data-staging scripts that ran this pipeline across multiple GPUs/nodes are
not part of the supplementary material: they only wrap the entry points in `src/` with job submission
and data staging for one specific HPC environment. Nothing here requires them — `src/main.py` runs
the same pipeline locally.

Note: the input and output locations here are literal paths, written as `/absolute/path/to/...`
placeholders — see the "Paths and placeholders" section of the supplement's top-level README.
