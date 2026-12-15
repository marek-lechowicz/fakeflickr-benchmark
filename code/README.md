# FakeFlickr — Code

The code submitted to AAAI-27 as part of the Code and Data Supplement, unchanged except for this
README. The full dataset is on Hugging Face: https://huggingface.co/datasets/marek-lechowicz/FakeFlickr
(see the top-level `README.md` of this repository).

The code is drawn from two development repositories: the main pipeline repo (generation plus our own
detector training/analysis code) and a set of forks of published SOTA detectors adapted to run on
FakeFlickr.

Every module that implements something described in the paper carries a header docstring naming the
relevant section or table, so a file can be traced back to the claim it supports. Three categories are
exempt: files under `evaluation/sota_baselines/` taken from the upstream projects unchanged (they keep
their original headers as attribution), helper scripts, and unit tests.

## Layout

- **`generation/`** — builds the FakeFlickr dataset itself: per-model text-to-image wrappers
  (`src/generators.py`), batch orchestration (`src/main.py`), the entity-grounded
  inpainting pipeline (`inpainting/`), and dataset assembly/QA (`data_prep/`). Generation
  hyperparameters live in `config/generation_config.yaml`.
- **`evaluation/`** — everything used to score detectors: our ResNet50/CLIP classifier pipeline
  (`detection/`), the paired-design validation (`semantics/`), the dataset quality metrics
  (`quality_assessment/`), and per-baseline adaptations of ten published detectors
  (`sota_baselines/`).
- **`significance_tests/`** — paired Wilcoxon signed-rank tests backing the paper's claims, plus the
  per-image data they run on.

Every subdirectory that needs one has its own README. `evaluation/sota_baselines/README.md` lists, for every baseline,
the upstream repository and the base commit it was forked from — only the files we added or modified
are included here, not full copies of third-party codebases.

## Not included

- The SLURM/cluster launchers used to run generation at scale. They only do job submission,
  environment setup and data staging around the entry points in this supplement, and are specific to the
  HPC environment the dataset was generated on. Nothing in the pipeline requires SLURM — the same
  entry points run locally:

  ```bash
  python generation/src/main.py --config generation/config/generation_config.yaml
  ```
- Generated images, masks, and per-image generation metadata: these are in the released dataset
  (https://huggingface.co/datasets/marek-lechowicz/FakeFlickr). Model checkpoints, wandb run logs, and
  result CSVs beyond `significance_tests/data/` are not included.

## Environment notes

There is no single dependency pin beyond `generation/conda_environment.yaml` and
`generation/requirements.txt`; each SOTA baseline needs its own upstream environment (see the
`requirements.txt`/env files in the respective upstream repositories listed in
`evaluation/sota_baselines/README.md`).

