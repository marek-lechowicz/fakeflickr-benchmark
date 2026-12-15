# Evaluation

Code used to score detectors on FakeFlickr.

- **`detection/`** — our own ResNet50+CLIP AI-image classifier: training/eval pipeline
  (`scripts/resnet50_wandb_pipeline/`: `data.py`, `modeling.py`, `training.py`, `evaluation.py`,
  `experiment.py`, `config.py`, `wandb_config.py`, orchestrated via `main.py` /
  `run_resnet50_wandb_pipeline.py`) used for the mirror/distinct generalization study.
  `test_fake_flickr_paired.py` re-scores the trained classifiers per image across all eleven
  experiments, including the inpainting (localized-forgery) ones; `scripts/convert_to_jpgs.py`
  applies the JPEG format equalization used throughout the evaluation protocol.
- **`semantics/`** — the mirror-vs-distinct statistical analysis (`analyze_results.py`, two-sample
  t-test) referenced in the paper, with the per-run AUC matrices it runs on (`A/` = mirror, `B/` =
  distinct, three training runs each; see `mapping.txt`) and its output (`analysis.md`);
  `rename_folders.py` normalized the exported folder names before analysis.
- **`quality_assessment/`** — image-quality scoring used to sanity-check generation quality, not detector
  accuracy: CLIP score, FID, HPSv2, MUSIQ, inpainting-specific metrics, and a Fourier/spectral analysis
  (`fft_analysis/`). `analyze_results.py` aggregates the per-metric outputs.
- **`sota_baselines/`** — per-baseline adaptations of ten published detectors to run on FakeFlickr.
  See `sota_baselines/README.md` for the upstream repo + base commit for each, and what was actually run.

Only our own code is here — data, checkpoints, wandb run logs, and result CSVs/pickles are excluded,
except the small per-run AUC matrices in `semantics/A` and `semantics/B` that back the
mirror-vs-distinct t-test.
