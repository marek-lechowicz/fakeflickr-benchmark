# SOTA baseline adaptations

Each baseline below is a fork of a published detector's repository. Only the files we added or
modified to run it on FakeFlickr are kept here — **not** the upstream codebase. To reproduce, clone the
upstream repo at the listed base commit and overlay the files from the corresponding subdirectory here
(paths are given relative to the upstream repo root).

| Method | Upstream repo | Base commit |
|---|---|---|
| aeroblade | `jonasricker/aeroblade` | `50fc2b22c929fdc481757adc4bc81bf98d36f9fc` |
| AIDE | `shilinyan99/AIDE` | `6725b710d5c437ab2f59792908ce0377dfc907de` |
| Community-Forensics | `JeongsooP/Community-Forensics` | `ee5b71d43db0f3779e1edd64ee927b13f2dd6ad4` |
| DistilDIRE | `miraflow/DistilDIRE` | `5de48cf255411b3f47833822e0afec32b2d66e61` |
| FakeShield | `zhipeixu/FakeShield` | `b22717d7d524cbf617b8841d488d1edf56ceb7f3` |
| FreqNet-DeepfakeDetection | `chuangchuangtan/FreqNet-DeepfakeDetection` | `2c6bd020cda1c0001e7a7d30ebd2dd5c55b5a8b6` |
| LOTA | `hongsong-wang/LOTA` | `487bb02dfc93df3c2538e9b97bd05f146c6a52cc` |
| NPR-DeepfakeDetection | `chuangchuangtan/NPR-DeepfakeDetection` | `781ced3f7ca2cdc69ec9dd4ef27e8d0b3c07752a` |
| TruFor | `grip-unina/TruFor` | `ae54475df6f41a491d7615100feb19263dec13f7` |
| UniversalFakeDetect (UFD) | `Yuheng-Li/UniversalFakeDetect` | `76a0e3e60a8a06458707a625d269ba815a2e5919` |

Each baseline's own `requirements.txt`/environment file (in the upstream repo) is needed to run it —
not duplicated here.

Files kept here unchanged from upstream retain their original author and copyright headers as
attribution, and do not follow this supplement's convention of naming the relevant paper section in a
header docstring. That convention applies to the files we wrote or substantially rewrote.

## What was run, per method

- **aeroblade** — zero-shot reconstruction-error scoring on FakeFlickr (`test_fake_flickr.py`), scores
  aggregated in `analyze_fake_flickr_scores.py`.
- **AIDE** — zero-shot evaluation using the authors' pretrained checkpoints (GenImage/ProGAN/SD1.4
  variants) (`test_fake_flickr.py`).
- **Community-Forensics** — zero-shot evaluation with the pretrained community ensemble
  (`test_fake_flickr.py`/`.sh`).
- **DistilDIRE** — zero-shot evaluation (`test_fake_flickr.py`); `sanity_check_imagenet.py` reproduces
  the paper's ImageNet result on samples from the DiffusionForensics benchmark
  (`download_rec_share.py` downloads it from the DIRE authors' share);
  `check_format_shortcut.py`/`diagnose_bias.py`/`plot_roc.py` investigate a format-shortcut bias.
- **FakeShield** — localization/detection on FakeFlickr and the DSO-1 sanity-check set. Modified
  `DTE-FDM`/`MFLM` vendor files add 4-bit/8-bit quantized loading support; `scripts/` holds JSONL
  preparation (`prepare_fakeflickr_jsonl.py`, `prepare_dso1_jsonl.py`), evaluation drivers
  (`eval_fakeflickr_full.sh`, `eval_dso1.sh`, `eval_dso1_4bit.sh`, `run_all_evals.sh`), the
  precision-ablation study (`build_ablation_subset.py`, `ablation_8bit_vs_fp16.sh`,
  `compare_ablation.py`), and metrics scoring (`calculate_metrics.py`, `calculate_metrics_dso1.py`,
  `compute_metrics.py`).
- **FreqNet-DeepfakeDetection** — `sanity_check_progan.py` reproduces the paper on ProGAN;
  `test_fake_flickr.py` runs zero-shot on FakeFlickr.
- **LOTA** — fine-tuned/retrained on the FakeFlickr training split (modified `config.py`, `loader.py`,
  `train.py`, `test.py`) plus a cross-generator experiment sweep (`cross_experiment_pipeline.py`).
- **NPR-DeepfakeDetection** — `sanity_check_progan.py` reproduces the paper on ProGAN;
  `test_fake_flickr.py` runs zero-shot on FakeFlickr.
- **TruFor** — both zero-shot (`evaluate_trufor_zero_shot.py`) and finetuned-on-FakeFlickr
  (`evaluate_trufor_finetuned.py`, `train_fakeflickr.sh`, modified `train.py`) evaluation, plus the
  DSO-1 sanity check (`evaluate_trufor_dso1_sanity.py`) and dataset/list generation
  (`dataset_FakeFlickr.py`, modified `dataset/data_core.py`, `generate_fakeflickr_lists.py`).
  `save_visualizations.py` is a supporting utility.
- **UniversalFakeDetect (UFD)** — zero-shot (`experiment_zero_shot.py`), trained-on-FakeFlickr
  (`train_on_fake_flickr.py`, modified `train.py`/`validate.py`/`networks/trainer.py`/
  `options/base_options.py`), and cross-generator evaluation (`cross_evaluate_fake_flickr.py`,
  `evaluate_on_fake_flickr.py`).

## Significance-test patches

`test_fake_flickr_paired.py` (aeroblade, AIDE, Community-Forensics, DistilDIRE,
FreqNet-DeepfakeDetection, NPR-DeepfakeDetection), `LOTA/eval_trained_per_generator.sh`, and
`UniversalFakeDetect/validate_paired.py` are additive variants of the scripts above
that also persist per-image `(id, label, score)` rows instead of only the aggregate
metrics, needed to pair images across the full-image and inpainting-background
tables for the paired Wilcoxon significance test backing reproducibility-checklist
item 4.12. See `../../significance_tests/` in this supplement for the resulting data
and results. All patches
write to new output paths — none overwrite the original scripts' results.
