#!/bin/bash
# Evaluates each "LOTA (Trained)" checkpoint used in the main results table, one
# generator at a time, each into its own output directory. test.py's output
# filename is keyed only by generator name, so each invocation gets a separate
# --save_path to keep per-generator results in separate files.
#
# Usage: ./eval_trained_per_generator.sh
set -euo pipefail

declare -A CHOICES=(
  [flux_1_dev]="1 0 0 0 0 0 0 0"
  [flux_fill_flux_1_dev]="0 1 0 0 0 0 0 0"
  [flux_fill_real_rescaled]="0 0 1 0 0 0 0 0"
  [flux_fill_sd_3_5_large]="0 0 0 1 0 0 0 0"
  [sd_1_5]="0 0 0 0 1 0 0 0"
  [sd_3_5_large]="0 0 0 0 0 1 0 0"
  [sdxl_turbo]="0 0 0 0 0 0 1 0"
  [z_image_turbo]="0 0 0 0 0 0 0 1"
)

for gen in "${!CHOICES[@]}"; do
  mkdir -p "results_paired_check/${gen}"
  echo "=== ${gen} (choices=${CHOICES[$gen]}) ==="
  ./.venv/bin/python test.py \
    --choices ${CHOICES[$gen]} \
    --real_source real \
    --load "results/train_on_${gen}__vs__real/Network_best.pth" \
    --save_path "results_paired_check/${gen}"
done
