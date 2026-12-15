#!/bin/bash
# Evaluate CommunityForensics on the FakeFlickr dataset (Flickr30k test split).
#
# Optional env vars:
#   HF_MODEL_REPO  - Hugging Face repo for the ViT classifier
#                    (default: OwensLab/commfor-model-384)
#   CKPT           - local checkpoint (.pt) overriding HF_MODEL_REPO
#   GPUS           - CUDA devices to expose (default: 0)
#   CONDA_ENV      - conda env to activate (skipped if empty)
#
# Debug:
#   DEBUG=1 ./test_fake_flickr.sh                -> 10 images / set
#   DEBUG=1 DEBUG_SAMPLES=5 ./test_fake_flickr.sh -> 5 images / set
set -euo pipefail

if [ -n "${CONDA_ENV:-}" ]; then
    eval "$(conda shell.bash hook)"
    conda activate "$CONDA_ENV"
fi

DATASET_ROOT="/absolute/path/to/FakeFlickr/data/fake-flickr"
TEST_SPLIT="/absolute/path/to/FakeFlickr/data/flickr30k_entities/test.txt"

HF_MODEL_REPO="${HF_MODEL_REPO:-OwensLab/commfor-model-224}"
GPUS="${GPUS:-0}"

MODEL_FLAGS=(--hf-model-repo "$HF_MODEL_REPO")
if [ -n "${CKPT:-}" ]; then
    MODEL_FLAGS=(--ckpt-path "$CKPT")
fi

DEBUG_FLAGS=()
if [ "${DEBUG:-0}" = "1" ]; then
    DEBUG_FLAGS+=(--debug --debug-samples "${DEBUG_SAMPLES:-10}")
fi

export CUDA_VISIBLE_DEVICES="$GPUS"

python test_fake_flickr.py \
    --dataset-root "$DATASET_ROOT" \
    --test-split "$TEST_SPLIT" \
    --work-dir data/fake_flickr \
    --results-csv data/results/fake_flickr_commfor.csv \
    "${MODEL_FLAGS[@]}" \
    "${DEBUG_FLAGS[@]}" \
    "$@"
