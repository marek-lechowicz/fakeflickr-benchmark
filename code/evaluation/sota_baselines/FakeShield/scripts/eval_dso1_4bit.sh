#!/bin/bash
set -e

# DSO-1 evaluation under 4-bit quantization for BOTH modules,
# replicating the exact precision used in the FakeFlickr evaluation
# (scripts/eval_fakeflickr_full.sh). Purpose: verify that the DSO-1
# sanity-check result (mIoU ~0.37 at 8/16-bit) holds at 4-bit, closing
# the precision confound between the sanity check and the FakeFlickr runs.

cd "$(dirname "$0")/.."

WEIGHT_PATH=./weight/fakeshield-v1-22b

QUESTION_JSONL=./playground/dso1_question.jsonl
DTE_FDM_OUTPUT=./playground/dso1_dte_fdm_4bit.jsonl
MFLM_OUTPUT=./playground/dso1_mflm_output_4bit

mkdir -p "$MFLM_OUTPUT"

echo "==== Step 1: DTE-FDM Detection (4-bit) ===="
.venv/bin/pip install -q transformers==4.37.2 > /dev/null 2>&1
CUDA_VISIBLE_DEVICES=0 \
BNB_CUDA_VERSION=118 \
LD_LIBRARY_PATH=$PWD/.venv/lib/python3.9/site-packages/nvidia/cusparse/lib:$PWD/.venv/lib/python3.9/site-packages/nvidia/cublas/lib:$PWD/.venv/lib/python3.9/site-packages/nvidia/cuda_runtime/lib:$LD_LIBRARY_PATH \
.venv/bin/python ./DTE-FDM/llava/eval/model_vqa.py \
    --model-path ${WEIGHT_PATH}/DTE-FDM \
    --DTG-path ${WEIGHT_PATH}/DTG.pth \
    --question-file "$QUESTION_JSONL" \
    --image-folder / \
    --answers-file "$DTE_FDM_OUTPUT" \
    --load-4bit

echo "==== Step 2: MFLM Localization (4-bit) ===="
.venv/bin/pip install -q transformers==4.28.0 > /dev/null 2>&1
CUDA_VISIBLE_DEVICES=0 \
BNB_CUDA_VERSION=118 \
LD_LIBRARY_PATH=$PWD/.venv/lib/python3.9/site-packages/nvidia/cusparse/lib:$PWD/.venv/lib/python3.9/site-packages/nvidia/cublas/lib:$PWD/.venv/lib/python3.9/site-packages/nvidia/cuda_runtime/lib:$LD_LIBRARY_PATH \
.venv/bin/python ./MFLM/test.py \
    --version ${WEIGHT_PATH}/MFLM \
    --DTE-FDM-output "$DTE_FDM_OUTPUT" \
    --MFLM-output "$MFLM_OUTPUT" \
    --load-4bit

echo "==== Step 3: Metrics ===="
.venv/bin/python scripts/calculate_metrics_dso1.py \
    --question-jsonl "$QUESTION_JSONL" \
    --dte-output "$DTE_FDM_OUTPUT" \
    --mflm-dir "$MFLM_OUTPUT" \
    --invert-gt-mask | tee DSO_results_4bit.txt

echo "Done. Results in DSO_results_4bit.txt"