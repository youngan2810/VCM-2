#!/usr/bin/env bash
set -euo pipefail

# Change only DATASET for your environment.
DATASET="${DATASET:-/path/to/vimeo_septuplet}"

torchrun --standalone --nproc_per_node=2 train_base.py \
  --dataset "$DATASET" \
  --epochs 30 \
  --batch_size 4 \
  --p_frames 5 \
  --crop_size 256 \
  --learning_rate 1e-6 \
  --lambda_min 1 \
  --lambda_max 64 \
  --min_epochs 10 \
  --patience 5 \
  --overfit_patience 3 \
  --max_val_sequences 128 \
  --output_dir runs/random_qp_lambda_1_64
