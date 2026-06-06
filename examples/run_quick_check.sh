#!/usr/bin/env bash
set -euo pipefail

python scripts/run_sctrans.py \
  --dataset-dir dataset/baron \
  --output-root results_sctrans_quick \
  --seeds 4 \
  --fractions 0.1 \
  --sub-len 512 \
  --n-splits 3 \
  --n-epochs 3
