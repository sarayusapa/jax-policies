#!/usr/bin/env bash
# ABC throw-bottles, run 2: train/ (2467 eps) vs val/ (133 eps), val loss every 2k steps,
# batch 32 (4x run 1) for 200k steps = 6.4M samples (~3.4 passes; run 1 saw 0.4).
set -eo pipefail
cd ~/sarayu/jax-policies
export WANDB_API_KEY=$(cat .wandb_key)
.venv/bin/python act.py --abc-dir /mnt/data1/sra/sarayu/abc/data --workers 12 --out-dir runs/abc_bottles_v2 \
  --batch-size 32 --steps 200000 --val-every 2000 --val-batches 64 \
  --wandb-project act-mini --wandb-name abc-throw-bottles-v2 --resume
echo "ALL DONE"
