#!/usr/bin/env bash
# Diffusion Policy on ABC-130k "throw bottles in bin" (same data as ACT's runs/abc_bottles_v2).
#   tmux new -s dp-abc 'bash scripts/dp_abc_bottles.sh'
set -euo pipefail
cd ~/sarayu/jax-policies
export WANDB_API_KEY=$(cat .wandb_key)
mkdir -p runs/dp_abc_bottles
.venv/bin/python diffusion.py --out-dir runs/dp_abc_bottles \
    --abc-dir /mnt/data1/sra/sarayu/abc/data --workers 12 \
    --steps 100000 --batch-size 64 --val-every 2000 --val-batches 16 --resume \
    --wandb-project act-mini --wandb-name dp-abc-bottles 2>&1 | tee -a runs/dp_abc_bottles/train.log
