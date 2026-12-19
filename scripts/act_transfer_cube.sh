#!/usr/bin/env bash
set -eo pipefail
cd ~/sarayu/jax-policies
export WANDB_API_KEY=$(cat .wandb_key)
.venv/bin/python act.py --out-dir runs/transfer_cube --cache-dir /var/tmp/sarayu/act-mini --wandb-project act-mini --resume
.venv/bin/python eval.py --run-dir runs/transfer_cube --episodes 50 --wandb-project act-mini
.venv/bin/python eval.py --run-dir runs/transfer_cube --episodes 50 --n-action-steps 1 --temporal-ensemble 0.01 --wandb-project act-mini
echo "ALL DONE"
