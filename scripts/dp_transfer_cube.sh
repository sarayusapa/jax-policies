#!/usr/bin/env bash
# Diffusion Policy on ALOHA transfer-cube (same data as ACT's runs/transfer_cube). Run inside tmux on the GPU box:
#   tmux new -s dp-cube 'bash scripts/dp_transfer_cube.sh'
set -euo pipefail
cd ~/sarayu/jax-policies
export WANDB_API_KEY=$(cat .wandb_key)
mkdir -p runs/dp_transfer_cube
.venv/bin/python diffusion.py --out-dir runs/dp_transfer_cube \
    --image-size 240x320 --cache-dir /mnt/data1/sra/sarayu/act-mini-cache \
    --steps 100000 --batch-size 64 --resume \
    --wandb-project act-mini --wandb-name dp-transfer-cube 2>&1 | tee -a runs/dp_transfer_cube/train.log
# then:  MUJOCO_GL=egl .venv/bin/python eval.py --run-dir runs/dp_transfer_cube --episodes 50
#        MUJOCO_GL=egl .venv/bin/python eval.py --run-dir runs/dp_transfer_cube --episodes 50 --sampler ddim --sampler-steps 10
