#!/usr/bin/env bash
set -eo pipefail
cd ~/sarayu/jax-policies
export WANDB_API_KEY=$(cat .wandb_key)
.venv/bin/python act.py --repo-id dobri420/pick-cube-so101-sim --cameras camera1,camera2 --image-size 120x160 \
  --out-dir runs/so101_pick --cache-dir /var/tmp/sarayu/act-mini --wandb-project act-mini --wandb-name so101-pick-cube --resume
echo "ALL DONE"
