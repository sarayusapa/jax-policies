#!/usr/bin/env bash
set -eo pipefail
cd ~/sarayu/jax-policies
D=/mnt/data1/sra/sarayu/abc
until [ -f $D/done.txt ]; do sleep 30; done
grep -q EXTRACTED $D/done.txt
rm -rf $D/peek
export WANDB_API_KEY=$(cat .wandb_key)
.venv/bin/python act.py --abc-dir $D/data --workers 8 --out-dir runs/abc_bottles \
  --wandb-project act-mini --wandb-name abc-throw-bottles --resume
echo "ALL DONE"
