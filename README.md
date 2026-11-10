# act-mini

ACT (Action Chunking Transformer, [Zhao et al. 2023](https://arxiv.org/abs/2304.13705)) in one file of JAX/Flax.
It trains on LeRobot-format (v3.0) datasets from the Hugging Face Hub. The default dataset is the ALOHA
sim cube-transfer task: `lerobot/aloha_sim_transfer_cube_human`.

## Setup

```bash
uv sync --extra cuda      # Linux + NVIDIA GPU
uv sync                   # CPU only (e.g. macOS)
```

## Train

```bash
uv run python act.py --out-dir runs/transfer_cube --cache-dir /var/tmp/$USER/act-mini
```

- The first run downloads the dataset (~70 MB) and decodes the video once into a uint8 cache.
  That's 20,000 frames × 480×640×3, about 18 GB, stored under `--cache-dir`. Later runs reuse it.
- The ResNet18 backbone starts from torchvision's ImageNet weights (`timm/resnet18.tv_in1k`).
- The defaults match LeRobot's ACT: batch 8, lr 1e-5, chunk 100, KL weight 10, 100k steps.
- A checkpoint is saved to `<out-dir>/checkpoint.msgpack` every 5k steps. Continue a run with `--resume`.
- Quick test: `--episodes 2 --steps 20 --log-every 5`.

## Log to Weights & Biases

```bash
export WANDB_API_KEY=...        # or keep it in .wandb_key (gitignored) and: export WANDB_API_KEY=$(cat .wandb_key)
uv run python act.py --out-dir runs/transfer_cube --wandb-project act-mini
```

## Evaluate in sim

```bash
uv sync --extra cuda --extra sim
MUJOCO_GL=egl uv run python eval.py --run-dir runs/transfer_cube --episodes 50                     # action chunking
MUJOCO_GL=egl uv run python eval.py --run-dir runs/transfer_cube --episodes 50 \
    --n-action-steps 1 --temporal-ensemble 0.01                                                    # temporal ensembling
```

Watch it live in the MuJoCo viewer (macOS needs `mjpython`), or save MP4s:

```bash
.venv/bin/mjpython eval.py --run-dir runs/transfer_cube --episodes 5 --viewer
python eval.py --run-dir runs/transfer_cube --episodes 10 --video 3        # -> runs/transfer_cube/videos/*.mp4
```

The script rolls the policy out in `gym_aloha` (400-step episodes) and reports the success rate. Results go to
`<run-dir>/eval_*.json`, and into the training run's wandb summary if you pass `--wandb-project`.

## Use a trained policy

```python
from act import load_policy
predict = load_policy("runs/transfer_cube")
actions = predict(state, [top_image])   # state (B, 14) raw, image (B, 480, 640, 3) uint8 -> (B, 100, 14) raw actions
```

## Layout

The model, data and training are all in `act.py`. `eval.py` is the optional sim rollout:

- **data:** parquet + AV1 video → normalized state/action arrays and a memory-mapped frame cache, sampled with
  padded action chunks
- **model:** ResNet18 (frozen BN) → transformer encoder (latent, state and image tokens) → decoder with 100 learned
  queries → action head. A CVAE encoder over (state, action chunk) is used during training only.
- **training:** masked L1 + 10·KL, AdamW, grad clip 10, jitted train step
