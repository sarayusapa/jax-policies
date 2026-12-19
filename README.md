# jax-policies

Robot-learning policies from LeRobot, rewritten from scratch in JAX/Flax.

| Policy | Paper | Training | JAX port + guide |
|---|---|---|---|
| **ACT**: Action Chunking Transformer | [Zhao et al. 2023](https://arxiv.org/abs/2304.13705) | `act.py` | `learn/act/` |
| **Diffusion Policy** | [Chi et al. 2023](https://arxiv.org/abs/2303.04137) | `diffusion.py` | `learn/diffusion/` (matches LeRobot numerically, 30/30 checks) |

Both policies train on the same data:
- LeRobot v3.0 datasets from the Hugging Face Hub (ALOHA transfer-cube, SO-101 pick-cube).
- ABC-130k sim exports ("throw bottles in bin").

The eval scripts run either policy.

## Setup

```bash
uv sync --extra cuda               # Linux + NVIDIA GPU
uv sync                            # CPU only (macOS)
uv sync --extra sim                # + gym_aloha for eval.py
```

## Train

```bash
# ACT on ALOHA transfer-cube (LeRobot defaults: batch 8, lr 1e-5, chunk 100, 100k steps)
uv run python act.py --out-dir runs/transfer_cube --cache-dir /var/tmp/$USER/act-mini

# Diffusion Policy on the same data (horizon 64, 2 obs steps, 32 executed actions, 100 DDPM steps)
uv run python diffusion.py --out-dir runs/dp_transfer_cube --image-size 240x320 --cache-dir /var/tmp/$USER/act-mini

# Either policy on ABC-130k (uses the export's val/ split for validation)
uv run python diffusion.py --abc-dir /path/to/abc/data --out-dir runs/dp_abc_bottles --workers 12
```

## Evaluate in sim

```bash
# ALOHA: ACT with action chunking, then with temporal ensembling
MUJOCO_GL=egl uv run python eval.py --run-dir runs/transfer_cube --episodes 50
MUJOCO_GL=egl uv run python eval.py --run-dir runs/transfer_cube --episodes 50 --n-action-steps 1 --temporal-ensemble 0.01

# ALOHA: Diffusion Policy with 100-step DDPM (default), or 10-step DDIM (~10x faster)
MUJOCO_GL=egl uv run python eval.py --run-dir runs/dp_transfer_cube --episodes 50
MUJOCO_GL=egl uv run python eval.py --run-dir runs/dp_transfer_cube --episodes 50 --sampler ddim --sampler-steps 10

# ABC (needs a clone of amazon-far/abc with sim assets); watch live on macOS with mjpython
.venv/bin/mjpython eval_abc.py --run-dir runs/abc_bottles_v2 --abc-repo ../abc --worlds 3 --viewer --temporal-ensemble 0.01

# ABC open-loop: predicted vs recorded actions on val episodes
uv run python openloop_abc.py --run-dir runs/abc_bottles_v2 --abc-dir /path/to/abc/data
```

Viewing and saving results:
- `--viewer` opens the MuJoCo viewer (on macOS, run with `mjpython`).
- `--video N` saves MP4s of the first N episodes to `<run-dir>/videos/`.
- Results are written to `<run-dir>/eval_<tag>.json`, which overwrites any earlier result with the same tag.

## Use a trained policy

```python
from policy import ObsHistory, chunk_length, load_policy

predict = load_policy("runs/dp_transfer_cube", sampler="ddim", sampler_steps=10)   # or an ACT run
history = ObsHistory(predict.n_obs_steps)            # ACT: 1, diffusion: 2 (t-1, t)
history.push(state, [top_image])                     # state (B, 14) raw, image (B, H, W, 3) uint8
actions = predict(*history.get())                    # (B, chunk_length(predict.meta), 14) raw actions
```
