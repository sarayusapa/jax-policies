"""Diffusion Policy (Chi et al. 2023) in JAX/Flax: model + training, on the same data (data.py) as act.py.

The model, schedulers and optimiser are the port in learn/diffusion/diffusion_jax.py, which matches LeRobot's
PyTorch implementation numerically (learn/diffusion/check_vs_torch.py: 30/30). This file adds the data pipeline
(observation history t-1..t, MIN_MAX normalisation, episode-aware sampling), validation, checkpoints and
load_policy(). The eval scripts load either policy through policy.load_policy.

    python diffusion.py --out-dir runs/dp_transfer_cube --image-size 240x320 --cache-dir /var/tmp/$USER/act-mini
    python diffusion.py --abc-dir /mnt/data1/.../abc/data --out-dir runs/dp_abc_bottles --workers 12
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import dataclasses
import json
import math
import queue
import threading
import time
import uuid
from collections import defaultdict
from pathlib import Path

import flax.linen as nn
import flax.serialization
import flax.struct
import jax
import jax.numpy as jnp
import numpy as np
import optax
from huggingface_hub import hf_hub_download
from safetensors.numpy import load_file

from data import IMAGENET_MEAN, IMAGENET_STD, AbcDataset, Dataset, _abc_decode, resize_rgb


# ----------------------------------------------------------------------------- config


@dataclasses.dataclass(frozen=True)
class Config:
    state_dim: int = 14
    action_dim: int = 14
    n_cameras: int = 1
    n_obs_steps: int = 2
    horizon: int = 64
    n_action_steps: int = 32
    crop_shape: tuple[int, int] | None = None
    crop_is_random: bool = True
    use_group_norm: bool = False
    spatial_softmax_num_keypoints: int = 32
    use_separate_rgb_encoder_per_camera: bool = True
    down_dims: tuple[int, ...] = (512, 1024, 2048)
    kernel_size: int = 5
    n_groups: int = 8
    diffusion_step_embed_dim: int = 128
    use_film_scale_modulation: bool = True
    noise_scheduler_type: str = "DDPM"
    num_train_timesteps: int = 100
    beta_schedule: str = "squaredcos_cap_v2"
    beta_start: float = 1e-4
    beta_end: float = 0.02
    prediction_type: str = "epsilon"
    clip_sample: bool = True
    clip_sample_range: float = 1.0
    num_inference_steps: int | None = None
    do_mask_loss_for_padding: bool = False
    lr: float = 1e-4
    betas: tuple[float, float] = (0.95, 0.999)
    adam_eps: float = 1e-8
    weight_decay: float = 1e-6
    warmup_steps: int = 500
    grad_clip: float = 10.0
    ema_decay: float = 0.0  # 0 = off (LeRobot); the original Diffusion Policy evaluates an EMA with 0.9999


def config_from_meta(d: dict) -> Config:
    tuples = {"crop_shape", "down_dims", "betas"}
    return Config(**{k: (tuple(v) if k in tuples and v is not None else v) for k, v in d.items()})


def mish(x):
    return x * jnp.tanh(jax.nn.softplus(x))


# ----------------------------------------------------------------------------- model (see diffusion_jax.py)


def make_norm(cfg: Config, train: bool, name: str):
    if cfg.use_group_norm:
        return lambda x: nn.GroupNorm(num_groups=x.shape[-1] // 16, epsilon=1e-5, name=name)(x)
    return nn.BatchNorm(use_running_average=not train, momentum=0.9, epsilon=1e-5, name=name)


class BasicBlock(nn.Module):
    cfg: Config
    features: int
    stride: int = 1

    @nn.compact
    def __call__(self, x, train: bool):
        s = (self.stride, self.stride)
        y = nn.Conv(self.features, (3, 3), s, padding=((1, 1), (1, 1)), use_bias=False, name="conv1")(x)
        y = nn.relu(make_norm(self.cfg, train, "bn1")(y))
        y = nn.Conv(self.features, (3, 3), padding=((1, 1), (1, 1)), use_bias=False, name="conv2")(y)
        y = make_norm(self.cfg, train, "bn2")(y)
        if self.stride != 1 or x.shape[-1] != self.features:
            x = nn.Conv(self.features, (1, 1), s, use_bias=False, name="downsample_conv")(x)
            x = make_norm(self.cfg, train, "downsample_bn")(x)
        return nn.relu(y + x)


class ResNet18Trunk(nn.Module):
    cfg: Config

    @nn.compact
    def __call__(self, x, train: bool):
        x = nn.Conv(64, (7, 7), (2, 2), padding=((3, 3), (3, 3)), use_bias=False, name="conv1")(x)
        x = nn.relu(make_norm(self.cfg, train, "bn1")(x))
        x = nn.max_pool(x, (3, 3), (2, 2), padding=((1, 1), (1, 1)))
        for i, (features, stride) in enumerate([(64, 1), (128, 2), (256, 2), (512, 2)], start=1):
            x = BasicBlock(self.cfg, features, stride, name=f"layer{i}_0")(x, train)
            x = BasicBlock(self.cfg, features, 1, name=f"layer{i}_1")(x, train)
        return x


class SpatialSoftmax(nn.Module):
    num_kp: int

    @nn.compact
    def __call__(self, x):
        n, h, w, _ = x.shape
        x = nn.Conv(self.num_kp, (1, 1), name="nets")(x)
        pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, w), np.linspace(-1.0, 1.0, h))
        grid = jnp.asarray(np.stack([pos_x.reshape(-1), pos_y.reshape(-1)], axis=1), jnp.float32)
        attention = jax.nn.softmax(x.reshape(n, h * w, self.num_kp), axis=1)
        return jnp.einsum("npk,pd->nkd", attention, grid)


def center_crop(x, shape):
    _, H, W, _ = x.shape
    top, left = int(round((H - shape[0]) / 2.0)), int(round((W - shape[1]) / 2.0))
    return x[:, top: top + shape[0], left: left + shape[1]]


def random_crop(rng, x, shape):
    N, H, W, C = x.shape
    ky, kx = jax.random.split(rng)
    top = jax.random.randint(ky, (N,), 0, H - shape[0] + 1)
    left = jax.random.randint(kx, (N,), 0, W - shape[1] + 1)
    return jax.vmap(lambda im, t, l: jax.lax.dynamic_slice(im, (t, l, 0), (shape[0], shape[1], C)))(x, top, left)


class RgbEncoder(nn.Module):
    cfg: Config

    @nn.compact
    def __call__(self, x, train: bool):  # x: (N, H, W, 3) uint8
        c = self.cfg
        x = (x.astype(jnp.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        if c.crop_shape is not None:
            x = random_crop(self.make_rng("crop"), x, c.crop_shape) if train and c.crop_is_random \
                else center_crop(x, c.crop_shape)
        x = ResNet18Trunk(c, name="backbone")(x, train)
        x = SpatialSoftmax(c.spatial_softmax_num_keypoints, name="pool")(x).reshape(x.shape[0], -1)
        return nn.relu(nn.Dense(2 * c.spatial_softmax_num_keypoints, name="out")(x))


def timestep_embedding(t, dim: int):
    half = dim // 2
    freqs = jnp.exp(jnp.arange(half) * -(math.log(10000) / (half - 1)))
    a = t.astype(jnp.float32)[:, None] * freqs[None, :]
    return jnp.concatenate([jnp.sin(a), jnp.cos(a)], axis=-1)


class Conv1dBlock(nn.Module):
    features: int
    kernel_size: int
    n_groups: int = 8

    @nn.compact
    def __call__(self, x):
        p = self.kernel_size // 2
        x = nn.Conv(self.features, (self.kernel_size,), padding=((p, p),), name="conv")(x)
        return mish(nn.GroupNorm(num_groups=self.n_groups, epsilon=1e-5, name="norm")(x))


class CondResBlock(nn.Module):
    cfg: Config
    features: int

    @nn.compact
    def __call__(self, x, cond):
        c, F = self.cfg, self.features
        out = Conv1dBlock(F, c.kernel_size, c.n_groups, name="conv1")(x)
        emb = nn.Dense(2 * F if c.use_film_scale_modulation else F, name="cond_encoder")(mish(cond))[:, None, :]
        out = emb[..., :F] * out + emb[..., F:] if c.use_film_scale_modulation else out + emb
        out = Conv1dBlock(F, c.kernel_size, c.n_groups, name="conv2")(out)
        return out + (x if x.shape[-1] == F else nn.Conv(F, (1,), name="residual_conv")(x))


class Unet1d(nn.Module):
    cfg: Config

    @nn.compact
    def __call__(self, x, timestep, global_cond):
        c = self.cfg
        D = c.diffusion_step_embed_dim
        t = nn.Dense(D, name="step_fc2")(mish(nn.Dense(4 * D, name="step_fc1")(timestep_embedding(timestep, D))))
        cond = jnp.concatenate([t, global_cond], axis=-1)
        skips = []
        for i, d in enumerate(c.down_dims):
            x = CondResBlock(c, d, name=f"down{i}_res1")(x, cond)
            x = CondResBlock(c, d, name=f"down{i}_res2")(x, cond)
            skips.append(x)
            if i < len(c.down_dims) - 1:
                x = nn.Conv(d, (3,), (2,), padding=((1, 1),), name=f"down{i}_downsample")(x)
        x = CondResBlock(c, c.down_dims[-1], name="mid0")(x, cond)
        x = CondResBlock(c, c.down_dims[-1], name="mid1")(x, cond)
        for i, d in enumerate(reversed(c.down_dims[:-1])):
            x = jnp.concatenate([x, skips.pop()], axis=-1)
            x = CondResBlock(c, d, name=f"up{i}_res1")(x, cond)
            x = CondResBlock(c, d, name=f"up{i}_res2")(x, cond)
            x = nn.ConvTranspose(d, (4,), (2,), padding=((2, 2),), transpose_kernel=True, name=f"up{i}_upsample")(x)
        x = Conv1dBlock(c.down_dims[0], c.kernel_size, 8, name="final_block")(x)
        return nn.Conv(c.action_dim, (1,), name="final_conv")(x)


class DiffusionModel(nn.Module):
    cfg: Config

    def setup(self):
        c = self.cfg
        self.rgb_encoders = [RgbEncoder(c) for _ in range(c.n_cameras if c.use_separate_rgb_encoder_per_camera else 1)]
        self.unet = Unet1d(c)

    def global_cond(self, batch, train: bool):
        state = batch["observation.state"]
        B, S = state.shape[:2]
        flat = [img.reshape(B * S, *img.shape[2:]) for img in batch["images"]]
        if self.cfg.use_separate_rgb_encoder_per_camera:
            feats = [enc(im, train).reshape(B, S, -1) for enc, im in zip(self.rgb_encoders, flat, strict=True)]
        else:
            f = self.rgb_encoders[0](jnp.stack(flat, axis=1).reshape(B * S * len(flat), *flat[0].shape[1:]), train)
            feats = [f.reshape(B, S, -1)]
        return jnp.concatenate([state, *feats], axis=-1).reshape(B, -1)

    def denoise(self, x, timestep, global_cond):
        return self.unet(x, timestep, global_cond)

    def __call__(self, batch, x, timestep, train: bool):
        return self.denoise(x, timestep, self.global_cond(batch, train))


# ----------------------------------------------------------------------------- schedulers and sampler


def make_alphas_cumprod(cfg: Config) -> np.ndarray:
    N = cfg.num_train_timesteps
    if cfg.beta_schedule == "squaredcos_cap_v2":
        alpha_bar = lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
        betas = np.array([min(1 - alpha_bar((i + 1) / N) / alpha_bar(i / N), 0.999) for i in range(N)], np.float32)
    elif cfg.beta_schedule == "linear":
        betas = np.linspace(cfg.beta_start, cfg.beta_end, N, dtype=np.float32)
    else:
        betas = np.linspace(cfg.beta_start**0.5, cfg.beta_end**0.5, N, dtype=np.float32) ** 2
    return np.cumprod(1.0 - betas, dtype=np.float32)


def add_noise(alphas_cumprod, x0, noise, t):
    a = jnp.asarray(alphas_cumprod)[t][:, None, None]
    return jnp.sqrt(a) * x0 + jnp.sqrt(1.0 - a) * noise


def inference_schedule(cfg: Config):
    N = cfg.num_train_timesteps
    n = cfg.num_inference_steps or N
    ratio = N // n
    ts = (np.arange(n) * ratio).round()[::-1].astype(np.int32)
    ac = make_alphas_cumprod(cfg)
    ac_prev = np.where(ts - ratio >= 0, ac[np.maximum(ts - ratio, 0)], 1.0).astype(np.float32)
    return ts, ac[ts], ac_prev


def scheduler_step(cfg: Config, model_output, t, ac_t, ac_prev, x, noise):
    if cfg.prediction_type == "epsilon":
        x0, eps = (x - jnp.sqrt(1 - ac_t) * model_output) / jnp.sqrt(ac_t), model_output
    else:
        x0 = model_output
        eps = (x - jnp.sqrt(ac_t) * x0) / jnp.sqrt(1 - ac_t)
    if cfg.clip_sample:
        x0 = jnp.clip(x0, -cfg.clip_sample_range, cfg.clip_sample_range)
    if cfg.noise_scheduler_type == "DDIM":
        return jnp.sqrt(ac_prev) * x0 + jnp.sqrt(1 - ac_prev) * eps
    alpha_t = ac_t / ac_prev
    beta_t = 1 - alpha_t
    mean = (jnp.sqrt(ac_prev) * beta_t / (1 - ac_t)) * x0 + (jnp.sqrt(alpha_t) * (1 - ac_prev) / (1 - ac_t)) * x
    var = jnp.maximum((1 - ac_prev) / (1 - ac_t) * beta_t, 1e-20)
    return mean + jnp.where(t > 0, jnp.sqrt(var), 0.0) * noise


def make_sampler(cfg: Config, model: DiffusionModel):
    """(variables, batch, rng) -> (B, n_action_steps, A) normalised actions, starting at the current step."""
    ts, ac_t, ac_prev = (jnp.asarray(a) for a in inference_schedule(cfg))

    def generate(variables, batch, rng):
        B = batch["observation.state"].shape[0]
        cond = model.apply(variables, batch, False, method=DiffusionModel.global_cond)
        k_init, k_steps = jax.random.split(rng)

        def body(x, inp):
            t, a, a_prev, key = inp
            out = model.apply(variables, x, jnp.full((B,), t), cond, method=DiffusionModel.denoise)
            return scheduler_step(cfg, out, t, a, a_prev, x, jax.random.normal(key, x.shape)), None

        x0 = jax.random.normal(k_init, (B, cfg.horizon, cfg.action_dim))
        x, _ = jax.lax.scan(body, x0, (ts, ac_t, ac_prev, jax.random.split(k_steps, len(ts))))
        start = cfg.n_obs_steps - 1
        return x[:, start: start + cfg.n_action_steps]

    return generate


# ----------------------------------------------------------------------------- data


def to_minmax(ds, stats: dict | None = None) -> dict:
    """Re-normalise a Dataset / AbcDataset (mean/std normalised by act.py) to LeRobot's MIN_MAX [-1, 1] for
    state and action. Min/max come from the training frames unless `stats` is given (the val split)."""
    raw_s = ds.state * (ds.stats["state_std"] + 1e-8) + ds.stats["state_mean"]
    raw_a = ds.action * (ds.stats["action_std"] + 1e-8) + ds.stats["action_mean"]
    if stats is None:
        n = getattr(ds, "n_train_frames", ds.n_frames)
        stats = {**ds.stats, "state_min": raw_s[:n].min(0), "state_max": raw_s[:n].max(0),
                 "action_min": raw_a[:n].min(0), "action_max": raw_a[:n].max(0)}
    ds.state = (2 * (raw_s - stats["state_min"]) / (stats["state_max"] - stats["state_min"] + 1e-8) - 1).astype(np.float32)
    ds.action = (2 * (raw_a - stats["action_min"]) / (stats["action_max"] - stats["action_min"] + 1e-8) - 1).astype(np.float32)
    ds.stats = stats
    uniq_end, first = np.unique(ds.episode_end, return_index=True)
    ds.frame_episode_start = first[np.searchsorted(uniq_end, ds.episode_end)]
    return stats


def history_index(ds, idx: np.ndarray, cfg: Config):
    """Frame indices of the observations (B, To) and actions (B, T) for samples whose current frame is `idx`.
    Out-of-episode indices are clamped (copy padding) and flagged in action_is_pad, as LeRobotDataset does."""
    start, end = ds.frame_episode_start[idx][:, None], ds.episode_end[idx][:, None]
    obs = np.clip(idx[:, None] + np.arange(1 - cfg.n_obs_steps, 1), start, end - 1)
    act = idx[:, None] + np.arange(1 - cfg.n_obs_steps, 1 - cfg.n_obs_steps + cfg.horizon)
    return obs, np.clip(act, start, end - 1), (act < start) | (act >= end)


def make_batch(ds, idx, cfg, images):
    obs, act, pad = history_index(ds, idx, cfg)
    return {"observation.state": ds.state[obs], "images": images, "action": ds.action[act], "action_is_pad": pad}


def valid_starts(ds, lo: int, hi: int, drop_last: int) -> np.ndarray:
    """Current-frame indices in [lo, hi) that are not among their episode's last `drop_last` frames."""
    idx = np.arange(lo, hi)
    return idx[idx < ds.episode_end[idx] - drop_last]


def lerobot_batches(ds: Dataset, cfg: Config, batch_size: int, seed: int, drop_last: int, n_threads: int = 4):
    pool = valid_starts(ds, 0, ds.n_train_frames, drop_last)
    q = queue.Queue(maxsize=16)

    def worker(i):
        rng = np.random.default_rng(seed + i)
        while True:
            idx = np.sort(rng.choice(pool, batch_size))
            obs, _, _ = history_index(ds, idx, cfg)
            q.put(make_batch(ds, idx, cfg, [np.asarray(ds.frames[cam][obs]) for cam in ds.cameras]))

    for i in range(n_threads):
        threading.Thread(target=worker, args=(i,), daemon=True).start()
    while True:
        yield q.get()


def lerobot_val_batches(ds: Dataset, cfg: Config, n_batches: int, batch_size: int, seed: int = 0) -> list:
    if ds.n_train_frames == ds.n_frames:
        return []
    rng = np.random.default_rng(seed)
    pool = valid_starts(ds, ds.n_train_frames, ds.n_frames, 0)
    out = []
    for _ in range(n_batches):
        idx = np.sort(rng.choice(pool, batch_size))
        obs, _, _ = history_index(ds, idx, cfg)
        out.append(make_batch(ds, idx, cfg, [np.asarray(ds.frames[cam][obs]) for cam in ds.cameras]))
    return out


def _abc_episode_job(ds: AbcDataset, ep: int, ts: np.ndarray, cfg: Config):
    """Decode the frames needed for current frames `ts` of episode `ep`: each t and its To-1 predecessors."""
    need = np.unique(np.clip(ts[:, None] + np.arange(1 - cfg.n_obs_steps, 1), 0, None))
    return (ds.dirs[ep] / "combined_camera-images-rgb.mp4", need, len(ds.cameras), ds.image_size)


def _abc_assemble(ds, ep, ts, decoded_ts, imgs, cfg):
    """-> (kept current frames, images (k, To, n_cams, h, w, 3)) from one decoded episode."""
    lookup = {int(t): i for i, t in enumerate(decoded_ts)}
    hist = np.clip(ts[:, None] + np.arange(1 - cfg.n_obs_steps, 1), 0, None)
    ok = np.array([all(int(h) in lookup for h in row) for row in hist], bool)
    if not ok.any():
        return ts[:0], None
    sel = np.array([[lookup[int(h)] for h in row] for row in hist[ok]])
    return ts[ok], imgs[sel]


def abc_batches(ds: AbcDataset, cfg: Config, batch_size: int, seed: int, drop_last: int, n_workers: int = 8,
                per_episode: int = 48, buffer_size: int = 2048):
    """Like AbcDataset.batches, but every buffer slot stores the To-frame observation history."""
    import multiprocessing as mp

    h, w = ds.image_size
    n_cams, To = len(ds.cameras), cfg.n_obs_steps
    images = np.zeros((buffer_size, To, n_cams, h, w, 3), np.uint8)
    frame_idx = np.zeros(buffer_size, np.int64)
    lock, filled, cursor = threading.Lock(), [0], [0]

    def jobs():
        rng = np.random.default_rng(seed)
        while True:
            ep = int(rng.integers(ds.n_episodes))
            n = int(ds.episode_len[ep]) - drop_last
            if n <= 0:
                continue
            ts = np.sort(rng.choice(n, min(per_episode, n), replace=False))
            yield ep, ts, _abc_episode_job(ds, ep, ts, cfg)

    def fill():
        pool = mp.get_context("spawn").Pool(n_workers)
        gen, pending = jobs(), queue.Queue()
        for _ in range(n_workers * 2):
            ep, ts, job = next(gen)
            pending.put((ep, ts, pool.apply_async(_abc_decode, (job,))))
        while True:
            ep, ts, res = pending.get()
            decoded_ts, imgs = res.get()
            ep2, ts2, job = next(gen)
            pending.put((ep2, ts2, pool.apply_async(_abc_decode, (job,))))
            if imgs is None:
                continue
            ts, hist = _abc_assemble(ds, ep, ts, decoded_ts, imgs, cfg)
            with lock:
                for t, img in zip(ts, hist if hist is not None else []):
                    images[cursor[0]] = img
                    frame_idx[cursor[0]] = ds.episode_start[ep] + t
                    cursor[0] = (cursor[0] + 1) % buffer_size
                    filled[0] = min(filled[0] + 1, buffer_size)

    threading.Thread(target=fill, daemon=True).start()
    rng = np.random.default_rng(seed + 1)
    while filled[0] < min(buffer_size, 1024):
        time.sleep(0.5)
    while True:
        with lock:
            slots = rng.integers(0, filled[0], batch_size)
            imgs, idx = images[slots], frame_idx[slots]
        yield make_batch(ds, idx, cfg, [imgs[:, :, c] for c in range(n_cams)])


def abc_val_batches(ds: AbcDataset, cfg: Config, n_batches: int, batch_size: int, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    out = []
    for ep in rng.choice(ds.n_episodes, min(n_batches, ds.n_episodes), replace=False):
        n = int(ds.episode_len[ep])
        ts = np.sort(rng.choice(n, min(batch_size, n), replace=False))
        decoded_ts, imgs = _abc_decode(_abc_episode_job(ds, ep, ts, cfg))
        ts, hist = _abc_assemble(ds, ep, ts, decoded_ts, imgs, cfg)
        if hist is not None:
            out.append(make_batch(ds, ds.episode_start[ep] + ts, cfg, [hist[:, :, c] for c in range(len(ds.cameras))]))
    return out


# ----------------------------------------------------------------------------- training


@flax.struct.dataclass
class TrainState:
    params: dict
    batch_stats: dict
    ema_params: dict
    opt_state: optax.OptState
    step: jnp.ndarray


def make_optimizer(cfg: Config, total_steps: int) -> optax.GradientTransformation:
    """LeRobot preset: torch Adam with L2 weight decay (not AdamW), cosine LR with linear warmup, clip 10."""
    schedule = optax.warmup_cosine_decay_schedule(0.0, cfg.lr, cfg.warmup_steps, total_steps, end_value=0.0)
    return optax.chain(optax.clip_by_global_norm(cfg.grad_clip), optax.add_decayed_weights(cfg.weight_decay),
                       optax.scale_by_adam(b1=cfg.betas[0], b2=cfg.betas[1], eps=cfg.adam_eps),
                       optax.scale_by_learning_rate(schedule))


def load_imagenet_resnet18(params: dict, batch_stats: dict) -> tuple[dict, dict]:
    """torchvision ImageNet ResNet18 (timm/resnet18.tv_in1k) into every RGB encoder's backbone (BatchNorm only)."""
    w = load_file(hf_hub_download("timm/resnet18.tv_in1k", "model.safetensors"))
    params = jax.tree_util.tree_map(np.asarray, params)
    batch_stats = jax.tree_util.tree_map(np.asarray, batch_stats)
    for enc in [k for k in params if k.startswith("rgb_encoders_")]:
        bp, bs = params[enc]["backbone"], batch_stats[enc]["backbone"]

        def conv(dst, key):
            kernel = w[f"{key}.weight"].transpose(2, 3, 1, 0)
            assert dst["kernel"].shape == kernel.shape, (key, dst["kernel"].shape, kernel.shape)
            dst["kernel"] = kernel

        def bn(p, s, key):
            p["scale"], p["bias"] = w[f"{key}.weight"], w[f"{key}.bias"]
            s["mean"], s["var"] = w[f"{key}.running_mean"], w[f"{key}.running_var"]

        conv(bp["conv1"], "conv1")
        bn(bp["bn1"], bs["bn1"], "bn1")
        for i in range(1, 5):
            for j in range(2):
                name, key = f"layer{i}_{j}", f"layer{i}.{j}"
                for k in (1, 2):
                    conv(bp[name][f"conv{k}"], f"{key}.conv{k}")
                    bn(bp[name][f"bn{k}"], bs[name][f"bn{k}"], f"{key}.bn{k}")
                if "downsample_conv" in bp[name]:
                    conv(bp[name]["downsample_conv"], f"{key}.downsample.0")
                    bn(bp[name]["downsample_bn"], bs[name]["downsample_bn"], f"{key}.downsample.1")
    return params, batch_stats


def create_train_state(cfg: Config, model: DiffusionModel, batch: dict, rng, total_steps: int,
                       pretrained: bool) -> TrainState:
    B = batch["observation.state"].shape[0]
    x, t = jnp.zeros((B, cfg.horizon, cfg.action_dim)), jnp.zeros((B,), jnp.int32)
    variables = jax.jit(lambda b: model.init({"params": rng, "crop": rng}, b, x, t, True))(batch)
    params, batch_stats = variables["params"], variables.get("batch_stats", {})
    if pretrained:
        params, batch_stats = load_imagenet_resnet18(params, batch_stats)
    params, batch_stats = jax.device_put(params), jax.device_put(batch_stats)
    ema = jax.tree_util.tree_map(jnp.array, params) if cfg.ema_decay > 0 else {}
    return TrainState(params, batch_stats, ema, make_optimizer(cfg, total_steps).init(params), jnp.array(0))


def make_train_step(cfg: Config, model: DiffusionModel, total_steps: int):
    tx = make_optimizer(cfg, total_steps)
    ac = jnp.asarray(make_alphas_cumprod(cfg))

    def loss_fn(params, batch_stats, batch, rng):
        k_eps, k_t, k_crop = jax.random.split(rng, 3)
        traj = batch["action"]
        eps = jax.random.normal(k_eps, traj.shape)
        t = jax.random.randint(k_t, (traj.shape[0],), 0, cfg.num_train_timesteps)
        pred, updates = model.apply({"params": params, "batch_stats": batch_stats}, batch, add_noise(ac, traj, eps, t),
                                    t, True, rngs={"crop": k_crop}, mutable=["batch_stats"])
        se = (pred - (eps if cfg.prediction_type == "epsilon" else traj)) ** 2
        if cfg.do_mask_loss_for_padding:
            m = (~batch["action_is_pad"])[..., None].astype(se.dtype)
            loss = (se * m).sum() / jnp.maximum(m.sum() * se.shape[-1], 1.0)
        else:
            loss = se.mean()
        return loss, updates.get("batch_stats", batch_stats)

    @jax.jit
    def train_step(state: TrainState, batch: dict, rng):
        (loss, batch_stats), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params, state.batch_stats,
                                                                               batch, rng)
        updates, opt_state = tx.update(grads, state.opt_state, state.params)
        params = optax.apply_updates(state.params, updates)
        ema = state.ema_params
        if cfg.ema_decay > 0:  # diffusers/original EMAModel warmup: decay = min(max, 1 - (1 + step)^-0.75)
            d = jnp.minimum(cfg.ema_decay, 1.0 - (1.0 + state.step) ** -0.75)
            ema = jax.tree_util.tree_map(lambda e, p: d * e + (1 - d) * p, ema, params)
        new = state.replace(params=params, batch_stats=batch_stats, ema_params=ema, opt_state=opt_state,
                            step=state.step + 1)
        return new, {"loss": loss, "grad_norm": optax.global_norm(grads), "lr": tx_lr(cfg, total_steps, state.step)}

    return train_step


def tx_lr(cfg: Config, total_steps: int, step):
    return optax.warmup_cosine_decay_schedule(0.0, cfg.lr, cfg.warmup_steps, total_steps, end_value=0.0)(step)


def eval_params(cfg: Config, state: TrainState) -> dict:
    return state.ema_params if cfg.ema_decay > 0 else state.params


def make_eval_step(cfg: Config, model: DiffusionModel, head: int, stats: dict):
    """val/loss: the training loss with fixed noise/timesteps. val/l1_head: L1 of *sampled* actions (DDIM, 10 steps,
    fixed noise) against the recorded ones for the first `head` executed actions, in mean/std-normalised units so
    it is directly comparable to ACT's val/l1_infer_head."""
    ac = jnp.asarray(make_alphas_cumprod(cfg))
    sample = make_sampler(dataclasses.replace(cfg, noise_scheduler_type="DDIM", num_inference_steps=10), model)
    lo, hi = jnp.asarray(stats["action_min"]), jnp.asarray(stats["action_max"])
    mean, std = jnp.asarray(stats["action_mean"]), jnp.asarray(stats["action_std"])
    to_std = lambda a: (((a + 1) / 2 * (hi - lo + 1e-8) + lo) - mean) / (std + 1e-8)
    s0 = cfg.n_obs_steps - 1
    head = min(head, cfg.n_action_steps)

    @jax.jit
    def eval_step(state: TrainState, batch: dict):
        variables = {"params": eval_params(cfg, state), "batch_stats": state.batch_stats}
        k_eps, k_t, k_s = jax.random.split(jax.random.PRNGKey(0), 3)
        traj = batch["action"]
        eps = jax.random.normal(k_eps, traj.shape)
        t = jax.random.randint(k_t, (traj.shape[0],), 0, cfg.num_train_timesteps)
        pred = model.apply(variables, batch, add_noise(ac, traj, eps, t), t, False)
        loss = ((pred - eps) ** 2).mean()
        a = sample(variables, batch, k_s)[:, :head]
        gt = traj[:, s0: s0 + head]
        err = jnp.abs(to_std(a) - to_std(gt))
        valid = (~batch["action_is_pad"][:, s0: s0 + head])[..., None].astype(err.dtype)
        return {"loss": loss, "l1_head": (err * valid).sum() / jnp.maximum(valid.sum() * err.shape[-1], 1.0)}

    return eval_step


def save_checkpoint(out_dir: Path, state: TrainState, cfg: Config, ds) -> None:
    tmp = out_dir / "checkpoint.msgpack.tmp"
    tmp.write_bytes(flax.serialization.to_bytes(jax.device_get(state)))
    tmp.rename(out_dir / "checkpoint.msgpack")
    meta = {"policy": "diffusion", "config": dataclasses.asdict(cfg), "cameras": ds.cameras,
            "image_size": list(ds.image_size), "state_names": ds.state_names, "fps": ds.fps,
            "step": int(state.step), "task": getattr(ds, "task", None),
            "stats": {k: np.asarray(v).tolist() for k, v in ds.stats.items()}}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))


def load_policy(out_dir: str, sampler: str | None = None, sampler_steps: int | None = None, seed: int = 0):
    """Same interface as act.load_policy: predict(state, images) -> (B, n_action_steps, A) raw actions.
    state: (B, Ds) or (B, To, Ds) raw; images: list of (B, H, W, 3) or (B, To, H, W, 3) uint8. With a single
    observation the history is filled by repeating it (LeRobot's populate_queues on the first step).
    `sampler="ddim", sampler_steps=10` samples ~10x faster than the 100-step DDPM it was trained for."""
    out = Path(out_dir)
    meta = json.loads((out / "meta.json").read_text())
    cfg = config_from_meta(meta["config"])
    if sampler:
        cfg = dataclasses.replace(cfg, noise_scheduler_type=sampler.upper(), num_inference_steps=sampler_steps)
    stats = {k: np.asarray(v, np.float32) for k, v in meta["stats"].items()}
    raw = flax.serialization.msgpack_restore((out / "checkpoint.msgpack").read_bytes())
    params = raw["ema_params"] if cfg.ema_decay > 0 and raw.get("ema_params") else raw["params"]
    variables = {"params": params, "batch_stats": raw.get("batch_stats", {})}
    generate = jax.jit(make_sampler(cfg, DiffusionModel(cfg)))
    h, w = meta["image_size"]
    rng = [jax.random.PRNGKey(seed)]
    To = cfg.n_obs_steps

    def predict(state, images):
        state = np.asarray(state, np.float32)
        if state.ndim == 2:
            state = np.repeat(state[:, None], To, axis=1)
            images = [np.repeat(np.asarray(im)[:, None], To, axis=1) for im in images]
        s = 2 * (state - stats["state_min"]) / (stats["state_max"] - stats["state_min"] + 1e-8) - 1
        ims = []
        for im in images:
            im = np.asarray(im)
            if im.shape[2:4] != (h, w):
                im = np.stack([[resize_rgb(f, h, w) for f in row] for row in im])
            ims.append(im)
        rng[0], key = jax.random.split(rng[0])
        a = np.asarray(generate(variables, {"observation.state": s, "images": ims}, key))
        return (a + 1) / 2 * (stats["action_max"] - stats["action_min"] + 1e-8) + stats["action_min"]

    predict.meta = meta
    predict.n_obs_steps = To
    return predict


# ----------------------------------------------------------------------------- main


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo-id", default="lerobot/aloha_sim_transfer_cube_human")
    p.add_argument("--abc-dir", default=None, help="train on an ABC-130k sim export instead (dir holding train/)")
    p.add_argument("--workers", type=int, default=8, help="video-decoding processes for --abc-dir")
    p.add_argument("--val-episodes", type=int, default=0, help="hold out the last N episodes (LeRobot datasets)")
    p.add_argument("--val-every", type=int, default=2_000)
    p.add_argument("--val-batches", type=int, default=16)
    p.add_argument("--val-head", type=int, default=15, help="executed actions scored by val/l1_head")
    p.add_argument("--cache-dir", default=os.environ.get("ACT_CACHE", "~/.cache/act-mini"))
    p.add_argument("--out-dir", default="runs/diffusion")
    p.add_argument("--episodes", type=int, default=None)
    p.add_argument("--cameras", default=None)
    p.add_argument("--image-size", default=None, help="HxW to resize frames to at decode time, e.g. 240x320")
    p.add_argument("--crop-ratio", type=float, default=0.9,
                   help="random crop (train) / centre crop (eval) to this fraction of H and W; 1 = off (LeRobot default)")
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--horizon", type=int, default=64)
    p.add_argument("--n-obs-steps", type=int, default=2)
    p.add_argument("--n-action-steps", type=int, default=32)
    p.add_argument("--down-dims", default="512,1024,2048")
    p.add_argument("--drop-n-last-frames", type=int, default=7)
    p.add_argument("--ema", type=float, default=0.0, help="EMA decay of the weights used for eval, e.g. 0.9999")
    p.add_argument("--group-norm", action="store_true", help="GroupNorm backbone from scratch (paper) instead of "
                                                             "ImageNet ResNet18 with BatchNorm")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=5_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--wandb-project", default=None)
    p.add_argument("--wandb-name", default=None)
    args = p.parse_args()

    print("jax devices:", jax.devices(), flush=True)
    cameras = args.cameras.split(",") if args.cameras else None
    image_size = tuple(int(v) for v in args.image_size.lower().split("x")) if args.image_size else None
    val_ds = None
    if args.abc_dir:
        ds = AbcDataset(args.abc_dir, args.episodes, image_size)
        stats = to_minmax(ds)
        if (Path(args.abc_dir).expanduser() / "val").is_dir():
            val_ds = AbcDataset(args.abc_dir, None, image_size, split="val", stats=ds.stats)
            to_minmax(val_ds, stats)
    else:
        ds = Dataset(args.repo_id, args.cache_dir, args.episodes, cameras, image_size, args.val_episodes)
        stats = to_minmax(ds)
        val_ds = ds if args.val_episodes else None
    print(f"dataset: {ds.n_episodes} episodes, {ds.n_frames} frames, cameras={ds.cameras}, "
          f"image {ds.image_size[0]}x{ds.image_size[1]}", flush=True)

    h, w = ds.image_size
    crop = (int(h * args.crop_ratio), int(w * args.crop_ratio)) if args.crop_ratio < 1 else None
    cfg = Config(state_dim=ds.state.shape[1], action_dim=ds.action.shape[1], n_cameras=len(ds.cameras),
                 n_obs_steps=args.n_obs_steps, horizon=args.horizon, n_action_steps=args.n_action_steps,
                 crop_shape=crop, use_group_norm=args.group_norm,
                 down_dims=tuple(int(d) for d in args.down_dims.split(",")), lr=args.lr, warmup_steps=args.warmup,
                 ema_decay=args.ema)
    assert cfg.n_action_steps <= cfg.horizon - cfg.n_obs_steps + 1
    assert cfg.horizon % 2 ** (len(cfg.down_dims) - 1) == 0, "horizon must be divisible by the U-Net's downsampling"
    model = DiffusionModel(cfg)
    rng = jax.random.PRNGKey(args.seed)
    rng, init_rng = jax.random.split(rng)
    if args.abc_dir:
        batches = abc_batches(ds, cfg, args.batch_size, args.seed, args.drop_n_last_frames, n_workers=args.workers)
    else:
        batches = lerobot_batches(ds, cfg, args.batch_size, args.seed, args.drop_n_last_frames)
    state = create_train_state(cfg, model, next(batches), init_rng, args.steps, pretrained=not args.group_norm)
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(state.params))
    print(f"trainable params: {n_params / 1e6:.1f}M  (crop {crop}, horizon {cfg.horizon}, obs {cfg.n_obs_steps}, "
          f"exec {cfg.n_action_steps})", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_args.json").write_text(json.dumps(vars(args), indent=2))
    if args.resume and (out_dir / "checkpoint.msgpack").exists():
        state = flax.serialization.from_bytes(state, (out_dir / "checkpoint.msgpack").read_bytes())
        print(f"resumed from step {int(state.step)}", flush=True)

    run = None
    if args.wandb_project:
        import wandb

        id_file = out_dir / "wandb_id"
        run_id = id_file.read_text().strip() if id_file.exists() else uuid.uuid4().hex[:8]
        id_file.write_text(run_id)
        run = wandb.init(project=args.wandb_project, name=args.wandb_name or out_dir.name, id=run_id, resume="allow",
                         dir=str(out_dir), config={**dataclasses.asdict(cfg), **vars(args), "policy": "diffusion"})

    train_step = make_train_step(cfg, model, args.steps)
    eval_step = make_eval_step(cfg, model, args.val_head, stats)
    if val_ds is None:
        val_set = []
    elif args.abc_dir:
        val_set = abc_val_batches(val_ds, cfg, args.val_batches, args.batch_size)
    else:
        val_set = lerobot_val_batches(val_ds, cfg, args.val_batches, args.batch_size)
    if val_set:
        print(f"validation: {sum(len(b['observation.state']) for b in val_set)} fixed samples, "
              f"every {args.val_every} steps", flush=True)

    def validate(step):
        sums = defaultdict(float)
        for b in val_set:
            for k, v in eval_step(state, b).items():
                sums[k] += float(v)
        m = {k: v / len(val_set) for k, v in sums.items()}
        print(f"val  {step:>7}  loss {m['loss']:.4f}  l1_head {m['l1_head']:.4f}", flush=True)
        if run:
            run.log({f"val/{k}": v for k, v in m.items()}, step=step)

    t0, start = time.time(), int(state.step)
    for step in range(start, args.steps):
        rng, step_rng = jax.random.split(rng)
        state, metrics = train_step(state, next(batches), step_rng)
        if (step + 1) % args.log_every == 0 or step == start:
            m = {k: float(v) for k, v in metrics.items()}
            dt, t0 = time.time() - t0, time.time()
            rate = (args.log_every if step != start else 1) / dt
            print(f"step {step + 1:>7}  loss {m['loss']:.4f}  grad {m['grad_norm']:.2f}  lr {m['lr']:.2e}  "
                  f"{rate:.1f} it/s", flush=True)
            if run:
                run.log({**{f"train/{k}": v for k, v in m.items()}, "train/it_per_s": rate}, step=step + 1)
        if val_set and ((step + 1) % args.val_every == 0 or step + 1 == args.steps):
            validate(step + 1)
        if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
            save_checkpoint(out_dir, state, cfg, ds)
            print(f"saved checkpoint at step {step + 1} -> {out_dir}", flush=True)
    if run:
        run.finish()


if __name__ == "__main__":
    main()
