"""Minimal single-file ACT (Action Chunking Transformer) in JAX/Flax.

Trains on a LeRobot-format (v3.0) dataset from the Hugging Face Hub.
Default: lerobot/aloha_sim_transfer_cube_human (50 sim demos, 1 camera, 14-dim actions).

    python act.py --out-dir runs/transfer_cube --cache-dir /var/tmp/$USER/act-mini
"""

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import dataclasses
import json
import queue
import threading
import time
import uuid
from collections import defaultdict
from pathlib import Path

import av
import flax.linen as nn
import flax.serialization
import flax.struct
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.numpy import load_file

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


# ----------------------------------------------------------------------------- config


@dataclasses.dataclass(frozen=True)
class Config:
    state_dim: int = 14
    action_dim: int = 14
    n_cameras: int = 1
    chunk_size: int = 100
    dim_model: int = 512
    n_heads: int = 8
    dim_feedforward: int = 3200
    n_encoder_layers: int = 4
    n_decoder_layers: int = 1
    n_vae_encoder_layers: int = 4
    latent_dim: int = 32
    dropout: float = 0.1
    kl_weight: float = 10.0
    lr: float = 1e-5
    weight_decay: float = 1e-4
    grad_clip: float = 10.0


# ----------------------------------------------------------------------------- data


def _column(table: pa.Table, name: str) -> np.ndarray:
    col = table[name].combine_chunks()
    if pa.types.is_list(col.type) or pa.types.is_large_list(col.type) or pa.types.is_fixed_size_list(col.type):
        return np.asarray(col.flatten()).reshape(len(col), -1)
    return np.asarray(col)


def _decode_camera(root: Path, info: dict, cam: str, ep_meta: pa.Table, episode: np.ndarray,
                   frame_index: np.ndarray, out_path: Path) -> None:
    fps = info["fps"]
    h, w, _ = info["features"][cam]["shape"]
    meta = {
        int(e): (int(c), int(f), float(t))
        for e, c, f, t in zip(
            _column(ep_meta, "episode_index"),
            _column(ep_meta, f"videos/{cam}/chunk_index"),
            _column(ep_meta, f"videos/{cam}/file_index"),
            _column(ep_meta, f"videos/{cam}/from_timestamp"),
        )
    }
    wanted = defaultdict(dict)
    for row, (e, fi) in enumerate(zip(episode, frame_index)):
        chunk, file, t0 = meta[int(e)]
        wanted[(chunk, file)][round(t0 * fps) + int(fi)] = row

    tmp_path = out_path.with_suffix(".tmp.npy")
    frames = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.uint8, shape=(len(episode), h, w, 3))
    for (chunk, file), rows in wanted.items():
        video = root / info["video_path"].format(video_key=cam, chunk_index=chunk, file_index=file)
        remaining, last = len(rows), max(rows)
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            for frame in container.decode(stream):
                k = round(frame.time * fps)
                if k in rows:
                    frames[rows[k]] = frame.to_ndarray(format="rgb24")
                    remaining -= 1
                if remaining == 0 or k >= last:
                    break
        if remaining:
            raise RuntimeError(f"{video}: {remaining} frames not found")
        print(f"  decoded {len(rows)} frames from {video.name}", flush=True)
    frames.flush()
    del frames
    tmp_path.rename(out_path)


class Dataset:
    def __init__(self, repo_id: str, cache_dir: str, n_episodes: int | None = None):
        cache = Path(cache_dir).expanduser()
        root = Path(snapshot_download(repo_id, repo_type="dataset", cache_dir=cache / "hf"))
        info = json.loads((root / "meta/info.json").read_text())
        self.fps = info["fps"]
        self.cameras = [k for k, v in info["features"].items() if v["dtype"] == "video"]

        table = pa.concat_tables([pq.read_table(p) for p in sorted(root.glob("data/*/*.parquet"))])
        table = table.sort_by("index")
        episode = _column(table, "episode_index")
        keep = np.isin(episode, np.unique(episode)[:n_episodes]) if n_episodes else np.ones(len(episode), bool)
        episode = episode[keep]
        frame_index = _column(table, "frame_index")[keep]
        state = _column(table, "observation.state")[keep].astype(np.float32)
        action = _column(table, "action")[keep].astype(np.float32)

        self.stats = {
            "state_mean": state.mean(0), "state_std": state.std(0),
            "action_mean": action.mean(0), "action_std": action.std(0),
        }
        self.state = (state - self.stats["state_mean"]) / (self.stats["state_std"] + 1e-8)
        self.action = (action - self.stats["action_mean"]) / (self.stats["action_std"] + 1e-8)

        _, starts, counts = np.unique(episode, return_index=True, return_counts=True)
        self.episode_end = np.repeat(starts + counts, counts)
        self.n_episodes, self.n_frames = len(starts), len(episode)

        ep_meta = pa.concat_tables([pq.read_table(p) for p in sorted(root.glob("meta/episodes/*/*.parquet"))])
        frames_dir = cache / "frames" / repo_id.replace("/", "__")
        frames_dir.mkdir(parents=True, exist_ok=True)
        self.frames = {}
        for cam in self.cameras:
            path = frames_dir / f"{cam}_{self.n_episodes}ep.npy"
            if not path.exists():
                print(f"decoding {cam} -> {path}", flush=True)
                _decode_camera(root, info, cam, ep_meta, episode, frame_index, path)
            self.frames[cam] = np.load(path, mmap_mode="r")

    def sample(self, rng: np.random.Generator, batch_size: int, chunk_size: int) -> dict:
        idx = np.sort(rng.integers(0, self.n_frames, batch_size))
        end = self.episode_end[idx][:, None]
        steps = idx[:, None] + np.arange(chunk_size)
        return {
            "observation.state": self.state[idx],
            "images": [np.asarray(self.frames[cam][idx]) for cam in self.cameras],
            "action": self.action[np.minimum(steps, end - 1)],
            "action_is_pad": steps >= end,
        }


def batch_iterator(ds: Dataset, batch_size: int, chunk_size: int, seed: int, n_threads: int = 4):
    q = queue.Queue(maxsize=16)

    def worker(i):
        rng = np.random.default_rng(seed + i)
        while True:
            q.put(ds.sample(rng, batch_size, chunk_size))

    for i in range(n_threads):
        threading.Thread(target=worker, args=(i,), daemon=True).start()
    while True:
        yield q.get()


# ----------------------------------------------------------------------------- model


def sinusoid_1d(n: int, d: int) -> np.ndarray:
    pos = np.arange(n)[:, None]
    j = np.arange(d)[None, :]
    angle = pos / np.power(10000, 2 * (j // 2) / d)
    return np.where(j % 2 == 0, np.sin(angle), np.cos(angle)).astype(np.float32)


def sinusoid_2d(h: int, w: int, half_dim: int, temperature: float = 10000, eps: float = 1e-6) -> np.ndarray:
    y = np.arange(1, h + 1, dtype=np.float32)[:, None].repeat(w, axis=1) / (h + eps) * 2 * np.pi
    x = np.arange(1, w + 1, dtype=np.float32)[None, :].repeat(h, axis=0) / (w + eps) * 2 * np.pi
    inv_freq = temperature ** (2 * (np.arange(half_dim) // 2) / half_dim)

    def encode(r):
        a = r[..., None] / inv_freq
        return np.stack([np.sin(a[..., 0::2]), np.cos(a[..., 1::2])], axis=-1).reshape(h, w, half_dim)

    return np.concatenate([encode(y), encode(x)], axis=-1).astype(np.float32)


class FrozenBN(nn.Module):
    @nn.compact
    def __call__(self, x):
        c = x.shape[-1]
        mean = self.variable("frozen", "mean", jnp.zeros, (c,)).value
        var = self.variable("frozen", "var", jnp.ones, (c,)).value
        scale = self.variable("frozen", "scale", jnp.ones, (c,)).value
        bias = self.variable("frozen", "bias", jnp.zeros, (c,)).value
        return (x - mean) * jax.lax.rsqrt(var + 1e-5) * scale + bias


class BasicBlock(nn.Module):
    features: int
    stride: int = 1

    @nn.compact
    def __call__(self, x):
        s = (self.stride, self.stride)
        y = nn.Conv(self.features, (3, 3), s, padding=((1, 1), (1, 1)), use_bias=False, name="conv1")(x)
        y = nn.relu(FrozenBN(name="bn1")(y))
        y = nn.Conv(self.features, (3, 3), padding=((1, 1), (1, 1)), use_bias=False, name="conv2")(y)
        y = FrozenBN(name="bn2")(y)
        if self.stride != 1 or x.shape[-1] != self.features:
            x = nn.Conv(self.features, (1, 1), s, use_bias=False, name="downsample_conv")(x)
            x = FrozenBN(name="downsample_bn")(x)
        return nn.relu(y + x)


class ResNet18(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = nn.Conv(64, (7, 7), (2, 2), padding=((3, 3), (3, 3)), use_bias=False, name="conv1")(x)
        x = nn.relu(FrozenBN(name="bn1")(x))
        x = nn.max_pool(x, (3, 3), (2, 2), padding=((1, 1), (1, 1)))
        for i, (features, stride) in enumerate([(64, 1), (128, 2), (256, 2), (512, 2)], start=1):
            x = BasicBlock(features, stride, name=f"layer{i}_0")(x)
            x = BasicBlock(features, 1, name=f"layer{i}_1")(x)
        return x


class EncoderLayer(nn.Module):
    cfg: Config

    @nn.compact
    def __call__(self, x, pos, mask, deterministic):
        c = self.cfg
        drop = lambda y: nn.Dropout(c.dropout)(y, deterministic=deterministic)  # noqa: E731
        qk = x + pos
        y = nn.MultiHeadDotProductAttention(num_heads=c.n_heads, dropout_rate=c.dropout)(
            qk, qk, x, mask=mask, deterministic=deterministic)
        x = nn.LayerNorm(epsilon=1e-5)(x + drop(y))
        y = nn.Dense(c.dim_model)(drop(nn.relu(nn.Dense(c.dim_feedforward)(x))))
        return nn.LayerNorm(epsilon=1e-5)(x + drop(y))


class DecoderLayer(nn.Module):
    cfg: Config

    @nn.compact
    def __call__(self, x, memory, query_pos, memory_pos, deterministic):
        c = self.cfg
        drop = lambda y: nn.Dropout(c.dropout)(y, deterministic=deterministic)  # noqa: E731
        qk = x + query_pos
        y = nn.MultiHeadDotProductAttention(num_heads=c.n_heads, dropout_rate=c.dropout)(
            qk, qk, x, deterministic=deterministic)
        x = nn.LayerNorm(epsilon=1e-5)(x + drop(y))
        y = nn.MultiHeadDotProductAttention(num_heads=c.n_heads, dropout_rate=c.dropout)(
            x + query_pos, memory + memory_pos, memory, deterministic=deterministic)
        x = nn.LayerNorm(epsilon=1e-5)(x + drop(y))
        y = nn.Dense(c.dim_model)(drop(nn.relu(nn.Dense(c.dim_feedforward)(x))))
        return nn.LayerNorm(epsilon=1e-5)(x + drop(y))


class ACT(nn.Module):
    cfg: Config

    @nn.compact
    def __call__(self, batch: dict, train: bool):
        c = self.cfg
        D = c.dim_model
        state = batch["observation.state"]
        B = state.shape[0]
        det = not train
        normal1 = nn.initializers.normal(1.0)

        if train:
            cls = jnp.broadcast_to(self.param("vae_cls", normal1, (1, D))[None], (B, 1, D))
            state_tok = nn.Dense(D, name="vae_state_proj")(state)[:, None]
            action_tok = nn.Dense(D, name="vae_action_proj")(batch["action"])
            x = jnp.concatenate([cls, state_tok, action_tok], axis=1)
            pos = jnp.asarray(sinusoid_1d(c.chunk_size + 2, D))[None]
            mask = jnp.concatenate([jnp.ones((B, 2), bool), ~batch["action_is_pad"]], axis=1)[:, None, None, :]
            for i in range(c.n_vae_encoder_layers):
                x = EncoderLayer(c, name=f"vae_encoder_{i}")(x, pos, mask, det)
            mu, logvar = jnp.split(nn.Dense(2 * c.latent_dim, name="vae_latent_out")(x[:, 0]), 2, axis=-1)
            z = mu + jnp.exp(0.5 * logvar) * jax.random.normal(self.make_rng("latent"), mu.shape)
        else:
            mu = logvar = None
            z = jnp.zeros((B, c.latent_dim))

        tokens = [nn.Dense(D, name="latent_proj")(z)[:, None], nn.Dense(D, name="state_proj")(state)[:, None]]
        pos = [self.param("pos_1d", normal1, (2, D))[None]]
        backbone = ResNet18(name="backbone")
        img_proj = nn.Dense(D, name="img_proj")
        for img in batch["images"]:
            img = (img.astype(jnp.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
            feat = img_proj(backbone(img))
            _, h, w, _ = feat.shape
            tokens.append(feat.reshape(B, h * w, D))
            pos.append(jnp.asarray(sinusoid_2d(h, w, D // 2)).reshape(1, h * w, D))
        x = jnp.concatenate(tokens, axis=1)
        pos = jnp.concatenate(pos, axis=1)

        for i in range(c.n_encoder_layers):
            x = EncoderLayer(c, name=f"encoder_{i}")(x, pos, None, det)
        query_pos = self.param("query_pos", normal1, (c.chunk_size, D))[None]
        y = jnp.zeros((B, c.chunk_size, D))
        for i in range(c.n_decoder_layers):
            y = DecoderLayer(c, name=f"decoder_{i}")(y, x, query_pos, pos, det)
        y = nn.LayerNorm(epsilon=1e-5, name="decoder_norm")(y)
        return nn.Dense(c.action_dim, name="action_head")(y), (mu, logvar)


def load_imagenet_resnet18(params: dict, frozen: dict) -> tuple[dict, dict]:
    """Copy torchvision's ImageNet ResNet18 weights (via timm/resnet18.tv_in1k) into the Flax backbone."""
    w = load_file(hf_hub_download("timm/resnet18.tv_in1k", "model.safetensors"))
    params = jax.tree_util.tree_map(np.asarray, params)
    frozen = jax.tree_util.tree_map(np.asarray, frozen)
    bp, bf = params["backbone"], frozen["backbone"]

    def conv(dst: dict, key: str):
        kernel = w[f"{key}.weight"].transpose(2, 3, 1, 0)
        assert dst["kernel"].shape == kernel.shape, (key, dst["kernel"].shape, kernel.shape)
        dst["kernel"] = kernel

    def bn(dst: dict, key: str):
        for name, tkey in [("mean", "running_mean"), ("var", "running_var"), ("scale", "weight"), ("bias", "bias")]:
            dst[name] = w[f"{key}.{tkey}"]

    conv(bp["conv1"], "conv1")
    bn(bf["bn1"], "bn1")
    for i in range(1, 5):
        for j in range(2):
            name, key = f"layer{i}_{j}", f"layer{i}.{j}"
            for k in (1, 2):
                conv(bp[name][f"conv{k}"], f"{key}.conv{k}")
                bn(bf[name][f"bn{k}"], f"{key}.bn{k}")
            if "downsample_conv" in bp[name]:
                conv(bp[name]["downsample_conv"], f"{key}.downsample.0")
                bn(bf[name]["downsample_bn"], f"{key}.downsample.1")
    return params, frozen


# ----------------------------------------------------------------------------- training


@flax.struct.dataclass
class TrainState:
    params: dict
    frozen: dict
    opt_state: optax.OptState
    step: jnp.ndarray


def make_optimizer(cfg: Config) -> optax.GradientTransformation:
    return optax.chain(optax.clip_by_global_norm(cfg.grad_clip), optax.adamw(cfg.lr, weight_decay=cfg.weight_decay))


def create_train_state(cfg: Config, model: ACT, batch: dict, rng, pretrained: bool = True) -> TrainState:
    variables = jax.jit(lambda b: model.init({"params": rng, "dropout": rng, "latent": rng}, b, train=True))(batch)
    params, frozen = variables["params"], variables["frozen"]
    if pretrained:
        params, frozen = load_imagenet_resnet18(params, frozen)
    params, frozen = jax.device_put(params), jax.device_put(frozen)
    return TrainState(params=params, frozen=frozen, opt_state=make_optimizer(cfg).init(params), step=jnp.array(0))


def act_loss(cfg: Config, actions_hat, mu, logvar, batch):
    abs_err = jnp.abs(batch["action"] - actions_hat)
    valid = (~batch["action_is_pad"])[..., None].astype(abs_err.dtype)
    l1 = (abs_err * valid).sum() / jnp.maximum(valid.sum() * abs_err.shape[-1], 1.0)
    kld = (-0.5 * (1 + logvar - mu**2 - jnp.exp(logvar))).sum(-1).mean()
    return l1 + cfg.kl_weight * kld, {"l1": l1, "kld": kld}


def make_train_step(cfg: Config, model: ACT):
    tx = make_optimizer(cfg)

    def loss_fn(params, frozen, batch, rng):
        r_drop, r_lat = jax.random.split(rng)
        actions_hat, (mu, logvar) = model.apply(
            {"params": params, "frozen": frozen}, batch, train=True, rngs={"dropout": r_drop, "latent": r_lat})
        return act_loss(cfg, actions_hat, mu, logvar, batch)

    @jax.jit
    def train_step(state: TrainState, batch: dict, rng):
        (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params, state.frozen, batch, rng)
        updates, opt_state = tx.update(grads, state.opt_state, state.params)
        params = optax.apply_updates(state.params, updates)
        metrics = {"loss": loss, **metrics, "grad_norm": optax.global_norm(grads)}
        return state.replace(params=params, opt_state=opt_state, step=state.step + 1), metrics

    return train_step


def save_checkpoint(out_dir: Path, state: TrainState, cfg: Config, stats: dict, cameras: list[str]) -> None:
    tmp = out_dir / "checkpoint.msgpack.tmp"
    tmp.write_bytes(flax.serialization.to_bytes(jax.device_get(state)))
    tmp.rename(out_dir / "checkpoint.msgpack")
    meta = {"config": dataclasses.asdict(cfg), "cameras": cameras, "step": int(state.step),
            "stats": {k: v.tolist() for k, v in stats.items()}}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))


def load_policy(out_dir: str):
    """Returns predict(state (B, Ds) raw, images list of (B, H, W, 3) uint8) -> (B, chunk, A) raw actions."""
    out = Path(out_dir)
    meta = json.loads((out / "meta.json").read_text())
    cfg = Config(**meta["config"])
    stats = {k: np.asarray(v, np.float32) for k, v in meta["stats"].items()}
    raw = flax.serialization.msgpack_restore((out / "checkpoint.msgpack").read_bytes())
    variables = {"params": raw["params"], "frozen": raw["frozen"]}
    model = ACT(cfg)

    @jax.jit
    def _predict(state, images):
        return model.apply(variables, {"observation.state": state, "images": images}, train=False)[0]

    def predict(state, images):
        s = (np.asarray(state, np.float32) - stats["state_mean"]) / (stats["state_std"] + 1e-8)
        a = np.asarray(_predict(s, [np.asarray(im) for im in images]))
        return a * (stats["action_std"] + 1e-8) + stats["action_mean"]

    return predict


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo-id", default="lerobot/aloha_sim_transfer_cube_human")
    p.add_argument("--cache-dir", default=os.environ.get("ACT_CACHE", "~/.cache/act-mini"))
    p.add_argument("--out-dir", default="runs/act")
    p.add_argument("--episodes", type=int, default=None, help="use only the first N episodes (for quick tests)")
    p.add_argument("--steps", type=int, default=100_000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--chunk-size", type=int, default=100)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=5_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-pretrained", action="store_true", help="random-init ResNet18 instead of ImageNet weights")
    p.add_argument("--resume", action="store_true", help="continue from <out-dir>/checkpoint.msgpack")
    p.add_argument("--wandb-project", default=None, help="log to Weights & Biases (needs WANDB_API_KEY)")
    p.add_argument("--wandb-name", default=None)
    args = p.parse_args()

    print("jax devices:", jax.devices(), flush=True)
    ds = Dataset(args.repo_id, args.cache_dir, args.episodes)
    print(f"dataset: {ds.n_episodes} episodes, {ds.n_frames} frames, cameras={ds.cameras}", flush=True)

    cfg = Config(state_dim=ds.state.shape[1], action_dim=ds.action.shape[1], n_cameras=len(ds.cameras),
                 chunk_size=args.chunk_size, lr=args.lr)
    model = ACT(cfg)
    rng = jax.random.PRNGKey(args.seed)
    rng, init_rng = jax.random.split(rng)
    batches = batch_iterator(ds, args.batch_size, cfg.chunk_size, args.seed)
    state = create_train_state(cfg, model, next(batches), init_rng, pretrained=not args.no_pretrained)
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(state.params))
    print(f"trainable params: {n_params / 1e6:.1f}M", flush=True)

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
                         dir=str(out_dir), config={**dataclasses.asdict(cfg), **vars(args)})

    train_step = make_train_step(cfg, model)
    t0, start = time.time(), int(state.step)
    for step in range(start, args.steps):
        rng, step_rng = jax.random.split(rng)
        state, metrics = train_step(state, next(batches), step_rng)
        if (step + 1) % args.log_every == 0 or step == start:
            m = {k: float(v) for k, v in metrics.items()}
            dt = time.time() - t0
            t0 = time.time()
            rate = (args.log_every if step != start else 1) / dt
            print(f"step {step + 1:>7}  loss {m['loss']:.4f}  l1 {m['l1']:.4f}  kld {m['kld']:.4f}  "
                  f"grad {m['grad_norm']:.2f}  {rate:.1f} it/s", flush=True)
            if run:
                run.log({**{f"train/{k}": v for k, v in m.items()}, "train/it_per_s": rate}, step=step + 1)
        if (step + 1) % args.save_every == 0 or step + 1 == args.steps:
            save_checkpoint(out_dir, state, cfg, ds.stats, ds.cameras)
            print(f"saved checkpoint at step {step + 1} -> {out_dir}", flush=True)
    if run:
        run.finish()


if __name__ == "__main__":
    main()
