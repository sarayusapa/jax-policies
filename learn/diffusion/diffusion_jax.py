"""Diffusion Policy in JAX/Flax: a module-for-module port of LeRobot's
src/lerobot/policies/diffusion/modeling_diffusion.py (Chi et al. 2023, https://arxiv.org/abs/2303.04137).

Layout differences from PyTorch, on purpose:
  * images are NHWC and 1D sequences are (B, T, C): Flax convs put channels last, so the U-Net never has to
    rearrange "b t d -> b d t" like the PyTorch one does.
  * the DDPM / DDIM schedulers (diffusers in LeRobot) are re-implemented below in ~40 lines of jnp.
  * the reverse-diffusion loop is a jax.lax.scan, so the whole 100-step sampler compiles to one XLA program.

check_vs_torch.py loads the same weights into both and checks that the outputs match.
"""

import dataclasses
import math
from collections import deque

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax


# ----------------------------------------------------------------------------- config


@dataclasses.dataclass(frozen=True)
class Config:
    # inputs / outputs (defaults: PushT, 2-D state, 2-D action, one 96x96 camera)
    state_dim: int = 2
    action_dim: int = 2
    n_cameras: int = 1
    n_obs_steps: int = 2          # observations t-1 and t condition the policy
    horizon: int = 64             # length of the denoised action sequence, starting at t-1
    n_action_steps: int = 32      # how many of those are executed before re-planning
    # vision
    resize_shape: tuple[int, int] | None = None
    crop_shape: tuple[int, int] | None = None
    crop_is_random: bool = True
    use_group_norm: bool = False  # False: BatchNorm (needed for ImageNet weights); True: GroupNorm, from scratch
    spatial_softmax_num_keypoints: int = 32
    use_separate_rgb_encoder_per_camera: bool = True
    # U-Net
    down_dims: tuple[int, ...] = (512, 1024, 2048)
    kernel_size: int = 5
    n_groups: int = 8
    diffusion_step_embed_dim: int = 128
    use_film_scale_modulation: bool = True
    # noise scheduler
    noise_scheduler_type: str = "DDPM"   # or "DDIM"
    num_train_timesteps: int = 100
    beta_schedule: str = "squaredcos_cap_v2"
    beta_start: float = 1e-4
    beta_end: float = 0.02
    prediction_type: str = "epsilon"     # or "sample"
    clip_sample: bool = True
    clip_sample_range: float = 1.0
    num_inference_steps: int | None = None  # None: same as num_train_timesteps
    do_mask_loss_for_padding: bool = False
    # optimisation (LeRobot preset: torch Adam with L2 weight decay, cosine schedule with warmup, clip 10)
    lr: float = 1e-4
    betas: tuple[float, float] = (0.95, 0.999)
    adam_eps: float = 1e-8
    weight_decay: float = 1e-6
    warmup_steps: int = 500
    grad_clip: float = 10.0


def mish(x):
    return x * jnp.tanh(jax.nn.softplus(x))


# ----------------------------------------------------------------------------- vision encoder


def make_norm(cfg: Config, train: bool, name: str):
    """torchvision's BatchNorm2d (trainable here, unlike ACT's frozen one), or the GroupNorm that LeRobot swaps in
    when `use_group_norm` (groups of 16 channels)."""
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
    """torchvision resnet18 without avgpool/fc: (N, H, W, 3) -> (N, H/32, W/32, 512)."""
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
    """Per keypoint channel, softmax over the h*w positions, then the expected (x, y) in [-1, 1]^2."""
    num_kp: int

    @nn.compact
    def __call__(self, x):                                     # (N, h, w, C)
        n, h, w, _ = x.shape
        x = nn.Conv(self.num_kp, (1, 1), name="nets")(x)      # (N, h, w, K)
        pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, w), np.linspace(-1.0, 1.0, h))
        grid = jnp.asarray(np.stack([pos_x.reshape(-1), pos_y.reshape(-1)], axis=1), jnp.float32)  # (h*w, 2)
        attention = jax.nn.softmax(x.reshape(n, h * w, self.num_kp), axis=1)
        return jnp.einsum("npk,pd->nkd", attention, grid)    # (N, K, 2)


def center_crop(x, shape):
    _, H, W, _ = x.shape
    top, left = int(round((H - shape[0]) / 2.0)), int(round((W - shape[1]) / 2.0))
    return x[:, top: top + shape[0], left: left + shape[1]]


def random_crop(rng, x, shape):
    """Independent offset per image (torchvision's RandomCrop on a batch uses one offset for the whole batch)."""
    N, H, W, C = x.shape
    ky, kx = jax.random.split(rng)
    top = jax.random.randint(ky, (N,), 0, H - shape[0] + 1)
    left = jax.random.randint(kx, (N,), 0, W - shape[1] + 1)
    crop = lambda im, t, l: jax.lax.dynamic_slice(im, (t, l, 0), (shape[0], shape[1], C))
    return jax.vmap(crop)(x, top, left)


class RgbEncoder(nn.Module):
    """(N, H, W, 3) normalised image -> (N, 2K) feature: [resize] -> [crop] -> ResNet18 -> SpatialSoftmax -> Linear+ReLU."""
    cfg: Config

    @nn.compact
    def __call__(self, x, train: bool):
        c = self.cfg
        if c.resize_shape is not None:
            x = jax.image.resize(x, (x.shape[0], *c.resize_shape, x.shape[-1]), "bilinear")
        if c.crop_shape is not None:
            if train and c.crop_is_random:
                x = random_crop(self.make_rng("crop"), x, c.crop_shape)
            else:
                x = center_crop(x, c.crop_shape)
        x = ResNet18Trunk(c, name="backbone")(x, train)
        x = SpatialSoftmax(c.spatial_softmax_num_keypoints, name="pool")(x).reshape(x.shape[0], -1)
        return nn.relu(nn.Dense(2 * c.spatial_softmax_num_keypoints, name="out")(x))


# ----------------------------------------------------------------------------- 1D conditional U-Net


def timestep_embedding(t, dim: int):
    half = dim // 2
    freqs = jnp.exp(jnp.arange(half) * -(math.log(10000) / (half - 1)))
    a = t.astype(jnp.float32)[:, None] * freqs[None, :]
    return jnp.concatenate([jnp.sin(a), jnp.cos(a)], axis=-1)


class Conv1dBlock(nn.Module):
    """Conv1d -> GroupNorm -> Mish, on (B, T, C)."""
    features: int
    kernel_size: int
    n_groups: int = 8

    @nn.compact
    def __call__(self, x):
        p = self.kernel_size // 2
        x = nn.Conv(self.features, (self.kernel_size,), padding=((p, p),), name="conv")(x)
        return mish(nn.GroupNorm(num_groups=self.n_groups, epsilon=1e-5, name="norm")(x))


class CondResBlock(nn.Module):
    """Two Conv1dBlocks with FiLM in between: out = scale(cond) * conv1(x) + bias(cond); out = conv2(out) + skip(x)."""
    cfg: Config
    features: int

    @nn.compact
    def __call__(self, x, cond):
        c, F = self.cfg, self.features
        out = Conv1dBlock(F, c.kernel_size, c.n_groups, name="conv1")(x)
        emb = nn.Dense(2 * F if c.use_film_scale_modulation else F, name="cond_encoder")(mish(cond))[:, None, :]
        if c.use_film_scale_modulation:
            out = emb[..., :F] * out + emb[..., F:]
        else:
            out = out + emb
        out = Conv1dBlock(F, c.kernel_size, c.n_groups, name="conv2")(out)
        skip = x if x.shape[-1] == F else nn.Conv(F, (1,), name="residual_conv")(x)
        return out + skip


class Unet1d(nn.Module):
    """(B, horizon, action_dim) noisy actions + timestep + global cond -> (B, horizon, action_dim) prediction."""
    cfg: Config

    @nn.compact
    def __call__(self, x, timestep, global_cond):
        c = self.cfg
        D = c.diffusion_step_embed_dim
        t = timestep_embedding(timestep, D)
        t = nn.Dense(D, name="step_fc2")(mish(nn.Dense(4 * D, name="step_fc1")(t)))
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

        # len(down_dims) - 1 decoder stages, each upsamples x2. The shallowest skip (skips[0]) is never used,
        # exactly as in LeRobot / the original code.
        for i, d in enumerate(reversed(c.down_dims[:-1])):
            x = jnp.concatenate([x, skips.pop()], axis=-1)
            x = CondResBlock(c, d, name=f"up{i}_res1")(x, cond)
            x = CondResBlock(c, d, name=f"up{i}_res2")(x, cond)
            # torch ConvTranspose1d(k=4, stride=2, padding=1) == lax transposed conv with padding k-1-p = 2
            x = nn.ConvTranspose(d, (4,), (2,), padding=((2, 2),), transpose_kernel=True, name=f"up{i}_upsample")(x)

        x = Conv1dBlock(c.down_dims[0], c.kernel_size, 8, name="final_block")(x)
        return nn.Conv(c.action_dim, (1,), name="final_conv")(x)


class DiffusionModel(nn.Module):
    cfg: Config

    def setup(self):
        c = self.cfg
        n_enc = c.n_cameras if c.use_separate_rgb_encoder_per_camera else 1
        self.rgb_encoders = [RgbEncoder(c) for _ in range(n_enc)]
        self.unet = Unet1d(c)

    def global_cond(self, batch, train: bool):
        """state (B, S, state_dim) + images [cam](B, S, H, W, 3) -> (B, S * (state_dim + n_cams * 2K))."""
        state = batch["observation.state"]
        B, S = state.shape[:2]
        flat = [img.reshape(B * S, *img.shape[2:]) for img in batch["images"]]
        if self.cfg.use_separate_rgb_encoder_per_camera:
            feats = [enc(im, train).reshape(B, S, -1) for enc, im in zip(self.rgb_encoders, flat, strict=True)]
        else:  # one encoder over all cameras at once ("(b s n) ..."), so BatchNorm sees them in one batch
            n = len(flat)
            f = self.rgb_encoders[0](jnp.stack(flat, axis=1).reshape(B * S * n, *flat[0].shape[1:]), train)
            feats = [f.reshape(B, S, -1)]
        return jnp.concatenate([state, *feats], axis=-1).reshape(B, -1)

    def denoise(self, x, timestep, global_cond):
        return self.unet(x, timestep, global_cond)

    def __call__(self, batch, x, timestep, train: bool):
        return self.denoise(x, timestep, self.global_cond(batch, train))


# ----------------------------------------------------------------------------- noise schedulers (DDPM / DDIM)


def make_alphas_cumprod(cfg: Config) -> np.ndarray:
    N = cfg.num_train_timesteps
    if cfg.beta_schedule == "squaredcos_cap_v2":
        alpha_bar = lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
        betas = np.array([min(1 - alpha_bar((i + 1) / N) / alpha_bar(i / N), 0.999) for i in range(N)], np.float32)
    elif cfg.beta_schedule == "linear":
        betas = np.linspace(cfg.beta_start, cfg.beta_end, N, dtype=np.float32)
    elif cfg.beta_schedule == "scaled_linear":
        betas = np.linspace(cfg.beta_start**0.5, cfg.beta_end**0.5, N, dtype=np.float32) ** 2
    else:
        raise ValueError(cfg.beta_schedule)
    return np.cumprod(1.0 - betas, dtype=np.float32)


def add_noise(alphas_cumprod, x0, noise, t):
    """q(x_t | x_0) = N(sqrt(abar_t) x_0, (1 - abar_t) I)."""
    a = jnp.asarray(alphas_cumprod)[t][:, None, None]
    return jnp.sqrt(a) * x0 + jnp.sqrt(1.0 - a) * noise


def inference_schedule(cfg: Config):
    """diffusers' "leading" spacing: t = [n-1, ..., 0] * (N // n); previous t = t - N // n (abar = 1 below 0)."""
    N = cfg.num_train_timesteps
    n = cfg.num_inference_steps or N
    ratio = N // n
    ts = (np.arange(n) * ratio).round()[::-1].astype(np.int32)
    ac = make_alphas_cumprod(cfg)
    ac_prev = np.where(ts - ratio >= 0, ac[np.maximum(ts - ratio, 0)], 1.0).astype(np.float32)
    return ts, ac[ts], ac_prev


def scheduler_step(cfg: Config, model_output, t, ac_t, ac_prev, x, noise):
    """One reverse step x_t -> x_{t-1}. `noise` is only used by DDPM (and only for t > 0)."""
    if cfg.prediction_type == "epsilon":
        x0 = (x - jnp.sqrt(1 - ac_t) * model_output) / jnp.sqrt(ac_t)
        eps = model_output
    else:
        x0 = model_output
        eps = (x - jnp.sqrt(ac_t) * x0) / jnp.sqrt(1 - ac_t)
    if cfg.clip_sample:
        x0 = jnp.clip(x0, -cfg.clip_sample_range, cfg.clip_sample_range)
    if cfg.noise_scheduler_type == "DDIM":  # eta = 0: deterministic
        return jnp.sqrt(ac_prev) * x0 + jnp.sqrt(1 - ac_prev) * eps
    alpha_t = ac_t / ac_prev
    beta_t = 1 - alpha_t
    mean = (jnp.sqrt(ac_prev) * beta_t / (1 - ac_t)) * x0 + (jnp.sqrt(alpha_t) * (1 - ac_prev) / (1 - ac_t)) * x
    var = jnp.maximum((1 - ac_prev) / (1 - ac_t) * beta_t, 1e-20)   # "fixed_small" posterior variance
    return mean + jnp.where(t > 0, jnp.sqrt(var), 0.0) * noise


def make_sampler(cfg: Config, model: DiffusionModel):
    """jit-compiled generate_actions: obs -> (B, n_action_steps, action_dim) normalised actions."""
    ts, ac_t, ac_prev = (jnp.asarray(a) for a in inference_schedule(cfg))

    @jax.jit
    def generate_actions(variables, batch, rng, noise=None):
        B = batch["observation.state"].shape[0]
        cond = model.apply(variables, batch, False, method=DiffusionModel.global_cond)
        k_init, k_steps = jax.random.split(rng)
        x = noise if noise is not None else jax.random.normal(k_init, (B, cfg.horizon, cfg.action_dim))

        def body(x, inp):
            t, a, a_prev, key = inp
            out = model.apply(variables, x, jnp.full((B,), t), cond, method=DiffusionModel.denoise)
            return scheduler_step(cfg, out, t, a, a_prev, x, jax.random.normal(key, x.shape)), None

        x, _ = jax.lax.scan(body, x, (ts, ac_t, ac_prev, jax.random.split(k_steps, len(ts))))
        start = cfg.n_obs_steps - 1
        return x[:, start: start + cfg.n_action_steps]

    return generate_actions


# ----------------------------------------------------------------------------- training


def diffusion_loss(cfg: Config, alphas_cumprod, pred, eps, batch):
    target = eps if cfg.prediction_type == "epsilon" else batch["action"]
    se = (pred - target) ** 2
    if cfg.do_mask_loss_for_padding:
        mask = (~batch["action_is_pad"])[..., None].astype(se.dtype)
        return (se * mask).sum() / jnp.maximum(mask.sum() * se.shape[-1], 1.0)
    return se.mean()


@dataclasses.dataclass
class TrainState:
    params: dict
    batch_stats: dict
    opt_state: optax.OptState
    step: jnp.ndarray


jax.tree_util.register_dataclass(TrainState, data_fields=["params", "batch_stats", "opt_state", "step"],
                                 meta_fields=[])


def make_optimizer(cfg: Config, total_steps: int) -> optax.GradientTransformation:
    """torch Adam(weight_decay=wd) adds wd * w to the (clipped) gradient: that's add_decayed_weights before Adam,
    not AdamW. The LR follows diffusers' cosine schedule with linear warmup."""
    schedule = optax.warmup_cosine_decay_schedule(0.0, cfg.lr, cfg.warmup_steps, total_steps, end_value=0.0)
    return optax.chain(
        optax.clip_by_global_norm(cfg.grad_clip),
        optax.add_decayed_weights(cfg.weight_decay),
        optax.scale_by_adam(b1=cfg.betas[0], b2=cfg.betas[1], eps=cfg.adam_eps),
        optax.scale_by_learning_rate(schedule),
    )


def create_train_state(cfg: Config, model: DiffusionModel, batch: dict, rng, total_steps: int) -> TrainState:
    x = jnp.zeros((batch["observation.state"].shape[0], cfg.horizon, cfg.action_dim))
    t = jnp.zeros((x.shape[0],), jnp.int32)
    variables = model.init({"params": rng, "crop": rng}, batch, x, t, True)
    params = variables["params"]
    return TrainState(params, variables.get("batch_stats", {}), make_optimizer(cfg, total_steps).init(params),
                      jnp.array(0))


def make_train_step(cfg: Config, model: DiffusionModel, total_steps: int):
    tx = make_optimizer(cfg, total_steps)
    ac = jnp.asarray(make_alphas_cumprod(cfg))

    def loss_fn(params, batch_stats, batch, rng):
        k_eps, k_t, k_crop = jax.random.split(rng, 3)
        traj = batch["action"]
        eps = jax.random.normal(k_eps, traj.shape)
        t = jax.random.randint(k_t, (traj.shape[0],), 0, cfg.num_train_timesteps)
        pred, updates = model.apply({"params": params, "batch_stats": batch_stats}, batch,
                                    add_noise(ac, traj, eps, t), t, True,
                                    rngs={"crop": k_crop}, mutable=["batch_stats"])
        return diffusion_loss(cfg, ac, pred, eps, batch), updates.get("batch_stats", batch_stats)

    @jax.jit
    def train_step(state: TrainState, batch: dict, rng):
        (loss, batch_stats), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            state.params, state.batch_stats, batch, rng)
        updates, opt_state = tx.update(grads, state.opt_state, state.params)
        params = optax.apply_updates(state.params, updates)
        return TrainState(params, batch_stats, opt_state, state.step + 1), {
            "loss": loss, "grad_norm": optax.global_norm(grads)}

    return train_step


# ----------------------------------------------------------------------------- rollout policy


class DiffusionRunner:
    """LeRobot's select_action: keep the last n_obs_steps observations (the first one copied to fill the queue),
    and when the action queue is empty, denoise a horizon and queue n_action_steps of it."""

    def __init__(self, cfg: Config, model: DiffusionModel, variables: dict, seed: int = 0):
        self.cfg, self.variables = cfg, variables
        self.generate = make_sampler(cfg, model)
        self.rng = jax.random.PRNGKey(seed)
        self.reset()

    def reset(self):
        self.obs = deque(maxlen=self.cfg.n_obs_steps)
        self.actions = deque()

    def select_action(self, obs: dict):
        """obs: {"observation.state": (B, state_dim), "images": [cam](B, H, W, 3)}, already normalised."""
        while len(self.obs) < self.cfg.n_obs_steps - 1:
            self.obs.append(obs)
        self.obs.append(obs)
        if not self.actions:
            batch = {"observation.state": jnp.stack([o["observation.state"] for o in self.obs], 1),
                     "images": [jnp.stack([o["images"][i] for o in self.obs], 1)
                                for i in range(len(obs["images"]))]}
            self.rng, key = jax.random.split(self.rng)
            chunk = self.generate(self.variables, batch, key)
            self.actions.extend(chunk[:, i] for i in range(chunk.shape[1]))
        return self.actions.popleft()


if __name__ == "__main__":
    cfg = Config(state_dim=2, action_dim=2, n_cameras=2, horizon=16, n_action_steps=8, down_dims=(64, 128, 256),
                 crop_shape=(84, 84), num_inference_steps=10, warmup_steps=5)
    B, S, H, W = 4, cfg.n_obs_steps, 96, 96
    rng = jax.random.PRNGKey(0)
    k1, k2, k3, rng = jax.random.split(rng, 4)
    batch = {
        "observation.state": jax.random.normal(k1, (B, S, cfg.state_dim)),
        "images": [jax.random.normal(k, (B, S, H, W, 3)) for k in jax.random.split(k2, cfg.n_cameras)],
        "action": jnp.clip(jax.random.normal(k3, (B, cfg.horizon, cfg.action_dim)), -1, 1),
        "action_is_pad": jnp.zeros((B, cfg.horizon), bool),
    }
    model = DiffusionModel(cfg)
    steps = 50
    state = create_train_state(cfg, model, batch, rng, steps)
    print(f"trainable params: {sum(x.size for x in jax.tree_util.tree_leaves(state.params)):,}")
    train_step = make_train_step(cfg, model, steps)
    for i in range(steps):
        rng, k = jax.random.split(rng)
        state, m = train_step(state, batch, k)
        if i % 10 == 0 or i == steps - 1:
            print(i, {k: round(float(v), 4) for k, v in m.items()})

    runner = DiffusionRunner(cfg, model, {"params": state.params, "batch_stats": state.batch_stats})
    obs = {"observation.state": batch["observation.state"][:, -1], "images": [im[:, -1] for im in batch["images"]]}
    a = runner.select_action(obs)
    print("action:", a.shape, "queued:", len(runner.actions))
