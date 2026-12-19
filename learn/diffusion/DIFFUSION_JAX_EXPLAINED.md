# `diffusion_jax.py` explained, next to LeRobot's PyTorch

This walks through `diffusion_jax.py` top to bottom. Each piece has:

1. **JAX code**, as in the file.
2. **Line by line**: what each line does, with shapes.
3. **PyTorch**: which part of `modeling_diffusion.py` it replaces (the annotated torch code is in
   `DIFFUSION_EXPLAINED.md`, Part B).
4. **What changed**: the JAX ↔ PyTorch differences.

Every module was checked against LeRobot's PyTorch with the same weights by `check_vs_torch.py`. On a small
config (down_dims 32/64/128, 2 cameras, 24.2 M params, the same count in both), all 30 checks pass:

| check | max abs diff |
|---|---|
| ConvTranspose1d layer | 0 |
| ᾱ schedule / add_noise / DDPM & DDIM steps | ≤ 7e-7 |
| global_cond (ResNet18 + SpatialSoftmax, BN and GN variants, separate and shared encoders) | ≤ 3e-6 |
| U-Net output | ≤ 1.5e-6 |
| full sampler: DDIM 10 steps / DDPM 100 steps | ≤ 2e-5 / ≤ 7e-6 |
| training loss in train mode (BN batch statistics) | ≤ 1.2e-7 |
| BN running mean after a train step | ≤ 4e-9 |
| LR schedule, and weights after 30 Adam steps | ≤ 1e-11, ≤ 1.2e-7 |

For general JAX-vs-PyTorch ideas (weights outside the module, `jit`, RNG keys) see `../act/TORCH_VS_JAX.md`.

**Shapes in comments:** B batch, To = 2 obs steps, T = 64 horizon, A action dim, Ds state dim, n cameras,
K = 32 keypoints. **Layouts:** images NHWC `(N, H, W, 3)`, sequences `(B, T, C)`, channels last everywhere.

---

## 1. Config

```python
@dataclasses.dataclass(frozen=True)
class Config:
    state_dim: int = 2
    action_dim: int = 2
    n_cameras: int = 1
    n_obs_steps: int = 2
    horizon: int = 64
    n_action_steps: int = 32
    resize_shape: tuple[int, int] | None = None
    crop_shape: tuple[int, int] | None = None
    crop_is_random: bool = True
    use_group_norm: bool = False
    ...
    noise_scheduler_type: str = "DDPM"
    num_train_timesteps: int = 100
    beta_schedule: str = "squaredcos_cap_v2"
    ...
    lr: float = 1e-4
    betas: tuple[float, float] = (0.95, 0.999)
    adam_eps: float = 1e-8
    weight_decay: float = 1e-6
    warmup_steps: int = 500
    grad_clip: float = 10.0
```

- `frozen=True` makes the config hashable, so it can be a Flax module field and a static value under `jit`.
- It merges `DiffusionConfig` (model) with LeRobot's optimiser/scheduler presets. LeRobot spreads those across
  `AdamConfig` and `DiffuserSchedulerConfig`.
- `state_dim`, `action_dim` and `n_cameras` replace `input_features`/`output_features`. The JAX version just
  needs the numbers.

**What changed:** no `__post_init__` validation and no `crop_ratio` → `crop_shape` derivation. Pass
`crop_shape` directly.

---

## 2. `mish`

```python
def mish(x):
    return x * jnp.tanh(jax.nn.softplus(x))
```

`nn.Mish()` in PyTorch is a module. In JAX activations are plain functions.

---

## 3. `make_norm`: BatchNorm or GroupNorm

```python
def make_norm(cfg: Config, train: bool, name: str):
    if cfg.use_group_norm:
        return lambda x: nn.GroupNorm(num_groups=x.shape[-1] // 16, epsilon=1e-5, name=name)(x)
    return nn.BatchNorm(use_running_average=not train, momentum=0.9, epsilon=1e-5, name=name)
```

### Line by line
- Called from inside an `@nn.compact` method, so the layer it creates becomes a child of the caller under
  `name` ("bn1", "downsample_bn", …).
- **GroupNorm branch:** the group count depends on the channel count, which is only known when `x` arrives. The
  lambda waits for `x`. `x.shape[-1] // 16` = 16 channels per group, as in `_replace_submodules`'s
  `num_features // 16`. `epsilon=1e-5` matches torch (Flax's default is 1e-6).
- **BatchNorm branch:**
  - `use_running_average=not train`: eval uses the stored stats, train the batch's.
  - `momentum=0.9`: Flax keeps 0.9 of the old value, which is torch's `momentum=0.1`.
  - Its `mean`/`var` live in the `batch_stats` collection; `scale`/`bias` are in `params`.

### PyTorch
torchvision's `resnet18` has `nn.BatchNorm2d` everywhere. With `use_group_norm`, LeRobot calls
`_replace_submodules` to swap each one for `nn.GroupNorm` after construction (Part B.7).

### What changed
| JAX | PyTorch |
|---|---|
| choose the norm when building | build with BN, then replace modules in place |
| `use_running_average` argument | `.train()` / `.eval()` flag |
| `momentum=0.9` (keep fraction) | `momentum=0.1` (update fraction) |
| running var updated with the biased variance | with the unbiased variance (≈1e-5 relative difference) |

---

## 4. `BasicBlock` and `ResNet18Trunk`

```python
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
```

### Line by line
- This is the same ResNet18 as `act_jax.py`, with two changes: the norm comes from `make_norm`, and `train` is
  threaded through so BatchNorm knows its mode.
- `padding=((1, 1), (1, 1))`: explicit (top, bottom), (left, right) padding, so stride-2 convs give exactly
  torch's output size. `"SAME"` would pad differently for even inputs.
- Explicit `name=` on every layer gives readable weight paths (`backbone/layer3_0/downsample_bn/scale`). That's
  what the torch → Flax weight loader keys on.
- Shapes for an 84×84 crop: `(N, 84, 84, 3)` → conv1 `(N, 42, 42, 64)` → maxpool `(N, 21, 21, 64)` → layer1
  `(N, 21, 21, 64)` → layer2 `(N, 11, 11, 128)` → layer3 `(N, 6, 6, 256)` → layer4 `(N, 3, 3, 512)`.

### PyTorch
`nn.Sequential(*list(torchvision.models.resnet18(weights=...).children())[:-2])`. Its weight names are
`backbone.0` (conv1), `backbone.1` (bn1), `backbone.4–7` (layer1–4) `.{0,1}.{conv1,bn1,conv2,bn2,downsample.0,downsample.1}`.

### What changed
| JAX | PyTorch |
|---|---|
| NHWC, kernel `(kh, kw, Cin, Cout)` | NCHW, weight `(Cout, Cin, kh, kw)` → `transpose(2, 3, 1, 0)` |
| written out (~25 lines) | imported from torchvision |
| names `layer3_0/downsample_conv` | `4+2 .0.downsample.0` (indices) |

---

## 5. `SpatialSoftmax`

```python
class SpatialSoftmax(nn.Module):
    num_kp: int

    @nn.compact
    def __call__(self, x):                                     # (N, h, w, C)
        n, h, w, _ = x.shape
        x = nn.Conv(self.num_kp, (1, 1), name="nets")(x)      # (N, h, w, K)
        pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, w), np.linspace(-1.0, 1.0, h))
        grid = jnp.asarray(np.stack([pos_x.reshape(-1), pos_y.reshape(-1)], axis=1), jnp.float32)  # (h*w, 2)
        attention = jax.nn.softmax(x.reshape(n, h * w, self.num_kp), axis=1)
        return jnp.einsum("npk,pd->nkd", attention, grid)    # (N, K, 2)
```

### Line by line
- `nn.Conv(K, (1, 1))`: the learnable 512 → 32 channel mix (torch `self.nets`).
- `np.meshgrid(np.linspace(...))`: built with **numpy** at trace time, exactly as in torch (the linspace gotcha in
  Part B.5). It's a constant baked into the compiled program, so there's no `register_buffer`.
- `x.reshape(n, h*w, K)`: NHWC flattens to positions-major, and row-major `(h, w)` order matches torch's `(H, W)`
  flatten. So the grid rows line up.
- `softmax(axis=1)`: over positions, separately for every keypoint channel.
- `einsum("npk,pd->nkd")`: for each image `n` and keypoint `k`, `Σ_p attention[n,p,k] · grid[p,d]`, the expected
  (x, y). It's the same as torch's `attention @ pos_grid` after their reshape to `(N·K, h·w)`.

### What changed
| JAX | PyTorch |
|---|---|
| input shape known at call time | `input_shape` passed to the constructor (needs a dry run through the backbone) |
| grid is a trace-time constant | `register_buffer("pos_grid", ...)` |
| `einsum` on `(N, P, K)` | reshape to `(N·K, P)`, matmul, `view(N, K, 2)` |

---

## 6. `center_crop`, `random_crop`

```python
def center_crop(x, shape):
    _, H, W, _ = x.shape
    top, left = int(round((H - shape[0]) / 2.0)), int(round((W - shape[1]) / 2.0))
    return x[:, top: top + shape[0], left: left + shape[1]]


def random_crop(rng, x, shape):
    N, H, W, C = x.shape
    ky, kx = jax.random.split(rng)
    top = jax.random.randint(ky, (N,), 0, H - shape[0] + 1)
    left = jax.random.randint(kx, (N,), 0, W - shape[1] + 1)
    crop = lambda im, t, l: jax.lax.dynamic_slice(im, (t, l, 0), (shape[0], shape[1], C))
    return jax.vmap(crop)(x, top, left)
```

### Line by line
- `center_crop`: the same rounding as torchvision's `CenterCrop`. Shapes are static Python ints, so plain
  slicing works under `jit`.
- `random_crop`:
  - Each image gets its own `(top, left)`, drawn from the key.
  - Slicing at a *traced* offset needs `jax.lax.dynamic_slice`, because ordinary slicing needs Python ints.
    The slice *size* must still be static.
  - `jax.vmap(crop)` maps the per-image crop over the batch.

### What changed
torchvision's `RandomCrop` applied to a batched tensor picks **one** offset for the whole batch. The JAX version
picks one per image, which is slightly stronger augmentation. The eval path (centre crop) is identical. Set
`crop_is_random=False` to compare train mode exactly.

---

## 7. `RgbEncoder`

```python
class RgbEncoder(nn.Module):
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
```

### Line by line
- `jax.image.resize(..., "bilinear")`: antialiased bilinear by default, like torchvision's tensor `Resize`.
- `self.make_rng("crop")`: a key from the `"crop"` stream. The caller passes `rngs={"crop": key}` to `apply`.
- `.reshape(N, -1)`: `(N, 32, 2)` → `(N, 64)` in `[x₀, y₀, x₁, y₁, …]` order, like `torch.flatten(start_dim=1)`.
- `nn.Dense(64)` + ReLU: torch's `self.out` + `self.relu`.

### What changed
| JAX | PyTorch |
|---|---|
| `train` argument | `self.training` |
| `make_rng("crop")` | torchvision draws from torch's global RNG |
| no dry run: shapes are inferred on first call | `get_output_shape(self.backbone, dummy_shape)` to size SpatialSoftmax |

---

## 8. `timestep_embedding`

```python
def timestep_embedding(t, dim: int):
    half = dim // 2
    freqs = jnp.exp(jnp.arange(half) * -(math.log(10000) / (half - 1)))
    a = t.astype(jnp.float32)[:, None] * freqs[None, :]
    return jnp.concatenate([jnp.sin(a), jnp.cos(a)], axis=-1)
```

A line-for-line copy of `DiffusionSinusoidalPosEmb.forward` (B.8), written as a function because it has no
weights. `t` is `(B,)` int → `(B, dim)`.

---

## 9. `Conv1dBlock`

```python
class Conv1dBlock(nn.Module):
    features: int
    kernel_size: int
    n_groups: int = 8

    @nn.compact
    def __call__(self, x):
        p = self.kernel_size // 2
        x = nn.Conv(self.features, (self.kernel_size,), padding=((p, p),), name="conv")(x)
        return mish(nn.GroupNorm(num_groups=self.n_groups, epsilon=1e-5, name="norm")(x))
```

- `nn.Conv` with a 1-tuple kernel is a 1-D conv over axis 1 of `(B, T, C)`.
- `nn.GroupNorm` normalises over (time × channels-in-group) per sample, the same set of elements as torch's
  GroupNorm on `(B, C, T)`.

| JAX | PyTorch |
|---|---|
| `(B, T, C)` | `(B, C, T)` |
| kernel `(k, Cin, Cout)` | weight `(Cout, Cin, k)` → `transpose(2, 1, 0)` |
| `GroupNorm(num_groups=8, epsilon=1e-5)` | `GroupNorm(8, C)` (eps 1e-5 is torch's default) |

---

## 10. `CondResBlock`

```python
class CondResBlock(nn.Module):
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
```

### Line by line
- `nn.Dense(...)(mish(cond))`: torch's `nn.Sequential(nn.Mish(), nn.Linear(cond_dim, 2F))`. Flax infers
  `cond_dim`.
- `[:, None, :]`: `(B, 2F)` → `(B, 1, 2F)`, which broadcasts over **time** (axis 1). Torch uses `.unsqueeze(-1)`
  because its time axis is last.
- `emb[..., :F]` / `emb[..., F:]`: scale γ and bias β, split on the channel axis (last, here).
- `skip`: identity if the widths match, otherwise a 1×1 conv, chosen at trace time from the static shape.

| JAX | PyTorch |
|---|---|
| broadcast `(B, 1, 2F)` over `(B, T, F)` | `(B, 2F, 1)` over `(B, F, T)` |
| width check on `x.shape[-1]` at call time | `in_channels != out_channels` in `__init__` |

---

## 11. `Unet1d`

```python
class Unet1d(nn.Module):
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

        for i, d in enumerate(reversed(c.down_dims[:-1])):
            x = jnp.concatenate([x, skips.pop()], axis=-1)
            x = CondResBlock(c, d, name=f"up{i}_res1")(x, cond)
            x = CondResBlock(c, d, name=f"up{i}_res2")(x, cond)
            x = nn.ConvTranspose(d, (4,), (2,), padding=((2, 2),), transpose_kernel=True, name=f"up{i}_upsample")(x)

        x = Conv1dBlock(c.down_dims[0], c.kernel_size, 8, name="final_block")(x)
        return nn.Conv(c.action_dim, (1,), name="final_conv")(x)
```

### Line by line
- `x`: `(B, T, A)`, already channels-last, so there's **no `rearrange`** in or out.
- Timestep MLP: sinusoid(128) → Dense 512 → Mish → Dense 128, then concat with `global_cond` → the FiLM vector.
- **Encoder loop:**
  - It iterates over `down_dims` directly; torch builds `in_out` pairs, but `Dense`/`Conv` infer their input
    widths, so only the output widths are needed.
  - Each stage: two residual blocks, save the skip, then downsample unless it's the last stage.
  - The loop is unrolled at trace time; `name=f"down{i}_res1"` keeps every layer's weights separate.
- **Mid:** two residual blocks at the deepest width.
- **Decoder loop:**
  - `reversed(down_dims[:-1])` = (1024, 512): one stage fewer than the encoder, as in torch.
  - `skips.pop()` takes the deepest unused skip, so `skips[0]` is never used (the original quirk).
  - `concatenate(axis=-1)`: torch's `cat(dim=1)`, i.e. on channels.
  - The upsample is `ConvTranspose` with Flax padding 2 = torch padding 1 (Part A.2).
- Final Conv1dBlock (fixed 8 groups, as in torch) → 1×1 conv to `A`.

### What changed
| JAX | PyTorch |
|---|---|
| `@nn.compact`, layers built in the forward pass | `ModuleList`s of `[res, res, down]` built in `__init__` |
| channels-last, no rearrange | `rearrange("b t d -> b d t")` in and out |
| `ConvTranspose(..., padding=((2, 2),), transpose_kernel=True)` | `ConvTranspose1d(d, d, 4, 2, 1)` |
| no gradient checkpointing (wrap with `nn.remat` if memory is short) | `checkpoint(...)` when `gradient_checkpointing` |

---

## 12. `DiffusionModel`

```python
class DiffusionModel(nn.Module):
    cfg: Config

    def setup(self):
        c = self.cfg
        n_enc = c.n_cameras if c.use_separate_rgb_encoder_per_camera else 1
        self.rgb_encoders = [RgbEncoder(c) for _ in range(n_enc)]
        self.unet = Unet1d(c)

    def global_cond(self, batch, train: bool):
        state = batch["observation.state"]
        B, S = state.shape[:2]
        flat = [img.reshape(B * S, *img.shape[2:]) for img in batch["images"]]
        if self.cfg.use_separate_rgb_encoder_per_camera:
            feats = [enc(im, train).reshape(B, S, -1) for enc, im in zip(self.rgb_encoders, flat, strict=True)]
        else:
            n = len(flat)
            f = self.rgb_encoders[0](jnp.stack(flat, axis=1).reshape(B * S * n, *flat[0].shape[1:]), train)
            feats = [f.reshape(B, S, -1)]
        return jnp.concatenate([state, *feats], axis=-1).reshape(B, -1)

    def denoise(self, x, timestep, global_cond):
        return self.unet(x, timestep, global_cond)

    def __call__(self, batch, x, timestep, train: bool):
        return self.denoise(x, timestep, self.global_cond(batch, train))
```

### Line by line
- `setup` style, because the module needs **two entry points**: `global_cond` (once per plan) and `denoise`
  (100× per plan). A list of submodules assigned in `setup` gets the names `rgb_encoders_0`, `rgb_encoders_1`, ….
- `batch["images"]`: a list with one `(B, To, H, W, 3)` array per camera (instead of torch's single stacked
  `(B, To, n, C, H, W)` tensor).
- `img.reshape(B*S, ...)`: fold time into the batch, like `"b s n ... -> n (b s) ..."`.
- **Separate encoders:** each camera through its own ResNet, then back to `(B, To, 64)`.
- **Shared encoder:** stack cameras on axis 1 → `(B·S, n, H, W, 3)` → reshape `(B·S·n, …)`. That's the
  `"(b s n)"` order, so BatchNorm sees all cameras in one batch, as in torch. Then `(B, S, n·64)`.
- `concatenate([state, *feats], -1).reshape(B, -1)`: `(B, To, Ds + n·64)` → `(B, To·(Ds + n·64))`, the same
  order as torch's `cat(...).flatten(start_dim=1)`.
- `__call__` = encode + denoise, used for training and `init`.

### What changed
The torch `DiffusionModel` also owns the scheduler and the loss/sampling methods. In JAX the module holds only
weights, and sampling, loss and scheduler are plain functions (§13–15). That keeps the module pure and lets each
function be `jit`-compiled on its own.

---

## 13. Noise schedulers

```python
def make_alphas_cumprod(cfg: Config) -> np.ndarray:
    N = cfg.num_train_timesteps
    if cfg.beta_schedule == "squaredcos_cap_v2":
        alpha_bar = lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
        betas = np.array([min(1 - alpha_bar((i + 1) / N) / alpha_bar(i / N), 0.999) for i in range(N)], np.float32)
    elif ...  # "linear", "scaled_linear"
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
        x0 = (x - jnp.sqrt(1 - ac_t) * model_output) / jnp.sqrt(ac_t)
        eps = model_output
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
```

### Line by line
- `make_alphas_cumprod`: diffusers' `betas_for_alpha_bar` + `cumprod`, in float32 like torch. It's computed once
  in numpy, since there's nothing to differentiate.
- `add_noise`: `[t]` gathers ᾱ per sample → `(B,)`, then `[:, None, None]` → `(B, 1, 1)` to broadcast over
  `(B, T, A)`.
- `inference_schedule`:
  - Precomputes, for every inference step, `t`, `ᾱ_t` and `ᾱ_prev` (1.0 past the start: diffusers'
    `one` / `set_alpha_to_one`).
  - They're arrays, so `lax.scan` can step through them.
  - `ts` equals diffusers' `scheduler.timesteps` exactly (checked).
- `scheduler_step`: the formulas of Part 0.3 with per-step β/α. This one function covers diffusers' DDPM and
  DDIM `step()`.
  - The noise is an **argument**: diffusers draws it inside `step()`, but JAX functions can't hide randomness.
  - `jnp.where(t > 0, …)`: no noise at the last step, written without a Python `if` because `t` is traced inside
    `scan`.

### What changed
~40 lines instead of the diffusers dependency. diffusers supports more options (thresholding, other variance
types, "trailing" spacing). This implements only what LeRobot's config can reach.

---

## 14. `make_sampler`: the reverse loop as one compiled `scan`

```python
def make_sampler(cfg: Config, model: DiffusionModel):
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
```

### Line by line
- `method=DiffusionModel.global_cond`: encode the observation **once**, in eval mode (BN running stats, centre
  crop).
- `noise=None`: Python-level default, so `jit` traces one version without noise and one with. Tests pass a fixed
  `noise` to compare with torch.
- `body(x, inp)`: one denoising step. The carry is the current sample `x`, and `inp` is this step's
  `(t, ᾱ_t, ᾱ_prev, key)`.
- `jax.lax.scan(body, x, (...))`: runs `body` for each row of the stacked inputs (100 rows for DDPM). The U-Net is
  compiled once, not 100 times.
- `jax.random.split(k_steps, len(ts))`: an independent key per step, which gives torch's fresh noise per step.
- `x[:, start: start + Ta]`: drop the t-1 action and keep the Ta executed ones.

### What changed
| JAX | PyTorch |
|---|---|
| `lax.scan` over precomputed schedule arrays | Python `for t in scheduler.timesteps` |
| per-step noise from split keys | `randn` inside `scheduler.step` |
| everything (encoder + 100 U-Net calls) in one `jit` | eager, or `torch.compile` on the U-Net only |

---

## 15. Training: loss, state, optimiser, step

```python
def diffusion_loss(cfg, alphas_cumprod, pred, eps, batch):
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


def make_optimizer(cfg, total_steps):
    schedule = optax.warmup_cosine_decay_schedule(0.0, cfg.lr, cfg.warmup_steps, total_steps, end_value=0.0)
    return optax.chain(
        optax.clip_by_global_norm(cfg.grad_clip),
        optax.add_decayed_weights(cfg.weight_decay),
        optax.scale_by_adam(b1=cfg.betas[0], b2=cfg.betas[1], eps=cfg.adam_eps),
        optax.scale_by_learning_rate(schedule),
    )


def make_train_step(cfg, model, total_steps):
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
    def train_step(state, batch, rng):
        (loss, batch_stats), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            state.params, state.batch_stats, batch, rng)
        updates, opt_state = tx.update(grads, state.opt_state, state.params)
        params = optax.apply_updates(state.params, updates)
        return TrainState(params, batch_stats, opt_state, state.step + 1), {
            "loss": loss, "grad_norm": optax.global_norm(grads)}

    return train_step
```

### Line by line
- `TrainState.batch_stats`: BN running stats travel with the params but **aren't trained**. They're returned as
  `aux` from the loss, so `value_and_grad` doesn't differentiate them. (ACT's `frozen` collection played a
  similar role but never changed.)
- `mutable=["batch_stats"]`: train-mode BN returns `(output, {"batch_stats": new_stats})`. With GroupNorm the
  dict is empty, so `.get(..., batch_stats)` keeps the (empty) old one.
- Three keys from one: noise ε, timesteps t, crop offsets, all reproducible from the step's key.
- `make_optimizer`:
  - **Adam with L2**, not AdamW: torch's `Adam(weight_decay=wd)` adds `wd·w` to the gradient before the moment
    estimates. `add_decayed_weights` placed before `scale_by_adam` does the same. AdamW would apply the decay
    after Adam's scaling.
  - Clipping comes first, as LeRobot's train loop clips before `optimizer.step()`.
  - `warmup_cosine_decay_schedule(0, lr, 500, total)` equals diffusers' `get_cosine_schedule_with_warmup`
    (checked to 1e-11).

### What changed
| JAX | PyTorch |
|---|---|
| loss is a free function of `pred`, `eps` | `compute_loss` method that also samples ε and t inside |
| BN stats returned explicitly via `mutable` | updated in place as a side effect of `forward` |
| one `optax.chain` | `torch.optim.Adam` + diffusers LR scheduler + `clip_grad_norm_` in the train loop |

---

## 16. `DiffusionRunner`: rollout with queues

```python
class DiffusionRunner:
    def __init__(self, cfg, model, variables, seed=0):
        self.cfg, self.variables = cfg, variables
        self.generate = make_sampler(cfg, model)
        self.rng = jax.random.PRNGKey(seed)
        self.reset()

    def reset(self):
        self.obs = deque(maxlen=self.cfg.n_obs_steps)
        self.actions = deque()

    def select_action(self, obs):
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
```

### Line by line
- The `while` fills the queue with copies of the first observation (`populate_queues`), then the normal
  `append` adds the current one. After that, `maxlen` drops the oldest automatically.
- `jnp.stack(..., 1)`: To observations of `(B, …)` → `(B, To, …)`.
- `self.rng, key = split(self.rng)`: a fresh key per plan. The runner is the one stateful object; everything it
  calls is pure.
- The chunk `(B, Ta, A)` is queued as Ta actions of `(B, A)`.

This class is the only stateful part, and it's not jitted. It's plain Python around the compiled `generate`.

---

## 17. Loading LeRobot weights into the JAX model

`check_vs_torch.py` contains `torch_to_flax(policy)`, which walks the torch `state_dict` and writes each tensor to
its Flax path:

| torch | Flax | conversion |
|---|---|---|
| `Conv2d.weight (O, I, kh, kw)` | `kernel (kh, kw, I, O)` | `transpose(2, 3, 1, 0)` |
| `Conv1d.weight (O, I, k)` | `kernel (k, I, O)` | `transpose(2, 1, 0)` |
| `ConvTranspose1d.weight (I, O, k)` | `kernel (k, O, I)` with `transpose_kernel=True` | `transpose(2, 1, 0)` |
| `Linear.weight (O, I)` | `kernel (I, O)` | `.T` |
| `BatchNorm/GroupNorm.weight`, `.bias` | `scale`, `bias` | none |
| `BatchNorm.running_mean / running_var` | `batch_stats/…/mean`, `var` | none |

So a checkpoint trained with `lerobot-train --policy.type=diffusion` can be run by the JAX sampler, and the
other way round.
