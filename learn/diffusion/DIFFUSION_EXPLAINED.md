# Diffusion Policy from PyTorch to JAX: a complete, line-by-line guide

> **Who this is for:** you've been through `../act/ACT_EXPLAINED.md`, so Python, tensors, `nn.Module`, Flax, Optax,
> `jit` and RNG keys are familiar. This guide doesn't repeat them. It adds what Diffusion Policy needs on top.
> After reading it you should be able to (1) read every line of
> `src/lerobot/policies/diffusion/modeling_diffusion.py`, (2) write pseudocode for Diffusion Policy, and
> (3) turn it into JAX.
>
> **How it's organised**
> - **Part 0: The idea and the math.** What a diffusion policy is, how it differs from ACT, and the DDPM/DDIM
>   equations the code implements.
> - **Part A: New foundations.** Conv1d, transposed convs, Batch/Group norm, Mish, FiLM, spatial softmax,
>   diffusers' schedulers, `deque`, and on the JAX side `batch_stats`, `lax.scan` and `method=`.
> - **Part B: The code, line by line.** Every class and function in `modeling_diffusion.py`, commented, plus the
>   config defaults and the normalisation done by the processor.
> - **Part C: Writing it yourself.** Pseudocode, then a map to the tested JAX port in
>   `diffusion_jax.py`. `DIFFUSION_JAX_EXPLAINED.md` walks through that port next to
>   PyTorch, module by module.
>
> The JAX port was checked against LeRobot with identical weights by `check_vs_torch.py`:
> **30/30 checks pass**. These include the vision encoder, U-Net, both schedulers, the full 100-step DDPM sampler
> (max diff 7e-6), the training loss and 30 optimiser steps.

---

# PART 0 — THE IDEA AND THE MATH

## 0.1 Running example

Shapes below use LeRobot's defaults, which are tuned for **PushT** (push a T-shaped block with a 2-D pointer):

| Symbol | Meaning | Value |
|---|---|---|
| `B` | batch size | 64 |
| `To` | `n_obs_steps`, observations the policy looks at (t-1 and t) | 2 |
| `T` | `horizon`, length of the action sequence that gets denoised | 64 |
| `Ta` | `n_action_steps`, actions executed before re-planning | 32 |
| `A` | action dim | 2 |
| `Ds` | state dim | 2 |
| cams | cameras | 1, image `(3, 96, 96)`, cropped to `(84, 84)` |
| `K` | spatial-softmax keypoints | 32, so each camera gives a 2K = **64-dim** feature |
| `N` | `num_train_timesteps`, diffusion noise levels | 100 |
| down_dims | U-Net channel widths | (512, 1024, 2048) |

Model size at these defaults: **262.7 M parameters**, of which the U-Net is 251.5 M and the ResNet18 encoder 11.2 M.
ACT, for comparison, has 51.6 M. Most of Diffusion Policy is the 1-D U-Net.

## 0.2 ACT vs Diffusion Policy in one picture

Both predict a **chunk** of future actions from images + state. They differ in *how* the chunk comes out:

```
ACT:        obs ──► transformer ──► chunk                          (one forward pass, L1 loss, CVAE latent z)

Diffusion:  obs ──► encoder ──► cond ─┐
                                      ▼
            pure noise x_N ──► U-Net(x, t, cond) ──► x_{N-1} ──► … ──► x_0 = chunk   (N forward passes)
```

**Why bother?** If demonstrations contain two valid ways to do something (go left *or* right around an
obstacle), an L1/L2 regressor averages them and goes straight into the obstacle. A diffusion model learns the
whole *distribution* of action sequences and samples one mode. ACT gets around this with its CVAE latent `z`;
Diffusion Policy builds it in.

**Price:** inference runs the U-Net 100 times (DDPM), or ~10 times with DDIM, instead of once.

```
observation.state (B, 2, 2) ─────────────────────────────────────────┐
                                                                      │ concat per step,
observation.images (B, 2, 1, 3, 96, 96)                               │ then flatten the 2 steps
   └► crop 84×84 ► ResNet18 ► (512, 3, 3) ► SpatialSoftmax(32 kp) ► (32, 2) ► Linear+ReLU ► 64 ──┤
                                                                      ▼
                                                       global_cond (B, 2 × (2 + 64)) = (B, 132)
timestep t ► sinusoid(128) ► MLP ► (B, 128) ──────────────────────────┤ concat
                                                                      ▼
                                                        FiLM condition (B, 260)
                                                                      │ into every residual block
noisy actions x_t (B, 64, 2) ──► 1-D U-Net ───────────────────────────┴──► predicted noise ε̂ (B, 64, 2)
```

## 0.3 The math the code implements (DDPM)

Let `x_0` be a clean action sequence (normalised to [-1, 1]), shape `(T, A)`.

**Noise schedule.** Pick `β_1 … β_N` (small numbers that grow with t). Define `α_t = 1 - β_t` and
`ᾱ_t = α_1 · α_2 ⋯ α_t` ("alpha bar", `alphas_cumprod` in the code). ᾱ goes from ≈1 (almost clean) down to ≈0
(pure noise). LeRobot uses `squaredcos_cap_v2`, the cosine schedule of Nichol & Dhariwal:

```
ᾱ(s) = cos²( (s + 0.008) / 1.008 · π/2 ),     β_t = min(1 − ᾱ((t+1)/N) / ᾱ(t/N), 0.999)
```

**Forward process (adding noise).** It has a closed form, so any noise level can be sampled in one step:

```
x_t = √ᾱ_t · x_0 + √(1 − ᾱ_t) · ε,      ε ~ N(0, I)                 ← scheduler.add_noise
```

**Training.** Pick a random `t`, make `x_t`, ask the network for the noise that was added:

```
loss = ‖ ε − ε_θ(x_t, t, cond) ‖²       (mean squared error, "epsilon prediction")
```

With `prediction_type="sample"` the network predicts `x_0` instead and the loss is `‖x_0 − x̂_0‖²`.

**Sampling (reverse process, DDPM).** Start from `x_N ~ N(0, I)`. For t = N-1 … 0:

```
x̂_0  = ( x_t − √(1−ᾱ_t) · ε̂ ) / √ᾱ_t                  # the network's guess of the clean sequence
x̂_0  = clip(x̂_0, −1, 1)                              # clip_sample=True
μ    = √ᾱ_{t-1} · β_t / (1−ᾱ_t) · x̂_0  +  √α_t · (1−ᾱ_{t-1}) / (1−ᾱ_t) · x_t
σ²   = (1−ᾱ_{t-1}) / (1−ᾱ_t) · β_t                    # "fixed_small" variance
x_{t-1} = μ + σ · z,   z ~ N(0, I)   (no noise added at the last step, t = 0)
```

Here `ᾱ_{-1} = 1`, and `β_t`, `α_t` are the *per-step* values `1 − ᾱ_t/ᾱ_{t-1}` and `ᾱ_t/ᾱ_{t-1}`. That's how
diffusers writes them, and it matters when steps are skipped.

**DDIM** (`noise_scheduler_type="DDIM"`, η = 0) is deterministic and can skip steps (e.g. 10 instead of 100):

```
x_prev = √ᾱ_prev · x̂_0 + √(1 − ᾱ_prev) · ε̂
```

The network is the same; only the sampler changes. A DDPM-trained model can be sampled with DDIM.

**Why clip?** Actions are normalised to [-1, 1] (MIN_MAX), so a clean sequence can never leave that box. Clipping
`x̂_0` at every step stops the sampler from drifting into impossible actions. This is why `clip_sample` needs
MIN_MAX normalisation.

---

# PART A — NEW FOUNDATIONS

The ACT guide covers Python, tensor ops, Linear/Conv2d/LayerNorm/attention, Flax modules, Optax, `jit` and RNG
keys. These are the new pieces.

## A.1 `nn.Conv1d`: convolution along time

```python
conv = nn.Conv1d(in_channels=2, out_channels=512, kernel_size=5, padding=2)
y = conv(x)          # x: (B, C_in, T) → y: (B, C_out, T)
```

- A 1-D conv slides a window of `kernel_size` time steps along the sequence. Each output step is a weighted sum
  of `kernel_size × C_in` inputs. Weight shape: `(C_out, C_in, k)`.
- `padding = k // 2` keeps the length (`T` in, `T` out) for odd `k`.
- `stride=2` halves the length: `Conv1d(C, C, 3, stride=2, padding=1)` maps `T → T/2`. This is the U-Net's
  **downsample**.
- PyTorch puts **channels before time**: `(B, C, T)`. Flax puts channels last: `(B, T, C)`. So LeRobot rearranges
  `"b t d -> b d t"` on the way in and back on the way out; the JAX port doesn't need to.

| PyTorch | Flax |
|---|---|
| `nn.Conv1d(Cin, Cout, k, stride=s, padding=p)` | `nn.Conv(Cout, (k,), (s,), padding=((p, p),))` |
| weight `(Cout, Cin, k)` | kernel `(k, Cin, Cout)` → `w.transpose(2, 1, 0)` |
| input `(B, C, T)` | input `(B, T, C)` |

## A.2 `nn.ConvTranspose1d`: the upsample

```python
up = nn.ConvTranspose1d(C, C, kernel_size=4, stride=2, padding=1)   # (B, C, T) → (B, C, 2T)
```

A transposed conv runs the conv in reverse: each input step "paints" a `k`-wide patch into an output that's
`stride` times longer. Output length `= (T − 1)·stride − 2·padding + kernel = 2T` for (k=4, s=2, p=1).

In Flax: `nn.ConvTranspose(C, (4,), (2,), padding=((2, 2),), transpose_kernel=True)`. Two traps:
- **Padding means something different.** Flax pads the *dilated input*, PyTorch crops the output. Torch
  padding `p` corresponds to Flax padding `k − 1 − p` = 2.
- **Kernel layout.** With `transpose_kernel=True`, Flax uses PyTorch's semantics, and the torch weight
  `(Cin, Cout, k)` loads as `w.transpose(2, 1, 0)`. `check_vs_torch.py` confirms an exact match (diff 0.0).

## A.3 BatchNorm, GroupNorm, LayerNorm

All three compute `(x − mean) / √(var + ε) · γ + β`. They differ in **which elements share a mean/var**:

| Norm | statistics over | depends on batch? | used here |
|---|---|---|---|
| BatchNorm2d | (batch, H, W), per channel | **yes** (train mode) | ResNet18 backbone (default, needed for ImageNet weights) |
| GroupNorm(G) | (C/G channels × spatial), per sample, per group | no | U-Net blocks (G=8); backbone if `use_group_norm` (G = C/16) |
| LayerNorm | all features, per sample/token | no | ACT's transformer, not here |

**BatchNorm has two modes**, and this matters for Diffusion Policy because, unlike ACT's *frozen* BN, these BN layers
are trained:
- `model.train()`: normalise with the *current batch's* mean/var, **and** update running stats:
  `running = 0.9 · running + 0.1 · batch_stat` (PyTorch `momentum=0.1`).
- `model.eval()`: normalise with the stored running stats.

In Flax the running stats live in a separate collection, `batch_stats`. Train mode needs
`model.apply(..., mutable=["batch_stats"])`, which returns the updated stats alongside the output. Flax's
`momentum=0.9` means the same thing as PyTorch's `momentum=0.1`.
One small difference: PyTorch updates `running_var` with the *unbiased* batch variance (÷(n−1)), Flax with the
biased one (÷n). For the first BN layer (64 images × 42 × 42 positions) that is a relative difference of 1/n ≈ 1e-5.

**Why GroupNorm in the U-Net?** Its statistics don't depend on the batch, so training and sampling behave
identically. That matters when sampling with batch size 1.

## A.4 Mish

`mish(x) = x · tanh(softplus(x)) = x · tanh(ln(1 + eˣ))`. It's a smooth ReLU-like activation with a small negative
dip. PyTorch: `nn.Mish()`. JAX: define it yourself in one line.

## A.5 FiLM: how the condition gets into the network

**F**eature-w**i**se **L**inear **M**odulation. A small layer maps the condition vector to a per-channel scale `γ`
and shift `β`, and every time step of the feature map gets `γ ⊙ h + β`:

```python
emb = Linear(Mish(cond))            # (B, 2C)
scale, bias = emb[:, :C], emb[:, C:]
h = scale[:, :, None] * h + bias[:, :, None]     # (B, C, T): broadcast over time
```

Every residual block in the U-Net does this, so the observation and the noise level `t` steer every layer.
(`use_film_scale_modulation=False` keeps only the bias.)

## A.6 Spatial softmax: from a feature map to keypoints

ACT turned the 15×20 ResNet map into 300 tokens for attention. Diffusion Policy turns it into **K (x, y)
coordinates**:

1. A 1×1 conv maps 512 channels to K = 32 "keypoint" channels.
2. For each channel, a softmax over all h·w positions gives a probability map of where that keypoint is.
3. The expected position `Σ p(i,j) · (x_j, y_i)` over a grid spanning [-1, 1]² gives that keypoint's (x, y).

Output `(B, K, 2)` → flatten → `(B, 2K)`. That's a compact, differentiable "where are the important things"
summary, which is ideal for manipulation.

## A.7 `collections.deque`

A list with fast appends and pops at both ends, plus an optional `maxlen`. When full, appending drops the oldest
element:

```python
q = deque(maxlen=2); q.append(a); q.append(b); q.append(c)   # q == deque([b, c])
q.popleft()                                                   # → b
```

The policy uses one deque for the last `To` observations and one for queued actions.

## A.8 diffusers schedulers (what LeRobot imports)

```python
sched = DDPMScheduler(num_train_timesteps=100, beta_schedule="squaredcos_cap_v2", clip_sample=True,
                      clip_sample_range=1.0, prediction_type="epsilon")
sched.alphas_cumprod                     # (100,) ᾱ_t
sched.add_noise(x0, eps, t)              # forward process, t: (B,) long
sched.set_timesteps(n)                   # choose n inference steps → sched.timesteps = [99, 98, …, 0]
sched.step(model_output, t, x_t).prev_sample   # one reverse step, x_t → x_{t-1}
```

`set_timesteps(10)` with 100 train steps gives `[90, 80, …, 0]` ("leading" spacing: `arange(n) · (N//n)`
reversed). The DDPM `step` draws its own random noise internally. The JAX port passes that noise in explicitly
instead (part of JAX's explicit-randomness rule).

## A.9 PyTorch extras that appear but don't change the math

- `torch.compile(module, mode=...)`: JIT-compiles for speed (off by default). JAX's `jax.jit` plays this role.
- `torch.utils.checkpoint.checkpoint(fn, *args)`: **gradient checkpointing**. It doesn't store fn's activations
  and recomputes them in the backward pass, trading compute for memory. JAX equivalent: `jax.checkpoint`
  / `nn.remat`.
- `@torch.no_grad()`: don't build the autograd graph (inference). JAX never builds one unless you call `jax.grad`.
- `TypedDict`: a type hint for a dict with fixed keys. It has no runtime effect.

## A.10 JAX pieces new in this port

- **`mutable=["batch_stats"]`**: see A.3. `out, updates = model.apply(vars, ..., mutable=["batch_stats"])`.
- **`method=`**: `model.apply(vars, x, method=DiffusionModel.denoise)` runs a *different* method of the module
  than `__call__`. The sampler uses this to encode the observation once and then call only the U-Net 100 times.
- **`jax.lax.scan(f, carry, xs)`**: a compiled for-loop: `for x in xs: carry, y = f(carry, x)`. Writing the 100
  denoising steps as a Python loop under `jit` would unroll 100 copies of the U-Net into the program, which is
  slow to compile. `scan` compiles the body once.
- **`self.make_rng("crop")`**: a named random stream inside a module (like ACT's `"latent"`), used by random crop.

---

# PART B — THE CODE, LINE BY LINE

File: `src/lerobot/policies/diffusion/modeling_diffusion.py`. The classes appear in this order:

| Class / function | Role |
|---|---|
| `DiffusionPolicy` | wrapper: queues for rollout, `select_action`, `forward` (loss) |
| `_make_noise_scheduler` | builds a diffusers DDPM or DDIM scheduler |
| `DiffusionModel` | encoder + U-Net + scheduler: `conditional_sample`, `generate_actions`, `compute_loss` |
| `SpatialSoftmax` | feature map → keypoints (A.6) |
| `DiffusionRgbEncoder` | crop → ResNet18 → SpatialSoftmax → Linear+ReLU |
| `_replace_submodules` | swaps BatchNorm for GroupNorm |
| `DiffusionSinusoidalPosEmb` | timestep → sinusoid vector |
| `DiffusionConv1dBlock` | Conv1d → GroupNorm → Mish |
| `DiffusionConditionalUnet1d` | the denoiser |
| `DiffusionConditionalResidualBlock1d` | two conv blocks with FiLM |

## B.1 Imports

```python
import math                                   # math.log for the sinusoid
from collections import deque                 # observation / action queues (A.7)
from collections.abc import Callable          # type hints
from typing import TYPE_CHECKING, Any, TypedDict

import einops                                 # readable reshapes ("b s n ... -> (b s n) ...")
import numpy as np                            # meshgrid for SpatialSoftmax
import torch
import torch.nn.functional as F               # F.softmax, F.mse_loss
import torchvision                            # resnet18, Resize, CenterCrop, RandomCrop
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint # gradient checkpointing (A.9)

from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE
#   "action", "observation.environment_state", "observation.images", "observation.state"
from lerobot.utils.import_utils import _diffusers_available, require_package

if TYPE_CHECKING or _diffusers_available:     # diffusers is an optional extra: lerobot[diffusion]
    from diffusers.schedulers.scheduling_ddim import DDIMScheduler
    from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
else:
    DDIMScheduler = None                      # so the module still imports without diffusers
    DDPMScheduler = None
```

The "guarded optional import" pattern: the file imports fine without diffusers, and `require_package` raises a
clear error only when you actually build the policy.

## B.2 `DiffusionPolicy`: the wrapper

### B.2.1 Constructor, optimiser params, reset

```python
class DiffusionPolicy(PreTrainedPolicy):
    config_class = DiffusionConfig            # used by from_pretrained to parse config.json
    name = "diffusion"                        # registry name: --policy.type=diffusion

    def __init__(self, config: DiffusionConfig, **kwargs):
        require_package("diffusers", extra="diffusion")   # clear error if diffusers is missing
        super().__init__(config)
        config.validate_features()            # needs ≥1 image or env state; all images the same shape
        self.config = config
        self._queues: dict[str, deque[Tensor]] = {}       # filled in reset()
        self.diffusion = DiffusionModel(config)           # all the weights live here
        self.reset()

    def get_optim_params(self) -> dict:
        return self.diffusion.parameters()    # one LR for everything (ACT used a lower backbone LR)

    def reset(self):
        """Clear observation and action queues. Should be called on `env.reset()`"""
        self._queues = {
            OBS_STATE: deque(maxlen=self.config.n_obs_steps),     # last To states
            ACTION: deque(maxlen=self.config.n_action_steps),     # up to Ta queued actions
        }
        if self.config.image_features:
            self._queues[OBS_IMAGES] = deque(maxlen=self.config.n_obs_steps)
        if self.config.env_state_feature:
            self._queues[OBS_ENV_STATE] = deque(maxlen=self.config.n_obs_steps)
```

### B.2.2 `predict_action_chunk`

```python
    @torch.no_grad()
    def predict_action_chunk(self, batch, *, noise=None) -> Tensor:
        queues_populated = any(len(q) > 0 for q in self._queues.values())
        if queues_populated:                  # online (called from select_action): use the observation history
            batch = {k: torch.stack(list(self._queues[k]), dim=1) for k in batch if k in self._queues}
            #   each queue holds To tensors of (B, ...) → stack on dim 1 → (B, To, ...)
        else:                                 # offline (a dataloader batch): use the batch as given
            batch = dict(batch)
            if self.config.image_features:
                for key in self.config.image_features:
                    if batch[key].ndim == 4:  # (B, C, H, W) without a time dim → add one: (B, 1, C, H, W)
                        batch[key] = batch[key].unsqueeze(1)
                batch[OBS_IMAGES] = torch.stack([batch[key] for key in self.config.image_features], dim=-4)
                #   cameras stacked just before (C, H, W): (B, To, n_cams, C, H, W)
        actions = self.diffusion.generate_actions(batch, noise=noise)    # (B, Ta, A)
        return actions
```

### B.2.3 `select_action`: one action per env step

```python
    @torch.no_grad()
    def select_action(self, batch, *, noise=None) -> Tensor:
        if ACTION in batch:
            batch.pop(ACTION)                 # offline eval batches carry the ground truth; drop it
        if self.config.image_features:
            batch = dict(batch)               # shallow copy so the caller's dict isn't modified
            batch[OBS_IMAGES] = torch.stack([batch[key] for key in self.config.image_features], dim=-4)
            #   (B, n_cams, C, H, W): one time step
        self._queues = populate_queues(self._queues, batch)
        #   first call: copy the observation To times so the queue is full; later: append (oldest drops out)

        if len(self._queues[ACTION]) == 0:    # out of actions → plan again
            actions = self.predict_action_chunk(batch, noise=noise)          # (B, Ta, A)
            self._queues[ACTION].extend(actions.transpose(0, 1))             # Ta tensors of (B, A)
        action = self._queues[ACTION].popleft()                              # (B, A)
        return action
```

The docstring's table explains the timing. With To = 2 and the current step `n`, the denoised horizon starts at
`n − 1` (the oldest observation), and the executed actions are those for steps `n … n + Ta − 1`, which is index
`To − 1` onward in the horizon:

```
horizon index:    0      1      2   …   32     33  …  63
env step:        n-1     n     n+1  … n+31   n+32 … n+62
observation:     YES    YES     –         –      –
executed:         no    YES    YES  …  YES      no  …  no      (Ta = 32 of them)
```

So `n_action_steps ≤ horizon − n_obs_steps + 1`. The first predicted action (for step n-1, already past) is
thrown away. Predicting it anyway gives the model temporal context.

Unlike ACT, there's **no temporal ensembling**. Diffusion Policy runs open-loop for Ta steps and then re-plans
(receding horizon).

### B.2.4 `forward`: the training loss

```python
    def forward(self, batch) -> tuple[Tensor, None]:
        if self.config.image_features:
            batch = dict(batch)
            for key in self.config.image_features:
                if self.config.n_obs_steps == 1 and batch[key].ndim == 4:
                    batch[key] = batch[key].unsqueeze(1)       # make sure there's a time dim
            batch[OBS_IMAGES] = torch.stack([batch[key] for key in self.config.image_features], dim=-4)
        loss = self.diffusion.compute_loss(batch)
        return loss, None                     # LeRobot's train loop expects (loss, output_dict)
```

The dataset gives `observation.*` with `To` time steps (`observation_delta_indices = [-1, 0]`) and `action` with
`horizon` steps starting at t-1 (`action_delta_indices = [-1, 0, …, 62]`). Past the end of an episode, the last
action is copied and flagged in `action_is_pad`.

## B.3 `_make_noise_scheduler` and `_action_dim`

```python
def _make_noise_scheduler(name: str, **kwargs: Any) -> "DDPMScheduler | DDIMScheduler":
    require_package("diffusers", extra="diffusion")
    if name == "DDPM":
        return DDPMScheduler(**kwargs)        # all kwargs straight through (A.8)
    elif name == "DDIM":
        return DDIMScheduler(**kwargs)
    else:
        raise ValueError(f"Unsupported noise scheduler type {name}")

def _action_dim(config) -> int:
    action_feature = config.action_feature    # PolicyFeature(type=ACTION, shape=(A,)) or None
    if action_feature is None:
        raise ValueError("Diffusion Policy requires an action output feature ...")
    return action_feature.shape[0]            # A
```

## B.4 `DiffusionModel`

### B.4.1 Constructor

```python
class DiffusionModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        robot_state_feature = config.robot_state_feature
        if robot_state_feature is None:
            raise ValueError("Diffusion Policy requires a robot state input feature ...")

        global_cond_dim = robot_state_feature.shape[0]                  # start with Ds = 2
        if self.config.image_features:
            num_images = len(self.config.image_features)
            if self.config.use_separate_rgb_encoder_per_camera:         # default True: one ResNet per camera
                encoders = [DiffusionRgbEncoder(config) for _ in range(num_images)]
                self.rgb_encoder = nn.ModuleList(encoders)              # registers them as sub-modules
                global_cond_dim += encoders[0].feature_dim * num_images # + 64 per camera
            else:                                                       # one shared ResNet
                self.rgb_encoder = DiffusionRgbEncoder(config)
                global_cond_dim += self.rgb_encoder.feature_dim * num_images
        if self.config.env_state_feature:
            global_cond_dim += self.config.env_state_feature.shape[0]   # e.g. PushT keypoints instead of images

        self.unet = DiffusionConditionalUnet1d(config, global_cond_dim=global_cond_dim * config.n_obs_steps)
        #   per-step features (66) × To (2) = 132: both observations are concatenated
        if config.compile_model:
            self.unet = torch.compile(self.unet, mode=config.compile_mode)   # optional (A.9)

        self.noise_scheduler = _make_noise_scheduler(
            config.noise_scheduler_type,      # "DDPM"
            num_train_timesteps=config.num_train_timesteps,   # 100
            beta_start=config.beta_start,     # only used by "linear"/"scaled_linear" schedules
            beta_end=config.beta_end,
            beta_schedule=config.beta_schedule,               # "squaredcos_cap_v2" (§0.3)
            clip_sample=config.clip_sample,                   # True
            clip_sample_range=config.clip_sample_range,       # 1.0
            prediction_type=config.prediction_type,           # "epsilon"
        )
        if config.num_inference_steps is None:
            self.num_inference_steps = self.noise_scheduler.config.num_train_timesteps   # 100 by default
        else:
            self.num_inference_steps = config.num_inference_steps
```

### B.4.2 `conditional_sample`: the reverse-diffusion loop

```python
    def conditional_sample(self, batch_size, global_cond=None, generator=None, noise=None) -> Tensor:
        device = get_device_from_parameters(self)            # device of the first parameter
        dtype = get_dtype_from_parameters(self)
        sample = (                                           # x_N: (B, T, A)
            noise.to(device=device, dtype=dtype)
            if noise is not None
            else torch.randn(size=(batch_size, self.config.horizon, _action_dim(self.config)),
                             dtype=dtype, device=device, generator=generator)
        )
        self.noise_scheduler.set_timesteps(self.num_inference_steps)    # timesteps = [99, …, 0]
        for t in self.noise_scheduler.timesteps:
            model_output = self.unet(
                sample,
                torch.full(sample.shape[:1], t, dtype=torch.long, device=sample.device),   # (B,) all = t
                global_cond=global_cond,                     # the same cond at every step
            )                                                # ε̂: (B, T, A)
            sample = self.noise_scheduler.step(model_output, t, sample, generator=generator).prev_sample
            #   x_t → x_{t-1}, the DDPM update of §0.3
        return sample                                        # x_0: (B, T, A), normalised actions
```

### B.4.3 `_prepare_global_conditioning`

```python
    def _prepare_global_conditioning(self, batch) -> Tensor:
        batch_size, n_obs_steps = batch[OBS_STATE].shape[:2]          # B, To
        global_cond_feats = [batch[OBS_STATE]]                        # (B, To, Ds)
        if self.config.image_features:
            if self.config.use_separate_rgb_encoder_per_camera:
                images_per_camera = einops.rearrange(batch[OBS_IMAGES], "b s n ... -> n (b s) ...")
                #   (B, To, n, C, H, W) → (n, B·To, C, H, W): iterate over cameras, batch the time steps
                img_features_list = torch.cat(
                    [encoder(images) for encoder, images in zip(self.rgb_encoder, images_per_camera, strict=True)]
                )                                                     # (n·B·To, 64)
                img_features = einops.rearrange(
                    img_features_list, "(n b s) ... -> b s (n ...)", b=batch_size, s=n_obs_steps
                )                                                     # (B, To, n·64): cameras side by side
            else:
                img_features = self.rgb_encoder(
                    einops.rearrange(batch[OBS_IMAGES], "b s n ... -> (b s n) ...")
                )                                                     # all images in one batch
                img_features = einops.rearrange(
                    img_features, "(b s n) ... -> b s (n ...)", b=batch_size, s=n_obs_steps
                )
            global_cond_feats.append(img_features)
        if self.config.env_state_feature:
            global_cond_feats.append(batch[OBS_ENV_STATE])            # (B, To, De)
        return torch.cat(global_cond_feats, dim=-1).flatten(start_dim=1)
        #   (B, To, 66) → (B, 132): [state_{t-1}, img_{t-1}, state_t, img_t]
```

### B.4.4 `generate_actions`

```python
    def generate_actions(self, batch, noise=None) -> Tensor:
        batch_size, n_obs_steps = batch[OBS_STATE].shape[:2]
        assert n_obs_steps == self.config.n_obs_steps
        global_cond = self._prepare_global_conditioning(batch)       # (B, 132), computed ONCE
        actions = self.conditional_sample(batch_size, global_cond=global_cond, noise=noise)   # (B, 64, A)
        start = n_obs_steps - 1                                      # 1: skip the action for step t-1
        end = start + self.config.n_action_steps                     # 33
        actions = actions[:, start:end]                              # (B, 32, A)
        return actions
```

### B.4.5 `compute_loss`

```python
    def compute_loss(self, batch) -> Tensor:
        assert set(batch).issuperset({OBS_STATE, ACTION, "action_is_pad"})
        assert OBS_IMAGES in batch or OBS_ENV_STATE in batch
        n_obs_steps = batch[OBS_STATE].shape[1]
        horizon = batch[ACTION].shape[1]
        assert horizon == self.config.horizon
        assert n_obs_steps == self.config.n_obs_steps

        global_cond = self._prepare_global_conditioning(batch)       # (B, 132)

        trajectory = batch[ACTION]                                   # x_0: (B, 64, A)
        eps = torch.randn(trajectory.shape, device=trajectory.device)     # ε
        timesteps = torch.randint(low=0, high=self.noise_scheduler.config.num_train_timesteps,
                                  size=(trajectory.shape[0],), device=trajectory.device).long()
        #   one random noise level per sample: t ~ U{0, …, 99}
        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, eps, timesteps)   # x_t
        pred = self.unet(noisy_trajectory, timesteps, global_cond=global_cond)          # ε̂

        if self.config.prediction_type == "epsilon":
            target = eps
        elif self.config.prediction_type == "sample":
            target = batch[ACTION]
        else:
            raise ValueError(...)

        loss = F.mse_loss(pred, target, reduction="none")            # (B, 64, A), per element

        if self.config.do_mask_loss_for_padding:                      # default False (as in the original)
            in_episode_bound = ~batch["action_is_pad"]                # (B, 64) True = real action
            mask = in_episode_bound.unsqueeze(-1)                     # (B, 64, 1)
            num_valid = mask.sum() * loss.shape[-1]
            return (loss * mask).sum() / num_valid.clamp_min(1)
        return loss.mean()
```

Padded actions are copies of the episode's last action, so learning them teaches "stay still at the end". That's
why masking is off by default. ACT masks them.

## B.5 `SpatialSoftmax`

```python
class SpatialSoftmax(nn.Module):
    def __init__(self, input_shape, num_kp=None):
        super().__init__()
        assert len(input_shape) == 3
        self._in_c, self._in_h, self._in_w = input_shape              # (512, 3, 3) for an 84×84 crop
        if num_kp is not None:
            self.nets = torch.nn.Conv2d(self._in_c, num_kp, kernel_size=1)   # 512 → 32 channels
            self._out_c = num_kp
        else:
            self.nets = None
            self._out_c = self._in_c
        pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, self._in_w), np.linspace(-1.0, 1.0, self._in_h))
        #   pos_x[i, j] = x-coordinate of column j, pos_y[i, j] = y of row i, both (h, w) in [-1, 1]
        pos_x = torch.from_numpy(pos_x.reshape(self._in_h * self._in_w, 1)).float()
        pos_y = torch.from_numpy(pos_y.reshape(self._in_h * self._in_w, 1)).float()
        self.register_buffer("pos_grid", torch.cat([pos_x, pos_y], dim=1))   # (h·w, 2), moves with .to(device)

    def forward(self, features: Tensor) -> Tensor:
        if self.nets is not None:
            features = self.nets(features)                            # (B, K, h, w)
        features = features.reshape(-1, self._in_h * self._in_w)      # (B·K, h·w)
        attention = F.softmax(features, dim=-1)                       # where is each keypoint
        expected_xy = attention @ self.pos_grid                       # (B·K, 2): expected (x, y)
        feature_keypoints = expected_xy.view(-1, self._out_c, 2)      # (B, K, 2)
        return feature_keypoints
```

The comment about `torch.linspace` vs numpy is a real gotcha: the two differ in the last float bit, which was
enough to change success rates of released checkpoints. The JAX port uses numpy's `linspace` too.

## B.6 `DiffusionRgbEncoder`

```python
class DiffusionRgbEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.resize = torchvision.transforms.Resize(config.resize_shape) if config.resize_shape else None
        crop_shape = config.crop_shape                                 # (84, 84) for PushT
        if crop_shape is not None:
            self.do_crop = True
            self.center_crop = torchvision.transforms.CenterCrop(crop_shape)        # eval
            if config.crop_is_random:
                self.maybe_random_crop = torchvision.transforms.RandomCrop(crop_shape)  # train: augmentation
            else:
                self.maybe_random_crop = self.center_crop
        else:
            self.do_crop = False

        backbone_model = getattr(torchvision.models, config.vision_backbone)(
            weights=config.pretrained_backbone_weights)                # torchvision.models.resnet18(weights=...)
        self.backbone = nn.Sequential(*(list(backbone_model.children())[:-2]))
        #   children: conv1, bn1, relu, maxpool, layer1..4, avgpool, fc → drop the last two → feature map
        if config.use_group_norm:
            if config.pretrained_backbone_weights:
                raise ValueError("You can't replace BatchNorm in a pretrained model without ruining the weights!")
            self.backbone = _replace_submodules(
                root_module=self.backbone,
                predicate=lambda x: isinstance(x, nn.BatchNorm2d),
                func=lambda x: nn.GroupNorm(num_groups=x.num_features // 16, num_channels=x.num_features),
            )                                                          # every BN → GN with 16-channel groups

        images_shape = next(iter(config.image_features.values())).shape          # (3, 96, 96)
        if config.crop_shape is not None:
            dummy_shape_h_w = config.crop_shape
        elif config.resize_shape is not None:
            dummy_shape_h_w = config.resize_shape
        else:
            dummy_shape_h_w = images_shape[1:]
        dummy_shape = (1, images_shape[0], *dummy_shape_h_w)
        feature_map_shape = get_output_shape(self.backbone, dummy_shape)[1:]
        #   run a fake (1, 3, 84, 84) tensor through the backbone to learn the map shape → (512, 3, 3)

        self.pool = SpatialSoftmax(feature_map_shape, num_kp=config.spatial_softmax_num_keypoints)
        self.feature_dim = config.spatial_softmax_num_keypoints * 2   # 64
        self.out = nn.Linear(config.spatial_softmax_num_keypoints * 2, self.feature_dim)   # 64 → 64
        self.relu = nn.ReLU()

    def forward(self, x: Tensor) -> Tensor:                            # x: (N, 3, 96, 96), normalised
        if self.resize is not None:
            x = self.resize(x)
        if self.do_crop:
            if self.training:                                          # set by .train()/.eval()
                x = self.maybe_random_crop(x)                          # NB: one random offset for the whole batch
            else:
                x = self.center_crop(x)
        x = torch.flatten(self.pool(self.backbone(x)), start_dim=1)    # (N, 32, 2) → (N, 64)
        x = self.relu(self.out(x))
        return x                                                       # (N, 64)
```

In this LeRobot version the default is `pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1"` with
**trainable BatchNorm**. The original paper trained from scratch with GroupNorm (`use_group_norm=True`,
`pretrained_backbone_weights=None`); both configurations are supported.

## B.7 `_replace_submodules`

```python
def _replace_submodules(root_module, predicate, func):
    if predicate(root_module):
        return func(root_module)                                       # the root itself matches
    replace_list = [k.split(".") for k, m in root_module.named_modules(remove_duplicate=True) if predicate(m)]
    #   dotted names of every matching module, e.g. "4.0.bn1" → ["4", "0", "bn1"]
    for *parents, k in replace_list:                                   # star-unpacking: parents = all but last
        parent_module = root_module
        if len(parents) > 0:
            parent_module = root_module.get_submodule(".".join(parents))
        if isinstance(parent_module, nn.Sequential):
            src_module = parent_module[int(k)]                         # Sequential children are indexed
        else:
            src_module = getattr(parent_module, k)
        tgt_module = func(src_module)
        if isinstance(parent_module, nn.Sequential):
            parent_module[int(k)] = tgt_module
        else:
            setattr(parent_module, k, tgt_module)                      # swap in place
    assert not any(predicate(m) for _, m in root_module.named_modules(remove_duplicate=True))
    return root_module
```

In JAX there's nothing to replace: the port picks the norm when it builds each layer (`make_norm`).

## B.8 `DiffusionSinusoidalPosEmb`: the timestep encoding

```python
class DiffusionSinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim                                                 # 128

    def forward(self, x: Tensor) -> Tensor:                            # x: (B,) integer timesteps
        device = x.device
        half_dim = self.dim // 2                                       # 64
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)  # 64 frequencies from 1 to 1/10000
        emb = x.unsqueeze(-1) * emb.unsqueeze(0)                       # (B, 1) × (1, 64) → (B, 64)
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)                # (B, 128): [sin…, cos…]
        return emb
```

This differs from ACT's 1-D sinusoid in two ways: sin and cos are **concatenated** (not interleaved), and the
frequency spacing uses `half_dim − 1`. It's the standard diffusion-model timestep embedding.

## B.9 `DiffusionConv1dBlock`

```python
class DiffusionConv1dBlock(nn.Module):
    """Conv1d --> GroupNorm --> Mish"""
    def __init__(self, inp_channels, out_channels, kernel_size, n_groups=8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(inp_channels, out_channels, kernel_size, padding=kernel_size // 2),   # length kept
            nn.GroupNorm(n_groups, out_channels),                     # 8 groups
            nn.Mish(),
        )

    def forward(self, x):
        return self.block(x)                                          # (B, Cin, T) → (B, Cout, T)
```

## B.10 `DiffusionConditionalUnet1d`

### B.10.1 Constructor

```python
class DiffusionConditionalUnet1d(nn.Module):
    def __init__(self, config, global_cond_dim: int) -> None:
        super().__init__()
        self.config = config
        action_dim = _action_dim(config)                              # A = 2

        self.diffusion_step_encoder = nn.Sequential(
            DiffusionSinusoidalPosEmb(config.diffusion_step_embed_dim),                    # (B,) → (B, 128)
            nn.Linear(config.diffusion_step_embed_dim, config.diffusion_step_embed_dim * 4), # 128 → 512
            nn.Mish(),
            nn.Linear(config.diffusion_step_embed_dim * 4, config.diffusion_step_embed_dim), # 512 → 128
        )
        cond_dim = config.diffusion_step_embed_dim + global_cond_dim  # 128 + 132 = 260, what FiLM sees

        in_out = [(action_dim, config.down_dims[0])] + list(
            zip(config.down_dims[:-1], config.down_dims[1:], strict=True))
        #   [(2, 512), (512, 1024), (1024, 2048)]: (in, out) channels of each encoder stage

        common_res_block_kwargs = {
            "cond_dim": cond_dim, "kernel_size": config.kernel_size,   # 5
            "n_groups": config.n_groups,                               # 8
            "use_film_scale_modulation": config.use_film_scale_modulation,   # True
        }
        self.down_modules = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (len(in_out) - 1)
            self.down_modules.append(nn.ModuleList([
                DiffusionConditionalResidualBlock1d(dim_in, dim_out, **common_res_block_kwargs),
                DiffusionConditionalResidualBlock1d(dim_out, dim_out, **common_res_block_kwargs),
                nn.Conv1d(dim_out, dim_out, 3, 2, 1) if not is_last else nn.Identity(),   # T → T/2
            ]))

        self.mid_modules = nn.ModuleList([
            DiffusionConditionalResidualBlock1d(config.down_dims[-1], config.down_dims[-1], **common_res_block_kwargs),
            DiffusionConditionalResidualBlock1d(config.down_dims[-1], config.down_dims[-1], **common_res_block_kwargs),
        ])

        self.up_modules = nn.ModuleList([])
        for ind, (dim_out, dim_in) in enumerate(reversed(in_out[1:])):
            #   reversed([(512,1024), (1024,2048)]) = [(1024,2048), (512,1024)]: names swapped on purpose
            is_last = ind >= (len(in_out) - 1)                        # ind ∈ {0, 1}, never ≥ 2 → always False
            self.up_modules.append(nn.ModuleList([
                DiffusionConditionalResidualBlock1d(dim_in * 2, dim_out, **common_res_block_kwargs),
                #   ×2: x is concatenated with the encoder's skip of the same width
                DiffusionConditionalResidualBlock1d(dim_out, dim_out, **common_res_block_kwargs),
                nn.ConvTranspose1d(dim_out, dim_out, 4, 2, 1) if not is_last else nn.Identity(),   # T → 2T
            ]))

        self.final_conv = nn.Sequential(
            DiffusionConv1dBlock(config.down_dims[0], config.down_dims[0], kernel_size=config.kernel_size),
            nn.Conv1d(config.down_dims[0], action_dim, 1),            # 512 → A, 1×1
        )
```

Two quirks inherited from the original code:
- The up path's `is_last` is never true, so **every decoder stage upsamples**. There are 2 downsamples and
  2 upsamples, so it's consistent.
- There are 3 encoder skips but only 2 decoder stages, so **the first skip (full resolution) is never used.**
  The config check `horizon % 2**len(down_dims) == 0` (64 % 8) is also stricter than needed (only ÷4 is).

### B.10.2 `forward`, with the shape trace

```python
    def forward(self, x: Tensor, timestep, global_cond=None) -> Tensor:
        x = einops.rearrange(x, "b t d -> b d t")                     # (B, 64, 2) → (B, 2, 64): channels first
        timesteps_embed = self.diffusion_step_encoder(timestep)       # (B, 128)
        if global_cond is not None:
            global_feature = torch.cat([timesteps_embed, global_cond], axis=-1)   # (B, 260)
        else:
            global_feature = timesteps_embed
        use_gc = self.config.gradient_checkpointing and self.training

        encoder_skip_features: list[Tensor] = []
        for resnet, resnet2, downsample in self.down_modules:         # unpack each 3-module list
            if use_gc:
                x = checkpoint(resnet, x, global_feature, use_reentrant=False)
                x = checkpoint(resnet2, x, global_feature, use_reentrant=False)
            else:
                x = resnet(x, global_feature)
                x = resnet2(x, global_feature)
            encoder_skip_features.append(x)
            x = downsample(x)

        for mid_module in self.mid_modules:
            x = checkpoint(mid_module, x, global_feature, use_reentrant=False) if use_gc else mid_module(x, global_feature)

        for resnet, resnet2, upsample in self.up_modules:
            x = torch.cat((x, encoder_skip_features.pop()), dim=1)    # concat the deepest unused skip on channels
            x = resnet(x, global_feature)                             # (checkpointed if use_gc)
            x = resnet2(x, global_feature)
            x = upsample(x)

        x = self.final_conv(x)
        x = einops.rearrange(x, "b d t -> b t d")                     # back to (B, 64, 2)
        return x
```

| stage | after the two res blocks | skip saved | after down/upsample |
|---|---|---|---|
| down 0 | (B, 512, 64) | skip₀ (512, 64), **unused** | (B, 512, 32) |
| down 1 | (B, 1024, 32) | skip₁ (1024, 32) | (B, 1024, 16) |
| down 2 | (B, 2048, 16) | skip₂ (2048, 16) | (identity) |
| mid ×2 | (B, 2048, 16) | | |
| up 0 | cat skip₂ → (4096, 16) → (B, 1024, 16) | | (B, 1024, 32) |
| up 1 | cat skip₁ → (2048, 32) → (B, 512, 32) | | (B, 512, 64) |
| final | Conv1dBlock → (B, 512, 64) → 1×1 conv → (B, 2, 64) | | |

## B.11 `DiffusionConditionalResidualBlock1d`

```python
class DiffusionConditionalResidualBlock1d(nn.Module):
    def __init__(self, in_channels, out_channels, cond_dim, kernel_size=3, n_groups=8,
                 use_film_scale_modulation=False):
        super().__init__()
        self.use_film_scale_modulation = use_film_scale_modulation
        self.out_channels = out_channels
        self.conv1 = DiffusionConv1dBlock(in_channels, out_channels, kernel_size, n_groups=n_groups)
        cond_channels = out_channels * 2 if use_film_scale_modulation else out_channels
        self.cond_encoder = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, cond_channels))   # 260 → 2C
        self.conv2 = DiffusionConv1dBlock(out_channels, out_channels, kernel_size, n_groups=n_groups)
        self.residual_conv = (nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels
                              else nn.Identity())                      # 1×1 conv only when widths differ

    def forward(self, x, cond):                                        # x (B, Cin, T), cond (B, 260)
        out = self.conv1(x)                                            # (B, C, T)
        cond_embed = self.cond_encoder(cond).unsqueeze(-1)             # (B, 2C, 1): broadcast over T
        if self.use_film_scale_modulation:
            scale = cond_embed[:, : self.out_channels]                 # first C: γ
            bias = cond_embed[:, self.out_channels :]                  # last C: β
            out = scale * out + bias                                   # FiLM (A.5)
        else:
            out = out + cond_embed
        out = self.conv2(out)
        out = out + self.residual_conv(x)                              # residual
        return out
```

As an equation: `out = Conv2( γ(c) ⊙ Conv1(x) + β(c) ) + R(x)`, where each Conv is Conv→GroupNorm→Mish.

## B.12 The config and processor: settings that matter

From `configuration_diffusion.py`:

| field | default | note |
|---|---|---|
| `n_obs_steps`, `horizon`, `n_action_steps` | 2, 64, 32 | need `n_action_steps ≤ horizon − n_obs_steps + 1` |
| `drop_n_last_frames` | 7 | the sampler never starts a sample in the last 7 frames of an episode (the comment's formula is stale) |
| `normalization_mapping` | VISUAL: MEAN_STD, STATE/ACTION: **MIN_MAX** | MIN_MAX maps each dim to [-1, 1] using dataset min/max, required by `clip_sample` |
| `crop_shape`, `crop_is_random` | None, True | PushT configs set (84, 84) |
| `pretrained_backbone_weights`, `use_group_norm` | ImageNet, False | or None + True (paper) |
| `down_dims`, `kernel_size`, `n_groups` | (512, 1024, 2048), 5, 8 | |
| `noise_scheduler_type`, `num_train_timesteps`, `beta_schedule` | DDPM, 100, squaredcos_cap_v2 | |
| `num_inference_steps` | None → 100 | set 10 with DDIM for ~10× faster inference |
| optimiser | Adam lr 1e-4, betas (0.95, 0.999), wd 1e-6, grad clip 10 | **Adam with L2**, not AdamW |
| scheduler | cosine, 500 warmup steps | diffusers' `get_cosine_schedule_with_warmup` |

The processor (`processor_diffusion.py` → `make_default_pre_post_processors`) normalises inputs before the model
and un-normalises the actions after. The model itself only ever sees normalised numbers. MIN_MAX:
`x_n = 2 · (x − min) / (max − min) − 1`.

The original Diffusion Policy keeps an **EMA** (exponential moving average) of the weights and evaluates with it.
LeRobot doesn't. In the JAX training code EMA is an option.

---

# PART C — WRITING IT YOURSELF

## C.1 Pseudocode

```
# ---------- data
for each training sample at frame i of an episode (i ≤ len − 1 − drop_n_last_frames):
    obs   = state[i-1 : i+1], images[i-1 : i+1]      (index clamped at 0: copy the first frame)
    acts  = action[i-1 : i-1+horizon]                 (past the end: copy the last action, is_pad = True)
    normalise state/action with MIN_MAX → [-1, 1]; images with mean/std

# ---------- model
encode(obs):
    for each camera c, each step s:  f = relu(Linear(SpatialSoftmax(ResNet18(crop(img[c, s])))))   # 64
    cond = flatten over s of concat(state[s], f[0, s], f[1, s], …)                                  # To·(Ds + 64n)
unet(x (T, A), t, cond):
    c = concat(MLP(sinusoid(t)), cond)
    skips = []
    for stage d in down_dims:      x = Res(x, c); x = Res(x, c); skips.push(x); if not last: x = Down(x)
    x = Res(x, c); x = Res(x, c)
    for stage d in reversed(down_dims[:-1]):  x = concat(x, skips.pop()); x = Res(x, c); x = Res(x, c); x = Up(x)
    return Conv1x1(ConvBlock(x))
Res(x, c):  h = ConvBlock(x);  γ, β = split(Linear(mish(c)));  h = γ·h + β;  return ConvBlock(h) + skip(x)

# ---------- training step
cond = encode(obs, train=True)
ε ~ N(0, I);  t ~ U{0..N-1};  x_t = √ᾱ_t·acts + √(1-ᾱ_t)·ε
loss = mean((unet(x_t, t, cond) − ε)²)
Adam(+L2) with cosine-warmup LR, grad clip 10

# ---------- inference (every Ta env steps)
cond = encode(last To observations, train=False)
x = N(0, I) of shape (T, A)
for t in [N-1 … 0]:  x = scheduler_step(unet(x, t, cond), t, x)
execute x[To-1 : To-1+Ta] (un-normalised)
```

## C.2 Where each piece lives in the JAX port

| pseudocode | `diffusion_jax.py` | torch original |
|---|---|---|
| config | `Config` | `DiffusionConfig` |
| ResNet18 with trainable BN or GN | `make_norm`, `BasicBlock`, `ResNet18Trunk` | torchvision + `_replace_submodules` |
| SpatialSoftmax | `SpatialSoftmax` | `SpatialSoftmax` |
| crop | `center_crop`, `random_crop` (per-image offsets) | torchvision `CenterCrop` / `RandomCrop` |
| image encoder | `RgbEncoder` | `DiffusionRgbEncoder` |
| timestep embedding | `timestep_embedding` | `DiffusionSinusoidalPosEmb` |
| conv block / res block / U-Net | `Conv1dBlock`, `CondResBlock`, `Unet1d` | `DiffusionConv1dBlock`, `…ResidualBlock1d`, `…Unet1d` |
| encode + denoise | `DiffusionModel.global_cond`, `.denoise` | `_prepare_global_conditioning`, `unet` |
| schedule, add_noise, step | `make_alphas_cumprod`, `add_noise`, `inference_schedule`, `scheduler_step` | diffusers `DDPMScheduler` / `DDIMScheduler` |
| sampling loop | `make_sampler` (`lax.scan`) | `conditional_sample` + `generate_actions` |
| loss | `make_train_step` → `diffusion_loss` | `compute_loss` |
| optimiser | `make_optimizer` | `AdamConfig` + `DiffuserSchedulerConfig` |
| rollout queues | `DiffusionRunner` | `select_action` + `populate_queues` |

Run the port's smoke test (trains 50 steps on random data, then samples):
```bash
cd ~/misstech/jax-policies
uv run python learn/diffusion/diffusion_jax.py
```
And the equivalence checks:
```bash
cd ~/misstech/lerobot      # needs LeRobot's environment (torch + lerobot)
uv run --no-sync --with "diffusers>=0.27" --with jax --with flax --with optax \
    python ~/misstech/jax-policies/learn/diffusion/check_vs_torch.py
```

## C.3 Debugging tips specific to diffusion

- **The loss doesn't tell you much.** Epsilon-MSE plateaus early (~0.02–0.05) while the policy keeps improving.
  Judge checkpoints by rollouts, or by open-loop action error after *sampling* (not by the loss).
- **Check the normalisation first.** If actions aren't in [-1, 1], `clip_sample` silently clamps them and the
  policy can't reach parts of the workspace.
- **Sanity-check the sampler** with a model that predicts ε = 0: DDPM should then return roughly `x_N` shrunk
  toward 0 and clipped. NaNs at t = 0 usually mean `ᾱ_{-1}` wasn't set to 1.
- **BatchNorm + batch size 1 at inference** is fine (eval mode uses running stats), but forgetting
  `use_running_average=True` (Flax) or `.eval()` (PyTorch) at inference makes the outputs garbage.
- **Speed:** 100 DDPM steps × a 250 M-param U-Net is slow on a CPU. Use DDIM with 10–16 steps for live viewing.
  The weights are unchanged.
