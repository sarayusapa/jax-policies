# `act_jax.py` explained, with its PyTorch conversion

This walks through `act_jax.py` top to bottom. For each piece you get:

1. **JAX code**: exactly as it appears in `act_jax.py`.
2. **Line by line**: what each line does, with shapes.
3. **PyTorch**: the same piece converted to PyTorch.
4. **What changed**: the JAX ↔ PyTorch differences in that piece.

Joined together, the PyTorch blocks form a complete, working PyTorch ACT. It was run: training, both inference
modes, the **same parameter count as the JAX version (11,390,238 on the small test config)**, and its temporal
ensembler matches LeRobot's exactly.

For the general concepts (why JAX passes weights around, `jit` rules, RNG keys), see `TORCH_VS_JAX.md`.

**Shapes used in comments:** B=8 batch, S=100 chunk, A=14 actions, Ds=14 state, D=512 model dim, L=32 latent,
2 cameras of 480×640 → 15×20 = 300 tokens each, N = 1 + 1 + 600 = 602 encoder tokens.

**Layouts:** the JAX code is batch-first `(B, Seq, D)` with NHWC images `(B, H, W, 3)`. The PyTorch conversion is
also batch-first (`batch_first=True` on attention) to keep the two close, but images are **NCHW** `(B, 3, H, W)`,
since that's what PyTorch convs expect.

---

## 1. Imports

### JAX
```python
import dataclasses

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
```

### Line by line
- `dataclasses`: Python's built-in way to make simple "bundle of fields" classes (used for `Config`, `TrainState`).
- `flax.linen as nn`: Flax's layer library (`nn.Dense`, `nn.Conv`, `nn.LayerNorm`, …).
- `jax`: the core: `jax.jit` (compile), `jax.grad` (differentiate), `jax.random` (RNG), `jax.tree_util` (nested containers).
- `jax.numpy as jnp`: the NumPy API on GPU, differentiable. Used for all model math.
- `numpy as np`: plain NumPy, used for constants computed once (positional tables).
- `optax`: optimizers.

### PyTorch
```python
import dataclasses

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
```

### What changed
PyTorch packs arrays, layers, autograd and optimizers into one library (`torch`, `torch.nn`, `torch.optim`). JAX
splits them: `jax` + `jnp` (math, grad, jit), **Flax** (layers), **Optax** (optimizers).

---

## 2. Config

### JAX
```python
@dataclasses.dataclass(frozen=True)
class Config:
    state_dim: int = 14
    action_dim: int = 14
    n_cameras: int = 2
    chunk_size: int = 100
    n_action_steps: int = 100
    dim_model: int = 512
    n_heads: int = 8
    dim_feedforward: int = 3200
    n_encoder_layers: int = 4
    n_decoder_layers: int = 1
    n_vae_encoder_layers: int = 4
    latent_dim: int = 32
    dropout: float = 0.1
    kl_weight: float = 10.0
    pre_norm: bool = False
    use_vae: bool = True
    lr: float = 1e-5
    weight_decay: float = 1e-4
    temporal_ensemble_coeff: float | None = None
```

### Line by line
- `@dataclasses.dataclass(frozen=True)`: auto-generates a constructor, so `Config(chunk_size=50)` works. Each
  `name: type = default` line is a field with a default. `frozen=True` makes it immutable (you can't do
  `cfg.lr = 3`). Flax wants module fields to be immutable and hashable, and `Config` is passed to every module.
- `chunk_size`: S, actions predicted per forward pass. `n_action_steps`: how many of them get executed before
  predicting again.
- `dim_model`, `n_heads`, `dim_feedforward`: transformer sizes. `n_*_layers`: depth of each stack.
- `latent_dim`: size of the CVAE latent z. `kl_weight`: β in `L1 + β·KL`.
- `pre_norm`: False means post-norm layers (LayerNorm after each residual add), as in original ACT.
- `lr`, `weight_decay`: AdamW settings (LeRobot's ACT defaults).
- `temporal_ensemble_coeff`: `None` = action-queue inference. A number (e.g. 0.01) = temporal ensembling.
- To change a field later: `dataclasses.replace(cfg, lr=1e-3)` returns a new Config.

### PyTorch
Identical. The same dataclass works in PyTorch (`frozen=True` is optional there).

---

## 3. Positional embeddings

### JAX
```python
def sinusoid_1d(n: int, d: int) -> np.ndarray:
    pos = np.arange(n)[:, None]
    j = np.arange(d)[None, :]
    angle = pos / np.power(10000, 2 * (j // 2) / d)
    return np.where(j % 2 == 0, np.sin(angle), np.cos(angle)).astype(np.float32)


def sinusoid_2d(h: int, w: int, half_dim: int, temperature: float = 10000, eps: float = 1e-6) -> np.ndarray:
    y = np.arange(1, h + 1, dtype=np.float32)[:, None].repeat(w, axis=1)
    x = np.arange(1, w + 1, dtype=np.float32)[None, :].repeat(h, axis=0)
    y = y / (h + eps) * 2 * np.pi
    x = x / (w + eps) * 2 * np.pi
    inv_freq = temperature ** (2 * (np.arange(half_dim) // 2) / half_dim)

    def encode(r):
        a = r[..., None] / inv_freq
        return np.stack([np.sin(a[..., 0::2]), np.cos(a[..., 1::2])], axis=-1).reshape(h, w, half_dim)

    return np.concatenate([encode(y), encode(x)], axis=-1).astype(np.float32)
```

### Line by line: `sinusoid_1d(n, d)` → `(n, d)`
This is the standard Transformer table: `PE[p, 2i] = sin(p / 10000^(2i/d))` and `PE[p, 2i+1] = cos(same angle)`.
- `pos = np.arange(n)[:, None]`: positions 0…n−1 as a **column**, shape `(n, 1)`. `[:, None]` adds a dim.
- `j = np.arange(d)[None, :]`: channel indices 0…d−1 as a **row**, shape `(1, d)`.
- `angle = pos / np.power(10000, 2 * (j // 2) / d)`: column ÷ row **broadcasts** to `(n, d)`. `j // 2` (integer
  division) makes channels 0 and 1 share a frequency, 2 and 3 share the next, and so on.
- `np.where(j % 2 == 0, np.sin(angle), np.cos(angle))`: elementwise "if channel is even take sin, else cos".
- `.astype(np.float32)`: NumPy defaults to float64; models use float32.

### Line by line: `sinusoid_2d(h, w, half_dim)` → `(h, w, 2·half_dim)`
This is the 2D version used for image feature maps. Half the channels encode the row (y), half the column (x).
- `y = np.arange(1, h + 1)[:, None].repeat(w, axis=1)`: a `(h, w)` grid where every cell holds its row number 1…h.
- `x = ...[None, :].repeat(h, axis=0)`: a `(h, w)` grid holding the column number 1…w.
- `y / (h + eps) * 2 * np.pi`: normalise so positions run over (0, 2π]. This makes the embedding independent of the
  grid size. (`eps` is copied from the original and has no real effect here.)
- `inv_freq = temperature ** (2 * (np.arange(half_dim) // 2) / half_dim)`: one frequency per channel, pairs sharing.
- `def encode(r)`: a function defined inside a function, used for both y and x.
  - `a = r[..., None] / inv_freq`: `(h, w, 1)` ÷ `(half_dim,)` → `(h, w, half_dim)` angles.
  - `np.sin(a[..., 0::2])`: sin of even channels `(h, w, half_dim/2)`. `np.cos(a[..., 1::2])`: cos of odd channels.
  - `np.stack([...], axis=-1)` → `(h, w, half_dim/2, 2)`; `.reshape(h, w, half_dim)` interleaves them into
    `[sin f0, cos f0, sin f1, cos f1, …]`.
- `np.concatenate([encode(y), encode(x)], axis=-1)`: y-channels then x-channels → `(h, w, 2·half_dim)`.

Both are plain NumPy because they have no weights and are computed once. They were checked numerically against
LeRobot's PyTorch versions.

### PyTorch
The same NumPy functions work. Convert the result to a tensor where it's used:
```python
torch.from_numpy(sinusoid_1d(n, d))                 # np.ndarray → torch.Tensor
```

### What changed
Nothing in the math. In LeRobot's PyTorch code the 2D version is an `nn.Module` that rebuilds the table every
forward pass using a `cumsum` of ones. Here it's a plain function, which is simpler and works for both frameworks.

---

## 4. `FrozenBN`

### JAX
```python
class FrozenBN(nn.Module):
    @nn.compact
    def __call__(self, x):
        c = x.shape[-1]
        mean = self.variable("frozen", "mean", jnp.zeros, (c,)).value
        var = self.variable("frozen", "var", jnp.ones, (c,)).value
        scale = self.variable("frozen", "scale", jnp.ones, (c,)).value
        bias = self.variable("frozen", "bias", jnp.zeros, (c,)).value
        return (x - mean) * jax.lax.rsqrt(var + 1e-5) * scale + bias
```

### Line by line
BatchNorm with **fixed** statistics, as in torchvision's `FrozenBatchNorm2d`: `y = (x − mean)/√(var+ε)·scale + bias`.
- `class FrozenBN(nn.Module)`: a Flax layer.
- `@nn.compact`: lets you declare weights/variables **inline** inside `__call__`, instead of in a separate `setup()`.
- `def __call__(self, x)`: Flax's equivalent of `forward`. `x` is `(B, H, W, C)` (NHWC).
- `c = x.shape[-1]`: number of channels, read from the input. Flax figures out sizes from the first input it sees,
  so you never pass "input channels" to the constructor.
- `self.variable("frozen", "mean", jnp.zeros, (c,))`: declares a stored array named `mean` in a **collection**
  called `"frozen"`, created as `jnp.zeros((c,))` during `init`. `.value` reads it. Trainable weights live in the
  `"params"` collection. Putting these in `"frozen"` means they're never differentiated or updated, which is the
  JAX way to freeze something.
- `jax.lax.rsqrt(v)`: `1/√v`. The `(c,)` vectors broadcast over `(B, H, W, c)`.

All four start as identity (mean 0, var 1, scale 1, bias 0). To use ImageNet weights you'd copy torchvision's BN
buffers into the `"frozen"` dict.

### PyTorch
```python
class FrozenBN(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.register_buffer("mean", torch.zeros(c))
        self.register_buffer("var", torch.ones(c))
        self.register_buffer("scale", torch.ones(c))
        self.register_buffer("bias", torch.zeros(c))

    def forward(self, x):
        s = (1, -1, 1, 1)
        return (x - self.mean.view(s)) * torch.rsqrt(self.var.view(s) + 1e-5) * self.scale.view(s) + self.bias.view(s)
```

### What changed
| JAX | PyTorch |
|---|---|
| channel count read from `x.shape[-1]` at init | must pass `c` to the constructor |
| `self.variable("frozen", ...)` | `self.register_buffer(...)` (saved with the model, not trained) |
| NHWC: `(c,)` broadcasts on the last axis automatically | NCHW: reshape to `(1, c, 1, 1)` so it lines up with dim 1 |
| `@nn.compact` + `__call__` | `__init__` + `forward` |

---

## 5. `BasicBlock` (ResNet residual block)

### JAX
```python
class BasicBlock(nn.Module):
    features: int
    stride: int = 1

    @nn.compact
    def __call__(self, x):
        residual = x
        y = nn.Conv(self.features, (3, 3), (self.stride, self.stride), padding=((1, 1), (1, 1)), use_bias=False)(x)
        y = nn.relu(FrozenBN()(y))
        y = nn.Conv(self.features, (3, 3), (1, 1), padding=((1, 1), (1, 1)), use_bias=False)(y)
        y = FrozenBN()(y)
        if self.stride != 1 or x.shape[-1] != self.features:
            residual = FrozenBN()(nn.Conv(self.features, (1, 1), (self.stride, self.stride), use_bias=False)(x))
        return nn.relu(y + residual)
```

### Line by line
- `features: int` / `stride: int = 1`: **module fields**, i.e. the block's settings, written like dataclass fields.
  Create with `BasicBlock(128, 2)`.
- `residual = x`: keep the input for the skip connection.
- `nn.Conv(self.features, (3, 3), (self.stride, self.stride), padding=((1, 1), (1, 1)), use_bias=False)(x)`:
  - `nn.Conv(...)` **creates** a conv layer (output channels, kernel size, strides, padding).
  - The trailing `(x)` immediately **calls** it on `x`. "Create and call in one line" is the `@nn.compact` style.
  - `padding=((1,1),(1,1))`: pad 1 pixel top/bottom and left/right. It's written explicitly instead of `"SAME"`,
    because with stride 2 `"SAME"` pads unevenly and wouldn't match PyTorch.
  - `use_bias=False`: BN follows, so a bias would be redundant (standard ResNet).
- `nn.relu(FrozenBN()(y))`: BN then ReLU. `FrozenBN()` creates a BN layer and `(y)` calls it.
- The second conv uses stride 1, then BN, with **no ReLU yet** (ReLU comes after adding the skip).
- `if self.stride != 1 or x.shape[-1] != self.features:` If the block changes the spatial size or channel count, `x`
  can't be added to `y` directly, so it goes through a 1×1 conv (with the same stride) + BN to match ("downsample").
- `return nn.relu(y + residual)`: residual add, then ReLU.

Each `nn.Conv(...)` / `FrozenBN()` call inside `__call__` gets its own weights. Flax names them automatically
(`Conv_0`, `Conv_1`, `FrozenBN_0`, …).

### PyTorch
```python
class BasicBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride, 1, bias=False)
        self.bn1 = FrozenBN(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False)
        self.bn2 = FrozenBN(out_c)
        self.downsample = None
        if stride != 1 or in_c != out_c:
            self.downsample = nn.Sequential(nn.Conv2d(in_c, out_c, 1, stride, bias=False), FrozenBN(out_c))

    def forward(self, x):
        residual = x if self.downsample is None else self.downsample(x)
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(y + residual)
```

### What changed
| JAX | PyTorch |
|---|---|
| layers created inline in `__call__` (`@nn.compact`) | layers created in `__init__`, used in `forward` |
| no input-channel argument; inferred | `in_c` must be given (`nn.Conv2d(in_c, out_c, k, stride, pad)`) |
| `padding=((1,1),(1,1))` | `padding=1` (PyTorch pads symmetrically) |
| "downsample needed?" decided from `x.shape` at call time | decided from `in_c`/`out_c` at construction |
| `nn.relu` | `F.relu` |

---

## 6. `ResNet18Trunk`

### JAX
```python
class ResNet18Trunk(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = nn.Conv(64, (7, 7), (2, 2), padding=((3, 3), (3, 3)), use_bias=False)(x)
        x = nn.relu(FrozenBN()(x))
        x = nn.max_pool(x, (3, 3), (2, 2), padding=((1, 1), (1, 1)))
        for features, stride in [(64, 1), (128, 2), (256, 2), (512, 2)]:
            x = BasicBlock(features, stride)(x)
            x = BasicBlock(features, 1)(x)
        return x
```

### Line by line
This is torchvision's resnet18 minus the final pooling and classifier, which is what LeRobot's
`IntermediateLayerGetter(..., {"layer4": ...})` keeps.
- `nn.Conv(64, (7, 7), (2, 2), padding=((3,3),(3,3)))`: the "stem": 7×7 conv with stride 2.
  `(B, 480, 640, 3)` → `(B, 240, 320, 64)`.
- `nn.relu(FrozenBN()(x))`: BN + ReLU.
- `nn.max_pool(x, (3, 3), (2, 2), padding=((1, 1), (1, 1)))`: 3×3 max pool, stride 2 → `(B, 120, 160, 64)`.
  Max-pool is a function with no weights, so it's called directly.
- `for features, stride in [(64, 1), (128, 2), (256, 2), (512, 2)]:` is the four stages (layer1–layer4). The loop
  unpacks each pair into `features` and `stride`.
  - `BasicBlock(features, stride)(x)`: first block of the stage (may downsample).
  - `BasicBlock(features, 1)(x)`: second block (same size).
- Sizes after each stage: `(120,160,64)` → `(60,80,128)` → `(30,40,256)` → `(15,20,512)`.

### PyTorch
```python
class ResNet18Trunk(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = FrozenBN(64)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        blocks, in_c = [], 64
        for out_c, stride in [(64, 1), (128, 2), (256, 2), (512, 2)]:
            blocks += [BasicBlock(in_c, out_c, stride), BasicBlock(out_c, out_c, 1)]
            in_c = out_c
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):
        x = self.maxpool(F.relu(self.bn1(self.conv1(x))))
        return self.blocks(x)
```
(Or simply use `torchvision.models.resnet18` as LeRobot does. This hand-written version just mirrors the JAX one.)

### What changed
- PyTorch needs `in_c` tracked through the loop (`in_c = out_c`). Flax infers it.
- `nn.Sequential(*blocks)`: a container that calls its layers in order. `*blocks` unpacks the list into arguments.
- Input is `(B, 3, 480, 640)`; output `(B, 512, 15, 20)` (channels first).

---

## 7. `EncoderLayer`

### JAX
```python
class EncoderLayer(nn.Module):
    cfg: Config

    def setup(self):
        c = self.cfg
        self.self_attn = nn.MultiHeadDotProductAttention(num_heads=c.n_heads, dropout_rate=c.dropout)
        self.linear1 = nn.Dense(c.dim_feedforward)
        self.linear2 = nn.Dense(c.dim_model)
        self.norm1 = nn.LayerNorm(epsilon=1e-5)
        self.norm2 = nn.LayerNorm(epsilon=1e-5)
        self.dropout = nn.Dropout(c.dropout)

    def __call__(self, x, pos, mask, deterministic):
        skip = x
        if self.cfg.pre_norm:
            x = self.norm1(x)
        qk = x + pos
        x = self.self_attn(qk, qk, x, mask=mask, deterministic=deterministic)
        x = skip + self.dropout(x, deterministic=deterministic)
        if self.cfg.pre_norm:
            skip = x
            x = self.norm2(x)
        else:
            x = self.norm1(x)
            skip = x
        x = self.linear2(self.dropout(nn.relu(self.linear1(x)), deterministic=deterministic))
        x = skip + self.dropout(x, deterministic=deterministic)
        if not self.cfg.pre_norm:
            x = self.norm2(x)
        return x
```

### Line by line
The math (post-norm, the default):
```
x = LN1( x + Dropout( MHA(q = x+pos, k = x+pos, v = x) ) )
x = LN2( x + Dropout( Linear2( Dropout( ReLU( Linear1(x) ) ) ) ) )
```
- `cfg: Config`: module field. Create as `EncoderLayer(cfg)`.
- `def setup(self)`: the `setup` style, where sub-layers are declared up front, like PyTorch's `__init__`. (It's
  used here instead of `@nn.compact` because the layer is reused in a structured way, which reads better.)
  - `nn.MultiHeadDotProductAttention(num_heads=8, dropout_rate=0.1)`: multi-head attention. Model size is
    inferred. `dropout_rate` is applied to the attention probabilities.
  - `nn.Dense(c.dim_feedforward)`: Linear layer with 3200 outputs; input size inferred.
  - `nn.LayerNorm(epsilon=1e-5)`: matches PyTorch's default epsilon. **Flax's default is 1e-6.**
  - `nn.Dropout(c.dropout)`: has no weights, so one instance is reused at all three dropout sites.
- `def __call__(self, x, pos, mask, deterministic)`:
  - `x`: `(B, N, D)` tokens. `pos`: `(1, N, D)` positional embedding (broadcasts over the batch).
  - `mask`: `(B, 1, 1, N)` bool, **True = may attend**, or `None` for no mask.
  - `deterministic`: True = dropout off (eval). Flax has no `.train()/.eval()`, so it's passed explicitly.
- `skip = x`: save the residual.
- `if self.cfg.pre_norm: x = self.norm1(x)`: only for pre-norm. `cfg` is a Python value, so a Python `if` is fine.
- `qk = x + pos`: position is added to queries and keys only. Values (`x`) stay pure content.
- `self.self_attn(qk, qk, x, mask=mask, deterministic=deterministic)`: the arguments are `(inputs_q, inputs_k,
  inputs_v)`. Returns `(B, N, D)`.
- `x = skip + self.dropout(x, deterministic=deterministic)`: dropout on the attention output, then the residual add.
- The `if/else` decides **where** LayerNorm goes. Post-norm normalises after the add, and the normalised value
  becomes the next residual.
- `self.linear2(self.dropout(nn.relu(self.linear1(x)), deterministic=...))`: read inside-out: Linear 512→3200,
  ReLU, dropout, Linear 3200→512.
- Residual add, then (post-norm) `norm2`.

### PyTorch
```python
class EncoderLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.self_attn = nn.MultiheadAttention(cfg.dim_model, cfg.n_heads, dropout=cfg.dropout, batch_first=True)
        self.linear1 = nn.Linear(cfg.dim_model, cfg.dim_feedforward)
        self.linear2 = nn.Linear(cfg.dim_feedforward, cfg.dim_model)
        self.norm1 = nn.LayerNorm(cfg.dim_model)
        self.norm2 = nn.LayerNorm(cfg.dim_model)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, pos, key_padding_mask=None):
        skip = x
        if self.cfg.pre_norm:
            x = self.norm1(x)
        qk = x + pos
        x = self.self_attn(qk, qk, x, key_padding_mask=key_padding_mask)[0]
        x = skip + self.dropout(x)
        if self.cfg.pre_norm:
            skip = x
            x = self.norm2(x)
        else:
            x = self.norm1(x)
            skip = x
        x = self.linear2(self.dropout(F.relu(self.linear1(x))))
        x = skip + self.dropout(x)
        if not self.cfg.pre_norm:
            x = self.norm2(x)
        return x
```

### What changed
| JAX | PyTorch |
|---|---|
| `cfg: Config` field + `setup()` | `__init__(self, cfg)` + `self.cfg = cfg` |
| `nn.Dense(out)` | `nn.Linear(in, out)` (input size required) |
| `nn.LayerNorm(epsilon=1e-5)` | `nn.LayerNorm(D)` (1e-5 is already the default; D required) |
| `nn.MultiHeadDotProductAttention(num_heads=...)` | `nn.MultiheadAttention(D, heads, batch_first=True)`. Without `batch_first=True`, PyTorch expects `(N, B, D)` (that's why LeRobot's code has all those `permute`s) |
| attention returns the output | returns `(output, weights)`, so take `[0]` |
| `mask` `(B,1,1,N)`, **True = attend** | `key_padding_mask` `(B, N)`, **True = ignore** |
| `deterministic` argument | no argument: dropout reads the module's `self.training` flag, set by `model.train()` / `model.eval()` |

---

## 8. `Encoder`

### JAX
```python
class Encoder(nn.Module):
    cfg: Config
    num_layers: int

    def setup(self):
        self.layers = [EncoderLayer(self.cfg) for _ in range(self.num_layers)]
        self.final_norm = nn.LayerNorm(epsilon=1e-5) if self.cfg.pre_norm else None

    def __call__(self, x, pos, mask, deterministic):
        for layer in self.layers:
            x = layer(x, pos, mask, deterministic)
        return self.final_norm(x) if self.final_norm is not None else x
```

### Line by line
- Two fields: `cfg` and `num_layers` (4 for both the main and the VAE encoder). Create as `Encoder(cfg, 4)`.
- `self.layers = [EncoderLayer(self.cfg) for _ in range(self.num_layers)]`: a list comprehension making 4 separate
  layers, each with its own weights. A **plain Python list** is enough: Flax registers list items automatically
  (as `layers_0`, `layers_1`, …).
- `self.final_norm = ... if self.cfg.pre_norm else None`: pre-norm stacks need a final LayerNorm. Post-norm ones
  already end in LN.
- `for layer in self.layers: x = layer(x, pos, mask, deterministic)`: run layers in order. The **same** `pos` and
  `mask` go to every layer (DETR style: position is re-added at every layer, not just at the input).
- `return self.final_norm(x) if ... else x`: one-line if/else.

### PyTorch
```python
class Encoder(nn.Module):
    def __init__(self, cfg, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(cfg) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(cfg.dim_model) if cfg.pre_norm else None

    def forward(self, x, pos, key_padding_mask=None):
        for layer in self.layers:
            x = layer(x, pos, key_padding_mask)
        return self.final_norm(x) if self.final_norm is not None else x
```

### What changed
PyTorch **needs** `nn.ModuleList`. A plain list would hide the layers from `model.parameters()`, so they'd never
train or move to the GPU. Flax's plain list just works.

---

## 9. `DecoderLayer`

### JAX
```python
class DecoderLayer(nn.Module):
    cfg: Config

    def setup(self):
        c = self.cfg
        self.self_attn = nn.MultiHeadDotProductAttention(num_heads=c.n_heads, dropout_rate=c.dropout)
        self.cross_attn = nn.MultiHeadDotProductAttention(num_heads=c.n_heads, dropout_rate=c.dropout)
        self.linear1 = nn.Dense(c.dim_feedforward)
        self.linear2 = nn.Dense(c.dim_model)
        self.norm1 = nn.LayerNorm(epsilon=1e-5)
        self.norm2 = nn.LayerNorm(epsilon=1e-5)
        self.norm3 = nn.LayerNorm(epsilon=1e-5)
        self.dropout = nn.Dropout(c.dropout)

    def __call__(self, x, memory, query_pos, memory_pos, deterministic):
        pre = self.cfg.pre_norm
        drop = lambda y: self.dropout(y, deterministic=deterministic)

        skip = x
        if pre:
            x = self.norm1(x)
        qk = x + query_pos
        x = skip + drop(self.self_attn(qk, qk, x, deterministic=deterministic))
        if pre:
            skip, x = x, self.norm2(x)
        else:
            x = self.norm1(x)
            skip = x

        y = self.cross_attn(x + query_pos, memory + memory_pos, memory, deterministic=deterministic)
        x = skip + drop(y)
        if pre:
            skip, x = x, self.norm3(x)
        else:
            x = self.norm2(x)
            skip = x

        x = skip + drop(self.linear2(drop(nn.relu(self.linear1(x)))))
        if not pre:
            x = self.norm3(x)
        return x
```

### Line by line
Three sub-layers, each followed by residual + LayerNorm (post-norm):
```
x = LN1( x + Drop( SelfAttn (q = x+qpos,   k = x+qpos,       v = x) ) )
x = LN2( x + Drop( CrossAttn(q = x+qpos,   k = mem+mempos,   v = mem) ) )
x = LN3( x + Drop( MLP(x) ) )
```
- Two attention modules: `self_attn` (the 100 action queries look at each other) and `cross_attn` (queries look at
  the 602 encoder tokens).
- Arguments: `x` `(B, S, D)` queries; `memory` `(B, N, D)` encoder output; `query_pos` `(1, S, D)` learned query
  embeddings; `memory_pos` `(1, N, D)` encoder positional embeddings.
- `drop = lambda y: self.dropout(y, deterministic=deterministic)`: a tiny helper so `drop(y)` can be written
  instead of repeating `deterministic=...` five times. `lambda y: ...` is a one-line function.
- **Self-attention:** `qk = x + query_pos`, then `self_attn(qk, qk, x)`. There's **no mask**, so every timestep sees
  every other: the whole chunk is predicted in parallel, not autoregressively.
- `skip, x = x, self.norm2(x)`: tuple assignment, two variables at once (same as `skip = x; x = self.norm2(x)`).
- **Cross-attention:** `cross_attn(x + query_pos, memory + memory_pos, memory)`. Queries carry "which timestep am
  I", keys carry "where is this image patch / which token is this", values carry the content.
- **MLP:** `linear2(drop(relu(linear1(x))))`, then residual + `norm3`.

**Why `query_pos` matters so much:** the decoder input `x` starts as all zeros (see ACT below). At the first
layer every query is identical. The only thing that distinguishes timestep 7 from timestep 63 is `query_pos`,
added at every attention.

### PyTorch
```python
class DecoderLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        D = cfg.dim_model
        self.self_attn = nn.MultiheadAttention(D, cfg.n_heads, dropout=cfg.dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(D, cfg.n_heads, dropout=cfg.dropout, batch_first=True)
        self.linear1 = nn.Linear(D, cfg.dim_feedforward)
        self.linear2 = nn.Linear(cfg.dim_feedforward, D)
        self.norm1 = nn.LayerNorm(D)
        self.norm2 = nn.LayerNorm(D)
        self.norm3 = nn.LayerNorm(D)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, memory, query_pos, memory_pos):
        pre = self.cfg.pre_norm
        drop = self.dropout

        skip = x
        if pre:
            x = self.norm1(x)
        qk = x + query_pos
        x = skip + drop(self.self_attn(qk, qk, x)[0])
        if pre:
            skip, x = x, self.norm2(x)
        else:
            x = self.norm1(x)
            skip = x

        y = self.cross_attn(x + query_pos, memory + memory_pos, memory)[0]
        x = skip + drop(y)
        if pre:
            skip, x = x, self.norm3(x)
        else:
            x = self.norm2(x)
            skip = x

        x = skip + drop(self.linear2(drop(F.relu(self.linear1(x)))))
        if not pre:
            x = self.norm3(x)
        return x
```

### What changed
Same as `EncoderLayer`: input sizes are required, there's no `deterministic` argument (`drop = self.dropout`
works directly because dropout reads `self.training`), and attention outputs need `[0]`.

---

## 10. `Decoder`

### JAX
```python
class Decoder(nn.Module):
    cfg: Config

    def setup(self):
        self.layers = [DecoderLayer(self.cfg) for _ in range(self.cfg.n_decoder_layers)]
        self.final_norm = nn.LayerNorm(epsilon=1e-5)

    def __call__(self, x, memory, query_pos, memory_pos, deterministic):
        for layer in self.layers:
            x = layer(x, memory, query_pos, memory_pos, deterministic)
        return self.final_norm(x)
```

### Line by line
- One decoder layer by default (the original ACT code configured 7 but, due to a bug, only used the first).
- Every layer attends to the **same** `memory`.
- `final_norm` is always applied (unlike the encoder).

### PyTorch
```python
class Decoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.ModuleList([DecoderLayer(cfg) for _ in range(cfg.n_decoder_layers)])
        self.final_norm = nn.LayerNorm(cfg.dim_model)

    def forward(self, x, memory, query_pos, memory_pos):
        for layer in self.layers:
            x = layer(x, memory, query_pos, memory_pos)
        return self.final_norm(x)
```

---

## 11. `ACT`: the full model

### 11.1 `setup`: declaring every weight

#### JAX
```python
class ACT(nn.Module):
    cfg: Config

    def setup(self):
        c = self.cfg
        D = c.dim_model
        normal1 = nn.initializers.normal(stddev=1.0)

        if c.use_vae:
            self.vae_encoder = Encoder(c, c.n_vae_encoder_layers)
            self.vae_cls = self.param("vae_cls", normal1, (1, D))
            self.vae_state_proj = nn.Dense(D)
            self.vae_action_proj = nn.Dense(D)
            self.vae_latent_out = nn.Dense(2 * c.latent_dim)

        self.backbone = ResNet18Trunk()
        self.img_proj = nn.Dense(D)
        self.state_proj = nn.Dense(D)
        self.latent_proj = nn.Dense(D)
        self.pos_1d = self.param("pos_1d", normal1, (2, D))

        self.encoder = Encoder(c, c.n_encoder_layers)
        self.decoder = Decoder(c)
        self.query_pos = self.param("query_pos", normal1, (c.chunk_size, D))
        self.action_head = nn.Dense(c.action_dim)
```

#### Line by line
- `normal1 = nn.initializers.normal(stddev=1.0)`: an **initializer**, a function that produces random starting
  values. N(0, 1) matches PyTorch's `nn.Embedding` init.
- **CVAE encoder** (only built if `use_vae`):
  - `self.vae_encoder = Encoder(c, 4)`: its own 4-layer transformer encoder.
  - `self.vae_cls = self.param("vae_cls", normal1, (1, D))`: a raw learned array `(1, 512)`, the `[CLS]` token.
    `self.param(name, init_fn, shape)` is how you declare a weight that isn't part of a layer. During `init` it
    creates the array; during `apply` it **looks it up** from the params dict you pass in.
  - `vae_state_proj`: state 14 → 512. `vae_action_proj`: each action 14 → 512.
  - `vae_latent_out`: CLS output 512 → 64 = `[μ (32) | log σ² (32)]`.
- **Observation encoders:**
  - `self.backbone = ResNet18Trunk()`: one ResNet **shared by all cameras** (same weights).
  - `self.img_proj = nn.Dense(D)`: 512 → D per pixel. On NHWC this is exactly the 1×1 conv in LeRobot's code.
  - `state_proj` (14→512) and `latent_proj` (32→512) each make one token.
  - `self.pos_1d = self.param("pos_1d", normal1, (2, D))`: learned positional embeddings for the latent token
    and the state token.
- **Transformer + head:**
  - `self.query_pos = self.param("query_pos", normal1, (100, D))`: one learned vector per future timestep
    (DETR's "object queries").
  - `self.action_head = nn.Dense(14)`: 512 → 14 per timestep.

**Reminder of how `self.x` works in Flax:** these attributes are recipes or lookups, not weights stored inside
the object. The weights live in the `params` dict passed to `model.apply(...)`. See `TORCH_VS_JAX.md` §3.

#### PyTorch
```python
class ACT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        c, D = cfg, cfg.dim_model

        if c.use_vae:
            self.vae_encoder = Encoder(c, c.n_vae_encoder_layers)
            self.vae_cls = nn.Parameter(torch.randn(1, D))
            self.vae_state_proj = nn.Linear(c.state_dim, D)
            self.vae_action_proj = nn.Linear(c.action_dim, D)
            self.vae_latent_out = nn.Linear(D, 2 * c.latent_dim)
            self.register_buffer("vae_pos", torch.from_numpy(sinusoid_1d(c.chunk_size + 2, D))[None])

        self.backbone = ResNet18Trunk()
        self.img_proj = nn.Linear(512, D)
        self.state_proj = nn.Linear(c.state_dim, D)
        self.latent_proj = nn.Linear(c.latent_dim, D)
        self.pos_1d = nn.Parameter(torch.randn(2, D))

        self.encoder = Encoder(c, c.n_encoder_layers)
        self.decoder = Decoder(c)
        self.query_pos = nn.Parameter(torch.randn(c.chunk_size, D))
        self.action_head = nn.Linear(D, c.action_dim)
```

#### What changed
| JAX | PyTorch |
|---|---|
| `self.param("name", normal1, (n, D))` | `nn.Parameter(torch.randn(n, D))`: a tensor marked trainable, created and stored right away |
| `nn.Dense(D)` | `nn.Linear(in, D)`: input sizes (`state_dim`, `latent_dim`, 512) must be given |
| VAE positional table computed inside `__call__` as a constant | `register_buffer("vae_pos", ...)`: stored on the module so it moves to the GPU with `.to(device)` |
| nothing exists until `model.init(...)` | everything exists as soon as `ACT(cfg)` runs |

### 11.2 `__call__`, part 1: the latent z

#### JAX
```python
    def __call__(self, batch: dict, train: bool):
        c = self.cfg
        D = c.dim_model
        state = batch["observation.state"]
        B = state.shape[0]
        det = not train

        if c.use_vae and train:
            cls = jnp.broadcast_to(self.vae_cls[None], (B, 1, D))
            state_tok = self.vae_state_proj(state)[:, None, :]
            action_tok = self.vae_action_proj(batch["action"])
            vae_in = jnp.concatenate([cls, state_tok, action_tok], axis=1)
            vae_pos = jnp.asarray(sinusoid_1d(c.chunk_size + 2, D))[None]

            not_pad = jnp.concatenate([jnp.ones((B, 2), bool), ~batch["action_is_pad"]], axis=1)
            mask = not_pad[:, None, None, :]

            cls_out = self.vae_encoder(vae_in, vae_pos, mask, det)[:, 0]
            mu, logvar = jnp.split(self.vae_latent_out(cls_out), 2, axis=-1)
            eps = jax.random.normal(self.make_rng("latent"), mu.shape)
            z = mu + jnp.exp(0.5 * logvar) * eps
        else:
            mu = logvar = None
            z = jnp.zeros((B, c.latent_dim))
```

#### Line by line
- `batch`: a dict. Keys: `"observation.state"` `(B, 14)`, `"images"` (a **list** of `(B, H, W, 3)`, one per
  camera), and in training also `"action"` `(B, 100, 14)` and `"action_is_pad"` `(B, 100)` bool.
- `train: bool`: True → sample z from the CVAE and enable dropout. False → z = 0, no dropout.
- `B = state.shape[0]`: batch size. `det = not train`: the `deterministic` flag passed down to every layer.
- `if c.use_vae and train:` is a Python `if` on Python bools, which is allowed even inside `jax.jit`. (An `if` on an
  **array value** would not be. See `TORCH_VS_JAX.md` §10.)
- `cls = jnp.broadcast_to(self.vae_cls[None], (B, 1, D))`: `(1, D)` → `[None]` → `(1, 1, D)` → repeated across
  the batch → `(B, 1, D)`.
- `state_tok = self.vae_state_proj(state)[:, None, :]`: `(B, 14)` → `(B, 512)` → add a sequence dim → `(B, 1, 512)`.
- `action_tok = self.vae_action_proj(batch["action"])`: `(B, 100, 14)` → `(B, 100, 512)`. Dense acts on the last
  axis, so each timestep becomes a token.
- `vae_in = jnp.concatenate([...], axis=1)`: join along the sequence → `(B, 102, 512)`, ordered `[CLS, state, a₁…a₁₀₀]`.
- `vae_pos = jnp.asarray(sinusoid_1d(102, D))[None]`: fixed table → `(1, 102, 512)`.
- `not_pad = jnp.concatenate([jnp.ones((B, 2), bool), ~batch["action_is_pad"]], axis=1)`: `(B, 102)`, True for
  real tokens (CLS and state are always real; `~` flips the padding flags).
- `mask = not_pad[:, None, None, :]` → `(B, 1, 1, 102)`. Flax's mask has shape (batch, heads, queries, keys). The two
  size-1 dims broadcast over all 8 heads and all 102 queries, so it means "no query may look at a padded key".
- `cls_out = self.vae_encoder(...)[:, 0]`: run the 4-layer encoder → `(B, 102, 512)`, then take position 0 (the
  CLS token) → `(B, 512)`.
- `mu, logvar = jnp.split(self.vae_latent_out(cls_out), 2, axis=-1)`: `(B, 64)` → two halves `(B, 32)` each.
- `eps = jax.random.normal(self.make_rng("latent"), mu.shape)`: ε ~ N(0, 1). `self.make_rng("latent")` pulls a fresh
  key from the `"latent"` random stream, which you supply at `apply` time (`rngs={"latent": key}`).
- `z = mu + jnp.exp(0.5 * logvar) * eps`: the reparameterisation trick, `z = μ + σ·ε` with `σ = exp(½ log σ²)`.
- `else`: inference (or no VAE): `mu = logvar = None` and `z = 0`, the mean of the prior.

#### PyTorch
```python
    def forward(self, batch):
        c, D = self.cfg, self.cfg.dim_model
        state = batch["observation.state"]
        B = state.shape[0]

        if c.use_vae and self.training:
            cls = self.vae_cls[None].expand(B, 1, D)
            state_tok = self.vae_state_proj(state)[:, None, :]
            action_tok = self.vae_action_proj(batch["action"])
            vae_in = torch.cat([cls, state_tok, action_tok], dim=1)

            is_pad = torch.cat(
                [torch.zeros(B, 2, dtype=torch.bool, device=state.device), batch["action_is_pad"]], dim=1
            )

            cls_out = self.vae_encoder(vae_in, self.vae_pos, key_padding_mask=is_pad)[:, 0]
            mu, logvar = self.vae_latent_out(cls_out).chunk(2, dim=-1)
            eps = torch.randn_like(mu)
            z = mu + torch.exp(0.5 * logvar) * eps
        else:
            mu = logvar = None
            z = torch.zeros(B, c.latent_dim, device=state.device)
```

#### What changed
| JAX | PyTorch |
|---|---|
| `train` argument | `self.training` (set by `model.train()` / `model.eval()`) |
| `jnp.broadcast_to(x, shape)` | `x.expand(shape)` |
| `jnp.concatenate(..., axis=1)` | `torch.cat(..., dim=1)` |
| mask = `not_pad` `(B,1,1,102)`, True = attend | `key_padding_mask` = `is_pad` `(B,102)`, True = ignore. **Opposite meaning** |
| `jnp.split(x, 2, axis=-1)` | `x.chunk(2, dim=-1)` |
| `jax.random.normal(self.make_rng("latent"), shape)` | `torch.randn_like(mu)` (hidden global RNG) |
| arrays land on the right device automatically | new tensors need `device=state.device` |

### 11.3 `__call__`, part 2: tokens → transformer → actions

#### JAX
```python
        tokens = [self.latent_proj(z)[:, None, :], self.state_proj(state)[:, None, :]]
        pos = [self.pos_1d[None]]
        for img in batch["images"]:
            feat = self.img_proj(self.backbone(img))
            _, h, w, _ = feat.shape
            tokens.append(feat.reshape(B, h * w, D))
            pos.append(jnp.asarray(sinusoid_2d(h, w, D // 2)).reshape(1, h * w, D))
        tokens = jnp.concatenate(tokens, axis=1)
        pos = jnp.concatenate(pos, axis=1)

        memory = self.encoder(tokens, pos, None, det)
        queries = jnp.zeros((B, c.chunk_size, D))
        out = self.decoder(queries, memory, self.query_pos[None], pos, det)
        actions = self.action_head(out)
        return actions, (mu, logvar)
```

#### Line by line
- `tokens = [latent token (B,1,D), state token (B,1,D)]`: a Python list that grows as camera tokens are added.
- `pos = [self.pos_1d[None]]`: their learned positions, `(2, D)` → `(1, 2, D)`.
- `for img in batch["images"]:` loops over cameras. Inside `jit` the Python loop is simply unrolled (2 copies of the
  body), which is fine.
  - `feat = self.img_proj(self.backbone(img))`: `(B, 480, 640, 3)` → ResNet → `(B, 15, 20, 512)` → Dense →
    `(B, 15, 20, D)`.
  - `_, h, w, _ = feat.shape`: unpack the shape tuple. `_` means "don't care". Shapes are known at trace time, so
    this is normal Python.
  - `feat.reshape(B, h * w, D)`: flatten the 15×20 grid into 300 tokens (row by row) → `(B, 300, D)`.
  - `sinusoid_2d(h, w, D // 2)`: `(15, 20, 512)` table → `(1, 300, D)`. `//` is integer division.
- `tokens = jnp.concatenate(tokens, axis=1)` → `(B, 602, D)`; `pos` → `(1, 602, D)`.
- `memory = self.encoder(tokens, pos, None, det)`: 4 layers, no mask (all tokens are real) → `(B, 602, D)`.
- `queries = jnp.zeros((B, 100, D))`: decoder input is **zeros**. The timestep identity comes from `query_pos`.
- `self.decoder(queries, memory, self.query_pos[None], pos, det)` → `(B, 100, D)`. `query_pos[None]` is `(1, 100, D)`.
- `actions = self.action_head(out)` → `(B, 100, 14)`.
- `return actions, (mu, logvar)`: actions plus the latent stats (for the KL loss; `None`s at inference).

#### PyTorch
```python
        tokens = [self.latent_proj(z)[:, None, :], self.state_proj(state)[:, None, :]]
        pos = [self.pos_1d[None]]
        for img in batch["images"]:
            feat = self.backbone(img).permute(0, 2, 3, 1)
            feat = self.img_proj(feat)
            _, h, w, _ = feat.shape
            tokens.append(feat.reshape(B, h * w, D))
            pos.append(torch.from_numpy(sinusoid_2d(h, w, D // 2)).to(state.device).reshape(1, h * w, D))
        tokens = torch.cat(tokens, dim=1)
        pos = torch.cat(pos, dim=1)

        memory = self.encoder(tokens, pos)
        queries = torch.zeros(B, c.chunk_size, D, device=state.device)
        out = self.decoder(queries, memory, self.query_pos[None], pos)
        actions = self.action_head(out)
        return actions, (mu, logvar)
```

#### What changed
- Images come in as NCHW `(B, 3, 480, 640)`. The ResNet returns `(B, 512, 15, 20)`, so
  `.permute(0, 2, 3, 1)` moves channels last → `(B, 15, 20, 512)` before the Linear (which acts on the last dim).
- `torch.from_numpy(...).to(state.device)`: convert the NumPy table and put it on the same device as the data.
- No `det` argument anywhere.

---

## 12. Loss

### JAX
```python
def act_loss(cfg: Config, actions_hat, mu, logvar, batch):
    abs_err = jnp.abs(batch["action"] - actions_hat)
    valid = (~batch["action_is_pad"])[..., None].astype(abs_err.dtype)
    l1 = (abs_err * valid).sum() / jnp.maximum(valid.sum() * abs_err.shape[-1], 1.0)
    metrics = {"l1_loss": l1}
    if mu is None:
        return l1, metrics
    kld = (-0.5 * (1 + logvar - mu**2 - jnp.exp(logvar))).sum(-1).mean()
    metrics["kld_loss"] = kld
    return l1 + cfg.kl_weight * kld, metrics
```

### Line by line
- A plain function, not a module (it has no weights).
- `abs_err = jnp.abs(true − predicted)` → `(B, 100, 14)`.
- `valid = (~batch["action_is_pad"])[..., None].astype(...)`: True for real timesteps, `[..., None]` adds a last
  dim → `(B, 100, 1)` so it broadcasts over the 14 action dims. `.astype` turns True/False into 1.0/0.0.
- `l1 = (abs_err * valid).sum() / max(#valid elements, 1)`: mean absolute error over **real** actions only.
  Padded steps (past the episode end) contribute nothing.
- `if mu is None`: no VAE → just L1. (`mu` is a Python `None`, not an array, so this `if` is fine under jit.)
- `kld = (-0.5 * (1 + logvar - mu**2 - exp(logvar))).sum(-1).mean()`: KL(N(μ, σ²) ‖ N(0, I)), summed over the 32
  latent dims, averaged over the batch.
- Returns `(total_loss, metrics_dict)`. Total = `L1 + 10·KL`.

### PyTorch
```python
def act_loss(cfg, actions_hat, mu, logvar, batch):
    abs_err = (batch["action"] - actions_hat).abs()
    valid = (~batch["action_is_pad"])[..., None].to(abs_err.dtype)
    l1 = (abs_err * valid).sum() / (valid.sum() * abs_err.shape[-1]).clamp_min(1.0)
    metrics = {"l1_loss": l1.item()}
    if mu is None:
        return l1, metrics
    kld = (-0.5 * (1 + logvar - mu**2 - logvar.exp())).sum(-1).mean()
    metrics["kld_loss"] = kld.item()
    return l1 + cfg.kl_weight * kld, metrics
```

### What changed
- `jnp.maximum(x, 1.0)` ↔ `x.clamp_min(1.0)`; `.astype` ↔ `.to`.
- PyTorch logs with `.item()` right away. JAX keeps metrics as arrays (you can't call `.item()`/`float()` inside
  `jit`) and converts them after the step.

---

## 13. Training: state, optimizer, train step

### JAX
```python
@dataclasses.dataclass
class TrainState:
    params: dict
    frozen: dict
    opt_state: optax.OptState
    step: jnp.ndarray


jax.tree_util.register_dataclass(TrainState, data_fields=["params", "frozen", "opt_state", "step"], meta_fields=[])


def make_optimizer(cfg: Config) -> optax.GradientTransformation:
    return optax.chain(
        optax.clip_by_global_norm(10.0),
        optax.adamw(cfg.lr, weight_decay=cfg.weight_decay),
    )


def create_train_state(cfg: Config, model: ACT, example_batch: dict, rng) -> TrainState:
    variables = model.init({"params": rng, "dropout": rng, "latent": rng}, example_batch, train=True)
    params = variables["params"]
    frozen = variables.get("frozen", {})
    opt_state = make_optimizer(cfg).init(params)
    return TrainState(params=params, frozen=frozen, opt_state=opt_state, step=jnp.array(0))


def make_train_step(cfg: Config, model: ACT):
    tx = make_optimizer(cfg)

    def loss_fn(params, frozen, batch, rng):
        rng_dropout, rng_latent = jax.random.split(rng)
        actions_hat, (mu, logvar) = model.apply(
            {"params": params, "frozen": frozen},
            batch,
            train=True,
            rngs={"dropout": rng_dropout, "latent": rng_latent},
        )
        return act_loss(cfg, actions_hat, mu, logvar, batch)

    @jax.jit
    def train_step(state: TrainState, batch: dict, rng):
        (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params, state.frozen, batch, rng)
        updates, opt_state = tx.update(grads, state.opt_state, state.params)
        params = optax.apply_updates(state.params, updates)
        new_state = TrainState(params=params, frozen=state.frozen, opt_state=opt_state, step=state.step + 1)
        return new_state, {"loss": loss, **metrics}

    return train_step
```

### Line by line

**`TrainState`** bundles everything that changes during training into one value:
- `params`: trainable weights (nested dict). `frozen`: frozen BN stats. `opt_state`: AdamW's running moment
  estimates. `step`: step counter.
- `jax.tree_util.register_dataclass(...)` tells JAX "this class is a container of arrays (a pytree)", so a
  `TrainState` can be passed into and returned from a `jax.jit` function. `data_fields` are the array-holding fields.

**`make_optimizer`**
- `optax.chain(a, b)`: apply transformation `a`, then `b`, to the gradients.
- `optax.clip_by_global_norm(10.0)`: scale gradients down if their total norm exceeds 10 (LeRobot's ACT setting).
- `optax.adamw(lr, weight_decay=...)`: AdamW.

**`create_train_state`**
- `model.init({...rng streams...}, example_batch, train=True)`: run the model once on an example batch to
  **create all weights**. Returns `{"params": ..., "frozen": ...}`.
  - `train=True` is required: Flax only creates weights for layers that actually run, and the VAE only runs when
    training. With `train=False` the VAE weights wouldn't exist.
  - Keys are needed for every random stream used during that run: `"params"` (weight init), `"dropout"`, `"latent"`.
- `variables.get("frozen", {})`: dict `.get` with a default, in case there's no frozen collection.
- `make_optimizer(cfg).init(params)`: create the optimizer state (zeros for Adam's moments), shaped like `params`.

**`make_train_step`**: a function that **builds and returns** the jitted step. `cfg`, `model` and `tx` are captured
from the outer function (a "closure"), so `train_step` itself only takes changing data.
- `loss_fn(params, frozen, batch, rng)`: the forward pass + loss **as a function of `params`**.
  - `jax.random.split(rng)`: one key → two independent keys (dropout, latent).
  - `model.apply({"params": params, "frozen": frozen}, batch, train=True, rngs={...})`: run the model with these
    weights and these random keys.
- `@jax.jit`: compile `train_step`. The first call traces and compiles (slow); later calls are fast.
- `jax.value_and_grad(loss_fn, has_aux=True)(state.params, state.frozen, batch, rng)`:
  - `jax.value_and_grad(f)` builds a new function returning `(f's output, gradient of f w.r.t. its FIRST argument)`.
    The first argument is `params`, so `frozen` gets no gradient. That's how freezing works.
  - `has_aux=True`: `loss_fn` returns `(loss, metrics)`. Only `loss` is differentiated; `metrics` is passed through.
  - `grads` has the same nested structure as `params`.
- `tx.update(grads, state.opt_state, state.params)`: AdamW computes the update step and its new state.
- `optax.apply_updates(state.params, updates)`: `params + updates` for every leaf → new params.
- Return a **new** `TrainState`. Nothing was modified in place.
- `{"loss": loss, **metrics}`: build a dict; `**metrics` copies the entries of `metrics` into it.

### PyTorch
```python
def make_optimizer(cfg, model):
    return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)


def train_step(cfg, model, optimizer, batch):
    model.train()
    actions_hat, (mu, logvar) = model(batch)
    loss, metrics = act_loss(cfg, actions_hat, mu, logvar, batch)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    optimizer.step()
    return {"loss": loss.item(), **metrics}
```

### What changed
This is where the two frameworks differ most.

| JAX | PyTorch |
|---|---|
| `TrainState` holds params + optimizer state; a new one is returned each step | the model holds the weights, the optimizer holds its state, both modified in place |
| `model.init(...)` creates weights | weights exist from `ACT(cfg)`; nothing to do |
| `jax.value_and_grad(loss_fn)(params, ...)` | `loss.backward()` fills `p.grad` on every parameter |
| `frozen` excluded by not differentiating it | buffers (`register_buffer`) are never in `model.parameters()` |
| `optax.clip_by_global_norm` inside the optimizer chain | `clip_grad_norm_` called between `backward()` and `step()` |
| `tx.update` + `optax.apply_updates` | `optimizer.step()` |
| no zeroing needed | `optimizer.zero_grad()`, otherwise gradients add up across steps |
| explicit RNG keys for dropout and ε | global RNG |
| `@jax.jit` compiles the whole step | runs op by op (optionally `torch.compile`) |

---

## 14. Inference: predict a chunk, action queue

### JAX
```python
def make_predict_chunk(model: ACT):
    @jax.jit
    def predict_chunk(params, frozen, obs):
        actions, _ = model.apply({"params": params, "frozen": frozen}, obs, train=False)
        return actions

    return predict_chunk


class ActionQueuePolicy:
    def __init__(self, cfg: Config, model: ACT, params, frozen):
        self.cfg, self.params, self.frozen = cfg, params, frozen
        self.predict_chunk = make_predict_chunk(model)
        self.reset()

    def reset(self):
        self.queue = []

    def select_action(self, obs):
        if not self.queue:
            chunk = self.predict_chunk(self.params, self.frozen, obs)
            self.queue = [chunk[:, t] for t in range(self.cfg.n_action_steps)]
        return self.queue.pop(0)
```

### Line by line
- `predict_chunk`: jitted forward pass with `train=False` → z = 0, no dropout, so no `rngs` are needed. `obs`
  only needs `"observation.state"` and `"images"`. `actions, _ = ...` discards the `(None, None)` latent stats.
- `ActionQueuePolicy` is a **normal Python class**. It holds the trained weights and a list, and changes
  `self.queue`. That's fine because it lives **outside** `jit`; only `predict_chunk` is compiled.
  - `self.cfg, self.params, self.frozen = cfg, params, frozen`: three assignments in one line.
  - `reset()`: empty the queue; call at the start of each episode.
  - `select_action(obs)`:
    - `if not self.queue:` means "if the list is empty" (an empty list counts as False).
    - Predict a chunk `(B, 100, 14)`, split it into a list of 100 arrays of `(B, 14)` (`chunk[:, t]` = timestep t).
    - `self.queue.pop(0)`: remove and return the first one. Over the next 99 calls, actions come straight from the
      list with no network call. That's action chunking.

### PyTorch
```python
@torch.no_grad()
def predict_chunk(model, obs):
    model.eval()
    actions, _ = model(obs)
    return actions


class ActionQueuePolicy:
    def __init__(self, cfg, model):
        self.cfg, self.model = cfg, model
        self.reset()

    def reset(self):
        self.queue = []

    def select_action(self, obs):
        if not self.queue:
            chunk = predict_chunk(self.model, obs)
            self.queue = [chunk[:, t] for t in range(self.cfg.n_action_steps)]
        return self.queue.pop(0)
```

### What changed
- `train=False` ↔ `model.eval()`.
- `@torch.no_grad()` tells PyTorch not to record operations for backprop. JAX never records unless you call
  `jax.grad`, so it needs nothing.
- The PyTorch policy holds the `model` (which contains its weights). The JAX policy holds `params` + `frozen`
  separately and passes them to `predict_chunk`.

---

## 15. Inference: temporal ensembling

### JAX
```python
def temporal_ensemble_init(batch_size: int, chunk_size: int, action_dim: int):
    return jnp.zeros((batch_size, chunk_size, action_dim)), jnp.zeros((chunk_size,), jnp.int32)


@jax.jit
def temporal_ensemble_update(state, actions, coeff):
    buf, count = state
    S = actions.shape[1]
    w = jnp.exp(-coeff * jnp.arange(S))
    W = jnp.cumsum(w)
    c = count[:, None]
    idx = jnp.minimum(c, S - 1)
    old_sum = jnp.where(c > 0, buf * W[jnp.maximum(c - 1, 0)][None], 0.0)
    buf = (old_sum + actions * w[idx][None]) / W[idx][None]
    count = jnp.minimum(count + 1, S)
    action = buf[:, 0]
    buf = jnp.roll(buf, -1, axis=1).at[:, -1].set(0.0)
    count = jnp.roll(count, -1).at[-1].set(0)
    return (buf, count), action


class TemporalEnsemblePolicy:
    def __init__(self, cfg: Config, model: ACT, params, frozen, batch_size: int):
        assert cfg.temporal_ensemble_coeff is not None
        self.cfg, self.params, self.frozen, self.batch_size = cfg, params, frozen, batch_size
        self.predict_chunk = make_predict_chunk(model)
        self.reset()

    def reset(self):
        self.state = temporal_ensemble_init(self.batch_size, self.cfg.chunk_size, self.cfg.action_dim)

    def select_action(self, obs):
        chunk = self.predict_chunk(self.params, self.frozen, obs)
        self.state, action = temporal_ensemble_update(self.state, chunk, self.cfg.temporal_ensemble_coeff)
        return action
```

### The idea
Run the model **every** step. Slot k of the buffer holds a running weighted average of all predictions made so far
for "the action k steps from now". Weights are `wᵢ = exp(−coeff·i)` with i = 0 the **oldest** prediction (older
predictions count more). Each step:

1. blend the fresh chunk into every slot,
2. output slot 0 (the action for **now**),
3. shift everything one slot earlier, since time moved forward.

Running weighted mean, for a slot that already averaged `c` predictions:
`new_mean = (old_mean · W[c−1] + new · w[c]) / W[c]`, where `W` = cumulative sum of `w`.

### Line by line
- **State** = `(buf, count)`: `buf` `(B, S, A)` holds the running means; `count` `(S,)` holds how many predictions each
  slot has absorbed. Starts as all zeros.
- `@jax.jit` on a plain function: the update is pure (state in → new state out), so it compiles fine.
- `buf, count = state`: unpack the tuple.
- `w = exp(−coeff · [0, 1, …, S−1])`, `W = cumsum(w)`: weights and their running totals, both `(S,)`.
- `c = count[:, None]` → `(S, 1)`, so it broadcasts against `(B, S, A)` as "one number per slot".
- `idx = jnp.minimum(c, S - 1)`: keeps indices in range.
- `old_sum = jnp.where(c > 0, buf * W[c−1], 0.0)`: turn each slot's mean back into a weighted **sum**. Empty slots
  (c = 0) have sum 0. `W[...]` with an integer array index ("fancy indexing") returns one value per slot, shape
  `(S, 1)`; `[None]` makes it `(1, S, 1)`.
  - Why `jnp.where` instead of `if`? `c` is an **array**, and you can't use a Python `if` on array values inside `jit`.
    `jnp.where(cond, a, b)` picks elementwise instead.
- `buf = (old_sum + actions * w[idx]) / W[idx]`: add the new prediction with its weight, divide by the new total.
- `count = jnp.minimum(count + 1, S)`: every slot absorbed one more.
- `action = buf[:, 0]`: slot 0 = action to execute now, `(B, A)`.
- `jnp.roll(buf, -1, axis=1)`: shift every slot one step earlier (slot 1 → 0, …). Slot 0 wraps around to the end.
  `.at[:, -1].set(0.0)` clears that last slot. `.at[...].set(...)` is JAX's "write into an array", and it returns a
  new array.
- Same shift for `count`.
- `TemporalEnsemblePolicy`: plain Python wrapper. `assert` fails loudly if ensembling isn't configured. Each
  `select_action` predicts a chunk and runs the update.

The LeRobot PyTorch version changes the buffer's **length** between calls (append then slice). `jit` needs fixed
shapes, so this version keeps a fixed-size buffer and uses `roll`. The results are the same: checked against
LeRobot's ensembler over 250 steps (max difference ≈ 4e-7).

### PyTorch
```python
class TemporalEnsemblePolicy:
    def __init__(self, cfg, model, batch_size):
        assert cfg.temporal_ensemble_coeff is not None
        self.cfg, self.model, self.batch_size = cfg, model, batch_size
        S = cfg.chunk_size
        self.w = torch.exp(-cfg.temporal_ensemble_coeff * torch.arange(S))
        self.W = torch.cumsum(self.w, dim=0)
        self.reset()

    def reset(self):
        self.buf = torch.zeros(self.batch_size, self.cfg.chunk_size, self.cfg.action_dim)
        self.count = torch.zeros(self.cfg.chunk_size, dtype=torch.long)

    def select_action(self, obs):
        actions = predict_chunk(self.model, obs)
        S = actions.shape[1]
        c = self.count[:, None]
        idx = c.clamp(max=S - 1)
        old_sum = torch.where(c > 0, self.buf * self.W[(c - 1).clamp(min=0)][None], 0.0)
        self.buf = (old_sum + actions * self.w[idx][None]) / self.W[idx][None]
        self.count = (self.count + 1).clamp(max=S)
        action = self.buf[:, 0]
        self.buf = torch.roll(self.buf, -1, dims=1)
        self.buf[:, -1] = 0.0
        self.count = torch.roll(self.count, -1)
        self.count[-1] = 0
        return action
```
(Matches LeRobot's `ACTTemporalEnsembler` exactly on the same 250-step test. Keep tensors on one device: add
`.to(actions.device)` for GPU use.)

### What changed
| JAX | PyTorch |
|---|---|
| state passed in and returned: `(state, action) = update(state, chunk)` | state stored on `self` and modified |
| `x.at[:, -1].set(0.0)` | `x[:, -1] = 0.0` (in-place write) |
| `jnp.minimum(x, k)` / `jnp.maximum` | `x.clamp(max=k)` / `x.clamp(min=k)` |
| `jnp.roll(x, -1, axis=1)` | `torch.roll(x, -1, dims=1)` |
| `@jax.jit` | none needed |

---

## 16. The demo (`if __name__ == "__main__":`)

### JAX
```python
if __name__ == "__main__":
    cfg = Config(chunk_size=10, n_action_steps=10, dim_model=64, n_heads=4, dim_feedforward=128,
                 n_encoder_layers=2, n_vae_encoder_layers=2, latent_dim=8)
    B, H, W = 4, 96, 128
    rng = jax.random.PRNGKey(0)
    k1, k2, k3, rng = jax.random.split(rng, 4)

    batch = {
        "observation.state": jax.random.normal(k1, (B, cfg.state_dim)),
        "images": [jax.random.normal(k2, (B, H, W, 3)) for _ in range(cfg.n_cameras)],
        "action": jax.random.normal(k3, (B, cfg.chunk_size, cfg.action_dim)),
        "action_is_pad": jnp.zeros((B, cfg.chunk_size), dtype=bool).at[:, -3:].set(True),
    }

    model = ACT(cfg)
    state = create_train_state(cfg, model, batch, rng)
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(state.params))
    print(f"trainable params: {n_params:,}")

    cfg_fast = dataclasses.replace(cfg, lr=1e-3)
    train_step = make_train_step(cfg_fast, model)
    state = create_train_state(cfg_fast, model, batch, rng)
    for i in range(30):
        rng, step_rng = jax.random.split(rng)
        state, metrics = train_step(state, batch, step_rng)
        if i % 5 == 0 or i == 29:
            print(i, {k: round(float(v), 4) for k, v in metrics.items()})

    obs = {"observation.state": batch["observation.state"], "images": batch["images"]}
    policy = ActionQueuePolicy(cfg, model, state.params, state.frozen)
    print("queue policy action:", policy.select_action(obs).shape)

    ens = TemporalEnsemblePolicy(dataclasses.replace(cfg, temporal_ensemble_coeff=0.01, n_action_steps=1),
                                 model, state.params, state.frozen, batch_size=B)
    print("ensemble policy action:", ens.select_action(obs).shape)
```

### Line by line
- `if __name__ == "__main__":` runs this block only when the file is executed directly (`python act_jax.py`), not
  when it's imported from another file.
- A **small** config (64-dim model, 10-step chunks, 96×128 images) so it runs in seconds on a laptop CPU.
- `rng = jax.random.PRNGKey(0)`: the seed. `jax.random.split(rng, 4)`: four independent keys (three for fake data,
  one kept as the running key).
- `batch`: fake random data with the right shapes. `.at[:, -3:].set(True)` marks the last 3 timesteps as padding, to
  exercise the mask.
- `jax.tree_util.tree_leaves(state.params)`: a flat list of every weight array. Summing `.size` counts the parameters.
- `dataclasses.replace(cfg, lr=1e-3)`: a copy of the config with a bigger learning rate, so the loss visibly drops.
- The training loop: split off a fresh key every step, call the jitted step, print. `float(v)` converts arrays to
  Python numbers (fine here, outside `jit`).
- Finally, one action from each inference policy.

### PyTorch
```python
if __name__ == "__main__":
    torch.manual_seed(0)
    cfg = Config(chunk_size=10, n_action_steps=10, dim_model=64, n_heads=4, dim_feedforward=128,
                 n_encoder_layers=2, n_vae_encoder_layers=2, latent_dim=8, lr=1e-3)
    B, H, W = 4, 96, 128
    batch = {
        "observation.state": torch.randn(B, cfg.state_dim),
        "images": [torch.randn(B, 3, H, W) for _ in range(cfg.n_cameras)],
        "action": torch.randn(B, cfg.chunk_size, cfg.action_dim),
        "action_is_pad": torch.zeros(B, cfg.chunk_size, dtype=torch.bool),
    }
    batch["action_is_pad"][:, -3:] = True

    model = ACT(cfg)
    print("trainable params:", f"{sum(p.numel() for p in model.parameters()):,}")
    optimizer = make_optimizer(cfg, model)
    for i in range(30):
        metrics = train_step(cfg, model, optimizer, batch)
        if i % 5 == 0 or i == 29:
            print(i, {k: round(v, 4) for k, v in metrics.items()})

    obs = {"observation.state": batch["observation.state"], "images": batch["images"]}
    print("queue policy action:", tuple(ActionQueuePolicy(cfg, model).select_action(obs).shape))
    ens_cfg = dataclasses.replace(cfg, temporal_ensemble_coeff=0.01, n_action_steps=1)
    print("ensemble policy action:", tuple(TemporalEnsemblePolicy(ens_cfg, model, B).select_action(obs).shape))
```

### What changed
- `torch.manual_seed(0)` once, versus a key you carry and split.
- Images are `(B, 3, H, W)`.
- `batch["action_is_pad"][:, -3:] = True` is an in-place write; JAX uses `.at[:, -3:].set(True)`.
- `sum(p.numel() for p in model.parameters())` ↔ `sum(x.size for x in jax.tree_util.tree_leaves(params))`.
  Both print **11,390,238** for this config: the two models have identical architectures.

---

## 17. Results of running both files

| | JAX (`act_jax.py`) | PyTorch (blocks above) |
|---|---|---|
| trainable params (small config) | 11,390,238 | 11,390,238 |
| 30 training steps, lr 1e-3 | loss 50.8 → 4.7 | loss 17.7 → 1.2 |
| action-queue policy output | `(4, 14)` | `(4, 14)` |
| temporal ensembler vs LeRobot | max diff ≈ 4e-7 | max diff 0.0 |

The loss values differ because the two start from different random weights (different RNGs and default
initialisations), not because the models differ.
