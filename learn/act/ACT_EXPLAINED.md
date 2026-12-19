# ACT from PyTorch to JAX: a complete, line-by-line guide

> **Who this is for:** you know what ACT is (CVAE + transformer + action chunking) and you know ML
> (attention, LayerNorm, KL, ResNet). You have **not** written much code. After reading this you should be
> able to (1) read every line of `src/lerobot/policies/act/modeling_act.py`, (2) write your own
> pseudocode for ACT, and (3) turn that pseudocode into JAX.
>
> **How it's organised**
> - **Part A: Foundations.** The Python, tensor operations, PyTorch modules, and JAX/Flax/Optax ideas used
>   in this file, each explained once with a PyTorch ↔ JAX side-by-side.
> - **Part B: The code, line by line.** Every line of `modeling_act.py`, commented, plus prose for anything
>   non-obvious. It links back to Part A.
> - **Part C: Writing it yourself.** A pseudocode template, then a **complete, tested JAX/Flax
>   implementation** of ACT commented line by line, plus the training/inference loops and debugging tips.
>
> Every JAX snippet in Part C was actually run: training steps, jit, and inference all work. The positional
> embeddings were checked numerically against the PyTorch versions (max difference 4e-7).

---

## 0. Running example and big picture

Whenever a shape is written below, it uses these numbers:

| Symbol | Meaning | Value |
|---|---|---|
| `B` | batch size (how many training examples processed at once) | 8 |
| `S` | `chunk_size`, number of future actions predicted per forward pass | 100 |
| `A` | action dimension (e.g. 14 joint targets for bimanual ALOHA) | 14 |
| `Ds` | robot state dimension (`observation.state`, the current joint positions) | 14 |
| `D` | `dim_model`, the transformer's hidden size | 512 |
| `H` | `n_heads`, attention heads (each head has 512/8 = 64 dims) | 8 |
| `F` | `dim_feedforward`, hidden size inside the MLP of each transformer layer | 3200 |
| `L` | `latent_dim`, size of the CVAE latent `z` | 32 |
| cams | number of cameras | 2, each image `(3, 480, 640)` = (channels, height, width) |
| `h, w` | spatial size after ResNet18 (downsamples by 32) | `15, 20`, so 15·20 = **300 tokens per camera** |

```
                         ┌────────────────────── TRAINING ONLY ──────────────────────┐
                         │ [CLS, state, a_1 … a_100] → VAE encoder (4 layers)          │
                         │ → CLS output → Linear → (μ, log σ²) → z = μ + σ·ε           │
                         └───────────────────────────────────────────────────────────┘
                                         │ z  (at inference: z = 0)
                                         ▼
images ─ResNet18─► (B,512,15,20) ─1×1 conv─► 300 tokens/cam ─┐
state ─Linear──► 1 token                                     ├─► ENCODER (4 layers) ─► memory: 602 tokens
z ─────Linear──► 1 token                                     ┘                                │
                                                                                              ▼
100 "query" slots (zeros + learned position) ────────────────► DECODER (1 layer, cross-attends memory)
                                                                                              │
                                                                          Linear 512→14 ◄─────┘
                                                                                │
                                                                    actions (B, 100, 14)
```

Encoder sequence length = 1 (latent) + 1 (state) + 2 × 300 (cameras) = **602 tokens**.

---

# PART A — FOUNDATIONS

## 1. The Python you need for this file

You only need a small slice of Python. Here's each feature as it appears in `modeling_act.py`.

### 1.1 Variables, `None`, booleans
```python
x = 5                # assign
mu = None            # None = "no value". ACT uses it for "no VAE output"
if mu is None: ...   # test for None with `is`, not ==
use_vae = True       # booleans are True / False (capitalised)
```

### 1.2 Lists, tuples, dicts
```python
tokens = [a, b]              # list: ordered, can grow
tokens.append(c)             # add one item at the end → [a, b, c]
tokens.extend([d, e])        # add every item from another list → [a, b, c, d, e]
tokens[0]                    # first item;  tokens[-1] = last item

pair = (actions, stats)      # tuple: like a list but fixed. Functions return several values as a tuple
a, b = pair                  # "unpacking": a = pair[0], b = pair[1]
actions_hat, (mu, logvar) = model(batch)   # nested unpacking: model returns (x, (y, z))

batch = {"action": t1, "observation.state": t2}   # dict: key → value
batch["action"]              # look up by key
"action" in batch            # True if the key exists
batch = dict(batch)          # make a (shallow) copy of a dict
```
In ACT, **`batch` is always a dict** mapping names like `"observation.state"` to tensors.

### 1.3 `if` / `else`, the one-line conditional, `for`
```python
if cond:
    ...
elif other:
    ...
else:
    ...

y = a if cond else b                 # one-line conditional: y = a when cond is true, else b

for layer in self.layers:            # loop over items of a list
    x = layer(x)

for i in range(4): ...               # i = 0, 1, 2, 3
```

### 1.4 List comprehensions
A compact way to build a list:
```python
[f(x) for x in items]                      # apply f to every item
[p for n, p in pairs if n.startswith("a")] # keep only items that pass the `if`
[ACTEncoderLayer(config) for _ in range(4)]# build 4 independent layers (`_` = "I don't use this variable")
```

### 1.5 Functions, type hints, default arguments
```python
def forward(self, x: Tensor, pos_embed: Tensor | None = None) -> Tensor:
    ...
    return x
```
- `x: Tensor` is a **type hint**. It's documentation only; Python doesn't enforce it.
- `Tensor | None` means "a Tensor or None".
- `= None` is a **default value**, used when the caller doesn't pass that argument.
- `-> Tensor` hints at what the function returns.
- Keyword arguments: `layer(x, pos_embed=p)` passes `p` by name.
- `**kwargs` means "accept any extra named arguments and ignore them / pass them on".

### 1.6 Classes, `self`, `__init__`, `super()`
A **class** bundles data (attributes) with functions (methods). Neural network layers are classes.
```python
class ACTEncoder(nn.Module):           # ACTEncoder "inherits from" nn.Module, so it gets all of Module's machinery
    def __init__(self, config):        # constructor: runs once when you write ACTEncoder(config)
        super().__init__()             # run the parent class's constructor first (required for nn.Module)
        self.layers = ...              # `self.something = ...` stores an attribute ON this object

    def forward(self, x):              # a method; `self` is the object itself, passed automatically
        for layer in self.layers:      # read the attribute back
            ...

enc = ACTEncoder(config)               # create an object ("instance"), which runs __init__
out = enc(x)                           # calling the object runs forward(x) (nn.Module magic, §3.1)
```
- **Class attributes** (written directly under `class`, not inside a method) are shared by all
  instances, e.g. `name = "act"`.
- `self.config.dim_model` means: on this object, get `config`, then on that, get `dim_model`.

### 1.7 Decorators
A line starting with `@` above a function wraps that function with extra behaviour:
```python
@torch.no_grad()           # PyTorch: don't track gradients inside this function
def select_action(...): ...

@jax.jit                   # JAX: compile this function (§4.6)
def train_step(...): ...

@nn.compact                # Flax: allow defining layers inline inside __call__ (§4.3)
def __call__(...): ...
```

### 1.8 Errors and checks
```python
assert cond, "message"                 # crash with message if cond is False (sanity check)
raise ValueError("message")            # crash on purpose with an error type + message
f"activation should be relu, not {activation}."   # f-string: {…} inserts a variable's value
```

### 1.9 Imports
```python
import torch                           # use as torch.zeros(...)
import torch.nn.functional as F        # alias: F.relu instead of torch.nn.functional.relu
from torch import Tensor, nn           # bring names in directly: nn.Linear instead of torch.nn.Linear
from ..pretrained import PreTrainedPolicy   # relative import: ".." = parent package folder
```

### 1.10 `lambda`
A tiny unnamed function in one line:
```python
square = lambda x: x * x               # same as: def square(x): return x * x
```
JAX code uses this a lot, e.g. `jax.tree_util.tree_map(lambda w: w * 2, params)`.

---

## 2. Tensors: the vocabulary and every operation in this file

A **tensor** (PyTorch) or **array** (JAX) is an n-dimensional grid of numbers. Three properties matter:

| Property | PyTorch | JAX | Example |
|---|---|---|---|
| shape | `x.shape` | `x.shape` | `(8, 100, 14)` |
| dtype (number type) | `x.dtype` | `x.dtype` | `float32`, `bool`, `int64` |
| device | `x.device` (`cpu`, `cuda:0`, `mps`) | handled automatically | |

**Naming dims.** `(B, S, A)` = (batch, sequence/time, features). "Dim 0" is the first, "dim -1" is the
last. In JAX/NumPy the word is **axis** (`axis=1`) instead of **dim** (`dim=1`). Same meaning.

**Layout conventions you'll meet:**
- Images in PyTorch: **NCHW** = `(B, C, H, W)`. In JAX/Flax: **NHWC** = `(B, H, W, C)`.
- PyTorch's attention here is **sequence-first**: `(S, B, D)`. Flax's is **batch-first**: `(B, S, D)`.

### 2.1 Creating tensors

| What | PyTorch | JAX (`jnp`) |
|---|---|---|
| all zeros | `torch.zeros((100, 8, 512))` | `jnp.zeros((100, 8, 512))` |
| all ones like another | `torch.ones_like(x)` | `jnp.ones_like(x)` |
| filled with a value | `torch.full((8, 2), False)` | `jnp.full((8, 2), False)` |
| 0, 1, …, n-1 | `torch.arange(n)` | `jnp.arange(n)` |
| standard-normal noise | `torch.randn_like(mu)` | `jax.random.normal(key, mu.shape)` (§4.5) |
| from numpy | `torch.from_numpy(a)` | `jnp.asarray(a)` |
| copy | `x.clone()` | not needed (arrays never change, §4.1) |
| cut from autograd | `x.detach()` | `jax.lax.stop_gradient(x)` |
| change dtype | `x.float()`, `x.to(dtype=...)` | `x.astype(jnp.float32)` |
| move device | `x.to(device)` | (ignore; JAX places arrays for you) |

### 2.2 Indexing and slicing
Indexing picks parts of a tensor. Each comma-separated slot is one dim.

```python
x.shape == (8, 100, 14)

x[0]            # first item along dim 0                      → (100, 14)
x[:, 0]         # ":" = keep all of dim 0; take index 0 of dim 1 → (8, 14)
x[:, :50]       # dim 1 from start up to (not incl.) 50         → (8, 50, 14)
x[:, 1:]        # dim 1 from index 1 to end (drop first)        → (8, 99, 14)
x[:, :-1]       # dim 1 everything except the last              → (8, 99, 14)
x[:, -1:]       # dim 1 only the last, but KEEP the dim          → (8, 1, 14)
x[:, -1]        # dim 1 only the last, dim removed              → (8, 14)
x[..., 0::2]    # "..." = all leading dims; last dim every 2nd starting at 0 (0,2,4,…) → (8, 100, 7)
x[..., 1::2]    # last dim indices 1,3,5,…                       → (8, 100, 7)
x[:, None]      # None inserts a new size-1 dim                  → (8, 1, 100, 14)
```
**Integer slice vs. single index:** `x[:, -1:]` keeps the dim (size 1); `x[:, -1]` drops it.

**Index with a tensor ("fancy indexing"):** `w[idx]` where `w` is `(100,)` and `idx` is an integer tensor of
shape `(99, 1)` returns shape `(99, 1)`. Each entry of `idx` is replaced by `w[that entry]`. Works the same in jnp.

**Writing into part of an array:** PyTorch does `x[:, -1] = 0` in place. JAX arrays can't be modified, so
you write `x = x.at[:, -1].set(0)`, which returns a new array (§4.1).

### 2.3 Broadcasting
When two tensors of different shapes are combined (`+ - * /`), dims of size 1 are automatically
"stretched" to match. Shapes are compared **from the right**:

```
tokens   (602, 8, 512)
pos      (602, 1, 512)    ← size-1 batch dim is repeated 8 times
sum   →  (602, 8, 512)

abs_err    (8, 100, 14)
valid_mask (8, 100, 1)    ← size-1 last dim repeated 14 times
product →  (8, 100, 14)
```
A missing leading dim also counts as size 1: `(512,) + (8, 512)` → `(8, 512)`. ACT relies on this
everywhere to add one positional embedding to every batch element. **Identical rules in JAX.**

### 2.4 Changing shape

| Operation | PyTorch | JAX | Example |
|---|---|---|---|
| add size-1 dim | `x.unsqueeze(1)` | `x[:, None]` or `jnp.expand_dims(x, 1)` | `(8,512)→(8,1,512)` |
| remove size-1 dim | `x.squeeze(1)` | `x.squeeze(1)` | `(8,1,512)→(8,512)` |
| swap two dims | `x.transpose(0, 1)` | `jnp.swapaxes(x, 0, 1)` | `(100,8,512)→(8,100,512)` |
| reorder all dims | `x.permute(1, 0, 2)` | `jnp.transpose(x, (1, 0, 2))` | new dim i = old dim perm[i] |
| reshape | `x.reshape(8, -1, 512)` | `x.reshape(8, -1, 512)` | `-1` = "whatever fits" |
| flatten from dim k | `x.flatten(3)` | `x.reshape(*x.shape[:3], -1)` | `(1,h,w,128,2)→(1,h,w,256)` |
| readable reshape | `einops.rearrange(x, "b c h w -> (h w) b c")` | same call works on jnp | `(8,512,15,20)→(300,8,512)` |
| tile | `einops.repeat(x, "1 d -> b 1 d", b=8)` | same, or `jnp.broadcast_to(x[None], (8,1,512))` | `(1,512)→(8,1,512)` |

**einops patterns:** names on the left label the input dims, the right side says what you want. Names in
parentheses get merged: `(h w)` = flatten h and w into one dim, row-major (index = row·w + col).

### 2.5 Joining tensors: `cat` vs `stack`
```python
# cat: join ALONG an existing dim, so shapes must match on all other dims
torch.cat([a, b], dim=1)       # (8,2,512) + (8,100,512) → (8,102,512)
jnp.concatenate([a, b], axis=1)

# stack: create a NEW dim and put the tensors side by side along it. All shapes must be identical
torch.stack([t1, t2, t3], dim=0)   # three (8,512) → (3,8,512)
jnp.stack([t1, t2, t3], axis=0)
```
**`list(tensor)`** goes the other way: it splits along dim 0 into a Python list. `list((602,8,512))` gives
602 tensors of `(8,512)`.

### 2.6 Math and reductions
```python
a + b, a - b, a * b, a / b        # elementwise (with broadcasting)
x.pow(2)        / x ** 2          # square     (jnp: x ** 2)
x.exp()         / torch.exp(x)    # e^x        (jnp.exp(x))
x.div(2)                          # x / 2
x.sin(), x.cos()                  # (jnp.sin, jnp.cos)
torch.abs(x)                      # (jnp.abs)
torch.cumsum(x, dim=0)            # running total: [1,2,3] → [1,3,6]   (jnp.cumsum(x, axis=0))
torch.clamp(x, max=100)           # min(x, 100)                         (jnp.minimum(x, 100) or jnp.clip)
x.clamp_min(1)                    # max(x, 1)                           (jnp.maximum(x, 1))
a @ b                             # matrix multiply (last two dims)     (same in jnp)

x.sum()                           # sum of everything → scalar
x.sum(-1)                         # sum over last dim → that dim disappears: (8,32) → (8,)
x.mean()                          # mean of everything
x.max(), x.min()
```
`F.l1_loss(a, b, reduction="none")` is just `abs(a - b)` elementwise. In JAX write `jnp.abs(a - b)`.

### 2.7 Boolean masks
```python
is_pad              # bool tensor (8, 100): True = padded timestep
~is_pad             # logical NOT: True = real timestep        (same in jnp)
mask.sum()          # True counts as 1 → number of True entries
x * mask            # bool is converted to 0/1 → zeroes out masked entries
jnp.where(cond, a, b)   # elementwise: a where cond is True, else b   (torch.where too)
```

### 2.8 In-place operations
`x *= w`, `x += y`, and `x /= w` in PyTorch **modify `x`'s memory directly**. JAX has no in-place ops: `x = x * w`
creates a new array. (JAX accepts the syntax `x *= w`, but it just means `x = x * w`.)

### 2.9 `.item()`
`loss.item()` converts a 1-element tensor to a plain Python number (and copies it GPU→CPU). It's only used for
logging. In JAX, use `float(loss)`, **outside** jitted functions.

---

## 3. PyTorch neural-network building blocks used in ACT

### 3.1 `nn.Module`: the base class for every layer
```python
class MyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(512, 512)   # sub-module: its weights are automatically registered as parameters of MyLayer
    def forward(self, x):
        return self.lin(x)

layer = MyLayer()          # weights are created NOW, randomly initialised, stored inside `layer`
y = layer(x)               # runs forward(x)
```
What `nn.Module` gives you for free:
- **`parameters()` / `named_parameters()`**: iterate all trainable weights, including those of sub-modules,
  with dotted names like `"encoder.layers.0.linear1.weight"`.
- **`.train()` / `.eval()`**: set `self.training = True/False` on every sub-module. Dropout only drops in
  train mode.
- **`.to(device)`**: move all weights to GPU/CPU.
- **`register_buffer(name, tensor)`**: store a **non-trainable** tensor that still gets saved and moved with
  the model (used for fixed positional embeddings).
- **`nn.ModuleList([...])`**: a list of sub-modules whose weights get registered (a plain Python list wouldn't
  register them).

### 3.2 Autograd: how PyTorch computes gradients
While a forward pass runs, PyTorch **records** every operation. `loss.backward()` walks that record backward and
puts gradients in each parameter's `.grad`. Then `optimizer.step()` updates the weights.
`@torch.no_grad()` turns recording off (faster inference). JAX does it differently (§4.4).

### 3.3 The layers ACT uses: what they compute, their weights, and the Flax equivalent

| PyTorch | Computes | Weights (PyTorch shape) | Flax equivalent | Flax weight shape |
|---|---|---|---|---|
| `nn.Linear(in, out)` | `y = x @ Wᵀ + b` on the **last** dim | `weight (out,in)`, `bias (out,)` | `nn.Dense(out)` (in is inferred) | `kernel (in,out)`, `bias (out,)` |
| `nn.Embedding(n, D)` | a learned table; `.weight` is used directly | `weight (n, D)` | `self.param("name", init, (n, D))` or `nn.Embed(n, D)` | `(n, D)` |
| `nn.Conv2d(in, out, k)` | 2D convolution on NCHW | `weight (out,in,k,k)` | `nn.Conv(out, (k,k))` on NHWC | `kernel (k,k,in,out)` |
| `nn.LayerNorm(D)` | normalise last dim to mean 0, var 1, then `·γ + β`; eps 1e-5 | `weight (D,)`, `bias (D,)` | `nn.LayerNorm(epsilon=1e-5)` (**default is 1e-6!**) | `scale`, `bias` |
| `nn.Dropout(p)` | in train mode, zero each entry with prob p and scale the rest by 1/(1-p) | none | `nn.Dropout(p)(x, deterministic=...)` | none |
| `nn.MultiheadAttention(D, H, dropout)` | multi-head attention, **sequence-first** | fused `in_proj_weight (3D,D)`, `out_proj` | `nn.MultiHeadDotProductAttention(num_heads=H, dropout_rate=p)`, **batch-first** | separate `query/key/value/out` |
| `nn.Identity()` | returns input unchanged | none | just don't call anything | none |
| `FrozenBatchNorm2d` | `(x - mean)/sqrt(var+eps)·γ + β`, all 4 fixed | 4 buffers | custom (§C) | non-param collection |
| `F.relu`, `F.gelu` | activations | none | `nn.relu`, `nn.gelu(x, approximate=False)` | none |

**`Linear` acts on the last dim only.** `nn.Linear(14, 512)` applied to `(8, 100, 14)` gives `(8, 100, 512)`:
the same 14→512 map is applied at every one of the 8×100 positions. Same for `nn.Dense`. A **1×1 conv** is
exactly this applied at every pixel.

### 3.4 `nn.MultiheadAttention` in detail (you'll need this to call Flax's correctly)
```python
out, weights = attn(query, key, value, key_padding_mask=mask)
#   query: (Lq, B, D)   key/value: (Lk, B, D)   ← SEQUENCE FIRST (batch_first=False is the default)
#   key_padding_mask: (B, Lk) bool, True = IGNORE that key
#   out: (Lq, B, D)     weights: (B, Lq, Lk) averaged over heads
```
Inside, for each head (64 dims each):
```
Q = query·Wqᵀ + bq      K = key·Wkᵀ + bk      V = value·Wvᵀ + bv
scores  = Q Kᵀ / √64                         (Lq × Lk per head)
scores[masked keys] = −∞
probs   = dropout(softmax(scores, over keys))
heads   = probs · V
out     = concat(heads) · Woᵀ + bo
```
Flax's `nn.MultiHeadDotProductAttention` computes the same thing, but:
1. inputs are **batch-first** `(B, L, D)`;
2. the mask means the **opposite**: `True` = **attend**, shape broadcastable to `(B, H, Lq, Lk)`;
3. it returns only the output, not `(out, weights)`.

---

## 4. JAX, jax.numpy, Flax and Optax: the mental model

### 4.1 JAX's core rule: pure functions, immutable arrays
JAX code is written as **pure functions**: outputs depend only on inputs, and nothing is changed in place.
- Arrays can't be modified: `x.at[i].set(v)` returns a new array.
- No hidden state: weights, optimizer state and random keys are **passed in and returned out** explicitly.

This one rule explains almost every difference from PyTorch.

### 4.2 `jax.numpy` (`jnp`)
NumPy's API, but running on GPU/TPU and differentiable. Section 2 already showed the side-by-sides.
**Plain `numpy` (`np`)** is still useful for constants computed once (like positional tables). Convert them
with `jnp.asarray(...)`.

### 4.3 Flax (`flax.linen as nn`): modules without weights inside
In Flax, a module **describes** a computation; the **weights live in a separate nested dict** that you pass in.

```python
class MLP(nn.Module):
    hidden: int                          # module "fields" (hyper-parameters), declared like dataclass fields

    def setup(self):                     # ≈ PyTorch __init__: declare sub-layers here
        self.lin1 = nn.Dense(self.hidden)
        self.lin2 = nn.Dense(512)

    def __call__(self, x):               # ≈ PyTorch forward
        return self.lin2(nn.relu(self.lin1(x)))

model = MLP(hidden=3200)                 # NO weights are created here
variables = model.init(key, x_example)   # runs __call__ once on example input to CREATE weights
#   variables == {"params": {"lin1": {"kernel": (512,3200), "bias": (3200,)}, "lin2": {...}}}
y = model.apply(variables, x)            # forward pass: model + weights passed explicitly
```

| PyTorch | Flax |
|---|---|
| `__init__` | `setup()` (or define layers inline with `@nn.compact`) |
| `forward` | `__call__` |
| `layer = MyLayer(); y = layer(x)` | `vars = model.init(key, x); y = model.apply(vars, x)` |
| `self.weight = nn.Parameter(torch.randn(n, D))` | `self.weight = self.param("weight", nn.initializers.normal(1.0), (n, D))` |
| `register_buffer` | a numpy constant, or `self.variable("collection_name", ...)` |
| `self.training` | an explicit argument such as `train: bool` / `deterministic: bool` |
| `nn.ModuleList([...])` | a plain Python list in `setup` (Flax registers it, names `layers_0`, `layers_1`, …) |

**Two styles.** `setup()` + `__call__` mirrors PyTorch, so Part C uses it for the big modules.
`@nn.compact` lets you write `nn.Dense(512)(x)` inline in `__call__`, which is handy for small blocks (the ResNet).

**Lazy init gotcha:** Flax creates weights for a sub-module only if `init` actually **calls** it. ACT's VAE
encoder is only called when `train=True`, so you must call `init(..., train=True)` or the VAE weights won't exist.

**Variable collections.** The dict from `init` can have several top-level "collections": `"params"` (trainable)
plus any you name yourself. Part C puts the frozen BatchNorm statistics in a `"frozen"` collection, so they're
never handed to the optimizer.

### 4.4 Gradients: `jax.grad` and `jax.value_and_grad`
No `.backward()`. You **transform a function into its gradient function**:
```python
def loss_fn(params, batch):
    pred = model.apply({"params": params}, batch)
    return jnp.mean((pred - batch["y"]) ** 2)

grads = jax.grad(loss_fn)(params, batch)            # gradient w.r.t. the FIRST argument; same nested shape as params
loss, grads = jax.value_and_grad(loss_fn)(params, batch)                    # both at once
(loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, batch)  # loss_fn returns (loss, extra_dict)
```
There's no `no_grad` because nothing is recorded unless you call `grad`. To block gradients through a value,
use `jax.lax.stop_gradient(x)`.

### 4.5 Randomness: explicit keys
No global random state. You hold a **key** and **split** it each time you need fresh randomness:
```python
key = jax.random.PRNGKey(0)                  # seed
key, sub = jax.random.split(key)             # one key → two independent keys
eps = jax.random.normal(sub, (8, 32))        # ε ~ N(0, 1)
```
**In Flax**, layers that need randomness (dropout, the VAE sample) ask for a named stream. You supply the keys
at `apply` time:
```python
model.apply(vars, batch, train=True, rngs={"dropout": k1, "latent": k2})
# inside a module:  self.make_rng("latent")  → a fresh key from the "latent" stream
#                   nn.Dropout uses the "dropout" stream automatically
```

### 4.6 Speed: `jax.jit`
`jax.jit(f)` compiles `f` with XLA. The first call **traces** it: it runs the Python once with placeholder
arrays to record the math, then compiles. Later calls with the same shapes skip Python and run the compiled code.

Rules that follow from tracing:
- Inside `jit`, **don't use array values in Python `if`s** (the value isn't known while tracing). Use `jnp.where`,
  or make the flag a Python bool (like `train`) that is fixed per compiled version.
- **Shapes must be fixed.** Different shapes trigger a recompile.
- **Don't call `float(x)` or `print(x)` on arrays inside `jit`.** Use `jax.debug.print("{}", x)` for debugging.
- Python lists, loops and `if` on Python values are fine. They're unrolled while tracing.

### 4.7 Pytrees
A **pytree** is any nesting of dicts, lists and tuples with arrays at the leaves. Flax params, optimizer
states and your `batch` dict are all pytrees. JAX functions accept them anywhere.
```python
jax.tree_util.tree_map(lambda w: w.shape, params)      # same structure, shapes instead of arrays (great for printing)
jax.tree_util.tree_map(lambda a, b: a - b, p1, p2)     # combine two same-shaped trees leaf by leaf
jax.tree_util.tree_map_with_path(lambda path, w: ..., params)  # also gives each leaf's key path
```

### 4.8 Optax: optimizers as pure functions
```python
tx = optax.adamw(learning_rate=1e-5, weight_decay=1e-4)   # ≈ torch.optim.AdamW
opt_state = tx.init(params)                               # Adam's moment estimates, as a pytree

updates, opt_state = tx.update(grads, opt_state, params)  # ≈ optimizer.step(), part 1: compute the step
params = optax.apply_updates(params, updates)             # part 2: apply it → NEW params
```
No `zero_grad()` (gradients are fresh return values every step). Gradient clipping is chained in:
`optax.chain(optax.clip_by_global_norm(10.0), optax.adamw(...))`.
Different learning rates for different parameter groups use `optax.multi_transform` with a label function (§5.2).

### 4.9 einops
A small library for readable reshapes that works identically on numpy, torch and jnp arrays:
`einops.rearrange`, `einops.repeat`, `einops.reduce`. You can keep ACT's einops lines unchanged in JAX.

---

# PART B — THE CODE, LINE BY LINE

Each block has the real source with a comment on every line, then **"What's happening"** (prose), then
**"In JAX"** (how that block translates). Docstrings are trimmed; everything else is included.

## 5. `ACTPolicy`: the wrapper around the network

`ACTPolicy` does three jobs: it **owns** the network (`self.model`), **manages inference** (handing out one
action per env step from a predicted chunk), and **computes the training loss**. The math lives in `ACT` (§7–8).

### 5.1 Class header and constructor

```python
class ACTPolicy(PreTrainedPolicy):                     # new class; inherits nn.Module + HF Hub save/load from PreTrainedPolicy
    config_class = ACTConfig                           # class attribute: the loader uses it to know which config to build
    name = "act"                                       # class attribute: registry name (CLI: --policy.type=act)
    _fsdp_wrap_modules = ["ACTEncoderLayer", "ACTDecoderLayer"]  # multi-GPU sharding hint; irrelevant for you

    def __init__(self, config: ACTConfig, **kwargs):   # constructor; config holds every hyper-parameter; **kwargs swallows extras
        super().__init__(config)                       # run parent constructor (sets up nn.Module internals, stores config)
        config.validate_features()                     # sanity check: needs image or env-state input, and an action output
        self.config = config                           # store config on the object so other methods can read self.config.X

        self.model = ACT(config)                       # build the network; ALL weights are created and randomly initialised here

        if config.temporal_ensemble_coeff is not None: # only if the user asked for temporal ensembling
            self.temporal_ensembler = ACTTemporalEnsembler(config.temporal_ensemble_coeff, config.chunk_size)  # §6

        self.reset()                                   # create an empty action queue (or reset the ensembler)
```

**What's happening.** `self.model = ACT(config)` is the key line. Because `ACT` is an `nn.Module` assigned to
`self`, its weights are registered as this policy's weights. They show up in `self.parameters()` with names
starting `model.`.

**In JAX.** No wrapper class is needed. You'll have `model = ACT(cfg)` (a weightless description),
`variables = model.init(...)` (the weights), and plain functions `loss_fn`, `train_step`, `predict_chunk` (Part C).

### 5.2 `get_optim_params`: two learning-rate groups

```python
    def get_optim_params(self) -> list[dict[str, Any]]:      # returns a list of "parameter groups" for torch.optim
        return [
            {                                                # GROUP 1: all weights except the ResNet
                "params": [                                  # list comprehension building the list of weight tensors:
                    p                                        #   keep the tensor p ...
                    for n, p in self.named_parameters()      #   ... looping over (name, tensor) pairs, e.g. ("model.encoder.layers.0.linear1.weight", tensor)
                    if not n.startswith("model.backbone")    #   ... only if the name does NOT start with "model.backbone"
                    and p.requires_grad                      #   ... and the tensor is trainable
                ]
            },                                               # no "lr" key → uses the optimizer's default lr (1e-5)
            {                                                # GROUP 2: the ResNet
                "params": [
                    p
                    for n, p in self.named_parameters()
                    if n.startswith("model.backbone") and p.requires_grad   # names that DO start with model.backbone
                ],
                "lr": self.config.optimizer_lr_backbone,     # this group's own learning rate (default also 1e-5)
            },
        ]
```

**What's happening.** PyTorch optimizers accept a list of groups, each with its own settings. LeRobot then builds
`AdamW(groups, lr=1e-5, weight_decay=1e-4)`. With the defaults, both groups get the same lr, so this has no effect
unless you change `optimizer_lr_backbone`.

**In JAX.** Params are a nested dict, and a weight's "name" is its **path** of keys. Label each leaf, then give
each label its own optimizer:

```python
def label_fn(params):                                         # params: nested dict of arrays
    def label(path, leaf):                                    # called once per weight
        path_str = jax.tree_util.keystr(path)                 # e.g. "['backbone']['Conv_0']['kernel']"
        return "backbone" if "backbone" in path_str else "rest"
    return jax.tree_util.tree_map_with_path(label, params)    # same nested shape, strings instead of arrays

tx = optax.multi_transform(
    {"backbone": optax.adamw(1e-5, weight_decay=1e-4),        # optimizer used for leaves labelled "backbone"
     "rest":     optax.adamw(1e-5, weight_decay=1e-4)},       # optimizer used for leaves labelled "rest"
    label_fn)
# Freeze the backbone instead?  "backbone": optax.set_to_zero()
```
While you're getting started, `tx = optax.adamw(1e-5, weight_decay=1e-4)` is equivalent.

### 5.3 `reset`: called at the start of every episode

```python
    def reset(self):
        if self.config.temporal_ensemble_coeff is not None:          # ensembling mode?
            self.temporal_ensembler.reset()                          # clear its running averages
        else:                                                        # default: queue mode
            self._action_queue = deque([], maxlen=self.config.n_action_steps)
            #   deque = double-ended queue: append on the right, popleft() takes from the left (FIFO)
            #   starts empty ([]); maxlen caps it at n_action_steps (default 100)
```

### 5.4 `select_action`: one action per environment step

```python
    @torch.no_grad()                                                  # decorator: no gradient recording inside (inference only, faster)
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:      # batch: the current observation dict
        self.eval()                                                   # set training=False everywhere → dropout off

        if self.config.temporal_ensemble_coeff is not None:           # ENSEMBLING MODE: run the network every step
            actions = self.predict_action_chunk(batch)                # predicted chunk (B, S, A) = (8, 100, 14)
            action = self.temporal_ensembler.update(actions)          # blend with earlier predictions → (B, A)
            return action                                             # function ends here in this mode

        # QUEUE MODE (default)
        if len(self._action_queue) == 0:                              # nothing left in the queue → need a new chunk
            actions = self.predict_action_chunk(batch)[:, : self.config.n_action_steps]
            #   predict_action_chunk(batch) → (B, S, A)
            #   [:, :n] → keep all batch items, first n timesteps → (B, n_action_steps, A) = (8, 100, 14)

            self._action_queue.extend(actions.transpose(0, 1))
            #   transpose(0, 1): swap dims 0 and 1 → (n_action_steps, B, A) = (100, 8, 14)
            #   extend() iterates its argument; iterating a tensor walks dim 0
            #   → pushes 100 separate tensors, each (B, A) = (8, 14), one per future timestep
        return self._action_queue.popleft()                           # remove & return the oldest → (B, A)
```

**What's happening.** This is action chunking at deployment: one forward pass → 100 actions → execute them one by
one over 100 env steps → then predict again. The transpose is needed because the queue should hold **timesteps**,
and each element should be a whole batch's action for that timestep.

**In JAX.** Keep this loop in plain Python **outside** `jit`. Only the network call is jitted:
```python
queue = []
def select_action(params, obs):
    global queue
    if not queue:                                         # empty?
        chunk = predict_chunk(params, obs)                # jitted, (B, S, A)
        queue = [chunk[:, t] for t in range(n_action_steps)]   # list of (B, A)
    return queue.pop(0)                                   # oldest first
```

### 5.5 `predict_action_chunk`

```python
    @torch.no_grad()                                              # inference only
    def predict_action_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        self.eval()                                               # dropout off

        if self.config.image_features:                            # dict of camera keys → feature info, e.g. {"observation.images.top": ..., "observation.images.wrist": ...}
            batch = dict(batch)                                   # shallow copy: new dict, same tensors (don't modify the caller's dict)
            batch[OBS_IMAGES] = [batch[key] for key in self.config.image_features]
            #   new key "observation.images" → a Python LIST of the camera tensors, in config order
            #   each element: (B, 3, 480, 640)

        actions = self.model(batch)[0]                            # self.model(...) runs ACT.forward → returns (actions, (mu, logvar)); [0] takes actions
        return actions                                            # (B, S, A) = (8, 100, 14)
```

**In JAX.**
```python
@jax.jit
def predict_chunk(params, batch):
    actions, _ = model.apply({"params": params, "frozen": frozen}, batch, train=False)   # train=False → z = 0, no dropout
    return actions
```
Pack the cameras into `batch["images"] = [img_top, img_wrist]` (a list is a valid pytree) in NHWC layout.

### 5.6 `forward`: the training loss

```python
    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        if self.config.image_features:                                   # same camera packing as above
            batch = dict(batch)
            batch[OBS_IMAGES] = [batch[key] for key in self.config.image_features]

        actions_hat, (mu_hat, log_sigma_x2_hat) = self.model(batch)      # run ACT.forward in training mode (VAE active)
        #   actions_hat      (B, S, A) = (8, 100, 14)  predicted actions
        #   mu_hat           (B, L)    = (8, 32)       latent mean
        #   log_sigma_x2_hat (B, L)    = (8, 32)       latent log-variance (log σ²)

        abs_err = F.l1_loss(batch[ACTION], actions_hat, reduction="none")
        #   |true − predicted| elementwise; reduction="none" = keep every element → (8, 100, 14)

        valid_mask = ~batch["action_is_pad"].unsqueeze(-1)
        #   batch["action_is_pad"]: (8, 100) bool; True where the episode ended before the chunk did (padding)
        #   .unsqueeze(-1): add a size-1 last dim → (8, 100, 1) so it broadcasts against (8, 100, 14)
        #   ~ : flip → True = real action
        #   (note: Python applies .unsqueeze before ~)

        num_valid = valid_mask.sum() * abs_err.shape[-1]
        #   valid_mask.sum(): count of True = number of real timesteps across the batch
        #   × abs_err.shape[-1] (= 14) → number of real ELEMENTS

        l1_loss = (abs_err * valid_mask).sum() / num_valid.clamp_min(1)
        #   abs_err * valid_mask: zero the padded errors (bool → 0/1, broadcast over 14)
        #   .sum(): total error over real elements; / count → mean over real elements only
        #   .clamp_min(1): never divide by 0

        loss_dict = {"l1_loss": l1_loss.item()}                          # .item(): tensor → Python float, for logging
        if self.config.use_vae and log_sigma_x2_hat is not None:         # VAE was used in this forward pass
            mean_kld = (
                (-0.5 * (1 + log_sigma_x2_hat - mu_hat.pow(2) - (log_sigma_x2_hat).exp()))
                #   KL(N(μ, σ²) ‖ N(0, 1)) per latent dim = −½ (1 + log σ² − μ² − σ²) → (8, 32)
                .sum(-1)                                                 # sum over the 32 latent dims → (8,)
                .mean()                                                  # average over the batch → scalar
            )
            loss_dict["kld_loss"] = mean_kld.item()                      # log it
            loss = l1_loss + mean_kld * self.config.kl_weight            # total loss = L1 + 10 · KL
        else:
            loss = l1_loss                                               # no VAE → L1 only

        return loss, loss_dict                                           # loss: scalar tensor (you call loss.backward() on it)
```

**What's happening.** In PyTorch, the training script then does `loss.backward(); optimizer.step(); optimizer.zero_grad()`.

**In JAX.** The same math, written as a function of `params` so `jax.value_and_grad` can differentiate it:
```python
def loss_fn(params, batch, rng):
    rng_dropout, rng_latent = jax.random.split(rng)                     # one key each for dropout and the VAE sample
    actions_hat, (mu, logvar) = model.apply(
        {"params": params, "frozen": frozen}, batch, train=True,
        rngs={"dropout": rng_dropout, "latent": rng_latent})
    abs_err = jnp.abs(batch["action"] - actions_hat)                     # (B, S, A)
    valid = (~batch["action_is_pad"])[..., None].astype(abs_err.dtype)   # (B, S, 1) as 0.0/1.0
    l1 = (abs_err * valid).sum() / jnp.maximum(valid.sum() * abs_err.shape[-1], 1.0)
    kld = (-0.5 * (1 + logvar - mu ** 2 - jnp.exp(logvar))).sum(-1).mean()
    return l1 + cfg.kl_weight * kld, {"l1_loss": l1, "kld_loss": kld}   # (loss, aux)
```

---

## 6. `ACTTemporalEnsembler` (optional inference mode)

**The idea.** Run the policy **every** step. At time t you hold up to S predictions for "the action at t" (made
at steps t, t−1, …, t−S+1). Output their weighted average, with weights `w_i = exp(−m·i)` where `i = 0` is the
**oldest** prediction, so older predictions count more when `m > 0`. It's computed as a running (online) average
so no history is stored.

```python
class ACTTemporalEnsembler:                                  # plain Python class (not nn.Module): no weights, just state
    def __init__(self, temporal_ensemble_coeff: float, chunk_size: int) -> None:
        self.chunk_size = chunk_size                         # S = 100
        self.ensemble_weights = torch.exp(-temporal_ensemble_coeff * torch.arange(chunk_size))
        #   torch.arange(100) = [0, 1, …, 99];  × −m;  exp → w = [w_0, …, w_99], shape (100,)
        self.ensemble_weights_cumsum = torch.cumsum(self.ensemble_weights, dim=0)
        #   running totals W_k = w_0 + … + w_k, shape (100,)
        self.reset()                                         # start with no history

    def reset(self):
        self.ensembled_actions = None                        # running weighted means; becomes (B, S or S−1, A)
        self.ensembled_actions_count = None                  # how many predictions each slot has absorbed; (S or S−1, 1)

    def update(self, actions: Tensor) -> Tensor:            # actions: this step's fresh chunk (B, S, A)
        self.ensemble_weights = self.ensemble_weights.to(device=actions.device)            # put weights on same device (GPU) as actions
        self.ensemble_weights_cumsum = self.ensemble_weights_cumsum.to(device=actions.device)

        if self.ensembled_actions is None:                   # very first call after reset
            self.ensembled_actions = actions.clone()         # copy: mean of one prediction = that prediction → (B, S, A)
            self.ensembled_actions_count = torch.ones(
                (self.chunk_size, 1), dtype=torch.long, device=self.ensembled_actions.device
            )                                                # every slot has count 1 → (S, 1) integers; the trailing 1 is for broadcasting later
        else:
            # Now self.ensembled_actions is (B, S−1, A): slots for times t … t+S−2, left from last step
            self.ensembled_actions *= self.ensemble_weights_cumsum[self.ensembled_actions_count - 1]
            #   count − 1: (S−1, 1) integers
            #   W[count − 1]: fancy indexing → (S−1, 1), one W value per slot; broadcasts as (1, S−1, 1)
            #   mean × (sum of old weights) = old weighted SUM;  *= modifies in place
            self.ensembled_actions += actions[:, :-1] * self.ensemble_weights[self.ensembled_actions_count]
            #   actions[:, :-1]: fresh predictions for times t … t+S−2 → (B, S−1, A)  (lines up with the slots)
            #   w[count]: the weight for the (count+1)-th prediction of each slot → (S−1, 1)
            #   add the new weighted term to the sum
            self.ensembled_actions /= self.ensemble_weights_cumsum[self.ensembled_actions_count]
            #   divide by the new total weight W[count] → updated weighted MEAN
            self.ensembled_actions_count = torch.clamp(self.ensembled_actions_count + 1, max=self.chunk_size)
            #   each slot absorbed one more prediction; clamp so the index never exceeds S
            self.ensembled_actions = torch.cat([self.ensembled_actions, actions[:, -1:]], dim=1)
            #   actions[:, -1:]: the brand-new farthest-future step t+S−1 → (B, 1, A)
            #   append along time → (B, S, A)
            self.ensembled_actions_count = torch.cat(
                [self.ensembled_actions_count, torch.ones_like(self.ensembled_actions_count[-1:])]
            )                                                # append a count of 1 for that new slot → (S, 1)

        action, self.ensembled_actions, self.ensembled_actions_count = (   # tuple assignment: three things at once
            self.ensembled_actions[:, 0],                    # slot 0 = action for NOW → (B, A), returned
            self.ensembled_actions[:, 1:],                   # keep the rest for next step → (B, S−1, A)
            self.ensembled_actions_count[1:],                # and their counts → (S−1, 1)
        )
        return action                                        # (B, A)
```

**The online-mean formula** (per slot, after `c` predictions with weights `w_0..w_{c−1}`):
```
mean_new = (mean_old · W_{c−1} + x_new · w_c) / W_c
```

**In JAX.** State changes shape here (None → S → S−1). Under `jit`, use a fixed-size buffer and `jnp.roll`:
```python
# state = (buf: (B, S, A) float, count: (S,) int32), both start as zeros
def ensemble_update(state, actions, w, W):          # w, W: (S,) arrays
    buf, count = state                              # unpack the tuple
    c = count[:, None]                              # (S, 1) for broadcasting
    idx = jnp.minimum(c, S - 1)                     # index must stay ≤ S−1
    old_sum = jnp.where(c > 0, buf * W[jnp.maximum(c - 1, 0)][None], 0.0)   # weighted sum so far (0 for empty slots)
    buf = (old_sum + actions * w[idx][None]) / W[idx][None]                 # new weighted mean
    count = jnp.minimum(count + 1, S)
    action = buf[:, 0]                              # (B, A) for now
    buf = jnp.roll(buf, -1, axis=1).at[:, -1].set(0.0)   # shift everything one step earlier; clear last slot
    count = jnp.roll(count, -1).at[-1].set(0)
    return (buf, count), action                     # new state + output
```

---

## 7. `ACT.__init__`: creating every weight

### 7.1 Start

```python
class ACT(nn.Module):                                   # the network itself
    def __init__(self, config: ACTConfig) -> None:
        super().__init__()                              # required first line for any nn.Module
        self.config = config                            # keep hyper-parameters

        action_feature = config.action_feature          # describes the action output, e.g. shape (14,)
        if action_feature is None:                      # no action output configured → can't build the head
            raise ValueError("ACT requires an action output feature (FeatureType.ACTION) in `output_features`.")
```

`config.robot_state_feature`, `config.env_state_feature`, and `config.image_features` work the same way: each is
`None`/empty if that input isn't used, otherwise it has a `.shape`. So `if self.config.robot_state_feature:`
reads as "if the robot has a state input".

### 7.2 VAE encoder weights

```python
        if self.config.use_vae:                                              # build the CVAE encoder only if enabled
            self.vae_encoder = ACTEncoder(config, is_vae_encoder=True)       # a 4-layer transformer encoder with its OWN weights (§9.1)
            self.vae_encoder_cls_embed = nn.Embedding(1, config.dim_model)   # a table with 1 row of 512 → the learned [CLS] token, init N(0,1)
            if self.config.robot_state_feature:                              # robot has a state input?
                self.vae_encoder_robot_state_input_proj = nn.Linear(
                    self.config.robot_state_feature.shape[0],                # in: 14 (shape[0] = first entry of (14,))
                    config.dim_model,                                        # out: 512
                )                                                            # weight (512, 14), bias (512,)
            self.vae_encoder_action_input_proj = nn.Linear(
                action_feature.shape[0],                                     # in: 14
                config.dim_model,                                            # out: 512 (applied to each of the 100 actions)
            )
            self.vae_encoder_latent_output_proj = nn.Linear(config.dim_model, config.latent_dim * 2)
            #   512 → 64: the first 32 outputs will be μ, the last 32 log σ²
            num_input_token_encoder = 1 + config.chunk_size                  # CLS + 100 actions = 101 tokens
            if self.config.robot_state_feature:
                num_input_token_encoder += 1                                 # + state token → 102
            self.register_buffer(                                            # store a constant tensor on the module (saved, moved to GPU, NOT trained)
                "vae_encoder_pos_enc",                                       # it becomes self.vae_encoder_pos_enc
                create_sinusoidal_pos_embedding(num_input_token_encoder, config.dim_model).unsqueeze(0),
                #   fixed sin/cos table (102, 512) (§10.1) → unsqueeze(0) adds a batch dim → (1, 102, 512)
            )
```

**In JAX (inside `setup`).**
```python
if c.use_vae:
    self.vae_encoder = Encoder(c, c.n_vae_encoder_layers)
    self.vae_cls = self.param("vae_cls", nn.initializers.normal(stddev=1.0), (1, D))   # learned (1, 512)
    self.vae_state_proj = nn.Dense(D)          # input size (14) is inferred at init
    self.vae_action_proj = nn.Dense(D)
    self.vae_latent_out = nn.Dense(2 * c.latent_dim)
# the sinusoid buffer: just compute sinusoid_1d(102, 512) as a numpy constant where you need it
```

### 7.3 The ResNet backbone

```python
        if self.config.image_features:                                       # only if there are cameras
            backbone_model = getattr(torchvision.models, config.vision_backbone)(
            #   getattr(module, "resnet18") = torchvision.models.resnet18 (look up a function by its name string)
            #   then call it with:
                replace_stride_with_dilation=[False, False, config.replace_final_stride_with_dilation],
                #   for layer2/3/4: swap the stride-2 for dilation? Only resnet50+ supports it; must be False for resnet18
                weights=config.pretrained_backbone_weights,                  # "ResNet18_Weights.IMAGENET1K_V1" → download ImageNet weights
                norm_layer=FrozenBatchNorm2d,                                # use frozen BN everywhere (fixed stats, no learning)
            )
            self.backbone = IntermediateLayerGetter(backbone_model, return_layers={"layer4": "feature_map"})
            #   run the ResNet only up to layer4 (skip global pool + classifier)
            #   returns a dict {"feature_map": tensor (B, 512, 15, 20)}
```
`backbone_model` (without `self.`) is a local variable. It's used again below (`backbone_model.fc.in_features`) and
then thrown away. Only `self.backbone` is kept.

**In JAX.** `self.backbone = ResNet18Trunk()` (written by hand in Part C §13.2).

### 7.4 The main transformer

```python
        self.encoder = ACTEncoder(config)        # 4 encoder layers (§9.1–9.2)
        self.decoder = ACTDecoder(config)        # 1 decoder layer + final LayerNorm (§9.3–9.4)
```

### 7.5 Encoder input projections (everything → 512-dim tokens)

```python
        if self.config.robot_state_feature:
            self.encoder_robot_state_input_proj = nn.Linear(
                self.config.robot_state_feature.shape[0], config.dim_model   # 14 → 512: the state token
            )
        if self.config.env_state_feature:                                    # (simulation only: object poses etc.)
            self.encoder_env_state_input_proj = nn.Linear(
                self.config.env_state_feature.shape[0], config.dim_model     # env_dim → 512: the env-state token
            )
        self.encoder_latent_input_proj = nn.Linear(config.latent_dim, config.dim_model)   # 32 → 512: the latent token
        if self.config.image_features:
            self.encoder_img_feat_input_proj = nn.Conv2d(
                backbone_model.fc.in_features,                               # 512: channels coming out of layer4
                config.dim_model,                                            # 512
                kernel_size=1,                                               # 1×1 conv = the same Linear at every pixel
            )
```

### 7.6 Positional embeddings and the output head

```python
        n_1d_tokens = 1                                                      # count non-image tokens: latent
        if self.config.robot_state_feature:
            n_1d_tokens += 1                                                 # + state
        if self.config.env_state_feature:
            n_1d_tokens += 1                                                 # + env state
        self.encoder_1d_feature_pos_embed = nn.Embedding(n_1d_tokens, config.dim_model)
        #   learned table (2, 512): row 0 = position vector for the latent token, row 1 = for the state token

        if self.config.image_features:
            self.encoder_cam_feat_pos_embed = ACTSinusoidalPositionEmbedding2d(config.dim_model // 2)
            #   // = integer division → 256. Fixed (no weights) 2D sin/cos: 256 channels for y + 256 for x (§10.2)

        self.decoder_pos_embed = nn.Embedding(config.chunk_size, config.dim_model)
        #   learned table (100, 512): one "query" vector per future timestep (DETR object queries)

        self.action_head = nn.Linear(config.dim_model, action_feature.shape[0])   # 512 → 14 at each timestep

        self._reset_parameters()                                             # re-initialise transformer weights (next block)

    def _reset_parameters(self):
        for p in chain(self.encoder.parameters(), self.decoder.parameters()):   # all weights of the main encoder, then decoder
            if p.dim() > 1:                                                     # p.dim() = number of dims; >1 = matrices (skip bias vectors, LN params)
                nn.init.xavier_uniform_(p)                                      # overwrite in place (trailing _ = in place) with U(±√(6/(fan_in+fan_out)))
```

**In JAX.**
```python
self.state_proj  = nn.Dense(D)
self.latent_proj = nn.Dense(D)
self.img_proj    = nn.Dense(D)                                         # 1×1 conv on NHWC == Dense on the channel axis
self.pos_1d      = self.param("pos_1d", nn.initializers.normal(1.0), (2, D))
self.query_pos   = self.param("query_pos", nn.initializers.normal(1.0), (c.chunk_size, D))
self.action_head = nn.Dense(c.action_dim)
```
For Xavier like PyTorch: `nn.Dense(D, kernel_init=nn.initializers.xavier_uniform())`. The Flax default
(LeCun normal) also trains fine. Matching init exactly only matters if you compare against PyTorch numerically.

---

## 8. `ACT.forward`: the full computation

### 8.1 Setup

```python
    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, tuple[Tensor, Tensor] | tuple[None, None]]:
        #   returns (actions, (mu, logvar)) or (actions, (None, None))
        if self.config.use_vae and self.training:                   # self.training is True after .train(), False after .eval()
            assert ACTION in batch, (                               # crash early if training data has no actions
                "actions must be provided when using the variational objective in training mode."
            )

        batch_size = batch[OBS_IMAGES][0].shape[0] if OBS_IMAGES in batch else batch[OBS_ENV_STATE].shape[0]
        #   one-line if/else: images exist? → first camera tensor (B,3,480,640), .shape[0] = B = 8
        #                     otherwise    → env state (B, env_dim), .shape[0] = B
```

### 8.2 VAE encoder: from (state, true actions) to z (training only)

```python
        if self.config.use_vae and ACTION in batch and self.training:          # all three must hold
            cls_embed = einops.repeat(
                self.vae_encoder_cls_embed.weight,                             # (1, 512): the Embedding's table used directly
                "1 d -> b 1 d", b=batch_size,                                  # copy it for every batch item
            )                                                                  # → (8, 1, 512)
            if self.config.robot_state_feature:
                robot_state_embed = self.vae_encoder_robot_state_input_proj(batch[OBS_STATE])
                #   (8, 14) → Linear → (8, 512)
                robot_state_embed = robot_state_embed.unsqueeze(1)             # add a length-1 sequence dim → (8, 1, 512)
            action_embed = self.vae_encoder_action_input_proj(batch[ACTION])
            #   (8, 100, 14) → Linear on last dim → (8, 100, 512): each true action becomes a token

            if self.config.robot_state_feature:
                vae_encoder_input = [cls_embed, robot_state_embed, action_embed]   # list of 3 tensors
            else:
                vae_encoder_input = [cls_embed, action_embed]
            vae_encoder_input = torch.cat(vae_encoder_input, axis=1)               # join along sequence dim → (8, 1+1+100, 512) = (8, 102, 512)

            pos_embed = self.vae_encoder_pos_enc.clone().detach()                  # the fixed (1, 102, 512) table (copy, no grad)

            cls_joint_is_pad = torch.full(
                (batch_size, 2 if self.config.robot_state_feature else 1),         # shape (8, 2): CLS and state positions
                False,                                                             # fill value: they're never padding
                device=batch[OBS_STATE].device,                                    # create on the same device as the data
            )
            key_padding_mask = torch.cat(
                [cls_joint_is_pad, batch["action_is_pad"]], axis=1                 # (8, 2) ++ (8, 100) → (8, 102)
            )                                                                      # True = attention must IGNORE this position

            cls_token_out = self.vae_encoder(
                vae_encoder_input.permute(1, 0, 2),          # (8, 102, 512) → (102, 8, 512): torch attention wants sequence first
                pos_embed=pos_embed.permute(1, 0, 2),        # (1, 102, 512) → (102, 1, 512): broadcasts over the batch
                key_padding_mask=key_padding_mask,           # (8, 102): this one stays batch-first (torch's convention)
            )[0]
            #   vae_encoder returns (102, 8, 512); [0] = first position along the SEQUENCE dim = the CLS output → (8, 512)
            latent_pdf_params = self.vae_encoder_latent_output_proj(cls_token_out)   # (8, 512) → (8, 64)
            mu = latent_pdf_params[:, : self.config.latent_dim]                     # columns 0..31  → μ      (8, 32)
            log_sigma_x2 = latent_pdf_params[:, self.config.latent_dim :]           # columns 32..63 → log σ² (8, 32)

            latent_sample = mu + log_sigma_x2.div(2).exp() * torch.randn_like(mu)
            #   σ = exp(log σ² / 2); ε = randn_like(mu) ~ N(0,1) with mu's shape; z = μ + σ·ε → (8, 32)
            #   (reparameterisation trick: randomness is in ε, so gradients flow to μ and σ)
        else:                                                                       # inference, or VAE disabled
            mu = log_sigma_x2 = None                                                # chained assignment: both None
            latent_sample = torch.zeros([batch_size, self.config.latent_dim], dtype=torch.float32).to(
                batch[OBS_STATE].device
            )                                                                       # z = 0 → (8, 32)
```

**In JAX (batch-first, so no permutes).**
```python
if c.use_vae and train:                                                        # Python bool → fine under jit
    cls = jnp.broadcast_to(self.vae_cls[None], (B, 1, D))                      # (1,D) → (1,1,D) → (B,1,D)
    state_tok = self.vae_state_proj(state)[:, None, :]                         # (B,D) → (B,1,D)
    action_tok = self.vae_action_proj(batch["action"])                         # (B,S,D)
    vae_in = jnp.concatenate([cls, state_tok, action_tok], axis=1)             # (B,S+2,D)
    vae_pos = jnp.asarray(sinusoid_1d(S + 2, D))[None]                         # (1,S+2,D) constant
    is_pad = jnp.concatenate([jnp.zeros((B, 2), dtype=bool), batch["action_is_pad"]], axis=1)  # (B,S+2)
    mask = (~is_pad)[:, None, None, :]                                         # Flax: True = attend, (B,1,1,S+2)
    vae_out = self.vae_encoder(vae_in, vae_pos, mask, deterministic)           # (B,S+2,D)
    mu, logvar = jnp.split(self.vae_latent_out(vae_out[:, 0]), 2, axis=-1)     # CLS is out[:, 0]; split 64 → 32 + 32
    eps = jax.random.normal(self.make_rng("latent"), mu.shape)                 # explicit randomness
    z = mu + jnp.exp(logvar / 2) * eps
else:
    mu = logvar = None
    z = jnp.zeros((B, c.latent_dim))
```

### 8.3 The non-image encoder tokens

```python
        encoder_in_tokens = [self.encoder_latent_input_proj(latent_sample)]
        #   a list holding one tensor: Linear(z) → (8, 512). (With z = 0 this equals the Linear's bias.)
        encoder_in_pos_embed = list(self.encoder_1d_feature_pos_embed.weight.unsqueeze(1))
        #   .weight: the learned table (2, 512)
        #   .unsqueeze(1) → (2, 1, 512)
        #   list(...) splits along dim 0 → [ (1, 512), (1, 512) ]   (one position vector per token)
        if self.config.robot_state_feature:
            encoder_in_tokens.append(self.encoder_robot_state_input_proj(batch[OBS_STATE]))   # + state token (8, 512)
        if self.config.env_state_feature:
            encoder_in_tokens.append(self.encoder_env_state_input_proj(batch[OBS_ENV_STATE])) # + env token (8, 512)
```

### 8.4 The image tokens

```python
        if self.config.image_features:
            for img in batch[OBS_IMAGES]:                                     # once per camera; img: (8, 3, 480, 640)
                cam_features = self.backbone(img)["feature_map"]              # ResNet18 → dict → take "feature_map" → (8, 512, 15, 20)
                cam_pos_embed = self.encoder_cam_feat_pos_embed(cam_features).to(dtype=cam_features.dtype)
                #   2D sin/cos for a 15×20 grid → (1, 512, 15, 20); .to(dtype=...) matches float precision (e.g. bf16)
                cam_features = self.encoder_img_feat_input_proj(cam_features) # 1×1 conv 512 → 512 → (8, 512, 15, 20)

                cam_features = einops.rearrange(cam_features, "b c h w -> (h w) b c")
                #   flatten the 15×20 grid into 300 tokens, sequence first → (300, 8, 512)
                cam_pos_embed = einops.rearrange(cam_pos_embed, "b c h w -> (h w) b c")
                #   same for positions → (300, 1, 512)

                encoder_in_tokens.extend(list(cam_features))                  # split into 300 × (8, 512) and append them all
                encoder_in_pos_embed.extend(list(cam_pos_embed))              # 300 × (1, 512)
```

### 8.5 Stack → encoder → decoder → action head

```python
        encoder_in_tokens = torch.stack(encoder_in_tokens, axis=0)        # list of 602 × (8, 512) → (602, 8, 512)
        encoder_in_pos_embed = torch.stack(encoder_in_pos_embed, axis=0)  # list of 602 × (1, 512) → (602, 1, 512)

        encoder_out = self.encoder(encoder_in_tokens, pos_embed=encoder_in_pos_embed)
        #   4 layers of self-attention over all 602 tokens (no mask) → "memory" (602, 8, 512)

        decoder_in = torch.zeros(
            (self.config.chunk_size, batch_size, self.config.dim_model),  # (100, 8, 512)
            dtype=encoder_in_pos_embed.dtype,                             # same float type
            device=encoder_in_pos_embed.device,                           # same device
        )                                                                 # decoder starts from zeros; identity comes from decoder_pos_embed
        decoder_out = self.decoder(
            decoder_in,                                                   # (100, 8, 512) zeros
            encoder_out,                                                  # (602, 8, 512) memory to cross-attend to
            encoder_pos_embed=encoder_in_pos_embed,                       # (602, 1, 512) added to cross-attention keys
            decoder_pos_embed=self.decoder_pos_embed.weight.unsqueeze(1), # (100, 512) → (100, 1, 512) added to queries
        )                                                                 # → (100, 8, 512)

        decoder_out = decoder_out.transpose(0, 1)                         # back to batch-first → (8, 100, 512)

        actions = self.action_head(decoder_out)                           # Linear 512 → 14 at every timestep → (8, 100, 14)

        return actions, (mu, log_sigma_x2)                                # tuple of (tensor, tuple)
```

**What's happening in 8.3–8.5.** Building Python lists of hundreds of `(B, D)` tensors and `stack`ing them is
just a roundabout `concatenate` along the sequence. In JAX, concatenate whole blocks directly:

```python
tokens = [self.latent_proj(z)[:, None, :], self.state_proj(state)[:, None, :]]   # two (B,1,D)
pos = [self.pos_1d[None]]                                                         # (1,2,D)
for img in batch["images"]:                                                       # (B,H,W,3)
    feat = self.backbone(img)                                                     # (B,h,w,512)
    _, h, w, _ = feat.shape                                                       # unpack the shape tuple, ignore B and C
    feat = self.img_proj(feat)                                                    # (B,h,w,D)
    tokens.append(feat.reshape(B, h * w, D))                                      # (B,300,D)
    pos.append(jnp.asarray(sinusoid_2d(h, w, D // 2)).reshape(1, h * w, D))       # (1,300,D)
tokens = jnp.concatenate(tokens, axis=1)                                          # (B,602,D)
pos = jnp.concatenate(pos, axis=1)                                                # (1,602,D)
memory = self.encoder(tokens, pos, None, deterministic)                           # (B,602,D)
queries = jnp.zeros((B, c.chunk_size, D))                                         # (B,100,D)
out = self.decoder(queries, memory, self.query_pos[None], pos, deterministic)     # (B,100,D)
actions = self.action_head(out)                                                   # (B,100,14)
```

---

## 9. Transformer blocks

### 9.1 `ACTEncoder`: a stack of layers

```python
class ACTEncoder(nn.Module):
    def __init__(self, config: ACTConfig, is_vae_encoder: bool = False):    # is_vae_encoder defaults to False
        super().__init__()
        self.is_vae_encoder = is_vae_encoder                                 # remember which kind we are
        num_layers = config.n_vae_encoder_layers if self.is_vae_encoder else config.n_encoder_layers   # 4 either way by default
        self.layers = nn.ModuleList([ACTEncoderLayer(config) for _ in range(num_layers)])
        #   list comprehension → 4 separate layers (separate weights); ModuleList registers them
        self.norm = nn.LayerNorm(config.dim_model) if config.pre_norm else nn.Identity()
        #   pre-norm stacks need a final LN; post-norm layers already end with LN → Identity (do nothing)

    def forward(self, x: Tensor, pos_embed: Tensor | None = None, key_padding_mask: Tensor | None = None) -> Tensor:
        for layer in self.layers:                                            # run layers in order
            x = layer(x, pos_embed=pos_embed, key_padding_mask=key_padding_mask)
            #   output of one layer is input to the next; the SAME pos_embed & mask go to every layer
        x = self.norm(x)                                                     # final LN or no-op
        return x                                                             # (Seq, B, D), same shape as input
```

### 9.2 `ACTEncoderLayer`: one transformer encoder layer

```python
class ACTEncoderLayer(nn.Module):
    def __init__(self, config: ACTConfig):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(config.dim_model, config.n_heads, dropout=config.dropout)
        #   512 dims, 8 heads; dropout 0.1 on the attention probabilities; sequence-first (§3.4)

        # Feed-forward (MLP) sub-layer
        self.linear1 = nn.Linear(config.dim_model, config.dim_feedforward)  # 512 → 3200
        self.dropout = nn.Dropout(config.dropout)                           # dropout between the two Linears
        self.linear2 = nn.Linear(config.dim_feedforward, config.dim_model)  # 3200 → 512

        self.norm1 = nn.LayerNorm(config.dim_model)          # LN for the attention sub-layer
        self.norm2 = nn.LayerNorm(config.dim_model)          # LN for the MLP sub-layer
        self.dropout1 = nn.Dropout(config.dropout)           # dropout on attention output
        self.dropout2 = nn.Dropout(config.dropout)           # dropout on MLP output

        self.activation = get_activation_fn(config.feedforward_activation)   # stores the FUNCTION F.relu (§11)
        self.pre_norm = config.pre_norm                      # False by default → post-norm

    def forward(self, x, pos_embed: Tensor | None = None, key_padding_mask: Tensor | None = None) -> Tensor:
        # x: (Seq, B, D)   pos_embed: (Seq, 1, D)   key_padding_mask: (B, Seq) or None
        skip = x                                             # save input for the residual connection
        if self.pre_norm:
            x = self.norm1(x)                                # pre-norm: normalise BEFORE attention
        q = k = x if pos_embed is None else x + pos_embed    # chained assignment: q and k both = x + position
        x = self.self_attn(q, k, value=x, key_padding_mask=key_padding_mask)
        #   attention(query=q, key=k, value=x): positions shape WHO attends to WHOM; values carry content only
        #   returns a tuple (output (Seq,B,D), attention weights (B,Seq,Seq))
        x = x[0]                                             # keep only the output
        x = skip + self.dropout1(x)                          # residual: input + dropout(attention output)
        if self.pre_norm:
            skip = x                                         # pre-norm: residual is the raw sum
            x = self.norm2(x)                                # normalise before MLP
        else:
            x = self.norm1(x)                                # post-norm: normalise AFTER the residual add
            skip = x                                         # residual for the MLP is the normalised value
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        #   read inside-out: linear1 (→3200) → relu → dropout → linear2 (→512)
        x = skip + self.dropout2(x)                          # residual add
        if not self.pre_norm:
            x = self.norm2(x)                                # post-norm: normalise after the residual add
        return x                                             # (Seq, B, D)
```

**As equations (post-norm, the default):**
```
x = LayerNorm1( x + Dropout( Attention(q = x + pos, k = x + pos, v = x) ) )
x = LayerNorm2( x + Dropout( Linear2( Dropout( ReLU( Linear1(x) ) ) ) ) )
```
**Pre-norm:** `x = x + Dropout(Attn(LN1(x)+pos, LN1(x)+pos, LN1(x)))`, then `x = x + Dropout(MLP(LN2(x)))`.

### 9.3 `ACTDecoder`

```python
class ACTDecoder(nn.Module):
    def __init__(self, config: ACTConfig):
        super().__init__()
        self.layers = nn.ModuleList([ACTDecoderLayer(config) for _ in range(config.n_decoder_layers)])   # 1 layer
        self.norm = nn.LayerNorm(config.dim_model)          # final LN, always present

    def forward(self, x, encoder_out, decoder_pos_embed=None, encoder_pos_embed=None) -> Tensor:
        for layer in self.layers:
            x = layer(x, encoder_out, decoder_pos_embed=decoder_pos_embed, encoder_pos_embed=encoder_pos_embed)
            #   each layer: queries x, attends to the SAME encoder memory
        if self.norm is not None:                           # always True here
            x = self.norm(x)
        return x                                            # (100, B, D)
```
(The original ACT repo configured 7 decoder layers, but a bug meant only the first was used. LeRobot's default of 1 matches that.)

### 9.4 `ACTDecoderLayer`: self-attention, cross-attention, MLP

```python
class ACTDecoderLayer(nn.Module):
    def __init__(self, config: ACTConfig):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(config.dim_model, config.n_heads, dropout=config.dropout)       # queries attend to each other
        self.multihead_attn = nn.MultiheadAttention(config.dim_model, config.n_heads, dropout=config.dropout)  # queries attend to encoder memory

        self.linear1 = nn.Linear(config.dim_model, config.dim_feedforward)   # MLP 512 → 3200
        self.dropout = nn.Dropout(config.dropout)
        self.linear2 = nn.Linear(config.dim_feedforward, config.dim_model)   # MLP 3200 → 512

        self.norm1 = nn.LayerNorm(config.dim_model)          # for self-attention
        self.norm2 = nn.LayerNorm(config.dim_model)          # for cross-attention
        self.norm3 = nn.LayerNorm(config.dim_model)          # for MLP
        self.dropout1 = nn.Dropout(config.dropout)
        self.dropout2 = nn.Dropout(config.dropout)
        self.dropout3 = nn.Dropout(config.dropout)

        self.activation = get_activation_fn(config.feedforward_activation)
        self.pre_norm = config.pre_norm

    def maybe_add_pos_embed(self, tensor: Tensor, pos_embed: Tensor | None) -> Tensor:
        return tensor if pos_embed is None else tensor + pos_embed           # helper: add position if given

    def forward(self, x, encoder_out, decoder_pos_embed=None, encoder_pos_embed=None) -> Tensor:
        # x: (100, B, D) queries   encoder_out: (602, B, D)   decoder_pos_embed: (100, 1, D)   encoder_pos_embed: (602, 1, D)

        # --- sub-layer 1: self-attention among the 100 queries ---
        skip = x
        if self.pre_norm:
            x = self.norm1(x)
        q = k = self.maybe_add_pos_embed(x, decoder_pos_embed)               # query position on q and k
        x = self.self_attn(q, k, value=x)[0]                                 # no mask: every timestep sees every other (not causal)
        x = skip + self.dropout1(x)
        if self.pre_norm:
            skip = x
            x = self.norm2(x)
        else:
            x = self.norm1(x)
            skip = x

        # --- sub-layer 2: cross-attention to the encoder memory ---
        x = self.multihead_attn(
            query=self.maybe_add_pos_embed(x, decoder_pos_embed),            # (100, B, D): what each timestep is looking for
            key=self.maybe_add_pos_embed(encoder_out, encoder_pos_embed),    # (602, B, D): memory + where each token is
            value=encoder_out,                                               # (602, B, D): memory content
        )[0]                                                                 # → (100, B, D)
        x = skip + self.dropout2(x)
        if self.pre_norm:
            skip = x
            x = self.norm3(x)
        else:
            x = self.norm2(x)
            skip = x

        # --- sub-layer 3: MLP ---
        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        x = skip + self.dropout3(x)
        if not self.pre_norm:
            x = self.norm3(x)
        return x                                                             # (100, B, D)
```

**Why the decoder needs the query positions.** On the first layer `x = 0`, so all 100 queries are identical
except for `decoder_pos_embed`. That embedding, added to every query, is the only thing that tells timestep 7
apart from timestep 63.

**In JAX.** Flax's attention takes q, k, v as separate inputs, so self- and cross-attention are the same call
with different arguments:
```python
self.self_attn  = nn.MultiHeadDotProductAttention(num_heads=c.n_heads, dropout_rate=c.dropout)
self.cross_attn = nn.MultiHeadDotProductAttention(num_heads=c.n_heads, dropout_rate=c.dropout)
...
qk = x + query_pos
x = self.self_attn(qk, qk, x, deterministic=deterministic)                       # (inputs_q, inputs_k, inputs_v)
...
x = self.cross_attn(x + query_pos, memory + memory_pos, memory, deterministic=deterministic)
```

---

## 10. Positional embeddings

### 10.1 `create_sinusoidal_pos_embedding` (1D, for the VAE encoder)

```python
def create_sinusoidal_pos_embedding(num_positions: int, dimension: int) -> Tensor:   # plain function, not a module
    def get_position_angle_vec(position):                                     # nested helper: angles for ONE position
        return [position / np.power(10000, 2 * (hid_j // 2) / dimension) for hid_j in range(dimension)]
        #   for each of the 512 dims j: angle = pos / 10000^(2·(j//2)/512)
        #   j//2 makes dims (0,1) share a frequency, (2,3) share the next, …

    sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(num_positions)])
    #   one row per position → numpy array (102, 512) of angles
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])                  # even columns: sin (in place)
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])                  # odd columns: cos
    return torch.from_numpy(sinusoid_table).float()                            # numpy → torch, float32 → (102, 512)
```

### 10.2 `ACTSinusoidalPositionEmbedding2d` (for image feature maps)

```python
class ACTSinusoidalPositionEmbedding2d(nn.Module):              # a Module only for convenience; it has no weights
    def __init__(self, dimension: int):
        super().__init__()
        self.dimension = dimension                              # 256 channels per axis (y and x) → 512 total
        self._two_pi = 2 * math.pi                              # positions are scaled into (0, 2π]
        self._eps = 1e-6                                        # tiny number to avoid ÷0 (never actually needed here)
        self._temperature = 10000                               # base of the frequency ladder

    def forward(self, x: Tensor) -> Tensor:                     # x: (B, C, h, w); only its SHAPE matters
        not_mask = torch.ones_like(x[0, :1])                    # x[0, :1]: first batch item, first channel (kept) → (1, h, w); all ones
        y_range = not_mask.cumsum(1, dtype=torch.float32)       # running sum down rows: row r has value r+1 → (1, h, w)
        x_range = not_mask.cumsum(2, dtype=torch.float32)       # running sum across columns: col c has value c+1

        y_range = y_range / (y_range[:, -1:, :] + self._eps) * self._two_pi
        #   y_range[:, -1:, :] = last row = h; divide → (r+1)/h ∈ (0, 1]; × 2π
        x_range = x_range / (x_range[:, :, -1:] + self._eps) * self._two_pi
        #   same with the last column = w

        inverse_frequency = self._temperature ** (
            2 * (torch.arange(self.dimension, dtype=torch.float32, device=x.device) // 2) / self.dimension
        )                                                       # (256,): 10000^(2·(j//2)/256)

        x_range = x_range.unsqueeze(-1) / inverse_frequency     # (1,h,w,1) / (256,) → broadcast → (1, h, w, 256) angles
        y_range = y_range.unsqueeze(-1) / inverse_frequency     # (1, h, w, 256)

        pos_embed_x = torch.stack((x_range[..., 0::2].sin(), x_range[..., 1::2].cos()), dim=-1).flatten(3)
        #   sin of even channels (1,h,w,128) and cos of odd channels (1,h,w,128)
        #   stack on a new last dim → (1,h,w,128,2); flatten(3) merges dims 3+ → (1,h,w,256)
        #   result interleaves: [sin f0, cos f0, sin f1, cos f1, …]
        pos_embed_y = torch.stack((y_range[..., 0::2].sin(), y_range[..., 1::2].cos()), dim=-1).flatten(3)
        pos_embed = torch.cat((pos_embed_y, pos_embed_x), dim=3).permute(0, 3, 1, 2)
        #   join y-channels then x-channels → (1,h,w,512); permute to channels-first → (1, 512, h, w)

        return pos_embed                                        # (1, 512, 15, 20)
```

**In JAX.** It has no weights and depends only on `(h, w)`, so write it as a numpy function and compute it once
(Part C §13.1). The cumsum-of-ones trick becomes `np.arange(1, h + 1)`.

---

## 11. `get_activation_fn`

```python
def get_activation_fn(activation: str) -> Callable:   # returns a FUNCTION (Callable), not a value
    if activation == "relu":
        return F.relu                                  # note: no () → return the function itself, to call later
    if activation == "gelu":
        return F.gelu                                  # exact GELU; in JAX use nn.gelu(x, approximate=False)
    if activation == "glu":
        return F.glu                                   # halves the last dim → would break linear2's input size (unusable)
    raise RuntimeError(f"activation should be relu/gelu/glu, not {activation}.")
```

---

# PART C — WRITING IT YOURSELF IN JAX

## 12. From math to pseudocode to JAX

### 12.1 The ACT math, mapped to code names

| Math (paper) | Code (PyTorch) | Code (JAX, Part C) | Shape |
|---|---|---|---|
| observation `o = (images, joints)` | `batch["observation.images.*"]`, `batch["observation.state"]` | `batch["images"]` (list), `batch["observation.state"]` | `(B,3,480,640)` / `(B,480,640,3)`, `(B,14)` |
| action chunk `a_{t:t+k}` | `batch["action"]` | same | `(B,100,14)` |
| CVAE encoder `q_φ(z ∣ a, joints)` | `self.vae_encoder` + projections | `self.vae_encoder` | |
| `μ, log σ²` | `mu`, `log_sigma_x2` | `mu`, `logvar` | `(B,32)` |
| `z = μ + σ ⊙ ε` | `latent_sample` | `z` | `(B,32)` |
| decoder / policy `π_θ(a ∣ o, z)` | encoder + decoder + action head | same | |
| `ẑ = 0` at test time | `torch.zeros(...)` | `jnp.zeros(...)` | |
| `L = L_reconst + β·D_KL` | `l1_loss + kl_weight * mean_kld` | `l1 + cfg.kl_weight * kld` | scalar, β = 10 |
| `D_KL = −½ Σ (1 + log σ² − μ² − σ²)` | `(-0.5*(1+lv-mu**2-lv.exp())).sum(-1).mean()` | same with `jnp` | scalar |
| temporal ensemble `Σ wᵢ Aᵢ / Σ wᵢ`, `wᵢ = exp(−m·i)` | `ACTTemporalEnsembler` | `ensemble_update` | |

### 12.2 Pseudocode you can write first

Write it like this on paper. Each line is something you know how to express in JAX after Part A.

```
CONSTANTS
    POS_VAE  = sinusoid_1d(S + 2, D)                    # numpy, (S+2, D)
    POS_IMG  = sinusoid_2d(h, w, D/2)                   # numpy, (h, w, D)

PARAMETERS (created by model.init)
    backbone: ResNet18 weights (+ frozen BN stats)
    vae: cls (1,D), state_proj, action_proj, 4 encoder layers, latent_out (D → 2L)
    main: latent_proj (L→D), state_proj (Ds→D), img_proj (512→D), pos_1d (2,D),
          4 encoder layers, 1 decoder layer + LN, query_pos (S,D), action_head (D→A)

FUNCTION encoder_layer(x, pos, mask):                    # x (B, N, D)
    y = MHA(q = x+pos, k = x+pos, v = x, mask)           # nn.MultiHeadDotProductAttention
    x = LN(x + dropout(y))                               # nn.LayerNorm, nn.Dropout
    y = W2 · dropout(relu(W1 · x))                       # nn.Dense, nn.relu
    x = LN(x + dropout(y))
    return x

FUNCTION decoder_layer(x, mem, qpos, mpos):              # x (B, S, D), mem (B, N, D)
    y = MHA(q = x+qpos, k = x+qpos, v = x)               # self-attention
    x = LN(x + dropout(y))
    y = MHA(q = x+qpos, k = mem+mpos, v = mem)           # cross-attention
    x = LN(x + dropout(y))
    y = MLP(x)
    x = LN(x + dropout(y))
    return x

FUNCTION act_forward(params, batch, train, rng):
    B = batch.state.shape[0]
    IF train:                                            # Python if (train is a static bool)
        seq  = concat([cls, state_proj(state), action_proj(actions)], axis=1)    # (B, S+2, D)
        mask = NOT concat([False, False], is_pad)                                # (B, S+2) → (B,1,1,S+2)
        h    = vae_encoder(seq, POS_VAE, mask)
        mu, logvar = split(latent_out(h[:, 0]), 2)                               # CLS token
        z    = mu + exp(logvar/2) * normal(rng_latent)                           # jax.random.normal
    ELSE:
        z = zeros(B, L)
    tokens = [latent_proj(z), state_proj(state)]          # each (B, 1, D)
    pos    = [pos_1d]                                     # (1, 2, D)
    FOR each camera image:
        f = img_proj(backbone(image))                     # (B, h, w, D)
        tokens += f.reshape(B, h*w, D);  pos += POS_IMG.reshape(1, h*w, D)
    tokens, pos = concatenate(tokens, axis=1), concatenate(pos, axis=1)          # (B, N, D)
    mem = encoder(tokens, pos)
    out = decoder(zeros(B, S, D), mem, query_pos, pos)
    return action_head(out), (mu, logvar)

FUNCTION loss(params, batch, rng):
    â, (mu, logvar) = act_forward(params, batch, train=True, rng)
    l1  = masked_mean(|a − â|, mask = NOT is_pad)
    kl  = mean_over_batch( sum_over_latent( −½(1 + logvar − mu² − exp(logvar)) ) )
    return l1 + β·kl

TRAINING LOOP
    params = init(...);  opt_state = adamw.init(params)
    FOR step:
        rng, sub = split(rng)
        loss, grads = value_and_grad(loss)(params, batch, sub)     # jax.value_and_grad
        updates, opt_state = adamw.update(grads, opt_state, params)
        params = apply_updates(params, updates)
    (wrap the body in jax.jit)

INFERENCE
    every n_action_steps env steps: chunk = jit(act_forward)(params, obs, train=False)
    each env step: pop the next action from the chunk
```

The rest of this part turns exactly this pseudocode into running code.

---

## 13. The complete JAX/Flax implementation, commented line by line

This code **was run**: `model.init`, 3 jitted training steps (loss and KL logged), and jitted inference
returning `(B, S, A)` all work. The two positional functions match the PyTorch originals to within float rounding.
Put it all in one file (e.g. `act_jax.py`) in this order.

Install (in its own project, not LeRobot): `uv add jax flax optax` (or `pip install jax flax optax`).

### 13.1 Imports, config, positional embeddings

```python
import dataclasses                   # for a simple immutable config object

import flax.linen as nn              # Flax neural-network library (modules)
import jax                           # core: grad, jit, random, tree utilities
import jax.numpy as jnp              # NumPy-like arrays on GPU/TPU
import numpy as np                   # plain NumPy for constants computed once
import optax                         # optimizers


@dataclasses.dataclass(frozen=True)  # decorator: auto-generates __init__ from the fields below; frozen = immutable (Flax likes that)
class Config:
    state_dim: int = 14              # Ds
    action_dim: int = 14             # A
    n_cameras: int = 2
    chunk_size: int = 100            # S
    dim_model: int = 512             # D
    n_heads: int = 8                 # H
    dim_feedforward: int = 3200      # F
    n_encoder_layers: int = 4
    n_decoder_layers: int = 1
    n_vae_encoder_layers: int = 4
    latent_dim: int = 32             # L
    dropout: float = 0.1
    kl_weight: float = 10.0          # β
    pre_norm: bool = False
    use_vae: bool = True
# usage: cfg = Config()  or  Config(chunk_size=50)  to override a field


def sinusoid_1d(n, d):                                    # same table as create_sinusoidal_pos_embedding
    pos = np.arange(n)[:, None]                           # positions as a column (n, 1)
    j = np.arange(d)[None, :]                             # dim indices as a row (1, d)
    angle = pos / np.power(10000, 2 * (j // 2) / d)       # broadcast → (n, d) angles
    return np.where(j % 2 == 0, np.sin(angle), np.cos(angle)).astype(np.float32)   # sin on even dims, cos on odd


def sinusoid_2d(h, w, dim, temperature=10000, eps=1e-6):  # same as ACTSinusoidalPositionEmbedding2d, channels-last
    y = np.arange(1, h + 1, dtype=np.float32)[:, None].repeat(w, axis=1)   # (h, w): row index 1..h in every column
    x = np.arange(1, w + 1, dtype=np.float32)[None, :].repeat(h, axis=0)   # (h, w): col index 1..w in every row
    y = y / (h + eps) * 2 * np.pi                         # scale to (0, 2π]
    x = x / (w + eps) * 2 * np.pi
    inv_freq = temperature ** (2 * (np.arange(dim) // 2) / dim)   # (dim,) frequency ladder

    def encode(r):                                        # r: (h, w) positions → (h, w, dim)
        a = r[..., None] / inv_freq                       # (h, w, 1) / (dim,) → (h, w, dim)
        return np.stack([np.sin(a[..., 0::2]), np.cos(a[..., 1::2])], axis=-1).reshape(h, w, dim)  # interleave sin/cos

    return np.concatenate([encode(y), encode(x)], axis=-1).astype(np.float32)   # (h, w, 2·dim): y channels first, then x
```

### 13.2 The ResNet18 trunk (replaces torchvision)

```python
class FrozenBN(nn.Module):                     # FrozenBatchNorm2d: y = (x − mean)/√(var+eps)·scale + bias, nothing trained
    @nn.compact                                # define variables inline in __call__
    def __call__(self, x):                     # x: (B, H, W, C)
        c = x.shape[-1]                        # number of channels
        mean = self.variable("frozen", "mean", jnp.zeros, (c,)).value    # self.variable(collection, name, init_fn, *init_args)
        var = self.variable("frozen", "var", jnp.ones, (c,)).value       #   "frozen" ≠ "params" → never passed to the optimizer
        scale = self.variable("frozen", "scale", jnp.ones, (c,)).value   #   (fill these from ImageNet weights when porting)
        bias = self.variable("frozen", "bias", jnp.zeros, (c,)).value
        return (x - mean) * jax.lax.rsqrt(var + 1e-5) * scale + bias     # rsqrt = 1/√ ; broadcasts (c,) over (B,H,W,c)


class BasicBlock(nn.Module):                   # ResNet18's residual block
    features: int                              # output channels
    stride: int = 1                            # 2 = halve height & width

    @nn.compact
    def __call__(self, x):
        residual = x                                                       # skip connection
        y = nn.Conv(self.features, (3, 3), (self.stride, self.stride),     # 3×3 conv (strided if downsampling)
                    padding=((1, 1), (1, 1)), use_bias=False)(x)           # explicit padding to match PyTorch exactly
        y = nn.relu(FrozenBN()(y))                                         # BN then ReLU
        y = nn.Conv(self.features, (3, 3), (1, 1), padding=((1, 1), (1, 1)), use_bias=False)(y)   # second 3×3 conv
        y = FrozenBN()(y)                                                  # BN (ReLU comes after the add)
        if self.stride != 1 or x.shape[-1] != self.features:               # shape changed → project the skip path
            residual = nn.Conv(self.features, (1, 1), (self.stride, self.stride), use_bias=False)(x)
            residual = FrozenBN()(residual)
        return nn.relu(y + residual)                                       # add, then ReLU


class ResNet18Trunk(nn.Module):                # conv1 … layer4, no pooling / classifier
    @nn.compact
    def __call__(self, x):                                                     # (B, 480, 640, 3)
        x = nn.Conv(64, (7, 7), (2, 2), padding=((3, 3), (3, 3)), use_bias=False)(x)   # → (B, 240, 320, 64)
        x = nn.relu(FrozenBN()(x))
        x = nn.max_pool(x, (3, 3), (2, 2), padding=((1, 1), (1, 1)))          # → (B, 120, 160, 64)
        for features, stride in [(64, 1), (128, 2), (256, 2), (512, 2)]:      # layer1 … layer4
            x = BasicBlock(features, stride)(x)                               # first block may downsample
            x = BasicBlock(features, 1)(x)                                    # second block keeps size
        return x                                                              # (B, 15, 20, 512)
```

### 13.3 Encoder layer and encoder stack

```python
class EncoderLayer(nn.Module):
    cfg: Config                                                    # module field: passed as EncoderLayer(cfg)

    def setup(self):                                               # ≈ __init__: declare sub-layers
        c = self.cfg
        self.self_attn = nn.MultiHeadDotProductAttention(num_heads=c.n_heads, dropout_rate=c.dropout)   # batch-first MHA
        self.linear1 = nn.Dense(c.dim_feedforward)                 # D → F
        self.linear2 = nn.Dense(c.dim_model)                       # F → D
        self.norm1 = nn.LayerNorm(epsilon=1e-5)                    # match PyTorch eps
        self.norm2 = nn.LayerNorm(epsilon=1e-5)
        self.dropout = nn.Dropout(c.dropout)                       # no weights, so one object can be reused

    def __call__(self, x, pos, mask, deterministic):               # x (B,N,D), pos (1,N,D), mask (B,1,1,N) or None
        skip = x
        if self.cfg.pre_norm:
            x = self.norm1(x)
        qk = x + pos                                               # position on queries & keys
        x = self.self_attn(qk, qk, x, mask=mask, deterministic=deterministic)   # (inputs_q, inputs_k, inputs_v)
        x = skip + self.dropout(x, deterministic=deterministic)    # residual; deterministic=True → no dropout
        if self.cfg.pre_norm:
            skip = x
            x = self.norm2(x)
        else:
            x = self.norm1(x)
            skip = x
        x = self.linear2(self.dropout(nn.relu(self.linear1(x)), deterministic=deterministic))   # MLP
        x = skip + self.dropout(x, deterministic=deterministic)
        if not self.cfg.pre_norm:
            x = self.norm2(x)
        return x                                                   # (B, N, D)


class Encoder(nn.Module):
    cfg: Config
    num_layers: int                                                # 4 for both encoders by default

    def setup(self):
        self.layers = [EncoderLayer(self.cfg) for _ in range(self.num_layers)]   # plain list → Flax names them layers_0, layers_1, …
        self.final_norm = nn.LayerNorm(epsilon=1e-5) if self.cfg.pre_norm else None

    def __call__(self, x, pos, mask, deterministic):
        for layer in self.layers:
            x = layer(x, pos, mask, deterministic)
        if self.final_norm is not None:
            x = self.final_norm(x)
        return x
```

### 13.4 Decoder layer and decoder stack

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
        # x (B,S,D) queries, memory (B,N,D), query_pos (1,S,D), memory_pos (1,N,D)
        pre = self.cfg.pre_norm
        skip = x
        if pre:
            x = self.norm1(x)
        qk = x + query_pos
        x = self.self_attn(qk, qk, x, deterministic=deterministic)                          # self-attention, no mask
        x = skip + self.dropout(x, deterministic=deterministic)
        if pre:
            skip = x
            x = self.norm2(x)
        else:
            x = self.norm1(x)
            skip = x
        x = self.cross_attn(x + query_pos, memory + memory_pos, memory, deterministic=deterministic)   # cross-attention
        x = skip + self.dropout(x, deterministic=deterministic)
        if pre:
            skip = x
            x = self.norm3(x)
        else:
            x = self.norm2(x)
            skip = x
        x = self.linear2(self.dropout(nn.relu(self.linear1(x)), deterministic=deterministic))  # MLP
        x = skip + self.dropout(x, deterministic=deterministic)
        if not pre:
            x = self.norm3(x)
        return x                                                                            # (B, S, D)


class Decoder(nn.Module):
    cfg: Config

    def setup(self):
        self.layers = [DecoderLayer(self.cfg) for _ in range(self.cfg.n_decoder_layers)]
        self.final_norm = nn.LayerNorm(epsilon=1e-5)              # always present

    def __call__(self, x, memory, query_pos, memory_pos, deterministic):
        for layer in self.layers:
            x = layer(x, memory, query_pos, memory_pos, deterministic)
        return self.final_norm(x)
```

### 13.5 The ACT model

```python
class ACT(nn.Module):
    cfg: Config

    def setup(self):                                             # every weight of ACT is declared here
        c = self.cfg
        D = c.dim_model
        normal1 = nn.initializers.normal(stddev=1.0)             # N(0,1), like torch nn.Embedding
        if c.use_vae:
            self.vae_encoder = Encoder(c, c.n_vae_encoder_layers)
            self.vae_cls = self.param("vae_cls", normal1, (1, D))   # learned [CLS] (1, D)
            self.vae_state_proj = nn.Dense(D)
            self.vae_action_proj = nn.Dense(D)
            self.vae_latent_out = nn.Dense(2 * c.latent_dim)      # → [μ | log σ²]
        self.backbone = ResNet18Trunk()                           # shared by all cameras
        self.encoder = Encoder(c, c.n_encoder_layers)
        self.decoder = Decoder(c)
        self.state_proj = nn.Dense(D)                             # state token
        self.latent_proj = nn.Dense(D)                            # latent token
        self.img_proj = nn.Dense(D)                               # = 1×1 conv on NHWC
        self.pos_1d = self.param("pos_1d", normal1, (2, D))       # learned positions for [latent, state]
        self.query_pos = self.param("query_pos", normal1, (c.chunk_size, D))   # learned decoder queries (S, D)
        self.action_head = nn.Dense(c.action_dim)                 # D → A

    def __call__(self, batch, train):                            # train: Python bool
        c = self.cfg
        D = c.dim_model
        state = batch["observation.state"]                       # (B, Ds)
        B = state.shape[0]
        deterministic = not train                                # dropout on only while training

        # ---- CVAE encoder (training) or z = 0 (inference) ----
        if c.use_vae and train:
            cls = jnp.broadcast_to(self.vae_cls[None], (B, 1, D))                      # (B,1,D)
            state_tok = self.vae_state_proj(state)[:, None, :]                         # (B,1,D)
            action_tok = self.vae_action_proj(batch["action"])                         # (B,S,D)
            vae_in = jnp.concatenate([cls, state_tok, action_tok], axis=1)             # (B,S+2,D)
            vae_pos = jnp.asarray(sinusoid_1d(2 + c.chunk_size, D))[None]              # (1,S+2,D)
            is_pad = jnp.concatenate([jnp.zeros((B, 2), dtype=bool), batch["action_is_pad"]], axis=1)  # (B,S+2)
            mask = (~is_pad)[:, None, None, :]                                         # True = attend, (B,1,1,S+2)
            vae_out = self.vae_encoder(vae_in, vae_pos, mask, deterministic)           # (B,S+2,D)
            latent_params = self.vae_latent_out(vae_out[:, 0])                         # CLS → (B,2L)
            mu, logvar = jnp.split(latent_params, 2, axis=-1)                          # (B,L), (B,L)
            eps = jax.random.normal(self.make_rng("latent"), mu.shape)                 # ε from the "latent" rng stream
            z = mu + jnp.exp(logvar / 2) * eps                                         # reparameterisation
        else:
            mu = logvar = None
            z = jnp.zeros((B, c.latent_dim))

        # ---- build encoder tokens ----
        tokens = [self.latent_proj(z)[:, None, :], self.state_proj(state)[:, None, :]]   # 2 × (B,1,D)
        pos = [self.pos_1d[None]]                                                         # (1,2,D)
        for img in batch["images"]:                                                       # list of (B,H,W,3)
            feat = self.backbone(img)                                                     # (B,h,w,512)
            _, h, w, _ = feat.shape
            feat = self.img_proj(feat)                                                    # (B,h,w,D)
            tokens.append(feat.reshape(B, h * w, D))                                      # (B,h·w,D)
            pos.append(jnp.asarray(sinusoid_2d(h, w, D // 2)).reshape(1, h * w, D))       # (1,h·w,D)
        tokens = jnp.concatenate(tokens, axis=1)                                          # (B,N,D)
        pos = jnp.concatenate(pos, axis=1)                                                # (1,N,D)

        # ---- transformer ----
        memory = self.encoder(tokens, pos, None, deterministic)                           # (B,N,D)
        queries = jnp.zeros((B, c.chunk_size, D))                                         # (B,S,D)
        out = self.decoder(queries, memory, self.query_pos[None], pos, deterministic)     # (B,S,D)
        actions = self.action_head(out)                                                   # (B,S,A)
        return actions, (mu, logvar)
```

### 13.6 Loss

```python
def make_loss_fn(model, cfg):                            # returns a loss function that "remembers" model and cfg (a closure)
    def loss_fn(params, frozen, batch, rng):             # params FIRST: jax.grad differentiates w.r.t. argument 0
        rng_dropout, rng_latent = jax.random.split(rng)  # two independent keys
        actions_hat, (mu, logvar) = model.apply(
            {"params": params, "frozen": frozen},        # reassemble the full variables dict
            batch, train=True,
            rngs={"dropout": rng_dropout, "latent": rng_latent},   # named random streams used inside the model
        )
        abs_err = jnp.abs(batch["action"] - actions_hat)                          # (B,S,A)
        valid = (~batch["action_is_pad"])[..., None].astype(abs_err.dtype)        # (B,S,1) 1.0 = real
        l1 = (abs_err * valid).sum() / jnp.maximum(valid.sum() * abs_err.shape[-1], 1.0)   # masked mean
        kld = (-0.5 * (1 + logvar - mu**2 - jnp.exp(logvar))).sum(-1).mean()      # KL to N(0, I)
        loss = l1 + cfg.kl_weight * kld
        return loss, {"l1_loss": l1, "kld_loss": kld}    # (loss, aux): use has_aux=True
    return loss_fn
```

### 13.7 Init, training step, inference

```python
cfg = Config()
model = ACT(cfg)                                          # description only, no weights yet
rng = jax.random.PRNGKey(0)

# A batch with the right shapes (replace with real data). Images are NHWC and already normalised.
B = 8
batch = {
    "observation.state": jnp.zeros((B, cfg.state_dim)),
    "images": [jnp.zeros((B, 480, 640, 3)) for _ in range(cfg.n_cameras)],   # list, one per camera
    "action": jnp.zeros((B, cfg.chunk_size, cfg.action_dim)),
    "action_is_pad": jnp.zeros((B, cfg.chunk_size), dtype=bool),
}

# init with train=True so the VAE weights get created too (lazy init, §4.3); it needs keys for every rng stream
variables = model.init({"params": rng, "dropout": rng, "latent": rng}, batch, train=True)
params, frozen = variables["params"], variables["frozen"]     # split trainable vs frozen BN stats
print(jax.tree_util.tree_map(lambda x: x.shape, params))       # inspect every weight's shape

tx = optax.adamw(learning_rate=1e-5, weight_decay=1e-4)       # same as LeRobot's ACT preset
opt_state = tx.init(params)
loss_fn = make_loss_fn(model, cfg)


@jax.jit                                                      # compile the whole step
def train_step(params, opt_state, batch, rng):
    (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, frozen, batch, rng)
    updates, opt_state = tx.update(grads, opt_state, params)  # AdamW step
    params = optax.apply_updates(params, updates)             # new params
    return params, opt_state, loss, aux                       # everything returned, nothing modified in place


for step in range(100_000):
    rng, step_rng = jax.random.split(rng)                     # fresh randomness every step
    # batch = next(your_data_iterator)
    params, opt_state, loss, aux = train_step(params, opt_state, batch, step_rng)
    if step % 100 == 0:
        print(step, float(loss), float(aux["l1_loss"]), float(aux["kld_loss"]))   # float() OUTSIDE jit is fine


@jax.jit
def predict_chunk(params, obs):                               # obs: same dict, without "action"/"action_is_pad"
    actions, _ = model.apply({"params": params, "frozen": frozen}, obs, train=False)  # z = 0, no dropout, no rngs needed
    return actions                                            # (B, S, A)
```

---

## 14. Data: getting LeRobot batches into JAX

LeRobot's dataset gives PyTorch tensors. The simplest bridge is to convert each batch to numpy:
```python
import numpy as np
def to_jax_batch(torch_batch, camera_keys):
    b = {k: np.asarray(v) for k, v in torch_batch.items() if hasattr(v, "numpy")}   # torch → numpy
    b["images"] = [b[k].transpose(0, 2, 3, 1) for k in camera_keys]                 # NCHW → NHWC
    return b
```
Remember that LeRobot's **processor pipeline** normalises state, actions and images (mean/std) before the model
sees them, and un-normalises actions afterwards. You must replicate that: compute dataset statistics, normalise
inputs and targets, and un-normalise predicted actions before sending them to the robot.

---

## 15. Debugging tips (the errors you will hit)

| Symptom | Cause | Fix |
|---|---|---|
| `ConcretizationTypeError` / "TracerBoolConversionError" | Python `if` on an array value inside `jit` | use `jnp.where`, or make the flag a Python bool |
| function recompiles every call (slow) | input shapes change between calls | pad to fixed shapes; keep the batch size constant (drop the last partial batch) |
| `print(x)` shows `Traced<ShapedArray(...)>` | printing inside `jit` | `jax.debug.print("x={}", x)`, or print `x.shape` (shapes are known) |
| `ScopeParamNotFoundError: Could not find parameter named "kernel" in scope "/vae_state_proj"` | initialised with `train=False`, so VAE weights were never created | `model.init(..., train=True)` |
| `InvalidRngError: self_attn needs PRNG for "dropout"` | forgot `rngs=` in `apply` | pass `rngs={"dropout": k1, "latent": k2}` when `train=True` |
| shapes off by a transposed dim | NCHW vs NHWC, or sequence-first vs batch-first | print `jax.tree_util.tree_map(jnp.shape, ...)` at each stage |
| attention ignores real tokens | mask polarity inverted | Flax `True` = attend |
| outputs differ slightly from PyTorch | LayerNorm eps, GELU approximation, conv padding | `epsilon=1e-5`, `approximate=False`, explicit padding |

**Shape debugging workflow.** Write the model, then call `model.init` on a tiny config
(`Config(dim_model=64, n_heads=4, dim_feedforward=128, chunk_size=10)`) with small images (e.g. 96×128). It runs in
seconds on a laptop CPU. Use `jax.eval_shape(lambda: model.init(...))` to get every shape without computing anything.

---

## 16. Suggested learning path

1. **Re-read Part A §2** with a Python prompt open (`uv run python`, then `import numpy as np`). Make arrays and try
   every slicing and broadcasting example. Everything transfers to `jnp`.
2. Implement `sinusoid_1d` / `sinusoid_2d` yourself, and check them against the PyTorch versions with `np.allclose`.
3. Write `EncoderLayer` alone. `init` it on `jnp.zeros((2, 10, 64))` and check the output shape.
4. Add `Encoder`, `DecoderLayer`, `Decoder`. Check shapes.
5. Write `ACT` **without** the backbone and VAE first (use env-state input instead of images), then add the VAE, then the ResNet.
6. Write `loss_fn` and `train_step`. Overfit **one** batch: the loss should go toward 0. This is the best test that
   everything is wired correctly.
7. Hook up real data (§14), then inference with the action queue (§5.4).

---

## 17. One-page cheat sheet

| PyTorch | JAX/Flax/Optax |
|---|---|
| `class M(nn.Module): __init__ / forward` | `class M(nn.Module): setup / __call__` |
| `m = M(); y = m(x)` | `v = M().init(key, x); y = M().apply(v, x)` |
| `nn.Linear(in, out)` | `nn.Dense(out)` |
| `nn.Embedding(n, D).weight` | `self.param("w", nn.initializers.normal(1.0), (n, D))` |
| `nn.Conv2d` NCHW | `nn.Conv` NHWC, explicit `padding=((p,p),(p,p))` |
| `nn.LayerNorm(D)` | `nn.LayerNorm(epsilon=1e-5)` |
| `nn.Dropout(p)` + `.train()/.eval()` | `nn.Dropout(p)(x, deterministic=not train)` + `rngs={"dropout": k}` |
| `nn.MultiheadAttention` `(L,B,D)`, mask True=ignore | `nn.MultiHeadDotProductAttention` `(B,L,D)`, mask True=attend `(B,1,1,L)` |
| `register_buffer` | numpy constant |
| `torch.randn_like(x)` | `jax.random.normal(self.make_rng("name"), x.shape)` |
| `torch.cat / stack` | `jnp.concatenate / stack` |
| `x.unsqueeze(1)` | `x[:, None]` |
| `x.permute(1,0,2)` / `x.transpose(0,1)` | `jnp.transpose(x, (1,0,2))` / `jnp.swapaxes(x, 0, 1)` |
| `x[:, -1] = v` | `x = x.at[:, -1].set(v)` |
| `loss.backward(); opt.step(); opt.zero_grad()` | `grads = jax.grad(loss_fn)(params, ...)`; `updates, s = tx.update(grads, s, params)`; `params = optax.apply_updates(params, updates)` |
| `@torch.no_grad()` | nothing needed |
| `torch.optim.AdamW(groups)` | `optax.adamw(...)` / `optax.multi_transform` |
| `.item()` | `float(x)` outside `jit` |
| `model.to("cuda")` | automatic |
