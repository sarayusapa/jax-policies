# PyTorch vs JAX, explained through ACT

Read this side by side with `modeling_act.py` (PyTorch) and `act_jax.py` (JAX). Every example below comes
from one of those two files.

---

## The one idea that explains everything

**PyTorch is object-oriented and stateful. JAX is functional and stateless.**

- In PyTorch, a layer **owns** its weights. The optimizer **modifies** weights in place. Randomness comes
  from a **hidden global** generator. Train/eval mode is a **flag stored** on the module.
- In JAX, **nothing is hidden and nothing is modified.** Weights, optimizer state and random keys are ordinary
  values that you **pass into** functions and **get back out** as new values.

Every difference below follows from this.

---

## 1. The libraries

| Role | PyTorch | JAX world |
|---|---|---|
| Arrays + math | `torch` | `jax.numpy` (`jnp`): the NumPy API, on GPU/TPU, differentiable |
| Gradients, compiling | `torch.autograd`, `torch.compile` | `jax` itself: `jax.grad`, `jax.jit`, `jax.vmap` |
| Layers / modules | `torch.nn` | **Flax** (`flax.linen as nn`) |
| Optimizers | `torch.optim` | **Optax** |
| Pretrained vision models | `torchvision` | none built in, so `act_jax.py` writes ResNet18 by hand |
| Reshaping helper | `einops` | `einops` (works on both) |

---

## 2. Arrays

Almost the same API. The differences:

| | PyTorch | JAX |
|---|---|---|
| create | `torch.zeros((B, S, D))` | `jnp.zeros((B, S, D))` |
| join | `torch.cat(xs, dim=1)` | `jnp.concatenate(xs, axis=1)` |
| add dim | `x.unsqueeze(1)` | `x[:, None]` |
| swap dims | `x.transpose(0, 1)` | `jnp.swapaxes(x, 0, 1)` |
| reorder dims | `x.permute(1, 0, 2)` | `jnp.transpose(x, (1, 0, 2))` |
| keyword | `dim=` | `axis=` |
| **write into** | `x[:, -1] = 0` (modifies x) | `x = x.at[:, -1].set(0)` (new array) |
| in-place math | `x *= w` modifies memory | `x = x * w` (always a new array) |
| device | `x.to("cuda")` everywhere | automatic |
| to Python number | `x.item()` | `float(x)` (not inside `jit`) |

**Immutability** is the big one. In ACT's temporal ensembler:
```python
# PyTorch: modifies the stored tensor
self.ensembled_actions *= self.ensemble_weights_cumsum[...]
self.ensembled_actions = torch.cat([self.ensembled_actions, actions[:, -1:]], dim=1)

# JAX: compute new arrays and return them
buf = (old_sum + actions * w[idx][None]) / W[idx][None]
buf = jnp.roll(buf, -1, axis=1).at[:, -1].set(0.0)
return (buf, count), action
```

---

## 3. Modules: weights inside vs. weights outside

### PyTorch: the module holds its weights
```python
class ACTEncoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.linear1 = nn.Linear(512, 3200)      # weights CREATED here, stored in self.linear1.weight
    def forward(self, x):
        return self.linear1(x)

layer = ACTEncoderLayer(config)                  # weights exist now
y = layer(x)                                     # uses the stored weights
```

### Flax: the module is just a recipe
```python
class EncoderLayer(nn.Module):
    cfg: Config                                  # hyper-parameters are dataclass-style fields
    def setup(self):                             # = __init__ (declares sub-layers, creates nothing yet)
        self.linear1 = nn.Dense(3200)            # input size NOT given; inferred at init
    def __call__(self, x):                       # = forward
        return self.linear1(x)

layer = EncoderLayer(cfg)                        # NO weights exist
variables = layer.init(key, x_example)           # run once on example input → creates weights, returns them
# variables = {"params": {"linear1": {"kernel": (512, 3200), "bias": (3200,)}}}
y = layer.apply(variables, x)                    # forward: you hand the weights in every time
```

| PyTorch | Flax |
|---|---|
| `__init__` | `setup()`, or `@nn.compact` to declare layers inline in `__call__` |
| `forward` | `__call__` |
| `model(x)` | `model.apply(variables, x)` |
| `nn.Parameter(torch.randn(n, D))` | `self.param("name", nn.initializers.normal(1.0), (n, D))` |
| `register_buffer` (constant) | a numpy constant, or `self.variable("collection", ...)` |
| `nn.ModuleList([...])` | a plain Python list in `setup` |
| `model.parameters()` | `variables["params"]` (a nested dict) |
| `model.state_dict()` | `variables` |

**Two ACT examples:**
```python
# learned decoder queries
self.decoder_pos_embed = nn.Embedding(100, 512)                        # torch
self.query_pos = self.param("query_pos", normal1, (100, 512))          # flax

# frozen sinusoid table
self.register_buffer("vae_encoder_pos_enc", table)                     # torch
vae_pos = jnp.asarray(sinusoid_1d(S + 2, D))[None]                     # jax: just a constant
```

**Frozen weights.** PyTorch's `FrozenBatchNorm2d` stores its stats as buffers. In `act_jax.py` they go in
a separate **variable collection** named `"frozen"`:
```python
mean = self.variable("frozen", "mean", jnp.zeros, (c,)).value
```
`init` returns `{"params": ..., "frozen": ...}`. Only `"params"` goes to the optimizer and to `jax.grad`.

**Lazy init gotcha.** Flax creates a sub-module's weights only if `init` actually **runs** it. ACT's VAE
only runs when `train=True`, so `create_train_state` calls `model.init(..., train=True)`.

---

## 4. Layer-by-layer differences that bite

| Layer | PyTorch | Flax | Watch out |
|---|---|---|---|
| Linear | `nn.Linear(in, out)`, weight `(out, in)` | `nn.Dense(out)`, kernel `(in, out)` | transposed when porting weights |
| Conv | `nn.Conv2d`, **NCHW**, weight `(out, in, kh, kw)` | `nn.Conv`, **NHWC**, kernel `(kh, kw, in, out)` | layout; use explicit `padding=((p,p),(p,p))`, not `"SAME"` |
| LayerNorm | eps **1e-5** | eps **1e-6** by default | pass `epsilon=1e-5` |
| Attention | `nn.MultiheadAttention`, **(Seq, B, D)** | `nn.MultiHeadDotProductAttention`, **(B, Seq, D)** | ACT's torch code permutes to seq-first; JAX version stays batch-first |
| Attention mask | `key_padding_mask` `(B, K)`, **True = ignore** | `mask` `(B, 1, 1, K)`, **True = attend** | invert with `~` |
| Attention output | `(out, weights)` tuple, so needs `[0]` | just `out` | |
| Dropout | `nn.Dropout(p)`; on/off via `.train()/.eval()` | `nn.Dropout(p)(x, deterministic=...)` | pass the flag explicitly |
| GELU | exact | tanh-approx by default | `nn.gelu(x, approximate=False)` |
| Default init | Linear: uniform ±1/√fan_in | Dense: LeCun normal, zero bias | only matters for exact matching |

The mask in ACT's VAE encoder:
```python
# torch: True = padding = ignore
key_padding_mask = torch.cat([cls_joint_is_pad, batch["action_is_pad"]], axis=1)        # (B, S+2)

# jax: True = real = attend, shaped for (batch, heads, queries, keys)
not_pad = jnp.concatenate([jnp.ones((B, 2), bool), ~batch["action_is_pad"]], axis=1)   # (B, S+2)
mask = not_pad[:, None, None, :]                                                       # (B, 1, 1, S+2)
```

---

## 5. Train vs. eval mode

| PyTorch | JAX |
|---|---|
| `model.train()` / `model.eval()` set a hidden flag on every module | pass `train: bool` (or `deterministic`) as an argument |
| `self.training` inside `forward` | `train` is just a function argument |

```python
# torch
if self.config.use_vae and ACTION in batch and self.training: ...
# jax
def __call__(self, batch, train): ...
    if c.use_vae and train: ...
```

---

## 6. Randomness

| PyTorch | JAX |
|---|---|
| `torch.manual_seed(0)` once, global state | `key = jax.random.PRNGKey(0)` is a value you carry around |
| `torch.randn_like(mu)` | `jax.random.normal(key, mu.shape)` |
| dropout pulls from the global RNG | dropout needs a key passed via `rngs={"dropout": key}` |
| same code → different numbers each call | same key → **same** numbers, so you must `split` |

```python
key, sub = jax.random.split(key)        # never reuse a key; split off a fresh one each time

# ACT's VAE sample, inside the Flax module:
eps = jax.random.normal(self.make_rng("latent"), mu.shape)    # asks for the "latent" stream

# ...and you supply the streams when calling the model:
model.apply(vars, batch, train=True, rngs={"dropout": rng_dropout, "latent": rng_latent})
```

---

## 7. Gradients

### PyTorch: record, then walk backward
```python
loss, _ = policy.forward(batch)     # every op is recorded into a graph
loss.backward()                     # fills p.grad for every parameter
optimizer.step()                    # reads p.grad, modifies p in place
optimizer.zero_grad()               # clear p.grad (it accumulates otherwise)
```
`@torch.no_grad()` turns the recording off for inference.

### JAX: transform a function into its gradient function
```python
def loss_fn(params, frozen, batch, rng):          # a plain function of the weights
    actions_hat, (mu, logvar) = model.apply({"params": params, "frozen": frozen}, batch, train=True, rngs=...)
    return act_loss(cfg, actions_hat, mu, logvar, batch)    # (loss, metrics)

(loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, frozen, batch, rng)
#   differentiates w.r.t. the FIRST argument (params) only
#   grads has exactly the same nested-dict shape as params
#   has_aux=True: loss_fn returns (loss, extra stuff); only `loss` is differentiated
```
- No graph is recorded, no `.grad` attribute exists, and there's nothing to zero.
- No `no_grad` is needed: gradients only exist where you call `jax.grad`.
- `frozen` is a separate argument, so no gradient is computed for it. That's how freezing works.
- To block gradients through a value: `jax.lax.stop_gradient(x)` (≈ `x.detach()`).

---

## 8. Optimizers

```python
# torch
opt = torch.optim.AdamW(policy.get_optim_params(), lr=1e-5, weight_decay=1e-4)
torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
opt.step()

# optax
tx = optax.chain(optax.clip_by_global_norm(10.0), optax.adamw(1e-5, weight_decay=1e-4))  # clipping is chained in
opt_state = tx.init(params)                                  # Adam moments, as a pytree
updates, opt_state = tx.update(grads, opt_state, params)     # compute the step + new optimizer state
params = optax.apply_updates(params, updates)                # new params
```
**Parameter groups** (PyTorch's `get_optim_params` gives the backbone its own lr) become labels:
```python
label = lambda params: jax.tree_util.tree_map_with_path(
    lambda path, _: "backbone" if "backbone" in jax.tree_util.keystr(path) else "rest", params)
tx = optax.multi_transform({"backbone": optax.adamw(1e-5), "rest": optax.adamw(1e-5)}, label)
# freeze instead: {"backbone": optax.set_to_zero(), ...}
```

---

## 9. Pytrees: JAX's word for "nested containers of arrays"

Any nesting of dicts, lists and tuples with arrays at the bottom is a **pytree**. Params, optimizer state, the
`batch` dict (including its `"images"` list) and `TrainState` are all pytrees. JAX functions accept them anywhere.

```python
jax.tree_util.tree_map(lambda x: x.shape, params)              # print every weight's shape
sum(x.size for x in jax.tree_util.tree_leaves(params))         # count parameters
```
`act_jax.py` registers the `TrainState` dataclass as a pytree so it can be passed through `jax.jit`.

---

## 10. `jax.jit`: compiling, and its rules

```python
@jax.jit
def train_step(state, batch, rng): ...
```
The first call **traces** the function: it runs the Python with placeholder arrays that have shapes but no values,
records the math, and compiles it with XLA. Later calls with the same shapes run the compiled version. That gives
it the speed of `torch.compile`, but it's the standard way to run JAX.

**Rules that follow:**

| Allowed inside jit | Not allowed inside jit |
|---|---|
| Python `if` on Python values (`if train:`, `if c.use_vae:`) | Python `if` on array **values** (`if loss > 0:`), so use `jnp.where` |
| Python loops (unrolled): `for img in batch["images"]` | data-dependent shapes (e.g. boolean-mask indexing `x[mask]`) |
| reading shapes: `_, h, w, _ = feat.shape` | `float(x)`, `x.item()`, `print(x)`; use `jax.debug.print` |
| | mutating Python objects outside the function (side effects run only once, during tracing) |

**Shapes must stay fixed.** A new shape triggers a new compile. Keep batch size and image size constant.

This is why ACT's inference is split in two: the **jitted** `predict_chunk` (pure math) and a **plain-Python**
`ActionQueuePolicy` (holds the queue, a mutable Python list). The temporal ensembler was rewritten with a
fixed-size buffer plus `jnp.roll` so it *can* be jitted. The PyTorch version changes shape between calls, which
`jit` doesn't allow.

---

## 11. Side-by-side training loop

```python
# ---------------- PyTorch ----------------
policy = ACTPolicy(config).to("cuda")
opt = torch.optim.AdamW(policy.get_optim_params(), lr=1e-5, weight_decay=1e-4)
policy.train()
for batch in loader:
    batch = {k: v.to("cuda") for k, v in batch.items()}
    loss, metrics = policy.forward(batch)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
    opt.step()
    opt.zero_grad()

# ---------------- JAX ----------------
model = ACT(cfg)
state = create_train_state(cfg, model, example_batch, jax.random.PRNGKey(0))   # params + frozen + opt_state
train_step = make_train_step(cfg, model)                                       # jitted
rng = jax.random.PRNGKey(1)
for batch in loader:
    rng, step_rng = jax.random.split(rng)
    state, metrics = train_step(state, batch, step_rng)                        # returns a NEW state
```

## 12. Side-by-side inference

```python
# ---------------- PyTorch ----------------
policy.eval(); policy.reset()
with torch.no_grad():
    action = policy.select_action(obs)

# ---------------- JAX ----------------
policy = ActionQueuePolicy(cfg, model, state.params, state.frozen)
policy.reset()
action = policy.select_action(obs)          # no no_grad needed; train=False handles dropout and z = 0
```

---

## 13. Quick reference

| PyTorch | JAX / Flax / Optax |
|---|---|
| `torch.manual_seed(0)` | `key = jax.random.PRNGKey(0)` |
| `model = M(cfg)` | `model = M(cfg); vars = model.init(key, x)` |
| `model(x)` | `model.apply(vars, x)` |
| `model.train()` / `.eval()` | `train=True/False` argument |
| `nn.Linear(i, o)` | `nn.Dense(o)` |
| `nn.Conv2d` (NCHW) | `nn.Conv` (NHWC) |
| `nn.LayerNorm(D)` | `nn.LayerNorm(epsilon=1e-5)` |
| `nn.MultiheadAttention` (seq-first, mask True=ignore) | `nn.MultiHeadDotProductAttention` (batch-first, mask True=attend) |
| `nn.Embedding(n, D).weight` | `self.param(name, init, (n, D))` |
| `register_buffer` | constant / `self.variable(...)` |
| `torch.randn_like(x)` | `jax.random.normal(self.make_rng("name"), x.shape)` |
| `x[i] = v` | `x = x.at[i].set(v)` |
| `loss.backward()` | `jax.grad` / `jax.value_and_grad` |
| `optimizer.step()` | `tx.update` + `optax.apply_updates` |
| `optimizer.zero_grad()` | nothing |
| `torch.no_grad()` | nothing |
| `x.detach()` | `jax.lax.stop_gradient(x)` |
| `torch.compile(f)` | `jax.jit(f)` (standard, not optional) |
| `x.item()` | `float(x)` outside jit |
| `x.to("cuda")` | automatic |

---

## 14. Common errors

| Error | Meaning | Fix |
|---|---|---|
| `ScopeParamNotFoundError: Could not find parameter named "kernel" in scope "/vae_state_proj"` | VAE weights never created | `model.init(..., train=True)` |
| `InvalidRngError: self_attn needs PRNG for "dropout"` | no dropout key given | `apply(..., rngs={"dropout": k, "latent": k2})` |
| `TracerBoolConversionError` / `ConcretizationTypeError` | Python `if` on an array inside jit | `jnp.where`, or make it a Python bool |
| printing shows `Traced<ShapedArray(...)>` | printing inside jit | `jax.debug.print("{}", x)` |
| each call is slow | shapes change → recompiling | keep shapes fixed |
