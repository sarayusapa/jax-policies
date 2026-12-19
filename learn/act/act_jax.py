import dataclasses

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax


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
        residual = x
        y = nn.Conv(self.features, (3, 3), (self.stride, self.stride), padding=((1, 1), (1, 1)), use_bias=False)(x)
        y = nn.relu(FrozenBN()(y))
        y = nn.Conv(self.features, (3, 3), (1, 1), padding=((1, 1), (1, 1)), use_bias=False)(y)
        y = FrozenBN()(y)
        if self.stride != 1 or x.shape[-1] != self.features:
            residual = FrozenBN()(nn.Conv(self.features, (1, 1), (self.stride, self.stride), use_bias=False)(x))
        return nn.relu(y + residual)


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


class Decoder(nn.Module):
    cfg: Config

    def setup(self):
        self.layers = [DecoderLayer(self.cfg) for _ in range(self.cfg.n_decoder_layers)]
        self.final_norm = nn.LayerNorm(epsilon=1e-5)

    def __call__(self, x, memory, query_pos, memory_pos, deterministic):
        for layer in self.layers:
            x = layer(x, memory, query_pos, memory_pos, deterministic)
        return self.final_norm(x)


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
