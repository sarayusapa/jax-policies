"""Check diffusion_jax.py against LeRobot's PyTorch Diffusion Policy: copy the torch weights into the Flax model
and compare every stage (layers, vision encoder, U-Net, schedulers, the full sampler, the loss, the optimiser).

    cd ~/misstech/lerobot      # needs LeRobot's environment (torch + lerobot)
    uv run --no-sync --with "diffusers>=0.27" --with jax --with flax --with optax \
        python ~/misstech/jax-policies/learn/diffusion/check_vs_torch.py
"""

import sys
from pathlib import Path
from unittest import mock

import diffusers.schedulers.scheduling_ddpm as ddpm_mod
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import diffusion_jax as dj  # noqa: E402
from lerobot.configs.types import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig  # noqa: E402
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy  # noqa: E402

jax.config.update("jax_default_matmul_precision", "highest")
torch.manual_seed(0)
RESULTS = []


def report(name, a, b, tol):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    err = float(np.abs(a - b).max())
    RESULTS.append(err <= tol)
    print(f"{'ok ' if err <= tol else 'BAD'}  {name:<48} max|diff| {err:.2e}   (scale {np.abs(b).max():.2e})")


def t2n(t):
    return t.detach().cpu().numpy()


# ----------------------------------------------------------------------------- torch -> flax weights


def torch_path_to_flax(key: str):
    """'diffusion.unet.down_modules.0.1.conv1.block.0.weight' -> ('unet', 'down0_res2', 'conv1', 'conv'), 'weight'."""
    parts = key.split(".")[1:]  # drop "diffusion"
    leaf = parts.pop()
    out = []
    if parts[0] == "rgb_encoder":
        out.append(f"rgb_encoders_{parts[1]}" if parts[1].isdigit() else "rgb_encoders_0")
        parts = parts[2:] if parts[1].isdigit() else parts[1:]
        if parts[0] == "backbone":
            out.append("backbone")
            idx = int(parts[1])
            if idx in (0, 1):
                out.append({0: "conv1", 1: "bn1"}[idx])
            else:
                block = f"layer{idx - 3}_{parts[2]}"
                rest = parts[3:]
                name = {"downsample.0": "downsample_conv", "downsample.1": "downsample_bn"}.get(".".join(rest), rest[0])
                out += [block, name]
        else:
            out += parts  # pool.nets / out
    else:
        assert parts[0] == "unet"
        out.append("unet")
        p = parts[1:]
        if p[0] == "diffusion_step_encoder":
            out.append({"1": "step_fc1", "3": "step_fc2"}[p[1]])
            p = []
        elif p[0] in ("down_modules", "up_modules"):
            kind = "down" if p[0] == "down_modules" else "up"
            sub = {"0": "res1", "1": "res2", "2": "downsample" if kind == "down" else "upsample"}[p[2]]
            out.append(f"{kind}{p[1]}_{sub}")
            p = p[3:]
        elif p[0] == "mid_modules":
            out.append(f"mid{p[1]}")
            p = p[2:]
        elif p[0] == "final_conv":
            if p[1] == "0":  # final_conv.0.block.{0,1} -> final_block/{conv,norm}
                out += ["final_block", {"0": "conv", "1": "norm"}[p[3]]]
            else:            # final_conv.1 -> final_conv
                out.append("final_conv")
            p = []
        # inside a residual block: conv1.block.0 -> conv1/conv, cond_encoder.1 -> cond_encoder
        if p:
            if p[0] in ("conv1", "conv2"):
                out += [p[0], {"0": "conv", "1": "norm"}[p[2]]]
            elif p[0] == "cond_encoder":
                out.append("cond_encoder")
            elif p[0] == "residual_conv":
                out.append("residual_conv")
            else:
                raise KeyError(key)
    return tuple(out), leaf


def convert(leaf: str, w: np.ndarray, is_transpose: bool):
    if leaf == "running_mean":
        return "batch_stats", "mean", w
    if leaf == "running_var":
        return "batch_stats", "var", w
    if leaf == "bias":
        return "params", "bias", w
    if w.ndim == 1:
        return "params", "scale", w
    if w.ndim == 2:
        return "params", "kernel", w.T
    if w.ndim == 4:
        return "params", "kernel", w.transpose(2, 3, 1, 0)
    if is_transpose:  # ConvTranspose1d (in, out, k); flax transpose_kernel=True stores (k, out, in) unflipped
        return "params", "kernel", w.transpose(2, 1, 0)
    return "params", "kernel", w.transpose(2, 1, 0)  # Conv1d (out, in, k) -> (k, in, out)


def torch_to_flax(policy: DiffusionPolicy) -> dict:
    variables = {"params": {}, "batch_stats": {}}
    for key, t in policy.state_dict().items():
        if key.endswith("num_batches_tracked") or "pos_grid" in key:
            continue
        path, leaf = torch_path_to_flax(key)
        coll, name, w = convert(leaf, t2n(t), path[-1].endswith("upsample"))
        d = variables[coll]
        for p in path:
            d = d.setdefault(p, {})
        d[name] = jnp.asarray(w)
    return variables


def same_structure(a, b):
    sa = {jax.tree_util.keystr(p): x.shape for p, x in jax.tree_util.tree_leaves_with_path(a)}
    sb = {jax.tree_util.keystr(p): x.shape for p, x in jax.tree_util.tree_leaves_with_path(b)}
    missing, extra = set(sb) - set(sa), set(sa) - set(sb)
    bad_shape = [k for k in set(sa) & set(sb) if sa[k] != sb[k]]
    assert not (missing or extra or bad_shape), (sorted(missing)[:5], sorted(extra)[:5], bad_shape[:5])


# ----------------------------------------------------------------------------- the checks


def check_conv_transpose():
    tc = torch.nn.ConvTranspose1d(6, 5, 4, 2, 1)
    x = torch.randn(2, 6, 7)
    layer = nn.ConvTranspose(5, (4,), (2,), padding=((2, 2),), transpose_kernel=True)
    p = {"params": {"kernel": jnp.asarray(t2n(tc.weight).transpose(2, 1, 0)), "bias": jnp.asarray(t2n(tc.bias))}}
    y = layer.apply(p, jnp.asarray(t2n(x).transpose(0, 2, 1)))
    report("ConvTranspose1d(k4, s2, p1)", np.asarray(y).transpose(0, 2, 1), t2n(tc(x)), 1e-5)


def check_schedulers(tcfg, jcfg):
    from diffusers import DDIMScheduler, DDPMScheduler

    kw = dict(num_train_timesteps=tcfg.num_train_timesteps, beta_start=tcfg.beta_start, beta_end=tcfg.beta_end,
              beta_schedule=tcfg.beta_schedule, clip_sample=True, clip_sample_range=1.0, prediction_type="epsilon")
    ref = DDPMScheduler(**kw)
    report("alphas_cumprod (squaredcos_cap_v2)", dj.make_alphas_cumprod(jcfg), t2n(ref.alphas_cumprod), 1e-6)
    x0, n = torch.randn(4, 16, 2), torch.randn(4, 16, 2)
    t = torch.tensor([0, 17, 63, 99])
    ours = dj.add_noise(dj.make_alphas_cumprod(jcfg), jnp.asarray(t2n(x0)), jnp.asarray(t2n(n)), jnp.asarray(t2n(t)))
    report("add_noise", ours, t2n(ref.add_noise(x0, n, t)), 1e-5)
    for name, sched_cls, n_inf in [("DDPM", DDPMScheduler, 100), ("DDIM", DDIMScheduler, 10)]:
        sched = sched_cls(**kw)
        sched.set_timesteps(n_inf)
        c = jcfg.__class__(**{**jcfg.__dict__, "noise_scheduler_type": name, "num_inference_steps": n_inf})
        ts, ac_t, ac_prev = dj.inference_schedule(c)
        report(f"{name} timesteps ({n_inf} steps)", ts, t2n(sched.timesteps), 0)
        x, out, noise = torch.randn(4, 16, 2), torch.randn(4, 16, 2), torch.randn(4, 16, 2)
        for i in [0, len(ts) // 2, len(ts) - 1]:
            with mock.patch.object(ddpm_mod, "randn_tensor", lambda *a, **k: noise):
                want = sched.step(out, int(ts[i]), x).prev_sample
            got = dj.scheduler_step(c, jnp.asarray(t2n(out)), ts[i], ac_t[i], ac_prev[i], jnp.asarray(t2n(x)),
                                    jnp.asarray(t2n(noise)))
            report(f"{name} step at t={ts[i]}", got, t2n(want), 1e-5)


def randomize(policy):
    """Default init leaves norms at weight 1 / bias 0 and BN stats at 0 / 1, which would hide transposition bugs."""
    with torch.no_grad():
        for m in policy.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.running_mean.uniform_(-0.5, 0.5)
                m.running_var.uniform_(0.5, 1.5)
            if isinstance(m, (torch.nn.BatchNorm2d, torch.nn.GroupNorm)):
                m.weight.uniform_(0.5, 1.5)
                m.bias.uniform_(-0.2, 0.2)


def check_model(group_norm: bool, separate: bool):
    tag = f"[{'GroupNorm' if group_norm else 'BatchNorm'}, {'separate' if separate else 'shared'} encoders]"
    print(f"\n== model {tag}")
    S, B, H, W, n_cams = 2, 3, 96, 96, 2
    feats = {"observation.state": PolicyFeature(FeatureType.STATE, (4,))}
    for i in range(n_cams):
        feats[f"observation.images.cam{i}"] = PolicyFeature(FeatureType.VISUAL, (3, H, W))
    tcfg = DiffusionConfig(input_features=feats, output_features={"action": PolicyFeature(FeatureType.ACTION, (3,))},
                           pretrained_backbone_weights=None, use_group_norm=group_norm,
                           use_separate_rgb_encoder_per_camera=separate, down_dims=(32, 64, 128), horizon=16,
                           n_action_steps=8, crop_shape=(84, 84), crop_is_random=False, device="cpu")
    policy = DiffusionPolicy(tcfg)
    randomize(policy)
    policy.eval()
    jcfg = dj.Config(state_dim=4, action_dim=3, n_cameras=n_cams, horizon=16, n_action_steps=8,
                     down_dims=(32, 64, 128), crop_shape=(84, 84), crop_is_random=False, use_group_norm=group_norm,
                     use_separate_rgb_encoder_per_camera=separate)
    model = dj.DiffusionModel(jcfg)

    state = torch.randn(B, S, 4)
    images = torch.randn(B, S, n_cams, 3, H, W)
    tbatch = {"observation.state": state, "observation.images": images}
    jbatch = {"observation.state": jnp.asarray(t2n(state)),
              "images": [jnp.asarray(t2n(images[:, :, i]).transpose(0, 1, 3, 4, 2)) for i in range(n_cams)]}

    variables = torch_to_flax(policy)
    if group_norm:
        variables.pop("batch_stats")
    init = model.init({"params": jax.random.PRNGKey(0), "crop": jax.random.PRNGKey(0)}, jbatch,
                      jnp.zeros((B, 16, 3)), jnp.zeros((B,), jnp.int32), False)
    same_structure(variables, init)
    print(f"     weights: {sum(x.size for x in jax.tree_util.tree_leaves(variables['params'])):,} params "
          f"(torch {sum(p.numel() for p in policy.parameters()):,})")

    # vision encoder + global conditioning (eval mode: centre crop, BN running stats)
    with torch.no_grad():
        want = policy.diffusion._prepare_global_conditioning(tbatch)
    got = model.apply(variables, jbatch, False, method=dj.DiffusionModel.global_cond)
    report("global_cond (state + RGB encoders, eval)", got, t2n(want), 2e-4)

    # U-Net
    x, t = torch.randn(B, 16, 3), torch.tensor([0, 42, 99])
    with torch.no_grad():
        want_u = policy.diffusion.unet(x, t, global_cond=want)
    got_u = model.apply(variables, jnp.asarray(t2n(x)), jnp.asarray(t2n(t)), jnp.asarray(t2n(want)),
                        method=dj.DiffusionModel.denoise)
    report("U-Net output", got_u, t2n(want_u), 2e-4)

    # full sampler, DDIM (deterministic given the initial noise) and DDPM (also needs every step's noise)
    for sched, n_inf in [("DDIM", 10), ("DDPM", None)]:
        c = dj.Config(**{**jcfg.__dict__, "noise_scheduler_type": sched, "num_inference_steps": n_inf})
        tc = DiffusionConfig(**{**{f.name: getattr(tcfg, f.name) for f in tcfg.__dataclass_fields__.values()
                                   if f.init}, "noise_scheduler_type": sched, "num_inference_steps": n_inf})
        tpol = DiffusionPolicy(tc)
        tpol.load_state_dict(policy.state_dict())
        tpol.eval()
        rng = jax.random.PRNGKey(1)
        _, k_steps = jax.random.split(rng)
        n_steps = n_inf or 100
        step_noise = [torch.from_numpy(np.asarray(jax.random.normal(k, (B, 16, 3))))
                      for k in jax.random.split(k_steps, n_steps)]
        noise = torch.randn(B, 16, 3)
        it = iter(step_noise)
        with torch.no_grad(), mock.patch.object(ddpm_mod, "randn_tensor", lambda *a, **k: next(it)):
            want_a = tpol.diffusion.generate_actions(tbatch, noise=noise)
        got_a = dj.make_sampler(c, model)(variables, jbatch, rng, jnp.asarray(t2n(noise)))
        report(f"generate_actions, {sched} {n_steps} steps", got_a, t2n(want_a), 1e-3)

    # training-mode loss with the same noise and timesteps (BatchNorm uses batch statistics here)
    policy.train()
    action = torch.clamp(torch.randn(B, 16, 3), -1, 1)
    eps, tt = torch.randn(B, 16, 3), torch.tensor([3, 50, 97])
    tb = {**tbatch, "action": action, "action_is_pad": torch.zeros(B, 16, dtype=torch.bool)}
    with mock.patch.object(torch, "randn", lambda *a, **k: eps), \
            mock.patch.object(torch, "randint", lambda *a, **k: tt):
        want_l = policy.diffusion.compute_loss(tb)
    ac = jnp.asarray(dj.make_alphas_cumprod(jcfg))
    jb = {**jbatch, "action": jnp.asarray(t2n(action)), "action_is_pad": jnp.zeros((B, 16), bool)}
    pred, upd = model.apply(variables, jb, dj.add_noise(ac, jb["action"], jnp.asarray(t2n(eps)), jnp.asarray(t2n(tt))),
                            jnp.asarray(t2n(tt)), True, rngs={"crop": jax.random.PRNGKey(0)},
                            mutable=["batch_stats"])
    report("training loss (train mode)", dj.diffusion_loss(jcfg, ac, pred, jnp.asarray(t2n(eps)), jb),
           want_l.item(), 1e-4)
    if not group_norm:
        bn = policy.diffusion.rgb_encoder[0] if separate else policy.diffusion.rgb_encoder
        report("BN running_mean after one train step", upd["batch_stats"]["rgb_encoders_0"]["backbone"]["bn1"]["mean"],
               t2n(bn.backbone[1].running_mean), 1e-4)
        # torch updates running_var with the unbiased batch variance, flax with the biased one
        report("BN running_var (biased vs unbiased, expected)",
               upd["batch_stats"]["rgb_encoders_0"]["backbone"]["bn1"]["var"], t2n(bn.backbone[1].running_var), 1e-4)
        RESULTS.pop()


def check_optimizer():
    print("\n== optimiser")
    from diffusers.optimization import get_scheduler

    cfg = dj.Config(warmup_steps=5)
    total = 30
    w0 = np.random.default_rng(0).normal(size=(8, 4)).astype(np.float32)
    grads = [np.random.default_rng(i + 1).normal(size=(8, 4)).astype(np.float32) * 5 for i in range(total)]

    p = torch.nn.Parameter(torch.from_numpy(w0.copy()))
    opt = torch.optim.Adam([p], lr=cfg.lr, betas=cfg.betas, eps=cfg.adam_eps, weight_decay=cfg.weight_decay)
    sched = get_scheduler("cosine", optimizer=opt, num_warmup_steps=cfg.warmup_steps, num_training_steps=total)
    lrs = []
    for g in grads:
        p.grad = torch.from_numpy(g.copy())
        torch.nn.utils.clip_grad_norm_([p], cfg.grad_clip)
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()

    import optax

    schedule = optax.warmup_cosine_decay_schedule(0.0, cfg.lr, cfg.warmup_steps, total, end_value=0.0)
    report("LR schedule (cosine + warmup)", [schedule(i) for i in range(total)], lrs, 1e-9)
    tx = dj.make_optimizer(cfg, total)
    w = jnp.asarray(w0)
    s = tx.init(w)
    for g in grads:
        u, s = tx.update(jnp.asarray(g), s, w)
        w = optax.apply_updates(w, u)
    report(f"weights after {total} Adam steps (clip + L2 wd)", w, t2n(p), 1e-6)


if __name__ == "__main__":
    check_conv_transpose()
    jcfg = dj.Config()
    check_schedulers(DiffusionConfig(), jcfg)
    for gn, sep in [(False, True), (True, True), (False, False)]:
        check_model(gn, sep)
    check_optimizer()
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} checks passed")
