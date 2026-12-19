"""Evaluate a jax-policies policy trained on an ABC-130k sim task in the matching abc_sim MuJoCo scene
(github.com/amazon-far/abc). Mirrors that repo's eval_policy.py: 168x224 cameras, 236 chunks x 15 actions,
a rollout counts as a success once the task evaluator reports ever_success.

    MUJOCO_GL=egl python eval_abc.py --run-dir runs/abc_bottles --abc-repo ~/sarayu/abc --worlds 20 --video 4
    mjpython eval_abc.py --run-dir runs/abc_bottles --abc-repo ../abc --worlds 3 --viewer      # macOS, live viewer
"""

import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
import time
from pathlib import Path

import numpy as np

from policy import ObsHistory, load_policy, write_video


class StridedEnsembler:
    """ACT temporal ensembling that tolerates querying the policy only every k steps: the action at step t is the
    exp(-coeff * i)-weighted mean (i = 0 for the oldest chunk) of every stored chunk's prediction for t.
    With k = 1 this is exactly ACT's ensembler."""

    def __init__(self, coeff: float):
        self.coeff, self.chunks = coeff, []

    def add(self, t: int, chunk: np.ndarray) -> None:
        self.chunks = [(s, c) for s, c in self.chunks if t - s < len(c)] + [(t, chunk)]

    def action(self, t: int) -> np.ndarray:
        preds = np.stack([c[t - s] for s, c in self.chunks if 0 <= t - s < len(c)])
        w = np.exp(-self.coeff * np.arange(len(preds)))[:, None]
        return (w * preds).sum(0) / w.sum()


def rollout(env, predict, cameras, seed, max_steps, n_action_steps, ensemble_coeff, query_every, record,
            viewer=None, fps=30):
    obs, _ = env.reset(seed=seed, randomize=True)
    if viewer is not None and viewer.get("data") is not env.data:  # randomization can rebuild the model
        import mujoco.viewer

        if viewer.get("handle") is not None:
            viewer["handle"].close()
        viewer.update(data=env.data, handle=mujoco.viewer.launch_passive(env.model, env.data))
    ensembler = StridedEnsembler(ensemble_coeff) if ensemble_coeff is not None else None
    frames, queue, max_reward, ever_success = [], [], 0.0, False
    t_next = time.time()

    def policy_input(o):
        images = [np.ascontiguousarray(np.asarray(o["images"][c]).transpose(1, 2, 0))[None] for c in cameras]
        return np.asarray(o["state"], np.float32)[None], images

    history = ObsHistory(predict.n_obs_steps)
    for step in range(max_steps):
        query = (ensembler is not None and step % query_every == 0) or (ensembler is None and not queue)
        if query or history.n > 1:  # a policy with an observation history needs every step's observation
            if step > 0:
                obs = env.get_obs()
            history.push(*policy_input(obs))
        if query:
            chunk = predict(*history.get())[0]
            if ensembler is not None:
                ensembler.add(step, chunk)
            else:
                queue = list(chunk[:n_action_steps])
        action = ensembler.action(step) if ensembler is not None else queue.pop(0)
        env.step(np.asarray(action, np.float32), render_obs=False)
        if record:
            frames.append(np.concatenate([im[0] for im in policy_input(env.get_obs())[1]], axis=1))
        if viewer is not None:
            if not viewer["handle"].is_running():
                raise KeyboardInterrupt
            viewer["handle"].sync()
            t_next += 1.0 / fps
            time.sleep(max(0.0, t_next - time.time()))
        result = env.evaluate_task()
        info = result.to_info(squeeze=True) if result is not None else {}
        max_reward = max(max_reward, float(info.get("reward", 0.0)))
        if info.get("ever_success"):
            ever_success = True
            break
    return ever_success, max_reward, step + 1, frames


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--abc-repo", required=True, help="path to a clone of github.com/amazon-far/abc (with sim assets)")
    p.add_argument("--worlds", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=236 * 15, help="rollout length at 30 Hz (ABC eval: 236 x 15)")
    p.add_argument("--n-action-steps", type=int, default=15,
                   help="without ensembling: actions executed per chunk (diffusion: at most its n_action_steps, 32)")
    p.add_argument("--temporal-ensemble", type=float, default=None, help="ensembling coeff, e.g. 0.01")
    p.add_argument("--query-every", type=int, default=1,
                   help="with --temporal-ensemble: run the policy every k steps (k=4 is ~real time on a Mac CPU)")
    p.add_argument("--camera-backend", default="mujoco", choices=["mujoco", "mjwarp"])
    p.add_argument("--video", type=int, default=0, help="save MP4s of the first N rollouts to <run-dir>/videos")
    p.add_argument("--viewer", action="store_true", help="watch live in the MuJoCo viewer (macOS: run with mjpython)")
    p.add_argument("--sampler", default=None, choices=["ddpm", "ddim"], help="diffusion policies: override the sampler")
    p.add_argument("--sampler-steps", type=int, default=None, help="diffusion policies: denoising steps, e.g. 10 with ddim")
    p.add_argument("--wandb-project", default=None)
    args = p.parse_args()

    sys.path.insert(0, str(Path(args.abc_repo).expanduser().resolve()))
    import abc_sim  # noqa: E402

    run_dir = Path(args.run_dir)
    predict = load_policy(run_dir, sampler=args.sampler, sampler_steps=args.sampler_steps)
    meta = predict.meta
    h, w = meta["image_size"]
    spec = abc_sim.get_task_spec(meta["task"])
    env = abc_sim.make_env(task=spec.name, prompt=spec.prompt, render_cameras=True,
                           camera_backend=args.camera_backend, camera_height=h, camera_width=w)
    print(f"policy step {meta['step']}, task {spec.name}, cameras {meta['cameras']}", flush=True)

    viewer = {} if args.viewer else None
    successes, rewards, t0 = [], [], time.time()
    for i in range(args.worlds):
        record = i < args.video
        try:
            ok, r, steps, frames = rollout(env, predict, meta["cameras"], args.seed + i, args.max_steps,
                                           args.n_action_steps, args.temporal_ensemble, args.query_every,
                                           record, viewer, meta["fps"])
        except KeyboardInterrupt:
            print("stopped (viewer closed)")
            break
        if record:
            (run_dir / "videos").mkdir(exist_ok=True)
            write_video(run_dir / "videos" / f"abc_world{i:03d}_{'success' if ok else 'fail'}.mp4", frames,
                        meta["fps"])
        successes.append(ok)
        rewards.append(r)
        print(f"world {i:>3}  success {int(ok)}  max_reward {r:.2f}  steps {steps}  "
              f"running success {np.mean(successes):.2f}", flush=True)
    env.close()
    if not successes:
        return

    tag = "abc_" + (f"te{args.temporal_ensemble}_q{args.query_every}" if args.temporal_ensemble is not None
                    else f"chunk{args.n_action_steps}") + (f"_{args.sampler}{args.sampler_steps or ''}" if args.sampler else "")
    result = {"step": meta["step"], "task": spec.name, "worlds": args.worlds,
              "success_rate": float(np.mean(successes)), "avg_max_reward": float(np.mean(rewards)),
              "seconds": round(time.time() - t0, 1)}
    print(json.dumps(result, indent=2))
    (run_dir / f"eval_{tag}.json").write_text(json.dumps(result, indent=2))
    if args.wandb_project and (run_dir / "wandb_id").exists():
        import wandb

        run = wandb.init(project=args.wandb_project, id=(run_dir / "wandb_id").read_text().strip(),
                         resume="allow", dir=str(run_dir))
        run.summary[f"eval/{tag}/success_rate"] = result["success_rate"]
        run.finish()


if __name__ == "__main__":
    main()
