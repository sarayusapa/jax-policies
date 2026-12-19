"""Evaluate a trained policy in the ALOHA MuJoCo sim (gym-aloha).

    MUJOCO_GL=egl python eval.py --run-dir runs/transfer_cube --episodes 50
    mjpython eval.py --run-dir runs/transfer_cube --episodes 5 --viewer      # macOS, live MuJoCo viewer
"""

import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
import time
from pathlib import Path

import gym_aloha  # noqa: F401  (registers the envs)
import gymnasium as gym
import numpy as np

from policy import ObsHistory, TemporalEnsembler, chunk_length, load_policy, write_video

ENVS = {
    "lerobot/aloha_sim_transfer_cube_human": "gym_aloha/AlohaTransferCube-v0",
    "lerobot/aloha_sim_insertion_human": "gym_aloha/AlohaInsertion-v0",
}


def run_episode(env, predict, cameras, seed, n_action_steps, ensemble_coeff, chunk_size, record=False, viewer=None):
    obs, _ = env.reset(seed=seed)
    dt = 1.0 / env.metadata.get("render_fps", 50)
    t_next = time.time()
    frames = [obs["pixels"]["top"]] if record else None
    queue, ensembler = [], TemporalEnsembler(ensemble_coeff, chunk_size) if ensemble_coeff is not None else None
    history = ObsHistory(predict.n_obs_steps)
    success, max_reward, done = False, 0.0, False
    while not done:
        history.push(obs["agent_pos"][None], [obs["pixels"][cam.split(".")[-1]][None] for cam in cameras])
        if ensembler is not None:
            action = ensembler.update(predict(*history.get())[0])
        else:
            if not queue:
                queue = list(predict(*history.get())[0][:n_action_steps])
            action = queue.pop(0)
        obs, reward, terminated, truncated, info = env.step(action)
        if record:
            frames.append(obs["pixels"]["top"])
        if viewer is not None:
            if not viewer.is_running():
                raise KeyboardInterrupt
            viewer.sync()
            t_next += dt
            time.sleep(max(0.0, t_next - time.time()))
        max_reward = max(max_reward, float(reward))
        success = success or bool(info.get("is_success", False))
        done = terminated or truncated
    return success, max_reward, frames


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--n-action-steps", type=int, default=100, help="actions executed per predicted chunk")
    p.add_argument("--temporal-ensemble", type=float, default=None, help="e.g. 0.01: query every step and ensemble")
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--video", type=int, default=0, help="save MP4s of the first N episodes to <run-dir>/videos")
    p.add_argument("--viewer", action="store_true", help="show rollouts live in the MuJoCo viewer (macOS: run with mjpython)")
    p.add_argument("--sampler", default=None, choices=["ddpm", "ddim"], help="diffusion policies: override the sampler")
    p.add_argument("--sampler-steps", type=int, default=None, help="diffusion policies: denoising steps, e.g. 10 with ddim")
    p.add_argument("--wandb-project", default=None, help="log the result into the training run's wandb run")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    train_args = json.loads((run_dir / "train_args.json").read_text()) if (run_dir / "train_args.json").exists() else {}
    repo_id = train_args.get("repo_id", "lerobot/aloha_sim_transfer_cube_human")
    predict = load_policy(run_dir, sampler=args.sampler, sampler_steps=args.sampler_steps)
    env = gym.make(ENVS[repo_id], obs_type="pixels_agent_pos", max_episode_steps=args.max_steps)

    viewer = None
    if args.viewer:
        import mujoco
        import mujoco.viewer

        physics = env.unwrapped._env.physics
        renderer = mujoco.Renderer(physics.model.ptr, 480, 640)

        def render(height=480, width=640, camera_id=-1, **_):  # dm_control's GLFW renderer can't run under mjpython
            renderer.update_scene(physics.data.ptr, camera=camera_id)
            return renderer.render().copy()

        physics.render = render
        viewer = mujoco.viewer.launch_passive(physics.model.ptr, physics.data.ptr)

    successes, rewards, t0 = [], [], time.time()
    for i in range(args.episodes):
        record = i < args.video
        try:
            ok, r, frames = run_episode(env, predict, meta["cameras"], args.seed + i, args.n_action_steps,
                                        args.temporal_ensemble, chunk_length(meta), record, viewer)
        except KeyboardInterrupt:
            print("stopped (viewer closed)")
            break
        if record:
            (run_dir / "videos").mkdir(exist_ok=True)
            write_video(run_dir / "videos" / f"ep{i:03d}_{'success' if ok else 'fail'}.mp4", frames, 50)
        successes.append(ok)
        rewards.append(r)
        print(f"episode {i:>3}  success {int(ok)}  max_reward {r:.0f}  running success {np.mean(successes):.2f}",
              flush=True)

    if not successes:
        return
    result = {
        "step": meta.get("step"),
        "episodes": args.episodes,
        "success_rate": float(np.mean(successes)),
        "avg_max_reward": float(np.mean(rewards)),
        "temporal_ensemble": args.temporal_ensemble,
        "n_action_steps": args.n_action_steps,
        "seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(result, indent=2))
    tag = f"te{args.temporal_ensemble}" if args.temporal_ensemble is not None else f"chunk{args.n_action_steps}"
    if args.sampler:
        tag += f"_{args.sampler}{args.sampler_steps or ''}"
    (run_dir / f"eval_{tag}.json").write_text(json.dumps(result, indent=2))

    if args.wandb_project and (run_dir / "wandb_id").exists():
        import wandb

        run = wandb.init(project=args.wandb_project, id=(run_dir / "wandb_id").read_text().strip(),
                         resume="allow", dir=str(run_dir))
        run.summary[f"eval/{tag}/success_rate"] = result["success_rate"]
        run.summary[f"eval/{tag}/avg_max_reward"] = result["avg_max_reward"]
        run.finish()


if __name__ == "__main__":
    main()
