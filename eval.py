"""Evaluate a trained act-mini policy in the ALOHA MuJoCo sim (gym-aloha).

    MUJOCO_GL=egl python eval.py --run-dir runs/transfer_cube --episodes 50
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
import time
from pathlib import Path

import gym_aloha  # noqa: F401  (registers the envs)
import gymnasium as gym
import numpy as np

from act import load_policy

ENVS = {
    "lerobot/aloha_sim_transfer_cube_human": "gym_aloha/AlohaTransferCube-v0",
    "lerobot/aloha_sim_insertion_human": "gym_aloha/AlohaInsertion-v0",
}


class TemporalEnsembler:
    """ACT's temporal ensembling: average all overlapping chunk predictions, w_i = exp(-coeff * i), i=0 oldest."""

    def __init__(self, coeff: float, chunk_size: int):
        self.w = np.exp(-coeff * np.arange(chunk_size))
        self.W = np.cumsum(self.w)
        self.buf, self.count = None, None

    def update(self, actions: np.ndarray) -> np.ndarray:
        if self.buf is None:
            self.buf, self.count = np.zeros_like(actions), np.zeros(actions.shape[0], int)
        S = actions.shape[0]
        c = self.count[:, None]
        idx = np.minimum(c, S - 1)
        old_sum = np.where(c > 0, self.buf * self.W[np.maximum(c - 1, 0)], 0.0)
        self.buf = (old_sum + actions * self.w[idx]) / self.W[idx]
        self.count = np.minimum(self.count + 1, S)
        action = self.buf[0].copy()
        self.buf = np.roll(self.buf, -1, axis=0)
        self.buf[-1] = 0.0
        self.count = np.roll(self.count, -1)
        self.count[-1] = 0
        return action


def run_episode(env, predict, cameras, seed, n_action_steps, ensemble_coeff, chunk_size):
    obs, _ = env.reset(seed=seed)
    queue, ensembler = [], TemporalEnsembler(ensemble_coeff, chunk_size) if ensemble_coeff is not None else None
    success, max_reward, done = False, 0.0, False
    while not done:
        state = obs["agent_pos"][None]
        images = [obs["pixels"][cam.split(".")[-1]][None] for cam in cameras]
        if ensembler is not None:
            action = ensembler.update(predict(state, images)[0])
        else:
            if not queue:
                queue = list(predict(state, images)[0][:n_action_steps])
            action = queue.pop(0)
        obs, reward, terminated, truncated, info = env.step(action)
        max_reward = max(max_reward, float(reward))
        success = success or bool(info.get("is_success", False))
        done = terminated or truncated
    return success, max_reward


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--n-action-steps", type=int, default=100, help="actions executed per predicted chunk")
    p.add_argument("--temporal-ensemble", type=float, default=None, help="e.g. 0.01: query every step and ensemble")
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--wandb-project", default=None, help="log the result into the training run's wandb run")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    train_args = json.loads((run_dir / "train_args.json").read_text()) if (run_dir / "train_args.json").exists() else {}
    repo_id = train_args.get("repo_id", "lerobot/aloha_sim_transfer_cube_human")
    predict = load_policy(run_dir)
    env = gym.make(ENVS[repo_id], obs_type="pixels_agent_pos", max_episode_steps=args.max_steps)

    successes, rewards, t0 = [], [], time.time()
    for i in range(args.episodes):
        ok, r = run_episode(env, predict, meta["cameras"], args.seed + i, args.n_action_steps,
                            args.temporal_ensemble, meta["config"]["chunk_size"])
        successes.append(ok)
        rewards.append(r)
        print(f"episode {i:>3}  success {int(ok)}  max_reward {r:.0f}  running success {np.mean(successes):.2f}",
              flush=True)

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
