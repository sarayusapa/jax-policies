"""Open-loop check of an ABC policy on held-out episodes: feed recorded frames + state, compare predicted chunks
with the recorded actions, and measure the jump between consecutive chunks (the source of chunk-boundary jitter).

    python openloop_abc.py --run-dir runs/abc_bottles --abc-dir /mnt/data1/.../abc/data --episodes 10
"""

import argparse
import json
from pathlib import Path

import av
import numpy as np

from policy import load_policy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--abc-dir", required=True)
    p.add_argument("--split", default="val")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--every", type=int, default=15, help="re-plan every N steps (= executed actions per chunk)")
    args = p.parse_args()

    predict = load_policy(args.run_dir)
    meta = predict.meta
    std = np.asarray(meta["stats"]["action_std"], np.float32)
    n_cams = len(meta["cameras"])
    dirs = sorted((Path(args.abc_dir) / args.split).glob("episode_*"))[: args.episodes]

    err_first, err_all, jump, step_delta, grip_err = [], [], [], [], []
    for d in dirs:
        table = np.fromfile(d / "states_actions.bin", np.float64).reshape(-1, 28).astype(np.float32)
        state, action = table[:, :14], table[:, 14:]
        with av.open(str(d / "combined_camera-images-rgb.mp4")) as c:
            frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        T = min(len(frames), len(table))
        prev_tail = None
        for t in range(0, T - args.every, args.every):
            hist = [max(t - k, 0) for k in reversed(range(predict.n_obs_steps))]  # t-1, t for diffusion
            views = [np.stack([np.split(frames[i], n_cams, axis=0)[c] for i in hist]) for c in range(n_cams)]
            if predict.n_obs_steps == 1:
                chunk = predict(state[t][None], [v[-1][None] for v in views])[0]
            else:
                chunk = predict(state[hist][None], [v[None] for v in views])[0]
            gt = action[t: t + len(chunk)]
            k = len(gt)
            err_first.append(np.abs(chunk[: args.every] - gt[: args.every]).mean(0) / std)
            err_all.append(np.abs(chunk[:k] - gt).mean(0) / std)
            grip_err.append(np.abs(chunk[: args.every, [6, 13]] - gt[: args.every, [6, 13]]).mean())
            if prev_tail is not None:
                jump.append(np.abs(chunk[0] - prev_tail) / std)
            prev_tail = chunk[min(args.every, len(chunk) - 1)]  # the action that would have come next
            step_delta.append(np.abs(np.diff(gt[: args.every + 1], axis=0)).mean(0) / std)
        print(f"{d.name}: {T} steps", flush=True)

    r = {
        "episodes": len(dirs),
        "l1_first_executed_(normalized)": float(np.mean(err_first)),
        "l1_full_chunk_(normalized)": float(np.mean(err_all)),
        "gripper_abs_err_first_executed": float(np.mean(grip_err)),
        "chunk_boundary_jump_(normalized)": float(np.mean(jump)),
        "typical_per_step_motion_(normalized)": float(np.mean(step_delta)),
        "per_joint_l1_first_executed": np.round(np.mean(err_first, 0), 3).tolist(),
        "per_joint_boundary_jump": np.round(np.mean(jump, 0), 3).tolist(),
    }
    r["jump_over_step_ratio"] = r["chunk_boundary_jump_(normalized)"] / r["typical_per_step_motion_(normalized)"]
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
