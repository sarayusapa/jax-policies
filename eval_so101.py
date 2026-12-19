"""Evaluate a jax-policies policy in the SO-101 MuJoCo pick-cube sim from github.com/dyordan1/so101-mujoco.

The cube is placed on a reach x azimuth grid around the arm (the same grid as the repo's `mujoco_policy.py --sweep`)
and the policy drives at 30 Hz until the cube lands in the tote or time runs out.

    python eval_so101.py --run-dir runs/so101 --env-repo ../so101-mujoco                 # full grid, 325 rollouts
    python eval_so101.py --run-dir runs/so101 --env-repo ../so101-mujoco --grid small    # 30 rollouts
    mjpython eval_so101.py --run-dir runs/so101 --env-repo ../so101-mujoco --grid small --viewer   # macOS
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

from policy import TemporalEnsembler, load_policy

TOTE_XY = (0.0, -0.384)
RENDER_HW = (480, 640)
GRIDS = {
    "full": dict(reaches=(15.0, 17.5, 20.0, 22.5, 25.0),
                 azims=(-90.0, -75.0, -60.0, -45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0), trials=5),
    "small": dict(reaches=(15.0, 20.0, 25.0), azims=(-60.0, -30.0, 0.0, 30.0, 60.0), trials=2),
}
JITTER_M, YAW_DEG = 0.02, 45.0


def cube_xy(pan_xy, reach_cm, azim_deg):
    az, r = math.radians(azim_deg), reach_cm / 100.0
    return pan_xy[0] - r * math.sin(az), pan_xy[1] - r * math.cos(az)


def rollout(scene, predict, sim_cams, seconds, fps, n_action_steps, ensemble_coeff, chunk_size, viewer=None):
    queue = []
    ensembler = TemporalEnsembler(ensemble_coeff, chunk_size) if ensemble_coeff is not None else None
    t_next = time.time()
    for _ in range(int(seconds * fps)):
        state = np.asarray(scene.pos_state(), np.float32)[None]
        images = [scene.render(cam, RENDER_HW)[None] for cam in sim_cams]
        if ensembler is not None:
            action = ensembler.update(predict(state, images)[0])
        else:
            if not queue:
                queue = list(predict(state, images)[0][:n_action_steps])
            action = queue.pop(0)
        scene.step(action)
        if viewer is not None:
            if not viewer.is_running():
                raise KeyboardInterrupt
            viewer.sync()
            t_next += 1.0 / fps
            time.sleep(max(0.0, t_next - time.time()))
        if scene.landed:
            return True
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--env-repo", required=True, help="path to a clone of github.com/dyordan1/so101-mujoco")
    p.add_argument("--grid", choices=sorted(GRIDS), default="full")
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--n-action-steps", type=int, default=100)
    p.add_argument("--temporal-ensemble", type=float, default=None)
    p.add_argument("--viewer", action="store_true", help="watch in the MuJoCo viewer (macOS: run with mjpython)")
    p.add_argument("--wandb-project", default=None)
    args = p.parse_args()

    env_repo = Path(args.env_repo).expanduser().resolve()
    sys.path.insert(0, str(env_repo))
    import mujoco_env as E  # noqa: E402  (selects the GL backend before mujoco is imported)

    run_dir = Path(args.run_dir)
    predict = load_policy(run_dir)
    meta = predict.meta
    joints = [n.removesuffix(".pos") for n in meta["state_names"]]
    to_sim = {key.split(".")[-1]: sim for _, sim, key in E.CAM_GRID}
    sim_cams = [to_sim[cam.split(".")[-1]] for cam in meta["cameras"]]
    home = json.loads((env_repo / "calib/calibration.json").read_text())["so101_robot"]["home_pose"]
    home_deg = [home[f"{n}.pos"] for n in joints]
    fps = meta.get("fps", 30)

    grid = GRIDS[args.grid]
    rng = random.Random(0)
    yaw = math.radians(YAW_DEG)
    offsets = [(0.0, 0.0, 0.0)] + [
        (rng.uniform(-JITTER_M, JITTER_M), rng.uniform(-JITTER_M, JITTER_M), rng.uniform(-yaw, yaw))
        for _ in range(grid["trials"] - 1)
    ]
    print(f"policy step {meta.get('step')}, cameras {meta['cameras']} -> sim {sim_cams}, grid {args.grid}", flush=True)

    results, t0, stopped = {}, time.time(), False
    for r in grid["reaches"]:
        for a in grid["azims"]:
            hits = 0
            for dx, dy, dyaw in offsets:
                robot = E.build_robot(joints)
                x, y = cube_xy(robot.pan_xy, r, a)
                scene = E.Scene(joints, (x + dx, y + dy), dyaw, TOTE_XY, home_deg, robot=robot, distractors=[])
                run = lambda viewer=None: rollout(  # noqa: E731
                    scene, predict, sim_cams, args.seconds, fps, args.n_action_steps,
                    args.temporal_ensemble, meta["config"]["chunk_size"], viewer)
                try:
                    if args.viewer:
                        import mujoco.viewer

                        with mujoco.viewer.launch_passive(scene.model, scene.data) as viewer:
                            viewer.opt.geomgroup[E.COLLISION_GROUP] = 0
                            hits += run(viewer)
                    else:
                        hits += run()
                except KeyboardInterrupt:
                    stopped = True
                    break
            if stopped:
                break
            results[(r, a)] = hits
            print(f"  reach {r:4.1f} cm  azim {a:+5.0f}: {hits}/{grid['trials']}", flush=True)
        if stopped:
            print("stopped (viewer closed)")
            break
    if not results:
        return

    total = len(results) * grid["trials"]
    success = sum(results.values())
    print(f"\nSUCCESS {success}/{total} = {100 * success / total:.1f}%   ({time.time() - t0:.0f}s)")
    print("reach\\azim " + " ".join(f"{a:+5.0f}" for a in grid["azims"]))
    for r in grid["reaches"]:
        if any((r, a) in results for a in grid["azims"]):
            print(f"  {r:4.1f}cm  " + " ".join(
                (f"{results[(r, a)]}/{grid['trials']}" if (r, a) in results else "-").rjust(5) for a in grid["azims"]))

    tag = f"so101_{args.grid}_" + (f"te{args.temporal_ensemble}" if args.temporal_ensemble is not None
                                   else f"chunk{args.n_action_steps}")
    result = {"step": meta.get("step"), "grid": args.grid, "rollouts": total, "success_rate": success / total,
              "per_cell": {f"{r}cm_{a:+.0f}deg": h for (r, a), h in results.items()}}
    (run_dir / f"eval_{tag}.json").write_text(json.dumps(result, indent=2))
    if args.wandb_project and (run_dir / "wandb_id").exists():
        import wandb

        run = wandb.init(project=args.wandb_project, id=(run_dir / "wandb_id").read_text().strip(),
                         resume="allow", dir=str(run_dir))
        run.summary[f"eval/{tag}/success_rate"] = result["success_rate"]
        run.finish()


if __name__ == "__main__":
    main()
