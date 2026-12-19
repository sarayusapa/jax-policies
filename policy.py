"""Inference helpers shared by the eval scripts, for ACT and Diffusion Policy runs alike.

    from policy import load_policy
    predict = load_policy("runs/dp_transfer_cube", sampler="ddim", sampler_steps=10)
    history = ObsHistory(predict.n_obs_steps)
    history.push(state, images); chunk = predict(*history.get())    # (B, chunk_length(predict.meta), A) raw actions
"""

import json
from pathlib import Path

import av
import numpy as np


def load_policy(out_dir: str, sampler: str | None = None, sampler_steps: int | None = None):
    """Load a run trained by act.py or diffusion.py (picked from <out_dir>/meta.json). Returns predict(state, images)
    -> (B, chunk_length(predict.meta), A) raw actions, with predict.meta and predict.n_obs_steps set.
    sampler ("ddpm" / "ddim") and sampler_steps override a diffusion run's sampler; ACT ignores them."""
    meta = json.loads((Path(out_dir) / "meta.json").read_text())
    if meta.get("policy") == "diffusion":
        import diffusion

        return diffusion.load_policy(out_dir, sampler=sampler, sampler_steps=sampler_steps)
    import act

    return act.load_policy(out_dir)


def chunk_length(meta: dict) -> int:
    """Length of the action chunk predict() returns (ACT: chunk_size; diffusion: n_action_steps)."""
    c = meta["config"]
    return c["n_action_steps"] if meta.get("policy") == "diffusion" else c["chunk_size"]


class ObsHistory:
    """The last n observations for policies that condition on a history (diffusion: t-1, t). On the first push the
    observation is repeated to fill it, like LeRobot's populate_queues. With n = 1 it passes observations through."""

    def __init__(self, n: int):
        self.n, self.items = n, []

    def push(self, state, images):
        self.items = (self.items or [(state, images)] * self.n)[1:] + [(state, images)]

    def get(self):
        if self.n == 1:
            return self.items[-1]
        state = np.stack([s for s, _ in self.items], axis=1)
        images = [np.stack([ims[c] for _, ims in self.items], axis=1) for c in range(len(self.items[0][1]))]
        return state, images


class TemporalEnsembler:
    """ACT's temporal ensembling for one rollout: average every chunk's prediction for the current step,
    weights w_i = exp(-coeff * i) with i=0 the oldest. update((chunk, A)) -> (A,) action to execute now."""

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


def write_video(path: Path, frames: list, fps: int) -> None:
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=fps)
        stream.height, stream.width = frames[0].shape[:2]
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "20"}
        for frame in frames:
            out.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        out.mux(stream.encode())
