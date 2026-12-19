"""Data loading shared by act.py and diffusion.py.

- Dataset: a LeRobot v3.0 dataset from the Hugging Face Hub (parquet + AV1 video) -> mean/std-normalised
  state/action arrays and a memory-mapped uint8 frame cache.
- AbcDataset: an ABC-130k sim export, streamed (video decoded in worker processes into a shuffle buffer).
"""

import json
import time
from collections import defaultdict
import queue
import threading
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def _column(table: pa.Table, name: str) -> np.ndarray:
    col = table[name].combine_chunks()
    if pa.types.is_list(col.type) or pa.types.is_large_list(col.type) or pa.types.is_fixed_size_list(col.type):
        return np.asarray(col.flatten()).reshape(len(col), -1)
    return np.asarray(col)


def resize_rgb(img: np.ndarray, h: int, w: int) -> np.ndarray:
    """Bilinear resize of an (H, W, 3) uint8 image, same scaler the decoder uses."""
    if img.shape[:2] == (h, w):
        return img
    return av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="rgb24").to_ndarray(
        format="rgb24", width=w, height=h)


def _decode_camera(root: Path, info: dict, cam: str, ep_meta: pa.Table, episode: np.ndarray,
                   frame_index: np.ndarray, out_path: Path, size: tuple[int, int]) -> None:
    fps = info["fps"]
    h, w = size
    meta = {
        int(e): (int(c), int(f), float(t))
        for e, c, f, t in zip(
            _column(ep_meta, "episode_index"),
            _column(ep_meta, f"videos/{cam}/chunk_index"),
            _column(ep_meta, f"videos/{cam}/file_index"),
            _column(ep_meta, f"videos/{cam}/from_timestamp"),
        )
    }
    wanted = defaultdict(dict)
    for row, (e, fi) in enumerate(zip(episode, frame_index)):
        chunk, file, t0 = meta[int(e)]
        wanted[(chunk, file)][round(t0 * fps) + int(fi)] = row

    tmp_path = out_path.with_suffix(".tmp.npy")
    frames = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.uint8, shape=(len(episode), h, w, 3))
    for (chunk, file), rows in wanted.items():
        video = root / info["video_path"].format(video_key=cam, chunk_index=chunk, file_index=file)
        remaining, last = len(rows), max(rows)
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            for frame in container.decode(stream):
                k = round(frame.time * fps)
                if k in rows:
                    frames[rows[k]] = frame.to_ndarray(format="rgb24", width=w, height=h)
                    remaining -= 1
                if remaining == 0 or k >= last:
                    break
        if remaining:
            raise RuntimeError(f"{video}: {remaining} frames not found")
        print(f"  decoded {len(rows)} frames from {video.name}", flush=True)
    frames.flush()
    del frames
    tmp_path.rename(out_path)


def _image_hw(feature: dict) -> tuple[int, int]:
    shape = feature["shape"]
    return (shape[1], shape[2]) if shape[0] == 3 else (shape[0], shape[1])


class Dataset:
    def __init__(self, repo_id: str, cache_dir: str, n_episodes: int | None = None,
                 cameras: list[str] | None = None, image_size: tuple[int, int] | None = None,
                 val_episodes: int = 0):
        cache = Path(cache_dir).expanduser()
        hf = dict(repo_id=repo_id, repo_type="dataset", cache_dir=cache / "hf")
        root = Path(snapshot_download(**hf, allow_patterns=["meta/*", "data/*"]))
        info = json.loads((root / "meta/info.json").read_text())
        self.fps = info["fps"]
        all_cams = [k for k, v in info["features"].items() if v["dtype"] == "video"]
        if cameras:
            self.cameras = [k for k in all_cams if k in cameras or k.split(".")[-1] in cameras]
            if len(self.cameras) != len(cameras):
                raise ValueError(f"cameras {cameras} not all found in {all_cams}")
        else:
            self.cameras = all_cams
        snapshot_download(**hf, allow_patterns=[f"videos/{cam}/*" for cam in self.cameras])
        self.image_size = tuple(image_size) if image_size else _image_hw(info["features"][self.cameras[0]])
        names = info["features"]["observation.state"].get("names")
        self.state_names = list(names.values())[0] if isinstance(names, dict) else names

        table = pa.concat_tables([pq.read_table(p) for p in sorted(root.glob("data/*/*.parquet"))])
        table = table.sort_by("index")
        episode = _column(table, "episode_index")
        keep = np.isin(episode, np.unique(episode)[:n_episodes]) if n_episodes else np.ones(len(episode), bool)
        episode = episode[keep]
        frame_index = _column(table, "frame_index")[keep]
        state = _column(table, "observation.state")[keep].astype(np.float32)
        action = _column(table, "action")[keep].astype(np.float32)

        _, starts, counts = np.unique(episode, return_index=True, return_counts=True)
        self.episode_end = np.repeat(starts + counts, counts)
        self.n_episodes, self.n_frames = len(starts), len(episode)
        # the last `val_episodes` episodes are held out (frames are sorted, so they are a suffix)
        self.n_val_episodes = val_episodes
        self.n_train_frames = int(starts[-val_episodes]) if val_episodes else self.n_frames

        tr = slice(0, self.n_train_frames)
        self.stats = {
            "state_mean": state[tr].mean(0), "state_std": state[tr].std(0),
            "action_mean": action[tr].mean(0), "action_std": action[tr].std(0),
        }
        self.state = (state - self.stats["state_mean"]) / (self.stats["state_std"] + 1e-8)
        self.action = (action - self.stats["action_mean"]) / (self.stats["action_std"] + 1e-8)

        ep_meta = pa.concat_tables([pq.read_table(p) for p in sorted(root.glob("meta/episodes/*/*.parquet"))])
        frames_dir = cache / "frames" / repo_id.replace("/", "__")
        frames_dir.mkdir(parents=True, exist_ok=True)
        self.frames = {}
        for cam in self.cameras:
            h, w = self.image_size
            path = frames_dir / f"{cam}_{self.n_episodes}ep_{h}x{w}.npy"
            legacy = frames_dir / f"{cam}_{self.n_episodes}ep.npy"
            if not path.exists() and legacy.exists() and _image_hw(info["features"][cam]) == (h, w):
                legacy.rename(path)
            if not path.exists():
                print(f"decoding {cam} at {h}x{w} -> {path}", flush=True)
                _decode_camera(root, info, cam, ep_meta, episode, frame_index, path, (h, w))
            self.frames[cam] = np.load(path, mmap_mode="r")

    def sample(self, rng: np.random.Generator, batch_size: int, chunk_size: int) -> dict:
        return self._batch(np.sort(rng.integers(0, self.n_train_frames, batch_size)), chunk_size)

    def val_batches(self, n_batches: int, batch_size: int, chunk_size: int, seed: int = 0) -> list:
        """A fixed set of batches from the held-out episodes, the same every time it is evaluated."""
        if self.n_train_frames == self.n_frames:
            return []
        rng = np.random.default_rng(seed)
        return [self._batch(np.sort(rng.integers(self.n_train_frames, self.n_frames, batch_size)), chunk_size)
                for _ in range(n_batches)]

    def _batch(self, idx: np.ndarray, chunk_size: int) -> dict:
        end = self.episode_end[idx][:, None]
        steps = idx[:, None] + np.arange(chunk_size)
        return {
            "observation.state": self.state[idx],
            "images": [np.asarray(self.frames[cam][idx]) for cam in self.cameras],
            "action": self.action[np.minimum(steps, end - 1)],
            "action_is_pad": steps >= end,
        }


ABC_JOINTS = [*[f"left_joint{j}" for j in range(1, 7)], "left_gripper",
              *[f"right_joint{j}" for j in range(1, 7)], "right_gripper"]


def _abc_decode(job):
    """Worker: decode one ABC episode video, return the views at frame indices `ts` as (k, n_cams, h, w, 3)."""
    path, ts, n_cams, (h, w) = job
    want, out = set(ts.tolist()), {}
    with av.open(str(path)) as c:
        for i, frame in enumerate(c.decode(video=0)):
            if i in want:
                views = np.split(frame.to_ndarray(format="rgb24"), n_cams, axis=0)
                out[i] = np.stack([v if v.shape[:2] == (h, w) else resize_rgb(v, h, w) for v in views])
            if i >= ts.max():
                break
    keep = np.array([t for t in ts if t in out], np.int64)
    return keep, (np.stack([out[t] for t in keep]) if len(keep) else None)


class AbcDataset:
    """ABC-130k sim export (github.com/amazon-far/abc): <dir>/<split>/episode_*/ with states_actions.bin
    (float64 (T, 28): 14 states then 14 commanded actions) and one mp4 of the camera views stacked vertically.
    Frames are not cached: worker processes stream-decode whole episodes into a shuffle buffer."""

    def __init__(self, data_dir: str, n_episodes: int | None = None, image_size: tuple[int, int] | None = None,
                 split: str = "train", stats: dict | None = None):
        self.dirs = sorted((Path(data_dir).expanduser() / split).glob("episode_*"))[:n_episodes]
        if not self.dirs:
            raise FileNotFoundError(f"no episodes under {data_dir}/{split}")
        meta = json.loads((self.dirs[0] / "episode_metadata.json").read_text())
        self.task = meta.get("task_name")
        self.fps = int(meta.get("fps", 30))
        self.cameras = list(meta["cameras"])
        self.image_size = tuple(image_size) if image_size else (meta["image_height"], meta["image_width"])
        self.state_names = ABC_JOINTS

        tables = [np.fromfile(d / "states_actions.bin", np.float64).reshape(-1, 28) for d in self.dirs]
        lengths = np.array([len(t) for t in tables])
        table = np.concatenate(tables).astype(np.float32)
        state, action = table[:, :14], table[:, 14:]
        self.stats = stats or {  # a val split must be normalized with the train split's stats
            "state_mean": state.mean(0), "state_std": np.maximum(state.std(0), 1e-3),
            "action_mean": action.mean(0), "action_std": np.maximum(action.std(0), 1e-3),
        }
        self.state = (state - self.stats["state_mean"]) / (self.stats["state_std"] + 1e-8)
        self.action = (action - self.stats["action_mean"]) / (self.stats["action_std"] + 1e-8)
        self.episode_start = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        self.episode_len = lengths
        self.episode_end = np.repeat(self.episode_start + lengths, lengths)
        self.n_episodes, self.n_frames = len(self.dirs), int(lengths.sum())

    def val_batches(self, n_batches: int, batch_size: int, chunk_size: int, seed: int = 0) -> list:
        """A fixed set of batches: `batch_size` frames from each of `n_batches` random episodes, decoded once."""
        rng = np.random.default_rng(seed)
        h, w = self.image_size
        out = []
        for ep in rng.choice(self.n_episodes, min(n_batches, self.n_episodes), replace=False):
            n = int(self.episode_len[ep])
            ts = np.sort(rng.choice(n, min(batch_size, n), replace=False))
            ts, imgs = _abc_decode((self.dirs[ep] / "combined_camera-images-rgb.mp4", ts, len(self.cameras), (h, w)))
            idx = self.episode_start[ep] + ts
            end = self.episode_end[idx][:, None]
            steps = idx[:, None] + np.arange(chunk_size)
            out.append({
                "observation.state": self.state[idx],
                "images": [imgs[:, c] for c in range(len(self.cameras))],
                "action": self.action[np.minimum(steps, end - 1)],
                "action_is_pad": steps >= end,
            })
        return out

    def batches(self, batch_size: int, chunk_size: int, seed: int, n_workers: int = 8,
                per_episode: int = 48, buffer_size: int = 4096):
        import multiprocessing as mp

        h, w = self.image_size
        n_cams = len(self.cameras)
        images = np.zeros((buffer_size, n_cams, h, w, 3), np.uint8)
        frame_idx = np.zeros(buffer_size, np.int64)
        lock, filled, cursor = threading.Lock(), [0], [0]

        def jobs():
            rng = np.random.default_rng(seed)
            while True:
                ep = int(rng.integers(self.n_episodes))
                n = int(self.episode_len[ep])
                ts = np.sort(rng.choice(n, min(per_episode, n), replace=False))
                yield ep, (self.dirs[ep] / "combined_camera-images-rgb.mp4", ts, n_cams, (h, w))

        def fill():
            pool = mp.get_context("spawn").Pool(n_workers)
            gen, pending = jobs(), queue.Queue()
            for _ in range(n_workers * 2):
                ep, job = next(gen)
                pending.put((ep, pool.apply_async(_abc_decode, (job,))))
            while True:
                ep, res = pending.get()
                ts, imgs = res.get()
                ep_next, job = next(gen)
                pending.put((ep_next, pool.apply_async(_abc_decode, (job,))))
                if imgs is None:
                    continue
                with lock:
                    for t, img in zip(ts, imgs):
                        images[cursor[0]] = img
                        frame_idx[cursor[0]] = self.episode_start[ep] + t
                        cursor[0] = (cursor[0] + 1) % buffer_size
                        filled[0] = min(filled[0] + 1, buffer_size)

        threading.Thread(target=fill, daemon=True).start()
        rng = np.random.default_rng(seed + 1)
        while filled[0] < min(buffer_size, 1024):
            time.sleep(0.5)
        while True:
            with lock:
                slots = rng.integers(0, filled[0], batch_size)
                imgs, idx = images[slots], frame_idx[slots]
            end = self.episode_end[idx][:, None]
            steps = idx[:, None] + np.arange(chunk_size)
            yield {
                "observation.state": self.state[idx],
                "images": [imgs[:, c] for c in range(n_cams)],
                "action": self.action[np.minimum(steps, end - 1)],
                "action_is_pad": steps >= end,
            }
