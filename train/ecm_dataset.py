import sys
from pathlib import Path
import av
import numpy as np
import pandas as pd
import torch


class EcmEpisodes(torch.utils.data.Dataset):
    def __init__(
        self,
        root,
        cameras=("first_person_camera_rgb", "left_hand_camera_rgb", "right_hand_camera_rgb"),
        batches=None,
        max_episodes=None,
    ):
        self.root = Path(root)
        self.cameras = tuple(cameras)
        self._cache = {}

        if batches is None:
            candidates = sorted(self.root.glob("*/ChamberServiceTask_*/"))
        else:
            candidates = sorted(
                p for b in batches for p in (self.root / b).glob("ChamberServiceTask_*/")
            )

        self.states, self.actions = [], []
        self.frame_indices, self.episode_indices, self.timestamps = [], [], []
        self.video_paths = []

        for ep_dir in candidates:
            if not ep_dir.is_dir():
                continue
            pq_path = ep_dir / "data" / "chunk-000" / "file-000.parquet"
            vpaths = {
                cam: ep_dir / "videos" / f"observation.images.{cam}" / "chunk-000" / "file-000.mp4"
                for cam in self.cameras
            }
            if not pq_path.is_file() or any(not p.is_file() for p in vpaths.values()):
                continue

            df = pd.read_parquet(
                pq_path,
                columns=["observation.state", "action", "frame_index", "episode_index", "timestamp"],
            )
            if len(df) == 0:
                continue

            self.states.append(np.stack(df["observation.state"].to_numpy()).astype(np.float32))
            self.actions.append(np.stack(df["action"].to_numpy()).astype(np.float32))
            self.frame_indices.append(df["frame_index"].to_numpy(dtype=np.int64))
            self.episode_indices.append(df["episode_index"].to_numpy(dtype=np.int64))
            self.timestamps.append(df["timestamp"].to_numpy(dtype=np.float64))
            self.video_paths.append(vpaths)

            if max_episodes is not None and len(self.states) >= max_episodes:
                break

        self.cum_lens = np.cumsum([len(s) for s in self.states], dtype=np.int64)

    def __len__(self):
        return int(self.cum_lens[-1]) if len(self.cum_lens) else 0

    def _get_container(self, path):
        key = str(path)
        if key not in self._cache:
            if len(self._cache) >= 16:
                oldest = next(iter(self._cache))
                self._cache.pop(oldest).close()
            self._cache[key] = av.open(key)
        return self._cache[key]

    def _decode_frame(self, path, target_ts):
        container = self._get_container(path)
        stream = container.streams.video[0]
        pts = max(0, int(target_ts / float(stream.time_base)))
        container.seek(pts, backward=True, any_frame=False, stream=stream)
        frame = None
        for frame in container.decode(stream):
            if frame.time is None or frame.time >= target_ts - 1e-4:
                break
        arr = frame.to_ndarray(format="rgb24")
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    def __getitem__(self, idx):
        total = len(self)
        if idx < 0:
            idx += total
        if idx < 0 or idx >= total:
            raise IndexError(idx)

        ep = int(np.searchsorted(self.cum_lens, idx, side="right"))
        local_idx = idx - (int(self.cum_lens[ep - 1]) if ep > 0 else 0)
        ts = float(self.timestamps[ep][local_idx])

        sample = {
            "state": torch.from_numpy(self.states[ep][local_idx]),
            "action": torch.from_numpy(self.actions[ep][local_idx]),
            "episode": ep,  # folder ordinal: every folder is its own 1-episode dataset (episode_index is always 0)
            "frame": int(self.frame_indices[ep][local_idx]),
        }
        for cam in self.cameras:
            sample[cam] = self._decode_frame(self.video_paths[ep][cam], ts)
        return sample


def main():
    ds = EcmEpisodes(sys.argv[1], max_episodes=2)
    print(f"len={len(ds)}")
    sample = ds[0]
    for k, v in sample.items():
        if isinstance(v, torch.Tensor):
            print(f"{k}: shape={tuple(v.shape)}, dtype={v.dtype}")
        else:
            print(f"{k}: {v} ({type(v).__name__})")

    cam = "first_person_camera_rgb"
    f0, f1, f500 = ds[0][cam], ds[1][cam], ds[500][cam]
    assert not torch.equal(f0, f1) and not torch.equal(f1, f500) and not torch.equal(f0, f500)
    print("Smoke test passed: frames 0, 1, 500 differ.")


if __name__ == "__main__":
    main()
