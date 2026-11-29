import argparse, multiprocessing as mp, time
from pathlib import Path
import av, cv2, numpy as np, pandas as pd

CAMS = [
    ("fp", "first_person_camera_rgb", (128, 96)),
    ("lh", "left_hand_camera_rgb", (64, 64)),
    ("rh", "right_hand_camera_rgb", (64, 64)),
]


def decode_video(path: Path, stride: int, size: tuple[int, int]):
    frames, n = [], 0
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        for f in c.decode(s):
            if n % stride == 0:
                frames.append(cv2.resize(f.to_ndarray(format="rgb24"), size, interpolation=cv2.INTER_AREA))
            n += 1
    return np.asarray(frames, dtype=np.uint8), n


def process_episode(task):
    ep, out_dir, stride = task
    df = pd.read_parquet(ep / "data/chunk-000/file-000.parquet", engine="pyarrow")
    n_rows = len(df)
    idx = np.arange(0, n_rows, stride, dtype=np.int64)
    data = {
        "state": np.stack(df["observation.state"].to_numpy()).astype(np.float32)[idx],
        "action_full": np.stack(df["action"].to_numpy()).astype(np.float32),
        "idx": idx,
    }
    for key, cam, size in CAMS:
        arr, n_frames = decode_video(ep / f"videos/observation.images.{cam}/chunk-000/file-000.mp4", stride, size)
        if n_frames != n_rows:
            print(f"WARNING: skipping {ep.name} ({cam}: {n_frames} frames != {n_rows} rows)")
            return ep.name, 0
        data[key] = arr
    np.savez(out_dir / f"{ep.name}.npz", **data)
    return ep.name, len(idx)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=24)
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    np.random.seed(args.seed)
    t0 = time.perf_counter()
    eps = sorted(d.parents[2] for d in args.root.glob("*/*/data/chunk-000/file-000.parquet"))
    if len(eps) > args.episodes:
        eps = [eps[i] for i in np.linspace(0, len(eps) - 1, args.episodes, dtype=int)]
    args.out.mkdir(parents=True, exist_ok=True)
    total_frames = 0
    tasks = [(ep, args.out, args.stride) for ep in eps]
    with mp.Pool(args.workers) as pool:
        for i, (ep_id, kept) in enumerate(pool.imap_unordered(process_episode, tasks), 1):
            total_frames += kept
            print(f"[{i}/{len(eps)}] {ep_id}: kept {kept} frames")
    print(f"Done: {total_frames} total frames kept in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
