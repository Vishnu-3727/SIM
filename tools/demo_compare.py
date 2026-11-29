import argparse
import os
import sys
from pathlib import Path

import av
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "train"))
from train_bc import BCPolicy


def iter_video(path: Path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            yield frame.to_ndarray(format="rgb24")


def align_quats(pred: np.ndarray, demo: np.ndarray) -> np.ndarray:
    out = pred.copy()
    for sl in (slice(3, 7), slice(10, 14)):
        dot = (out[:, sl] * demo[:, sl]).sum(axis=1, keepdims=True)
        out[:, sl] = np.where(dot < 0.0, -out[:, sl], out[:, sl])
    return out


def run_pass1(fp_p, lh_p, rh_p, state, model, stats, dev, bs, max_n, deadband):
    s_mean = stats["state_mean"].float().to(dev)
    s_std = stats["state_std"].float().to(dev)
    a_mean = stats["act_mean"].float().to(dev)
    a_std = stats["act_std"].float().to(dev)

    preds, fp_b, lh_b, rh_b, idx_b = [], [], [], [], []
    streams = zip(iter_video(fp_p), iter_video(lh_p), iter_video(rh_p))

    def flush():
        fp_t = torch.from_numpy(np.stack(fp_b)).permute(0, 3, 1, 2).to(dev)
        lh_t = torch.from_numpy(np.stack(lh_b)).permute(0, 3, 1, 2).to(dev)
        rh_t = torch.from_numpy(np.stack(rh_b)).permute(0, 3, 1, 2).to(dev)
        st_t = (torch.from_numpy(state[idx_b]).to(dev) - s_mean) / s_std
        with torch.no_grad():
            p = (model(fp_t, lh_t, rh_t, st_t, aug=False) * a_std + a_mean)[:, 0, :]
        preds.append(p.cpu().numpy())
        fp_b.clear(); lh_b.clear(); rh_b.clear(); idx_b.clear()

    for i, (fp, lh, rh) in enumerate(streams):
        if i >= max_n:
            break
        fp_b.append(cv2.resize(fp, (128, 96), interpolation=cv2.INTER_AREA))
        lh_b.append(cv2.resize(lh, (64, 64), interpolation=cv2.INTER_AREA))
        rh_b.append(cv2.resize(rh, (64, 64), interpolation=cv2.INTER_AREA))
        idx_b.append(i)
        if len(idx_b) == bs:
            flush()
        if (i + 1) % 500 == 0:
            print(f"[pass 1] {i + 1} frames")
    if idx_b:
        flush()

    pred = np.concatenate(preds, axis=0)
    # same clamps as policy/policy_bc.py, so the plot shows what the robot would receive
    for p, q in ((slice(0, 3), slice(3, 7)), (slice(7, 10), slice(10, 14))):
        pred[:, p] = np.clip(pred[:, p], -2.0, 2.0)
        pred[:, q] /= np.maximum(np.linalg.norm(pred[:, q], axis=1, keepdims=True), 1e-3)
    pred[:, 14:16] = np.clip(pred[:, 14:16], -1.0, 1.0)
    wheels = np.clip(pred[:, 16:20], -3.0, 3.0)
    wheels[np.abs(wheels).mean(axis=1) < deadband] = 0.0
    pred[:, 16:20] = wheels
    return pred


def build_plot(demo: np.ndarray, pred: np.ndarray):
    n = len(demo)
    t = np.arange(n, dtype=np.float32) / 30.0
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(6.4, 7.2), dpi=100)
    colors = ("C0", "C1", "C2")
    for ax, base_idx, ylabel in ((axes[0], 0, "L arm xyz"), (axes[1], 7, "R arm xyz")):
        for k in range(3):
            ax.plot(t, demo[:, base_idx + k], color=colors[k], ls="-", lw=1.0)
            ax.plot(t, pred[:, base_idx + k], color=colors[k], ls="--", lw=1.0)
        ax.set_ylabel(ylabel, fontsize=8)
    for k in range(2):
        axes[2].plot(t, demo[:, 14 + k], color=colors[k], ls="-", lw=1.0)
        axes[2].plot(t, pred[:, 14 + k], color=colors[k], ls="--", lw=1.0)
    axes[2].set_ylabel("gripper", fontsize=8)
    axes[3].plot(t, np.abs(demo[:, 16:20]).mean(axis=1), color="C0", ls="-", lw=1.0)
    axes[3].plot(t, np.abs(pred[:, 16:20]).mean(axis=1), color="C0", ls="--", lw=1.0)
    axes[3].set_ylabel("base |w|", fontsize=8)
    axes[3].set_xlabel("time (s)", fontsize=8)

    axes[0].plot([], [], color="k", ls="-", lw=1.2, label="demo")
    axes[0].plot([], [], color="k", ls="--", lw=1.2, label="policy")
    axes[0].legend(loc="upper right", fontsize=7, ncol=2, frameon=True)

    cursors = [ax.axvline(0.0, color="r", lw=1.0) for ax in axes]
    for ax in axes:
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.25)
    title = fig.suptitle("", fontsize=10, y=0.985)
    fig.subplots_adjust(left=0.14, right=0.97, top=0.93, bottom=0.07, hspace=0.14)
    return fig, cursors, title


def main():
    default_ckpt = Path(__file__).resolve().parent.parent / "policy" / "model.pt"
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", required=True, type=Path)
    ap.add_argument("--ckpt", default=default_ckpt, type=Path)
    ap.add_argument("--out", default=None, type=Path)
    ap.add_argument("--max_frames", default=0, type=int)
    ap.add_argument("--deadband", default=float(os.environ.get("ECM27_WHEEL_DEADBAND", "0.08")), type=float)
    ap.add_argument("--bs", default=128, type=int)
    args = ap.parse_args()

    ep = args.episode.expanduser()
    ckpt_p = args.ckpt.expanduser()
    out_p = args.out.expanduser() if args.out else Path(f"./{ep.name}_compare.mp4").expanduser()

    df = pd.read_parquet(ep / "data/chunk-000/file-000.parquet", engine="pyarrow")
    state = np.stack(df["observation.state"].to_numpy()).astype(np.float32)
    action = np.stack(df["action"].to_numpy()).astype(np.float32)

    vdir = ep / "videos"
    fp_p = vdir / "observation.images.first_person_camera_rgb/chunk-000/file-000.mp4"
    lh_p = vdir / "observation.images.left_hand_camera_rgb/chunk-000/file-000.mp4"
    rh_p = vdir / "observation.images.right_hand_camera_rgb/chunk-000/file-000.mp4"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_p, map_location="cpu")
    model = BCPolicy(int(ck["horizon"]))
    model.load_state_dict(ck["state_dict"])
    model.eval().to(dev)

    max_n = min(len(state), args.max_frames) if args.max_frames > 0 else len(state)
    pred = run_pass1(fp_p, lh_p, rh_p, state, model, ck["stats"], dev, args.bs, max_n, args.deadband)
    n = len(pred)
    demo = action[:n]
    pred = align_quats(pred, demo)

    abs_err = np.abs(pred - demo)
    cum_mae = np.cumsum(abs_err.mean(axis=1)) / np.arange(1, n + 1)
    fig, cursors, title = build_plot(demo, pred)

    out_c = av.open(str(out_p), "w")
    vs = out_c.add_stream("libx264", rate=30)
    vs.width, vs.height, vs.pix_fmt = 1280, 720, "yuv420p"

    canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
    for i, (fp, lh, rh) in enumerate(zip(iter_video(fp_p), iter_video(lh_p), iter_video(rh_p))):
        if i >= n:
            break
        t = i / 30.0
        for c in cursors:
            c.set_xdata([t, t])
        title.set_text(f"t={t:5.1f}s  step-0 MAE so far {cum_mae[i]:.3f}")
        fig.canvas.draw()

        canvas[:, :640] = 0
        canvas[:480, :640] = fp if fp.shape[:2] == (480, 640) else cv2.resize(fp, (640, 480))
        canvas[480:720, 80:320] = cv2.resize(lh, (240, 240))
        canvas[480:720, 320:560] = cv2.resize(rh, (240, 240))
        cv2.putText(canvas, "demo cameras (recorded)", (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        canvas[:, 640:] = np.asarray(fig.canvas.buffer_rgba())[..., :3]

        for pkt in vs.encode(av.VideoFrame.from_ndarray(canvas, format="rgb24")):
            out_c.mux(pkt)
        if (i + 1) % 500 == 0:
            print(f"[pass 2] {i + 1}/{n} frames")

    for pkt in vs.encode():
        out_c.mux(pkt)
    out_c.close()
    plt.close(fig)

    print(f"wrote {out_p} ({n} frames)")
    print(f"overall MAE: {abs_err.mean():.4f}")
    print(
        f"group MAE | left_arm(0:7): {abs_err[:, 0:7].mean():.4f}"
        f" | right_arm(7:14): {abs_err[:, 7:14].mean():.4f}"
        f" | gripper(14:16): {abs_err[:, 14:16].mean():.4f}"
        f" | base(16:20): {abs_err[:, 16:20].mean():.4f}"
    )


if __name__ == "__main__":
    main()
