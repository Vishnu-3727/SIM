from collections import deque
import json
import os
import cv2
import grpc
import numpy as np
import torch
from bc_model import BCPolicy
from robofinals.distributed import policy_v1_pb2 as pb
from robofinals.distributed.grpc_policy import PolicyClient
FIELD_SHAPES = {
    "first_person_camera_rgb": (np.uint8, (480, 640, 3)),
    "left_hand_camera_rgb": (np.uint8, (224, 224, 3)),
    "right_hand_camera_rgb": (np.uint8, (224, 224, 3)),
    "actions": (np.dtype("<f4"), (19,)),
    "joint_pos": (np.dtype("<f4"), (77,)),
    "joint_vel": (np.dtype("<f4"), (77,)),
    "eef_pos": (np.dtype("<f4"), (2, 3)),
    "eef_quat": (np.dtype("<f4"), (2, 4)),
    "gripper_pos": (np.dtype("<f4"), (2,)),
}
# Approach-assist chamber target, displacement gains, and time constant measured from the human demos.
TARGET_X = 0.507
TARGET_Y = 0.668
TAU = 1.0
YAW_GAIN = 2.0  # turn command per unit slope error; [-w,+w,-w,+w] turns left ~30 deg/s per unit (sim calibration)
APPR_FWD_GAIN = (-0.066, 3.85)
APPR_SIDE_GAIN = (5.63, 4.75)
def chamber_window(img):
    g = img.mean(axis=2)
    m = g[150:420] < 45
    cols = np.where(m.sum(axis=0) > 15)[0]
    rows = np.where(m.sum(axis=1) > 15)[0]
    if len(cols) < 20 or len(rows) == 0:
        return None
    return float(cols.mean() / 640), float((rows.mean() + 150) / 480)
def chamber_slope(img):
    """Slope (rows per column) of the top edge of the chamber dark front window; 0 = chamber square to the head camera. Sim calibration 2026-12-01: +0.016 per degree of left (CCW) base turn."""
    g = img.mean(axis=2)
    m = g[150:420] < 45
    cols = np.where(m.sum(axis=0) > 15)[0]
    if len(cols) < 40:
        return None
    k = len(cols) // 10
    cols = cols[k:len(cols) - k]
    tops = np.argmax(m[:, cols], axis=0)
    return float(np.polyfit(cols, tops, 1)[0])
def decode(observation):
    return {name: np.frombuffer(getattr(observation, name), dtype=dtype).reshape(shape).copy() for name, (dtype, shape) in FIELD_SHAPES.items()}
def _prep_imgs(observations, key, size):
    arr = np.stack([cv2.resize(o[key], size, interpolation=cv2.INTER_AREA) for o in observations])
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(0, 3, 1, 2)))
class LearnedPolicy:
    def __init__(self):
        torch.set_num_threads(4)
        path = os.environ.get("ECM27_MODEL", "/app/model.pt")
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        self.hist_sec = list(ckpt.get("hist_sec", []))
        self._hist_steps = [round(s / 0.02) for s in self.hist_sec]
        self._buf_len = max(self._hist_steps, default=0) + 1
        self._buf = {}
        self._step = {}
        self._chunks = {}
        grip_bce = ckpt.get("grip_bce", False)
        self.model = BCPolicy(ckpt["horizon"], hist=len(self.hist_sec), grip_bce=grip_bce, pool=ckpt.get("pool", "mean"))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.stats = ckpt["stats"]
        self.state_mean = self.stats["state_mean"].float()
        self.state_std = self.stats["state_std"].float()
        self.wheel_deadband = float(os.environ.get("ECM27_WHEEL_DEADBAND", "0.08"))
        self.te_enabled = os.environ.get("ECM27_TEMPORAL_ENSEMBLE") != "0"
        self.te_m = float(os.environ.get("ECM27_TE_M", "0.01"))
        self.approach_enabled = os.environ.get("ECM27_APPROACH") != "0"
        self.yaw_target = float(os.environ.get("ECM27_YAW_TARGET", "0.0"))
        self.approach_yaw = os.environ.get("ECM27_APPROACH_YAW") != "0"
        self.calib_yaw = float(os.environ.get("ECM27_CALIB_YAW", "0"))
        self.calib_t0 = float(os.environ.get("ECM27_CALIB_T0", "0"))  # seconds before the calibration schedule starts (lets the approach assist park first)
        self._calib_step = {}
        self._appr_active = {}
        self._appr_steps = {}
        self._appr_ok = {}
        self._log_path = os.environ.get("ECM27_LOG_OBS")
        self._log_file = open(self._log_path, "a", buffering=1) if self._log_path else None
        self._log_step = {}
        print(f"Loaded {path} (horizon={ckpt['horizon']}, hist_sec={self.hist_sec}, grip_bce={grip_bce}, threads={torch.get_num_threads()}, wheel_deadband={self.wheel_deadband}, temporal_ensemble={self.te_enabled}, te_m={self.te_m}, approach={self.approach_enabled}, approach_yaw={self.approach_yaw}, yaw_target={self.yaw_target}, calib_yaw={self.calib_yaw})", flush=True)
    def reset(self, env_index):
        self._buf.pop(env_index, None)
        self._step.pop(env_index, None)
        self._chunks.pop(env_index, None)
        self._calib_step.pop(env_index, None)
        self._appr_active.pop(env_index, None)
        self._appr_steps.pop(env_index, None)
        self._appr_ok.pop(env_index, None)
        self._log_step.pop(env_index, None)
        if self._log_file is not None:
            self._log_file.write(json.dumps({"env": env_index, "event": "reset"}, separators=(",", ":")) + "\n")
    def act(self, observations):
        if not observations:
            return np.zeros((0, 20), dtype=np.float32)
        fp_frames = [cv2.resize(o["first_person_camera_rgb"], (128, 96), interpolation=cv2.INTER_AREA) for o in observations]
        fp = torch.from_numpy(np.ascontiguousarray(np.stack(fp_frames).transpose(0, 3, 1, 2)))
        for i, frame in enumerate(fp_frames):
            buf = self._buf.get(i)
            if buf is None:
                buf = deque(maxlen=self._buf_len)
                self._buf[i] = buf
            buf.append(frame)
        if self._hist_steps:
            hist_arr = np.stack([
                np.stack([self._buf[i][-1 - steps] if len(self._buf[i]) > steps else self._buf[i][0] for steps in self._hist_steps])
                for i in range(len(fp_frames))
            ])
            fp_hist = torch.from_numpy(np.ascontiguousarray(hist_arr.transpose(0, 1, 4, 2, 3)))
        else:
            fp_hist = None
        lh = _prep_imgs(observations, "left_hand_camera_rgb", (64, 64))
        rh = _prep_imgs(observations, "right_hand_camera_rgb", (64, 64))
        joint_pos = torch.from_numpy(np.stack([o["joint_pos"] for o in observations])).float()
        state = (joint_pos - self.state_mean) / self.state_std
        with torch.inference_mode():
            pred = self.model(fp, lh, rh, state, aug=False, fp_hist=fp_hist)
            chunks = self.model.decode(pred, self.stats).numpy().astype(np.float32, copy=False)
        if self.te_enabled:
            H = chunks.shape[1]
            act = np.empty((len(observations), chunks.shape[2]), dtype=np.float32)
            for i, chunk_i in enumerate(chunks):
                k = self._step.get(i, 0)
                q = self._chunks.setdefault(i, deque())
                q.append((k, chunk_i))
                while q and int(round((k - q[0][0]) * 0.02 * 30)) >= H:
                    q.popleft()
                vals = np.stack([c[int(round((k - k0) * 0.02 * 30))] for k0, c in q])
                w = np.exp(-self.te_m * np.arange(len(q), dtype=np.float32))[:, None]
                act[i] = (vals * w).sum(axis=0) / w.sum()
                self._step[i] = k + 1
        else:
            act = chunks[:, 0, :].copy()
        act = np.nan_to_num(act, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
        # Arm targets limited to the box all 373 demos stayed in (min/max of action_full, +-5 cm): run 4 fell after a burst
        # sent both arms to x=-0.3 (behind the robot), which no demo ever did.
        act[:, 0:3] = np.clip(act[:, 0:3], [-0.22, -0.18, -0.20], [1.10, 0.82, 2.15])
        act[:, 7:10] = np.clip(act[:, 7:10], [-0.10, -0.82, 0.71], [1.28, 0.48, 1.88])
        for s in (slice(3, 7), slice(10, 14)):
            q = act[:, s]
            norm = np.linalg.norm(q, axis=1, keepdims=True)
            bad = norm[:, 0] < 1e-3
            q[~bad] = q[~bad] / norm[~bad]
            q[bad] = [0.0, 0.0, 0.0, 1.0]
        act[:, 14:16] = np.clip(act[:, 14:16], -1.0, 1.0)
        act[:, 16:20] = np.clip(act[:, 16:20], -3.0, 3.0)
        # Legacy wheel commands bypass the simulator's smoothing; tiny predicted values would make the base creep while it should be still.
        # ponytail: one global threshold chosen on held-out demos (0.08 cut still-frame creep 74%, moving MAE +0.7%); tune via ECM27_WHEEL_DEADBAND after a sim run.
        act[np.abs(act[:, 16:20]).mean(axis=1) < self.wheel_deadband, 16:20] = 0.0
        appr_info = []
        for i, o in enumerate(observations):
            active = self._appr_active.get(i, self.approach_enabled)
            win = None
            if active:
                steps = self._appr_steps.get(i, 0) + 1
                self._appr_steps[i] = steps
                if steps > 600:
                    self._appr_active[i] = False
                else:
                    win = chamber_window(o["first_person_camera_rgb"])
                    if win is not None:
                        dx = TARGET_X - win[0]
                        dy = TARGET_Y - win[1]
                        sl = chamber_slope(o["first_person_camera_rgb"]) if self.approach_yaw else None
                        dyaw = 0.0 if sl is None else self.yaw_target - sl
                        ok = (self._appr_ok.get(i, 0) + 1) if (abs(dx) < 0.02 and abs(dy) < 0.02 and abs(dyaw) < 0.05) else 0
                        self._appr_ok[i] = ok
                        if ok >= 25:
                            self._appr_active[i] = False
                        else:
                            vx = np.clip((APPR_FWD_GAIN[0] * dx + APPR_FWD_GAIN[1] * dy) / TAU, -0.3, 0.5)
                            vy = np.clip((APPR_SIDE_GAIN[0] * dx + APPR_SIDE_GAIN[1] * dy) / TAU, -0.7, 0.7)
                            wz = float(np.clip(YAW_GAIN * dyaw, -0.3, 0.3))
                            act[i, 16:20] = [vx - vy - wz, vx + vy + wz, vx + vy - wz, vx - vy + wz]
                    else:
                        self._appr_ok[i] = 0  # convergence must be consecutive in-view frames
            if self._log_file is not None:
                appr_info.append((bool(active), [win[0], win[1]] if win is not None else None))
        # ECM27_CALIB_YAW: fixed wheel schedule to measure the yaw sign of the 4th mecanum mode; arms keep running the model.
        if self.calib_yaw != 0:
            v = self.calib_yaw
            for i in range(len(observations)):
                k = self._calib_step.get(i, 0)
                self._calib_step[i] = k + 1
                t = k * 0.02 - self.calib_t0
                if 3 <= t < 6:
                    act[i, 16:20] = [-v, v, -v, v]
                elif 9 <= t < 12:
                    act[i, 16:20] = [v, -v, v, -v]
                elif t >= 0:
                    act[i, 16:20] = 0.0
        if self._log_file is not None:
            for i, o in enumerate(observations):
                k = self._log_step.get(i, 0)
                self._log_step[i] = k + 1
                active_before, win = appr_info[i]
                self._log_file.write(
                    json.dumps(
                        {
                            "env": i,
                            "step": k,
                            "eef_pos": o["eef_pos"].tolist(),
                            "eef_quat": o["eef_quat"].tolist(),
                            "gripper_pos": o["gripper_pos"].tolist(),
                            "joint_pos_0_6": o["joint_pos"][:6].tolist(),
                            "action": act[i].tolist(),
                            "approach": active_before,
                            "win": win,
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )
        return act
def main():
    endpoint = os.environ["ECM27_EVAL_ENDPOINT"]
    channel = grpc.insecure_channel(endpoint, options=[("grpc.max_receive_message_length", 64 * 1024 * 1024)])
    grpc.channel_ready_future(channel).result(timeout=300 * 60)
    client = PolicyClient(channel)
    policy = LearnedPolicy()
    transition = client.get_observation(pb.Empty(), timeout=300 * 60)
    while True:
        for i, (terminated, truncated) in enumerate(zip(transition.terminated, transition.truncated)):
            if terminated or truncated: policy.reset(i)
        observations = [decode(obs) for obs in transition.observations]
        action_rows = policy.act(observations)
        request = pb.ActionBatch(actions=[pb.Action(values=row) for row in action_rows])
        try:
            transition = client.step(request, timeout=300 * 60)
        except grpc.RpcError as error:
            if error.code() != grpc.StatusCode.FAILED_PRECONDITION: raise
            transition = client.get_observation(pb.Empty(), timeout=300 * 60)
if __name__ == "__main__": main()
