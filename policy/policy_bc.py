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
        self.model = BCPolicy(ckpt["horizon"])
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        stats = ckpt["stats"]
        self.state_mean = stats["state_mean"].float()
        self.state_std = stats["state_std"].float()
        self.act_mean = stats["act_mean"].float()
        self.act_std = stats["act_std"].float()
        self.wheel_deadband = float(os.environ.get("ECM27_WHEEL_DEADBAND", "0.08"))
        print(f"Loaded {path} (horizon={ckpt['horizon']}, threads={torch.get_num_threads()}, wheel_deadband={self.wheel_deadband})", flush=True)
    def reset(self, env_index):
        pass
    def act(self, observations):
        if not observations:
            return np.zeros((0, 20), dtype=np.float32)
        fp = _prep_imgs(observations, "first_person_camera_rgb", (128, 96))
        lh = _prep_imgs(observations, "left_hand_camera_rgb", (64, 64))
        rh = _prep_imgs(observations, "right_hand_camera_rgb", (64, 64))
        joint_pos = torch.from_numpy(np.stack([o["joint_pos"] for o in observations])).float()
        state = (joint_pos - self.state_mean) / self.state_std
        with torch.inference_mode():
            pred = self.model(fp, lh, rh, state, aug=False)
            act = (pred[:, 0, :] * self.act_std[0, 0] + self.act_mean[0, 0]).numpy()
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
