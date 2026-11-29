#!/usr/bin/env python3
"""Mock ECM evaluator: serves ecm27.policy.v1.Policy with README-shaped random obs and validates actions.
usage: mock_eval.py [--host 0.0.0.0] [--port 50000] [--envs 2] [--steps 12] [--ep-len 5]   exit 0 = policy behaved."""
import argparse, sys, threading, time
from concurrent import futures
import grpc, numpy as np
sys.path.insert(0, __import__("os").environ.get("ECM_REPO", __import__("os").path.expanduser("~/ecm2027_sim_track")))
from robofinals.distributed import policy_v1_pb2 as pb

SHAPES = dict(first_person_camera_rgb=(np.uint8, (480, 640, 3)), left_hand_camera_rgb=(np.uint8, (224, 224, 3)),
              right_hand_camera_rgb=(np.uint8, (224, 224, 3)), actions=("<f4", (19,)), joint_pos=("<f4", (77,)),
              joint_vel=("<f4", (77,)), eef_pos=("<f4", (2, 3)), eef_quat=("<f4", (2, 4)), gripper_pos=("<f4", (2,)))
rng = np.random.default_rng(0)
def obs():
    return pb.Observation(**{k: (rng.integers(0, 255, s, dtype=np.uint8) if d is np.uint8 else rng.standard_normal(s).astype("<f4")).tobytes() for k, (d, s) in SHAPES.items()})

class Env:
    def __init__(self, n, ep_len, steps): self.n, self.ep_len, self.max, self.t, self.ep, self.errors, self.done = n, ep_len, steps, 0, [0] * n, [], threading.Event()
    def transition(self, ended=()):
        t = pb.Transition(observations=[obs() for _ in range(self.n)], terminated=[i in ended for i in range(self.n)], truncated=[False] * self.n)
        t.final_observations.extend([obs() if i in ended else pb.Observation() for i in range(self.n)] if ended else [])
        return t
    def get(self, req, ctx): return self.transition()
    def step(self, req, ctx):
        if len(req.actions) != self.n: self.errors.append(f"got {len(req.actions)} actions, expected {self.n}"); ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, "wrong batch size")
        dims = {len(a.values) for a in req.actions}
        if len(dims) != 1 or not dims <= {19, 20}: self.errors.append(f"bad dims {dims}"); ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, "bad action dim")
        a = np.array([list(x.values) for x in req.actions], dtype=np.float32)
        if not np.isfinite(a).all(): self.errors.append("non-finite action"); ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, "non-finite")
        for q in (a[:, 3:7], a[:, 10:14]):
            if (np.linalg.norm(q, axis=1) < 1e-6).any(): self.errors.append("zero-norm quaternion"); ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, "quat")
        if (np.abs(a[:, [0, 1, 2, 7, 8, 9]]) > 10).any(): self.errors.append("arm pos > 10 m"); ctx.abort(grpc.StatusCode.INVALID_ARGUMENT, "range")
        self.t += 1; self.ep = [e + 1 for e in self.ep]; ended = [i for i, e in enumerate(self.ep) if e >= self.ep_len]
        for i in ended: self.ep[i] = 0
        if self.t >= self.max: self.done.set()
        return self.transition(ended)

def main():
    p = argparse.ArgumentParser(); p.add_argument("--host", default="0.0.0.0"); p.add_argument("--port", type=int, default=50000)
    p.add_argument("--envs", type=int, default=2); p.add_argument("--steps", type=int, default=12); p.add_argument("--ep-len", type=int, default=5)
    a = p.parse_args(); env = Env(a.envs, a.ep_len, a.steps)
    mb = 64 * 1024 * 1024; srv = grpc.server(futures.ThreadPoolExecutor(4), options=[("grpc.max_send_message_length", mb), ("grpc.max_receive_message_length", mb)])
    h = {"GetObservation": grpc.unary_unary_rpc_method_handler(env.get, pb.Empty.FromString, pb.Transition.SerializeToString),
         "Step": grpc.unary_unary_rpc_method_handler(env.step, pb.ActionBatch.FromString, pb.Transition.SerializeToString)}
    srv.add_generic_rpc_handlers((grpc.method_handlers_generic_handler("ecm27.policy.v1.Policy", h),)); srv.add_insecure_port(f"{a.host}:{a.port}"); srv.start()
    print(f"mock evaluator on {a.host}:{a.port}, envs={a.envs}", flush=True)
    ok = env.done.wait(120); time.sleep(0.5); srv.stop(1)
    print(f"steps={env.t} errors={env.errors}  ->", "PASS" if ok and not env.errors else "FAIL", flush=True); sys.exit(0 if ok and not env.errors else 1)
main()
