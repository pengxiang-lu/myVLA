"""Spark runtime for myVLA Cartesian policies on a Franka Research 3."""
from contextlib import ExitStack
from datetime import datetime
import json
import math
import shlex
import struct
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .policy_client import PolicyClient


def transform(value):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1])
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1)):
        raise ValueError("Expected a calibrated rigid 4x4 transform")
    return matrix


def open_camera(stack, path):
    camera = cv2.VideoCapture(str(path), cv2.CAP_V4L2)
    stack.callback(camera.release)
    if not camera.isOpened():
        raise RuntimeError(f"Cannot open RGB camera: {path}")
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return camera


def read_frames(cameras):
    for role, cam in cameras.items():
        if not cam.grab():
            raise RuntimeError(f"No frame from {role}")
    frames = {}
    for role, cam in cameras.items():
        ok, frame = cam.retrieve()
        if not ok or frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise RuntimeError(f"No color image from {role}")
        frames[role] = frame
    return frames


class GripperSwitch:
    def __init__(self, hand, force):
        self.hand = hand
        self.force = force
        self.desired = None
        self.sent = None
        self.pending = None

    def update(self, width, max_width):
        ratio = width / max_width
        if ratio <= 0.45:
            self.desired = "close"
        elif ratio >= 0.55:
            self.desired = "open"
        self.dispatch(max_width)

    def dispatch(self, max_width):
        if self.pending is not None:
            if not self.pending.wait(0.0):
                return
            self.result()
        if self.desired == self.sent:
            return
        if self.desired == "open":
            self.pending = self.hand.move_async(max_width, .04)
        else:
            self.pending = self.hand.grasp_async(0., .04, self.force, .002, max_width)
        self.sent = self.desired

    def result(self):
        if not self.pending.get():
            print(f"Franka Hand {self.sent}: command not confirmed.", flush=True)
        self.pending = None

    def finish(self, max_width):
        # Only drain after all arm frames, including the most recent deferred intent.
        while self.pending is not None or self.sent != self.desired:
            if self.pending is not None:
                self.result()
            self.dispatch(max_width)


class CartesianMapping:
    def __init__(self, config, tool, *, base_frame=False):
        world = None if base_frame else config["policy_world_T_fr3_base"]
        tcp = config["flange_T_policy_tcp"]
        self.world = transform(np.eye(4) if world is None else world)
        self.tcp = transform(tool if tcp is None or (isinstance(tcp, str) and tcp == "F_T_EE") else tcp)
        self.translation = float(config["meters_per_unit"])
        self.rotation = float(config["radians_per_unit"])
        self.dt = float(config["dt"])
        if (not np.isfinite([self.translation, self.rotation, self.dt]).all()
                or min(self.translation, self.rotation) <= 0 or not .005 <= self.dt <= .2):
            raise ValueError("Invalid action scales or timestep")

    def observation(self, flange, width):
        tcp = self.world @ flange @ self.tcp
        state = np.r_[tcp[:3, 3], Rotation.from_matrix(tcp[:3, :3]).as_rotvec(), width / 2, -width / 2]
        return tcp, state

    def target(self, tcp, action):
        if (action.shape != (7,) or not np.isfinite(action).all()
                or np.any(np.abs(action) > 1) or action[6] not in (-1, 1)):
            raise ValueError("Invalid LIBERO action")
        goal = tcp.copy()
        goal[:3, 3] += action[:3] * self.translation
        delta = Rotation.from_rotvec(action[3:6] * self.rotation)
        goal[:3, :3] = delta.as_matrix() @ tcp[:3, :3]
        return np.linalg.inv(self.world) @ goal @ np.linalg.inv(self.tcp)


def read_flange(robot):
    state = robot.state
    tool = transform(state.F_T_EE.matrix)
    return transform(state.O_T_EE.matrix) @ np.linalg.inv(tool), tool


def read_hand(hand):
    state = hand.state
    width, maximum = state.width, state.max_width
    if not (math.isfinite(maximum) and maximum > 0 and -1e-6 <= width <= maximum + .001):
        raise ValueError(f"Invalid hand feedback: {width} m (maximum {maximum} m)")
    return np.clip(width, 0, maximum), maximum


def check_target(goal, current, lower, upper):
    xyz = transform(goal)[:3, 3]
    if np.any(xyz < lower) or np.any(xyz > upper):
        raise ValueError(f"FR3 flange outside workspace: {xyz}")
    distance = np.linalg.norm(xyz - current[:3, 3])
    angle = Rotation.from_matrix(current[:3, :3].T @ goal[:3, :3]).magnitude()
    if distance > .04 or math.degrees(angle) > 12:
        raise ValueError(f"FR3 flange step exceeds limit: {distance:.3f} m, {math.degrees(angle):.1f} deg")


def policy_images(frames):
    images = {}
    for role, key in (("front", "front"), ("right_wrist", "wrist")):
        # Preserve the JPEG preprocessing used for real observations during deployment.
        ok, encoded = cv2.imencode(".jpg", frames[role], [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise ValueError(f"Cannot encode {role}")
        images[key] = cv2.cvtColor(cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return images


def show_block_progress(block, completed, total):
    finished = completed == total
    if not finished and not sys.stdout.isatty():
        return
    filled = 30 * completed // total
    bar = "━" * filled + "─" * (30 - filled)
    percent = 100 * completed // total
    prefix = "\r" if sys.stdout.isatty() else ""
    print(f"{prefix}Block {block} {bar} {percent:3d}%  {completed:>{len(str(total))}}/{total}",
          end="\n" if finished else "", flush=True)


def run(args, output):
    from franky import Affine, CartesianMotion, Gripper, Robot
    config = json.loads(args.config.expanduser().read_text(encoding="utf-8"))
    hardware = config["hardware"]
    lower, upper = (np.asarray(hardware[key], dtype=float) for key in ("workspace_min_m", "workspace_max_m"))
    if (lower.shape != (3,) or upper.shape != (3,) or not np.isfinite([lower, upper]).all()
            or not np.all(lower < upper)):
        raise ValueError("Invalid FR3 workspace")
    paths = hardware["cameras"]
    roles = ("front", "right_wrist")
    if Path(paths["front"]).resolve() == Path(paths["right_wrist"]).resolve():
        raise ValueError("Front and wrist cameras must be distinct")
    policy = PolicyClient(args.policy_url, "libero")
    robot, hand = Robot(hardware["host"]), Gripper(hardware["host"])
    _, tool = read_flange(robot)
    base_frame = policy.info["config"]["data"].get("libero_frame") == "base"
    mapping = CartesianMapping(config["mapping"], tool, base_frame=base_frame)
    folder = output / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    (folder / "run.txt").write_text(f"Command: {shlex.join(sys.argv)}\nPolicy: {policy.info['policy_id']}\n")
    print(f"Run directory: {folder}", flush=True)
    rollout = args.mode == "rollout"
    switch = GripperSwitch(hand, 10.)
    with ExitStack() as stack:
        if rollout:
            try:
                qos = stack.enter_context(open("/dev/cpu_dma_latency", "wb", buffering=0))
                qos.write(struct.pack("i", 0))
            except OSError as exc:
                print(f"CPU low-latency request unavailable: {exc}", file=sys.stderr)
        cameras = {role: open_camera(stack, paths[role]) for role in roles}

        def capture():
            return read_frames(cameras)

        read = capture
        if args.video:
            from .fr3_video import record_cameras
            read = stack.enter_context(record_cameras(capture, roles, folder))
        try:
            for index in range(args.chunks):
                images = policy_images(read())
                flange, _ = read_flange(robot)
                width, maximum = read_hand(hand)
                tcp, state = mapping.observation(flange, width)
                actions = policy.predict(images, state, args.instruction)
                goals = []
                previous = flange
                for action in actions:
                    goal = mapping.target(tcp, action)
                    if rollout:
                        check_target(goal, previous, lower, upper)
                    goals.append(goal)
                    previous = goal
                    tcp = mapping.world @ goal @ mapping.tcp
                if rollout:
                    show_block_progress(index + 1, 0, len(goals))
                for step, (goal, action) in enumerate(zip(goals, actions), start=1):
                    if not rollout:
                        print(f"Block {index + 1} [{step}/{len(goals)}]: preview, "
                              f"flange target {goal[:3, 3].tolist()}, gripper {action[6]}", flush=True)
                        continue
                    current, tool = read_flange(robot)
                    check_target(goal, current, lower, upper)
                    start = time.monotonic()
                    robot.move(CartesianMotion(Affine(goal @ tool)), asynchronous=True)
                    switch.update(maximum * (1 - action[6]) / 2, maximum)
                    robot.join_motion()
                    time.sleep(max(0., mapping.dt - (time.monotonic() - start)))
                    show_block_progress(index + 1, step, len(goals))
            if rollout:
                switch.finish(maximum)
        except BaseException:
            if rollout and sys.stdout.isatty():
                print(flush=True)
            if rollout:
                try:
                    robot.stop()
                finally:
                    if switch.pending is not None:
                        hand.stop()
            raise
