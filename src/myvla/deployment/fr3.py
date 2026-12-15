"""Spark runtime for myVLA Cartesian policies on a Franka Research 3."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from contextlib import ExitStack
from datetime import datetime
import json
import math
import os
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
    def __init__(self, hand, executor, command_exception):
        self.command_exception = command_exception
        self.hand = hand
        self.executor = executor
        self.desired = None  # Last policy edge, including an edge that expired.
        self.pending = None  # Used only by the worker until it has drained.
        self.sent = None
        self.jobs = deque()
        self.closed = Event()

    def update(self, block, step, desired, maximum, expired, robot):
        if desired == self.desired:
            return
        self.desired = desired
        job = self.executor.submit(self.dispatch, desired, maximum, expired, robot)
        self.jobs.append((block, step, desired, job))

    def dispatch(self, desired, maximum, expired, robot):
        start = time.monotonic()

        def current():
            return not self.closed.is_set() and robot.is_in_control and not expired.is_set()

        try:
            status = "expired"
            stopped_previous = False
            if current():
                if self.pending is not None and not self.pending.wait(0.0) and desired != self.sent:
                    if not self.hand.stop():
                        raise RuntimeError("Franka Hand did not confirm stop before reversal")
                    stopped_previous = True
                    self.sent = None
                if self.pending is not None and (self.sent is None or self.pending.wait(0.0)):
                    self.settle(stopped_previous=stopped_previous)
                if current():
                    if desired == self.sent:
                        status = "unchanged"
                    else:
                        if desired == "open":
                            self.pending = self.hand.move_async(maximum, .04)
                        else:
                            self.pending = self.hand.grasp_async(0., .04, 10., .002, maximum)
                        self.sent = desired
                        status = "submitted"
            return status, time.monotonic() - start, stopped_previous
        except BaseException:
            self.closed.set()
            raise

    def settle(self, *, stopped_previous=False):
        if self.pending is not None:
            try:
                confirmed = self.pending.get()
            except self.command_exception as exc:
                if not stopped_previous or str(exc) != "libfranka gripper: Command aborted!":
                    raise
                confirmed = False
            self.pending = None
            if not confirmed:
                self.sent = None

    def collect(self, journal, *, wait=False):
        while self.jobs:
            block, step, intent, job = self.jobs[0]
            if not wait and not job.done():
                break
            self.jobs.popleft()
            try:
                status, elapsed, stopped_previous = job.result()
            except Exception as exc:
                log_event(journal, "gripper", block=block, step=step, gripper_intent=intent,
                          status="error", error=str(exc))
                raise
            log_event(journal, "gripper", block=block, step=step, gripper_intent=intent,
                      status=status, gripper_dispatch_s=elapsed, stopped_previous=stopped_previous)


class CartesianMapping:
    def __init__(self, config, tool):
        world = config["policy_world_T_fr3_base"]
        tcp = config["flange_T_policy_tcp"]
        self.world = transform(np.eye(4) if world is None else world)
        self.tcp = transform(tool if tcp is None or (isinstance(tcp, str) and tcp == "F_T_EE") else tcp)
        # Match the quaternion branch of the LIBERO reset demonstration.
        self.previous_quat = Rotation.from_rotvec([3.14102344, -.03721141, -.09952779]).as_quat()
        self.last_goal_rotation = None
        self.translation = float(config["meters_per_unit"])
        self.rotation = float(config["radians_per_unit"])
        self.dt = float(config["dt"])
        if (not np.isfinite([self.translation, self.rotation, self.dt]).all()
                or min(self.translation, self.rotation) <= 0 or not .005 <= self.dt <= .2):
            raise ValueError("Invalid action scales or timestep")

    def observation(self, flange, width):
        tcp = self.world @ flange @ self.tcp
        quat = Rotation.from_matrix(tcp[:3, :3]).as_quat()
        if np.dot(quat, self.previous_quat) < 0:
            quat = -quat
        self.previous_quat = quat
        sin_half = np.linalg.norm(quat[:3])
        rotvec = (quat[:3] * (2 * np.arctan2(sin_half, quat[3]) / sin_half)
                  if sin_half > 1e-12 else np.zeros(3))
        state = np.r_[tcp[:3, 3], rotvec, width / 2, -width / 2]
        return tcp, state

    def target(self, measured_tcp, action):
        goal = measured_tcp.copy()
        goal[:3, 3] += action[:3] * self.translation
        rotvec = action[3:6] * self.rotation
        # OSC_POSE retains its previous orientation goal on an exactly zero rotation.
        if np.any(rotvec):
            self.last_goal_rotation = Rotation.from_rotvec(rotvec).as_matrix() @ measured_tcp[:3, :3]
        elif self.last_goal_rotation is None:
            self.last_goal_rotation = measured_tcp[:3, :3].copy()
        goal[:3, :3] = self.last_goal_rotation
        return np.linalg.inv(self.world) @ goal @ np.linalg.inv(self.tcp)


def flange_from_state(state):
    tool = transform(state.F_T_EE.matrix)
    return transform(state.O_T_EE.matrix) @ np.linalg.inv(tool), tool


def read_flange(robot):
    return flange_from_state(robot.state)


def step_feedback(robot, mapping):
    state = robot.state
    flange, tool = flange_from_state(state)
    feedback = {"base_T_tcp": (flange @ mapping.tcp).tolist(),
                "dq_rad_s": np.asarray(state.dq, dtype=float).reshape(7).tolist()}
    return flange, tool, feedback


def log_event(stream, event, **fields):
    entry = {"time": datetime.now().astimezone().isoformat(), "event": event, **fields}
    stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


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
    angle = Rotation.from_matrix(current[:3, :3].T @ goal[:3, :3]).magnitude()
    if math.degrees(angle) > 12:
        raise ValueError(f"FR3 flange rotation exceeds limit: {math.degrees(angle):.1f} deg")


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


def waypoint_sdk():
    # Project-private runtime; other FR3 applications keep their existing franky.
    private = Path(__file__).resolve().parents[3] / ".runtime" / "franky-wp1"
    if private.is_dir() and str(private) not in sys.path:
        sys.path.insert(0, str(private))
    import franky
    if not hasattr(franky.CartesianWaypointMotion, "active_waypoint"):
        raise RuntimeError("myVLA requires the waypoint-enabled franky runtime (.runtime/franky-wp1)")
    return franky


BLOCK_END_HOLD_MS = 150


def run(args, output):
    sdk = waypoint_sdk()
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
    # Avoid creating image-processing pools from the FCI real-time thread.
    cv2.setNumThreads(1)
    robot, hand = sdk.Robot(hardware["host"]), sdk.Gripper(hardware["host"])
    _, tool = read_flange(robot)
    mapping = CartesianMapping(config["mapping"], tool)
    folder = output / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True)
    (folder / "run.txt").write_text(f"Command: {shlex.join(sys.argv)}\nPolicy: {policy.info['policy_id']}\nMotion: measured TCP delta per action, wait for motion finish (dt={mapping.dt:g}, limit_rate=True, block_end_hold_ms={BLOCK_END_HOLD_MS})\nSDK: {sdk.__file__}\n")
    print(f"Run directory: {folder}", flush=True)
    rollout = args.mode == "rollout"
    with ExitStack() as stack:
        if rollout:
            journal = stack.enter_context((folder / "steps.jsonl").open("x", encoding="utf-8"))
            worker = stack.enter_context(ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="fr3-hand", initializer=os.sched_setscheduler,
                initargs=(0, os.SCHED_OTHER, os.sched_param(0)),
            ))
            switch = GripperSwitch(hand, worker, sdk.CommandException)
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
        active = {}
        motion_start = None
        arm_in_motion = False
        try:
            for index in range(args.chunks):
                images = policy_images(read())
                flange, _ = read_flange(robot)
                width, maximum = read_hand(hand)
                _, state = mapping.observation(flange, width)
                actions = policy.predict(images, state, args.instruction)
                if (actions.ndim != 2 or actions.shape[1] != 7 or len(actions) == 0
                        or not np.isfinite(actions).all() or np.any(np.abs(actions) > 1)
                        or not np.isin(actions[:, 6], [-1, 1]).all()):
                    raise ValueError("Invalid LIBERO action block")
                if rollout:
                    show_block_progress(index + 1, 0, len(actions))
                for step, action in enumerate(actions, start=1):
                    active = {"block": index + 1, "step": step, "action": action.tolist()}
                    current, tool, before = step_feedback(robot, mapping)
                    measured_tcp = mapping.world @ current @ mapping.tcp
                    goal = mapping.target(measured_tcp, action)
                    active.update(before=before, target_base_T_tcp=(goal @ mapping.tcp).tolist())
                    if rollout:
                        log_event(journal, "planned", **active)
                    check_target(goal, current, lower, upper)
                    if not rollout:
                        print(f"Block {index + 1} [{step}/{len(actions)}]: preview, "
                              f"flange target {goal[:3, 3].tolist()}, gripper {action[6]}", flush=True)
                        continue

                    # Keep sending the final pose while the filtered arm command settles.
                    hold_ms = BLOCK_END_HOLD_MS if step == len(actions) else 0
                    waypoint = sdk.CartesianWaypoint(
                        sdk.CartesianState(sdk.Affine(goal @ tool)),
                        minimum_time=sdk.Duration(round(mapping.dt * 1000)),
                        hold_target_duration=sdk.Duration(hold_ms),
                    )
                    motion = sdk.CartesianWaypointMotion([waypoint])
                    expired = Event()
                    motion_start = time.monotonic()
                    arm_in_motion = True
                    robot.move(motion, asynchronous=True, limit_rate=True)
                    intent = "close" if action[6] > 0 else "open"
                    try:
                        while not motion.active_waypoint:
                            if robot.join_motion(timeout=.002) and not motion.active_waypoint:
                                raise RuntimeError("FR3 motion ended before accepting the action")
                            switch.collect(journal)
                        switch.update(index + 1, step, intent, maximum, expired, robot)
                        log_event(journal, "started", **active, gripper_intent=intent)
                        while not robot.join_motion(timeout=.01):
                            switch.collect(journal)
                        arm_in_motion = False
                        switch.collect(journal)
                    finally:
                        expired.set()
                    _, _, after = step_feedback(robot, mapping)
                    log_event(journal, "completed", **active, after=after,
                              motion_s=time.monotonic() - motion_start,
                              completion_basis="motion_finished")
                    show_block_progress(index + 1, step, len(actions))
                    motion_start = None
                    active = {}
                if not rollout:
                    continue
                switch.collect(journal, wait=True)
                switch.settle()
        except BaseException as exc:
            if rollout:
                switch.closed.set()
                if sys.stdout.isatty():
                    print(flush=True)
                if motion_start is not None:
                    active.setdefault("motion_s", time.monotonic() - motion_start)
                active.update(error_type=type(exc).__name__, error=str(exc))
                try:
                    log_event(journal, "error", **active)
                    trace = getattr(exc, "control_log_csv", "")
                    if trace:
                        (folder / "control_error.csv").write_text(trace, encoding="utf-8")
                except Exception as log_error:
                    print(f"FR3 error log: {log_error}", file=sys.stderr, flush=True)
                # Keep the original motion exception even if stopping or reading feedback fails.
                if arm_in_motion:
                    try:
                        robot.stop()
                    except Exception as stop_error:
                        print(f"FR3 stop error: {stop_error}", file=sys.stderr, flush=True)
                worker.shutdown(wait=True)
                try:
                    switch.collect(journal, wait=True)
                except Exception as hand_error:
                    print(f"FR3 hand worker error: {hand_error}", file=sys.stderr, flush=True)
                if switch.pending is not None:
                    try:
                        hand.stop()
                    except Exception as stop_error:
                        print(f"FR3 hand stop error: {stop_error}", file=sys.stderr, flush=True)
                try:
                    if "step" in active:
                        _, _, after = step_feedback(robot, mapping)
                        log_event(journal, "after_stop", block=active["block"], step=active["step"], after=after)
                except Exception as diagnostic_error:
                    print(f"FR3 error diagnostics: {diagnostic_error}", file=sys.stderr, flush=True)
            raise
