"""Record a real rollout from the same cameras used by the policy."""
from contextlib import contextmanager
from threading import Condition, Event, Thread
import os
import signal
import time

import cv2
import numpy as np


@contextmanager
def finish_before_interrupt():
    """Deliver a pending terminal interrupt after this short write or finalization."""
    pending = None

    def remember(signum, frame):
        nonlocal pending
        pending = (signum, frame)

    previous = signal.signal(signal.SIGINT, remember)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
        if pending is not None and callable(previous):
            previous(*pending)


@contextmanager
def record_cameras(read, roles, folder, fps=15):
    path = folder / "video.mp4"
    stop = Event()
    ready = Condition()
    sequence = 0
    latest = None
    error = None

    def capture_loop():
        nonlocal latest, error, sequence
        writer = None
        try:
            # The calling thread may have inherited libfranka's FIFO priority.
            os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
            while not stop.is_set():
                started = time.monotonic()
                frames = read()
                height = min(frames[name].shape[0] for name in roles) // 2 * 2
                tiles = []
                for name in roles:
                    frame = frames[name]
                    width = max(2, round(frame.shape[1] * height / frame.shape[0] / 2) * 2)
                    tiles.append(cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA))
                panel = np.concatenate(tiles, axis=1)
                if writer is None:
                    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps, (panel.shape[1], height))
                    if not writer.isOpened():
                        raise OSError(f"Cannot open video writer: {path}")
                writer.write(panel)
                with ready:
                    sequence += 1
                    latest = frames
                    ready.notify_all()
                stop.wait(max(0, started + 1 / fps - time.monotonic()))
        except Exception as exc:
            with ready:
                error = exc
                ready.notify_all()
        finally:
            if writer is not None:
                writer.release()

    def next_frames():
        with ready:
            previous = sequence
            if not ready.wait_for(lambda: error is not None or sequence != previous, timeout=5):
                raise TimeoutError("Timed out waiting for fresh recording cameras")
            if error is not None:
                raise RuntimeError(f"Camera recording failed: {path}") from error
            return latest

    thread = Thread(target=capture_loop, name="rollout-video")
    try:
        with finish_before_interrupt():
            thread.start()
        next_frames()
        print(f"Video: {path}", flush=True)
        yield next_frames
        if error is not None:
            raise RuntimeError(f"Camera recording failed: {path}") from error
    finally:
        with finish_before_interrupt():
            stop.set()
            if thread.ident is not None:
                thread.join()
            if sequence and error is None:
                print(f"Video saved: {path}", flush=True)
