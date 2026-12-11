"""Read indexed RoboTwin PiPER training archives and live camera observations."""

import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image

from .data import Episode
from myvla.core.preprocess import prepare_image

CAMERAS = ("head_camera", "left_camera", "right_camera")
JOINTS = "joint_action/vector"
FORMAT = "myvla_robotwin_piper_v1"


def scan_robotwin(config):
    paths = sorted(Path(config.directory).glob(config.pattern))
    if not paths:
        raise FileNotFoundError(
            f"No prepared RoboTwin episodes: {config.directory}/{config.pattern}. "
            "Run scripts/prepare_robotwin.py on the official PiPER clean ZIPs first."
        )
    episodes = []
    for path in paths:
        with ZipFile(path) as archive:
            info = json.loads(archive.read("episode.json"))
        if info["format"] != FORMAT or info["frames"] < 2 or not info["language"].strip():
            raise ValueError(f"Invalid prepared RoboTwin episode: {path}")
        stat = path.stat()
        episodes.append(Episode(
            str(path), path.stem, info["frames"] - 1, info["language"], "train",
            stat.st_size, stat.st_mtime_ns,
        ))
    return episodes


def joint_windows(archive, start, count):
    # Predict the next recorded command from the current observation.
    joints = np.load(io.BytesIO(archive.read("joints.npy")), allow_pickle=False)
    return joints[start:start + count], joints[start + 1:start + count + 1]


def prepared_images(archive, image_size, frame):
    info = json.loads(archive.read("episode.json"))
    images = []
    for camera in CAMERAS:
        data = archive.read(f"{camera}/{frame}.jpg")
        with Image.open(io.BytesIO(data)) as image:
            rgb = np.asarray(image.convert("RGB"))
        if info["jpeg_color"] == "legacy-bgr":
            rgb = rgb[..., ::-1]
        images.append(prepare_image(rgb, image_size, flip_vertical=False))
    return torch.stack(images)


def camera_images(observation, image_size):
    return torch.stack([
        prepare_image(observation[camera]["rgb"], image_size, flip_vertical=False)
        for camera in CAMERAS
    ])
