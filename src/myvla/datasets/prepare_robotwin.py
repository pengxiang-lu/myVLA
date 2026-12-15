"""Prepare official RoboTwin PiPER clean ZIPs for clip_joint_reg without extracting HDF5 files."""

import argparse
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZipFile

import h5py
import numpy as np

from myvla.evaluation.eval_utils import atomic_write
from .robotwin_data import CAMERAS, FORMAT, JOINTS

REPO_ID = "TianxingChen/RoboTwin2.0"
EPISODE_COUNT = 50
PREPARED_DIR = "robotwin_piper_clean"


def download_and_prepare(directory, max_workers, endpoint):
    """Keep only one task ZIP per worker and publish prepared episodes atomically."""
    from huggingface_hub import HfApi, hf_hub_download

    info = HfApi(endpoint=endpoint).dataset_info(REPO_ID, files_metadata=True)
    archives = sorted(
        (file for file in info.siblings
         if re.fullmatch(r"dataset/[a-z0-9_]+/piper_clean_50\.zip", file.rfilename)),
        key=lambda file: file.rfilename,
    )
    if not archives:
        raise FileNotFoundError(f"No PiPER clean ZIPs published in {REPO_ID}")
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / PREPARED_DIR

    def download_task(file):
        task = PurePosixPath(file.rfilename).parent.name
        task_out = output / task
        stamp = task_out / ".source.json"
        identity = {"format": FORMAT, "path": file.rfilename,
                    "blob": file.blob_id, "jpeg_color": "legacy-bgr"}
        if file.blob_id and stamp.is_file() and json.loads(stamp.read_text()) == identity and all(
            (task_out / f"episode{number:03d}.v4.zip").is_file() for number in range(EPISODE_COUNT)
        ):
            print(f"{task}: already prepared", flush=True)
            return
        with TemporaryDirectory(prefix=".robotwin-download-", dir=directory) as temporary:
            archive = hf_hub_download(
                REPO_ID, file.rfilename, repo_type="dataset", revision=info.sha,
                local_dir=temporary, endpoint=endpoint,
            )
            prepare_archive(Path(archive), output)
        atomic_write(stamp, json.dumps(identity, indent=2))

    pool = ThreadPoolExecutor(max_workers=max_workers)
    try:
        for _ in pool.map(download_task, archives):
            pass
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def prepare_episode(source, member, destination, jpeg_color):
    path = PurePosixPath(member.filename)
    instructions = path.parent.parent / "instructions" / f"{path.stem}.json"
    seen = json.loads(source.read(str(instructions))).get("seen")
    if not isinstance(seen, list) or not seen or not isinstance(seen[0], str) or not seen[0].strip():
        raise ValueError(f"Missing seen instruction: {instructions}")
    info = {
        "format": FORMAT,
        "source_member": member.filename,
        "source_crc": member.CRC,
        "jpeg_color": jpeg_color,
        "language": seen[0].strip(),
    }
    if destination.exists():
        with ZipFile(destination) as existing:
            previous = json.loads(existing.read("episode.json"))
        if any(previous.get(key) != value for key, value in info.items()):
            raise ValueError(f"Prepared episode has different source or settings: {destination}")
        return False

    # Read just this official ZIP member in memory; no HDF5 files are extracted.
    with h5py.File(io.BytesIO(source.read(member)), "r") as episode:
        joints = np.asarray(episode[JOINTS], dtype=np.float32)
        if joints.ndim != 2 or joints.shape[1] != 14 or len(joints) < 2 or not np.isfinite(joints).all():
            raise ValueError(f"Invalid PiPER joint vector: {path}")
        if np.any((joints[:, [6, 13]] < -1e-4) | (joints[:, [6, 13]] > 1.0001)):
            raise ValueError(f"PiPER gripper openings outside [0,1]: {path}")
        info["frames"] = len(joints)
        encoded = io.BytesIO()
        np.save(encoded, joints, allow_pickle=False)
        with NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as temporary:
            temp_path = Path(temporary.name)
        try:
            with ZipFile(temp_path, "w") as prepared:
                prepared.writestr("episode.json", json.dumps(info))
                prepared.writestr("joints.npy", encoded.getvalue())
                for camera in CAMERAS:
                    images = episode[f"observation/{camera}/rgb"]
                    if len(images) != len(joints):
                        raise ValueError(f"Camera length mismatch: {path}/{camera}")
                    for frame, image in enumerate(images[:-1]):
                        payload = bytes(image)
                        if not payload.startswith(b"\xff\xd8"):
                            raise ValueError(f"Expected JPEG: {path}/{camera}/{frame}")
                        prepared.writestr(f"{camera}/{frame}.jpg", payload)
            temp_path.replace(destination)
        finally:
            temp_path.unlink(missing_ok=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Directory containing official task ZIPs")
    parser.add_argument("--output", type=Path, default=Path("data") / PREPARED_DIR)
    parser.add_argument("--task", action="append", help="Prepare only this task; may be repeated")
    parser.add_argument("--max-episodes", type=int, help="Limit episodes per task for a smoke run")
    parser.add_argument("--jpeg-color", choices=("legacy-bgr", "rgb"), default="legacy-bgr")
    args = parser.parse_args()
    if args.max_episodes is not None and args.max_episodes < 1:
        parser.error("--max-episodes must be positive")
    archives = sorted(args.source.glob("dataset/*/piper_clean_50.zip"))
    if args.task:
        tasks = set(args.task)
        archives = [path for path in archives if path.parent.name in tasks]
        missing = tasks - {path.parent.name for path in archives}
        if missing:
            parser.error(f"No PiPER clean archives for: {', '.join(sorted(missing))}")
    if not archives:
        parser.error(f"No official PiPER clean ZIPs under {args.source}")
    for archive in archives:
        prepare_archive(archive, args.output, args.jpeg_color, args.max_episodes)


def prepare_archive(archive, output, jpeg_color="legacy-bgr", max_episodes=None):
    """Convert one task's official archive, reusing matching prepared episodes."""
    task_out = output / archive.parent.name
    task_out.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as source:
        episodes = {}
        for member in source.infolist():
            match = re.fullmatch(r"piper_clean_50/data/episode(\d+)\.hdf5", member.filename)
            if match:
                number = int(match[1])
                if number in episodes:
                    raise ValueError(f"Duplicate episode {number}: {archive}")
                episodes[number] = member
        if set(episodes) != set(range(EPISODE_COUNT)):
            raise ValueError(f"Expected episodes 0 through 49: {archive}")
        numbers = sorted(episodes)[:max_episodes]
        created = sum(prepare_episode(
            source, episodes[number], task_out / f"episode{number:03d}.v4.zip", jpeg_color,
        ) for number in numbers)
    print(f"{archive.parent.name}: {created} prepared, {len(numbers) - created} reused", flush=True)

