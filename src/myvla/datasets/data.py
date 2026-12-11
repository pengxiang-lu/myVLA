import bisect
import xml.etree.ElementTree as ET
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from myvla.core.preprocess import normalize_actions, normalize_state, prepare_image


@dataclass(frozen=True)
class Episode:
    path: str
    demo: str
    length: int
    language: str
    split: str
    file_size: int
    file_mtime_ns: int


@dataclass(frozen=True)
class LiberoBaseEpisode(Episode):
    base_origin: tuple[float, float, float]


def demo_base_origin(group):
    model = group.attrs.get("model_file")
    if not model:
        raise ValueError(f"{group.name}: missing LIBERO model_file for base coordinates")
    base = ET.fromstring(model).find("./worldbody/body[@name='robot0_base']")
    if base is None:
        raise ValueError(f"{group.name}: expected robot0_base under worldbody")
    quat = np.array(base.get("quat", "1 0 0 0").split(), dtype=float)
    if (quat.shape != (4,) or not np.allclose(np.abs(quat), [1, 0, 0, 0])
            or any(key in base.attrib for key in ("euler", "axisangle", "xyaxes", "zaxis"))):
        raise ValueError(f"{group.name}: LIBERO base axes must align with world axes")
    position = tuple(map(float, base.get("pos", "0 0 0").split()))
    if len(position) != 3 or not np.isfinite(position).all():
        raise ValueError(f"{group.name}: invalid LIBERO base position")
    return position


def read_language(f):
    raw = f["data"].attrs.get("problem_info")
    if raw is None:
        raise ValueError(f"{f.filename}: missing data.attrs['problem_info']")
    if isinstance(raw, bytes):
        raw = raw.decode()
    language = json.loads(raw)["language_instruction"]
    if isinstance(language, list):
        language = "".join(language)
    if not isinstance(language, str) or not language.strip():
        raise ValueError(f"{f.filename}: empty or invalid task language")
    return language.strip()


def raw_state(obs, index, dataset="libero", base_origin=None):
    if dataset == "metaworld":
        return obs["state"][index].astype(np.float32)
    if "ee_states" in obs:
        ee = obs["ee_states"][index]
    else:
        ee = np.concatenate([obs["ee_pos"][index], obs["ee_ori"][index]], axis=-1)
    result = np.concatenate([ee, obs["gripper_states"][index]], axis=-1).astype(np.float32)
    if base_origin is not None:
        result[..., :3] -= np.asarray(base_origin, dtype=np.float32)
    return result


def scan_episodes(config, seed):
    if config.dataset == "robotwin":
        from .robotwin_data import scan_robotwin

        return scan_robotwin(config)
    if config.dataset == "metaworld" and (Path(config.directory) / "meta/info.json").is_file():
        from .lerobot_data import scan_lerobot

        return scan_lerobot(config.directory)
    files = sorted(Path(config.directory).glob(config.pattern))
    if not files:
        raise FileNotFoundError(f"No HDF5 files: {config.directory}/{config.pattern}")
    episodes = []
    for path in files:
        stat = path.stat()
        with h5py.File(path, "r") as f:
            meta = config.dataset == "metaworld"
            if meta:
                if f.attrs.get("dataset") != "metaworld_mt50":
                    raise ValueError(f"{path}: not a converted MT50 HDF5 file")
            language = read_language(f)
            demos = sorted(f["data"], key=lambda s: int(s.split("_")[-1]))
            if not demos:
                raise ValueError(f"{path}: no demonstrations")
            for demo in demos:
                group = f[f"data/{demo}"]
                n = len(group["actions"])
                action_dim = 4 if meta else 7
                if n < 1 or group["actions"].shape != (n, action_dim):
                    raise ValueError(f"{path}/{demo}: actions must have shape (T,{action_dim})")
                obs = group["obs"]
                image_keys = ("rgb",) if meta else ("agentview_rgb", "eye_in_hand_rgb")
                for key in image_keys + (("state",) if meta else ("gripper_states",)):
                    if len(obs[key]) != n:
                        raise ValueError(f"{path}/{demo}: {key} length mismatch")
                for key in image_keys:
                    if obs[key].ndim != 4 or obs[key].shape[-1] != 3:
                        raise ValueError(f"{path}/{demo}: invalid RGB schema for {key}")
                    if obs[key].dtype != np.uint8:
                        raise ValueError(f"{path}/{demo}: images must be uint8")
                state_key = "state" if meta else "ee_states" if "ee_states" in obs else "ee_pos"
                state_dim = 4 if meta else 8
                if len(obs[state_key]) != n or raw_state(obs, 0, config.dataset).shape != (
                    state_dim,
                ):
                    raise ValueError(
                        f"{path}/{demo}: expected {state_dim}D state aligned with actions"
                    )
                fields = (str(path.resolve()), demo, n, language, "train",
                          stat.st_size, stat.st_mtime_ns)
                if config.libero_frame == "base":
                    episodes.append(LiberoBaseEpisode(*fields, demo_base_origin(group)))
                else:
                    episodes.append(Episode(*fields))
    return episodes


def training_arrays(episode, dataset):
    if dataset == "robotwin":
        from .robotwin_data import joint_windows

        with ZipFile(episode.path) as file:
            yield joint_windows(file, 0, episode.length)
        return
    from .lerobot_data import LeRobotEpisode, LeRobotReader

    if isinstance(episode, LeRobotEpisode):
        reader = LeRobotReader()
        for start in range(0, episode.length, 4096):
            yield reader.arrays(episode, start, min(4096, episode.length - start))
    else:
        with h5py.File(episode.path, "r") as f:
            group = f[f"data/{episode.demo}"]
            base_origin = getattr(episode, "base_origin", None)
            for start in range(0, episode.length, 4096):
                sl = slice(start, start + 4096)
                yield raw_state(group["obs"], sl, dataset, base_origin), group["actions"][sl]


def compute_stats(episodes, dataset="libero"):
    """Streaming sums over all training trajectories; no image caching."""
    total = 0
    state_dim, continuous_dim = {
        "libero": (8, 6), "metaworld": (4, 4), "robotwin": (14, 14),
    }[dataset]
    sums = np.zeros(state_dim + continuous_dim, np.float64)
    squares = np.zeros_like(sums)
    for episode in episodes:
        if episode.split != "train":
            continue
        for state, actions in training_arrays(episode, dataset):
            state, actions = state.astype(np.float64), actions.astype(np.float64)
            values = np.concatenate([state, actions[:, :continuous_dim]], axis=-1)
            if not np.isfinite(values).all() or not np.isfinite(actions).all():
                raise ValueError(f"Non-finite state/action: {episode.path}/{episode.demo}")
            bounded_actions = actions[:, [6, 13]] if dataset == "robotwin" else actions
            lower = -0.0001 if dataset == "robotwin" else -1.0001
            if bounded_actions.min() < lower or bounded_actions.max() > 1.0001:
                if dataset == "robotwin":
                    raise ValueError(f"Expected PiPER gripper opening within [0,1]: {episode.path}")
                raise ValueError(f"Expected {dataset} actions within [-1,1]")
            total += len(values)
            sums += values.sum(0)
            squares += np.square(values).sum(0)
    if not total:
        raise ValueError("No training frames")
    mean = sums / total
    std = np.sqrt(np.maximum(squares / total - mean**2, 0)).clip(1e-3)
    return {
        "state_mean": mean[:state_dim].astype(np.float32),
        "state_std": std[:state_dim].astype(np.float32),
        "action_mean": mean[state_dim:].astype(np.float32),
        "action_std": std[state_dim:].astype(np.float32),
    }


def manifest(episodes):
    return [asdict(e) for e in episodes]


class RobotDataset(Dataset):
    def __init__(self, episodes, split, config, model_config, stats):
        from .lerobot_data import LeRobotReader

        self.lerobot_reader = LeRobotReader()
        self.episodes = [e for e in episodes if e.split == split]
        self.ends = np.cumsum([e.length for e in self.episodes]).tolist()
        self.config, self.model_config, self.stats = config, model_config, stats
        if not self.ends:
            raise ValueError(f"No {split} trajectories")

    def __len__(self):
        return self.ends[-1]

    def locate(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        i = bisect.bisect_right(self.ends, index)
        return self.episodes[i], index - (self.ends[i - 1] if i else 0)

    def __getitems__(self, indices):
        # PyTorch's batch fetch API retains the sampler's exact order. It only
        # coalesces IO; action windows and augmentation RNG stay unchanged.
        from .lerobot_data import LeRobotEpisode

        locations = [self.locate(index) for index in indices]
        if not all(isinstance(ep, LeRobotEpisode) for ep, _ in locations):
            return [self[index] for index in indices]
        images = self.lerobot_reader.images(locations, self.model_config.image_size)
        return [self.sample(index, image) for index, image in zip(indices, images)]

    def __getitem__(self, index):
        return self.sample(index)

    def sample(self, index, image=None):
        ep, t = self.locate(index)
        k = self.model_config.chunk_size
        valid = min(k, ep.length - t)
        from .lerobot_data import LeRobotEpisode

        if self.config.dataset == "robotwin":
            from .robotwin_data import joint_windows, prepared_images

            with ZipFile(ep.path) as file:
                images = prepared_images(file, self.model_config.image_size, t)
                raw_states, raw_actions = joint_windows(file, t, valid)
            state = normalize_state(raw_states[0], self.stats)
            actions = np.zeros((k, self.model_config.action_dim), np.float32)
            actions[:valid] = normalize_actions(raw_actions, self.stats)
        elif isinstance(ep, LeRobotEpisode):
            raw_states, raw_actions = self.lerobot_reader.arrays(ep, t, valid)
            if image is None:
                image = self.lerobot_reader.image(ep, t, self.model_config.image_size)
            images = prepare_image(
                image,
                self.model_config.image_size,
                self.config.flip_vertical,
            ).unsqueeze(0)
            state = normalize_state(raw_states[0], self.stats)
            actions = np.zeros((k, self.model_config.action_dim), np.float32)
            actions[:valid] = normalize_actions(raw_actions, self.stats)
        else:
            # Per-sample handles are fork/spawn-safe and bounded across many task files.
            with h5py.File(ep.path, "r") as f:
                group = f[f"data/{ep.demo}"]
                obs = group["obs"]
                images = torch.stack(
                    [
                        prepare_image(
                            obs[key][t], self.model_config.image_size, self.config.flip_vertical
                        )
                        for key in (
                            ("rgb",)
                            if self.config.dataset == "metaworld"
                            else ("agentview_rgb", "eye_in_hand_rgb")
                        )
                    ]
                )
                state = normalize_state(
                    raw_state(obs, t, self.config.dataset, getattr(ep, "base_origin", None)), self.stats,
                )
                actions = np.zeros((k, self.model_config.action_dim), np.float32)
                actions[:valid] = normalize_actions(group["actions"][t : t + valid], self.stats)
        return {
            "images": images,
            "state": torch.from_numpy(state),
            "actions": torch.from_numpy(actions),
            "mask": torch.arange(k) < valid,
            "language": ep.language,
        }


# Keep the original public name for existing scripts and checkpoints' companion tooling.
LiberoDataset = RobotDataset
