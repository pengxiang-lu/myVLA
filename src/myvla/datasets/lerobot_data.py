"""Native reader for the official MT50 LeRobot v3 image/parquet export."""

import json
import os
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import Episode
from .metaworld_data import _image, _scalar, parquet_module, task_definitions


@dataclass(frozen=True)
class LeRobotEpisode(Episode):
    # relative file, row group, first row, row count, file size, mtime (100 ns)
    segments: tuple
    metadata_files: tuple


def scan_lerobot(directory):
    root = Path(directory).resolve()
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    if info.get("codebase_version") != "v3.0":
        raise ValueError("Native MT50 reader requires LeRobot v3.0")
    for key in ("observation.state", "action"):
        if info["features"][key]["shape"] != [4]:
            raise ValueError(f"Expected MT50 4D {key}")
    if info["features"]["observation.image"]["dtype"] != "image":
        raise ValueError("Native MT50 reader requires image data, not video")
    pq = parquet_module()
    expected, fingerprints = {}, []
    meta_files = [info_path, *sorted(root.glob("meta/episodes/chunk-*/*.parquet"))]
    for path in meta_files:
        stat = path.stat()
        fingerprints.append(
            (str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns // 100 * 100)
        )
        if path.suffix == ".parquet":
            for row in pq.read_table(path, columns=["episode_index", "length"]).to_pylist():
                idx, length = int(row["episode_index"]), int(row["length"])
                if idx in expected or length < 1:
                    raise ValueError("Duplicate or empty episode metadata")
                expected[idx] = length
    definitions = task_definitions()
    by_id = {i: name for name, i in definitions["task_ids"].items()}
    episodes = {}
    for path in sorted(root.glob("data/chunk-*/*.parquet")):
        stat = path.stat()
        with pq.ParquetFile(path) as file:
            # Read small index columns once, even for one-frame row groups.
            index_rows = file.read(
                columns=["episode_index", "frame_index", "task_id"], use_threads=False
            ).to_pylist()
            offset = 0
            for rg in range(file.num_row_groups):
                count = file.metadata.row_group(rg).num_rows
                rows = index_rows[offset : offset + count]
                offset += count
                start = 0
                while start < len(rows):
                    idx = int(rows[start]["episode_index"])
                    task = int(_scalar(rows[start]["task_id"]))
                    if idx not in expected or task not in by_id:
                        raise ValueError(f"{path}: unknown episode/task {idx}/{task}")
                    item = episodes.setdefault(idx, {"task": task, "length": 0, "segments": []})
                    end = start
                    while end < len(rows) and int(rows[end]["episode_index"]) == idx:
                        row = rows[end]
                        if (
                            int(row["frame_index"]) != item["length"]
                            or int(_scalar(row["task_id"])) != item["task"]
                        ):
                            raise ValueError(
                                f"{path}: non-contiguous frames or changing task in episode {idx}"
                            )
                        item["length"] += 1
                        end += 1
                    item["segments"].append(
                        (
                            str(path.relative_to(root)),
                            rg,
                            start,
                            end - start,
                            stat.st_size,
                            stat.st_mtime_ns // 100 * 100,
                        )
                    )
                    start = end
    if (
        len(episodes) != info["total_episodes"]
        or set(episodes) != set(expected)
        or sum(e["length"] for e in episodes.values()) != info["total_frames"]
        or any(e["length"] != expected[idx] for idx, e in episodes.items())
    ):
        raise ValueError("Incomplete LeRobot dataset: episode/frame totals differ from metadata")
    if not episodes:
        raise ValueError("No LeRobot trajectories")
    stat = info_path.stat()
    return [
        LeRobotEpisode(
            str(info_path),
            f"demo_{idx}",
            e["length"],
            definitions["descriptions"][by_id[e["task"]]],
            "train",
            stat.st_size,
            stat.st_mtime_ns,
            tuple(e["segments"]),
            tuple(fingerprints),
        )
        for idx, e in sorted(episodes.items(), key=lambda pair: (by_id[pair[1]["task"]], pair[0]))
    ]


class LeRobotReader:
    """Small numeric LRU and bounded, batch-coalesced image reads per worker.

    Images are not kept in the numeric LRU: a single image row group can exceed
    90 MiB and would evict the useful state/action columns on every sample.
    """

    def __init__(self):
        self.cache = OrderedDict()
        self.cache_bytes = 0
        self._pool = None
        self._pid = None

    def __getstate__(self):
        # A spawn worker must create its own threads and Arrow buffers.
        return LeRobotReader().__dict__

    @staticmethod
    def read_group(root, segment, images=False):
        columns = ["observation.image"] if images else ["observation.state", "action"]
        # mmap avoids an intermediate copy of the compressed column. Concurrency
        # is controlled at batch level rather than Arrow's global thread pool.
        with parquet_module().ParquetFile(
            root / segment[0], memory_map=True, pre_buffer=False
        ) as file:
            return file.read_row_group(segment[1], columns=columns, use_threads=False)

    def group(self, root, segment, images=False):
        if images:
            return self.read_group(root, segment, images=True)
        key = (str(root), segment[0])
        if key not in self.cache:
            # Tiny row groups are ideal for images, but action chunks span many
            # of them. Cache numeric columns per file to avoid repeated opens.
            with parquet_module().ParquetFile(root / segment[0], memory_map=True) as file:
                counts = [file.metadata.row_group(i).num_rows for i in range(file.num_row_groups)]
                offsets = np.cumsum([0, *counts]).tolist()
                table = file.read(columns=["observation.state", "action"], use_threads=False)
            while self.cache and (
                self.cache_bytes + table.nbytes > 16 * 1024**2 or len(self.cache) >= 1024
            ):
                _, (old, _) = self.cache.popitem(last=False)
                self.cache_bytes -= old.nbytes
            self.cache[key] = (table, offsets)
            self.cache_bytes += table.nbytes
        self.cache.move_to_end(key)
        table, offsets = self.cache[key]
        rg = segment[1]
        return table.slice(offsets[rg], offsets[rg + 1] - offsets[rg])

    @staticmethod
    def image_location(episode, index):
        if index < 0:
            raise IndexError(index)
        for segment in episode.segments:
            if index < segment[3]:
                return segment, segment[2] + index
            index -= segment[3]
        raise IndexError(index)

    @staticmethod
    def read_images(job):
        root, segment, requests, size = job
        table = LeRobotReader.read_group(root, segment, images=True)
        column = table["observation.image"]
        # Return only requested resized images, releasing the large Arrow table
        # before the next job. Duplicate frames are decoded just once per batch.
        decoded = {}
        result = []
        for position, row in requests:
            if row not in decoded:
                decoded[row] = _image(column[row].as_py(), root, size)
            result.append((position, decoded[row]))
        return result

    def images(self, requests, size):
        """Read (episode, frame) requests, preserving order and duplicates."""
        groups = {}
        for position, (episode, index) in enumerate(requests):
            root = Path(episode.path).parent.parent
            segment, row = self.image_location(episode, index)
            key = (str(root), *segment[:2])
            if key not in groups:
                groups[key] = (root, segment, [], size)
            groups[key][2].append((position, row))
        if not groups:
            return []
        if len(groups) == 1:
            results = [self.read_images(next(iter(groups.values())))]
        else:
            if self._pool is None or self._pid != os.getpid():
                self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="lerobot-images")
                self._pid = os.getpid()
            results = self._pool.map(self.read_images, groups.values())
        images = [None] * len(requests)
        for group in results:
            for position, image in group:
                images[position] = image
        return images

    def arrays(self, episode, start, length):
        root = Path(episode.path).parent.parent
        states, actions = [], []
        cursor = 0
        for segment in episode.segments:
            count = segment[3]
            lo, hi = max(start, cursor), min(start + length, cursor + count)
            if lo < hi:
                table = self.group(root, segment).slice(segment[2] + lo - cursor, hi - lo)
                states.extend(table["observation.state"].to_pylist())
                actions.extend(table["action"].to_pylist())
            cursor += count
            if cursor >= start + length:
                break
        states, actions = np.asarray(states, np.float32), np.asarray(actions, np.float32)
        if states.shape != (length, 4) or actions.shape != (length, 4):
            raise ValueError(f"{episode.demo}: expected aligned 4D state/actions")
        if not np.isfinite(states).all() or not np.isfinite(actions).all():
            raise ValueError(f"{episode.demo}: non-finite state/action")
        return states, np.clip(actions, -1, 1)

    def image(self, episode, index, size):
        return self.images([(episode, index)], size)[0]
