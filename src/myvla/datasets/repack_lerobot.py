"""Verified, restartable in-place Parquet repacking and checkpoint migration.

Run only with training stopped. Every file is fully compared before atomic
replacement. A journal identifies both sides of an interrupted replacement;
checkpoint compatibility is updated only after all files have been verified.
"""

import hashlib
import json
import os
from pathlib import Path

import torch

from myvla.core.config import from_dict
from .data import manifest, scan_episodes
from .metaworld_data import parquet_module
from myvla.training.train import load_checkpoint, training_manifest


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, ensure_ascii=False)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def canonical(episodes):
    return json.dumps(training_manifest(episodes), sort_keys=True)


def repack(checkpoint, output, journal_path):
    checkpoint, output, journal_path = map(Path, (checkpoint, output, journal_path))
    if checkpoint.resolve() == output.resolve():
        raise ValueError("Keep the original checkpoint until the migrated run is verified")
    if output.exists():
        raise FileExistsError(output)
    saved = load_checkpoint(checkpoint)
    config = from_dict(saved["config"])
    root = Path(config.data.directory).resolve()
    if config.data.dataset != "metaworld" or not (root / "meta/info.json").is_file():
        raise ValueError("Expected a native LeRobot MT50 checkpoint")
    source_hash = digest(checkpoint)
    if journal_path.exists():
        journal = json.loads(journal_path.read_text())
        if journal["source_checkpoint_sha256"] != source_hash or journal["root"] != str(root):
            raise ValueError("Journal belongs to a different checkpoint/dataset")
    else:
        before = manifest(scan_episodes(config.data, config.train.seed))
        if canonical(before) != canonical(saved["manifest"]):
            raise ValueError("Dataset differs from the checkpoint before repacking")
        files = {}
        for episode in before:
            for name, _, _, _, size, mtime in episode["segments"]:
                files[name] = {"size": size, "mtime_ns": mtime}
        metadata = {
            name: digest(root / name)
            for name in {entry[0] for episode in before for entry in episode["metadata_files"]}
        }
        journal = {
            "version": 1,
            "root": str(root),
            "step": saved["step"],
            "source_checkpoint_sha256": source_hash,
            "metadata_sha256": metadata,
            "files": files,
        }
        journal_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(journal_path, journal)
    expected_files = set(journal["files"])
    actual_files = {str(p.relative_to(root)) for p in root.glob("data/chunk-*/*.parquet")}
    if actual_files != expected_files:
        raise ValueError("Dataset file list changed")
    pq = parquet_module()
    total = len(journal["files"])
    for index, (name, entry) in enumerate(sorted(journal["files"].items()), 1):
        path = root / name
        if "new_sha256" in entry:
            current_hash = digest(path)
            if current_hash == entry["new_sha256"]:
                continue
            if current_hash != entry["old_sha256"]:
                raise ValueError(f"{name}: file changed outside the repack operation")
        else:
            stat = path.stat()
            if (stat.st_size, stat.st_mtime_ns // 100 * 100) != (entry["size"], entry["mtime_ns"]):
                raise ValueError(f"{name}: source fingerprint changed")
        old_hash = digest(path)
        with pq.ParquetFile(path, memory_map=True) as source:
            table = source.read(use_threads=False)
        temporary = path.with_suffix(".parquet.repack-tmp")
        pq.write_table(table, temporary, row_group_size=1, compression="snappy")
        with pq.ParquetFile(temporary, memory_map=True) as target:
            restored = target.read(use_threads=False)
            if target.num_row_groups != len(table) or not table.equals(
                restored, check_metadata=True
            ):
                raise ValueError(f"{name}: repacked data differs from the original")
        del table, restored
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        entry.update(
            old_sha256=old_hash,
            new_sha256=digest(temporary),
            new_size=temporary.stat().st_size,
            verified_equal=True,
        )
        # Persist proof before replacement so rerunning handles either outcome.
        write_json(journal_path, journal)
        temporary.replace(path)
        if index % 10 == 0 or index == total:
            print(f"Verified and repacked {index}/{total} files", flush=True)
    for name, expected in journal["metadata_sha256"].items():
        if digest(root / name) != expected:
            raise ValueError(f"{name}: metadata changed during repack")
    after = manifest(scan_episodes(config.data, config.train.seed))

    def identities(episodes):
        return [(e["demo"], e["length"], e["language"], e["split"]) for e in episodes]

    if identities(after) != identities(saved["manifest"]):
        raise ValueError("Trajectory identities changed during repack")
    # All training state is retained; only physical file/row-group locations change.
    saved["manifest"] = after
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(saved, temporary)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    temporary.replace(output)
    journal["output_checkpoint"] = str(output.resolve())
    journal["output_checkpoint_sha256"] = digest(output)
    journal["complete"] = True
    write_json(journal_path, journal)
    print(f"Repacked dataset and migrated step {saved['step']}: {output}", flush=True)
    return output
