import io
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from PIL import Image

from myvla.core.config import Config, DataConfig, ModelConfig, TrainConfig
from myvla.datasets.data import LiberoDataset, compute_stats, scan_episodes
from myvla.datasets.metaworld_data import convert_metaworld, task_definitions, task_language
from myvla.evaluation.metaworld_evaluate import MetaWorldController, render_rgb, run_episode
from myvla.core.model import action_loss
from myvla.core.preprocess import decode_actions, normalize_actions
from myvla.training.train import policy_from_checkpoint, train


@pytest.fixture
def raw_mt50(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    root = tmp_path / "raw"
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    info = {
        "codebase_version": "v3.0",
        "total_episodes": 6,
        "total_frames": 24,
        "features": {
            "observation.state": {"shape": [4]},
            "action": {"shape": [4]},
            "observation.image": {"dtype": "image"},
        },
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    rows = []
    for episode in range(6):
        for t in range(4):
            image = np.full((32, 32, 3), episode * 20 + t, np.uint8)
            blob = io.BytesIO()
            Image.fromarray(image).save(blob, format="PNG")
            rows.append(
                {
                    "episode_index": episode,
                    "frame_index": t,
                    "task_id": [episode // 3],
                    "observation.state": [float(episode), 0.2, 0.3, 0.4],
                    "action": [2.0 if t == 3 else 0.1 * t, -0.2, 0.3, 0.25],
                    "observation.image": {"bytes": blob.getvalue(), "path": None},
                }
            )
    # Cross a file boundary within a trajectory.
    for i, chunk in enumerate([rows[:10], rows[10:]]):
        pq.write_table(
            pa.Table.from_pylist(chunk),
            root / f"data/chunk-000/file-{i:03d}.parquet",
            row_group_size=3,
        )
    pq.write_table(
        pa.Table.from_pylist([{"episode_index": i, "length": 4} for i in range(6)]),
        root / "meta/episodes/chunk-000/file-000.parquet",
    )
    return root


@pytest.fixture
def mt50_config(raw_mt50, tmp_path):
    output = tmp_path / "converted"
    report = convert_metaworld(raw_mt50, output, task_ids=[0, 1], image_size=32)
    assert report["frames"] == 24 and not report["full_mt50"]
    assert report["clipped_action_frames"] == 6
    return Config(
        ModelConfig(
            backend="tiny",
            image_size=32,
            hidden_dim=32,
            heads=4,
            layers=1,
            fusion_layers=1,
            state_dim=4,
            action_dim=4,
            cameras=1,
        ),
        DataConfig(directory=str(output), dataset="metaworld", flip_vertical=False),
        TrainConfig(
            output_dir=str(tmp_path / "run"),
            device="cpu",
            precision="fp32",
            batch_size=2,
            grad_accumulation=2,
            steps=2,
            workers=0,
            warmup_steps=1,
            save_every=1,
            log_every=1,
        ),
    ).validate()


def test_mt50_import_all_training_stats_and_windows(mt50_config):
    config = mt50_config
    episodes = scan_episodes(config.data, 42)
    assert len(episodes) == 6
    assert all(e.split == "train" for e in episodes)
    stats = compute_stats(episodes, "metaworld")
    state_values = []
    for ep in episodes:
        with h5py.File(ep.path, "r+") as f:
            state_values.extend(f[f"data/{ep.demo}/obs/state"][:])
    np.testing.assert_allclose(stats["state_mean"], np.mean(state_values, axis=0, dtype=np.float64))
    for key, value in compute_stats(episodes, "metaworld").items():
        np.testing.assert_array_equal(value, stats[key])
    dataset = LiberoDataset(episodes, "train", config.data, config.model, stats)
    sample = dataset[len(dataset) - 1]
    assert sample["images"].shape == (1, 3, 32, 32)
    assert sample["state"].shape == (4,)
    assert sample["actions"].shape == (8, 4)
    assert sample["mask"].tolist() == [True] + [False] * 7
    action = np.array([[0.2, -0.3, 0.1, 0.25]], np.float32)
    np.testing.assert_allclose(decode_actions(normalize_actions(action, stats), stats), action)


def test_mt50_partial_import_is_atomic(raw_mt50, tmp_path):
    output = tmp_path / "bad"
    with pytest.raises(ValueError, match="Incomplete MT50"):
        convert_metaworld(raw_mt50, output, image_size=32)
    assert not output.exists()
    meta = raw_mt50 / "meta/episodes/chunk-000/file-000.parquet"
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(
        pa.Table.from_pylist([{"episode_index": i, "length": 5} for i in range(6)]), meta
    )
    with pytest.raises(ValueError, match="Incomplete trajectory"):
        convert_metaworld(raw_mt50, output, task_ids=[0, 1], image_size=32)
    assert not output.exists()


def test_mt50_continuous_loss_and_padding():
    target = torch.randn(2, 3, 4)
    pred = target.clone().requires_grad_()
    mask = torch.tensor([[True, False, False], [True, True, False]])
    loss, parts = action_loss(pred, target, mask)
    assert loss == 0 and set(parts) == {"continuous"}
    changed = target.clone()
    changed[~mask] = 1e9
    torch.testing.assert_close(action_loss(pred, changed, mask)[0], loss)
    altered = target.clone()
    altered[..., 3] += 0.2
    loss = action_loss(pred, altered, mask)[0]
    loss.backward()
    assert pred.grad[mask][:, 3].abs().sum() > 0


def test_mt50_training_resume_and_inference(mt50_config, tmp_path, monkeypatch):
    import myvla.training.train as training

    config = mt50_config
    reference_path = train(config)
    reference, _, _, payload = policy_from_checkpoint(reference_path, torch.device("cpu"))
    assert payload["step"] == 2
    config.train.output_dir = str(tmp_path / "resume")
    save = training.save_checkpoint

    def stop(path, *args, **kwargs):
        save(path, *args, **kwargs)
        if path.name.startswith("checkpoint_"):
            raise InterruptedError()

    with monkeypatch.context() as m:
        m.setattr(training, "save_checkpoint", stop)
        with pytest.raises(InterruptedError):
            train(config)
    checkpoint = tmp_path / "resume/checkpoint_1.pt"
    resumed_path = train(config, resume=checkpoint)
    resumed, _, _, _ = policy_from_checkpoint(resumed_path, torch.device("cpu"))
    for a, b in zip(reference.head.parameters(), resumed.head.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert reference(torch.randn(2, 1, 3, 32, 32), torch.randn(2, 4), ["a", "b"]).shape == (2, 8, 4)


def test_mt50_controller_reset_state_and_success():
    class FakePolicy:
        calls = 0

        def __call__(self, images, state, language):
            self.calls += 1
            assert images.shape == (1, 1, 3, 224, 224)
            torch.testing.assert_close(state, torch.tensor([[1.0, 2.0, 3.0, 4.0]]))
            return torch.zeros(1, 8, 4)

    class FakeEnv:
        count = 0

        def seed(self, seed):
            self.last_seed = seed

        def render(self):
            return np.arange(12, dtype=np.uint8).reshape(2, 2, 3)

        def reset(self, seed):
            self.count = 0
            return np.arange(1, 40, dtype=np.float32), {}

        def step(self, action):
            self.count += 1
            assert action.shape == (4,)
            return np.arange(1, 40, dtype=np.float32), 0, False, False, {"success": self.count == 2}

    policy, env = FakePolicy(), FakeEnv()
    stats = {
        "state_mean": np.zeros(4, np.float32),
        "state_std": np.ones(4, np.float32),
        "action_mean": np.zeros(4, np.float32),
        "action_std": np.ones(4, np.float32),
    }
    config = Config()
    controller = MetaWorldController(policy, config, stats, torch.device("cpu"), 4)
    assert run_episode(env, controller, "reach", 42, 10)[:2] == (True, 2)
    assert policy.calls == 1
    assert run_episode(env, controller, "reach", 43, 10)[:2] == (True, 2)
    assert env.last_seed == 43
    assert policy.calls == 2  # Must clear the unused action queue between episodes.
    np.testing.assert_array_equal(render_rgb(env), np.flip(env.render(), (0, 1)))


def test_mt50_task_identity_and_schema_guards():
    definitions = task_definitions()
    assert set(definitions["task_ids"].values()) == set(range(50))
    assert task_language("push-v3") != task_language("push-back-v3")
    with pytest.raises(ValueError, match="requires state_dim"):
        Config(data=DataConfig(dataset="metaworld", flip_vertical=False)).validate()


def test_native_lerobot_matches_hdf5(raw_mt50, mt50_config):
    from dataclasses import replace

    config = mt50_config
    native_config = replace(config.data, directory=str(raw_mt50))
    native = scan_episodes(native_config, 42)
    converted = scan_episodes(config.data, 42)
    stats = compute_stats(native, "metaworld")
    for key, value in compute_stats(converted, "metaworld").items():
        np.testing.assert_array_equal(stats[key], value)
    left = LiberoDataset(native, "train", native_config, config.model, stats)
    right = LiberoDataset(converted, "train", config.data, config.model, stats)
    for i in range(len(left)):
        a, b = left[i], right[i]
        assert a["language"] == b["language"]
        for key in ("images", "state", "actions", "mask"):
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)


def test_native_lerobot_rejects_truncation(raw_mt50):
    (raw_mt50 / "data/chunk-000/file-001.parquet").unlink()
    config = DataConfig(directory=str(raw_mt50), dataset="metaworld", flip_vertical=False)
    with pytest.raises(ValueError, match="Incomplete LeRobot"):
        scan_episodes(config, 42)


def test_native_lerobot_train_resume(raw_mt50, mt50_config):
    from dataclasses import replace

    config = mt50_config
    config.data.directory = str(raw_mt50)
    train(config)
    checkpoint = str(Path(config.train.output_dir) / "checkpoint_1.pt")
    config.train = replace(config.train, output_dir=config.train.output_dir + "_resume")
    train(config, resume=checkpoint)

    original = torch.load(Path(checkpoint).with_name("checkpoint_2.pt"), weights_only=False)
    resumed = torch.load(Path(config.train.output_dir) / "checkpoint_2.pt", weights_only=False)
    for key, value in original["head"].items():
        torch.testing.assert_close(value, resumed["head"][key], rtol=0, atol=0)


def test_native_batched_reads_preserve_order_and_coalesce(raw_mt50, mt50_config, monkeypatch):
    from dataclasses import replace

    from myvla.datasets.lerobot_data import LeRobotReader

    config = mt50_config
    data = replace(config.data, directory=str(raw_mt50))
    episodes = scan_episodes(data, 42)
    stats = compute_stats(episodes, "metaworld")
    dataset = LiberoDataset(episodes, "train", data, config.model, stats)
    indices = [11, 0, 1, 11, 23, 9, 10, 0]
    expected = [dataset[i] for i in indices]
    reads = []
    original = LeRobotReader.read_group

    def tracked(root, segment, images=False):
        if images:
            reads.append((str(root), *segment[:2]))
        return original(root, segment, images)

    monkeypatch.setattr(LeRobotReader, "read_group", staticmethod(tracked))
    actual = dataset.__getitems__(indices)
    assert len(reads) == len(set(reads)) < len(indices)
    for a, b in zip(actual, expected):
        assert a["language"] == b["language"]
        for key in ("images", "state", "actions", "mask"):
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    assert dataset.__getitems__([]) == []
    with pytest.raises(IndexError):
        dataset.__getitems__([len(dataset)])
    # Thread pools and buffers must not be serialized into spawn workers.
    import pickle

    restored = pickle.loads(pickle.dumps(dataset))
    assert restored.lerobot_reader._pool is None
    assert not restored.lerobot_reader.cache
    torch.testing.assert_close(restored[11]["images"], expected[0]["images"])


@pytest.mark.parametrize("context", ["spawn", "fork"])
def test_native_batched_dataloader_workers(raw_mt50, mt50_config, context):
    from dataclasses import replace

    from torch.utils.data import DataLoader

    config = mt50_config
    data = replace(config.data, directory=str(raw_mt50))
    episodes = scan_episodes(data, 42)
    stats = compute_stats(episodes, "metaworld")
    dataset = LiberoDataset(episodes, "train", data, config.model, stats)
    indices = [11, 0, 1, 11, 23, 9, 10, 0]
    # Initialize parent threads first to exercise fork/spawn safety.
    expected = dataset.__getitems__(indices)
    loader = DataLoader(
        dataset, batch_size=4, sampler=indices, num_workers=2, multiprocessing_context=context
    )
    actual = list(loader)
    for i, sample in enumerate(expected):
        batch = actual[i // 4]
        assert batch["language"][i % 4] == sample["language"]
        for key in ("images", "state", "actions", "mask"):
            torch.testing.assert_close(batch[key][i % 4], sample[key], rtol=0, atol=0)


@pytest.mark.parametrize("interrupted", [False, True])
def test_repack_preserves_samples_and_exact_resume(raw_mt50, mt50_config, monkeypatch, interrupted):
    import myvla.datasets.repack_lerobot as module

    config = mt50_config
    config.data.directory = str(raw_mt50)
    train(config)
    run = Path(config.train.output_dir)
    source, output = run / "checkpoint_1.pt", run / "checkpoint_repacked.pt"
    journal = run / "repack.json"
    episodes = scan_episodes(config.data, 42)
    stats = compute_stats(episodes, "metaworld")
    dataset = LiberoDataset(episodes, "train", config.data, config.model, stats)
    expected = dataset.__getitems__(list(range(len(dataset))))
    if interrupted:
        original = module.write_json

        def stop_after_proof(path, value):
            original(path, value)
            if any("new_sha256" in entry for entry in value["files"].values()):
                raise RuntimeError("simulated interruption before replacement")

        with monkeypatch.context() as patch:
            patch.setattr(module, "write_json", stop_after_proof)
            with pytest.raises(RuntimeError, match="simulated interruption"):
                module.repack(source, output, journal)
        assert not output.exists()
    module.repack(source, output, journal)
    after = scan_episodes(config.data, 42)
    rebuilt = LiberoDataset(after, "train", config.data, config.model, stats)
    actual = rebuilt.__getitems__(list(range(len(rebuilt))))
    for a, b in zip(expected, actual):
        assert a["language"] == b["language"]
        for key in ("images", "state", "actions", "mask"):
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    assert json.loads(journal.read_text())["complete"]
    config.train.output_dir += "_repacked"
    train(config, resume=str(output))
    before = torch.load(run / "checkpoint_2.pt", weights_only=True)
    after = torch.load(Path(config.train.output_dir) / "checkpoint_2.pt", weights_only=True)
    for group in ("head", "tiny_backbone"):
        for key, value in before[group].items():
            torch.testing.assert_close(value, after[group][key], rtol=0, atol=0)
