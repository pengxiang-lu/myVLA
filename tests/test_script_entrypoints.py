import importlib
from pathlib import Path

import pytest

from myvla.evaluation import evaluate as libero_evaluation
from myvla.evaluation import metaworld_evaluate

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    package = {"train": "training", "evaluate": "evaluation"}.get(name)
    return importlib.import_module(f"myvla.{package}.{name}" if package else f"myvla.{name}")


@pytest.mark.parametrize("override", [None, "outputs/train/continued"])
def test_resume_uses_relocated_checkpoint_directory(monkeypatch, tmp_path, override):
    script = load_script("train")
    config = script.load_config(ROOT / "configs/libero_spatial/train_cfg_clip_reg_frozen_f0.yaml").to_dict()
    config["train"]["output_dir"] = "runs/old_location"
    config["train"]["save_every"] = 1000
    monkeypatch.setattr(script, "load_checkpoint", lambda _: {"config": config})
    captured = []
    monkeypatch.setattr(script, "train", lambda config, **kw: captured.append(config))
    monkeypatch.chdir(tmp_path)
    args = ["--resume", "outputs/train/libero_spatial_clip_reg_frozen_f0/latest.pt"]
    if override is not None:
        args.extend(["--output-dir", override])
    script.main(args)
    assert captured[0].train.output_dir == (override or "outputs/train/libero_spatial_clip_reg_frozen_f0")
    assert captured[0].train.save_every == 1000


@pytest.mark.parametrize("entrypoint", ["train", "cli"])
@pytest.mark.parametrize("save_every", [None, 4000])
def test_resume_preserves_checkpoint_interval_unless_overridden(
    monkeypatch, entrypoint, save_every,
):
    script = load_script(entrypoint)
    training = load_script("train")
    config = training.load_config(ROOT / "configs/libero_all/train_cfg_clip_reg.yaml").to_dict()
    config["train"]["save_every"] = 8000
    monkeypatch.setattr(training, "load_checkpoint", lambda _: {"config": config})
    captured = []
    monkeypatch.setattr(script, "train", lambda config, **kw: captured.append(config))
    args = ["--resume", "outputs/train/libero_all_clip_reg/checkpoint_16000.pt"]
    if save_every is not None:
        args.extend(["--save-every", str(save_every)])
    script.main((["train"] if entrypoint == "cli" else []) + args)
    assert captured[0].train.save_every == (8000 if save_every is None else save_every)
    expected = dict(config["train"], save_every=captured[0].train.save_every,
                    output_dir="outputs/train/libero_all_clip_reg")
    assert vars(captured[0].train) == expected


def test_train_script_from_another_directory(monkeypatch, tmp_path):
    script = load_script("train")
    captured = []
    monkeypatch.setattr(script, "train", lambda config, **kw: captured.append(config.validate()))
    monkeypatch.chdir(tmp_path)
    script.main(
        [
            "--config",
            "configs/libero_spatial/train_cfg_clip_reg_frozen_f6.yaml",
            "--dataset",
            "metaworld",
            "--steps",
            "7",
            "--data-dir",
            "data/custom_mt50",
            "--output-dir",
            "outputs/train/custom_mt50",
        ]
    )
    config = captured[0]
    assert Path.cwd() == ROOT
    assert config.model.fusion_layers == 6
    assert config.data.dataset == "metaworld"
    assert config.data.directory == "data/custom_mt50"
    assert config.train.steps == 7
    assert config.train.output_dir == "outputs/train/custom_mt50"


@pytest.mark.parametrize(
    "dataset,episodes,execute,horizon",
    [
        ("libero", 10, 12, None),
        ("metaworld", 50, 1, 500),
    ],
)
def test_evaluation_script_selects_checkpoint_dataset(
    monkeypatch,
    tmp_path,
    dataset,
    episodes,
    execute,
    horizon,
):
    script = load_script("evaluate")
    monkeypatch.setattr(
        script, "load_checkpoint", lambda _: {"config": {"data": {"dataset": dataset}}}
    )
    captured = []
    target, name = (
        (metaworld_evaluate, "evaluate_metaworld")
        if dataset == "metaworld"
        else (libero_evaluation, "evaluate")
    )
    monkeypatch.setattr(target, name, lambda **kw: captured.append(kw))
    monkeypatch.chdir(tmp_path)
    script.main(
        ["--checkpoint", "outputs/train/check/best.pt", "--output-dir", "outputs/eval/check"]
    )
    args = captured[0]
    assert Path.cwd() == ROOT
    assert args["episodes"] == episodes
    assert args["execute_steps"] == execute
    assert args["horizon"] == horizon
    if dataset == "metaworld":
        assert args["protocol"] == "lerobot"
    else:
        assert args["suite"] == "libero_spatial"


@pytest.mark.parametrize("video_flag", ["--video", "--videos"])
def test_evaluation_script_preserves_explicit_options(monkeypatch, tmp_path, video_flag):
    script = load_script("evaluate")
    monkeypatch.setattr(
        script, "load_checkpoint", lambda _: {"config": {"data": {"dataset": "metaworld"}}}
    )
    captured = []
    monkeypatch.setattr(metaworld_evaluate, "evaluate_metaworld", lambda **kw: captured.append(kw))
    monkeypatch.chdir(tmp_path)
    script.main(
        [
            "--checkpoint",
            "best.pt",
            "--output-dir",
            "eval",
            "--dataset",
            "metaworld",
            "--episodes",
            "2",
            "--execute-steps",
            "3",
            "--horizon",
            "80",
            "--tasks",
            "0",
            "1",
            "--protocol",
            "benchmark",
            video_flag,
            "--device",
            "cpu",
            "--seed",
            "7",
        ]
    )
    args = captured[0]
    assert args["episodes"] == 2 and args["execute_steps"] == 3 and args["horizon"] == 80
    assert args["tasks"] == [0, 1] and args["seed"] == 7
    assert args["protocol"] == "benchmark" and args["videos"] and args["device_name"] == "cpu"


@pytest.mark.parametrize(
    "options",
    [
        ["--dataset", "libero"],
        ["--suite", "libero_spatial"],
        ["--suite", "libero_all"],
        ["--libero-root", "/tmp/libero"],
    ],
)
def test_evaluation_script_rejects_wrong_dataset_options(monkeypatch, tmp_path, options):
    script = load_script("evaluate")
    monkeypatch.setattr(
        script, "load_checkpoint", lambda _: {"config": {"data": {"dataset": "metaworld"}}}
    )
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        script.main(["--checkpoint", "best.pt", "--output-dir", "eval", *options])
    assert exc.value.code == 2


@pytest.mark.parametrize("entrypoint", ["evaluate", "cli"])
def test_evaluation_entrypoints_support_all_suites(monkeypatch, entrypoint):
    script = load_script(entrypoint)
    monkeypatch.setattr(
        libero_evaluation, "load_checkpoint", lambda _: {"config": {"data": {"dataset": "libero"}}}
    )
    captured = []

    def evaluate(checkpoint, suite, *args, **kwargs):
        captured.append((checkpoint, suite))

    monkeypatch.setattr(libero_evaluation, "evaluate", evaluate)
    args = ["--checkpoint", "best.pt", "--output-dir", "eval", "--suite", "libero_all"]
    script.main((["eval"] if entrypoint == "cli" else []) + args)
    assert captured == [("best.pt", "libero_all")]


@pytest.mark.parametrize("entrypoint", ["evaluate", "cli"])
def test_evaluation_entrypoints_reject_libero_90(entrypoint):
    script = load_script(entrypoint)
    args = ["--checkpoint", "missing.pt", "--output-dir", "eval", "--suite", "libero_90"]
    with pytest.raises(SystemExit) as exc:
        script.main((["eval"] if entrypoint == "cli" else []) + args)
    assert exc.value.code == 2
