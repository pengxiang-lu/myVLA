"""Run the local RoboTwin evaluator from myVLA's closed-loop evaluation entry point."""

import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from .eval_utils import atomic_write, prepare_eval_output

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_ROOT = PROJECT_ROOT / "configs" / "robotwin_piper"


def evaluate_robotwin(
    *, checkpoint, checkpoint_step, chunk_size, task_names, tasks, episodes,
    execute_steps, device, weights, seed, output, robotwin_root, robotwin_python,
):
    tasks = tasks or task_names
    episodes = 100 if episodes is None else episodes
    execute_steps = 4 if execute_steps is None else execute_steps
    if not tasks or len(tasks) != len(set(tasks)) or set(tasks) - set(task_names):
        raise ValueError("Select unique RoboTwin task names from the checkpoint's training manifest")
    if episodes < 1 or not 1 <= execute_steps <= chunk_size:
        raise ValueError("episodes must be positive and execute_steps must be in [1, chunk_size]")

    root = Path(robotwin_root or PROJECT_ROOT.parent / "RoboTwin-2.0.0").resolve()
    runner = root / "script" / "eval_policy.py"
    if not runner.is_file():
        raise FileNotFoundError(f"RoboTwin evaluator not found: {runner}")
    if robotwin_python:
        # Keep a virtualenv's Python symlink inside its environment.
        python = [str(Path(robotwin_python).absolute())]
    else:
        conda = shutil.which("conda")
        if not conda:
            raise FileNotFoundError("conda not found; pass --robotwin-python /path/to/python")
        python = [conda, "run", "--no-capture-output", "-n", "robotwin", "python"]

    scene_source = CONFIG_ROOT / "piper_clean.yml"
    scene = root / "task_config" / scene_source.name
    scene_config = yaml.safe_load(scene_source.read_text())
    if scene.exists():
        if yaml.safe_load(scene.read_text()) != scene_config:
            raise ValueError(f"RoboTwin scene differs from the myVLA PiPER clean config: {scene}")
    else:
        shutil.copyfile(scene_source, scene)

    from myvla.deployment.policy_client import PolicyClient
    remote = PolicyClient(checkpoint, "robotwin") if str(checkpoint).startswith(("http://", "https://")) else None
    if not remote:
        checkpoint = Path(checkpoint).resolve()
    out = prepare_eval_output(output, checkpoint_step, seed, benchmark="robotwin_piper").resolve()
    settings = yaml.safe_load((CONFIG_ROOT / "deploy_policy.yml").read_text())
    settings.update(
        checkpoint=str(checkpoint), device=device, weights=weights,
        seed=seed, execute_steps=execute_steps,
    )
    # The local RoboTwin runner writes a separate progress file for each task.
    # Guard the complete set of results against mixing incompatible runs.
    if remote:
        settings["policy_url"] = str(checkpoint)
        settings["policy_id"] = remote.info["policy_id"]
    stat = None if remote else checkpoint.stat()
    identity = {
        **({"policy_id": remote.info["policy_id"]} if remote else
           {"checkpoint_size": stat.st_size, "checkpoint_mtime_ns": stat.st_mtime_ns}),
        "episodes_per_task": episodes, "tasks": tasks, "robotwin_root": str(root),
        "settings": settings, "scene_config": scene_config,
    }
    progress = out / "progress.json"
    if progress.exists():
        previous = json.loads(progress.read_text())
        prior_settings = previous.get("settings", {})
        if prior_settings.get("ckpt_setting") == "myvla_v4" and settings["ckpt_setting"] == "myvla_clip_joint_reg":
            prior_settings["ckpt_setting"] = settings["ckpt_setting"]
        prior_path = prior_settings.get("checkpoint")
        if not remote and prior_path and Path(prior_path).is_file() and checkpoint.samefile(prior_path):
            prior_settings["checkpoint"] = str(checkpoint)
        if previous != identity:
            raise ValueError(f"RoboTwin evaluation settings changed; choose a new --output-dir: {out}")
    else:
        atomic_write(progress, json.dumps(identity, indent=2))

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (
        str(PROJECT_ROOT / "src"), env.get("PYTHONPATH"),
    )))
    env["ROBOTWIN_TEST_NUM"] = str(episodes)
    rates = {}
    with TemporaryDirectory(prefix="myvla-robotwin-") as tmp:
        deploy = Path(tmp) / "deploy.yml"
        for task in tasks:
            progress_path = out / task / "progress.json"
            data = json.loads(progress_path.read_text()) if progress_path.exists() else {}
            if data.get("completed") != episodes:
                task_settings = dict(settings, task_name=task)
                deploy.write_text(yaml.safe_dump(task_settings))
                subprocess.run(
                    [*python, "-u", str(runner), "--config", str(deploy)],
                    cwd=root, env=dict(env, ROBOTWIN_RESUME_FILE=str(progress_path)), check=True,
                )
                if not progress_path.is_file():
                    raise RuntimeError("Use the local RoboTwin evaluator with ROBOTWIN_RESUME_FILE support")
                data = json.loads(progress_path.read_text())
            successes = data.get("successes")
            if data.get("completed") != episodes or not isinstance(successes, int) or not 0 <= successes <= episodes:
                raise ValueError(f"Incomplete or invalid RoboTwin result: {progress_path}")
            rates[task] = successes / episodes

    result = {"success_rate": rates, "total_success_rate": round(sum(rates.values()) / len(rates), 4)}
    atomic_write(out / "log.json", json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    return result
