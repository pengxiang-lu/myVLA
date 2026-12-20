"""MetaWorld v3 RGB/state rollouts, isolated from the LIBERO runtime."""

import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from .benchmark_client import BenchmarkController
from myvla.core.config import from_dict
from myvla.deployment.policy_client import DEFAULT_URL, PolicyClient
from .eval_utils import EvaluationProgress, prepare_eval_output
from myvla.datasets.metaworld_data import task_definitions, task_language
from myvla.core.preprocess import decode_actions, normalize_state, prepare_image
from myvla.training.train import policy_from_checkpoint, resolve_device, seed_everything


def import_metaworld():
    os.environ.setdefault("MUJOCO_GL", "egl")
    try:
        import metaworld
    except ImportError as exc:
        raise RuntimeError(
            "Use the isolated MT50 evaluation environment: "
            "`UV_PROJECT_ENVIRONMENT=.venv-mt50 uv sync --locked --extra mt50`, then "
            "evaluate with `UV_PROJECT_ENVIRONMENT=.venv-mt50 uv run --extra mt50 ...`"
        ) from exc
    return metaworld


def make_env(name, protocol="lerobot", benchmark=None):
    metaworld = import_metaworld()
    mt = benchmark if benchmark is not None else metaworld.MT1(name, seed=42)
    goals = [task for task in mt.train_tasks if task.env_name == name]
    env = mt.train_classes[name](
        render_mode="rgb_array", camera_name="corner2", width=480, height=480
    )
    try:
        env.set_task(goals[0])
        # Match the official LeRobot MetaWorld wrapper's camera, with both-axis flip.
        env.model.cam_pos[2] = [0.75, 0.075, 0.7]
        if protocol == "lerobot":
            env.reset()
            env._freeze_rand_vec = False
            env.seeded_rand_vec = True
        elif protocol != "benchmark":
            raise ValueError("protocol must be lerobot or benchmark")
    except BaseException:
        env.close()
        raise
    return env, goals


def render_rgb(env):
    return np.ascontiguousarray(np.flip(env.render(), (0, 1)))


class MetaWorldController:
    def __init__(self, policy, config, stats, device, execute_steps):
        if not 1 <= execute_steps <= config.model.chunk_size:
            raise ValueError("execute_steps must be in [1, chunk_size]")
        self.policy, self.config, self.stats = policy, config, stats
        self.device, self.execute_steps = device, execute_steps
        self.queue = []

    def reset(self):
        self.queue.clear()

    @torch.no_grad()
    def act(self, obs, env, language):
        if not self.queue:
            # Only gripper xyz and opening; exclude object/goal privileged state.
            state = normalize_state(np.asarray(obs, np.float32)[:4], self.stats)
            image = prepare_image(render_rgb(env), self.config.model.image_size, False)
            pred = self.policy(
                image[None, None].to(self.device),
                torch.from_numpy(state)[None].to(self.device),
                [language],
            )
            actions = decode_actions(pred[0].float().cpu().numpy(), self.stats)
            self.queue = list(actions[: self.execute_steps])
        return self.queue.pop(0)


def run_episode(env, controller, language, seed, horizon=500, on_frame=None):
    if horizon < 1:
        raise ValueError("horizon must be positive")
    controller.reset()
    # MetaWorld 3.0 ignores reset(seed=...), so seed its own RNG explicitly.
    env.seed(seed)
    obs, _ = env.reset(seed=seed)
    total_reward = 0.0
    for step in range(horizon):
        if on_frame:
            on_frame(render_rgb(env))
        obs, reward, terminated, truncated, info = env.step(controller.act(obs, env, language))
        total_reward += float(reward)
        # Success at any step counts, irrespective of terminal reward.
        if bool(info.get("success", False)):
            return True, step + 1, total_reward
        if terminated or truncated:
            break
    return False, step + 1, total_reward


def evaluate_metaworld(
    checkpoint,
    output,
    tasks=None,
    episodes=50,
    device_name="cuda",
    execute_steps=1,
    seed=42,
    horizon=500,
    protocol="lerobot",
    videos=False,
    weights="auto",
):
    if episodes < 1 or not 1 <= horizon <= 500:
        raise ValueError("episodes must be positive; horizon must be in [1,500]")
    if protocol not in {"lerobot", "benchmark"}:
        raise ValueError("protocol must be lerobot or benchmark")
    if protocol == "benchmark" and episodes > 50:
        raise ValueError("Benchmark evaluation has only 50 distinct goal positions per task")
    definitions = task_definitions()
    by_id = {i: name for name, i in definitions["task_ids"].items()}
    task_ids = sorted(by_id) if tasks is None else tasks
    if not task_ids or len(set(task_ids)) != len(task_ids) or not set(task_ids) <= by_id.keys():
        raise ValueError("Select unique task IDs in [0,49]")
    remote = PolicyClient(checkpoint, "metaworld") if str(checkpoint).startswith(("http://", "https://")) else None
    seed_everything(seed)
    if remote:
        payload = remote.info
        config = from_dict(payload["config"])
        device = payload["device"]
        controller = BenchmarkController(remote, execute_steps)
    else:
        device = resolve_device(device_name)
        policy, config, stats, payload = policy_from_checkpoint(checkpoint, device, weights=weights)
        controller = MetaWorldController(policy, config, stats, device, execute_steps)
    if config.data.dataset != "metaworld" or config.model.backend not in {"clip", "siglip"}:
        raise ValueError("MetaWorld benchmark requires a real CLIP/SigLIP MT50 checkpoint")
    out = prepare_eval_output(output, payload["step"], seed, benchmark="metaworld_mt50")
    trained_languages = set(payload["trained_languages"]) if remote else {ep["language"] for ep in payload["manifest"] if ep["split"] == "train"}
    trained_tasks = [name for name in by_id.values() if task_language(name) in trained_languages]
    metaworld = import_metaworld()
    benchmark = metaworld.MT50(seed=seed) if protocol == "benchmark" else None
    result = {
        "suite": "metaworld_mt50",
        "protocol": protocol,
        "checkpoint": payload["checkpoint"] if remote else str(Path(checkpoint).resolve()),
        "checkpoint_step": payload["step"],
        "output_dir": str(out.resolve()),
        "weights": payload["inference_weights"],
        "seed": seed,
        "episodes_per_task": episodes,
        "horizon": horizon,
        "execute_steps": execute_steps,
        "camera": {
            "name": "corner2",
            "position": [0.75, 0.075, 0.7],
            "width": 480,
            "height": 480,
            "flip_both_axes": True,
        },
        "state": "raw_observation[:4]",
        "control": "continuous xyz + gripper [-1,1]",
        "success_criterion": "info.success at any step",
        "tasks": [{"task_id": i, "task": by_id[i]} for i in task_ids],
        "device": str(device),
        "videos": videos,
        "full_mt50": len(task_ids) == 50,
        "training_task_count": len(trained_tasks),
        "training_tasks": trained_tasks,
        "versions": {
            k: version(k)
            for k in ("myvla", "metaworld", "mujoco", "gymnasium", "numpy", "torch", "transformers")
        },
    }
    progress = EvaluationProgress(
        out, checkpoint, payload["config"], result, [by_id[i] for i in task_ids], episodes,
        **({"checkpoint_sha256": payload["checkpoint_sha256"]} if remote else {}),
    )
    video_dir = out / "videos"
    if videos:
        video_dir.mkdir(exist_ok=True)
    for task_id in task_ids:
        name = by_id[task_id]
        if progress.task_done(name):
            continue
        env, goals = make_env(name, protocol, benchmark)
        rng = np.random.default_rng(np.random.SeedSequence([seed, task_id]))
        goal_indices = rng.permutation(len(goals))[:episodes].tolist()
        try:
            for episode in range(episodes):
                if progress.done(name, episode):
                    continue
                episode_seed = seed + 10000 * task_id + episode
                if remote:
                    controller.rng = np.random.default_rng(episode_seed)
                seed_everything(episode_seed)
                goal_index, goal_hash = None, None
                if protocol == "benchmark":
                    goal_index = goal_indices[episode]
                    goal = goals[goal_index]
                    env.set_task(goal)
                    goal_hash = hashlib.sha256(goal.data).hexdigest()
                writer = None
                try:
                    if videos:
                        import imageio.v2 as imageio

                        writer = imageio.get_writer(
                            str(video_dir / f"task{task_id:02d}_episode{episode:03d}.mp4"), fps=80
                        )
                    success, steps, reward = run_episode(
                        env,
                        controller,
                        task_language(name),
                        episode_seed,
                        horizon,
                        on_frame=writer.append_data if writer else None,
                    )
                finally:
                    if writer:
                        writer.close()
                record = {
                    "task_id": task_id,
                    "task": name,
                    "episode": episode,
                    "seed": episode_seed,
                    "goal_index": goal_index,
                    "goal_sha256": goal_hash,
                    "success": success,
                    "steps": steps,
                    "return": reward,
                }
                progress.record(name, episode, success, record)
                print(json.dumps(record), flush=True)
        finally:
            env.close()
    summary = progress.finish()
    print(f"Mean success rate: {summary['total_success_rate']:.3f}")
    return summary
