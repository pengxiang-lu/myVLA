"""Policy hooks for the RoboTwin 2.0.0 script/eval_policy.py runner."""

from pathlib import Path

import numpy as np


def get_model(args):
    if args.get("policy_url"):
        from myvla.deployment.policy_client import PolicyClient
        client = PolicyClient(args["policy_url"], "robotwin")
        steps = int(args.get("execute_steps", 4))
        if (args["left_arm_dim"], args["right_arm_dim"]) != (6, 6) or not 1 <= steps <= client.info["chunk_size"]:
            raise ValueError("Incompatible RoboTwin configuration")
        if client.info["policy_id"] != args["policy_id"]:
            raise ValueError("Server checkpoint changed")
        return client, steps
    from myvla.training.train import policy_from_checkpoint, resolve_device
    device = resolve_device(args.get("device", "cuda"))
    policy, config, stats, _ = policy_from_checkpoint(
        args["checkpoint"], device, weights=args.get("weights", "auto"),
        backbone_root=Path(__file__).resolve().parents[3],
    )
    if config.data.dataset != "robotwin":
        raise ValueError("RoboTwin evaluation requires a clip_joint_reg PiPER checkpoint")
    if (args["left_arm_dim"], args["right_arm_dim"]) != (6, 6):
        raise ValueError("clip_joint_reg PiPER requires two six-joint arms")
    steps = int(args.get("execute_steps", 4))
    if not 1 <= steps <= config.model.chunk_size:
        raise ValueError("execute_steps must be in [1, chunk_size]")
    return policy, config, stats, device, steps


def eval(task_env, model, observation):
    if len(model) == 2:
        client, steps = model
        images = {role: observation["observation"][key]["rgb"] for role, key in
                  zip(client.cameras, ("head_camera", "left_camera", "right_camera"))}
        actions = client.predict(images, observation["joint_action"]["vector"],
                                 task_env.get_instruction())[:steps]
    else:
        import torch
        from myvla.core.preprocess import decode_actions, normalize_state
        from myvla.datasets.robotwin_data import camera_images

        policy, config, stats, device, execute_steps = model
        images = camera_images(observation["observation"], config.model.image_size)
        qpos = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
        if qpos.shape != (14,) or not np.isfinite(qpos).all():
            raise ValueError("Expected a finite 14-dimensional PiPER state")
        state = normalize_state(qpos, stats)
        with torch.inference_mode():
            prediction = policy(
                images[None].to(device),
                torch.from_numpy(state)[None].to(device),
                [task_env.get_instruction()],
            )
        actions = decode_actions(prediction[0, :execute_steps].float().cpu().numpy(), stats)
    for action in actions:
        if task_env.eval_success or task_env.take_action_cnt >= task_env.step_lim:
            break
        task_env.take_action(action, action_type="qpos")


def reset_model(model):
    # Action chunks are consumed within eval(); there is no state across rollouts.
    pass
