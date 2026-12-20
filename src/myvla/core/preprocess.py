"""The same image, state and action conventions are used offline and online."""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073])[:, None, None]
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711])[:, None, None]


def _random_rotate(x, degrees):
    """Rotate each view independently with probability 0.5, in pixel coordinates."""
    n, _, height, width = x.shape
    apply = torch.rand(n, device=x.device) < 0.5
    angle = torch.deg2rad(torch.empty(n, device=x.device).uniform_(-degrees, degrees))
    cos, sin = angle.cos(), angle.sin()
    theta = torch.zeros(n, 2, 3, device=x.device)
    theta[:, 0, 0] = theta[:, 1, 1] = cos
    theta[:, 0, 1] = -sin * (height / width)
    theta[:, 1, 0] = sin * (width / height)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    # Sample in RGB so that zero padding means black before CLIP normalization.
    mean, std = CLIP_MEAN.to(x.device), CLIP_STD.to(x.device)
    rgb = x.float() * std + mean
    rotated = F.grid_sample(rgb, grid, mode="bicubic", padding_mode="zeros", align_corners=False)
    result = ((rotated.clamp(0, 1) - mean) / std).to(x.dtype)
    return torch.where(apply[:, None, None, None], result, x)


def augment_images(images, shift=0, color_jitter=0.0, crop_min_area=1.0, rotation_deg=0.0):
    """Training-only crops, shifts, rotations and color jitter on normalized images, using torch RNG.

    Run in the training process after device transfer, so checkpoint RNG restoration
    also restores augmentation without depending on DataLoader worker prefetch.
    Small optical-axis rotations perturb the images only, not world-frame actions.
    """
    if shift == 0 and color_jitter == 0 and crop_min_area == 1 and rotation_deg == 0:
        return images
    shape = images.shape
    x = images.flatten(0, 1)
    n, channels, height, width = x.shape
    if crop_min_area < 1:
        # Sample area uniformly and keep aspect ratio for each camera image.
        scale = torch.empty(n, device=x.device).uniform_(crop_min_area, 1).sqrt()
        theta = torch.zeros(n, 2, 3, device=x.device)
        theta[:, 0, 0] = theta[:, 1, 1] = scale
        theta[:, :, 2] = (torch.rand(n, 2, device=x.device) * 2 - 1) * (1 - scale[:, None])
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x.float(), grid, padding_mode="border", align_corners=False).to(x.dtype)
    if shift:
        padded = F.pad(x, (shift, shift, shift, shift), mode="replicate")
        offsets = torch.randint(2 * shift + 1, (n, 2), device=x.device)
        rows = torch.arange(height, device=x.device)[None, :] + offsets[:, :1]
        cols = torch.arange(width, device=x.device)[None, :] + offsets[:, 1:]
        x = padded.gather(2, rows[:, None, :, None].expand(n, channels, height, width + 2 * shift))
        x = x.gather(3, cols[:, None, None, :].expand(n, channels, height, width))
    if rotation_deg:
        x = _random_rotate(x, rotation_deg)
    if color_jitter:
        mean, std = CLIP_MEAN.to(x), CLIP_STD.to(x)
        x = x * std + mean
        factors = 1 + color_jitter * (2 * torch.rand(n, 2, 1, 1, 1, device=x.device) - 1)
        center = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - center) * factors[:, 0] + center) * factors[:, 1]
        x = (x.clamp(0, 1) - mean) / std
    return x.reshape(shape)


def prepare_image(image, size, flip_vertical):
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
        raise ValueError(f"Expected RGB uint8 HWC, got {image.shape}/{image.dtype}")
    if flip_vertical:
        image = image[::-1]
    # LIBERO cameras are square. Explicit resize avoids hidden center-crop differences.
    image = Image.fromarray(np.ascontiguousarray(image)).resize(
        (size, size), Image.Resampling.BICUBIC
    )
    tensor = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float() / 255
    return (tensor - CLIP_MEAN) / CLIP_STD


def quat_to_axis_angle(quat):
    """Match robosuite 1.4 quat2axisangle (xyzw), including its sign convention."""
    quat = np.asarray(quat, dtype=np.float64).copy()
    quat[3] = np.clip(quat[3], -1, 1)
    den = np.sqrt(1 - quat[3] ** 2)
    if np.isclose(den, 0, atol=1e-12, rtol=0):
        return np.zeros(3, dtype=np.float32)
    return (quat[:3] * 2 * np.arccos(quat[3]) / den).astype(np.float32)


def state_from_observation(obs, base_origin=None):
    position = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
    if base_origin is not None:
        position = position - np.asarray(base_origin, dtype=np.float32)
    return np.concatenate(
        [
            position,
            quat_to_axis_angle(obs["robot0_eef_quat"]),
            obs["robot0_gripper_qpos"],
        ]
    ).astype(np.float32)


def normalize_state(state, stats):
    return (np.asarray(state, np.float32) - stats["state_mean"]) / stats["state_std"]


def normalize_actions(actions, stats):
    result = np.asarray(actions, np.float32).copy()
    if len(stats["action_mean"]) in (4, 14):
        return (result - stats["action_mean"]) / stats["action_std"]
    result[..., :6] = (result[..., :6] - stats["action_mean"]) / stats["action_std"]
    # LIBERO Panda convention: negative=open, positive=close. Do not invert at rollout.
    result[..., 6] = (result[..., 6] > 0).astype(np.float32)
    return result


def decode_actions(predictions, stats):
    result = np.asarray(predictions, np.float32).copy()
    dim = len(stats["action_mean"])
    if dim in (4, 14):
        result = result * stats["action_std"] + stats["action_mean"]
    else:
        result[..., :6] = result[..., :6] * stats["action_std"] + stats["action_mean"]
        result[..., 6] = np.where(result[..., 6] >= 0, 1, -1)  # logit threshold
    if not np.isfinite(result).all():
        raise ValueError("Non-finite actions; rollout stopped")
    if dim == 14:
        result[..., [6, 13]] = np.clip(result[..., [6, 13]], 0, 1)
        return result
    return np.clip(result, -1, 1)
