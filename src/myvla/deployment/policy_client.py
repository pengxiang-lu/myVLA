"""myVLA v1 wire protocol. The client needs only Python 3.9+ and NumPy."""
import base64
import json
from urllib.request import Request, urlopen

import numpy as np

VERSION = 1
DEFAULT_URL = "http://127.0.0.1:8000"
# RGB frames use display orientation. State and action units are profile-specific.
PROFILES = {
    "libero": (("front", "wrist"), 8, 7, "osc_pose_delta_gripper_logical"),
    "metaworld": (("front",), 4, 4, "metaworld_xyz_gripper"),
    "robotwin": (("head", "left_wrist", "right_wrist"), 14, 14, "piper_bimanual_qpos"),
}


class PolicyClient:
    def __init__(self, url=DEFAULT_URL, profile=None, timeout=60, *, allow_legacy_base=False):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.info = self._request("/v1/info")
        self.profile = self.info["profile"]
        if self.info["version"] != VERSION or self.profile not in PROFILES:
            raise ValueError("Unsupported policy protocol or profile")
        if profile and self.profile != profile:
            raise ValueError(f"Expected {profile} policy, got {self.profile}")
        if self.profile == "libero":
            frame = self.info["config"]["data"].get("libero_frame", "world")
            if frame != "world" and not (allow_legacy_base and frame == "base"):
                raise ValueError(f"Unsupported LIBERO observation frame for this client: {frame!r}")
        self.cameras, self.state_dim, self.action_dim, space = PROFILES[self.profile]
        if (self.info["cameras"] != list(self.cameras) or self.info["action_space"] != space
                or self.info["state_dim"] != self.state_dim or self.info["action_dim"] != self.action_dim):
            raise ValueError("Server observation/action contract differs from client")

    def _request(self, path, body=None):
        request = Request(self.url + path, headers={"Content-Type": "application/json"},
                          data=None if body is None else json.dumps(body, allow_nan=False).encode())
        with urlopen(request, timeout=self.timeout) as response:
            return json.load(response)

    def predict(self, images, state, instruction, *, seed=None):
        if set(images) != set(self.cameras):
            raise ValueError(f"Expected RGB views {self.cameras}")
        state = np.asarray(state, dtype=np.float32)
        if state.shape != (self.state_dim,) or not np.isfinite(state).all():
            raise ValueError("Invalid policy state")
        encoded = {}
        for name, image in images.items():
            image = np.asarray(image)
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError(f"Expected HWC uint8 RGB for {name}")
            encoded[name] = {"shape": list(image.shape),
                             "rgb": base64.b64encode(image.tobytes()).decode("ascii")}
        reply = self._request("/v1/predict", {
            "version": VERSION, "policy_id": self.info["policy_id"], "profile": self.profile,
            "instruction": instruction, "images": encoded, "state": state.tolist(), "seed": seed,
        })
        if reply["policy_id"] != self.info["policy_id"] or reply["version"] != VERSION:
            raise ValueError("Unexpected policy response")
        actions = np.asarray(reply["actions"], dtype=np.float32)
        if actions.shape != (self.info["chunk_size"], self.action_dim) or not np.isfinite(actions).all():
            raise ValueError("Invalid action chunk")
        return actions
