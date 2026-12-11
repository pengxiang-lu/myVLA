"""Convert simulator observations to the shared policy contract."""
import numpy as np

from myvla.core.preprocess import state_from_observation


class BenchmarkController:
    def __init__(self, client, execute_steps):
        if not 1 <= execute_steps <= client.info["chunk_size"]:
            raise ValueError("execute_steps must be in [1, chunk_size]")
        self.client = client
        self.execute_steps = execute_steps
        self.queue = []
        self.base_frame = (
            client.profile == "libero"
            and client.info["config"]["data"].get("libero_frame") == "base"
        )
        self.base_origin = None
        self.rng = np.random.default_rng(42)

    def reset(self):
        self.queue.clear()

    def act(self, obs, *args):
        if not self.queue:
            language = args[-1]
            if self.client.profile == "libero":
                images = {"front": obs["agentview_image"], "wrist": obs["robot0_eye_in_hand_image"]}
                if self.client.info["config"]["data"].get("flip_vertical", True):
                    images = {key: rgb[::-1] for key, rgb in images.items()}
                state = state_from_observation(obs, self.base_origin)
            else:
                from .metaworld_evaluate import render_rgb
                images = {"front": render_rgb(args[0])}
                state = np.asarray(obs)[:4]
            chunk = self.client.predict(images, state, language, seed=int(self.rng.integers(2**62)))
            self.queue.extend(chunk[:self.execute_steps])
        return self.queue.pop(0)
