"""Run a checkpoint as a standalone inference service."""
import argparse
import base64
import hashlib
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import torch

from .policy_client import PROFILES, VERSION
from myvla.core.preprocess import decode_actions, normalize_state, prepare_image
from myvla.training.train import policy_from_checkpoint, resolve_device


class PolicyService:
    def __init__(self, checkpoint, device, weights):
        path = Path(checkpoint).resolve()
        self.device = resolve_device(device)
        self.policy, cfg, self.stats, data = policy_from_checkpoint(
            path, self.device, weights, backbone_root=Path(__file__).resolve().parents[3])
        profile = cfg.data.dataset
        views, state_dim, action_dim, space = PROFILES[profile]
        if (cfg.model.cameras, cfg.model.state_dim, cfg.model.action_dim) != (len(views), state_dim, action_dim):
            raise ValueError("Checkpoint dimensions differ from observation/action contract")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        rows = data.get("manifest", [])
        self.info = dict(version=VERSION, profile=profile, cameras=list(views), action_space=space,
                         action_dim=action_dim, state_dim=state_dim, chunk_size=cfg.model.chunk_size,
                         config=data["config"], step=data["step"], device=str(self.device),
                         checkpoint=str(path), checkpoint_sha256=digest.hexdigest(),
                         inference_weights=data["inference_weights"],
                         policy_id=digest.hexdigest() + ":" + data["inference_weights"],
                         task_names=sorted({Path(row["path"]).parent.name for row in rows if "path" in row}),
                         trained_languages=sorted({r["language"] for r in rows if r.get("split") == "train" and "language" in r}))
        self.image_size = cfg.model.image_size

    @torch.inference_mode()
    def predict(self, request):
        for key in ("version", "profile", "policy_id"):
            if request[key] != self.info[key]:
                raise ValueError(f"Policy {key} mismatch")
        if set(request["images"]) != set(self.info["cameras"]):
            raise ValueError("Incorrect camera views")
        images = []
        for name in self.info["cameras"]:
            frame = request["images"][name]
            h, w, c = frame["shape"]
            if not (type(h) is int and type(w) is int and 0 < h <= 4096 and 0 < w <= 4096 and c == 3):
                raise ValueError("Invalid RGB dimensions")
            rgb = np.frombuffer(base64.b64decode(frame["rgb"], validate=True), np.uint8).reshape(h, w, c)
            images.append(prepare_image(rgb, self.image_size, False))
        state = np.asarray(request["state"], np.float32)
        language = request["instruction"]
        if (state.shape != (self.info["state_dim"],) or not np.isfinite(state).all()
                or not isinstance(language, str) or not language.strip()):
            raise ValueError("Invalid state or instruction")
        seed = request.get("seed")
        if seed is not None:
            if type(seed) is not int or not 0 <= seed < 2**63:
                raise ValueError("Invalid inference seed")
            torch.manual_seed(seed)
        inputs = torch.from_numpy(normalize_state(state, self.stats))[None].to(self.device)
        pred = self.policy(torch.stack(images)[None].to(self.device), inputs, [language])
        actions = decode_actions(pred[0].float().cpu().numpy(), self.stats)
        return dict(version=VERSION, policy_id=self.info["policy_id"], actions=actions.tolist())


class Handler(BaseHTTPRequestHandler):
    def reply(self, value, status=200):
        data = json.dumps(value, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/v1/info":
            return self.send_error(404)
        self.reply(self.server.policy.info)

    def do_POST(self):
        if self.path != "/v1/predict":
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 32 * 1024**2:
                return self.send_error(413)
            result = self.server.policy.predict(json.loads(self.rfile.read(size)))
        except (ValueError, KeyError, TypeError) as exc:
            return self.reply({"error": str(exc)}, 400)
        except RuntimeError as exc:
            return self.reply({"error": str(exc)}, 500)
        self.reply(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--weights", choices=["auto", "raw", "ema"], default="auto")
    args = parser.parse_args()
    policy = PolicyService(args.checkpoint, args.device, args.weights)
    with HTTPServer((args.host, args.port), Handler) as server:
        server.policy = policy
        print(f"Serving {policy.info['profile']} at {server.server_address}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
