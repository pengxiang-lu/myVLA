import argparse
import json
import math
import os
import random
import signal
import sys
import threading
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

# Support both package imports and `uv run src/myvla/train.py`.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "myvla"

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Sampler

from .config import from_dict, load_config
from .data import RobotDataset, compute_stats, manifest, scan_episodes
from .ema import HeadEMA
from .model import Policy
from .preprocess import augment_images


def training_log_path(directory):
    """Rename legacy logs when resuming without discarding their history."""
    directory = Path(directory)
    path, legacy = directory / "log.jsonl", directory / "metrics.jsonl"
    if legacy.exists():
        if path.exists():
            raise FileExistsError(f"Both log.jsonl and metrics.jsonl exist in {directory}")
        legacy.rename(path)
    return path


def plot_loss(directory):
    # Colab exports an inline backend that may be absent in the training venv.
    # Select the file-only backend before importing matplotlib, which validates it.
    os.environ["MPLBACKEND"] = "Agg"
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    directory = Path(directory)
    rows = []
    for line in training_log_path(directory).read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if not rows:
        raise ValueError("No training metrics to plot")
    fig = Figure(figsize=(10, 5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    train = [r for r in rows if "loss" in r]
    ax.plot([r["step"] for r in train], [r["loss"] for r in train],
            color="#9bbbd5", linewidth=1, label="Train loss (logged batches)")
    ax.set(title=directory.name, xlabel="Optimizer step", ylabel="Action loss")
    ax.grid(alpha=0.2)
    ax.legend()
    output = directory / "loss_curve.png"
    fig.savefig(output, dpi=160)
    return output


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name):
    device = torch.device(name)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("This baseline supports cpu and cuda devices")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Run `myvla doctor`; use CPU only for smoke tests.")
    return device


def amp_context(device, precision):
    if precision == "fp32":
        return nullcontext()
    return torch.autocast(
        device.type, dtype={"fp16": torch.float16, "bf16": torch.bfloat16}[precision]
    )


class StepSampler(Sampler):
    """Uniform frames with replacement; deterministic across checkpoint restarts/prefetch."""

    def __init__(self, n, batch_size, accumulation, start, stop, seed):
        self.n, self.batch_size, self.accumulation = n, batch_size, accumulation
        self.start, self.stop, self.seed = start, stop, seed

    def __len__(self):
        return (self.stop - self.start) * self.accumulation * self.batch_size

    def __iter__(self):
        for micro in range(self.start * self.accumulation, self.stop * self.accumulation):
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, micro]))
            yield from rng.integers(self.n, size=self.batch_size).tolist()


def move_batch(batch, device):
    return {
        k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }


def rng_state():
    state = np.random.get_state()
    return {
        "torch": torch.get_rng_state(),
        "python": random.getstate(),
        "numpy": [state[0], state[1].tolist(), state[2], state[3], state[4]],
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state):
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(
    path, policy, optimizer, scheduler, scaler, config, stats, episodes, step, ema=None,
    lr_schedule_steps=None,
):
    payload = {
        "format_version": 1,
        "config": config.to_dict(),
        "step": step,
        "stats": {k: v.tolist() for k, v in stats.items()},
        "manifest": manifest(episodes),
        "head": policy.head.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "rng": rng_state(),
        "lr_schedule_steps": (
            config.train.steps if lr_schedule_steps is None else lr_schedule_steps
        ),
    }
    if ema is not None:
        payload["ema_head"] = ema.module.state_dict()
        payload["ema_updates"] = ema.updates
        if ema.vision is not None:
            payload["ema_vision"] = ema.vision.state_dict()
    if config.model.train_vision_encoder:
        payload["vision"] = policy.backbone.clip.vision_model.state_dict()
    # Real CLIP is referenced by pinned revision; random smoke weights must be retained.
    if config.model.backend == "tiny":
        payload["tiny_backbone"] = policy.backbone.state_dict()
    temp = Path(str(path) + ".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def load_checkpoint(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format")
    return payload


def checkpoint_head(payload, weights="auto"):
    if weights not in {"auto", "raw", "ema"}:
        raise ValueError("weights must be auto, raw or ema")
    selected = "ema" if weights == "auto" and "ema_head" in payload else weights
    if selected == "ema":
        if "ema_head" not in payload:
            raise ValueError("Checkpoint has no EMA weights; use --weights raw or auto")
        return payload["ema_head"], "ema"
    return payload["head"], "raw"


def load_visual_weights(policy, payload, weights):
    if policy.backbone.train_vision_encoder:
        key = "ema_vision" if weights == "ema" else "vision"
        if key not in payload:
            raise ValueError(f"Trainable visual encoder checkpoint is missing {key}")
        policy.backbone.clip.vision_model.load_state_dict(payload[key], strict=True)


def policy_from_checkpoint(path, device, weights="auto", *, backbone_root=None):
    payload = load_checkpoint(path)
    config = from_dict(payload["config"])
    if backbone_root is not None:
        local_backbone = Path(backbone_root) / config.model.backbone
        if local_backbone.is_dir():
            config.model.backbone = str(local_backbone.resolve())
    policy = Policy(config.model)
    head, selected = checkpoint_head(payload, weights)
    policy.head.load_state_dict(head, strict=True)
    payload["inference_weights"] = selected
    if config.model.backend == "tiny":
        policy.backbone.load_state_dict(payload["tiny_backbone"], strict=True)
    load_visual_weights(policy, payload, selected)
    policy.to(device).eval()
    stats = {k: np.asarray(v, np.float32) for k, v in payload["stats"].items()}
    return policy, config, stats, payload


RENAMED_DATA_DIRS = {
    "metaworld_mt50_raw": "metaworld_mt50",
    "robotwin_piper_prepared": "robotwin_piper_clean",
    "robotwin_piper": "robotwin_piper_clean",
}


def training_data_path(path, data_root):
    path = Path(path).resolve()
    root = Path(data_root).resolve()
    if path.is_relative_to(root):
        relative = path.relative_to(root)
        if relative.parts and relative.parts[0] in RENAMED_DATA_DIRS:
            old, *tail = relative.parts
            new = root / RENAMED_DATA_DIRS[old]
            # Redirect retired names, not a separate dataset still present there.
            if not (root / old).exists() and new.is_dir():
                return new.joinpath(*tail)
    return path


def normalize_training_data_directory(config):
    datasets = {"metaworld": "metaworld_mt50", "robotwin": "robotwin_piper_clean"}
    name = datasets.get(config.data.dataset)
    if name is None:
        return
    root = PROJECT_ROOT / "data"
    directory = training_data_path(config.data.directory, root)
    if directory == (root / name).resolve():
        config.data.directory = str(directory)


def training_manifest(episodes):
    """Normalize symlinks and 100 ns timestamp precision used by shared filesystems."""
    root = PROJECT_ROOT / "data"
    return [
        dict(
            episode, split="train", path=str(training_data_path(episode["path"], root)),
            file_mtime_ns=episode["file_mtime_ns"] // 100 * 100,
        )
        for episode in episodes
    ]


@contextmanager
def training_stop_request():
    """Defer process termination until model and optimizer states are consistent."""
    request = []
    previous = {}

    def stop(signum, frame):
        if not request:
            request.append(signum)

    try:
        if threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGINT, signal.SIGTERM):
                previous[signum] = signal.getsignal(signum)
                signal.signal(signum, stop)
        yield request
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


def initialize_training_worker(worker_id):
    # Terminal Ctrl+C reaches the whole foreground process group. Only the trainer
    # should handle it; workers must finish supplying the current optimizer step.
    # Keep SIGTERM unchanged so DataLoader can terminate workers during cleanup.
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def train(config, resume=None, init_checkpoint=None):
    normalize_training_data_directory(config)
    config.validate()
    if resume and init_checkpoint:
        raise ValueError("Use either resume or init_checkpoint, not both")
    t = config.train
    device = resolve_device(t.device)
    t.gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    if device.type == "cpu" and t.precision != "fp32":
        raise ValueError("CPU runs require precision=fp32")
    if device.type == "cuda" and t.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This GPU does not support BF16; choose fp16")
    out = Path(t.output_dir)
    if not resume and (
        any(
            (out / name).exists()
            for name in ("latest.pt", "best.pt", "log.jsonl", "metrics.jsonl")
        )
        or any(out.glob("checkpoint_*.pt"))
    ):
        raise FileExistsError(f"Existing run: {out}; use --resume or a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(t.seed)
    episodes = scan_episodes(config.data, t.seed)
    saved = load_checkpoint(resume) if resume else None
    initial = load_checkpoint(init_checkpoint) if init_checkpoint else None
    adding_fusion = False
    adapting_piper = False
    lr_schedule_steps = t.steps
    if initial:
        old = from_dict(initial["config"])
        normalize_training_data_directory(old)
        config.model.revision = old.model.revision
        adapting_piper = (
            config.data.dataset == "robotwin"
            and old.data.dataset == "libero"
            and old.model.backend == "clip"
            and old.model.action_head == "regression"
            and old.model.fusion_layers == 6
            and old.model.train_vision_encoder
        )
        adding_fusion = old.model.fusion_layers == 0 and config.model.fusion_layers > 0
        if adding_fusion:
            old.model.fusion_layers = config.model.fusion_layers
        if adapting_piper:
            for name in ("state_dim", "action_dim", "cameras"):
                setattr(old.model, name, getattr(config.model, name))
        if (
            old.model != config.model
            or (not adapting_piper and (
                old.data != config.data
                or training_manifest(initial["manifest"]) != training_manifest(manifest(episodes))
            ))
        ):
            raise ValueError("Initialization requires the same model and dataset")
    if saved:
        old = from_dict(saved["config"])
        normalize_training_data_directory(old)
        # Extend the stopping step while preserving the original learning-rate horizon.
        lr_schedule_steps = saved.get("lr_schedule_steps", old.train.steps)
        if t.steps < old.train.steps:
            raise ValueError("Resume cannot reduce the configured training steps")
        old.train.steps = t.steps
        # Operational settings can change without changing optimization.
        for key in ("output_dir", "device", "gpu_name", "workers", "log_every", "save_every"):
            setattr(old.train, key, getattr(t, key))
        # Accept a requested branch only if the rest matches; load the saved immutable commit.
        config.model.revision = old.model.revision
        if (
            old.to_dict() != config.to_dict()
            or training_manifest(saved["manifest"]) != training_manifest(manifest(episodes))
        ):
            raise ValueError("Resume config/data differs from checkpoint; start a new run")
    source = saved if saved is not None else (None if adapting_piper else initial)
    # Keep the checkpoint's normalization when adding formerly held-out trajectories.
    stats = (
        {k: np.asarray(v, np.float32) for k, v in source["stats"].items()}
        if source is not None
        else compute_stats(episodes, config.data.dataset)
    )
    dataset = RobotDataset(episodes, "train", config.data, config.model, stats)
    policy = Policy(config.model).to(device)
    if initial:
        initial_head, initial_weights = checkpoint_head(initial)
        reset_keys = {"state_proj.0.weight", "state_proj.0.bias", "output.weight",
                      "output.bias", "camera_embedding"} if adapting_piper else set()
        if adapting_piper:
            initial_head = {k: v for k, v in initial_head.items() if k not in reset_keys}
        incompatible = policy.head.load_state_dict(initial_head, strict=not (adding_fusion or adapting_piper))
        if adapting_piper and (
            incompatible.unexpected_keys or set(incompatible.missing_keys) != reset_keys
        ):
            raise ValueError("Unexpected keys when initializing the PiPER action head")
        if adding_fusion and (
            incompatible.unexpected_keys
            or any(not key.startswith("fusion.") for key in incompatible.missing_keys)
        ):
            raise ValueError("Unexpected keys when initializing fusion")
        if config.model.backend == "tiny":
            policy.backbone.load_state_dict(initial["tiny_backbone"], strict=True)
        load_visual_weights(policy, initial, initial_weights)
        (out / "initialization.json").write_text(
            json.dumps(
                {
                    "checkpoint": str(Path(init_checkpoint).resolve()),
                    "checkpoint_step": initial["step"],
                    "optimizer_reset": True,
                    "weights": initial_weights,
                    "added_fusion_layers": config.model.fusion_layers if adding_fusion else 0,
                    **({"reinitialized_head_keys": sorted(reset_keys)} if adapting_piper else {}),
                },
                indent=2,
            )
        )
    trainable = [p for p in policy.parameters() if p.requires_grad]
    groups = [{"params": list(policy.head.parameters())}]
    if config.model.train_vision_encoder:
        groups.append({
            "params": list(policy.backbone.clip.vision_model.parameters()),
            "lr": t.vision_lr if t.vision_lr is not None else t.lr,
        })
    optimizer = torch.optim.AdamW(groups, lr=t.lr, weight_decay=t.weight_decay)

    def lr_scale(step):
        if step < t.warmup_steps:
            return (step + 1) / max(t.warmup_steps, 1)
        progress = min(1, (step - t.warmup_steps) / max(1, lr_schedule_steps - t.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and t.precision == "fp16")
    start = 0
    if saved:
        policy.head.load_state_dict(saved["head"])
        if config.model.backend == "tiny":
            policy.backbone.load_state_dict(saved["tiny_backbone"])
        load_visual_weights(policy, saved, "raw")
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        start = saved["step"]
    vision = policy.backbone.clip.vision_model if config.model.train_vision_encoder else None
    ema = HeadEMA(policy.head, t.ema_decay, vision=vision) if t.ema_decay else None
    if saved and ema is not None:
        if "ema_head" not in saved or "ema_updates" not in saved:
            raise ValueError("EMA resume requires saved EMA weights and update count")
        ema.module.load_state_dict(saved["ema_head"], strict=True)
        if ema.vision is not None:
            if "ema_vision" not in saved:
                raise ValueError("Visual EMA resume requires saved ema_vision weights")
            ema.vision.load_state_dict(saved["ema_vision"], strict=True)
        ema.updates = saved["ema_updates"]
    if start >= t.steps:
        raise ValueError("Checkpoint already reached configured training steps")
    for path in out.glob("checkpoint_*.pt"):
        suffix = path.stem.removeprefix("checkpoint_")
        if suffix.isdigit():
            step = int(suffix)
            if start < step <= t.steps and (step % t.save_every == 0 or step == t.steps):
                raise FileExistsError(
                    f"Checkpoint already exists: {path}; use a new output directory"
                )
    sampler = StepSampler(
        len(dataset), t.batch_size, t.grad_accumulation, start, t.steps, t.seed
    )
    common = {
        "batch_size": t.batch_size,
        "num_workers": t.workers,
        "pin_memory": device.type == "cuda",
    }
    loader = DataLoader(
        dataset,
        sampler=sampler,
        worker_init_fn=initialize_training_worker,
        generator=torch.Generator().manual_seed(t.seed),
        **common,
    )
    batches = iter(loader)
    if saved:
        restore_rng(saved["rng"])
    (out / "config.yaml").write_text(yaml.safe_dump(config.to_dict(), sort_keys=False))
    (out / "manifest.json").write_text(json.dumps(manifest(episodes), indent=2))
    (out / "stats.json").write_text(json.dumps({k: v.tolist() for k, v in stats.items()}, indent=2))
    print(
        json.dumps(
            {
                "train_frames": len(dataset),
                "device": str(device),
                "trainable_parameters": sum(p.numel() for p in trainable),
                "train_vision_encoder": config.model.train_vision_encoder,
                "start_step": start,
                "target_steps": t.steps,
                "lr_schedule_steps": lr_schedule_steps,
                "backend": config.model.backend,
            }
        ),
        flush=True,
    )
    policy.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    with training_stop_request() as stop, training_log_path(out).open("a", buffering=1) as log:
        # Consume the temporary recovery checkpoint only after initialization succeeds.
        if resume and Path(resume).name == "checkpoint_last.pt":
            Path(resume).unlink()
        for step in range(start + 1, t.steps + 1):
            optimizer.zero_grad(set_to_none=True)
            train_loss = 0.0
            for _ in range(t.grad_accumulation):
                batch = move_batch(next(batches), device)
                batch["images"] = augment_images(batch["images"], t.image_shift, t.color_jitter)
                with amp_context(device, t.precision):
                    loss, _ = policy.compute_loss(
                        batch["images"], batch["state"], batch["language"],
                        batch["actions"], batch["mask"],
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at step {step}")
                scaler.scale(loss / t.grad_accumulation).backward()
                train_loss += loss.item() / t.grad_accumulation
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(trainable, t.grad_clip)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped = scaler.get_scale() < previous_scale
            if not skipped:
                scheduler.step()
                if ema is not None:
                    ema.update(policy.head, vision=vision)
            record = {
                "step": step,
                "loss": train_loss,
                "lr": optimizer.param_groups[0]["lr"],
                "grad_norm": float(norm),
                "optimizer_skipped": skipped,
            }
            if config.model.train_vision_encoder:
                record["vision_lr"] = optimizer.param_groups[1]["lr"]
            if step % t.log_every == 0 or step == start + 1 or step == t.steps:
                record["elapsed_seconds"] = time.monotonic() - started
                if device.type == "cuda":
                    record["peak_vram_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
                line = json.dumps(record)
                log.write(line + "\n")
                print(line, flush=True)
            if step % t.save_every == 0 or step == t.steps:
                save_checkpoint(
                    out / f"checkpoint_{step}.pt",
                    policy,
                    optimizer,
                    scheduler,
                    scaler,
                    config,
                    stats,
                    episodes,
                    step,
                    ema=ema,
                    lr_schedule_steps=lr_schedule_steps,
                )
                log.flush()
                plot_loss(out)
            if stop:
                if step % t.save_every == 0 or step == t.steps:
                    last = out / f"checkpoint_{step}.pt"
                else:
                    last = out / "checkpoint_last.pt"
                    save_checkpoint(
                        last, policy, optimizer, scheduler, scaler, config, stats, episodes,
                        step, ema=ema, lr_schedule_steps=lr_schedule_steps,
                    )
                log.flush()
                print(f"Training interrupted; saved step {step} to {last}", flush=True)
                raise SystemExit(128 + stop[0])
    return out / f"checkpoint_{t.steps}.pt"


def add_train_arguments(parser):
    parser.add_argument("--config")
    parser.add_argument(
        "--dataset",
        choices=["libero", "metaworld"],
        help="Select dataset IO defaults; defaults to the YAML/checkpoint setting",
    )
    parser.add_argument("--data-dir", help="Override the training dataset directory")
    parser.add_argument("--resume")
    parser.add_argument("--init-checkpoint", help="Initialize weights for a new fine-tuning run")
    parser.add_argument("--device")
    parser.add_argument(
        "--steps", type=int,
        help="Total target steps; resume may extend this without restarting the LR schedule",
    )
    parser.add_argument("--workers", type=int)
    parser.add_argument(
        "--save-every", type=int,
        help="Override checkpoint interval; defaults to the YAML/checkpoint setting",
    )
    parser.add_argument("--output-dir")


def run_training(args, parser, trainer=None):
    if args.config:
        config = load_config(args.config)
    elif args.resume:
        config = from_dict(load_checkpoint(args.resume)["config"])
        # Keep relocated runs in their current directory rather than the saved old path.
        config.train.output_dir = str(Path(args.resume).parent)
    else:
        parser.error("train requires --config or --resume")
    if args.dataset:
        if args.resume and args.dataset != config.data.dataset:
            parser.error("Cannot switch dataset when resuming a checkpoint")
        config = config.for_dataset(args.dataset)
    if args.data_dir is not None:
        config.data.directory = args.data_dir
    for name in ("device", "steps", "workers", "output_dir", "save_every"):
        value = getattr(args, name)
        if value is not None:
            setattr(config.train, name, value)
    trainer = train if trainer is None else trainer
    return trainer(config, resume=args.resume, init_checkpoint=args.init_checkpoint)


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Train V1 (including V1.1/V1.2), V2 (including V2.1/V2.2), V3, V3.1, V3.2 or V3.3 "
            "on LIBERO or MetaWorld MT50."
        ),
        epilog="Relative config, data, model and output paths use the project root.",
    )
    add_train_arguments(parser)
    args = parser.parse_args(argv)
    os.chdir(PROJECT_ROOT)
    return run_training(args, parser)


if __name__ == "__main__":
    main()
