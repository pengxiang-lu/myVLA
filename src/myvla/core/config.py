from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    backbone: str = "openai/clip-vit-base-patch16"
    revision: str = "main"
    backend: str = "clip"
    image_size: int = 224
    hidden_dim: int = 256
    layers: int = 4
    heads: int = 8
    chunk_size: int = 8
    dropout: float = 0.1
    fusion_layers: int = 0
    state_dim: int = 8
    action_dim: int = 7
    cameras: int = 2
    train_vision_encoder: bool = False
    action_head: str = "regression"
    flow_steps: int = 10
    diffusion_train_steps: int = 100
    diffusion_inference_steps: int = 10


@dataclass
class DataConfig:
    directory: str = "data/libero_spatial"
    pattern: str = "*_demo.hdf5"
    flip_vertical: bool = True
    dataset: str = "libero"
    libero_frame: str = "world"  # Legacy checkpoints have no frame field.


@dataclass
class TrainConfig:
    output_dir: str = "outputs/train/libero_spatial_clip_reg_frozen_f0"
    device: str = "cuda"
    gpu_name: str | None = None  # Detected at runtime; null for CPU training.
    precision: str = "fp16"
    batch_size: int = 2
    grad_accumulation: int = 8
    workers: int = 2
    steps: int = 30000
    lr: float = 1e-4
    weight_decay: float = 1e-4
    warmup_steps: int = 500
    grad_clip: float = 1.0
    save_every: int = 2000
    log_every: int = 20
    seed: int = 42
    image_shift: int = 0
    color_jitter: float = 0.0
    rotation_deg: float = 0.0  # Maximum absolute in-plane rotation, training only.
    crop_min_area: float = 1.0  # Fraction retained by random resized crop.
    ema_decay: float = 0.0  # Zero disables EMA; keeps legacy checkpoints compatible.
    vision_lr: float | None = None  # None uses the action head learning rate.


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def for_dataset(self, dataset):
        """Select dataset IO defaults while retaining the model version and training settings."""
        if dataset not in {"libero", "metaworld"}:
            raise ValueError("dataset must be libero or metaworld")
        if dataset == self.data.dataset:
            return self
        meta = dataset == "metaworld"
        suite = "metaworld_mt50" if meta else "libero_spatial"
        if self.model.action_head == "diffusion":
            model_version = "clip_diff"
        elif self.model.backend == "siglip":
            model_version = "siglip_fm" if self.model.action_head == "flow_matching" else "siglip_reg"
        elif self.model.action_head == "flow_matching":
            model_version = "clip_fm"
        elif self.model.train_vision_encoder:
            model_version = {0: "clip_reg_f0", 2: "clip_reg_f2", 6: "clip_reg", 8: "clip_reg_f8"}.get(
                self.model.fusion_layers, "clip_reg_f0"
            )
            if model_version == "clip_reg" and self.model.layers == 8:
                model_version = "clip_reg_8d"
        elif self.model.fusion_layers == 2:
            model_version = "clip_reg_frozen_f2"
        else:
            model_version = "clip_reg_frozen_f6" if self.model.fusion_layers else "clip_reg_frozen_f0"
        return replace(
            self,
            model=replace(
                self.model,
                state_dim=4 if meta else 8,
                action_dim=4 if meta else 7,
                cameras=1 if meta else 2,
            ),
            data=replace(
                self.data,
                dataset=dataset,
                directory=f"data/{suite}",
                pattern="*_demo.hdf5",
                flip_vertical=not meta,
            ),
            train=replace(self.train, output_dir=f"outputs/train/{suite}_{model_version}"),
        ).validate()

    def validate(self, *, allow_legacy_base=False):
        m, d, t = self.model, self.data, self.train
        shapes = {"libero": (8, 7, 2), "metaworld": (4, 4, 1), "robotwin": (14, 14, 3)}
        if d.dataset not in shapes:
            raise ValueError("data.dataset must be libero, metaworld or robotwin")
        if d.libero_frame != "world" and not (allow_legacy_base and d.dataset == "libero" and d.libero_frame == "base"):
            raise ValueError(f"Expected world-frame data; this configuration or checkpoint uses {d.libero_frame!r}")
        expected = shapes[d.dataset]
        if (m.state_dim, m.action_dim, m.cameras) != expected:
            raise ValueError(f"{d.dataset} requires state_dim/action_dim/cameras={expected}")
        if d.dataset == "metaworld" and d.flip_vertical:
            raise ValueError(
                "Converted MetaWorld RGB is already oriented; flip_vertical must be false"
            )
        if m.backend not in {"clip", "siglip", "tiny"}:
            raise ValueError("model.backend must be clip, siglip or tiny (offline smoke test)")
        if not isinstance(m.train_vision_encoder, bool):
            raise ValueError("train_vision_encoder must be a boolean")
        if m.action_head not in {"regression", "regression_gripper", "flow_matching", "flow_matching_gripper", "diffusion"}:
            raise ValueError(
                "action_head must be regression, regression_gripper, flow_matching, flow_matching_gripper or diffusion"
            )
        if m.action_head in {"regression_gripper", "flow_matching_gripper"} and d.dataset != "libero":
            raise ValueError(f"{m.action_head} requires LIBERO's binary gripper actions")
        if d.dataset == "robotwin" and (d.flip_vertical or m.action_head != "regression"):
            raise ValueError("RoboTwin PiPER requires unflipped RGB and the regression action head")
        if type(m.flow_steps) is not int or m.flow_steps < 1:
            raise ValueError("flow_steps must be a positive integer")
        if type(m.diffusion_train_steps) is not int or m.diffusion_train_steps < 2:
            raise ValueError("diffusion_train_steps must be an integer >= 2")
        if (type(m.diffusion_inference_steps) is not int
                or not 1 <= m.diffusion_inference_steps <= m.diffusion_train_steps):
            raise ValueError("diffusion_inference_steps must be in [1, diffusion_train_steps]")
        if min(m.hidden_dim, m.layers, m.heads, m.chunk_size, m.image_size) < 1:
            raise ValueError("Model dimensions must be positive")
        if not isinstance(m.fusion_layers, int) or m.fusion_layers < 0:
            raise ValueError("fusion_layers must be a nonnegative integer")
        if m.hidden_dim % m.heads or not 0 <= m.dropout < 1:
            raise ValueError("Invalid attention dimensions or dropout")
        if m.backend in {"clip", "siglip"} and m.image_size != 224:
            raise ValueError("These CLIP/SigLIP baselines require image_size=224")
        if m.backend == "tiny" and m.image_size % 4:
            raise ValueError("Tiny CLIP image_size must be divisible by 4")
        if (
            min(
                t.batch_size,
                t.grad_accumulation,
                t.steps,
                t.save_every,
                t.log_every,
            )
            < 1
            or t.workers < 0
        ):
            raise ValueError("Invalid training counts")
        if t.lr <= 0 or t.weight_decay < 0 or t.warmup_steps < 0 or t.grad_clip <= 0:
            raise ValueError("Invalid optimizer configuration")
        if t.precision not in {"fp32", "fp16", "bf16"}:
            raise ValueError("precision must be fp32, fp16 or bf16")
        if not isinstance(t.image_shift, int) or not 0 <= t.image_shift < m.image_size:
            raise ValueError("image_shift must be an integer in [0, image_size)")
        if not 0 <= t.color_jitter < 1:
            raise ValueError("color_jitter must be in [0, 1)")
        if type(t.rotation_deg) not in (int, float) or not 0 <= t.rotation_deg <= 180:
            raise ValueError("rotation_deg must be in [0, 180]")
        if not 0 < t.crop_min_area <= 1:
            raise ValueError("crop_min_area must be in (0, 1]")
        if not 0 <= t.ema_decay < 1:
            raise ValueError("ema_decay must be in [0, 1); 0 disables EMA")
        if t.vision_lr is not None and not t.vision_lr > 0:
            raise ValueError("vision_lr must be positive when set")
        return self

    def to_dict(self):
        return asdict(self)


def from_dict(raw, *, allow_legacy_base=False):
    unknown = set(raw) - {"model", "data", "train"}
    if unknown:
        raise ValueError(f"Unknown config sections: {unknown}")
    # Older configs/checkpoints remain readable; training now uses every trajectory.
    data = dict(raw.get("data", {}))
    train = dict(raw.get("train", {}))
    data.pop("val_fraction", None)
    train.pop("validate_every", None)
    train.pop("validation_batches", None)
    return Config(
        ModelConfig(**raw.get("model", {})),
        DataConfig(**data),
        TrainConfig(**train),
    ).validate(allow_legacy_base=allow_legacy_base)


def load_config(path):
    return from_dict(yaml.safe_load(Path(path).read_text()) or {})
