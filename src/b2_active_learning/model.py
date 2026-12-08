"""Self-supervised embeddings with the open-source `lightly` library (SimCLR).

No pretrained weights are used: lightly ships none under a permissive license,
so the model is a small ResNet-18 trained FROM SCRATCH on the pool itself with
lightly's SimCLR transform, projection head and NT-Xent loss. Labels are never
used. After training, every image is embedded as the 128-dimensional output of
the projection head (the space the NT-Xent loss shapes with cosine similarity),
averaged over the views allowed by the orientation mode.

Checkpoints are loaded with torch.load(weights_only=True), so a checkpoint
carrying pickled code is rejected instead of executed.
"""

import io
import math
import pickle
import random
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torchvision
from lightly.loss import NTXentLoss
from lightly.models.modules import SimCLRProjectionHead
from lightly.transforms import SimCLRTransform
from torch import nn
from torchvision import transforms as T

from .errors import ConfigError, DeviceError, UnsafeInputError
from .progress import Progress

MODEL_NAMES = ("simclr-resnet18",)
ORIENTATIONS = ("free", "upright")
DEFAULT_ORIENTATION = "free"
FEATURE_DIM = 512  # ResNet-18 backbone output
EMBEDDING_DIM = 128  # projection head output: the stored embedding
IMAGENET_NORM = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 0  # 0 = auto: min(256, max(32, pool size // 4))
    lr: float = 0.06
    image_size: int = 64
    temperature: float = 0.5
    seed: int = 0
    orientation: str = DEFAULT_ORIENTATION


class SimCLRModel(nn.Module):
    def __init__(self):
        super().__init__()
        resnet = torchvision.models.resnet18(weights=None)  # random init: no downloaded weights
        # Small images (64 px): a 3x3 stride-1 stem keeps spatial detail the ImageNet stem drops.
        resnet.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        resnet.fc = nn.Identity()
        self.backbone = resnet
        self.projection_head = SimCLRProjectionHead(FEATURE_DIM, FEATURE_DIM, EMBEDDING_DIM)

    def forward(self, x):
        return self.projection_head(self.backbone(x))


def build_model(name: str) -> SimCLRModel:
    if name not in MODEL_NAMES:
        raise ConfigError(f"unknown --model {name!r}; choose one of: {', '.join(MODEL_NAMES)}")
    return SimCLRModel()


def pick_device(requested: str = "auto") -> torch.device:
    cuda, mps = torch.cuda.is_available(), torch.backends.mps.is_available()
    if requested == "auto":
        return torch.device("cuda" if cuda else "mps" if mps else "cpu")
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda" and not cuda:
        raise DeviceError("--device cuda was requested but no CUDA GPU is available; use --device auto or cpu")
    if requested == "mps" and not mps:
        raise DeviceError("--device mps was requested but Apple MPS is not available; use --device auto or cpu")
    if requested not in ("cuda", "mps"):
        raise ConfigError("--device must be auto, cuda, mps or cpu")
    return torch.device(requested)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class _Views(torch.utils.data.Dataset):
    def __init__(self, images, transform):
        self.images, self.transform = images, transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(self.images[i])


def ssl_transform(image_size: int, orientation: str = DEFAULT_ORIENTATION) -> SimCLRTransform:
    # Free orientation allows vertical flips and 90-degree rotations for images with no fixed up.
    # Keep color jitter and grayscale so the model cannot match views by color alone.
    # Skip blur because 64 px images have little detail to spare.
    vertical_and_rotation_prob = 0.5 if orientation == "free" else 0.0
    return SimCLRTransform(
        input_size=image_size,
        min_scale=0.2,
        gaussian_blur=0.0,
        vf_prob=vertical_and_rotation_prob,
        hf_prob=0.5,
        rr_prob=vertical_and_rotation_prob,
        normalize=IMAGENET_NORM,
    )


# Parts of a training step that report when they run, so progress text changes several
# times inside one slow step (a 256-image batch takes several seconds on CPU).
# The stem, each residual block of each ResNet stage (layer1.0, layer1.1, ...) and the head.
STAGE_MODULES = ("backbone.conv1",) + tuple(
    f"backbone.layer{i}.{j}" for i in range(1, 5) for j in range(2)) + ("projection_head",)
_STAGE_NAMES = {"backbone.conv1": "stem"}


def attach_stage_notes(model: nn.Module, report) -> list:
    """Forward hooks (and gradient hooks on their outputs) that call report("forward layer2"),
    report("backward layer2") and so on. Returns the handles; remove them when done."""
    handles = []
    for name in STAGE_MODULES:
        short = _STAGE_NAMES.get(name, name.removeprefix("backbone."))

        def on_forward(module, inputs, output, short=short):
            report(f"forward {short}")
            if isinstance(output, torch.Tensor) and output.requires_grad:
                output.register_hook(lambda grad, short=short: report(f"backward {short}"))

        handles.append(model.get_submodule(name).register_forward_hook(on_forward))
    return handles


def train_simclr(images, cfg: TrainConfig, device: torch.device) -> SimCLRModel:
    """Train SimCLR from scratch on PIL images. Prints epoch, batch and loss every few seconds."""
    if len(images) < 2:
        raise ConfigError("training needs at least 2 images in the pool")
    seed_everything(cfg.seed)
    model = build_model("simclr-resnet18").to(device)
    batch = cfg.batch_size or min(256, max(32, len(images) // 4))
    batch = min(batch, len(images))
    gen = torch.Generator().manual_seed(cfg.seed)
    loader = torch.utils.data.DataLoader(
        _Views(images, ssl_transform(cfg.image_size, orientation=cfg.orientation)),
        batch_size=batch, shuffle=True, drop_last=len(images) > batch, generator=gen, num_workers=0,
    )
    criterion = NTXentLoss(temperature=cfg.temperature)
    lr = cfg.lr * batch / 256
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    steps = cfg.epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / steps)))
    with Progress("train SimCLR", cfg.epochs, "epochs") as progress:
        where = {"step": "", "loss": ""}

        def report(stage: str) -> None:
            progress.note(f"{where['step']} {stage}{where['loss']}")

        handles = attach_stage_notes(model, report)
        try:
            model.train()
            for epoch in range(cfg.epochs):
                total, n = 0.0, 0
                for b, (x0, x1) in enumerate(loader):
                    step = f"epoch {epoch + 1}/{cfg.epochs} batch {b + 1}/{len(loader)}"
                    x0, x1 = x0.to(device), x1.to(device)
                    where["step"] = f"{step} view 1"
                    z0 = model(x0)
                    where["step"] = f"{step} view 2"
                    z1 = model(x1)
                    where["step"] = step
                    loss = criterion(z0, z1)
                    opt.zero_grad()
                    loss.backward()
                    report("optimizer step")
                    opt.step()
                    sched.step()
                    total += float(loss.detach())
                    n += 1
                    where["loss"] = f", loss {total / n:.4f}"
                    report("done")
                progress.update(1, f"epoch {epoch + 1}/{cfg.epochs} loss {total / max(n, 1):.4f}")
        finally:
            for h in handles:
                h.remove()
        progress.done()
    model.eval()
    return model


def embed_images(model: SimCLRModel, images, device: torch.device, image_size: int,
                 batch_size: int = 0, *, orientation: str = DEFAULT_ORIENTATION) -> np.ndarray:
    """Average float32 projection-head embeddings (N, 128) over the orientation's views.

    Each rotation contributes the original and its horizontal flip. Upright uses only
    zero turns. Progress advances after every view of every batch.
    """
    batch_size = batch_size or (64 if device.type == "cpu" else 256)
    rotations = range(4) if orientation == "free" else range(1)
    view_count = 2 * len(rotations)
    tf = T.Compose([T.Resize((image_size, image_size)), T.ToTensor(), T.Normalize(**IMAGENET_NORM)])
    model.eval()
    out = []
    batches = (len(images) + batch_size - 1) // batch_size
    with Progress("embed", len(images) * view_count, "image views") as progress:
        with torch.no_grad():
            for b, i in enumerate(range(0, len(images), batch_size)):
                chunk = images[i:i + batch_size]
                x = torch.stack([tf(im) for im in chunk]).to(device)
                total = 0
                for turns in rotations:
                    for flip in (False, True):
                        v = torch.rot90(x, turns, (2, 3))
                        total = total + model(torch.flip(v, (3,)) if flip else v).float()
                        progress.update(len(chunk), f"batch {b + 1}/{batches}")
                out.append((total / view_count).cpu().numpy())
        progress.done()
    return np.concatenate(out).astype(np.float32) if out else np.zeros((0, EMBEDDING_DIM), np.float32)


def checkpoint_bytes(model: SimCLRModel, cfg: TrainConfig, model_name: str) -> bytes:
    buf = io.BytesIO()
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"model_name": model_name, "train_config": asdict(cfg), "state_dict": state}, buf)
    return buf.getvalue()


def load_checkpoint(data: bytes, model_name: str) -> tuple[SimCLRModel, TrainConfig]:
    """Load a checkpoint written by checkpoint_bytes. Untrusted bytes: weights_only=True."""
    try:
        ckpt = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, EOFError, ValueError, AttributeError, TypeError):
        raise UnsafeInputError(
            "checkpoint rejected: it is not a plain tensor checkpoint (torch.load weights_only=True)"
        ) from None
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt or ckpt.get("model_name") != model_name:
        raise UnsafeInputError(f"checkpoint rejected: it is not a {model_name} checkpoint from this sample")
    model = build_model(model_name)
    try:
        model.load_state_dict(ckpt["state_dict"])
        cfg = TrainConfig(**ckpt.get("train_config", {}))
    except (RuntimeError, TypeError):
        raise UnsafeInputError("checkpoint rejected: its tensors do not match the model") from None
    model.eval()
    return model, cfg
