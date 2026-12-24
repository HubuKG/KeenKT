"""Path and device handling shared by all KeenKT entry points."""
import hashlib
import json
from pathlib import Path

import torch

CODE_DIR = Path(__file__).resolve().parents[1]
TRAIN_DIR = CODE_DIR / "train"
CONFIG_DIR = CODE_DIR / "configs"


def file_digest(path):
    """Use a streaming digest to identify the split a checkpoint was trained on."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as data:
        for block in iter(lambda: data.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_device(requested="auto"):
    """Choose an accelerator if available. Never silently ignore an explicit choice."""
    if requested is None or str(requested) == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable. Use a native arm64 build of PyTorch on macOS or --device cpu.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device auto or --device cpu.")
    if device.type not in {"cpu", "cuda", "mps"}:
        raise ValueError(f"Unsupported device: {requested}")
    return device


def load_data_config(name, data_dir=None):
    with (CONFIG_DIR / "data_config.json").open(encoding="utf-8") as file:
        datasets = json.load(file)
    if name not in datasets:
        raise ValueError(f"No config for {name}. Run data_preprocess.py first.")
    config = datasets[name]
    # The published config uses paths relative to the train/ folder.
    path = Path(data_dir).expanduser() if data_dir else TRAIN_DIR / config["dpath"]
    config.update(dataset_name=name, dpath=str(path.resolve()))
    return config
