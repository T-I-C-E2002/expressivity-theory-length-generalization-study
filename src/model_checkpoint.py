"""Load a checkpoint written by train.py and rebuild its model.

    from model_checkpoint import load_checkpoint_model, sha256
    model, checkpoint = load_checkpoint_model("artifacts/runs/<name>.pt", device="cpu")

Only schema-2 checkpoints (train.py's) are accepted. The architecture is rebuilt from the saved
config with train.build_model and the saved weights are loaded into it.
"""

import hashlib
from pathlib import Path

import torch

from train import SCHEMA_VERSION, build_model, resolve_device


def sha256(path):
    """SHA-256 of a file, read in chunks; use it to record exactly which checkpoint was used."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_checkpoint_model(checkpoint_path, device="cpu"):
    """Return (model in eval mode on `device`, checkpoint dict) for a train.py checkpoint."""
    checkpoint = torch.load(
        Path(checkpoint_path).expanduser(), map_location="cpu", weights_only=False
    )
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("schema_version") != SCHEMA_VERSION
        or "model_state" not in checkpoint
    ):
        raise ValueError(f"expected a schema-{SCHEMA_VERSION} checkpoint written by train.py")
    model = build_model(checkpoint["config"])
    model.load_state_dict(checkpoint["model_state"])
    return model.to(resolve_device(device)).eval(), checkpoint
