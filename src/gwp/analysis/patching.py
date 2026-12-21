"""Activation patching at single real positions (interchange interventions on whole vectors)."""
from __future__ import annotations

import numpy as np
import torch

from gwp.analysis.probes import collect
from gwp.groups import run


def patched_predictions(model, x_base: np.ndarray, x_src: np.ndarray, name: str,
                        positions: list[int]) -> np.ndarray:
    """Argmax outputs [B, T] of the base run with activation `name` at the given real
    positions replaced by its value in the source run."""
    src = collect(model, x_src, [name])[name]
    idx = [p + 1 for p in positions]  # skip BOS

    def hook(t):
        t = t.clone()
        t[:, idx] = src[:, [p for p in positions]].to(t.dtype)
        return t

    with torch.no_grad():
        return run(model, torch.as_tensor(x_base), {name: hook}).argmax(-1).numpy()


def patched_predictions_multi(model, x_base: np.ndarray, name: str,
                              sources: dict[int, np.ndarray]) -> np.ndarray:
    """Like patched_predictions, with a possibly different source sequence per real position."""
    cache: dict[int, torch.Tensor] = {}
    for x in sources.values():
        if id(x) not in cache:
            cache[id(x)] = collect(model, x, [name])[name]

    def hook(t):
        t = t.clone()
        for p, x in sources.items():
            t[:, p + 1] = cache[id(x)][:, p].to(t.dtype)
        return t

    with torch.no_grad():
        return run(model, torch.as_tensor(x_base), {name: hook}).argmax(-1).numpy()
