"""Causal token dependency of activations.

D[t, s] = E|r(x)_t - r(x with x_s resampled)_t| / E|r(x)_t - r(x')_t|, where x' is an
independent sequence. 0 means the activation at t ignores token s; values near 1 mean
resampling x_s moves it as much as resampling everything. Causal masking makes D[t, s] = 0
for s > t exactly.
"""
from __future__ import annotations

import numpy as np
import torch

from gwp.analysis.probes import collect


def token_dependency(model, x: np.ndarray, n_tokens: int, names: list[str], rng) -> dict[str, np.ndarray]:
    B, T = x.shape
    base = collect(model, x, names)
    other = collect(model, rng.integers(0, n_tokens, size=x.shape), names)
    denom = {n: (base[n] - other[n]).norm(dim=-1).mean(0) for n in names}  # [T]
    out = {n: np.zeros((T, T)) for n in names}
    for s in range(T):
        xs = x.copy()
        xs[:, s] = (x[:, s] + rng.integers(1, n_tokens, size=B)) % n_tokens  # always changes
        moved = collect(model, xs, names)
        for n in names:
            out[n][:, s] = ((base[n] - moved[n]).norm(dim=-1).mean(0) / denom[n]).numpy()
    return out
