"""Attention by key position, in real-position coordinates.

Rewritten from `analyze_groups.attn_offsets` on bartu-experiment@2c73909, keeping absolute key
positions instead of averaging over queries, because short-sequence programs are not shift
invariant near the start.
"""
from __future__ import annotations

import numpy as np
import torch

from gwp.groups import run
from gwp.model import cache_hooks


def attention_by_key(model, x: np.ndarray) -> np.ndarray:
    """Mean attention [L, H, T, T + 1]: query real position t, key 0 = BOS, key s + 1 = real s."""
    L = len(model.blocks)
    names = [f"attn_pat{l}" for l in range(L)]
    hooks, store = cache_hooks(names)
    with torch.no_grad():
        run(model, torch.as_tensor(x), hooks)
    return np.stack([store[n].mean(0)[:, 1:, :].cpu().numpy() for n in names])


def argmax_keys(att: np.ndarray, layer: int, t: int) -> list[int]:
    """Per head, the key with the most attention at query t; real positions, BOS = -1."""
    return [int(k) - 1 for k in att[layer, :, t, : t + 2].argmax(-1)]
