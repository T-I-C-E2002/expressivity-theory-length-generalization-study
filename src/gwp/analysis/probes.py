"""Linear probes for interval products x_i ... x_j in the residual stream.

Rewritten from `expressivity-theory/probe_segments.py`, `probe_prefix_by_pos.py` and
`analyze_groups.fit_probe` on bartu-experiment@2c73909. The probe is the same: multinomial
logistic regression on standardized activations, fitted with L-BFGS and a small L2 penalty.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from gwp.groups import run
from gwp.model import cache_hooks


def interval_products(x: np.ndarray, tab: np.ndarray, ident: int, i: int, j: int) -> np.ndarray:
    """Product x_i ... x_j for every row of x (identity if the interval is empty)."""
    cur = np.full(len(x), ident)
    for s in range(i, j + 1):
        cur = tab[cur, x[:, s]]
    return cur


def collect(model, x: np.ndarray, names: list[str]) -> dict[str, torch.Tensor]:
    """Activations [B, T, d] at the T real positions (the BOS position is dropped)."""
    hooks, store = cache_hooks(names)
    with torch.no_grad():
        run(model, torch.as_tensor(x), hooks)
    return {name: store[name][:, 1:].float().cpu() for name in names}


def fit_linear_probe(Xtr, ytr, Xte, yte, n_classes: int, steps: int = 200, l2: float = 1e-4) -> float:
    """Held-out accuracy of a linear softmax probe."""
    Xtr, Xte = torch.as_tensor(Xtr).float(), torch.as_tensor(Xte).float()
    ytr, yte = torch.as_tensor(ytr).long(), torch.as_tensor(yte).long()
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-5
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    W = torch.zeros(Xtr.shape[1], n_classes, requires_grad=True)
    b = torch.zeros(n_classes, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(Xtr @ W + b, ytr) + l2 * (W ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return ((Xte @ W + b).argmax(-1) == yte).float().mean().item()


def interval_probe_table(acts_tr, acts_te, x_tr, x_te, tab, ident, positions, steps=200):
    """{(t, i, j): accuracy} for every interval [i, j] with j <= t, probed at position t."""
    n = len(tab)
    out = {}
    for t in positions:
        for j in range(t + 1):
            for i in range(j + 1):
                ytr = interval_products(x_tr, tab, ident, i, j)
                yte = interval_products(x_te, tab, ident, i, j)
                out[(t, i, j)] = fit_linear_probe(acts_tr[:, t], ytr, acts_te[:, t], yte, n, steps)
    return out
