"""Group word problems: input x_0..x_{T-1} in G, target at t is the prefix product x_0 x_1 ... x_t.

Groups: Z2 (parity), S3 (solvable, non-abelian), A5 (smallest non-solvable), S5 (contains A5
and a parity quotient).

Product convention: (g*h)(i) = h[g[i]], i.e. apply g first, then h ("left to right").
"""
import itertools

import numpy as np
import torch


def perm_group(n, even_only=False):
    els = []
    for p in itertools.permutations(range(n)):
        inv = sum(1 for i in range(n) for j in range(i + 1, n) if p[i] > p[j])
        if even_only and inv % 2:
            continue
        els.append(p)
    idx = {p: i for i, p in enumerate(els)}
    tab = np.zeros((len(els), len(els)), dtype=np.int64)
    for i, g in enumerate(els):
        for j, h in enumerate(els):
            tab[i, j] = idx[tuple(h[g[k]] for k in range(n))]
    ident = idx[tuple(range(n))]
    sign = np.array([sum(1 for i in range(n) for j in range(i + 1, n) if p[i] > p[j]) % 2 for p in els])
    return tab, ident, els, sign


def get_group(name):
    """Return (table, identity index, elements, sign) for a named group."""
    if name == "Z2":
        tab = np.array([[0, 1], [1, 0]]); return tab, 0, [(0,), (1,)], np.array([0, 1])
    if name == "S3":
        return perm_group(3)
    if name == "A5":
        return perm_group(5, even_only=True)
    if name == "S5":
        return perm_group(5)
    raise ValueError(name)


def prefix_products(x, tab, ident):
    """x: [B,T] numpy int; returns [B,T] prefix products."""
    B, T = x.shape
    y = np.empty_like(x)
    cur = np.full(B, ident)
    for t in range(T):
        cur = tab[cur, x[:, t]]
        y[:, t] = cur
    return y


def window_products(x, tab, ident, w):
    """product of x[t-w+1..t] (clipped at start) for every t."""
    B, T = x.shape
    out = np.empty_like(x)
    for t in range(T):
        cur = np.full(B, ident)
        for s in range(max(0, t - w + 1), t + 1):
            cur = tab[cur, x[:, s]]
        out[:, t] = cur
    return out


def sample(B, T, n, rng):
    return rng.integers(0, n, size=(B, T))


def run(model, x, hooks=None, offset=0):
    """Prepend BOS (token id = vocab-1) and return logits for the T real positions.

    `x` may be a numpy array or a tensor on any device; BOS is created on the same device.
    NOTE: hooked activations have T+1 positions; real position t is index t+1."""
    if not torch.is_tensor(x):
        x = torch.tensor(x)
    bos = torch.full(
        (x.shape[0], 1), model.emb.num_embeddings - 1, dtype=x.dtype, device=x.device
    )
    return model(torch.cat([bos, x], 1), hooks, offset=offset)[:, 1:]
