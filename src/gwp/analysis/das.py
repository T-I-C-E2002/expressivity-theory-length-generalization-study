"""Distributed alignment search (DAS) for one variable at one site.

Learns an orthonormal basis Q [d, rank] so that the interchange r <- r + (r_src - r) Q Q^T at
(hook, real position pos) makes the model output the high-level program's prediction at
position t. The basis is parametrized as the Q factor of a free matrix; the model is frozen.
Used by scripts/s3_g10.py (alignment = "das"); its controls are random projectors of the same
rank and DAS trained toward a wrong program (same capacity, wrong labels).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from gwp.analysis.probes import collect
from gwp.groups import run


def train_das(model, hook, pos, x_base, x_src, target, t, rank, steps=400, lr=1e-2, batch=512, seed=0,
              logit_scale=1.0):
    """Return an orthonormal basis [d, rank] (numpy) trained for the interchange at (hook, pos).

    logit_scale multiplies the outputs before the cross-entropy: a Tracr model outputs residual
    values in [0, 1], which give almost no gradient as logits (use ~20 there; 1 for gwp models)."""
    g = torch.Generator().manual_seed(seed)
    src = collect(model, x_src, [hook])[hook][:, pos].float()
    d = src.shape[1]
    W = torch.randn(d, rank, generator=g).requires_grad_()
    opt = torch.optim.Adam([W], lr=lr)
    xb = torch.as_tensor(x_base)
    y = torch.as_tensor(target).long()
    frozen = [p for p in getattr(model, "parameters", lambda: [])() if p.requires_grad]
    for p in frozen:
        p.requires_grad_(False)
    try:
        for _ in range(steps):
            idx = torch.randint(0, len(xb), (min(batch, len(xb)),), generator=g)
            Q = torch.linalg.qr(W).Q
            s = src[idx]

            def h(r, Q=Q, s=s):
                r = r.clone()
                r[:, pos + 1] = r[:, pos + 1] + (s.to(r.dtype) - r[:, pos + 1]) @ Q @ Q.T
                return r

            logits = logit_scale * run(model, xb[idx], {hook: h})[:, t]
            loss = F.cross_entropy(logits, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    finally:
        for p in frozen:
            p.requires_grad_(True)
    return torch.linalg.qr(W.detach()).Q.double().numpy()


def train_das_multi(model, hook, sites, x_base, x_src, target, t, rank, steps=400, lr=1e-2, batch=512, seed=0,
                    logit_scale=1.0):
    """Like train_das, with one orthonormal basis [d, rank] per site, all patched together from the
    same source and trained jointly. Returns a list of numpy bases in site order."""
    g = torch.Generator().manual_seed(seed)
    acts = collect(model, x_src, [hook])[hook]
    src = [acts[:, p].float() for p in sites]
    d = acts.shape[-1]
    Ws = [torch.randn(d, rank, generator=g).requires_grad_() for _ in sites]
    opt = torch.optim.Adam(Ws, lr=lr)
    xb = torch.as_tensor(x_base)
    y = torch.as_tensor(target).long()
    frozen = [p for p in getattr(model, "parameters", lambda: [])() if p.requires_grad]
    for p in frozen:
        p.requires_grad_(False)
    try:
        for _ in range(steps):
            idx = torch.randint(0, len(xb), (min(batch, len(xb)),), generator=g)
            Qs = [torch.linalg.qr(W).Q for W in Ws]

            def h(r, Qs=Qs, idx=idx):
                r = r.clone()
                for p, Q, s in zip(sites, Qs, src):
                    r[:, p + 1] = r[:, p + 1] + (s[idx].to(r.dtype) - r[:, p + 1]) @ Q @ Q.T
                return r

            loss = F.cross_entropy(logit_scale * run(model, xb[idx], {hook: h})[:, t], y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    finally:
        for p in frozen:
            p.requires_grad_(True)
    return [torch.linalg.qr(W.detach()).Q.double().numpy() for W in Ws]
