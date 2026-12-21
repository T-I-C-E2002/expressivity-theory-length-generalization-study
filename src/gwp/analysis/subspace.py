"""Aligned-subspace interchange interventions for interval variables (a2 G10 standard).

A variable is (hook, real position p, interval [i, j]): the claim that the activation `hook`
at position p carries the product x_i ... x_j. Its subspace is fitted with a2's method
(`a2_residual.fit_candidate_projector`: centered ridge classifier row space, rank chosen on a
separate alignment-selection set). An intervention adds (source - base) @ P at that site, as
in `a2_residual.patched_logits`, so only the projected component is replaced.
"""
from __future__ import annotations

import numpy as np
import torch

from gwp.analysis.a2_residual import _random_projector, fit_candidate_projector
from gwp.analysis.probes import collect, interval_products
from gwp.groups import run

PROBE_CONFIG = {"regularization_grid": [1e-6, 1e-4, 1e-2], "rank_grid": [1, 2, 4, 8, 16, 32, 48, 59]}


def fit_variable(model, hook, pos, interval, x_fit, x_sel, tab, ident, config=PROBE_CONFIG):
    """Fit the subspace for one variable. Returns a2's fit dict plus held-out probe accuracy."""
    i, j = interval
    a_fit = collect(model, x_fit, [hook])[hook][:, pos].double().numpy()
    a_sel = collect(model, x_sel, [hook])[hook][:, pos].double().numpy()
    y_fit = interval_products(x_fit, tab, ident, i, j)
    y_sel = interval_products(x_sel, tab, ident, i, j)
    fit = fit_candidate_projector(a_fit, [y_fit], a_sel, [y_sel], config)
    return fit


def patched_predictions(model, x_base, patches, batch=4096):
    """Argmax outputs of the base run after projected patches.

    patches: list of (hook, pos, projector [d, d], x_source). Several patches may share a hook.
    """
    by_hook = {}
    for hook, pos, P, xs in patches:
        by_hook.setdefault(hook, []).append((pos, torch.as_tensor(P, dtype=torch.float32), xs))
    out = []
    for s in range(0, len(x_base), batch):
        xb = x_base[s:s + batch]
        src = {}
        for hook, items in by_hook.items():
            for k, (pos, P, xs) in enumerate(items):
                src[(hook, k)] = collect(model, xs[s:s + batch], [hook])[hook][:, pos]
        hooks = {}
        for hook, items in by_hook.items():
            def f(r, hook=hook, items=items):
                r = r.clone()
                for k, (pos, P, _) in enumerate(items):
                    v = src[(hook, k)].to(r.dtype)
                    r[:, pos + 1] = r[:, pos + 1] + (v - r[:, pos + 1]) @ P
                return r
            hooks[hook] = f
        with torch.no_grad():
            out.append(run(model, torch.as_tensor(xb), hooks).argmax(-1).numpy())
    return np.concatenate(out)


def random_projectors(width, rank, draws, seed):
    rng = np.random.default_rng(seed)
    return [_random_projector(width, rank, rng) for _ in range(draws)]


def product_preserving_source(x, interval, tab, ident, inverse, rng):
    """Copy of x with the tokens in [i, j] resampled so that their product is unchanged.

    Requires j > i. The last token of the interval is set to the inverse of the new prefix
    times the original product."""
    i, j = interval
    if j <= i:
        raise ValueError("needs an interval of at least two tokens")
    xs = x.copy()
    target = interval_products(x, tab, ident, i, j)
    xs[:, i:j] = rng.integers(0, len(tab), size=(len(x), j - i))
    head = interval_products(xs, tab, ident, i, j - 1)
    xs[:, j] = tab[inverse[head], target]
    return xs


def standard_rep_targets(labels, elements):
    """Entries of the 4-dimensional standard representation of S5/A5: the 5 x 5 permutation
    matrix minus its mean (removing the trivial summand), flattened to 25 numbers."""
    n = len(elements[0])
    mats = np.zeros((len(elements), n, n))
    for g, perm in enumerate(elements):
        mats[g, np.arange(n), list(perm)] = 1.0
    mats -= 1.0 / n
    return mats.reshape(len(elements), -1)[labels]


def fit_rep_subspace(model, hook, pos, interval, x_fit, tab, ident, elements, rank=16, reg=1e-2):
    """Unfitted-to-IIA alignment: the top-`rank` row space of a ridge map from the activation to
    the product's standard-representation matrix. Returns (projector, held-out R^2 on x_fit[half:])."""
    i, j = interval
    a = collect(model, x_fit, [hook])[hook][:, pos].double().numpy()
    y = standard_rep_targets(interval_products(x_fit, tab, ident, i, j), elements)
    h = len(a) // 2
    mu, ym = a[:h].mean(0), y[:h].mean(0)
    A, Y = a[:h] - mu, y[:h] - ym
    W = np.linalg.solve(A.T @ A + reg * np.eye(A.shape[1]), A.T @ Y)  # [d, 25]
    pred = (a[h:] - mu) @ W + ym
    r2 = 1 - ((pred - y[h:]) ** 2).sum() / ((y[h:] - y[h:].mean(0)) ** 2).sum()
    u, s, _ = np.linalg.svd(W, full_matrices=False)
    basis = u[:, :rank]
    return basis @ basis.T, float(r2)


PHI = (1 + 5 ** 0.5) / 2
A5_IRREP_DIMS = {"1": 1, "3": 3, "3'": 3, "4": 4, "5": 5}


def a5_isotypic_projectors(tab, ident, elements):
    """Projectors (60 x 60) onto the isotypic components of A5's right regular representation,
    from the character table. Labels "3" and "3'" are the two 3-dimensional irreps, fixed by
    which 5-cycle class is found first (classes are ordered by smallest element index)."""
    n = len(tab)
    inv = np.array([np.flatnonzero(tab[g] == ident)[0] for g in range(n)])
    cls = -np.ones(n, dtype=int)
    reps = []
    for g in range(n):
        if cls[g] < 0:
            for h in {int(tab[tab[k, g], inv[k]]) for k in range(n)}:
                cls[h] = len(reps)
            reps.append(g)

    def ctype(p):
        seen, lens = set(), []
        for i in range(len(p)):
            if i not in seen:
                j, c = i, 0
                while j not in seen:
                    seen.add(j); j = p[j]; c += 1
                lens.append(c)
        return tuple(sorted(lens))

    types = [ctype(elements[r]) for r in reps]
    five = [i for i, t in enumerate(types) if t == (5,)]

    def chi(c):
        t = types[c]
        if t == (1, 1, 1, 1, 1):
            return {"1": 1, "3": 3, "3'": 3, "4": 4, "5": 5}
        if t == (1, 2, 2):
            return {"1": 1, "3": -1, "3'": -1, "4": 0, "5": 1}
        if t == (1, 1, 3):
            return {"1": 1, "3": 0, "3'": 0, "4": 1, "5": -1}
        a, b = (PHI, 1 - PHI) if c == five[0] else (1 - PHI, PHI)
        return {"1": 1, "3": a, "3'": b, "4": -1, "5": 0}

    out = {k: np.zeros((n, n)) for k in A5_IRREP_DIMS}
    for g in range(n):
        Rg = np.zeros((n, n))
        Rg[np.arange(n), tab[np.arange(n), g]] = 1
        c = chi(cls[inv[g]])
        for k, d in A5_IRREP_DIMS.items():
            out[k] += d / n * c[k] * Rg
    return out


def fit_irrep_subspace(model, hook, pos, interval, x_fit, tab, ident, elements, irrep="3", reg=1e-2):
    """Rank-d^2 row space of a ridge map from the activation to the isotypic component `irrep`
    of the product's one-hot code. Returns (projector, held-out R^2 on the second half)."""
    E = a5_isotypic_projectors(tab, ident, elements)[irrep]
    rank = A5_IRREP_DIMS[irrep] ** 2
    i, j = interval
    a = collect(model, x_fit, [hook])[hook][:, pos].double().numpy()
    y = np.eye(len(tab))[interval_products(x_fit, tab, ident, i, j)] @ E.T
    h = len(a) // 2
    mu, ym = a[:h].mean(0), y[:h].mean(0)
    A = a[:h] - mu
    W = np.linalg.solve(A.T @ A + reg * np.eye(A.shape[1]), A.T @ (y[:h] - ym))
    pred = (a[h:] - mu) @ W + ym
    r2 = 1 - ((pred - y[h:]) ** 2).sum() / ((y[h:] - y[h:].mean(0)) ** 2).sum()
    u, _, _ = np.linalg.svd(W, full_matrices=False)
    basis = u[:, :rank]
    return basis @ basis.T, float(r2)


def fit_irrep_auto_subspace(model, hook, pos, interval, x_fit, tab, ident, elements, min_r2=0.1, reg=1e-2):
    """Union of the irrep subspaces whose isotypic component the activation predicts with held-out
    R^2 >= min_r2 (chosen on fit data only). Returns (projector, {irrep: R^2}, chosen irreps)."""
    E = a5_isotypic_projectors(tab, ident, elements)
    i, j = interval
    a = collect(model, x_fit, [hook])[hook][:, pos].double().numpy()
    onehot = np.eye(len(tab))[interval_products(x_fit, tab, ident, i, j)]
    h = len(a) // 2
    mu = a[:h].mean(0)
    A = a[:h] - mu
    r2s, bases = {}, []
    for k, P in E.items():
        if k == "1":
            continue
        y = onehot @ P.T
        ym = y[:h].mean(0)
        W = np.linalg.solve(A.T @ A + reg * np.eye(A.shape[1]), A.T @ (y[:h] - ym))
        pred = (a[h:] - mu) @ W + ym
        r2s[k] = float(1 - ((pred - y[h:]) ** 2).sum() / ((y[h:] - y[h:].mean(0)) ** 2).sum())
        if r2s[k] >= min_r2:
            u, _, _ = np.linalg.svd(W, full_matrices=False)
            bases.append(u[:, :A5_IRREP_DIMS[k] ** 2])
    chosen = [k for k in r2s if r2s[k] >= min_r2]
    if not bases:
        return np.zeros((a.shape[1], a.shape[1])), r2s, chosen
    q, _ = np.linalg.qr(np.concatenate(bases, axis=1))
    return q @ q.T, r2s, chosen


def ridge_basis(model, hook, pos, interval, x_fit, tab, ident, reg=1e-2):
    """Orthonormal ridge row-space basis (columns ordered by singular value) for one variable,
    with the same centered one-hot ridge as a2_residual._fit_ridge_tasks."""
    from gwp.analysis.a2_residual import _fit_ridge_tasks
    i, j = interval
    a = collect(model, x_fit, [hook])[hook][:, pos].double().numpy()
    _, fitted = _fit_ridge_tasks(a, [interval_products(x_fit, tab, ident, i, j)], reg)
    u, s, _ = np.linalg.svd(fitted[0]["weight"], full_matrices=False)
    tol = s[0] * max(fitted[0]["weight"].shape) * np.finfo(float).eps
    return u[:, : int((s > tol).sum())]


def choose_rank_causally(iia_at_rank, ranks, tolerance=0.01):
    """Smallest rank whose alignment-split IIA is within `tolerance` of the best rank's."""
    scores = {r: iia_at_rank(r) for r in ranks}
    best = max(scores.values())
    return min(r for r, v in scores.items() if v >= best - tolerance), scores


def a5_character(tab, ident, elements, irrep):
    """Character chi_irrep(g) for every element, read off the isotypic projector:
    E[e, j] = (d / |G|) chi(j^{-1}), and A5 characters are real, so chi(j) = (|G| / d) E[e, j]."""
    E = a5_isotypic_projectors(tab, ident, elements)[irrep]
    return len(tab) / A5_IRREP_DIMS[irrep] * E[ident]
