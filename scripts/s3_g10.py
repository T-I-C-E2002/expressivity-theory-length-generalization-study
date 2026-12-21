"""a2 gate G10 for S3 counting programs (parity-then-signed-count, gwp.s3), on aligned subspaces.

The interval-route G10 (scripts/g10_frontier.py) cannot express counting programs: a patched
contribution c_i moves every later output, not one route. This script uses the alignment of
scripts/g10_causal_rank.py (the centered one-hot ridge row space of a2, with its rank chosen
causally: the smallest rank whose IIA on a separate alignment split is within 0.01 of the best
rank's), the same controls and the same decision rule, with the high-level program of gwp.s3
deciding what each intervention should do. The decoding-based rank rule is not used: on the
Tracr calibration it picks rank 1 for a three-valued variable, which decodes c without carrying
it.

Multi-site variables: a variable may list `sites` (positions where it is held after its hook's
layer, e.g. the token's own position and the next three); labels are always the variable's value
at `pos`. Each site gets its own subspace (class means of the activation at that site, or a DAS
basis trained jointly over the sites), all patched together from the same source; one rank is
chosen causally for all sites. Random controls are independent random projectors of that rank at
every site; the whole-vector diagnostic patches every site completely.

Alignment split: n_select base/source pairs (seeds select, select + 1); IIA scored at the
largest scored t. Fit data: n_fit sequences (seed fit).

Spec field `alignment` chooses the basis: "ridge" (default; decoder side, the row space of the
centered one-hot ridge map), "class_means" (encoder side, the span of the centered class means
of the activation, ordered by singular value; rank at most classes - 1), or "das" (gwp.analysis.das:
an orthonormal basis trained on fit pairs (seeds fit, fit + 1) so that the projected interchange
gives the program's output at the largest scored t; one basis per rank in das.ranks, default
1, 2, 3, 4, 6, 8; rank chosen causally on the alignment split, which DAS never sees). On K5 s1 the ridge
directions of c decode it but carry no effect (q2q3-s3-k5s1-psc-001); class means are where a
variable is written rather than where it is best read.

Spec (JSON):
  checkpoint | tracr   gwp checkpoint, or a pickled Tracr export (gwp.calibration.tracr_torch)
  k                    reference reflection (0, 1, 2) of the program's rotation coordinate
  parity_at_t          true if the output's sign is read from position t's own parity
  length               input length; ts: output positions scored
  variables            [{name, hook, pos, kind}], kind in gwp.s3.KINDS
  double               variable names patched together from independent sources
  seeds, n_fit, n_select, n_causal

Per variable and scored t (with t >= pos), on two fixed causal batches:
  agreement     model output at t equals the true prefix product
  iia           changed-case IIA of one projected patch from an independent source
  random_max    best IIA of 20 random projectors of the same rank
  whole_vector  IIA with the identity projector (diagnostic only)
  specificity   source with the same variable value: fraction of outputs at t unchanged
  double        all `double` variables patched at once from independent sources

Decision, as in g10_frontier.decide: strong approximate abstraction if agreement >= 0.995 at every
scored t and, in both batches, macro IIA >= 0.90, double >= 0.90, every specificity >= 0.95 and
every IIA - random_max >= 0.30; behavioral hypothesis if only agreement holds; else rejected.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from gwp.analysis.a2_residual import _fit_ridge_tasks
from gwp.analysis.das import train_das, train_das_multi
from gwp.analysis.probes import collect
from gwp.analysis.subspace import choose_rank_causally, patched_predictions, random_projectors
from gwp.groups import get_group, prefix_products, run
from gwp.s3 import expected_after_patches, psc_variables, value_preserving_source, variable_value

REPO = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_model(spec):
    if spec.get("tracr"):
        from gwp.calibration.tracr_torch import TracrTorch
        path = REPO / spec["tracr"]
        return TracrTorch(pickle.load(open(path, "rb")), "S3"), path
    from gwp.evaluate import load_checkpoint_model
    path = REPO / spec["checkpoint"]
    return load_checkpoint_model(path)[0], path


def ridge_basis(model, v, k, x_fit, reg=1e-2, label_pos=None):
    """Orthonormal ridge row-space basis for the variable's one-hot labels (as subspace.ridge_basis)."""
    a = collect(model, x_fit, [v["hook"]])[v["hook"]][:, v["pos"]].double().numpy()
    y = variable_value(v["kind"], psc_variables(x_fit, k), v["pos"] if label_pos is None else label_pos)
    _, fitted = _fit_ridge_tasks(a, [y], reg)
    u, s, _ = np.linalg.svd(fitted[0]["weight"], full_matrices=False)
    tol = s[0] * max(fitted[0]["weight"].shape) * np.finfo(float).eps
    return u[:, : int((s > tol).sum())]


def class_mean_basis(model, v, k, x_fit, label_pos=None):
    """Orthonormal basis of the centered class means of the activation, by singular value."""
    a = collect(model, x_fit, [v["hook"]])[v["hook"]][:, v["pos"]].double().numpy()
    y = variable_value(v["kind"], psc_variables(x_fit, k), v["pos"] if label_pos is None else label_pos)
    mu = a.mean(0)
    M = np.stack([a[y == c].mean(0) - mu for c in np.unique(y)], 1)
    u, s, _ = np.linalg.svd(M, full_matrices=False)
    tol = s[0] * max(M.shape) * np.finfo(float).eps
    return u[:, : int((s > tol).sum())]


def sites_of(v):
    return v.get("sites", [v["pos"]])


def site_patches(v, Ps, src):
    return [(v["hook"], q, P, src) for q, P in zip(sites_of(v), Ps)]


def fit(model, v, spec, x_fit, xa_b, xa_s, x_fit_src=None, train_model=None):
    """Projectors (one per site) for one variable, rank chosen by IIA on the alignment pairs."""
    k, pat = spec["k"], spec.get("parity_at_t", False)
    t = max(spec["ts"])
    tab, ident, _, _ = get_group("S3")
    alignment = spec.get("alignment", "ridge")
    sites = sites_of(v)
    expected = expected_after_patches(xa_b, [(v["kind"], v["pos"], xa_s)], k, pat)[:, t]
    changed = expected != prefix_products(xa_b, tab, ident)[:, t]

    def iia_of(Ps):
        y = patched_predictions(model, xa_b, site_patches(v, Ps, xa_s))[:, t]
        return float((y[changed] == expected[changed]).mean())

    if alignment == "das":
        target = expected_after_patches(x_fit, [(v["kind"], v["pos"], x_fit_src)], k, pat)[:, t]
        das = spec.get("das", {})
        ranks = das.get("ranks", [1, 2, 3, 4, 6, 8])
        m = train_model or model
        kw = dict(steps=das.get("steps", 400), lr=das.get("lr", 1e-2), logit_scale=das.get("logit_scale", 1.0))
        if len(sites) == 1:
            bases = {r: [train_das(m, v["hook"], sites[0], x_fit, x_fit_src, target, t, r,
                                   seed=spec["seeds"]["fit"] + r, **kw)] for r in ranks}
        else:
            bases = {r: train_das_multi(m, v["hook"], sites, x_fit, x_fit_src, target, t, r,
                                        seed=spec["seeds"]["fit"] + r, **kw) for r in ranks}
        proj = lambda r: [B @ B.T for B in bases[r]]
        full = max(ranks)
    else:
        if alignment == "class_means":
            per_site = [class_mean_basis(model, dict(v, pos=q), k, x_fit, label_pos=v["pos"]) for q in sites]
        else:
            per_site = [ridge_basis(model, dict(v, pos=q), k, x_fit, label_pos=v["pos"]) for q in sites]
        full = min(B.shape[1] for B in per_site)
        ranks = sorted({r for r in (1, 2, 3, 4, 5, 6, 8, 16, 32, 48) if r < full} | {full})
        proj = lambda r: [B[:, :r] @ B[:, :r].T for B in per_site]
    rank, curve = choose_rank_causally(lambda r: iia_of(proj(r)), ranks)
    Ps = proj(rank)
    return {"projector": Ps[0], "projectors": Ps,
            "report": {"rank": rank, "full_rank": full, "sites": sites, "alignment_iia_by_rank": curve,
                       "weak_localization": rank >= 48}}


def evaluate_batch(model, spec, fits, rand, xb, xs, xs2, rng):
    k, pat, ts = spec["k"], spec.get("parity_at_t", False), spec["ts"]
    tab, ident, _, _ = get_group("S3")
    truth = prefix_products(xb, tab, ident)
    with torch.no_grad():
        base = run(model, torch.as_tensor(xb)).argmax(-1).numpy()
    res = {"agreement": {t: float((base[:, t] == truth[:, t]).mean()) for t in ts}, "variables": {}}
    for v in spec["variables"]:
        Ps = fits[v["name"]]["projectors"]
        expected = expected_after_patches(xb, [(v["kind"], v["pos"], xs)], k, pat)
        y = patched_predictions(model, xb, site_patches(v, Ps, xs))
        yw = patched_predictions(model, xb, site_patches(v, [np.eye(P.shape[0]) for P in Ps], xs))
        yr = [patched_predictions(model, xb, site_patches(v, Rs, xs)) for Rs in rand[v["name"]]]
        xp = value_preserving_source(xb, v["kind"], v["pos"], k, rng)
        yp = patched_predictions(model, xb, site_patches(v, Ps, xp))
        per_t = {}
        for t in ts:
            if t < v["pos"]:
                continue
            ch = expected[:, t] != truth[:, t]
            if not ch.any():
                continue
            rs = [float((r[ch, t] == expected[ch, t]).mean()) for r in yr]
            per_t[t] = {"iia": float((y[ch, t] == expected[ch, t]).mean()), "n_changed": int(ch.sum()),
                        "random_mean": float(np.mean(rs)), "random_max": float(np.max(rs)),
                        "whole_vector": float((yw[ch, t] == expected[ch, t]).mean()),
                        "specificity": float((yp[:, t] == base[:, t]).mean())}
        res["variables"][v["name"]] = per_t
    names = spec.get("double", [])
    if len(names) >= 2:
        V = {v["name"]: v for v in spec["variables"]}
        srcs = [xs, xs2] + [np.random.default_rng(5000 + j).integers(0, 6, size=xb.shape) for j in range(len(names) - 2)]
        expected = expected_after_patches(xb, [(V[n]["kind"], V[n]["pos"], s) for n, s in zip(names, srcs)], k, pat)
        y = patched_predictions(model, xb, [q for n, s in zip(names, srcs) for q in site_patches(V[n], fits[n]["projectors"], s)])
        res["double"] = {}
        for t in ts:
            if t < max(V[n]["pos"] for n in names):
                continue
            ch = expected[:, t] != truth[:, t]
            res["double"][t] = float((y[ch, t] == expected[ch, t]).mean())
    cells = [c for per_t in res["variables"].values() for c in per_t.values()]
    res["macro_iia"] = float(np.mean([c["iia"] for c in cells]))
    return res


def decide(batches):
    agree = all(a >= 0.995 for b in batches for a in b["agreement"].values())
    causal = all(
        b["macro_iia"] >= 0.90 and all(d >= 0.90 for d in b.get("double", {}).values()) and
        all(c["specificity"] >= 0.95 and c["iia"] - c["random_max"] >= 0.30
            for per_t in b["variables"].values() for c in per_t.values())
        for b in batches)
    if not agree:
        return "rejected"
    return "strong approximate abstraction" if causal else "behavioral hypothesis"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("spec", type=Path)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--n", type=int, default=None, help="override batch sizes (dry runs only)")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    spec = json.loads(args.spec.read_text())
    torch.set_num_threads(args.threads)
    model, model_path = load_model(spec)
    train_model = None
    if spec.get("tracr_train"):
        # DAS gradients vanish through the exact Tracr model's step-like MLPs, so the basis is trained
        # on a soft compile of the same program (same residual layout and embeddings) and scored here.
        from gwp.calibration.tracr_torch import TracrTorch
        train_model = TracrTorch(pickle.load(open(REPO / spec["tracr_train"], "rb")), "S3")
    k, T, seeds = spec["k"], spec["length"], spec["seeds"]
    draw = lambda s, m: np.random.default_rng(s).integers(0, 6, size=(m, T))
    x_fit = draw(seeds["fit"], args.n or spec["n_fit"])
    x_fit_src = draw(seeds["fit"] + 1, args.n or spec["n_fit"])
    xa_b, xa_s = draw(seeds["select"], args.n or spec["n_select"]), draw(seeds["select"] + 1, args.n or spec["n_select"])
    fits, report = {}, {}
    for v in spec["variables"]:
        f = fit(model, v, spec, x_fit, xa_b, xa_s, x_fit_src, train_model)
        fits[v["name"]], report[v["name"]] = f, f["report"]
        if spec.get("tracr"):
            dims = model.dims({"c": "c", "parity_out": "P", "R": "R", "pex": "Pex", "b": "b"}.get(v["kind"], v["kind"]))
            P = f["projector"]
            report[v["name"]]["trace_in_variable_dims"] = float(np.trace(P[np.ix_(dims, dims)]) / max(np.trace(P), 1e-12))
    def rand_for(n):
        nsite = len(fits[n]["projectors"])
        draws = [random_projectors(fits[n]["projector"].shape[0], report[n]["rank"], 20, seeds["random"] + 1000 * j)
                 for j in range(nsite)]
        return [[draws[j][i] for j in range(nsite)] for i in range(20)]

    rand = {n: rand_for(n) for n in fits}
    batches = []
    N = args.n or spec["n_causal"]
    for bs in seeds["batches"]:
        xb, xs, xs2 = (draw(s, N) for s in bs)
        batches.append(evaluate_batch(model, spec, fits, rand, xb, xs, xs2, np.random.default_rng(bs[0] + 7)))
    decision = decide(batches)
    out = {"experiment_id": spec["experiment_id"], "alignment": spec.get("alignment", "ridge"), "spec_sha256": sha(args.spec), "script_sha256": sha(__file__),
           "model_sha256": sha(model_path), "decision": decision, "fits": report, "batches": batches}
    output = args.output or REPO / "artifacts" / "analysis" / f"{spec['experiment_id']}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, indent=1))
    print(spec["experiment_id"], "->", decision)
    print(" fits:", json.dumps(report))
    for j, b in enumerate(batches):
        print(f" batch {j}: agreement {min(b['agreement'].values()):.4f} macro {b['macro_iia']:.3f} double",
              {t: round(d, 3) for t, d in b.get("double", {}).items()})
        for name, per_t in b["variables"].items():
            for t, c in per_t.items():
                print(f"   {name} t={t}", {a: round(x, 3) for a, x in c.items() if isinstance(x, float)}, "n", c["n_changed"])


if __name__ == "__main__":
    main()
