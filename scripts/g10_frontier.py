"""a2 gate G10 at a frontier position, on aligned subspaces (Q2_Q3_PLAN.md sections 6.1-6.2).

A spec (JSON) names a checkpoint, a frontier output position t, the program's variables
(hook, real position, interval) and the route: the ordered list of variables whose product is
the output at t. The script fits one subspace per variable on a discovery split, selects its
rank on an alignment split, and evaluates on two fixed causal batches:

  agreement        model output at t equals the program (the true prefix, since the route tiles
                   [0, t]) on the causal base sequences
  iia              changed-case IIA of a single projected patch of the variable from a source
  specificity      product-preserving source (tokens inside the interval resampled, product
                   kept): fraction of outputs unchanged (intervals of length >= 2 only)
  random           IIA of 20 random projectors of the same rank (mean and max)
  shuffled         agreement with the prediction built from an unrelated sequence
  whole_vector     IIA with the identity projector (diagnostic only)
  double           all route variables patched from independent sources at once

Decision (a2 Stage 10, applied at the frontier position):
  strong approximate abstraction  agreement >= 0.995, and in both batches: macro IIA over
      variables >= 0.90, double-patch IIA >= 0.90, every specificity >= 0.95, and every
      variable's IIA minus its best random control >= 0.30
  behavioral hypothesis           agreement >= 0.995 but some causal criterion fails
  rejected                        agreement < 0.995
Ranks >= 48 of 64 are flagged as weak localization, as in G9; the flag does not change the
decision.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from gwp.analysis.probes import interval_products
from gwp.analysis.subspace import (fit_variable, patched_predictions, product_preserving_source,
                                   random_projectors)
from gwp.evaluate import load_checkpoint_model
from gwp.groups import get_group, run

REPO = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def route_value(spec_vars, route, assign, xb, tab, ident):
    out = None
    for name in route:
        i, j = spec_vars[name]["interval"]
        v = interval_products(assign.get(name, xb), tab, ident, i, j)
        out = v if out is None else tab[out, v]
    return out


def evaluate_batch(model, spec, fits, xb, xs, xs2, xc, tab, ident, inverse, rng, rand):
    t, route, V = spec["t"], spec["route"], {v["name"]: v for v in spec["variables"]}
    with torch.no_grad():
        base_out = run(model, torch.as_tensor(xb)).argmax(-1).numpy()[:, t]
    truth = route_value(V, route, {}, xb, tab, ident)
    res = {"agreement": float((base_out == truth).mean()), "variables": {}}
    for name in route:
        v, P = V[name], fits[name]["projector"]
        expected = route_value(V, route, {name: xs}, xb, tab, ident)
        shuffled = route_value(V, route, {name: xc}, xb, tab, ident)
        changed = expected != truth

        def iia(proj):
            y = patched_predictions(model, xb, [(v["hook"], v["pos"], proj, xs)])[:, t]
            return float((y[changed] == expected[changed]).mean()), y

        a, y = iia(P)
        r = {"iia": a, "n_changed": int(changed.sum()),
             "shuffled": float((y[changed] == shuffled[changed]).mean()),
             "whole_vector": iia(np.eye(P.shape[0]))[0]}
        rs = [iia(R)[0] for R in rand[name]]
        r["random_mean"], r["random_max"] = float(np.mean(rs)), float(np.max(rs))
        i, j = v["interval"]
        if j > i:
            xp = product_preserving_source(xb, (i, j), tab, ident, inverse, rng)
            yp = patched_predictions(model, xb, [(v["hook"], v["pos"], P, xp)])[:, t]
            r["specificity"] = float((yp == base_out).mean())
        res["variables"][name] = r
    sources = [xs, xs2] + [np.random.default_rng(1000 + k).integers(0, len(tab), size=xb.shape)
                           for k in range(max(0, len(route) - 2))]
    assign = {name: sources[k] for k, name in enumerate(route)}
    expected = route_value(V, route, assign, xb, tab, ident)
    y = patched_predictions(model, xb, [(V[n]["hook"], V[n]["pos"], fits[n]["projector"], assign[n])
                                        for n in route])[:, t]
    changed = expected != truth
    res["double"] = float((y[changed] == expected[changed]).mean())
    res["macro_iia"] = float(np.mean([res["variables"][n]["iia"] for n in route]))
    return res


def decide(batches):
    agree = min(b["agreement"] for b in batches) >= 0.995
    causal = all(
        b["macro_iia"] >= 0.90 and b["double"] >= 0.90 and
        all(v.get("specificity", 1.0) >= 0.95 and v["iia"] - v["random_max"] >= 0.30
            for v in b["variables"].values())
        for b in batches)
    if not agree:
        return "rejected"
    return "strong approximate abstraction" if causal else "behavioral hypothesis"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("spec", type=Path)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--n", type=int, default=None, help="override batch size (dry runs only)")
    args = ap.parse_args()
    spec = json.loads(args.spec.read_text())
    torch.set_num_threads(1)
    ckpt_path = REPO / spec["checkpoint"]
    model, ckpt = load_checkpoint_model(ckpt_path)
    tab, ident, _, _ = get_group(ckpt["config"]["group"])
    inverse = np.array([np.flatnonzero(tab[g] == ident)[0] for g in range(len(tab))])
    n = len(tab)
    T = spec["t"] + 1
    seeds = spec["seeds"]
    N = args.n or spec["n_causal"]
    draw = lambda s, m: np.random.default_rng(s).integers(0, n, size=(m, T))
    x_fit, x_sel = draw(seeds["fit"], args.n or spec["n_fit"]), draw(seeds["select"], args.n or spec["n_select"])

    fits, fit_report = {}, {}
    for v in spec["variables"]:
        f = fit_variable(model, v["hook"], v["pos"], tuple(v["interval"]), x_fit, x_sel, tab, ident)
        fits[v["name"]] = f
        fit_report[v["name"]] = {"rank": f["selected"]["rank"], "regularization": f["selected"]["regularization"],
                                 "selection_accuracy": f["selected"]["score"],
                                 "weak_localization": f["selected"]["rank"] >= 48}
    rand = {name: random_projectors(fits[name]["projector"].shape[0], fit_report[name]["rank"], 20, seeds["random"])
            for name in fits}
    batches = []
    for k, bs in enumerate(seeds["batches"]):
        xb, xs, xs2, xc = (draw(s, N) for s in bs)
        rng = np.random.default_rng(bs[0] + 7)
        batches.append(evaluate_batch(model, spec, fits, xb, xs, xs2, xc, tab, ident, inverse, rng, rand))
    decision = decide(batches)
    out = {"experiment_id": spec["experiment_id"], "spec_sha256": sha(args.spec),
           "script_sha256": sha(__file__), "checkpoint_sha256": sha(ckpt_path),
           "decision": decision, "fits": fit_report, "batches": batches}
    output = args.output or REPO / "artifacts" / "analysis" / f"{spec['experiment_id']}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, indent=1))
    print(spec["experiment_id"], "->", decision)
    print(" fits:", json.dumps(fit_report))
    for k, b in enumerate(batches):
        print(f" batch {k}: agreement {b['agreement']:.4f} macro {b['macro_iia']:.3f} double {b['double']:.3f}")
        for name, r in b["variables"].items():
            print("   ", name, {a: round(c, 3) for a, c in r.items() if isinstance(c, float)}, "n_changed", r["n_changed"])


if __name__ == "__main__":
    main()
