"""G10 at a frontier position with ridge subspaces whose rank is chosen causally.

Fixes the rank rule that failed the Tracr transfer check (q2q3-tracr-calibration-001, E1):
a2's rule picks the lowest rank with the best decoding accuracy, which can decode a variable
without carrying it. Here the basis is the same ridge row space (subspace.ridge_basis), but the
rank is the smallest one whose single-variable IIA on a separate alignment split is within 0.01
of the best rank's (subspace.choose_rank_causally). The causal batches, controls and decision
rule are those of scripts/g10_frontier.py, unchanged.

Alignment split: 3,000 base/source pairs, seeds spec fit seed + 2000 / + 2001. Fit data: spec
fit seed + 2002 (8,000 sequences). Rank grid 1, 2, 4, 8, 16, 32, 48 and the full numerical rank.
`--tracr GROUP` loads artifacts/calibration/tracr_hs_GROUP.pkl instead of a gwp checkpoint.
"""
import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from g10_frontier import decide, evaluate_batch, route_value, sha  # noqa: E402

from gwp.analysis.subspace import (choose_rank_causally, patched_predictions,  # noqa: E402
                                   random_projectors, ridge_basis)
from gwp.evaluate import load_checkpoint_model  # noqa: E402
from gwp.groups import get_group  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec", type=Path)
    ap.add_argument("--tracr")
    ap.add_argument("--n", type=int)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    spec = json.loads(args.spec.read_text())
    torch.set_num_threads(1)
    if args.tracr:
        from gwp.calibration.tracr_torch import TracrTorch
        path = REPO / f"artifacts/calibration/tracr_hs_{args.tracr}.pkl"
        model, group = TracrTorch(pickle.load(open(path, "rb")), args.tracr), args.tracr
    else:
        path = REPO / spec["checkpoint"]
        model, ckpt = load_checkpoint_model(path)
        group = ckpt["config"]["group"]
    tab, ident, _, _ = get_group(group)
    n = len(tab)
    inverse = np.array([np.flatnonzero(tab[g] == ident)[0] for g in range(n)])
    t, T, seeds = spec["t"], spec["t"] + 1, spec["seeds"]
    N = args.n or spec["n_causal"]
    draw = lambda s, m: np.random.default_rng(s).integers(0, n, size=(m, T))
    V = {v["name"]: v for v in spec["variables"]}
    xa_b, xa_s = draw(seeds["fit"] + 2000, args.n or 3000), draw(seeds["fit"] + 2001, args.n or 3000)
    truth_a = route_value(V, spec["route"], {}, xa_b, tab, ident)
    fits, report = {}, {}
    for name, v in V.items():
        basis = ridge_basis(model, v["hook"], v["pos"], tuple(v["interval"]), draw(seeds["fit"] + 2002, args.n or 8000), tab, ident)
        full = basis.shape[1]
        ranks = sorted({r for r in (1, 2, 4, 8, 16, 32, 48) if r < full} | {full})
        expected = route_value(V, spec["route"], {name: xa_s}, xa_b, tab, ident)
        changed = expected != truth_a

        def iia_at(r, v=v, basis=basis, expected=expected, changed=changed):
            P = basis[:, :r] @ basis[:, :r].T
            y = patched_predictions(model, xa_b, [(v["hook"], v["pos"], P, xa_s)])[:, t]
            return float((y[changed] == expected[changed]).mean())

        rank, curve = choose_rank_causally(iia_at, ranks)
        fits[name] = {"projector": basis[:, :rank] @ basis[:, :rank].T}
        report[name] = {"rank": rank, "full_rank": full, "alignment_iia_by_rank": curve, "weak_localization": rank >= 48}
        if args.tracr:
            pair = model.dims("pair")
            P = fits[name]["projector"]
            report[name]["trace_in_pair_dims"] = float(np.trace(P[np.ix_(pair, pair)]) / np.trace(P))
    rand = {k: random_projectors(fits[k]["projector"].shape[0], report[k]["rank"], 20, seeds["random"] + 2000) for k in fits}
    batches = []
    for bs in seeds["batches"]:
        xb, xs, xs2, xc = (draw(s, N) for s in bs)
        batches.append(evaluate_batch(model, spec, fits, xb, xs, xs2, xc, tab, ident, inverse,
                                      np.random.default_rng(bs[0] + 7), rand))
    tag = f"-causalrank{'-tracr-' + args.tracr if args.tracr else ''}"
    out = {"experiment_id": spec["experiment_id"] + tag, "spec_sha256": sha(args.spec), "script_sha256": sha(__file__),
           "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "decision": decide(batches), "fits": report, "batches": batches}
    dest = args.output or REPO / "artifacts/analysis" / f"{out['experiment_id']}.json"
    dest.write_text(json.dumps(out, indent=1))
    print(out["experiment_id"], "->", out["decision"], json.dumps({k: {a: b for a, b in v.items() if a != "alignment_iia_by_rank"} for k, v in report.items()}))
    for k, b in enumerate(batches):
        print(f" batch {k}: agreement {b['agreement']:.4f} macro {b['macro_iia']:.3f} double {b['double']:.3f}",
              {nm: {a: round(c, 3) for a, c in x.items() if isinstance(c, float)} for nm, x in b["variables"].items()})


if __name__ == "__main__":
    main()
