"""Tracr transfer check of the DAS alignment (experiment q2q3-tracr-das-calibration-001).

DAS could not be calibrated on the Tracr PSC model (its numerical-to-categorical MLPs pass no
gradient; q2q3-s3-discovery-004). The Tracr Hillis-Steele programs use categorical lookups only,
so they are the calibration target here. Same programs, routes, causal batches, controls and
decision rule as scripts/calibrate_tracr.py (via scripts/g10_frontier.py, unchanged); only the
alignment differs: gwp.analysis.das, trained on fit pairs toward the route's output at t = 3,
logit scale 20 (Tracr outputs residual values in [0, 1]), rank chosen causally (ranks 1, 2, 4, 6,
8) on a separate alignment split.

Registered expectations (logged before the first run):
  E1 true route [0,1]@1 x [2,3]@3: strong approximate abstraction; every variable's IIA >= 0.99;
     >= 0.50 of each projector's trace inside the compiler's `pair` dimensions       (S3 and A5)
  E2 wrong route [0,0]@0 x [1,3]@3: not strong                                        (S3 and A5)

Usage: PYTHONPATH=src python scripts/calibrate_tracr_das.py [--groups S3 A5] [--n N]
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from g10_frontier import decide, evaluate_batch, route_value  # noqa: E402

from gwp.analysis.das import train_das  # noqa: E402
from gwp.analysis.subspace import choose_rank_causally, patched_predictions, random_projectors  # noqa: E402
from gwp.calibration.tracr_torch import TracrTorch  # noqa: E402
from gwp.groups import get_group  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
V = lambda n, p, iv: {"name": n, "hook": "resid_post0", "pos": p, "interval": iv}
TRUE = {"t": 3, "variables": [V("P01@1", 1, [0, 1]), V("W23@3", 3, [2, 3])], "route": ["P01@1", "W23@3"]}
WRONG = {"t": 3, "variables": [V("X0@0", 0, [0, 0]), V("W13@3", 3, [1, 3])], "route": ["X0@0", "W13@3"]}
RANKS = [1, 2, 4, 6, 8]


def run_case(model, group, spec, seed, n):
    tab, ident, _, _ = get_group(group)
    G = len(tab)
    inverse = np.array([np.flatnonzero(tab[g] == ident)[0] for g in range(G)])
    draw = lambda s, m: np.random.default_rng(s).integers(0, G, size=(m, 4))
    Vs = {v["name"]: v for v in spec["variables"]}
    x_fit, x_fit_src = draw(seed, n), draw(seed + 1, n)
    xa_b, xa_s = draw(seed + 50, n // 2), draw(seed + 51, n // 2)
    truth_a = route_value(Vs, spec["route"], {}, xa_b, tab, ident)
    fits, report = {}, {}
    for v in spec["variables"]:
        name = v["name"]
        target = route_value(Vs, spec["route"], {name: x_fit_src}, x_fit, tab, ident)
        bases = {r: train_das(model, v["hook"], v["pos"], x_fit, x_fit_src, target, spec["t"], r,
                              steps=400, lr=1e-2, seed=seed + r, logit_scale=20.0) for r in RANKS}
        expected = route_value(Vs, spec["route"], {name: xa_s}, xa_b, tab, ident)
        changed = expected != truth_a

        def iia_at(r):
            y = patched_predictions(model, xa_b, [(v["hook"], v["pos"], bases[r] @ bases[r].T, xa_s)])[:, spec["t"]]
            return float((y[changed] == expected[changed]).mean())

        rank, curve = choose_rank_causally(iia_at, RANKS)
        P = bases[rank] @ bases[rank].T
        pair = model.dims("pair")
        fits[name] = {"projector": P}
        report[name] = {"rank": rank, "alignment_iia_by_rank": curve,
                        "trace_in_pair_dims": float(np.trace(P[np.ix_(pair, pair)]) / np.trace(P))}
    rand = {k: random_projectors(fits[k]["projector"].shape[0], report[k]["rank"], 20, seed + 2) for k in fits}
    batches = []
    for b in (seed + 10, seed + 20):
        xb, xs, xs2, xc = (draw(b + i, n) for i in range(4))
        batches.append(evaluate_batch(model, spec, fits, xb, xs, xs2, xc, tab, ident, inverse,
                                      np.random.default_rng(b + 7), rand))
    return {"decision": decide(batches), "fits": report, "batches": batches}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", default=["S3", "A5"])
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=67000)
    ap.add_argument("--output", type=Path, default=REPO / "artifacts/calibration/q2q3-tracr-das-calibration-001.json")
    args = ap.parse_args()
    torch.set_num_threads(2)
    out, seed = {}, args.seed
    for group in args.groups:
        model = TracrTorch(pickle.load(open(REPO / f"artifacts/calibration/tracr_hs_{group}.pkl", "rb")), group)
        for route, spec in (("true", TRUE), ("wrong", WRONG)):
            r = run_case(model, group, spec, seed, args.n)
            seed += 100
            out[f"{group}-{route}"] = r
            print(f"{group}-{route}", "->", r["decision"], json.dumps(r["fits"]), flush=True)
            for k, b in enumerate(r["batches"]):
                print(f"   batch {k}: agreement {b['agreement']:.4f} macro {b['macro_iia']:.3f} double {b['double']:.3f}",
                      {n: {a: round(c, 3) for a, c in x.items() if isinstance(c, float)} for n, x in b["variables"].items()})
    checks = {
        "E1": all(out[f"{g}-true"]["decision"] == "strong approximate abstraction"
                  and all(v["iia"] >= 0.99 for b in out[f"{g}-true"]["batches"] for v in b["variables"].values())
                  and all(f["trace_in_pair_dims"] >= 0.50 for f in out[f"{g}-true"]["fits"].values()) for g in args.groups),
        "E2": all(out[f"{g}-wrong"]["decision"] != "strong approximate abstraction" for g in args.groups),
    }
    print("checks:", checks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"checks": checks, "cases": out}, indent=1))


if __name__ == "__main__":
    main()
