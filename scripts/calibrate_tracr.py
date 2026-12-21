"""Tracr transfer check of the q2-q3 G10 pipeline (experiment q2q3-tracr-calibration-001).

Runs the unchanged evaluate_batch / decide from scripts/g10_frontier.py, with the same
alignments as the learned-model runs, on Tracr-compiled Hillis-Steele programs for S3 and A5
(artifacts/calibration/tracr_hs_{S3,A5}.pkl, made by gwp.calibration.tracr_torch). Ground
truth: pair(t) = x_{t-1} x_t lives in the compiler-labelled `pair` dimensions of the layer-1
output, and the output at t = 3 is pair(1) * pair(3).

Registered expectations (logged before the first run):
  E1 true route, ridge subspace: strong approximate abstraction; each variable's IIA >= 0.99;
     >= 0.90 of each projector's trace inside the `pair` dimensions        (S3 and A5)
  E2 wrong route [0,0]@0 x [1,3]@3, ridge subspace: not strong                (S3 and A5)
  E3 true route, irrep-auto subspace: strong, and all of 3, 3', 4, 5 chosen   (A5)
  E4 true route, irrep-3-only subspace: not strong (macro IIA < 0.90)         (A5)
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from g10_frontier import decide, evaluate_batch  # noqa: E402

from gwp.analysis.subspace import (fit_irrep_auto_subspace, fit_irrep_subspace, fit_variable,  # noqa: E402
                                   random_projectors)
from gwp.calibration.tracr_torch import TracrTorch  # noqa: E402
from gwp.groups import get_group  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
V = lambda n, p, iv: {"name": n, "hook": "resid_post0", "pos": p, "interval": iv}
TRUE = {"t": 3, "variables": [V("P01@1", 1, [0, 1]), V("W23@3", 3, [2, 3])], "route": ["P01@1", "W23@3"]}
WRONG = {"t": 3, "variables": [V("X0@0", 0, [0, 0]), V("W13@3", 3, [1, 3])], "route": ["X0@0", "W13@3"]}


def run_case(model, group, spec, alignment, seed):
    tab, ident, els, _ = get_group(group)
    n = len(tab)
    inverse = np.array([np.flatnonzero(tab[g] == ident)[0] for g in range(n)])
    draw = lambda s, m: np.random.default_rng(s).integers(0, n, size=(m, 4))
    fits, report = {}, {}
    for v in spec["variables"]:
        iv = tuple(v["interval"])
        if alignment == "ridge":
            f = fit_variable(model, v["hook"], v["pos"], iv, draw(seed, 8000), draw(seed + 1, 4000), tab, ident)
            P, extra = f["projector"], {"rank": f["selected"]["rank"]}
        elif alignment == "irrep_auto":
            P, r2s, chosen = fit_irrep_auto_subspace(model, v["hook"], v["pos"], iv, draw(seed, 16000), tab, ident, els)
            extra = {"rank": int(round(np.trace(P))), "irreps": chosen}
        else:
            P, r2 = fit_irrep_subspace(model, v["hook"], v["pos"], iv, draw(seed, 16000), tab, ident, els, irrep="3")
            extra = {"rank": 9, "r2": r2}
        pair = model.dims("pair")
        extra["trace_in_pair_dims"] = float(np.trace(P[np.ix_(pair, pair)]) / max(np.trace(P), 1e-12))
        fits[v["name"]], report[v["name"]] = {"projector": P}, extra
    rand = {k: random_projectors(fits[k]["projector"].shape[0], max(1, report[k]["rank"]), 20, seed + 2) for k in fits}
    batches = []
    for b in (seed + 10, seed + 20):
        xb, xs, xs2, xc = (draw(b + i, 10000) for i in range(4))
        batches.append(evaluate_batch(model, spec, fits, xb, xs, xs2, xc, tab, ident, inverse,
                                      np.random.default_rng(b + 7), rand))
    return {"decision": decide(batches), "fits": report, "batches": batches}


def main():
    torch.set_num_threads(2)
    out, seed = {}, 45000
    cases = [("S3", "true", TRUE, "ridge"), ("S3", "wrong", WRONG, "ridge"),
             ("A5", "true", TRUE, "ridge"), ("A5", "wrong", WRONG, "ridge"),
             ("A5", "true", TRUE, "irrep_auto"), ("A5", "true", TRUE, "irrep3")]
    for group, route, spec, alignment in cases:
        model = TracrTorch(pickle.load(open(REPO / f"artifacts/calibration/tracr_hs_{group}.pkl", "rb")), group)
        r = run_case(model, group, spec, alignment, seed)
        seed += 100
        key = f"{group}-{route}-{alignment}"
        out[key] = r
        print(key, "->", r["decision"], json.dumps(r["fits"]))
        for k, b in enumerate(r["batches"]):
            print(f"   batch {k}: agreement {b['agreement']:.4f} macro {b['macro_iia']:.3f} double {b['double']:.3f}",
                  {n: {a: round(c, 3) for a, c in x.items() if isinstance(c, float)} for n, x in b["variables"].items()})
    e = lambda k: out[k]
    checks = {
        "E1": all(e(f"{g}-true-ridge")["decision"] == "strong approximate abstraction"
                  and all(v["iia"] >= 0.99 for b in e(f"{g}-true-ridge")["batches"] for v in b["variables"].values())
                  and all(f["trace_in_pair_dims"] >= 0.90 for f in e(f"{g}-true-ridge")["fits"].values()) for g in ("S3", "A5")),
        "E2": all(e(f"{g}-wrong-ridge")["decision"] != "strong approximate abstraction" for g in ("S3", "A5")),
        "E3": e("A5-true-irrep_auto")["decision"] == "strong approximate abstraction"
              and all(set(f["irreps"]) == {"3", "3'", "4", "5"} for f in e("A5-true-irrep_auto")["fits"].values()),
        "E4": all(b["macro_iia"] < 0.90 for b in e("A5-true-irrep3")["batches"]),
    }
    print("checks:", checks)
    (REPO / "artifacts/calibration/q2q3-tracr-calibration-001.json").write_text(json.dumps({"checks": checks, "cases": out}, indent=1))


if __name__ == "__main__":
    main()
