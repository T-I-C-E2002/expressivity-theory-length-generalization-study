"""Full position-dependent program test on A5_L2_d64_m512_T8_rope_c0_s0, outputs t = 0..5.

Experiment q2q3-kary-program-001 (Q2_Q3_PLAN.md section 6.0). The program, the predictions
and the decision rule below were written, hashed and logged in docs/a2/experiment_log.jsonl
before this script was first run on the checkpoint. Do not edit them; register a new
experiment instead.

Program P (gwp.reference):
  layer 1 (block 0) holds, at every position p, the token, pair and triple ending at p:
      held(p) = window_holdings(p, (1, 2, 3))
  layer 2 (block 1) outputs, at t, the product along one of the admissible routes
      binary_prefix_routes(t, held): [0, t] held at t, or [0, j] held at j then [j+1, t] held at t.
  Read positions R(t): every position in some route. R(0..2) = {0..t}, R(3) = {0, 1, 2, 3},
  R(4) = {1, 2, 4}, R(5) = {2, 5}. No route exists at t = 6, so coverage is 6.
P was formed after q2q3-kary-discovery-001 (layer-1 holdings) and q2q3-kary-iia-001 (whose
secondary results showed several routes at t = 3 and 4). It admits every binary route the
layer-1 holdings allow, not only the routes seen there. Inputs here use fresh seeds.

Intervention: replace the layer-1 output vector (resid_post0) at chosen real positions with
its value from source sequences; read the model output at t. A route's prediction takes each
part's interval product from the sequence assigned to that part's position (base if unpatched).
20,000 pairs; seeds base 32000, sources s1 32001 and s2 32002, controls c1 32003 and c2 32004.

Tests (each is one line in the report):
  single(t, p), p in R(t), source s1:
      set-IIA = among pairs where some route's prediction differs from the base prefix, the
      fraction whose output equals one of the routes' predictions. Pass: >= 0.90.
  single(t, p), p not in R(t): fraction of outputs unchanged by the patch. Pass: >= 0.90.
  double(t), t in {3, 4, 5}: positions R(t) minus {t} from s1, position t from s2; every route
      reads t, so the set excludes the unpatched value. Pass: set-IIA >= 0.90.
  control, for every single(t, p) with p in R(t) and every double(t): the same set built only
      from routes that read a patched position, with c1 / c2 in place of s1 / s2. Pass: control
      <= 0.10 and set-IIA minus control >= 0.30.
Decision: P supported for t = 0..5 if every test passes; otherwise P rejected, listing the
failed tests. Route usage (which route's prediction the output matched) is reported for
description and is not part of the decision.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from gwp.analysis.patching import patched_predictions_multi
from gwp.analysis.probes import interval_products
from gwp.evaluate import load_checkpoint_model
from gwp.groups import get_group, prefix_products, run
from gwp.reference import binary_prefix_routes, window_holdings

REPO = Path(__file__).resolve().parents[1]
CKPT = REPO / "artifacts" / "sweeps" / "validation_cpu" / "runs" / "A5_L2_d64_m512_T8_rope_c0_s0.pt"
OUT = REPO / "artifacts" / "analysis" / "kary_program_001.json"
N = 20_000
TS = range(6)


def held(p):
    return window_holdings(p, (1, 2, 3))


def routes(t):
    return binary_prefix_routes(t, held)


def reads(t):
    return sorted({q for r in routes(t) for q, _ in r})


def route_preds(route, assign, xb, tab, ident):
    out = None
    for q, (i, j) in route:
        v = interval_products(assign.get(q, xb), tab, ident, i, j)
        out = v if out is None else tab[out, v]
    return out


def set_test(model, xb, assign, ctrl_assign, t, tab, ident, pred_base, truth):
    y = patched_predictions_multi(model, xb, "resid_post0", assign)[:, t]
    rs = routes(t)
    preds = np.stack([route_preds(r, assign, xb, tab, ident) for r in rs])          # [R, N]
    changed = (preds != truth[None]).any(0)
    in_set = (preds == y[None]).any(0)
    moving = [k for k, r in enumerate(rs) if any(q in assign for q, _ in r)]
    cpreds = np.stack([route_preds(rs[k], ctrl_assign, xb, tab, ident) for k in moving])
    c_in = (cpreds == y[None]).any(0)
    usage = {"route_" + "+".join(f"{iv[0]}-{iv[1]}@{q}" for q, iv in r): float((preds[k] == y)[changed].mean())
             for k, r in enumerate(rs)}
    return {"set_iia": float(in_set[changed].mean()), "control": float(c_in[changed].mean()),
            "n_changed": int(changed.sum()), "unchanged": float((y == pred_base[:, t]).mean()),
            "route_match": usage}


def main():
    torch.set_num_threads(1)
    model, ckpt = load_checkpoint_model(CKPT)
    tab, ident, _, _ = get_group(ckpt["config"]["group"])
    T = ckpt["config"]["T"]
    xb, s1, s2, c1, c2 = (np.random.default_rng(s).integers(0, 60, size=(N, T))
                          for s in (32000, 32001, 32002, 32003, 32004))
    with torch.no_grad():
        pred_base = run(model, torch.as_tensor(xb)).argmax(-1).numpy()
    truth_all = prefix_products(xb, tab, ident)

    tests, failed = {}, []
    for t in TS:
        truth = truth_all[:, t]
        for p in range(t + 1):
            key = f"single t{t} p{p}"
            if p in reads(t):
                r = set_test(model, xb, {p: s1}, {p: c1}, t, tab, ident, pred_base, truth)
                r["pass"] = r["set_iia"] >= 0.90 and r["control"] <= 0.10 and r["set_iia"] - r["control"] >= 0.30
            else:
                y = patched_predictions_multi(model, xb, "resid_post0", {p: s1})[:, t]
                r = {"unchanged": float((y == pred_base[:, t]).mean())}
                r["pass"] = r["unchanged"] >= 0.90
            tests[key] = r
        if t >= 3:
            assign = {q: s1 for q in reads(t) if q != t} | {t: s2}
            ctrl = {q: c1 for q in reads(t) if q != t} | {t: c2}
            r = set_test(model, xb, assign, ctrl, t, tab, ident, pred_base, truth)
            r["pass"] = r["set_iia"] >= 0.90 and r["control"] <= 0.10 and r["set_iia"] - r["control"] >= 0.30
            tests[f"double t{t}"] = r
    failed = [k for k, v in tests.items() if not v["pass"]]
    decision = ("P supported for t = 0..5" if not failed
                else f"P rejected ({len(failed)} of {len(tests)} tests failed: {', '.join(failed)})")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "experiment_id": "q2q3-kary-program-001",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "checkpoint_sha256": hashlib.sha256(CKPT.read_bytes()).hexdigest(),
        "decision": decision, "n_tests": len(tests), "failed": failed, "tests": tests}, indent=1))
    print(decision)
    for k, v in tests.items():
        nums = {a: round(b, 3) for a, b in v.items() if isinstance(b, float)}
        print(f"  {'PASS' if v['pass'] else 'FAIL'} {k:16s} {nums}")


if __name__ == "__main__":
    main()
