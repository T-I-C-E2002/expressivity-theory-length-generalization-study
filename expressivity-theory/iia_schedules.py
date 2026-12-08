"""Interchange interventions on the 'block prefix' variable of the extracted A5 schedules.
Patch the residual after layer k at position p (claimed to hold the prefix x[0..p]) with the
same residual from a source sequence. Program prediction for every position u:
   u <  p : unchanged
   u >= p : src_prefix[0..p] * base[p+1..u]       (if u reads the block prefix from p)
"""
import json
import numpy as np, torch
from analyze_groups import load
from groups import sample, run, prefix_products
from model import cache_hooks

def seg(x, tab, ident, s, e):
    cur = np.full(len(x), ident)
    for i in range(s, e + 1): cur = tab[cur, x[:, i]]
    return cur

R = {}
for name, k, p in [("A5_L3_d64_T64_s0_c1", 2, 3), ("A5_L4_d64_T64_s0_c1", 3, 4), ("A5_L4_d64_T64_s0_c1", 2, 2),
                   ("A5_L2_d64_T64_s0", 1, 1)]:
    m, cfg, tab, ident, sign = load(name); brk = cfg["break90"]; L = cfg["L"]
    rng = np.random.default_rng(3); N = 4000
    x = sample(N, brk, 60, rng); xs = sample(N, brk, 60, rng)
    nm = f"resid_pre{k}" if k < L else "resid_final"
    hk, st = cache_hooks([nm])
    with torch.no_grad():
        run(m, xs, hk); src = st[nm]
        def f(r): r = r.clone(); r[:, p + 1] = src[:, p + 1]; return r
        base = run(m, x).argmax(-1).numpy(); pat = run(m, x, {nm: f}).argmax(-1).numpy()
    sp = prefix_products(xs, tab, ident)[:, p]
    pred = base.copy()
    for u in range(p, brk):
        pred[:, u] = sp if u == p else tab[sp, seg(x, tab, ident, p + 1, u)]
    per = [(u, float((pat[:, u] == pred[:, u]).mean()), float((pat[:, u] != base[:, u]).mean())) for u in range(brk)]
    R[f"{name}|k{k}|p{p}"] = per
    print(name, f"patch after layer {k} at pos {p}:  u:(IIA, frac changed)",
          " ".join(f"{u}:({a:.2f},{c:.2f})" for u, a, c in per))
json.dump(R, open("/home/claude/runs/iia_schedules.json", "w"))
