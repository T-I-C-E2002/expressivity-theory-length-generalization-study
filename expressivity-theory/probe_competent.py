"""Window-product probes restricted to positions inside the model's competent range."""
import json, sys
import numpy as np, torch
from analyze_groups import load, fit_probe
from groups import sample, run, window_products
from model import cache_hooks
out = {}
for name in sys.argv[1:]:
    m, cfg, tab, ident, sign = load(name); n = len(tab); L = cfg["L"]; brk = cfg["break90"]
    rng = np.random.default_rng(7)
    x = sample(3000, brk, n, rng)
    names = [f"resid_pre{l}" for l in range(L)] + ["resid_final"]
    hk, st = cache_hooks(names)
    with torch.no_grad(): run(m, x, hk)
    tbl = {}
    for w in range(1, brk + 1):
        y = window_products(x, tab, ident, w)
        t0 = w - 1  # full windows only, positions t0..brk-1 (all inside competence)
        ys = torch.tensor(y[:, t0:]).reshape(-1); h = len(ys) // 2
        tbl[w] = [fit_probe(st[nm][:, t0 + 1:].reshape(-1, st[nm].shape[-1])[:h], ys[:h],
                            st[nm][:, t0 + 1:].reshape(-1, st[nm].shape[-1])[h:], ys[h:], n) for nm in names]
    out[name] = dict(break90=brk, L=L, probes=tbl)
    print(name, "break", brk)
    print("   w: " + " ".join(f"{w:>5}" for w in tbl))
    for li in range(L + 1):
        print(f"  l{li}: " + " ".join(f"{tbl[w][li]:5.2f}" for w in tbl))
json.dump(out, open("/home/claude/runs/probe_competent.json", "w"))
