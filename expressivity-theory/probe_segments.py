"""For each layer and position t (inside competence), which segment products x[s..e] (e<=t) are
linearly decodable from the residual at t?  Reveals the parallel-prefix schedule."""
import json, sys
import numpy as np, torch
from analyze_groups import load, fit_probe
from groups import sample, run
from model import cache_hooks

def seg_prod(x, tab, ident, s, e):
    cur = np.full(len(x), ident)
    for i in range(s, e + 1): cur = tab[cur, x[:, i]]
    return cur

out = {}
for name in sys.argv[1:]:
    m, cfg, tab, ident, sign = load(name); n = len(tab); L = cfg["L"]; brk = cfg["break90"]
    rng = np.random.default_rng(13)
    x = sample(5000, brk, n, rng)
    names = [f"resid_pre{l}" for l in range(L)] + ["resid_final"]
    hk, st = cache_hooks(names)
    with torch.no_grad(): run(m, x, hk)
    res = {}
    print(name, "break", brk, "-- decodable segments [s..e] (acc>=0.9) per layer at each position")
    for li in range(1, L):
        line = []
        for t in range(brk):
            H = st[names[li]][:, t + 1]; h = len(H) // 2
            found = []
            for e in range(t + 1):
                for s in range(e + 1):
                    if s == e == t: continue  # raw token, trivially present
                    ys = torch.tensor(seg_prod(x, tab, ident, s, e))
                    a = fit_probe(H[:h], ys[:h], H[h:], ys[h:], n, steps=150)
                    res[f"{li}|{t}|{s}|{e}"] = a
                    if a >= 0.9: found.append(f"[{s}..{e}]")
            line.append(f"t{t}:" + ",".join(found))
        print(f"  after layer {li}: " + "  ".join(line))
    out[name] = res
json.dump(out, open("/home/claude/runs/probe_segments.json", "w"))
