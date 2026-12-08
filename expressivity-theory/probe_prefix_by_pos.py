"""At which layer does prefix(t) become linearly decodable, per position t (inside competence)?
Hillis-Steele scan predicts layer ceil(log2(t+1)); a sequential algorithm predicts layer t."""
import json, sys
import numpy as np, torch
from analyze_groups import load, fit_probe
from groups import sample, run, prefix_products
from model import cache_hooks
out = {}
for name in sys.argv[1:]:
    m, cfg, tab, ident, sign = load(name); n = len(tab); L = cfg["L"]; brk = cfg["break90"]
    rng = np.random.default_rng(11)
    x = sample(6000, brk, n, rng); y = prefix_products(x, tab, ident)
    names = [f"resid_pre{l}" for l in range(L)] + ["resid_final"]
    hk, st = cache_hooks(names)
    with torch.no_grad(): run(m, x, hk)
    M = np.zeros((L + 1, brk))
    for t in range(brk):
        ys = torch.tensor(y[:, t]); h = len(ys) // 2
        for li, nm in enumerate(names):
            H = st[nm][:, t + 1]
            M[li, t] = fit_probe(H[:h], ys[:h], H[h:], ys[h:], n)
    out[name] = M.tolist()
    print(name, "break", brk, " (rows layer 0..L, cols t=0..brk-1; scan predicts first layer = ceil(log2(t+1)))")
    print("  t:  " + " ".join(f"{t:5d}" for t in range(brk)))
    print("  pred" + " ".join(f"{int(np.ceil(np.log2(t+1))):5d}" for t in range(brk)))
    for li in range(L + 1):
        print(f"  l{li}: " + " ".join(f"{v:5.2f}" for v in M[li]))
json.dump(out, open("/home/claude/runs/probe_prefix_by_pos.json", "w"))
