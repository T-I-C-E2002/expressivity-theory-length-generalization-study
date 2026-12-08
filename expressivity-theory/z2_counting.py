"""Is the parity model a counter?  (1) order invariance: shuffle the prefix; (2) layer-0 attention
close to uniform over the prefix (+BOS); (3) count of ones linearly decodable (R^2) per layer."""
import json, sys
import numpy as np, torch
from analyze_groups import load, shuffle_test
from groups import sample, run
from model import cache_hooks
R = {}
for name in sys.argv[1:]:
    m, cfg, tab, ident, sign = load(name); L = cfg["L"]; rng = np.random.default_rng(2)
    sh = shuffle_test(m, tab, ident, 64, [8, 16, 32, 48, 60], rng, nseq=1000)
    x = sample(2000, 64, 2, rng)
    names = [f"attn_pat{l}" for l in range(L)] + [f"resid_pre{l}" for l in range(L)] + ["resid_final"]
    hk, st = cache_hooks(names)
    with torch.no_grad(): run(m, x, hk)
    # attention: for each head in layer 0, total variation distance from uniform over [BOS..t], averaged over t in 8..63
    tv = []
    for l in range(L):
        p = st[f"attn_pat{l}"].mean(0)  # [H, 65, 65]
        row = []
        for h in range(p.shape[0]):
            d = [0.5 * (p[h, t + 1, : t + 2] - 1.0 / (t + 2)).abs().sum().item() for t in range(8, 64)]
            row.append(round(float(np.mean(d)), 3))
        tv.append(row)
    # count decodability
    cnt = np.cumsum(x, 1)
    r2 = []
    for nm in [f"resid_pre{l}" for l in range(L)] + ["resid_final"]:
        H = st[nm][:, 1:].reshape(-1, st[nm].shape[-1]).numpy(); y = cnt.reshape(-1).astype(float)
        t = np.tile(np.arange(64), 2000).astype(float)
        X = np.c_[H, np.ones(len(H))]; h = len(X) // 2
        w = np.linalg.lstsq(X[:h], y[:h], rcond=None)[0]
        res = y[h:] - X[h:] @ w
        r2.append(round(float(1 - res.var() / y[h:].var()), 3))
    R[name] = dict(shuffle=sh, attn_tv_from_uniform=tv, count_R2=r2)
    print(name, "\n  shuffle (model_same, true_same, acc):", {t: (round(v['model_same'], 3), round(v['true_same'], 3), round(v['acc'], 3)) for t, v in sh.items()},
          "\n  attention TV distance from uniform, per layer/head:", tv, "\n  count-of-ones R^2 per layer:", r2)
json.dump(R, open("/home/claude/runs/z2_counting.json", "w"))
