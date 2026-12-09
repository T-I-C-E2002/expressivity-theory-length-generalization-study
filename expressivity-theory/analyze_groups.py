"""Q2 analysis for group word-problem models.

1. Attention offset profile: for each layer/head, mean attention mass at relative offset t-s.
2. Linear probes: from residual stream after layer l at position t, decode the product of the
   window x[t-w+1..t] for w = 1,2,3,...  (only positions with a full window, t >= w-1).
3. Causal test (interchange interventions) of the Hillis-Steele scan program
       h_0(t) = x_t ;  h_{k+1}(t) = h_k(t - 2^k) * h_k(t)  (if t-2^k >= 0, else h_k(t))
   Patch the residual after layer k at ONE position t from a source run into a base run, and
   compare the model's new outputs at all positions u >= t with what the program predicts when
   h_k(t) is replaced by the source value. Report interchange-intervention accuracy (IIA).
4. Head ablations: mean-ablate each head, record per-position accuracy.
"""
import json, sys, glob
import numpy as np
import torch
import torch.nn.functional as F
from model import Transformer, cache_hooks
from groups import get_group, load_model_state, prefix_products, window_products, sample, run

torch.set_num_threads(1)


def load(name):
    cfg = json.load(open(f"/home/claude/runs/{name}.json"))
    tab, ident, els, sign = get_group(cfg["group"])
    n = len(tab)
    m = Transformer(n + 1, n, d=cfg["d"], L=cfg["L"], H=cfg["H"], d_mlp=cfg.get("dmlp", 4 * cfg["d"]),
                    max_T=max(cfg["Ttest"], cfg["T"]) + 1, pos=cfg["pos"])
    m.load_state_dict(load_model_state(f"/home/claude/runs/{name}.pt")); m.eval()
    return m, cfg, tab, ident, sign


def attn_offsets(m, x, L, H, maxoff=40, rmax=None):
    """mean attention from real position t to real position t-o, averaged over t in [o, rmax];
    last column = mass on BOS averaged over t in [0, rmax]."""
    names = [f"attn_pat{l}" for l in range(L)]
    hk, st = cache_hooks(names)
    with torch.no_grad(): run(m, x, hk)
    T = x.shape[1]
    rmax = T - 1 if rmax is None else min(rmax, T - 1)
    out = np.zeros((L, H, maxoff + 1))
    for l in range(L):
        p = st[f"attn_pat{l}"].mean(0)  # [H,T+1,T+1]
        for o in range(min(maxoff, rmax + 1)):
            rows = torch.arange(o, rmax + 1) + 1
            out[l, :, o] = p[:, rows, rows - o].mean(-1).numpy()
        rows = torch.arange(0, rmax + 1) + 1
        out[l, :, maxoff] = p[:, rows, 0].mean(-1).numpy()
    return out


def dependency_signature(m, tab, L, T, rng, ts=(0, 1, 2, 3), nseq=300, umax=16):
    """frac of outputs at u that change when resid after layer k (k=0: embeddings) at position t
    is replaced by that of an independent random sequence. Returns [L+1, umax] averaged over ts."""
    n = len(tab)
    sig = np.zeros((L + 1, umax)); cnt = np.zeros((L + 1, umax))
    for k in range(L + 1):
        name = f"resid_pre{k}" if k < L else "resid_final"
        for t in ts:
            x = sample(nseq, T, n, rng); xs = sample(nseq, T, n, rng)
            hk, st = cache_hooks([name])
            with torch.no_grad(): run(m, xs, hk)
            src = st[name]
            def patch(r, t=t, src=src):
                r = r.clone(); r[:, t + 1] = src[:, t + 1]; return r
            with torch.no_grad():
                b = run(m, x).argmax(-1); pch = run(m, x, {name: patch}).argmax(-1)
            for du in range(umax):
                if t + du < T:
                    sig[k, du] += (b[:, t + du] != pch[:, t + du]).float().mean().item(); cnt[k, du] += 1
    return sig / np.maximum(cnt, 1)


def scan_signature(L, umax=16):
    """Hillis-Steele: final output at u depends on h_k(t) iff (u-t) is a multiple of 2^k and < 2^L."""
    s = np.zeros((L + 1, umax))
    for k in range(L + 1):
        for du in range(umax):
            s[k, du] = float(du % (2 ** k) == 0 and du < 2 ** L)
    return s


def fit_probe(Xtr, ytr, Xte, yte, n, steps=300):
    W = torch.zeros(Xtr.shape[1], n, requires_grad=True); b = torch.zeros(n, requires_grad=True)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-5
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    opt = torch.optim.LBFGS([W, b], max_iter=steps, line_search_fn="strong_wolfe")
    def clos():
        opt.zero_grad(); l = F.cross_entropy(Xtr @ W + b, ytr) + 1e-4 * (W ** 2).sum(); l.backward(); return l
    opt.step(clos)
    with torch.no_grad():
        return ((Xte @ W + b).argmax(-1) == yte).float().mean().item()


def probes(m, cfg, tab, ident, L, T, ws, rng, nseq=600, pos_min=None):
    n = len(tab)
    x = sample(nseq, T, n, rng)
    names = [f"resid_pre{l}" for l in range(L)] + ["resid_final"]
    hk, st = cache_hooks(names)
    with torch.no_grad(): run(m, x, hk)
    res = {}
    for w in ws:
        y = window_products(x, tab, ident, w)
        t0 = w - 1 if pos_min is None else max(w - 1, pos_min)
        ys = torch.tensor(y[:, t0:]).reshape(-1)
        half = (nseq // 2) * (T - t0)
        for li, nm in enumerate(names):
            H = st[nm][:, t0 + 1:].reshape(-1, st[nm].shape[-1])
            res[(li, w)] = fit_probe(H[:half], ys[:half], H[half:], ys[half:], n)
    return res


def scan_program(x, tab, ident, K):
    """returns list h[0..K] each [B,T]"""
    hs = [x.copy()]
    for k in range(K):
        h = hs[-1]; s = 2 ** k
        nh = h.copy()
        nh[:, s:] = tab[h[:, :-s], h[:, s:]]
        hs.append(nh)
    return hs


def scan_program_intervened(x, xs, tab, ident, K, k_int, t_int):
    hb = scan_program(x, tab, ident, k_int)
    hsrc = scan_program(xs, tab, ident, k_int)
    h = hb[k_int].copy(); h[:, t_int] = hsrc[k_int][:, t_int]
    for k in range(k_int, K):
        s = 2 ** k; nh = h.copy(); nh[:, s:] = tab[h[:, :-s], h[:, s:]]; h = nh
    return h


def iia_scan(m, cfg, tab, ident, L, T, rng, nseq=400, t_list=None):
    """Patch resid after layer k (= resid_pre{k}, or resid_final for k=L) at one position t."""
    n = len(tab)
    out = {}
    K = L  # program depth equals model depth
    for k in range(1, L + 1):
        name = f"resid_pre{k}" if k < L else "resid_final"
        for t in (t_list or [T // 4, T // 2]):
            x = sample(nseq, T, n, rng); xs = sample(nseq, T, n, rng)
            hk, st = cache_hooks([name])
            with torch.no_grad(): run(m, xs, hk)
            src = st[name]
            def patch(r, t=t, src=src):
                r = r.clone(); r[:, t + 1] = src[:, t + 1]; return r
            with torch.no_grad():
                base_out = run(m, x).argmax(-1).numpy()
                pat_out = run(m, x, {name: patch}).argmax(-1).numpy()
            prog = scan_program_intervened(x, xs, tab, ident, K, k, t)
            prog_base = scan_program(x, tab, ident, K)[K]
            true = prefix_products(x, tab, ident)
            # evaluate at positions u >= t where the *unpatched* model is correct and the
            # program output (unpatched) equals truth, i.e. within the model's competence.
            for u_rel in range(0, 2 ** L):
                u = t + u_rel
                if u >= T: break
                ok = (base_out[:, u] == true[:, u]) & (prog_base[:, u] == true[:, u])
                if ok.sum() < 20: continue
                changed = prog[:, u] != prog_base[:, u]
                out.setdefault((k, u_rel), []).append(dict(
                    iia=float((pat_out[ok, u] == prog[ok, u]).mean()),
                    model_changed=float((pat_out[ok, u] != base_out[ok, u]).mean()),
                    prog_changed=float(changed[ok].mean())))
    agg = {}
    for key, v in out.items():
        agg[key] = {f: float(np.mean([d[f] for d in v])) for f in v[0]}
    return agg


def shuffle_test(m, tab, ident, T, ts, rng, nseq=500):
    """Randomly permute x_1..x_t; does the model's output at t stay the same? (counting
    algorithms are order-invariant). Compare with how often the TRUE answer stays the same."""
    n = len(tab); out = {}
    for t in ts:
        x = sample(nseq, T, n, rng); xp = x.copy()
        for i in range(nseq): xp[i, : t + 1] = rng.permutation(xp[i, : t + 1])
        with torch.no_grad():
            a = run(m, x).argmax(-1)[:, t].numpy(); b = run(m, xp).argmax(-1)[:, t].numpy()
        y = prefix_products(x, tab, ident)[:, t]; yp = prefix_products(xp, tab, ident)[:, t]
        out[t] = dict(model_same=float((a == b).mean()), true_same=float((y == yp).mean()),
                      acc=float((a == y).mean()), acc_shuf=float((b == yp).mean()))
    return out


def sign_probe(m, tab, ident, sign, L, T, rng, nseq=600):
    """linear probe for sign(prefix product) and for sign(x_t) at each layer."""
    n = len(tab); x = sample(nseq, T, n, rng)
    names = [f"resid_pre{l}" for l in range(L)] + ["resid_final"]
    hk, st = cache_hooks(names)
    with torch.no_grad(): run(m, x, hk)
    ys = torch.tensor(sign[prefix_products(x, tab, ident)]).reshape(-1)
    half = (nseq // 2) * T
    return [fit_probe(st[nm][:, 1:].reshape(-1, st[nm].shape[-1])[:half], ys[:half],
                      st[nm][:, 1:].reshape(-1, st[nm].shape[-1])[half:], ys[half:], 2) for nm in names]


def head_ablation(m, cfg, tab, ident, L, H, T, rng, nseq=400):
    n = len(tab)
    x = torch.tensor(sample(nseq, T, n, rng)); y = torch.tensor(prefix_products(x.numpy(), tab, ident))
    names = [f"head_out{l}" for l in range(L)]
    hk, st = cache_hooks(names)
    with torch.no_grad(): base = (run(m, x, hk).argmax(-1) == y).float().mean(0).numpy()
    res = {"base": base.tolist()}
    for l in range(L):
        mean = st[f"head_out{l}"].mean(0, keepdim=True)  # [1,H,T,d]
        for h in range(H):
            def ab(t, h=h, mean=mean):
                t = t.clone(); t[:, h] = mean[:, h]; return t
            with torch.no_grad():
                acc = (run(m, x, {f"head_out{l}": ab}).argmax(-1) == y).float().mean(0).numpy()
            res[f"L{l}H{h}"] = acc.tolist()
    return res


if __name__ == "__main__":
    name = sys.argv[1]
    m, cfg, tab, ident, sign = load(name)
    L, H = cfg["L"], cfg["H"]
    brk = cfg["break90"]
    T = min(cfg["T"], max(8, 2 * brk + 4))
    rng = np.random.default_rng(123)
    R = {"name": name, "break90": brk, "break99": cfg["break99"]}
    xa = torch.tensor(sample(512, 64, len(tab), rng))
    rmax = max(brk - 1, 3)
    R["attn_offsets"] = attn_offsets(m, xa, L, H, maxoff=24, rmax=rmax).tolist()
    R["dep_sig"] = dependency_signature(m, tab, L, max(T, 24), rng).tolist()
    R["scan_sig"] = scan_signature(L).tolist()
    ws = sorted(set([1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32]) & set(range(1, T + 1)))
    pr = probes(m, cfg, tab, ident, L, T, ws, rng)
    R["probes"] = {f"{li}|{w}": v for (li, w), v in pr.items()}
    R["iia"] = {f"{k}|{u}": v for (k, u), v in iia_scan(m, cfg, tab, ident, L, max(T, 2 ** L + 8), rng, t_list=[5, 9]).items()}
    R["shuffle"] = shuffle_test(m, tab, ident, max(T, 8), [t for t in [2, 3, 5, 8, 16, 32, 48] if t < brk], rng)
    if len(set(sign.tolist())) > 1 and len(tab) > 2:
        R["sign_probe"] = sign_probe(m, tab, ident, sign, L, min(max(brk, 4), 64), rng)
    R["ablation"] = head_ablation(m, cfg, tab, ident, L, H, max(T, 16), rng)
    json.dump(R, open(f"/home/claude/runs/ana_{name}.json", "w"))
    # pretty print
    print(name, "break90", brk)
    print("attention top offsets per head (offset:mass):")
    ao = np.array(R["attn_offsets"])
    for l in range(L):
        print("  layer", l, [f"H{h}:" + ",".join(f"{o}:{ao[l,h,o]:.2f}" for o in np.argsort(-ao[l, h, :-1])[:3]) + f",BOS:{ao[l,h,-1]:.2f}" for h in range(H)])
    print("dependency signature (rows k=0..L: patched after layer k; cols u-t=0..15); scan prediction below")
    for k in range(L + 1):
        print(f"  k{k} " + " ".join(f"{v:.2f}" for v in R["dep_sig"][k]) + "   | " + "".join(str(int(v)) for v in R["scan_sig"][k]))
    print("probe acc (rows: after layer 0..L, cols: window w)")
    print("      " + " ".join(f"w{w:>3}" for w in ws))
    for li in range(L + 1):
        print(f"  l{li}  " + " ".join(f"{pr[(li, w)]:.2f}" for w in ws))
    print("shuffle test:", {t: (round(v["model_same"], 2), round(v["true_same"], 2)) for t, v in R["shuffle"].items()})
    if "sign_probe" in R: print("prefix-sign probe by layer:", [round(v, 2) for v in R["sign_probe"]])
    print("IIA scan program (k=layer patched, u=offset after patched pos):")
    for k in range(1, L + 1):
        row = [(u, R["iia"].get(f"{k}|{u}")) for u in range(2 ** L)]
        print(f"  k{k} " + " ".join(f"u{u}:{v['iia']:.2f}/{v['prog_changed']:.2f}/{v['model_changed']:.2f}" for u, v in row if v))
