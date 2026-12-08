"""Q2 deep-dive: is the 2-layer A5 model the Hillis-Steele scan program on its competent domain (t<4)?

Program P (variables named as in the network):
    h0[t] = x[t]                          (embedding, resid_pre0)
    h1[t] = h0[t-1] * h0[t]   (t>=1)      (resid after layer 0 = resid_pre1)
    h1[0] = h0[0]
    h2[t] = h1[t-2] * h1[t]   (t>=2)      (resid after layer 1 -> output)
    h2[t] = h1[t]             (t<2)
Tests
 1. accuracy: exhaustive over all inputs of length <= 3, large random sample at length 4.
 2. variable identification: at layer-1 position t, does the residual depend on (x[t-1],x[t]) only
    through their product?  (fraction of variance explained by the product class, exhaustive 3600 pairs)
 3. interchange interventions (causal abstraction): patch resid_pre1 at position t from a source
    input; compare every output with P's prediction when h1[t] is set to the source value.
    Also patch a "same-product" source (different tokens, same h1[t]) -> P predicts no change.
"""
import json, itertools
import numpy as np, torch
from analyze_groups import load
from groups import run, prefix_products, sample
from model import cache_hooks

m, cfg, tab, ident, sign = load("A5_L2_d64_T64_s0"); n = 60
rng = np.random.default_rng(0)
R = {}

def P(x, h1_override=None):
    x = np.asarray(x); B, T = x.shape
    h1 = x.copy(); h1[:, 1:] = tab[x[:, :-1], x[:, 1:]]
    if h1_override is not None:
        t, v = h1_override; h1[:, t] = v
    h2 = h1.copy(); h2[:, 2:] = tab[h1[:, :-2], h1[:, 2:]]
    return h1, h2

# 1. accuracy
with torch.no_grad():
    for T in [1, 2, 3]:
        X = np.array(list(itertools.product(range(n), repeat=T)))
        pred = np.concatenate([run(m, X[i:i + 20000]).argmax(-1).numpy() for i in range(0, len(X), 20000)])
        R[f"exhaustive_T{T}"] = dict(n=len(X), all_pos_correct=float((pred == prefix_products(X, tab, ident)).all(1).mean()),
                                     equals_program=float((pred == P(X)[1]).all(1).mean()))
    X = sample(400000, 4, n, rng)
    pred = np.concatenate([run(m, X[i:i + 20000]).argmax(-1).numpy() for i in range(0, len(X), 20000)])
    R["random_T4"] = dict(n=len(X), all_pos_correct=float((pred == prefix_products(X, tab, ident)).all(1).mean()),
                          per_pos=(pred == prefix_products(X, tab, ident)).mean(0).tolist())
    wrong = ~(pred == prefix_products(X, tab, ident)).all(1)
    R["random_T4"]["n_wrong"] = int(wrong.sum())

# 2. variable identification at layer 1, positions 1 and 3 (exhaustive over the relevant pair)
with torch.no_grad():
    pairs = np.array(list(itertools.product(range(n), repeat=2)))
    for t in [1, 3]:
        X = sample(len(pairs), 4, n, rng); X[:, t - 1:t + 1] = pairs
        hk, st = cache_hooks(["resid_pre1"]); run(m, X, hk)
        H = st["resid_pre1"][:, t + 1].numpy()
        prod = tab[pairs[:, 0], pairs[:, 1]]
        means = np.stack([H[prod == g].mean(0) for g in range(n)])
        within = ((H - means[prod]) ** 2).sum(); total = ((H - H.mean(0)) ** 2).sum()
        # control: group by an arbitrary function with the same class sizes (first token)
        means_c = np.stack([H[pairs[:, 0] == g].mean(0) for g in range(n)])
        within_c = ((H - means_c[pairs[:, 0]]) ** 2).sum()
        R[f"var_explained_by_product_pos{t}"] = float(1 - within / total)
        R[f"var_explained_by_first_token_pos{t}"] = float(1 - within_c / total)

# 3. interchange interventions
def patch_run(x, xs, t):
    hk, st = cache_hooks(["resid_pre1"])
    with torch.no_grad():
        run(m, xs, hk); src = st["resid_pre1"]
        def f(r): r = r.clone(); r[:, t + 1] = src[:, t + 1]; return r
        return run(m, x, {"resid_pre1": f}).argmax(-1).numpy()

ii = {}
N = 5000
for t in range(4):
    x = sample(N, 4, n, rng); xs = sample(N, 4, n, rng)
    h1s, _ = P(xs)
    out = patch_run(x, xs, t)
    _, prog = P(x, (t, h1s[:, t]))
    _, base = P(x)
    ii[f"random_source_t{t}"] = dict(IIA_all_positions=float((out == prog).all(1).mean()),
                                     IIA_per_pos=(out == prog).mean(0).round(3).tolist(),
                                     program_says_changed=(prog != base).mean(0).round(3).tolist())
    # same-product source: choose xs' with h1[t] equal to base h1[t] but different raw tokens
    if t >= 1:
        h1b, _ = P(x)
        xs2 = sample(N, 4, n, rng)
        a = rng.integers(0, n, N)  # xs2[t-1] = a, xs2[t] = a^{-1} h1b[t]
        inv = np.argsort(tab[np.arange(n)[:, None], np.arange(n)[None]] == ident, axis=1)[:, -1]
        inv = np.array([np.where(tab[g] == ident)[0][0] for g in range(n)])
        xs2[:, t - 1] = a; xs2[:, t] = tab[inv[a], h1b[:, t]]
        assert (tab[xs2[:, t - 1], xs2[:, t]] == h1b[:, t]).all()
        out2 = patch_run(x, xs2, t)
        ii[f"same_product_source_t{t}"] = dict(output_unchanged=float((out2 == base).all(1).mean()),
                                               frac_source_tokens_differ=float(((xs2[:, t - 1] != x[:, t - 1]) | (xs2[:, t] != x[:, t])).mean()))
R["interchange"] = ii
json.dump(R, open("/home/claude/runs/q2_a5_l2.json", "w"), indent=1)
print(json.dumps(R, indent=1))
