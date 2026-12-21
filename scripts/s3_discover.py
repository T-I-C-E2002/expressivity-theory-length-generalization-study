"""Discovery on the S3 checkpoints (K5): which S3 program do they run? (exploratory)

Inputs only from the discovery seed range; nothing here is a confirmatory test. Reports, per
checkpoint:

  accuracy      by position at length 24; for errors, whether the sign (P_t) is right
  probes        held-out linear-probe accuracy of every PSC variable (gwp.s3) at every hook
                and position: b, P, Pex, c^k, y^k = (c^k, b), R^k for k = 0, 1, 2, the token
                and the prefix product
  attention     per layer and head: entropy relative to uniform over keys <= t, mass on BOS,
                and the attention ratio between reflection and rotation keys
  sign_dep      token dependency of the layer-1 output when an earlier token is replaced by
                one of the same sign (PSC: ~0, since layer 1 needs only the parity before t)
                versus by any other token
  shuffle       final-position logits after permuting tokens among positions with the same
                (b_i, Pex_i); this keeps every P_t and the multiset of every c^k, so PSC
                predicts unchanged logits; a scan or interval program does not
  errors       error rate at t by the number of reflections and by (n_1, n_2), the counts of
                contributions equal to 1 and 2 (k = 0)

Usage: PYTHONPATH=src python scripts/s3_discover.py [checkpoint ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gwp.analysis.probes import collect, fit_linear_probe
from gwp.evaluate import load_checkpoint_model
from gwp.groups import get_group, prefix_products, run
from gwp.model import cache_hooks
from gwp.s3 import class_shuffle, coordinates, psc_variables

REPO = Path(__file__).resolve().parents[1]
DEFAULT = [f"artifacts/sweeps/validation_cpu/runs/S3_L2_d64_m512_T16_rope_c0_s{s}.pt" for s in range(3)]
SEED = 31000  # discovery seed range 31000-31999


def probe_targets(x):
    v = {k: psc_variables(x, k) for k in range(3)}
    tab, ident, _, _ = get_group("S3")
    t = {"token": (x, 6), "prefix": (prefix_products(x, tab, ident), 6),
         "b": (v[0]["b"], 2), "P": (v[0]["P"], 2), "Pex": (v[0]["Pex"], 2),
         "N_mod3": (v[0]["N"] % 3, 3)}
    for k in range(3):
        t[f"c{k}"] = (v[k]["c"], 3)
        t[f"y{k}"] = (v[k]["c"] * 2 + v[k]["b"], 6)
        t[f"R{k}"] = (v[k]["R"], 3)
    return t


def probes(model, L, T, rng):
    hooks = ["resid_pre0"] + [h for l in range(L) for h in (f"resid_mid{l}", f"resid_post{l}")]
    xtr, xte = rng.integers(0, 6, size=(6000, T)), rng.integers(0, 6, size=(3000, T))
    atr, ate = collect(model, xtr, hooks), collect(model, xte, hooks)
    ttr, tte = probe_targets(xtr), probe_targets(xte)
    out = {}
    for h in hooks:
        out[h] = {}
        for name, (ytr, n) in ttr.items():
            yte = tte[name][0]
            accs = []
            for t in range(T):
                if len(np.unique(ytr[:, t])) < 2:
                    accs.append(1.0)
                    continue
                accs.append(round(fit_linear_probe(atr[h][:, t], ytr[:, t], ate[h][:, t], yte[:, t], n, steps=100), 3))
            out[h][name] = accs
    return out


def attention(model, L, T, rng):
    x = rng.integers(0, 6, size=(4000, T))
    hooks, store = cache_hooks([f"attn_pat{l}" for l in range(L)])
    with torch.no_grad():
        run(model, torch.as_tensor(x), hooks)
    b = coordinates(0)[1][x]  # [B, T]
    out = {}
    for l in range(L):
        p = store[f"attn_pat{l}"].numpy()  # [B, H, T+1, T+1]
        H = p.shape[1]
        rows = []
        for h in range(H):
            ent, bos, ratio = [], [], []
            for t in range(T):
                q = p[:, h, t + 1, : t + 2]  # keys BOS .. real t
                real = q[:, 1:]
                pr = real / np.clip(real.sum(1, keepdims=True), 1e-12, None)
                e = -(pr * np.log(np.clip(pr, 1e-12, None))).sum(1).mean()
                ent.append(round(float(e / np.log(t + 1)) if t > 0 else 1.0, 3))
                bos.append(round(float(q[:, 0].mean()), 3))
                bt = b[:, : t + 1]
                m1 = (real * bt).sum(1) / np.clip(bt.sum(1), 1, None)
                m0 = (real * (1 - bt)).sum(1) / np.clip((1 - bt).sum(1), 1, None)
                ok = (bt.sum(1) > 0) & ((1 - bt).sum(1) > 0)
                ratio.append(round(float(m1[ok].mean() / max(m0[ok].mean(), 1e-12)), 3))
            rows.append({"entropy_rel_uniform": ent, "bos_mass": bos, "refl_to_rot_ratio": ratio})
        out[f"layer{l}"] = rows
    return out


def sign_dependency(model, L, T, rng):
    """D[t, s] at resid_post0: replace x_s (s < t) by a same-sign token vs by any other token."""
    rot, ref, elem = coordinates(0)
    x = rng.integers(0, 6, size=(3000, T))
    name = "resid_post0"
    base = collect(model, x, [name])[name]
    other = collect(model, rng.integers(0, 6, size=x.shape), [name])[name]
    denom = (base - other).norm(dim=-1).mean(0)
    same, anyt = np.zeros((T, T)), np.zeros((T, T))
    for s in range(T):
        xs = x.copy()
        b = ref[x[:, s]]
        a = (rot[x[:, s]] + rng.integers(1, 3, size=len(x))) % 3
        xs[:, s] = elem[a, b]  # same sign, different token
        m = collect(model, xs, [name])[name]
        same[:, s] = ((base - m).norm(dim=-1).mean(0) / denom).numpy()
        xa = x.copy()
        xa[:, s] = (x[:, s] + rng.integers(1, 6, size=len(x))) % 6
        m = collect(model, xa, [name])[name]
        anyt[:, s] = ((base - m).norm(dim=-1).mean(0) / denom).numpy()
    lower = np.tril_indices(T, -1)
    return {"same_sign_mean_s_lt_t": round(float(same[lower].mean()), 4),
            "any_token_mean_s_lt_t": round(float(anyt[lower].mean()), 4),
            "same_sign_diag": [round(float(same[t, t]), 3) for t in range(T)],
            "same_sign": np.round(same, 3).tolist(), "any_token": np.round(anyt, 3).tolist()}


def shuffle_test(model, lengths, rng):
    tab, ident, _, _ = get_group("S3")
    out = {}
    for n in lengths:
        x = rng.integers(0, 6, size=(4000, n))
        xs = class_shuffle(x, rng)
        y = prefix_products(x, tab, ident)[:, -1]
        assert np.array_equal(prefix_products(xs, tab, ident)[:, -1], y)
        # matched control: independent sequences with the same final product
        xc = rng.integers(0, 6, size=x.shape)
        yc = prefix_products(xc[:, :-1], tab, ident)[:, -1] if n > 1 else np.full(len(x), ident)
        inv = np.array([np.flatnonzero(tab[g] == ident)[0] for g in range(6)])
        xc[:, -1] = tab[inv[yc], y]
        assert np.array_equal(prefix_products(xc, tab, ident)[:, -1], y)
        with torch.no_grad():
            lb, ls, lc = (run(model, torch.as_tensor(z))[:, -1].log_softmax(-1).numpy() for z in (x, xs, xc))
        pb, ps, pc = lb.argmax(1), ls.argmax(1), lc.argmax(1)
        wrong = pb != y
        tv = lambda p, q: float(0.5 * np.abs(np.exp(p) - np.exp(q)).sum(1).mean())
        out[n] = {"acc": round(float((~wrong).mean()), 4),
                  "same_pred_shuffle": round(float((pb == ps).mean()), 4),
                  "same_pred_control": round(float((pb == pc).mean()), 4),
                  "same_wrong_pred_shuffle": round(float((pb == ps)[wrong].mean()), 4) if wrong.any() else None,
                  "same_wrong_pred_control": round(float((pb == pc)[wrong].mean()), 4) if wrong.any() else None,
                  "tv_shuffle": round(tv(lb, ls), 4), "tv_control": round(tv(lb, lc), 4),
                  "n_errors": int(wrong.sum())}
    return out


def accuracy_and_errors(model, T_eval, rng):
    tab, ident, _, _ = get_group("S3")
    rot, ref, _ = coordinates(0)
    x = rng.integers(0, 6, size=(6000, T_eval))
    y = prefix_products(x, tab, ident)
    with torch.no_grad():
        p = run(model, torch.as_tensor(x)).argmax(-1).numpy()
    wrong = p != y
    v = psc_variables(x, 0)
    sign_kept = [(round(float((ref[p[:, t]] == ref[y[:, t]])[wrong[:, t]].mean()), 3) if wrong[:, t].any() else None)
                 for t in range(T_eval)]
    by_n = {}
    for t in range(T_eval):
        nrefl = v["N"][:, t]
        n1 = np.cumsum(v["c"] == 1, 1)[:, t]
        n2 = np.cumsum(v["c"] == 2, 1)[:, t]
        by_n[t] = {"by_reflections": {int(m): round(float(wrong[nrefl == m, t].mean()), 3)
                                      for m in np.unique(nrefl) if (nrefl == m).sum() >= 30},
                   "corr_err_vs_n1_minus_n2": round(float(np.corrcoef(wrong[:, t], np.abs(n1 - n2))[0, 1]), 3)
                   if wrong[:, t].any() and not wrong[:, t].all() else None}
    return {"acc": [round(float(a), 4) for a in (~wrong).mean(0)], "sign_kept_among_errors": sign_kept,
            "error_by_counts": by_n}


def interval_probes(model, hooks, T, rng):
    """Held-out accuracy of suffix windows [i, t] and prefixes [0, j] (j <= t) at position t."""
    tab, ident, _, _ = get_group("S3")
    from gwp.analysis.probes import interval_products
    xtr, xte = rng.integers(0, 6, size=(6000, T)), rng.integers(0, 6, size=(3000, T))
    atr, ate = collect(model, xtr, hooks), collect(model, xte, hooks)
    out = {}
    for h in hooks:
        rows = {}
        for t in range(T):
            suf = [round(fit_linear_probe(atr[h][:, t], interval_products(xtr, tab, ident, i, t), ate[h][:, t],
                                          interval_products(xte, tab, ident, i, t), 6, steps=100), 3) for i in range(t + 1)]
            pre = [round(fit_linear_probe(atr[h][:, t], interval_products(xtr, tab, ident, 0, j), ate[h][:, t],
                                          interval_products(xte, tab, ident, 0, j), 6, steps=100), 3) for j in range(t + 1)]
            rows[t] = {"suffix_from_i": suf, "prefix_to_j": pre}
        out[h] = rows
    return out


def attention_offsets(model, L, T, rng):
    """Mean attention by offset t - s (and to BOS), per layer and head, at queries t >= 8."""
    x = rng.integers(0, 6, size=(2000, T))
    hooks, store = cache_hooks([f"attn_pat{l}" for l in range(L)])
    with torch.no_grad():
        run(model, torch.as_tensor(x), hooks)
    out = {}
    for l in range(L):
        p = store[f"attn_pat{l}"].mean(0).numpy()  # [H, T+1, T+1]
        rows = []
        for h in range(p.shape[0]):
            by = np.zeros(T)
            for t in range(8, T):
                for s_ in range(t + 1):
                    by[t - s_] += p[h, t + 1, s_ + 1] / (T - 8)
            rows.append({"offset0..": np.round(by, 3).tolist(),
                         "bos": round(float(np.mean([p[h, t + 1, 0] for t in range(8, T)])), 3)})
        out[f"layer{l}"] = rows
    return out


def mlp_probe(Xtr, ytr, Xte, yte, n_classes, hidden=128, steps=400, seed=0):
    """Held-out accuracy of a one-hidden-layer MLP probe (Adam, full batch)."""
    g = torch.Generator().manual_seed(seed)
    Xtr, Xte = torch.as_tensor(Xtr).float(), torch.as_tensor(Xte).float()
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-5
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    ytr, yte = torch.as_tensor(ytr).long(), torch.as_tensor(yte).long()
    W1 = (torch.randn(Xtr.shape[1], hidden, generator=g) / Xtr.shape[1] ** 0.5).requires_grad_()
    b1 = torch.zeros(hidden, requires_grad=True)
    W2 = (torch.randn(hidden, n_classes, generator=g) / hidden ** 0.5).requires_grad_()
    b2 = torch.zeros(n_classes, requires_grad=True)
    opt = torch.optim.Adam([W1, b1, W2, b2], lr=3e-3, weight_decay=1e-4)
    f = lambda X: torch.relu(X @ W1 + b1) @ W2 + b2
    for _ in range(steps):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(f(Xtr), ytr).backward()
        opt.step()
    with torch.no_grad():
        return (f(Xte).argmax(-1) == yte).float().mean().item()


def nonlinear_probes(model, L, T, rng):
    """Linear and MLP probes of parity, contributions and counts, at the layer-1 output and after layer-2 attention."""
    hooks = ["resid_post0", "resid_mid1"]
    xtr, xte = rng.integers(0, 6, size=(8000, T)), rng.integers(0, 6, size=(3000, T))
    atr, ate = collect(model, xtr, hooks), collect(model, xte, hooks)
    vtr = {k: psc_variables(xtr, k) for k in range(3)}
    vte = {k: psc_variables(xte, k) for k in range(3)}
    targets = {"Pex": lambda v: v[0]["Pex"], "P": lambda v: v[0]["P"], "N": lambda v: v[0]["N"],
               "c0": lambda v: v[0]["c"], "c1": lambda v: v[1]["c"], "c2": lambda v: v[2]["c"],
               "R0": lambda v: v[0]["R"], "R1": lambda v: v[1]["R"], "R2": lambda v: v[2]["R"]}
    out = {}
    for h in hooks:
        out[h] = {}
        for name, fn in targets.items():
            ytr, yte = fn(vtr), fn(vte)
            n = int(max(ytr.max(), yte.max())) + 1
            row = {"linear": [], "mlp": []}
            for t in (2, 4, 6, 8, 10, 12, 15):
                if len(np.unique(ytr[:, t])) < 2:
                    row["linear"].append(1.0); row["mlp"].append(1.0); continue
                row["linear"].append(round(fit_linear_probe(atr[h][:, t], ytr[:, t], ate[h][:, t], yte[:, t], n, steps=100), 3))
                row["mlp"].append(round(mlp_probe(atr[h][:, t], ytr[:, t], ate[h][:, t], yte[:, t], n), 3))
            out[h][name] = row
            print("  ", h, name, row, flush=True)
    return {"positions": [2, 4, 6, 8, 10, 12, 15], "probes": out}


def parity_gating(model, L, T, rng):
    """Mean attention per head to real keys grouped by key features, queries t = 8..T-1.

    Groups: key sign b_i; key parity-before Pex_i; whether Pex_i equals the query's P_t; and
    whether the key's inclusive parity P_i equals P_t. A head that gates by parity puts more
    mass on one group than the group's share of keys (ratio > 1)."""
    x = rng.integers(0, 6, size=(3000, T))
    hooks, store = cache_hooks([f"attn_pat{l}" for l in range(L)])
    with torch.no_grad():
        run(model, torch.as_tensor(x), hooks)
    v = psc_variables(x, 0)
    feats = {"b": v["b"], "Pex": v["Pex"], "P": v["P"]}
    out = {}
    for l in range(L):
        p = store[f"attn_pat{l}"].numpy()[:, :, 1:, 1:]  # real queries x real keys
        rows = []
        for h in range(p.shape[1]):
            r = {}
            for name, f in [("b=1", feats["b"]), ("Pex=1", feats["Pex"])]:
                mass, share = [], []
                for t in range(8, T):
                    w = p[:, h, t, : t + 1]
                    w = w / np.clip(w.sum(1, keepdims=True), 1e-12, None)
                    mass.append((w * f[:, : t + 1]).sum(1).mean()); share.append(f[:, : t + 1].mean())
                r[name] = round(float(np.mean(mass) / np.mean(share)), 3)
            for name, key in [("Pex_i=P_t", "Pex"), ("P_i=P_t", "P")]:
                mass, share = [], []
                for t in range(8, T):
                    w = p[:, h, t, : t + 1]
                    w = w / np.clip(w.sum(1, keepdims=True), 1e-12, None)
                    m = (feats[key][:, : t + 1] == feats["P"][:, t : t + 1]).astype(float)
                    mass.append((w * m).sum(1).mean()); share.append(m.mean())
                r[name] = round(float(np.mean(mass) / np.mean(share)), 3)
            rows.append(r)
        out[f"layer{l}"] = rows
    return out


def head_ablation(model, L, T, rng):
    """Accuracy, and whether the sign survives, at t = 3, 6, 9, 11, 13, 15 after mean-ablating one head
    (its output replaced by the batch mean at each position)."""
    tab, ident, _, _ = get_group("S3")
    _, ref, _ = coordinates(0)
    x = rng.integers(0, 6, size=(4000, T))
    y = prefix_products(x, tab, ident)
    ts = [3, 6, 9, 11, 13, 15]
    H = model.H
    out = {}
    with torch.no_grad():
        base = run(model, torch.as_tensor(x)).argmax(-1).numpy()
    out["none"] = {"acc": [round(float((base[:, t] == y[:, t]).mean()), 3) for t in ts]}
    for l in range(L):
        for h in range(H):
            def hook(o, h=h):
                o = o.clone()
                o[:, h] = o[:, h].mean(0, keepdim=True)
                return o
            with torch.no_grad():
                pr = run(model, torch.as_tensor(x), {f"head_out{l}": hook}).argmax(-1).numpy()
            out[f"L{l}H{h}"] = {"acc": [round(float((pr[:, t] == y[:, t]).mean()), 3) for t in ts],
                                "sign_acc": [round(float((ref[pr[:, t]] == ref[y[:, t]]).mean()), 3) for t in ts]}
    return {"ts": ts, "ablation": out}


def head_probes(model, layer, head, T, rng):
    """Linear and MLP probes of one head's output at position t: prefix rotation R^k, the unsigned
    rotation sum U^k = sum a^k mod 3, parity P and count N."""
    name = f"head_out{layer}"
    xtr, xte = rng.integers(0, 6, size=(8000, T)), rng.integers(0, 6, size=(3000, T))
    hooks, store = cache_hooks([name])
    with torch.no_grad():
        run(model, torch.as_tensor(xtr), hooks)
    atr = store[name][:, head, 1:].float()
    with torch.no_grad():
        run(model, torch.as_tensor(xte), hooks)
    ate = store[name][:, head, 1:].float()
    vtr = {k: psc_variables(xtr, k) for k in range(3)}
    vte = {k: psc_variables(xte, k) for k in range(3)}
    tg = {"P": lambda v: v[0]["P"], "N": lambda v: v[0]["N"]}
    for k in range(3):
        tg[f"R{k}"] = lambda v, k=k: v[k]["R"]
        tg[f"U{k}"] = lambda v, k=k: np.cumsum(v[k]["a"], 1) % 3
    out = {}
    for nm, fn in tg.items():
        ytr, yte = fn(vtr), fn(vte)
        n = int(max(ytr.max(), yte.max())) + 1
        row = {"linear": [], "mlp": []}
        for t in (4, 8, 11, 15):
            row["linear"].append(round(fit_linear_probe(atr[:, t], ytr[:, t], ate[:, t], yte[:, t], n, steps=100), 3))
            row["mlp"].append(round(mlp_probe(atr[:, t], ytr[:, t], ate[:, t], yte[:, t], n), 3))
        out[nm] = row
        print("   ", f"L{layer}H{head}", nm, row, flush=True)
    return {"positions": [4, 8, 11, 15], "probes": out}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoints", nargs="*", default=DEFAULT)
    ap.add_argument("--output", type=Path, default=REPO / "artifacts/analysis/q2q3-s3-discovery-001.json")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--intervals", action="store_true", help="only interval probes and attention offsets")
    ap.add_argument("--nonlinear", action="store_true", help="only linear vs MLP probes of parity, contributions, counts")
    ap.add_argument("--gating", action="store_true", help="only attention grouped by key sign and parity")
    ap.add_argument("--ablation", action="store_true", help="only single-head mean ablations")
    ap.add_argument("--head", type=str, help="only probes of one head's output, as LAYER,HEAD")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    result = {}
    for i, ck in enumerate(args.checkpoints):
        model, ckpt = load_checkpoint_model(REPO / ck)
        cfg = ckpt["config"]
        L, T = cfg["L"], cfg.get("T_train", cfg.get("T", 16))
        rng = np.random.default_rng(SEED + 100 * i)
        name = Path(ck).stem
        print("==", name, "L", L, "T", T, flush=True)
        if args.head:
            l, h = map(int, args.head.split(","))
            result[name] = head_probes(model, l, h, T, rng)
            continue
        if args.ablation:
            result[name] = head_ablation(model, L, T, rng)
            for k, row in result[name]["ablation"].items():
                print(" ", k, row, flush=True)
            continue
        if args.gating:
            result[name] = parity_gating(model, L, T, rng)
            for l, rows in result[name].items():
                for h, row in enumerate(rows):
                    print(" ", l, "head", h, row, flush=True)
            continue
        if args.nonlinear:
            result[name] = nonlinear_probes(model, L, T, rng)
            continue
        if args.intervals:
            hooks = [f"resid_post{l}" for l in range(L)] + [f"resid_mid{l}" for l in range(1, L)]
            result[name] = {"attention_offsets": attention_offsets(model, L, T, rng),
                            "interval_probes": interval_probes(model, hooks, T, rng)}
            for l, rows in result[name]["attention_offsets"].items():
                for h, row in enumerate(rows):
                    print(" ", l, "head", h, "bos", row["bos"], "offsets", row["offset0.."][:8], flush=True)
            continue
        r = {"config": {k: cfg[k] for k in cfg if isinstance(cfg[k], (int, float, str))}}
        r["accuracy"] = accuracy_and_errors(model, T + 8, rng)
        print(" acc", r["accuracy"]["acc"], "\n sign kept", r["accuracy"]["sign_kept_among_errors"], flush=True)
        r["attention"] = attention(model, L, T, rng)
        r["sign_dependency"] = sign_dependency(model, L, T, rng)
        print(" sign dep (same sign / any token):", r["sign_dependency"]["same_sign_mean_s_lt_t"],
              r["sign_dependency"]["any_token_mean_s_lt_t"], flush=True)
        r["shuffle"] = shuffle_test(model, [6, 8, 10, 12, 14, 16], rng)
        print(" shuffle", json.dumps(r["shuffle"]), flush=True)
        r["probes"] = probes(model, L, T, rng)
        for h, d in r["probes"].items():
            print(" ", h, {k: v for k, v in d.items() if k in ("b", "P", "Pex", "c0", "c1", "c2", "y0", "R0", "R1", "R2")}, flush=True)
        result[name] = r
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1))
    print("wrote", args.output)


if __name__ == "__main__":
    main()
