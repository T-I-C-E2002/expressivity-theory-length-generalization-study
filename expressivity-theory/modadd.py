"""Calibration: (a+b) mod p with a 1-layer transformer (Nanda et al. 2023 setup),
then Fourier analysis + clock-vs-pizza diagnostics (Zhong et al. 2023)."""
import json, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from model import Transformer, cache_hooks

torch.set_num_threads(1)
p = 59
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
attn_only_const = len(sys.argv) > 2 and sys.argv[2] == "lowattn"
torch.manual_seed(seed); np.random.seed(seed)

a, b = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
X = torch.tensor(np.stack([a.ravel(), b.ravel(), np.full(p * p, p)], 1))
Y = torch.tensor((a.ravel() + b.ravel()) % p)
perm = torch.randperm(p * p)
ntr = int(0.4 * p * p)
tr, te = perm[:ntr], perm[ntr:]

model = Transformer(p + 1, p, d=128, L=1, H=4, d_mlp=512, max_T=3, pos="learned",
                    ln=False, causal=True)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1.0, betas=(0.9, 0.98))
log = []
t0 = time.time()
steps = 10000
for step in range(steps + 1):
    lr = min(1.0, step / 10) * 1e-3
    for g in opt.param_groups: g["lr"] = lr
    out = model(X[tr])[:, -1]
    loss = F.cross_entropy(out, Y[tr])
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 500 == 0:
        with torch.no_grad():
            o = model(X[te])[:, -1]
            tl = F.cross_entropy(o, Y[te]).item(); ta = (o.argmax(-1) == Y[te]).float().mean().item()
        log.append(dict(step=step, train_loss=loss.item(), test_loss=tl, test_acc=ta))
        print(step, f"{loss.item():.4f} {tl:.4f} {ta:.4f} {time.time()-t0:.0f}s", flush=True)
torch.save(model.state_dict(), f"/home/claude/runs/modadd_s{seed}.pt")

# ---------------- analysis ----------------
model.eval()
res = {"seed": seed, "log": log}
with torch.no_grad():
    hooks, st = cache_hooks(["attn_pat0", "mlp_post0", "resid_final"])
    logits = model(X, hooks)[:, -1]  # [p*p, p]
    res["full_acc"] = (logits.argmax(-1) == Y).float().mean().item()

    # Fourier basis over Z_p
    k = np.arange(p)
    Fb = [np.ones(p) / np.sqrt(p)]
    for w in range(1, (p - 1) // 2 + 1):
        c = np.cos(2 * np.pi * w * k / p); s = np.sin(2 * np.pi * w * k / p)
        Fb += [c / np.linalg.norm(c), s / np.linalg.norm(s)]
    Fb = torch.tensor(np.stack(Fb), dtype=torch.float32)  # [p, p] rows = basis vecs

    WE = model.emb.weight[:p]  # [p, d]
    emb_f = Fb @ WE  # [p, d]
    freq_norm = [emb_f[0].norm().item()] + [
        (emb_f[2 * w - 1].norm() ** 2 + emb_f[2 * w].norm() ** 2).sqrt().item()
        for w in range(1, (p - 1) // 2 + 1)]
    freq_norm = np.array(freq_norm)
    res["emb_freq_norm"] = freq_norm.tolist()
    thr = freq_norm[1:].mean() + 2 * freq_norm[1:].std()
    key = [int(w) for w in np.where(freq_norm > thr)[0] if w > 0]
    res["key_freqs"] = key

    # Restricted / excluded loss: project logits (as function of a,b,c) onto key-frequency
    # directions of cos(w(a+b-c)), sin(...) i.e. keep logit components along c that
    # match key freqs of (a+b).  Simpler standard version: project logits over output c
    # onto key freq basis (plus constant), per (a,b).
    keep = [0] + [i for w in key for i in (2 * w - 1, 2 * w)]
    P = Fb[keep].T @ Fb[keep]  # projector onto kept output-frequency subspace
    lr_ = logits @ P
    lx_ = logits - logits @ (Fb[[i for w in key for i in (2 * w - 1, 2 * w)]].T @ Fb[[i for w in key for i in (2 * w - 1, 2 * w)]])
    res["loss_full"] = F.cross_entropy(logits, Y).item()
    res["loss_restricted"] = F.cross_entropy(lr_, Y).item()
    res["acc_restricted"] = (lr_.argmax(-1) == Y).float().mean().item()
    res["loss_excluded"] = F.cross_entropy(lx_, Y).item()
    res["acc_excluded"] = (lx_.argmax(-1) == Y).float().mean().item()

    # Logit explained by the clock form sum_w alpha_w cos(w(a+b-c)) ?
    A = torch.tensor(a.ravel()); Bv = torch.tensor(b.ravel()); C = torch.arange(p)
    feats_clock, feats_pizza = [], []
    for w in key:
        ang = 2 * np.pi * w * ((A + Bv)[:, None] - C[None]) / p
        feats_clock.append(torch.cos(ang).float())
        damp = torch.abs(torch.cos(np.pi * w * (A - Bv).float() / p))[:, None]
        feats_pizza.append((damp * torch.cos(ang)).float())
    Lc = logits - logits.mean(-1, keepdim=True)
    def r2(feats):
        M = torch.stack([f.ravel() for f in feats], 1)
        coef = torch.linalg.lstsq(M, Lc.ravel()[:, None]).solution
        resid = Lc.ravel() - (M @ coef).ravel()
        return 1 - resid.var().item() / Lc.ravel().var().item()
    res["R2_clock_form"] = r2(feats_clock)
    res["R2_pizza_form"] = r2(feats_pizza)
    res["R2_both"] = r2(feats_clock + feats_pizza)

    # Distance irrelevance (Zhong et al.): does the correct logit depend on (a-b)?
    corr = logits[torch.arange(p * p), Y]
    dlt = ((A - Bv) % p).numpy()
    means = np.array([corr.numpy()[dlt == d].mean() for d in range(p)])
    res["dist_dependence"] = float(means.var() / corr.numpy().var())

    # Attention: from '=' to a vs b; how input-dependent?
    pat = st["attn_pat0"][:, :, 2, :2]  # [N,H,2]
    res["attn_to_a_mean_per_head"] = pat[..., 0].mean(0).tolist()
    res["attn_to_a_std_per_head"] = pat[..., 0].std(0).tolist()

    # Neuron frequency clustering: FFT of each neuron's activation over (a,b) grid
    act = st["mlp_post0"][:, 2].view(p, p, -1)  # [a,b,n]
    act = act - act.mean((0, 1), keepdim=True)
    fa = torch.einsum("ia,abn->ibn", Fb, act)
    f2 = torch.einsum("jb,ibn->ijn", Fb, fa)  # 2D Fourier coeffs
    pw = f2 ** 2
    tot = pw.sum((0, 1)) + 1e-9
    alive = tot > tot.max() * 1e-3
    # power in each frequency w: all coefficient pairs where index in {2w-1,2w} on a OR b axis
    fr_pow = []
    for w in range(1, (p - 1) // 2 + 1):
        idx = [2 * w - 1, 2 * w]
        m = torch.zeros(p, p, dtype=torch.bool)
        m[idx, :] = True; m[:, idx] = True
        fr_pow.append(pw[m].sum(0))
    fr_pow = torch.stack(fr_pow)  # [W, n]
    top = fr_pow.max(0)
    frac = (top.values / tot)[alive]
    res["neuron_top_freq_frac_median"] = frac.median().item()
    dom = (top.indices + 1)[alive]
    res["neuron_dom_freq_counts"] = {int(w): int((dom == w).sum()) for w in torch.unique(dom)}
    res["n_alive_neurons"] = int(alive.sum())
json.dump(res, open(f"/home/claude/runs/modadd_s{seed}.json", "w"), indent=1)
print({k: v for k, v in res.items() if k not in ("log", "emb_freq_norm")})
