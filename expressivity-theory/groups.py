"""Group word problems: input x_1..x_T in G, target at t is the prefix product x_1 x_2 ... x_t.
Groups: Z2 (parity), S3 (solvable, non-abelian), A5 (smallest non-solvable).
"""
import itertools, json, sys, time, argparse
import numpy as np
import torch
import torch.nn.functional as F


def perm_group(n, even_only=False):
    els = []
    for p in itertools.permutations(range(n)):
        inv = sum(1 for i in range(n) for j in range(i + 1, n) if p[i] > p[j])
        if even_only and inv % 2:
            continue
        els.append(p)
    idx = {p: i for i, p in enumerate(els)}
    # product convention: (g*h)(i) = h[g[i]]  -> apply g first then h ("left to right")
    tab = np.zeros((len(els), len(els)), dtype=np.int64)
    for i, g in enumerate(els):
        for j, h in enumerate(els):
            tab[i, j] = idx[tuple(h[g[k]] for k in range(n))]
    ident = idx[tuple(range(n))]
    sign = np.array([sum(1 for i in range(n) for j in range(i + 1, n) if p[i] > p[j]) % 2 for p in els])
    return tab, ident, els, sign


def get_group(name):
    if name == "Z2":
        tab = np.array([[0, 1], [1, 0]]); return tab, 0, [(0,), (1,)], np.array([0, 1])
    if name == "S3":
        return perm_group(3)
    if name == "A5":
        return perm_group(5, even_only=True)
    if name == "S5":
        return perm_group(5)
    raise ValueError(name)


def prefix_products(x, tab, ident):
    """x: [B,T] numpy int; returns [B,T] prefix products."""
    B, T = x.shape
    y = np.empty_like(x)
    cur = np.full(B, ident)
    for t in range(T):
        cur = tab[cur, x[:, t]]
        y[:, t] = cur
    return y


def window_products(x, tab, ident, w):
    """product of x[t-w+1..t] (clipped at start) for every t."""
    B, T = x.shape
    out = np.empty_like(x)
    for t in range(T):
        cur = np.full(B, ident)
        for s in range(max(0, t - w + 1), t + 1):
            cur = tab[cur, x[:, s]]
        out[:, t] = cur
    return out


def sample(B, T, n, rng):
    return rng.integers(0, n, size=(B, T))


def run(model, x, hooks=None, offset=0):
    """Prepend BOS (token id = vocab-1) and return logits for the T real positions.
    NOTE: hooked activations have T+1 positions; real position t is index t+1."""
    if not torch.is_tensor(x): x = torch.tensor(x)
    bos = torch.full((x.shape[0], 1), model.emb.num_embeddings - 1, dtype=x.dtype)
    return model(torch.cat([bos, x], 1), hooks, offset=offset)[:, 1:]


if __name__ == "__main__":
    from model import Transformer
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="A5")
    ap.add_argument("--L", type=int, default=2)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--H", type=int, default=4)
    ap.add_argument("--dmlp", type=int, default=512)
    ap.add_argument("--T", type=int, default=64)
    ap.add_argument("--Ttest", type=int, default=128)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--B", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pos", default="rope")
    ap.add_argument("--tag", default="")
    ap.add_argument("--curric", type=int, default=1)
    ap.add_argument("--offset", type=int, default=1)
    ap.add_argument("--init", default="")      # resume from runs/<init>.pt
    ap.add_argument("--Tcur0", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    tab, ident, els, sign = get_group(a.group)
    n = len(tab)
    model = Transformer(n + 1, n, d=a.d, L=a.L, H=a.H, d_mlp=a.dmlp, max_T=max(a.Ttest, a.T) + 1, pos=a.pos)
    if a.init:
        model.load_state_dict(torch.load(f"/home/claude/runs/{a.init}.pt"))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.98))
    name = f"{a.group}_L{a.L}_d{a.d}_T{a.T}_s{a.seed}{a.tag}"
    t0 = time.time(); log = []
    Tcur = a.Tcur0 if a.curric else a.T
    for step in range(a.steps + 1):
        lr = a.lr * min(1, step / (50 if a.init else 200)) * (0.5 * (1 + np.cos(np.pi * step / a.steps)))
        for g in opt.param_groups: g["lr"] = lr
        Bc = min(a.B * a.T // Tcur, 1024)
        x = sample(Bc, Tcur, n, rng); y = prefix_products(x, tab, ident)
        x, y = torch.tensor(x), torch.tensor(y)
        off = int(rng.integers(0, model.max_T - Tcur)) if (a.pos == "learned" and a.offset) else 0
        out = run(model, x, offset=off)
        loss = F.cross_entropy(out.reshape(-1, n), y.reshape(-1))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if a.curric and step % 25 == 0:
            accf = (out.argmax(-1) == y).float().mean(0)
            if accf.mean() > 0.97 and Tcur < a.T:
                Tcur = min(a.T, Tcur + max(1, Tcur // 4))
        if step % 250 == 0:
            acc = (out.argmax(-1) == y).float().mean(0)
            log.append(dict(step=step, loss=loss.item(), acc=acc.mean().item(), Tcur=Tcur))
            print(step, f"loss {loss.item():.4f} acc {acc.mean():.3f} first<.9 at {int((acc<.9).nonzero()[0]) if (acc<.9).any() else -1} Tcur {Tcur} {time.time()-t0:.0f}s", flush=True)
    torch.save(model.state_dict(), f"/home/claude/runs/{name}.pt")
    # evaluation: per-position accuracy up to Ttest (positions > T are extrapolation)
    model.eval(); accs = []
    erng = np.random.default_rng(10_000 + a.seed)
    with torch.no_grad():
        for _ in range(8):
            x = sample(256, a.Ttest, n, erng); y = prefix_products(x, tab, ident)
            out = run(model, x)
            accs.append((out.argmax(-1) == torch.tensor(y)).float().mean(0).numpy())
    acc = np.mean(accs, 0)
    def brk(th):
        bad = np.where(acc[: a.T] < th)[0]
        return int(bad[0]) if len(bad) else a.T  # number of correct leading positions
    res = dict(vars(a), name=name, pos_acc=acc.tolist(), break99=brk(0.99), break90=brk(0.90),
               acc_in=float(acc[: a.T].mean()), acc_extrap=float(acc[a.T:].mean()) if a.Ttest > a.T else None,
               log=log, secs=time.time() - t0, Tcur_final=Tcur)
    json.dump(res, open(f"/home/claude/runs/{name}.json", "w"))
    print(name, "break99", res["break99"], "break90", res["break90"], "acc_in", res["acc_in"], "acc_extrap", res["acc_extrap"])
