"""Positive control for length generalization: prefix MAJORITY over {0,1}.
Target at t: 0 if #1 < #0 in x_1..t, 1 if equal, 2 if #1 > #0.  Expressible in C-RASP
(count comparison), so Huang et al. (2025) predict length generalization; contrast with
prefix parity (Z2 group runs). Same architecture / curriculum / BOS as groups.py."""
import argparse, json, time
import numpy as np, torch, torch.nn.functional as F
from model import Transformer
from groups import run

ap = argparse.ArgumentParser()
ap.add_argument("--L", type=int, default=2); ap.add_argument("--T", type=int, default=64)
ap.add_argument("--Ttest", type=int, default=256); ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--pos", default="rope")
a = ap.parse_args()
torch.set_num_threads(1); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)

def data(B, T):
    x = rng.integers(0, 2, size=(B, T)); c = np.cumsum(2 * x - 1, 1)
    return x, np.sign(c) + 1

model = Transformer(3, 3, d=64, L=a.L, H=4, d_mlp=512, max_T=a.Ttest + 1, pos=a.pos)
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01, betas=(0.9, 0.98))
Tcur = 2; t0 = time.time()
for step in range(a.steps + 1):
    lr = 2e-3 * min(1, step / 200) * 0.5 * (1 + np.cos(np.pi * step / a.steps))
    for g in opt.param_groups: g["lr"] = lr
    Bc = min(64 * a.T // Tcur, 1024)
    x, y = data(Bc, Tcur); x, y = torch.tensor(x), torch.tensor(y)
    out = run(model, x); loss = F.cross_entropy(out.reshape(-1, 3), y.reshape(-1))
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    if step % 25 == 0 and (out.argmax(-1) == y).float().mean() > 0.97 and Tcur < a.T:
        Tcur = min(a.T, Tcur + max(1, Tcur // 4))
    if step % 500 == 0: print(step, loss.item(), Tcur, f"{time.time()-t0:.0f}s", flush=True)
model.eval(); accs = []
with torch.no_grad():
    for _ in range(8):
        x, y = data(256, a.Ttest)
        accs.append((run(model, x).argmax(-1) == torch.tensor(y)).float().mean(0).numpy())
acc = np.mean(accs, 0)
name = f"MAJ_L{a.L}_T{a.T}_s{a.seed}"
res = dict(vars(a), name=name, pos_acc=acc.tolist(), acc_in=float(acc[:a.T].mean()),
           acc_extrap=float(acc[a.T:].mean()), acc_64_128=float(acc[a.T:2 * a.T].mean()),
           acc_128_256=float(acc[2 * a.T:].mean()) if a.Ttest > 2 * a.T else None)
json.dump(res, open(f"/home/claude/runs/{name}.json", "w"))
torch.save(model.state_dict(), f"/home/claude/runs/{name}.pt")
print(name, {k: v for k, v in res.items() if k.startswith("acc")})
