import sys, numpy as np, torch
sys.path.insert(0, "scripts")
from s3_discover import mlp_probe
from gwp.analysis.probes import fit_linear_probe
from gwp.evaluate import load_checkpoint_model
from gwp.groups import run
from gwp.model import cache_hooks
from gwp.s3 import psc_variables
torch.set_num_threads(1)
for seed in (0, 2):
    m, _ = load_checkpoint_model(f"artifacts/sweeps/validation_cpu/runs/S3_L2_d64_m512_T16_rope_c0_s{seed}.pt")
    rng = np.random.default_rng(31900 + seed)
    xtr, xte = rng.integers(0, 6, size=(8000, 16)), rng.integers(0, 6, size=(3000, 16))
    names = ["resid_post0", "attn_in1", "attn_v1"]
    def acts(x):
        hk, st = cache_hooks(names)
        with torch.no_grad(): run(m, torch.as_tensor(x), hk)
        v = st["attn_v1"]  # [B,H,T+1,dh]
        return {"resid_post0": st["resid_post0"][:, 1:], "attn_in1": st["attn_in1"][:, 1:],
                **{f"v1h{h}": v[:, h, 1:] for h in range(v.shape[1])}}
    atr, ate = acts(xtr), acts(xte)
    vtr = {k: psc_variables(xtr, k) for k in range(3)}; vte = {k: psc_variables(xte, k) for k in range(3)}
    print("== seed", seed)
    for h, A in atr.items():
        row = {}
        for k in range(3):
            row[f"c{k}"] = [round(fit_linear_probe(A[:, t], vtr[k]["c"][:, t], ate[h][:, t], vte[k]["c"][:, t], 3, steps=100), 3) for t in (4, 8, 11, 15)]
        row["Pex"] = [round(fit_linear_probe(A[:, t], vtr[0]["Pex"][:, t], ate[h][:, t], vte[0]["Pex"][:, t], 2, steps=100), 3) for t in (4, 8, 11, 15)]
        print(" ", h, row, flush=True)
