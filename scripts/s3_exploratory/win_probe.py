import numpy as np, torch
from gwp.analysis.probes import collect, fit_linear_probe
from gwp.evaluate import load_checkpoint_model
from gwp.s3 import psc_variables
torch.set_num_threads(2)
for seed in (0, 2, 1):
    m, _ = load_checkpoint_model(f"artifacts/sweeps/validation_cpu/runs/S3_L2_d64_m512_T16_rope_c0_s{seed}.pt")
    rng = np.random.default_rng(31990 + seed)
    xtr, xte = rng.integers(0, 6, size=(8000, 16)), rng.integers(0, 6, size=(3000, 16))
    atr, ate = collect(m, xtr, ["resid_post0"])["resid_post0"], collect(m, xte, ["resid_post0"])["resid_post0"]
    print("== seed", seed)
    for k in range(3):
        ctr, cte = psc_variables(xtr, k)["c"], psc_variables(xte, k)["c"]
        row = {}
        for w in (1, 2, 3, 4, 5):
            accs = []
            for j in (6, 9, 12, 15):
                ytr = ctr[:, j - w + 1: j + 1].sum(1) % 3; yte = cte[:, j - w + 1: j + 1].sum(1) % 3
                accs.append(round(fit_linear_probe(atr[:, j], ytr, ate[:, j], yte, 3, steps=100), 3))
            row[f"w{w}"] = accs
        print(f"  k={k}", row, flush=True)
