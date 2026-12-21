import numpy as np, torch, sys
sys.path.insert(0, "scripts")
from s3_g10 import class_mean_basis
from gwp.analysis.probes import collect, fit_linear_probe
from gwp.evaluate import load_checkpoint_model
from gwp.s3 import psc_variables
torch.set_num_threads(2)
m, _ = load_checkpoint_model("artifacts/sweeps/validation_cpu/runs/S3_L2_d64_m512_T16_rope_c0_s1.pt")
rng = np.random.default_rng(31800)
xf, xtr, xte = (rng.integers(0, 6, size=(n, 16)) for n in (8000, 8000, 3000))
vtr, vte = psc_variables(xtr, 2), psc_variables(xte, 2)
for pos in (5, 10):
    B = class_mean_basis(m, {"hook": "resid_post0", "pos": pos, "kind": "c"}, 2, xf)
    atr = collect(m, xtr, ["resid_post0"])["resid_post0"][:, pos].numpy() @ B
    ate = collect(m, xte, ["resid_post0"])["resid_post0"][:, pos].numpy() @ B
    full_tr = collect(m, xtr, ["resid_post0"])["resid_post0"][:, pos].numpy()
    full_te = collect(m, xte, ["resid_post0"])["resid_post0"][:, pos].numpy()
    out = {}
    for nm, ytr, yte, n in [("c_i", vtr["c"][:, pos], vte["c"][:, pos], 3), ("c_{i-1}", vtr["c"][:, pos-1], vte["c"][:, pos-1], 3),
                            ("c_{i-1}+c_i", (vtr["c"][:, pos-1] + vtr["c"][:, pos]) % 3, (vte["c"][:, pos-1] + vte["c"][:, pos]) % 3, 3),
                            ("R_i", vtr["R"][:, pos], vte["R"][:, pos], 3)]:
        out[nm] = (round(fit_linear_probe(atr, ytr, ate, yte, n), 3), round(fit_linear_probe(full_tr, ytr, full_te, yte, n), 3))
    print(f"pos {pos} (rank-2 subspace, full vector):", out)
