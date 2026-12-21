import numpy as np, torch
from gwp.analysis.probes import collect
from gwp.analysis.subspace import patched_predictions
from gwp.evaluate import load_checkpoint_model
from gwp.groups import get_group, prefix_products
from gwp.s3 import psc_variables, expected_after_patches
torch.set_num_threads(2)
tab, ident, _, _ = get_group("S3")
m, _ = load_checkpoint_model("artifacts/sweeps/validation_cpu/runs/S3_L2_d64_m512_T16_rope_c0_s1.pt")
rng = np.random.default_rng(31500)
T = 16
xf = rng.integers(0, 6, size=(8000, T)); xb = rng.integers(0, 6, size=(3000, T)); xs = rng.integers(0, 6, size=(3000, T))
truth = prefix_products(xb, tab, ident)
for pos, kind, hook, k in [(7, "c", "resid_post0", 2), (2, "c", "resid_post0", 2), (7, "c", "resid_post0", 0)]:
    a = collect(m, xf, [hook])[hook][:, pos].double().numpy()
    y = psc_variables(xf, k)["c"][:, pos]
    mu = a.mean(0)
    M = np.stack([a[y == c].mean(0) - mu for c in range(3)], 1)  # [d, 3] class means
    q, _ = np.linalg.qr(M)
    q = q[:, :2]
    P = q @ q.T
    exp = expected_after_patches(xb, [(kind, pos, xs)], k)
    for t in (12, 15):
        ch = exp[:, t] != truth[:, t]
        out = {}
        for nm, proj in [("means", P), ("complement", np.eye(64) - P), ("whole", np.eye(64))]:
            yp = patched_predictions(m, xb, [(hook, pos, proj, xs)])
            out[nm] = round(float((yp[ch, t] == exp[ch, t]).mean()), 3)
        print(f"k={k} {kind}@{pos} t={t}", out, flush=True)
