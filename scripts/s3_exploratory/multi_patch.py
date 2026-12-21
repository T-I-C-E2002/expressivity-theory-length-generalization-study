import numpy as np, torch
from gwp.analysis.probes import collect
from gwp.evaluate import load_checkpoint_model
from gwp.groups import get_group, prefix_products, run
from gwp.s3 import coordinates
torch.set_num_threads(2)
tab, ident, _, _ = get_group("S3"); rot, ref, elem = coordinates(0)
for seed, t in ((0, 11), (2, 10), (1, 12)):
    m, _ = load_checkpoint_model(f"artifacts/sweeps/validation_cpu/runs/S3_L2_d64_m512_T16_rope_c0_s{seed}.pt")
    rng = np.random.default_rng(31996)
    x = rng.integers(0, 6, size=(3000, 16))
    i = 5
    xs = x.copy(); xs[:, i] = elem[(rot[x[:, i]] + rng.integers(1, 3, size=len(x))) % 3, ref[x[:, i]]]  # same sign, other rotation
    want = prefix_products(xs, tab, ident)[:, t]; base_truth = prefix_products(x, tab, ident)[:, t]
    src = collect(m, xs, ["resid_post0"])["resid_post0"]
    row = {}
    for hi in range(i, i + 6):
        pos = list(range(i, hi + 1))
        def h(r, pos=pos):
            r = r.clone(); r[:, [p + 1 for p in pos]] = src[:, pos].to(r.dtype); return r
        with torch.no_grad(): y = run(m, torch.as_tensor(x), {"resid_post0": h}).argmax(-1).numpy()[:, t]
        row[f"{i}..{hi}"] = (round(float((y == want).mean()), 3), round(float((y == base_truth).mean()), 3))
    print(f"seed {seed}, t={t}: patched positions -> (follows new product, stays at old)", row, flush=True)
