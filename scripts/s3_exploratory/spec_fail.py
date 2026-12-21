import numpy as np, torch, sys
sys.path.insert(0, "scripts")
from s3_g10 import class_mean_basis
from gwp.analysis.subspace import patched_predictions
from gwp.evaluate import load_checkpoint_model
from gwp.groups import get_group, prefix_products, run
from gwp.s3 import coordinates, psc_variables, value_preserving_source, expected_after_patches
torch.set_num_threads(2)
tab, ident, _, _ = get_group("S3"); rot, ref, _ = coordinates(2)
m, _ = load_checkpoint_model("artifacts/sweeps/validation_cpu/runs/S3_L2_d64_m512_T16_rope_c0_s1.pt")
rng = np.random.default_rng(31700)
xf = rng.integers(0, 6, size=(8000, 16)); xb = rng.integers(0, 6, size=(4000, 16)); xs = rng.integers(0, 6, size=(4000, 16))
truth = prefix_products(xb, tab, ident)
with torch.no_grad(): base = run(m, torch.as_tensor(xb)).argmax(-1).numpy()
for pos in (5, 10):
    v = {"hook": "resid_post0", "pos": pos, "kind": "c"}
    B = class_mean_basis(m, v, 2, xf); P = B @ B.T
    xp = value_preserving_source(xb, "c", pos, 2, rng)
    yp = patched_predictions(m, xb, [("resid_post0", pos, P, xp)])
    t = 15
    moved = yp[:, t] != base[:, t]
    bdiff = ref[xp[:, pos]] != ref[xb[:, pos]]
    sign_flip = ref[yp[:, t]] != ref[base[:, t]]
    print(f"pos {pos}: specificity {1-moved.mean():.3f}; moved when source b_pos differs {moved[bdiff].mean():.3f} vs same {moved[~bdiff].mean():.3f}; "
          f"moved cases that flip the sign {sign_flip[moved].mean():.3f}")
    # IIA under c-rule vs y-rule (patch also replaces b_pos in the parity count)
    yi = patched_predictions(m, xb, [("resid_post0", pos, P, xs)])
    for rule in ("c", "y"):
        e = expected_after_patches(xb, [(rule, pos, xs)], 2)
        ch = e[:, t] != truth[:, t]
        print(f"   IIA {rule}-rule at t=15: {(yi[ch, t] == e[ch, t]).mean():.3f} (n {ch.sum()})")
    bd = ref[xs[:, pos]] != ref[xb[:, pos]]
    e = expected_after_patches(xb, [("c", pos, xs)], 2); ch = e[:, t] != truth[:, t]
    print(f"   c-rule IIA when source b same {(yi[ch & ~bd, t] == e[ch & ~bd, t]).mean():.3f} vs differs {(yi[ch & bd, t] == e[ch & bd, t]).mean():.3f}")
