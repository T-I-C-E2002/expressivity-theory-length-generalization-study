"""G10 at a frontier position with the 3-dimensional irrep alignment (unfitted to IIA).

Same spec format, batches, controls and decision rule as scripts/g10_frontier.py; only the
subspace differs. For each variable: the rank-9 row space of a ridge map from the activation to
the "3" isotypic component of the product's one-hot code (a faithful 3-dimensional irreducible
representation of A5; subspace.a5_isotypic_projectors). Matched random controls are rank 9.
Outputs go to artifacts/analysis/<experiment_id>-irrep3.json.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from g10_frontier import decide, evaluate_batch, sha  # noqa: E402

from gwp.analysis.subspace import fit_irrep_subspace, random_projectors  # noqa: E402
from gwp.evaluate import load_checkpoint_model  # noqa: E402
from gwp.groups import get_group  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec", type=Path)
    ap.add_argument("--n", type=int)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    spec = json.loads(args.spec.read_text())
    torch.set_num_threads(1)
    ckpt_path = REPO / spec["checkpoint"]
    model, ckpt = load_checkpoint_model(ckpt_path)
    tab, ident, els, _ = get_group(ckpt["config"]["group"])
    inverse = np.array([np.flatnonzero(tab[g] == ident)[0] for g in range(len(tab))])
    T, seeds, N = spec["t"] + 1, spec["seeds"], args.n or spec["n_causal"]
    draw = lambda s, m: np.random.default_rng(s).integers(0, len(tab), size=(m, T))
    x_fit = draw(seeds["fit"] + 900, 2 * (args.n or spec["n_fit"]))
    fits, report = {}, {}
    for v in spec["variables"]:
        P, r2 = fit_irrep_subspace(model, v["hook"], v["pos"], tuple(v["interval"]), x_fit, tab, ident, els, irrep="3")
        fits[v["name"]] = {"projector": P}
        report[v["name"]] = {"rank": 9, "irrep": "3", "heldout_r2": r2}
    rand = {n: random_projectors(fits[n]["projector"].shape[0], 9, 20, seeds["random"] + 900) for n in fits}
    batches = []
    for bs in seeds["batches"]:
        xb, xs, xs2, xc = (draw(s, N) for s in bs)
        batches.append(evaluate_batch(model, spec, fits, xb, xs, xs2, xc, tab, ident, inverse,
                                      np.random.default_rng(bs[0] + 7), rand))
    out = {"experiment_id": spec["experiment_id"] + "-irrep3", "spec_sha256": sha(args.spec), "script_sha256": sha(__file__),
           "checkpoint_sha256": sha(ckpt_path), "decision": decide(batches), "fits": report, "batches": batches}
    path = args.output or REPO / "artifacts/analysis" / f"{spec['experiment_id']}-irrep3.json"
    path.write_text(json.dumps(out, indent=1))
    print(out["experiment_id"], "->", out["decision"], json.dumps(report))
    for k, b in enumerate(batches):
        print(f" batch {k}: agreement {b['agreement']:.4f} macro {b['macro_iia']:.3f} double {b['double']:.3f}")
        for name, r in b["variables"].items():
            print("   ", name, {a: round(c, 3) for a, c in r.items() if isinstance(c, float)})


if __name__ == "__main__":
    main()
