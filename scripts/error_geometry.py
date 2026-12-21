"""Are errors past the frontier near misses in the model's irrep? (experiment q2q3-error-geometry-001)

Hypothesis (from the logit-character correlations of q2q3-rep-program-001's follow-up): past its
frontier a model reads out a noisy version of the TRUE product's representation, so a wrong
output g is biased toward elements with large chi(g^-1 truth), i.e. toward the conjugacy class
of g^-1 truth with the largest non-identity character in the model's irrep.

Registered predictions (fresh data: 60,000 uniform length-7 sequences, seed 50002, t = 6):
  E1 anchor model (seed 0, irrep "3"): >= 0.50 of wrong outputs have g^-1 truth in the class
     where chi_3 = phi (12 elements; chance 12/59 = 0.20)
  E2 second two-triples model (seed 7, irrep "4"): >= 0.60 of wrong outputs have g^-1 truth a
     3-cycle (chi_4 = 1; 20 elements; chance 20/59 = 0.34)
Also reported: the full class distribution of g^-1 truth among errors, against chance.
"""
import json
from pathlib import Path

import numpy as np
import torch

from gwp.analysis.a2_residual import conjugacy_class_ids
from gwp.analysis.subspace import a5_character
from gwp.evaluate import load_checkpoint_model
from gwp.groups import get_group, prefix_products, run

REPO = Path(__file__).resolve().parents[1]
MODELS = {"seed0": ("artifacts/sweeps/validation_cpu/runs/A5_L2_d64_m512_T8_rope_c0_s0.pt", "3"),
          "seed7": ("artifacts/sweeps/l2t8_seeds/runs/A5_L2_d64_m512_T8_rope_c0_s7.pt", "4")}


def main():
    torch.set_num_threads(4)
    tab, ident, els, _ = get_group("A5")
    inv = np.array([np.flatnonzero(tab[g] == ident)[0] for g in range(60)])
    cls, classes = conjugacy_class_ids(tab, ident)
    out = {}
    for name, (path, irrep) in MODELS.items():
        model, _ = load_checkpoint_model(REPO / path)
        chi = a5_character(tab, ident, els, irrep)
        x = np.random.default_rng(50002).integers(0, 60, size=(60000, 7))
        with torch.no_grad():
            y = run(model, torch.as_tensor(x))[:, 6].argmax(-1).numpy()
        truth = prefix_products(x, tab, ident)[:, 6]
        wrong = y != truth
        d = tab[inv[y[wrong]], truth[wrong]]  # g^-1 truth for wrong outputs g
        dist = {}
        for c, members in enumerate(classes):
            if ident in members:
                continue
            dist[f"class {c} (size {len(members)}, chi {chi[members[0]]:+.3f})"] = {
                "fraction_of_errors": float(np.isin(d, members).mean()), "chance": len(members) / 59}
        nonid = [c for c, m in enumerate(classes) if ident not in m]
        top = max(nonid, key=lambda c: chi[classes[c][0]])
        frac_top = float(np.isin(d, classes[top]).mean())
        out[name] = {"irrep": irrep, "n_wrong": int(wrong.sum()), "accuracy": float(1 - wrong.mean()),
                     "top_class_size": len(classes[top]), "top_class_chi": float(chi[classes[top][0]]),
                     "fraction_errors_in_top_class": frac_top, "class_distribution": dist}
    out["checks"] = {"E1": out["seed0"]["fraction_errors_in_top_class"] >= 0.50 and out["seed0"]["top_class_size"] == 12,
                     "E2": out["seed7"]["fraction_errors_in_top_class"] >= 0.60 and out["seed7"]["top_class_size"] == 20}
    (REPO / "artifacts/analysis/q2q3-error-geometry-001.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
