"""Representation-level program past the frontier (experiment q2q3-rep-program-001).

The anchor-and-window model (A5, 2 layers, T = 8, seed 0; frontier 6) has two admissible routes
at t = 6: P_A = [0,2]@2 x [4,6]@6 (drops x_3) and P_B = [1,3]@3 x [4,6]@6 (drops x_0). Its
products live in the irrep "3". The representation-level program says layer 2 blends the two
routes' representations with its own attention weights and reads out the nearest element:

    output(x) = argmax_g  a(x) chi(g^-1 P_A(x)) + b(x) chi(g^-1 P_B(x))

where chi is the character of the model's irrep (for a real orthogonal irrep,
<rho(g), rho(h)> = chi(g^-1 h)), and a, b are the layer-2 attention mass at query 6 on keys 2
and 3, summed over heads and normalized to a + b = 1, measured per input. Nothing is fitted.

Competitors: the exact product; P_A always; P_B always; hard selection (P_A if a >= b, else P_B).
Data: 40,000 uniform length-7 sequences, seed 50000.

Registered predictions (anchor model, seed 0, irrep "3"):
  P1  the blended program agrees with the model's output at t = 6 on >= 0.50 of inputs
  P2  among inputs where the model is wrong, it agrees on >= 0.40
  P3  its overall agreement exceeds every competitor's by >= 0.05
Secondary, no prediction: the second two-triples model (seed 7, irrep "4"), same rule.
Descriptive: per-input Pearson correlation between the model's 60 logits and the program's
60 scores, and agreement by attention balance.
"""
import json
from pathlib import Path

import numpy as np
import torch

from gwp.analysis.probes import interval_products as ip
from gwp.analysis.subspace import a5_character
from gwp.evaluate import load_checkpoint_model
from gwp.groups import get_group, prefix_products, run
from gwp.model import cache_hooks

REPO = Path(__file__).resolve().parents[1]
MODELS = {"seed0": ("artifacts/sweeps/validation_cpu/runs/A5_L2_d64_m512_T8_rope_c0_s0.pt", "3"),
          "seed7": ("artifacts/sweeps/l2t8_seeds/runs/A5_L2_d64_m512_T8_rope_c0_s7.pt", "4")}


def analyse(path, irrep, N=40000, seed=50000):
    torch.set_num_threads(4)
    model, _ = load_checkpoint_model(REPO / path)
    tab, ident, els, _ = get_group("A5")
    inv = np.array([np.flatnonzero(tab[g] == ident)[0] for g in range(60)])
    chi = a5_character(tab, ident, els, irrep)
    x = np.random.default_rng(seed).integers(0, 60, size=(N, 7))
    hooks, store = cache_hooks(["attn_pat1"])
    with torch.no_grad():
        logits = run(model, torch.as_tensor(x), hooks)[:, 6].numpy()
    att = store["attn_pat1"][:, :, 7].sum(1).numpy()  # [N, keys]; key s + 1 = real position s
    a = att[:, 3] / (att[:, 3] + att[:, 4])
    b = 1 - a
    y = logits.argmax(1)
    truth = prefix_products(x, tab, ident)[:, 6]
    W = ip(x, tab, ident, 4, 6)
    PA, PB = tab[ip(x, tab, ident, 0, 2), W], tab[ip(x, tab, ident, 1, 3), W]
    g = np.arange(60)
    score = a[:, None] * chi[tab[inv[g][None, :], PA[:, None]]] + b[:, None] * chi[tab[inv[g][None, :], PB[:, None]]]
    blend = score.argmax(1)
    hard = np.where(a >= b, PA, PB)
    wrong = y != truth
    cands = {"blend": blend, "exact": truth, "P_A (drop x3)": PA, "P_B (drop x0)": PB, "hard selection": hard}
    agree = {k: float((v == y).mean()) for k, v in cands.items()}
    agree_wrong = {k: float((v[wrong] == y[wrong]).mean()) for k, v in cands.items()}
    lc = logits - logits.mean(1, keepdims=True)
    sc = score - score.mean(1, keepdims=True)
    corr = (lc * sc).sum(1) / np.sqrt((lc ** 2).sum(1) * (sc ** 2).sum(1))
    bins = np.digitize(a, [0.2, 0.4, 0.6, 0.8])
    by_bal = {f"a in bin {k}": {"n": int((bins == k).sum()), "blend_agreement": float((blend == y)[bins == k].mean())}
              for k in range(5) if (bins == k).any()}
    return {"model_accuracy": float(1 - wrong.mean()), "agreement": agree, "agreement_when_model_wrong": agree_wrong,
            "logit_score_correlation_mean": float(corr.mean()), "mean_a": float(a.mean()), "by_attention_balance": by_bal}


def main():
    res = {name: analyse(*m) for name, m in MODELS.items()}
    r = res["seed0"]
    best_other = max(v for k, v in r["agreement"].items() if k != "blend")
    res["checks"] = {"P1": r["agreement"]["blend"] >= 0.50, "P2": r["agreement_when_model_wrong"]["blend"] >= 0.40,
                     "P3": r["agreement"]["blend"] >= best_other + 0.05}
    (REPO / "artifacts/analysis/q2q3-rep-program-001.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
