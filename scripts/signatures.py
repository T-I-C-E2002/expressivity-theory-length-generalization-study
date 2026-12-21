"""Li, Guo & Andreas (2025)-style signatures for each checkpoint (Q2_Q3_PLAN.md 6.6; Q2-4).

S1 state-probe staircase: for each position t inside the frontier, the first layer whose output
    linearly decodes the prefix [0, t] (probe >= 0.9; layer 0 = embeddings, which hold [0, 0]).
    Taken from the discovery probes (artifacts/analysis/discover_k*.json).
    AA (associative, Hillis-Steele-like) predicts ceil(log2(t + 1)).
S2 activation patching: corrupt x_0 (resampled), restore the clean layer-l output at position p,
    and record how often the output at the frontier position t = c_in - 1 returns to the clean
    output. 4,000 pairs, seeds 41000 / 41001.
Label: "AA" if the S1 staircase equals ceil(log2(t + 1)) at every t < c_in, otherwise "not AA".
(PAA needs a parity quotient; A5 has none.)
"""
import json
import math
from pathlib import Path

import numpy as np
import torch

from gwp.analysis.patching import patched_predictions_multi
from gwp.evaluate import load_checkpoint_model
from gwp.groups import run

REPO = Path(__file__).resolve().parents[1]


def staircase(r):
    L, c = r["L"], r["c_in"]
    out = []
    for t in range(min(c, r["positions"])):
        first = 0 if t == 0 else next((l + 1 for l in range(L) if r["probes"][f"resid_post{l}"][str(t)][0] >= 0.9), None)
        out.append(first)
    return out


def patch_map(path, c_in, L):
    model, _ = load_checkpoint_model(path)
    t = c_in - 1
    x = np.random.default_rng(41000).integers(0, 60, size=(4000, t + 1))
    xc = x.copy()
    xc[:, 0] = (x[:, 0] + np.random.default_rng(41001).integers(1, 60, size=4000)) % 60
    with torch.no_grad():
        clean = run(model, torch.as_tensor(x)).argmax(-1).numpy()[:, t]
    rows = {}
    for l in range(L - 1):
        rows[f"resid_post{l}"] = [float((patched_predictions_multi(model, xc, f"resid_post{l}", {p: x})[:, t] == clean).mean())
                                  for p in range(t + 1)]
    return t, rows


def main():
    torch.set_num_threads(2)
    out = []
    for f in ("artifacts/analysis/discover_k3.json", "artifacts/analysis/discover_k4.json"):
        for r in json.load(open(REPO / f)):
            st = staircase(r)
            aa = [math.ceil(math.log2(t + 1)) for t in range(len(st))]
            t, rows = patch_map(REPO / r["checkpoint"] if not r["checkpoint"].startswith("/") else r["checkpoint"], r["c_in"], r["L"])
            name = Path(r["checkpoint"]).stem
            label = "AA" if st == aa else "not AA"
            out.append({"checkpoint": name, "c_in": r["c_in"], "staircase": st, "aa_staircase": aa, "label": label,
                        "patch_t": t, "patch_map": rows})
            print(f"{name:32s} c_in {r['c_in']}  S1 {st}  AA {aa}  -> {label}")
            for l, row in rows.items():
                print(f"    S2 restore output {t} from clean {l} at p:", " ".join(f"{v:.2f}" for v in row))
    (REPO / "artifacts/analysis/signatures.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
