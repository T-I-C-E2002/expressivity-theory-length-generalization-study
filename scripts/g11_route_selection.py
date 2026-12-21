"""G11 for K2: content-dependent choice between the frozen program's two routes at t = 6.

Experiment q2q3-g11-k2-route-selection-001, registered before this script was first run.
Hypothesis: at t = 6 K2 uses [1,3]@3 x [4,6]@6 when x_0 = e and [0,2]@2 x [4,6]@6 when x_3 = e,
so it is correct whenever x_0 = e or x_3 = e, and otherwise falls to its unexplained baseline.
Input sets (40,000 sequences each, length 7, uniform tokens, seed 40000 + set index):
  S0   x_0 forced to e                         predicted accuracy at t = 6 >= 0.90
  S3   x_3 forced to e                         predicted >= 0.90
  S1   x_1 forced to e (control: always kept)  predicted <= 0.40
  S5   x_5 forced to e (control)               predicted <= 0.40
  SU   uniform (x_0 and x_3 almost always non-identity)  predicted <= 0.40
Mechanism check (reported, not scored): mean layer-2 attention at query 6 on keys 2 and 3 by set.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from gwp.analysis.attention import attention_by_key
from gwp.evaluate import load_checkpoint_model
from gwp.groups import get_group, prefix_products, run

REPO = Path(__file__).resolve().parents[1]
CKPT = REPO / "artifacts/sweeps/validation_cpu/runs/A5_L2_d64_m512_T8_rope_c0_s0.pt"
PRED = {"S0": (">=", 0.90), "S3": (">=", 0.90), "S1": ("<=", 0.40), "S5": ("<=", 0.40), "SU": ("<=", 0.40)}
FORCE = {"S0": 0, "S3": 3, "S1": 1, "S5": 5, "SU": None}


def main():
    torch.set_num_threads(4)
    model, _ = load_checkpoint_model(CKPT)
    tab, ident, _, _ = get_group("A5")
    res = {}
    for k, (name, pos) in enumerate(FORCE.items()):
        x = np.random.default_rng(40000 + k).integers(0, 60, size=(40000, 7))
        if pos is not None:
            x[:, pos] = ident
        with torch.no_grad():
            y = run(model, torch.as_tensor(x)).argmax(-1).numpy()[:, 6]
        acc = float((y == prefix_products(x, tab, ident)[:, 6]).mean())
        att = attention_by_key(model, x[:4096])[1, :, 6]  # [H, keys]; key s + 1 = real s
        op, bound = PRED[name]
        res[name] = {"accuracy": acc, "pass": acc >= bound if op == ">=" else acc <= bound,
                     "attention_key2_by_head": att[:, 3].round(3).tolist(),
                     "attention_key3_by_head": att[:, 4].round(3).tolist()}
    decision = "all predictions hold" if all(r["pass"] for r in res.values()) else \
        "failed: " + ", ".join(n for n, r in res.items() if not r["pass"])
    out = {"experiment_id": "q2q3-g11-k2-route-selection-001",
           "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "results": res, "decision": decision}
    (REPO / "artifacts/analysis/q2q3-g11-k2-route-selection-001.json").write_text(json.dumps(out, indent=1))
    print(decision)
    for n, r in res.items():
        print(f"  {n}: acc {r['accuracy']:.3f} pass {r['pass']}  attn key2 {r['attention_key2_by_head']}  key3 {r['attention_key3_by_head']}")


if __name__ == "__main__":
    main()
