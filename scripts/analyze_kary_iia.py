"""Causal test of the two-triples program H_b on A5_L2_d64_m512_T8_rope_c0_s0.

Experiment q2q3-kary-iia-001 (Q2_Q3_PLAN.md section 6.0). The predictions and the decision
rule below were written, hashed and logged in docs/a2/experiment_log.jsonl before this script
was first run on the checkpoint. Do not edit them; register a new experiment instead.

H_b = kary_scan [[1, 2], [3]]: layer 1 (block 0) holds A(p) = x_{max(0,p-2)} ... x_p at every p;
layer 2 at t outputs A(t-3) A(t) (or A(t) when t < 3). At t = 5 the output is A(2) A(5) =
[0,2] [3,5]. H_a = kary_scan [[1], [2, 4]] instead reads pairs at positions 1, 3 and 5.

Intervention: replace the whole layer-1 output vector (resid_post0) at one real position p with
its value from an independent source sequence, and read the output at t. 20,000 base/source
pairs (seeds 31000 / 31001); a third independent sequence (seed 31002) builds the control.

Registered predictions, primary (t = 5):
  R2  p = 2: changed-case IIA >= 0.90, where the H_b prediction is A_src(2) A_base(5), counted
      over pairs where it differs from the unpatched H_b output A_base(2) A_base(5)
  R5  p = 5: changed-case IIA >= 0.90 for A_base(2) A_src(5)
  U   p in {0, 1, 3, 4}: the output at t = 5 is unchanged by the patch in >= 0.90 of pairs,
      for each p separately
  C   control, p = 2 and p = 5: agreement with the same prediction built from the third
      sequence instead of the source is <= 0.05, and IIA minus control >= 0.30
Decision: H_b causally supported at t = 5 if R2, R5, U and C all hold; otherwise rejected,
naming the failed parts.

Secondary, reported but not part of the decision: the same tests at t = 3 (read positions 0
and 3) and t = 4 (read 1 and 4), and H_a's prediction at t = 5, p = 3 (A_base(0,1) A_src(2,3)
A_base(4,5), changed-case IIA).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from gwp.analysis.patching import patched_predictions
from gwp.analysis.probes import interval_products as ip
from gwp.evaluate import load_checkpoint_model
from gwp.groups import get_group, run

REPO = Path(__file__).resolve().parents[1]
CKPT = REPO / "artifacts" / "sweeps" / "validation_cpu" / "runs" / "A5_L2_d64_m512_T8_rope_c0_s0.pt"
OUT = REPO / "artifacts" / "analysis" / "kary_iia_001.json"
N = 20_000


def A(x, tab, ident, p):
    return ip(x, tab, ident, max(0, p - 2), p)


def test_t(model, tab, ident, xb, xs, xc, t, pred_base):
    """H_b tests at output position t: read positions {t-3 (if >= 0), t}; others unread."""
    read = [p for p in (t - 3, t) if p >= 0]
    out = {"read": read, "iia": {}, "control": {}, "unchanged": {}}
    hb = tab[A(xb, tab, ident, t - 3), A(xb, tab, ident, t)] if t >= 3 else A(xb, tab, ident, t)
    for p in range(t + 1):
        y = patched_predictions(model, xb, xs, "resid_post0", [p])[:, t]
        if p in read:
            def pred(src):
                parts = [A(src if q == p else xb, tab, ident, q) for q in read]
                return parts[0] if len(parts) == 1 else tab[parts[0], parts[1]]
            target, ctrl = pred(xs), pred(xc)
            changed = target != hb
            out["iia"][p] = float((y[changed] == target[changed]).mean())
            out["control"][p] = float((y[changed] == ctrl[changed]).mean())
            out.setdefault("n_changed", {})[p] = int(changed.sum())
        else:
            out["unchanged"][p] = float((y == pred_base[:, t]).mean())
    return out


def main():
    torch.set_num_threads(1)
    model, ckpt = load_checkpoint_model(CKPT)
    tab, ident, _, _ = get_group(ckpt["config"]["group"])
    T = ckpt["config"]["T"]
    xb = np.random.default_rng(31000).integers(0, 60, size=(N, T))
    xs = np.random.default_rng(31001).integers(0, 60, size=(N, T))
    xc = np.random.default_rng(31002).integers(0, 60, size=(N, T))
    with torch.no_grad():
        pred_base = run(model, torch.as_tensor(xb)).argmax(-1).numpy()
    res = {t: test_t(model, tab, ident, xb, xs, xc, t, pred_base) for t in (3, 4, 5)}

    y = patched_predictions(model, xb, xs, "resid_post0", [3])[:, 5]
    pairs = lambda x, p: ip(x, tab, ident, max(0, p - 1), p)
    ha = tab[tab[pairs(xb, 1), pairs(xs, 3)], pairs(xb, 5)]
    ha_base = tab[tab[pairs(xb, 1), pairs(xb, 3)], pairs(xb, 5)]
    changed = ha != ha_base
    res["H_a_t5_p3_iia"] = float((y[changed] == ha[changed]).mean())

    r5 = res[5]
    score = {
        "R2": r5["iia"][2] >= 0.90,
        "R5": r5["iia"][5] >= 0.90,
        "U": all(r5["unchanged"][p] >= 0.90 for p in (0, 1, 3, 4)),
        "C": all(r5["control"][p] <= 0.05 and r5["iia"][p] - r5["control"][p] >= 0.30 for p in (2, 5)),
    }
    failed = [k for k, v in score.items() if not v]
    score["decision"] = "H_b causally supported at t = 5" if not failed else f"H_b rejected at t = 5 ({', '.join(failed)} failed)"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "experiment_id": "q2q3-kary-iia-001",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "checkpoint_sha256": hashlib.sha256(CKPT.read_bytes()).hexdigest(),
        "score": score, "results": {str(k): v for k, v in res.items()}}, indent=1))
    print(json.dumps(score, indent=1))
    print(json.dumps({str(k): v for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
