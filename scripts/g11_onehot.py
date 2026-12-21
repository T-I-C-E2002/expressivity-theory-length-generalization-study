"""a2 gate G11: prospective one-hot predictions past the frontier (Q2_Q3_PLAN.md 6.6).

Inputs: every token is the identity e except x_k = g, for each position k <= t and each g != e.
The true prefix at t is g. Any interval program outputs either g (the factor is inside the
interval it uses) or e (the factor was dropped). The spec names, for the output position t,
positions the frozen program always includes and positions some admissible route drops, and
the predicted bounds, all registered before this script is run on the checkpoint.

Reports, per k: accuracy (output == g), fraction e, fraction neither.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from gwp.evaluate import load_checkpoint_model
from gwp.groups import get_group, run

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spec", type=Path)
    args = ap.parse_args()
    spec = json.loads(args.spec.read_text())
    model, ckpt = load_checkpoint_model(REPO / spec["checkpoint"])
    tab, ident, _, _ = get_group(ckpt["config"]["group"])
    t, T = spec["t"], spec["t"] + 1
    gs = [g for g in range(len(tab)) if g != ident]
    per_k = {}
    for k in range(T):
        x = np.full((len(gs), T), ident)
        x[:, k] = gs
        with torch.no_grad():
            y = run(model, torch.as_tensor(x)).argmax(-1).numpy()
        out = y[:, spec.get("read_at", t)]
        g = np.array(gs)
        per_k[k] = {"correct": float((out == g).mean()), "identity": float((out == ident).mean()),
                    "neither": float(((out != g) & (out != ident)).mean())}
    checks = {}
    for name, rule in spec["predictions"].items():
        ks, field, op, bound = rule["positions"], rule["field"], rule["op"], rule["bound"]
        vals = [per_k[k][field] for k in ks]
        if rule.get("aggregate") == "sum":
            v = float(sum(vals))
            checks[name] = {"value": v, "pass": v >= bound if op == ">=" else v <= bound}
        else:
            checks[name] = {"values": vals, "pass": all(v >= bound if op == ">=" else v <= bound for v in vals)}
    decision = "all predictions hold" if all(c["pass"] for c in checks.values()) else \
        "failed: " + ", ".join(n for n, c in checks.items() if not c["pass"])
    out = {"experiment_id": spec["experiment_id"], "spec_sha256": hashlib.sha256(args.spec.read_bytes()).hexdigest(),
           "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "per_k": per_k, "checks": checks, "decision": decision}
    path = REPO / "artifacts" / "analysis" / f"{spec['experiment_id']}.json"
    path.write_text(json.dumps(out, indent=1))
    print(spec["experiment_id"], "->", decision)
    for k, v in per_k.items():
        print(f"  k={k}: correct {v['correct']:.3f}  e {v['identity']:.3f}  neither {v['neither']:.3f}")
    for n, c in checks.items():
        print("  ", n, c)


if __name__ == "__main__":
    main()
