"""Score the preregistered predictions of q2q3-validation-cpu-001.

    python scripts/validation_report.py [--run-dir artifacts/sweeps/validation_cpu/runs]

Written and committed before any result existed. Definitions, all on the fixed
in-distribution set (the last eval_log entry of each run):

  c_in  first position p < T whose accuracy is below 0.99 (T if none)
  tail  mean accuracy over positions 2^L + 1 .. T - 1, i.e. trained positions strictly past
        the Hillis-Steele coverage 2^L (position 2^L itself may be partly right)

Predictions:
  P1  A5 L2, T in {8, 16}, all 6 runs: c_in <= 5 and tail < 0.05     (chance is 1/60)
  P2  A5 L3, T 16, all 3 runs:         c_in <= 9 and tail < 0.05
  P3  control A5 L3, T 8:              c_in == 8 in at least 2 of 3 runs
  P4  S3 L2, T 16:                     c_in >= 6 in at least 2 of 3 runs

Decision for the C0 preview: supported if P1, P2 and P3 hold; inconclusive if P3 fails
(fixed-length training then does not reach competence even with enough depth); rejected if
any A5 L2 run has c_in >= 8 or any A5 L3 T16 run has c_in >= 12. P4 is reported separately.
A run that hit its step budget while still improving is flagged, and its c_in is a lower bound.
"""
import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]


def still_improving(result):
    """Re-apply the plateau rule to the eval log: did the last improvement fall inside patience?"""
    best = np.zeros(result["T"])
    last = 0
    for entry in result["eval_log"]:
        acc = np.asarray(entry["pos_acc"])
        trained = min(entry["Tcur"], result["T"])
        if np.any(acc[:trained] > best[:trained] + result["min_delta"]):
            last = entry["step"]
        best = np.maximum(best, acc)
    return result["stop_reason"] == "budget" and result["steps_completed"] - last < result["patience"]


def summarize(result):
    acc = np.asarray(result["eval_log"][-1]["pos_acc"])
    T, L = result["T"], result["L"]
    below = np.flatnonzero(acc < 0.99)
    tail = acc[2 ** L + 1:T]
    return {
        "name": result["name"],
        "group": result["group"], "L": L, "T": T, "seed": result["seed"],
        "c_in": int(below[0]) if len(below) else T,
        "tail": float(tail.mean()) if len(tail) else None,
        "pos_acc": [round(float(a), 4) for a in acc],
        "stop_reason": result["stop_reason"],
        "steps": result["steps_completed"],
        "still_improving": still_improving(result),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path,
                    default=REPO / "artifacts" / "sweeps" / "validation_cpu" / "runs")
    ap.add_argument("--output", type=Path,
                    default=REPO / "artifacts" / "validation_cpu_report.json")
    args = ap.parse_args()
    rows = []
    for path in sorted(args.run_dir.glob("*.json")):
        if path.name.endswith(".config.json"):
            continue
        result = json.loads(path.read_text())
        if result.get("status") == "completed":
            rows.append(summarize(result))
    if len(rows) != 15:
        raise SystemExit(f"expected 15 finished runs, found {len(rows)}")

    def runs(group, L, T):
        return [r for r in rows if (r["group"], r["L"], r["T"]) == (group, L, T)]

    a5_l2 = runs("A5", 2, 8) + runs("A5", 2, 16)
    a5_l3 = runs("A5", 3, 16)
    control = runs("A5", 3, 8)
    s3 = runs("S3", 2, 16)
    predictions = {
        "P1": all(r["c_in"] <= 5 and r["tail"] < 0.05 for r in a5_l2),
        "P2": all(r["c_in"] <= 9 and r["tail"] < 0.05 for r in a5_l3),
        "P3": sum(r["c_in"] == 8 for r in control) >= 2,
        "P4": sum(r["c_in"] >= 6 for r in s3) >= 2,
    }
    rejected = any(r["c_in"] >= 8 for r in a5_l2) or any(r["c_in"] >= 12 for r in a5_l3)
    if rejected:
        decision = "C0 preview rejected"
    elif not predictions["P3"]:
        decision = "inconclusive: the depth-sufficient control did not reach competence"
    elif predictions["P1"] and predictions["P2"]:
        decision = "C0 preview supported"
    else:
        decision = "C0 preview not supported (P1 or P2 failed without meeting the rejection rule)"
    report = {
        "experiment_id": "q2q3-validation-cpu-001",
        "predictions": predictions,
        "decision": decision,
        "runs_still_improving_at_budget": [r["name"] for r in rows if r["still_improving"]],
        "runs": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{'run':32s} c_in  tail    stop     steps  improving")
    for r in sorted(rows, key=lambda r: (r["group"], r["L"], r["T"], r["seed"])):
        tail = "-" if r["tail"] is None else f"{r['tail']:.3f}"
        print(f"{r['name']:32s} {r['c_in']:4d}  {tail:6s}  {r['stop_reason']:7s} {r['steps']:6d}  "
              f"{'yes' if r['still_improving'] else ''}")
    print(json.dumps(predictions), "->", decision)
    print("wrote", args.output)


if __name__ == "__main__":
    main()
