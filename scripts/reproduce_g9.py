"""Reproduce a2 gate G9 (a2-g9-a5-resid-pre1-001) on q2-q3 and compare with Bartu's results.

The frozen `run` command requires the recomputed alignment report to equal the frozen one bit
for bit. On a different NumPy/BLAS build the projectors agree only to ~1e-15, so this script
checks that agreement explicitly (tolerance 1e-9 on every number), substitutes the frozen
report, runs the unchanged causal evaluation, and compares every number in the result with
the frozen result file.
"""
import argparse
import json
from pathlib import Path

import gwp.analysis.a2_residual as a2

REPO = Path(__file__).resolve().parents[1]


def leaves(x, y, path="", out=None):
    out = [] if out is None else out
    if isinstance(x, dict):
        for k in set(x) | set(y):
            if k not in x or k not in y:
                out.append((path + "/" + k, "missing"))
            else:
                leaves(x[k], y[k], path + "/" + k, out)
    elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
        for i, (u, v) in enumerate(zip(x, y)):
            leaves(u, v, f"{path}[{i}]", out)
    elif x != y:
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and abs(x - y) <= 1e-9 * max(1, abs(y)):
            out.append((path, "float", abs(x - y)))
        else:
            out.append((path, "value", x, y))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO / "configs/a2/a5_resid_pre1.json")
    ap.add_argument("--frozen", type=Path, default=REPO / "artifacts/a5_l2_seed0/resid_pre1_causal_results.json")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    config = json.loads(args.config.read_text())
    frozen_report = json.loads(Path(config["alignment_report"]).read_text())
    original_fit = a2.fit_alignments

    def checked_fit(cfg, manifest):
        fits, report = original_fit(cfg, manifest)
        bad = [d for d in leaves(report["probe_reports"], frozen_report["probe_reports"]) if d[1] != "float"]
        if bad:
            raise ValueError(f"recomputed alignment differs beyond 1e-9: {bad[:5]}")
        report["probe_reports"] = frozen_report["probe_reports"]
        return fits, report

    a2.fit_alignments = checked_fit
    manifest = json.loads(Path(config["partition_manifest"]).read_text())
    result = json.loads(json.dumps(a2.run_experiment(config, manifest)))
    args.output.write_text(json.dumps(result, indent=2))
    frozen = json.loads(args.frozen.read_text())
    diffs = leaves(result, frozen)
    values = [d for d in diffs if d[1] != "float"]
    print(f"float-rounding differences: {sum(d[1] == 'float' for d in diffs)}; other differences: {len(values)}")
    for d in values[:20]:
        print("  ", d)


if __name__ == "__main__":
    main()
