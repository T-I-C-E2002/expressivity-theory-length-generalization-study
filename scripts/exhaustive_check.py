"""Exhaustive check of K2 at lengths 4 and 5 (experiment q3-k2-exhaustive-001, Q3_PLAN.md section 4).

Registered predictions:
  P1 positions 0-2: no errors over the length-4 domain
  P2 position 3: accuracy >= 0.999 over the length-4 domain
  P3 position 4: accuracy over the length-5 domain in [0.997, 0.99999]
  P4 if >= 50 errors at position 4: >= 0.50 of them have g^-1 truth in the chi_3 = phi class
     (12 elements; chance 0.20)

Each length is split into 60 shards by first token; a shard already on disk for the same
checkpoint hash is reused, so the run resumes. Float32 on CPU.

    PYTHONPATH=src python scripts/exhaustive_check.py --lengths 4 5
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from gwp.analysis.a2_residual import conjugacy_class_ids
from gwp.analysis.subspace import a5_character
from gwp.evaluate import load_checkpoint_model
from gwp.exhaustive import check_shard, decode, merge
from gwp.groups import get_group

REPO = Path(__file__).resolve().parents[1]
K2 = "artifacts/sweeps/validation_cpu/runs/A5_L2_d64_m512_T8_rope_c0_s0.pt"
OUT = "artifacts/analysis/q3-k2-exhaustive-001"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_length(model, table, ident, length, out, digest, chunk):
    shard_dir = out / f"len{length}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shards = []
    for first in range(len(table)):
        path = shard_dir / f"shard_{first:02d}.npz"
        if path.exists():
            data = dict(np.load(path))
            if str(data["checkpoint_sha256"]) == digest:
                shards.append(data)
                continue
        t0 = time.time()
        data = check_shard(model, table, ident, length, first, chunk)
        data["checkpoint_sha256"] = np.str_(digest)
        np.savez(path.with_suffix(".tmp.npz"), **data)
        path.with_suffix(".tmp.npz").replace(path)
        shards.append(data)
        print(f"length {length} shard {first:2d}: errors {data['errors'].tolist()} "
              f"({time.time() - t0:.0f} s)", flush=True)
    return merge(shards, length, len(table))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=K2)
    parser.add_argument("--lengths", type=int, nargs="+", default=[4, 5])
    parser.add_argument("--out", default=OUT)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--chunk", type=int, default=65536)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    checkpoint = REPO / args.checkpoint
    digest = sha256(checkpoint)
    model, _ = load_checkpoint_model(checkpoint)
    table, ident, els, _ = get_group("A5")
    inv = np.array([np.flatnonzero(table[g] == ident)[0] for g in range(60)])
    out = REPO / args.out

    summary = {"experiment_id": "q3-k2-exhaustive-001", "checkpoint": args.checkpoint,
               "checkpoint_sha256": digest, "dtype": "float32", "device": "cpu",
               "torch": torch.__version__, "lengths": {}}
    for length in args.lengths:
        result = run_length(model, table, ident, length, out, digest, args.chunk)
        wrong = result.pop("wrong")
        np.savez(out / f"wrong_len{length}.npz", wrong=wrong,
                 inputs=decode(wrong[:, 0], length, 60) if len(wrong) else np.zeros((0, length), np.int64))
        summary["lengths"][str(length)] = result

    checks = {}
    if "4" in summary["lengths"]:
        r4 = summary["lengths"]["4"]
        checks["P1"] = r4["errors_per_position"][:3] == [0, 0, 0]
        checks["P2"] = r4["position_accuracy"][3] >= 0.999
    if "5" in summary["lengths"]:
        r5 = summary["lengths"]["5"]
        checks["P3"] = 0.997 <= r5["position_accuracy"][4] <= 0.99999
        w = np.load(out / "wrong_len5.npz")["wrong"]
        w4 = w[w[:, 1] == 4]
        cls, classes = conjugacy_class_ids(table, ident)
        chi = a5_character(table, ident, els, "3")
        nonid = [c for c, m in enumerate(classes) if ident not in m]
        top = max(nonid, key=lambda c: chi[classes[c][0]])
        d = table[inv[w4[:, 3]], w4[:, 2]]  # g^-1 truth for wrong outputs g
        frac = float(np.isin(d, classes[top]).mean()) if len(w4) else None
        summary["position4_error_geometry"] = {"errors": int(len(w4)), "top_class_size": len(classes[top]),
                                               "fraction_in_top_class": frac, "chance": len(classes[top]) / 59}
        checks["P4"] = None if len(w4) < 50 else (frac >= 0.50 and len(classes[top]) == 12)
    summary["checks"] = checks
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "lengths"}, indent=1))
    for length, r in summary["lengths"].items():
        print(length, r["errors_per_position"], r["exact"], r["min_margin_correct"])


if __name__ == "__main__":
    main()
