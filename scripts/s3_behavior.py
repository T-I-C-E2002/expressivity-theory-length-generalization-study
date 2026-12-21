"""Behavioral tests of S3 counting programs: shuffles that keep the answer (gwp.s3).

Two answer-preserving rewrites of a sequence x of length n, scored at the final position:

  class shuffle     permute tokens among positions with the same (b_i, Pex_i). Every P_t and the
                    multiset of every c^k are unchanged, so any PSC program (any k) gives the same
                    internal counts; an order-dependent program does not.
  k-shuffle         keep the sign pattern b and permute the contributions c^k across all positions,
                    rebuilding each token as r^{(-1)^{Pex_i} c} s_k^{b_i}. The answer is unchanged
                    (sum c^k and P are kept), and a PSC program with reference k sees the same counts;
                    one with a different reference k' does not (c^{k'} changes on reflection tokens).

Both are compared with a matched control: an independent sequence with the same final product.
Where the model is accurate all three agree trivially, so the scores that matter come from lengths
near or past the frontier:

  tv_*                  mean total-variation distance between the final-position output distributions
  same_wrong_*          among the base's errors, fraction where the rewrite gives the same wrong answer

Usage: PYTHONPATH=src python scripts/s3_behavior.py CHECKPOINT --lengths 14 16 17 --seed S --output OUT
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gwp.evaluate import load_checkpoint_model
from gwp.groups import get_group, prefix_products, run
from gwp.s3 import class_shuffle, k_shuffle

REPO = Path(__file__).resolve().parents[1]


def matched_control(x, rng):
    tab, ident, _, _ = get_group("S3")
    inv = np.array([np.flatnonzero(tab[g] == ident)[0] for g in range(6)])
    y = prefix_products(x, tab, ident)[:, -1]
    xc = rng.integers(0, 6, size=x.shape)
    head = prefix_products(xc[:, :-1], tab, ident)[:, -1] if x.shape[1] > 1 else np.full(len(x), ident)
    xc[:, -1] = tab[inv[head], y]
    return xc


def final_logprobs(model, x, batch=4096):
    out = []
    with torch.no_grad():
        for s in range(0, len(x), batch):
            out.append(run(model, torch.as_tensor(x[s:s + batch]))[:, -1].log_softmax(-1).numpy())
    return np.concatenate(out)


def score(model, n, N, rng):
    tab, ident, _, _ = get_group("S3")
    x = rng.integers(0, 6, size=(N, n))
    y = prefix_products(x, tab, ident)[:, -1]
    rewrites = {"class": class_shuffle(x, rng), "control": matched_control(x, rng)}
    for k in range(3):
        rewrites[f"k{k}"] = k_shuffle(x, k, rng)
    for name, z in rewrites.items():
        assert np.array_equal(prefix_products(z, tab, ident)[:, -1], y), name
    lb = final_logprobs(model, x)
    pb = lb.argmax(1)
    wrong = pb != y
    res = {"n": n, "N": N, "acc": float((~wrong).mean()), "n_errors": int(wrong.sum())}
    for name, z in rewrites.items():
        lz = final_logprobs(model, z)
        res[f"tv_{name}"] = float(0.5 * np.abs(np.exp(lb) - np.exp(lz)).sum(1).mean())
        res[f"same_wrong_{name}"] = float((lz.argmax(1) == pb)[wrong].mean()) if wrong.any() else None
        res[f"acc_{name}"] = float((lz.argmax(1) == y).mean())
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoint")
    ap.add_argument("--lengths", type=int, nargs="+", default=[14, 16, 17])
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    model, _ = load_checkpoint_model(REPO / args.checkpoint)
    rng = np.random.default_rng(args.seed)
    out = {"checkpoint": args.checkpoint, "seed": args.seed, "results": [score(model, n, args.n, rng) for n in args.lengths]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1))
    for r in out["results"]:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
