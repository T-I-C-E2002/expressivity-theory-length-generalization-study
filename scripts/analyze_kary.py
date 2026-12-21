"""Q2_Q3_PLAN.md section 6.0: which program lets a 2-layer A5 model multiply 6 elements?

Experiment q2q3-kary-discovery-001. The predictions and the decision rule below were written,
hashed and logged in docs/a2/experiment_log.jsonl before this script was first run on any
checkpoint. Do not edit them; register a new experiment instead.

Hypotheses for A5_L2_d64_m512_T8_rope_c0_s0 (c_in = 6; Hillis-Steele reaches 4). "Layer 1" is
block 0 and its output is resid_post0; "layer 2" is block 1.
  H_a  three pairs: layer 1 holds [t-1, t]; layer 2 reads offsets 2 and 4 (kary_scan [[1], [2, 4]])
  H_b  two triples: layer 1 holds [t-2, t]; layer 2 reads offset 3     (kary_scan [[1, 2], [3]])
Both predict coverage 6. Expected: H_a.

Measurements (fixed seeds; sequences at the training length T):
  accuracy   per-position accuracy, 100,000 sequences, seed 30002
  probes     linear probe for every interval [i, j], j <= t, at resid_post0 and resid_post1,
             8,000 training and 4,000 held-out sequences, seeds 30000 / 30003
  attention  mean attention by key position, 4,096 sequences, seed 30001
  dependency token dependency of resid_post0 / resid_post1, 4,096 sequences, seed 30001
  errors     for wrong outputs at position t, the fraction equal to x_i ... x_t, for each i

Registered predictions:
  a1  resid_post0: acc([t-1, t]) >= 0.9 for every t in 1..7, and acc([t-2, t]) < 0.5 for every t in 2..7
  a2  layer 2: for at least 2 of t in {5, 6, 7}, the per-head argmax keys include t-2 and t-4
  b1  resid_post0: acc([t-2, t]) >= 0.9 for every t in 2..7
  b2  layer 2: for at least 2 of t in {5, 6, 7}, the per-head argmax keys include t-3
  V   probe validity: resid_post0 acc(non-interval x_{t-2} x_t) < 0.5 for every t in 2..7
  S1  A5_L2_T8_s2 (c_in 4) is binary Hillis-Steele: a1 holds, and for at least 2 of
      t in {5, 6, 7} its layer-2 argmax keys include t-2
  S2  A5_L2_T8_s0, position 6: among wrong outputs, at least half equal x_1 ... x_6
Decision: V fails -> inconclusive. Otherwise H_a if a1 and a2; H_b if b1 and b2; else "other".
S1 and S2 are scored separately and do not change the decision.

Also measured, without predictions: A5_L2_T8_s1 (c_in 3) and A5_L2_T16_s0 (c_in 4, positions
5-6 rising), probed at positions 0..9.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from gwp.analysis.attention import argmax_keys, attention_by_key
from gwp.analysis.dependency import token_dependency
from gwp.analysis.probes import collect, fit_linear_probe, interval_probe_table, interval_products
from gwp.evaluate import load_checkpoint_model
from gwp.groups import get_group, prefix_products, run

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "artifacts" / "sweeps" / "validation_cpu" / "runs"
TARGET = "A5_L2_d64_m512_T8_rope_c0_s0"
BINARY = "A5_L2_d64_m512_T8_rope_c0_s2"
EXTRA = ["A5_L2_d64_m512_T8_rope_c0_s1", "A5_L2_d64_m512_T16_rope_c0_s0"]
LAYERS = ["resid_post0", "resid_post1"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analyze(name: str, max_pos: int = 10) -> dict:
    path = RUNS / f"{name}.pt"
    model, ckpt = load_checkpoint_model(path)
    cfg = ckpt["config"]
    tab, ident, _, _ = get_group(cfg["group"])
    n, T = len(tab), cfg["T"]
    P = min(T, max_pos)
    torch.set_num_threads(1)

    x = np.random.default_rng(30002).integers(0, n, size=(100_000, T))
    with torch.no_grad():
        pred = torch.cat([run(model, torch.as_tensor(c)).argmax(-1) for c in np.array_split(x, 25)]).numpy()
    y = prefix_products(x, tab, ident)
    acc = (pred == y).mean(0)
    errors = {}
    for t in range(P):
        wrong = pred[:, t] != y[:, t]
        if wrong.sum() == 0:
            continue
        errors[t] = {"n_wrong": int(wrong.sum()), "equals_suffix_from": [
            float((pred[wrong, t] == interval_products(x[wrong], tab, ident, i, t)).mean()) for i in range(t + 1)]}

    x_tr = np.random.default_rng(30000).integers(0, n, size=(8000, T))
    x_te = np.random.default_rng(30003).integers(0, n, size=(4000, T))
    a_tr, a_te = collect(model, x_tr, LAYERS), collect(model, x_te, LAYERS)
    probes = {}
    for layer in LAYERS:
        table = interval_probe_table(a_tr[layer], a_te[layer], x_tr, x_te, tab, ident, range(P))
        probes[layer] = {f"{t}|{i}|{j}": v for (t, i, j), v in table.items()}
    nonint = {}
    for t in range(2, P):
        ytr = tab[x_tr[:, t - 2], x_tr[:, t]]
        yte = tab[x_te[:, t - 2], x_te[:, t]]
        nonint[t] = fit_linear_probe(a_tr["resid_post0"][:, t], ytr, a_te["resid_post0"][:, t], yte, n)

    rng = np.random.default_rng(30001)
    xa = rng.integers(0, n, size=(4096, T))
    att = attention_by_key(model, xa)
    dep = token_dependency(model, xa, n, LAYERS, rng)
    return {
        "name": name, "checkpoint_sha256": sha256(path), "T": T, "H": cfg["H"],
        "accuracy": acc.round(4).tolist(), "errors": errors, "probes": probes,
        "nonint_probe_resid_post0": nonint,
        "argmax_keys": {l: {t: argmax_keys(att, l, t) for t in range(T)} for l in range(att.shape[0])},
        "attention": att.round(4).tolist(),
        "dependency": {k: v.round(4).tolist() for k, v in dep.items()},
    }


def probe(r, layer, t, i, j):
    return r["probes"][layer][f"{t}|{i}|{j}"]


def score(target: dict, binary: dict) -> dict:
    def a1(r):
        return all(probe(r, "resid_post0", t, t - 1, t) >= 0.9 for t in range(1, 8)) and \
               all(probe(r, "resid_post0", t, t - 2, t) < 0.5 for t in range(2, 8))

    def keys_include(r, offsets):
        return sum(all(t - o in r["argmax_keys"][1][t] for o in offsets) for t in (5, 6, 7)) >= 2

    s = {
        "a1": a1(target),
        "a2": keys_include(target, (2, 4)),
        "b1": all(probe(target, "resid_post0", t, t - 2, t) >= 0.9 for t in range(2, 8)),
        "b2": keys_include(target, (3,)),
        "V": all(target["nonint_probe_resid_post0"][t] < 0.5 for t in range(2, 8)),
        "S1": a1(binary) and keys_include(binary, (2,)),
        "S2": target["errors"].get(6, {"equals_suffix_from": [0, 0]})["equals_suffix_from"][1] >= 0.5,
    }
    if not s["V"]:
        s["decision"] = "inconclusive (probe validity V failed)"
    elif s["a1"] and s["a2"]:
        s["decision"] = "H_a (three pairs)"
    elif s["b1"] and s["b2"]:
        s["decision"] = "H_b (two triples)"
    else:
        s["decision"] = "other"
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", type=Path, default=REPO / "artifacts" / "analysis" / "kary_discovery_001.json")
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in [TARGET, BINARY] + EXTRA:
        print("analyzing", name, flush=True)
        results[name] = analyze(name)
    scored = score(results[TARGET], results[BINARY])
    out = {"experiment_id": "q2q3-kary-discovery-001", "script_sha256": sha256(Path(__file__)),
           "score": scored, "runs": results}
    args.output.write_text(json.dumps(out))
    print(json.dumps(scored, indent=1))
    print("wrote", args.output)


if __name__ == "__main__":
    main()
