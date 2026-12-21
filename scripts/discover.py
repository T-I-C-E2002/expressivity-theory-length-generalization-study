"""Discovery measurements for anchor-and-window programs (descriptive; Q2_Q3_PLAN.md 6.6).

Per checkpoint: per-position accuracy; linear probes for every suffix interval [i, t] in each
layer's output at position t; and a read map, the fraction of outputs at u that change when
the whole layer-l output vector at position p is replaced by its value from an independent
sequence. A long horizontal run in the read map (p read by many u > p) marks an anchor.
Seeds: accuracy 35000, probes 35001 / 35002, read map 35003 / 35004.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gwp.analysis.attention import argmax_keys, attention_by_key
from gwp.analysis.patching import patched_predictions_multi
from gwp.analysis.probes import collect, fit_linear_probe, interval_products
from gwp.evaluate import load_checkpoint_model
from gwp.groups import get_group, prefix_products, run

REPO = Path(__file__).resolve().parents[1]


def discover(path, max_pos=None):
    torch.set_num_threads(1)
    model, ckpt = load_checkpoint_model(path)
    cfg = ckpt["config"]
    tab, ident, _, _ = get_group(cfg["group"])
    n, L = len(tab), cfg["L"]
    x = np.random.default_rng(35000).integers(0, n, size=(50_000, min(cfg["T"], 16)))
    with torch.no_grad():
        pred = torch.cat([run(model, torch.as_tensor(c)).argmax(-1) for c in np.array_split(x, 10)]).numpy()
    acc = (pred == prefix_products(x, tab, ident)).mean(0)
    c_in = int(np.argmax(acc < 0.99)) if (acc < 0.99).any() else len(acc)
    P = min(x.shape[1], max_pos or c_in + 2)
    layers = [f"resid_post{l}" for l in range(L)]
    xtr = np.random.default_rng(35001).integers(0, n, size=(8000, P))
    xte = np.random.default_rng(35002).integers(0, n, size=(4000, P))
    atr, ate = collect(model, xtr, layers), collect(model, xte, layers)
    probes = {l: {t: [fit_linear_probe(atr[l][:, t], interval_products(xtr, tab, ident, i, t),
                                       ate[l][:, t], interval_products(xte, tab, ident, i, t), n)
                      for i in range(t + 1)] for t in range(P)} for l in layers}
    xb = np.random.default_rng(35003).integers(0, n, size=(4000, P))
    xs = np.random.default_rng(35004).integers(0, n, size=(4000, P))
    with torch.no_grad():
        base = run(model, torch.as_tensor(xb)).argmax(-1).numpy()
    readmap = {l: [(patched_predictions_multi(model, xb, l, {p: xs}) != base).mean(0).round(3).tolist()
                   for p in range(P)] for l in layers[:-1]}
    att = attention_by_key(model, xb)
    return {"checkpoint": str(path), "L": L, "T": cfg["T"], "accuracy": acc.round(4).tolist(), "c_in": c_in,
            "positions": P, "probes": probes, "readmap": readmap,
            "argmax_keys": {l: {t: argmax_keys(att, l, t) for t in range(P)} for l in range(L)}}


def show(r):
    print(f"\n== {Path(r['checkpoint']).stem}  c_in {r['c_in']}  acc", [round(a, 3) for a in r["accuracy"][:r["positions"]]])
    for l, tab in r["probes"].items():
        cells = []
        for t, accs in tab.items():
            held = [f"[{i},{t}]" for i, a in enumerate(accs) if a >= 0.9 and i < int(t)]
            cells.append(f"t{t}:" + ",".join(held))
        print(f"  {l} holds (probe >= 0.9): " + "  ".join(cells))
    for l, rows in r["readmap"].items():
        print(f"  read map of {l} (row p: fraction of outputs u >= p changed)")
        for p, row in enumerate(rows):
            print(f"    p{p}: " + " ".join(f"{v:4.2f}" if u >= p else "  . " for u, v in enumerate(row)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    results = []
    for c in args.checkpoints:
        r = discover(c)
        show(r)
        results.append(r)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results))


if __name__ == "__main__":
    main()
