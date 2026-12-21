"""Component map: which heads and MLP neurons carry each program variable (plan 6.6).

Experiment q2q3-component-map-001. For a checkpoint whose frontier route is anchor A(j)@j times
window W@t (both in the layer-1 output), with layer-2 output at t:

  anchor sources   differ from the base only in x_0..x_j (A changes, W does not)
  window sources   differ from the base only in the window tokens (W changes, A does not)

  head transfer    patch head_out{l}[h] at query position q from the source run; IIA = output at
                   t equals the program's prediction with the changed variable taken from the
                   source (changed cases only). Single heads and the registered head set.
  head necessity   resample-ablate head h at q (output from an unrelated sequence); accuracy at t.
  neurons          attribution patching on mlp_post{l} at position q: score = (act_src - act_base)
                   * d(logit[pred_src] - logit[pred_base])/d act, averaged over pairs; then exact
                   patching of the top-k neurons from the source, IIA as a function of k.

Registered predictions (K2 only; K1 is reported without predictions):
  H1 patching layer-2 heads {0, 1, 3} together at q = 5 from anchor sources: IIA >= 0.90
  H2 patching layer-2 head 2 alone at q = 5 from anchor sources: IIA <= 0.10
Seeds 46000-46099 (K2), 46100-46199 (K1). 8,000 pairs per test.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from gwp.analysis.probes import interval_products as ip
from gwp.evaluate import load_checkpoint_model
from gwp.groups import get_group, run
from gwp.model import cache_hooks

REPO = Path(__file__).resolve().parents[1]
CASES = {
    "K2": {"ckpt": "artifacts/sweeps/validation_cpu/runs/A5_L2_d64_m512_T8_rope_c0_s0.pt", "t": 5,
           "anchor": (0, 2, 2), "window": (3, 5, 5), "seed": 46000},
    "K1": {"ckpt": "artifacts/a5_l2_seed0/A5_L2_d64_T64_s0.pt", "t": 3,
           "anchor": (0, 1, 1), "window": (2, 3, 3), "seed": 46100},
}


def with_patch(model, x, hook, fn):
    with torch.no_grad():
        return run(model, torch.as_tensor(x), {hook: fn}).argmax(-1).numpy()


def cached(model, x, hook):
    hooks, store = cache_hooks([hook])
    with torch.no_grad():
        run(model, torch.as_tensor(x), hooks)
    return store[hook]


def head_patch(model, xb, xs, layer, heads, q):
    src = cached(model, xs, f"head_out{layer}")

    def f(h):
        h = h.clone()
        h[:, heads, q + 1] = src[:, heads, q + 1]
        return h
    return with_patch(model, xb, f"head_out{layer}", f)


def neuron_attribution(model, xb, xs, layer, q, t, pred_src):
    name = f"mlp_post{layer}"
    a_src = cached(model, xs, name)[:, q + 1]
    store = {}

    def keep(a):
        a.retain_grad()
        store["a"] = a
        return a
    logits = run(model, torch.as_tensor(xb), {name: keep})[:, t]
    base_pred = logits.argmax(-1)
    diff = logits.gather(1, torch.as_tensor(pred_src)[:, None]) - logits.gather(1, base_pred[:, None])
    diff.sum().backward()
    g = store["a"].grad[:, q + 1]
    return ((a_src - store["a"].detach()[:, q + 1]) * g).mean(0).numpy()


def neuron_patch(model, xb, xs, layer, q, idx):
    name = f"mlp_post{layer}"
    src = cached(model, xs, name)

    def f(a):
        a = a.clone()
        a[:, q + 1, idx] = src[:, q + 1, idx]
        return a
    return with_patch(model, xb, name, f)


def analyse(name, c, N=8000):
    torch.set_num_threads(2)
    model, _ = load_checkpoint_model(REPO / c["ckpt"])
    tab, ident, _, _ = get_group("A5")
    t, (a0, a1, j), (w0, w1, _) = c["t"], c["anchor"], c["window"]
    rng = np.random.default_rng(c["seed"])
    xb = rng.integers(0, 60, size=(N, t + 1))
    xa, xw, xr = xb.copy(), xb.copy(), rng.integers(0, 60, size=(N, t + 1))
    xa[:, a0:a1 + 1] = rng.integers(0, 60, size=(N, a1 - a0 + 1))
    xw[:, w0:w1 + 1] = rng.integers(0, 60, size=(N, w1 - w0 + 1))
    A = lambda x: ip(x, tab, ident, a0, a1)
    W = lambda x: ip(x, tab, ident, w0, w1)
    truth = tab[A(xb), W(xb)]
    exp_a, exp_w = tab[A(xa), W(xb)], tab[A(xb), W(xw)]
    ch_a, ch_w = exp_a != truth, exp_w != truth
    iia = lambda y, e, ch: float((y[ch] == e[ch]).mean())
    with torch.no_grad():
        base_acc = float((run(model, torch.as_tensor(xb)).argmax(-1).numpy()[:, t] == truth).mean())
    H = model.H
    out = {"base_accuracy": base_acc, "heads": {}, "neurons": {}}
    for layer in (0, 1):
        for q in sorted({t, j}):
            for h in range(H):
                ya = head_patch(model, xb, xa, layer, [h], q)[:, t]
                yw = head_patch(model, xb, xw, layer, [h], q)[:, t]
                yr = head_patch(model, xb, xr, layer, [h], q)[:, t]
                out["heads"][f"L{layer + 1} h{h} q{q}"] = {"anchor_iia": iia(ya, exp_a, ch_a), "window_iia": iia(yw, exp_w, ch_w),
                                                           "ablated_accuracy": float((yr == truth).mean())}
    if name == "K2":
        for label, heads in (("H1 heads {0,1,3}", [0, 1, 3]), ("H2 head {2}", [2])):
            out["heads"][f"L2 {label} q5"] = {"anchor_iia": iia(head_patch(model, xb, xa, 1, heads, 5)[:, t], exp_a, ch_a)}
    for layer in (0, 1):
        for q, (xs, exp, ch, var) in {t: (xw, exp_w, ch_w, "window"), j: (xa, exp_a, ch_a, "anchor")}.items():
            if layer == 1 and q != t:
                continue
            if layer == 1:
                xs, exp, ch, var = xa, exp_a, ch_a, "anchor"
            scores = neuron_attribution(model, xb[:2000], xs[:2000], layer, q, t, exp[:2000])
            order = np.argsort(-np.abs(scores))
            curve = {k: iia(neuron_patch(model, xb, xs, layer, q, order[:k].tolist())[:, t], exp, ch) for k in (1, 4, 16, 32, 64, 128, 256, 512)}
            out["neurons"][f"L{layer + 1} mlp q{q} ({var} source)"] = {"iia_top_k": curve, "top10": order[:10].tolist(),
                                                                        "score_mass_top32": float(np.abs(scores)[order[:32]].sum() / np.abs(scores).sum())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=list(CASES))
    args = ap.parse_args()
    res = {n: analyse(n, CASES[n]) for n in args.cases}
    if "K2" in res:
        h = res["K2"]["heads"]
        res["checks"] = {"H1": h["L2 H1 heads {0,1,3} q5"]["anchor_iia"] >= 0.90, "H2": h["L2 H2 head {2} q5"]["anchor_iia"] <= 0.10}
    (REPO / "artifacts/analysis/q2q3-component-map-001.json").write_text(json.dumps(res, indent=1))
    for n, r in res.items():
        if n == "checks":
            print("checks", r)
            continue
        print(f"\n== {n}: base accuracy at t {r['base_accuracy']:.3f}")
        for k, v in r["heads"].items():
            print("  ", k, {a: round(b, 3) for a, b in v.items()})
        for k, v in r["neurons"].items():
            print("  ", k, "IIA by top-k neurons:", {a: round(b, 3) for a, b in v["iia_top_k"].items()}, "| |score| mass in top 32:", round(v["score_mass_top32"], 2))


if __name__ == "__main__":
    main()
