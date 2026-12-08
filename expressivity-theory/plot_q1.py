"""Q1 figure: per-position accuracy vs prefix length, one panel per group, one line per depth."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

tag = sys.argv[1] if len(sys.argv) > 1 else ""
RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]  # validated ordinal blue ramp (L=1..4)
CHANCE = {"Z2": 1 / 2, "S3": 1 / 6, "A5": 1 / 60}
TITLE = {"Z2": "Z₂ (parity, abelian)", "S3": "S₃ (solvable)", "A5": "A₅ (non-solvable)"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#8a8984", "axes.labelcolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "axes.spines.top": False,
                     "axes.spines.right": False})
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
rows = []
for ax, g in zip(axes, ["Z2", "S3", "A5"]):
    for L in [1, 2, 3, 4]:
        cands = [f"/home/claude/runs/{g}_L{L}_d64_T64_s0{t}.json" for t in (tag, "_c1", "")]
        f = next((c for c in cands if os.path.exists(c)), None)
        if f is None: continue
        r = json.load(open(f))
        acc = np.array(r["pos_acc"]); x = np.arange(1, len(acc) + 1)
        ax.plot(x, acc, color=RAMP[L - 1], lw=2, label=f"L={L}")
        rows.append((g, L, r["break99"], r["break90"], r["acc_in"], r["acc_extrap"], os.path.basename(f)))
    ax.axvline(64.5, color="#8a8984", lw=1, ls="--")
    ax.axhline(CHANCE[g], color="#c3c2b7", lw=1, ls=":")
    ax.text(66, 0.93, "train length", color="#52514e", fontsize=8)
    ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128]); ax.set_xticklabels([1, 2, 4, 8, 16, 32, 64, 128])
    ax.set_title(TITLE[g], color="#0b0b0b"); ax.set_xlabel("prefix length t")
    ax.grid(axis="y", color="#e8e7e3", lw=0.8)
axes[0].set_ylabel("accuracy at position t")
axes[-1].legend(frameon=False, title="depth", loc="lower left")
plt.tight_layout()
plt.savefig(f"/home/claude/runs/q1_accuracy_vs_length{tag}.png", dpi=150)
for r in rows: print(r)
