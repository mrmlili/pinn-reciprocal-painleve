"""
plot_tolerance_sensitivity.py
Paired dot-and-line plot: v5 (tolerance 1e-12) vs v6A (tolerance 1e-6)
per seed, for both FP32 and FP64.
Output: fig_tolerance_sensitivity.pdf
"""
import json
import numpy as np
import matplotlib.pyplot as plt

with open("matrix_results_v5.json") as f:
    v5 = json.load(f)
with open("matrix_results_v6A_tolerance.json") as f:
    v6a = json.load(f)

def key_of(r):
    return f"{r['config']}_{r['precision']}_{r['optimizer']}_{r['use_hard_ic']}_{r['seed']}"

v5_by_key = {key_of(r): r for r in v5}

groups = [
    ("Direct\nSoft", "direct", False),
    ("Direct\nHard", "direct", True),
    ("Log",          "log",    False),
    ("Mult.",        "multiplied", False),
    ("Regular",      "regular", False),
]

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

for ax, prec in zip(axes, ["fp32", "fp64"]):
    for i, (label, config, hard) in enumerate(groups):
        pairs = []
        for r in v6a:
            if (r["config"] == config and r["precision"] == prec
                and r["use_hard_ic"] == hard
                and r["optimizer"] == "adam_lbfgs"):
                k = key_of(r)
                if k in v5_by_key:
                    pairs.append((r["seed"],
                                  v5_by_key[k]["near_pole_rel_err"],
                                  r["near_pole_rel_err"]))
        pairs.sort(key=lambda p: p[0])

        for j, (seed, v5e, v6e) in enumerate(pairs):
            ax.plot([i-0.2, i+0.2], [v5e, v6e],
                    color="gray", alpha=0.45, lw=1, zorder=1)
            ax.scatter([i-0.2], [v5e], color="C0", s=55, alpha=0.85,
                       zorder=2,
                       label="v5 (tol=1e-12)" if (i == 0 and j == 0) else "")
            ax.scatter([i+0.2], [v6e], color="C3", s=55, alpha=0.85,
                       marker="^", zorder=2,
                       label="v6A (tol=1e-6)" if (i == 0 and j == 0) else "")

    ax.set_yscale("log")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], fontsize=10)
    ax.set_ylabel(r"Near-pole relative error $E_{\mathrm{rel,near}}$", fontsize=11)
    ax.set_title(f"Precision: {prec.upper()}", fontsize=12)
    ax.grid(True, axis="y", alpha=0.3, linestyle="--")
    ax.legend(loc="upper left", fontsize=9)

fig.suptitle("Tolerance sensitivity: v5 (1e-12) vs v6A (1e-6), paired by seed",
             fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig("fig_tolerance_sensitivity.pdf", bbox_inches="tight")
print("Saved: fig_tolerance_sensitivity.pdf")