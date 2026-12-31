# plot_seed_spread.py (fixed x-axis labels)
import json, numpy as np, matplotlib.pyplot as plt

with open("matrix_results_v5.json") as f:
    data = json.load(f)

configs = ["direct", "log", "multiplied", "regular"]
labels_map = {"direct": "Direct", "log": "Log", "multiplied": "Mult.", "regular": "Regular"}
colors = {"direct": "C0", "log": "C2", "multiplied": "C1", "regular": "C3"}

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# ===== Left: Hard IC vs Soft IC for Direct =====
ax = axes[0]
for hard, marker, alpha, lbl in [(False, 'o', 0.4, 'Soft IC'), (True, '^', 0.8, 'Hard IC')]:
    vals = [r["near_pole_rel_err"] for r in data
            if r["config"]=="direct" and r["precision"]=="fp64"
            and r["optimizer"]=="adam_lbfgs" and r["use_hard_ic"]==hard]
    ax.scatter([lbl]*len(vals), vals, marker=marker, s=80, alpha=alpha, color=colors["direct"])
ax.set_yscale("log")
ax.set_ylabel("Near-Pole Relative Error")
ax.set_title("Direct: Soft IC vs Hard IC (FP64+LBFGS)")
ax.grid(True, alpha=0.3)

# ===== Right: Seed Spread across all formulations =====
ax = axes[1]
np.random.seed(0)  # reproducible jitter
for i, cfg in enumerate(configs):
    vals = [r["near_pole_rel_err"] for r in data
            if r["config"]==cfg and r["precision"]=="fp64"
            and r["optimizer"]=="adam_lbfgs"
            and (r["use_hard_ic"]==True if cfg=="direct" else True)]
    # Use numeric position i (not string!) so offsets work
    ax.scatter([i]*len(vals), vals, s=60, alpha=0.7,
               color=colors[cfg], edgecolor='k', zorder=3)
    med = np.median(vals)
    # numeric offsets -0.3 / +0.3
    ax.plot([i - 0.3, i + 0.3], [med, med], 'k-', lw=2, zorder=4)

ax.set_yscale("log")
ax.set_ylabel("Near-Pole Relative Error")
ax.set_title("Seed-Level Spread: Direct vs Reciprocal (FP64+LBFGS)")
ax.set_xticks(range(len(configs)))
ax.set_xticklabels([labels_map[c] for c in configs], rotation=0, fontsize=11)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig("fig_seed_spread.pdf", bbox_inches="tight")
print("Saved: fig_seed_spread.pdf (x-axis labels fixed)")
