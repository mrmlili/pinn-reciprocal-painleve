import json
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Load data
with open("matrix_results_v4.json", "r") as f:
    data = json.load(f)

configs = ["direct", "log", "multiplied", "regular"]
colors = {"direct": "C0", "log": "C2", "multiplied": "C1", "regular": "C3"}
labels = {"direct": "Direct", "log": "Log-Transform", "multiplied": "Multiplied", "regular": "Regular"}

# Filter data: FP64 + L-BFGS
data_fp64_lbfgs = [r for r in data if r["precision"] == "fp64" and r["optimizer"] == "adam_lbfgs"]

# ==========================================
# اصلاح B1: محاسبه دقیق میانه‌ها برای جدول ۱
# ==========================================
print("=== EXACT MEDIANS FOR TABLE 1 (FP64 + L-BFGS) ===")
table_data = []
for cfg in configs:
    if cfg == "direct":
        # Hard IC
        vals = [r["near_pole_rel_err"] for r in data_fp64_lbfgs if r["config"] == cfg and r["use_hard_ic"] == True]
        med = np.median(vals)
        table_data.append({"Formulation": "Direct (Hard IC)", "Configuration": "FP64 + L-BFGS", "Median Error": f"{med:.4e}"})
        # Soft IC
        vals = [r["near_pole_rel_err"] for r in data_fp64_lbfgs if r["config"] == cfg and r["use_hard_ic"] == False]
        med = np.median(vals)
        table_data.append({"Formulation": "Direct (Soft IC)", "Configuration": "FP64 + L-BFGS", "Median Error": f"{med:.4e}"})
    else:
        vals = [r["near_pole_rel_err"] for r in data_fp64_lbfgs if r["config"] == cfg]
        med = np.median(vals)
        table_data.append({"Formulation": labels[cfg], "Configuration": "FP64 + L-BFGS", "Median Error": f"{med:.4e}"})

df = pd.DataFrame(table_data)
df.to_csv("table1_exact_medians.csv", index=False)
print(df.to_string(index=False))

# ==========================================
# Figure 1: Comparison of Best-Case Formulations
# ==========================================
plt.figure(figsize=(8, 5))
plot_data = []
plot_labels = []
for cfg in configs:
    if cfg == "direct":
        vals = [r["near_pole_rel_err"] for r in data_fp64_lbfgs if r["config"] == cfg and r["use_hard_ic"] == True]
        plot_labels.append("Direct\n(Hard IC)")
    else:
        vals = [r["near_pole_rel_err"] for r in data_fp64_lbfgs if r["config"] == cfg]
        plot_labels.append(labels[cfg])
    plot_data.append(vals)

bplot = plt.boxplot(plot_data, patch_artist=True, tick_labels=plot_labels)
for patch, cfg in zip(bplot['boxes'], configs):
    patch.set_facecolor(colors[cfg])
    patch.set_alpha(0.7)
for i, vals in enumerate(plot_data):
    plt.scatter([i+1]*len(vals), vals, color='black', alpha=0.6, zorder=3)

plt.yscale("log")
plt.ylabel("Near-Pole Relative Error")
plt.title("Best-Case Performance: FP64 + L-BFGS")
plt.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("fig_comparison.pdf")
plt.close()

# ==========================================
# Figure 2: Precision Effect (FP32 vs FP64)
# ==========================================
plt.figure(figsize=(8, 5))
for cfg in ["direct", "regular"]:
    # Soft IC for both to be fair
    fp32 = [r["near_pole_rel_err"] for r in data if r["config"] == cfg and r["precision"] == "fp32" and r["optimizer"] == "adam_lbfgs" and (not r["use_hard_ic"] if cfg=="direct" else True)]
    fp64 = [r["near_pole_rel_err"] for r in data if r["config"] == cfg and r["precision"] == "fp64" and r["optimizer"] == "adam_lbfgs" and (not r["use_hard_ic"] if cfg=="direct" else True)]
    
    plt.scatter([0]*len(fp32), fp32, color=colors[cfg], alpha=0.6, label=f"{labels[cfg]} (FP32)")
    plt.scatter([1]*len(fp64), fp64, color=colors[cfg], marker='^', alpha=0.9, s=60, label=f"{labels[cfg]} (FP64)")

plt.yscale("log")
plt.xticks([0, 1], ["FP32", "FP64"])
plt.ylabel("Near-Pole Relative Error")
plt.title("Effect of Precision (Adam + L-BFGS, Soft IC)")
plt.legend()
plt.grid(True, axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("fig_precision_effect.pdf")
plt.close()

# ==========================================
# Figure 3: Residual-Error Gap (Exact Data)
# ==========================================
plt.figure(figsize=(8, 5))
# استفاده از داده‌های FP64 + L-BFGS
for cfg in configs:
    if cfg == "direct":
        subset = [r for r in data_fp64_lbfgs if r["config"] == cfg and r["use_hard_ic"] == True]
    else:
        subset = [r for r in data_fp64_lbfgs if r["config"] == cfg]
    
    res = [r["val_residual"] for r in subset]
    err = [r["near_pole_rel_err"] for r in subset]
    plt.scatter(res, err, label=labels[cfg], color=colors[cfg], alpha=0.8, s=60)

plt.xscale("log")
plt.yscale("log")
plt.xlabel("Validation Residual (MSE)")
plt.ylabel("Near-Pole Relative Error")
plt.title("The Residual-Error Gap (FP64 + L-BFGS)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("fig_residual_error.pdf")
plt.close()

print("\nFigures and table1_exact_medians.csv updated successfully.")