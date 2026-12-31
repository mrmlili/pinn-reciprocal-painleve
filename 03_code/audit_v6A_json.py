"""
audit_v6A_json.py
Prepare JSON audit data for the auditor.
Read-only: does NOT modify any data file.
"""
import json
from pathlib import Path
import numpy as np

BASE = Path(r"F:\PythonProjects\P5-Q2-Package\01_manuscript")
OUT  = Path(r"F:\PythonProjects\P5-Q2-Package\audit_v6A_data.txt")

v5 = json.load(open(BASE / "matrix_results_v5.json"))
v6a = json.load(open(BASE / "matrix_results_v6A_tolerance.json"))

def key_of(r):
    return f"{r['config']}_{r['precision']}_{r['optimizer']}_{r['use_hard_ic']}_{r['seed']}"

v5_by_key  = {key_of(r): r for r in v5}
v6a_by_key = {key_of(r): r for r in v6a}

lines = []
def add(s=""):
    lines.append(str(s))

add("=" * 72)
add("P5-NAMC v6A JSON AUDIT DATA")
add("=" * 72)
add()

# 1. Key matching
add("### Section 1: Key matching (v5 vs v6A)")
add()
v5_keys  = set(v5_by_key.keys())
v6a_keys = set(v6a_by_key.keys())
add(f"v5 keys:  {len(v5_keys)}")
add(f"v6A keys: {len(v6a_keys)}")
add(f"Intersection: {len(v5_keys & v6a_keys)}")
add(f"Only in v5:   {len(v5_keys - v6a_keys)}")
add(f"Only in v6A:  {len(v6a_keys - v5_keys)}")
add()

# 2. Provenance
add("### Section 2: Provenance hashes")
add()
if v6a:
    first = v6a[0]
    add(f"v6A protocol_id:      {first.get('protocol_id')}")
    add(f"v6A script_sha256:    {first.get('script_sha256')}")
    add(f"v6A baseline_sha256:  {first.get('baseline_sha256')}")
    add(f"v6A version:          {first.get('version')}")
add()

# 3. Paired analysis per (config, precision, hard_ic)
add("### Section 3: Paired analysis (same seed, v5 -> v6A)")
add()
add(f"{'config':<12}{'prec':<6}{'hard':<6}{'n':>3}"
    f"{'v5_med':>12}{'v6A_med':>12}{'fold_med':>10}"
    f"{'v5_min':>12}{'v5_max':>12}{'v6A_min':>12}{'v6A_max':>12}")
add("-" * 110)

groups = {}
for key, r5 in v5_by_key.items():
    if key not in v6a_by_key:
        continue
    r6 = v6a_by_key[key]
    g = (r5["config"], r5["precision"], r5["use_hard_ic"])
    groups.setdefault(g, []).append((r5, r6))

for g in sorted(groups.keys()):
    pairs = groups[g]
    v5_err  = np.array([r5["near_pole_rel_err"] for r5, r6 in pairs])
    v6_err  = np.array([r6["near_pole_rel_err"] for r5, r6 in pairs])
    folds   = v6_err / np.maximum(v5_err, 1e-30)
    add(f"{g[0]:<12}{g[1]:<6}{str(g[2]):<6}{len(pairs):>3}"
        f"{np.median(v5_err):>12.3e}{np.median(v6_err):>12.3e}"
        f"{np.median(folds):>10.2f}"
        f"{v5_err.min():>12.3e}{v5_err.max():>12.3e}"
        f"{v6_err.min():>12.3e}{v6_err.max():>12.3e}")

add()

# 4. Iteration and closure behavior
add("### Section 4: L-BFGS iteration behavior (v5 -> v6A)")
add()
add(f"{'config':<12}{'prec':<6}{'hard':<6}"
    f"{'v5_iters_med':>14}{'v6A_iters_med':>15}"
    f"{'v6A_iters_max':>15}{'n_le2':>8}")
add("-" * 80)
for g in sorted(groups.keys()):
    pairs = groups[g]
    it5 = [r5.get("lbfgs_iters_run", 0) for r5, r6 in pairs]
    it6 = [r6.get("lbfgs_iters_run", 0) for r5, r6 in pairs]
    n_le2 = sum(1 for x in it6 if x <= 2)
    add(f"{g[0]:<12}{g[1]:<6}{str(g[2]):<6}"
        f"{np.median(it5):>14.1f}{np.median(it6):>15.1f}"
        f"{max(it6):>15d}{n_le2:>8d}")
add()

# 5. Residual comparison
add("### Section 5: Validation residual (v5 -> v6A)")
add()
add(f"{'config':<12}{'prec':<6}{'hard':<6}"
    f"{'v5_res_med':>13}{'v6A_res_med':>14}"
    f"{'fold_med':>10}{'n_worse':>10}")
add("-" * 78)
for g in sorted(groups.keys()):
    pairs = groups[g]
    res5 = np.array([r5["val_residual"] for r5, r6 in pairs])
    res6 = np.array([r6["val_residual"] for r5, r6 in pairs])
    folds = res6 / np.maximum(res5, 1e-30)
    n_worse = int(np.sum(res6 > res5))
    add(f"{g[0]:<12}{g[1]:<6}{str(g[2]):<6}"
        f"{np.median(res5):>13.3e}{np.median(res6):>14.3e}"
        f"{np.median(folds):>10.2f}{n_worse:>10d}")
add()

# 6. Direct vs Regular gap
add("### Section 6: Direct vs Regular gap (median)")
add()
add(f"{'prec':<6}{'tolerance':<12}{'Direct':>12}{'Regular':>12}{'Gap':>10}")
add("-" * 60)
for prec in ("fp32", "fp64"):
    for tol, src, label in [("1e-12", "v5", "v5"), ("1e-6", "v6A", "v6A")]:
        source = v5_by_key if src == "v5" else v6a_by_key
        direct_vals = [r["near_pole_rel_err"] for r in source.values()
                       if r["config"] == "direct" and r["precision"] == prec
                       and r["use_hard_ic"] == True and r["optimizer"] == "adam_lbfgs"]
        regular_vals = [r["near_pole_rel_err"] for r in source.values()
                        if r["config"] == "regular" and r["precision"] == prec
                        and r["optimizer"] == "adam_lbfgs"]
        if direct_vals and regular_vals:
            d = np.median(direct_vals); r = np.median(regular_vals)
            add(f"{prec:<6}{label:<12}{d:>12.3e}{r:>12.3e}{d/r:>10.0f}")
add()

# 7. Paired fold per-seed detail
add("### Section 7: Per-seed paired fold (v6A / v5)")
add()
add(f"{'config':<12}{'prec':<6}{'hard':<6}{'seed':>6}"
    f"{'v5_err':>13}{'v6A_err':>13}{'fold':>8}")
add("-" * 72)
for g in sorted(groups.keys()):
    pairs = sorted(groups[g], key=lambda p: p[0]["seed"])
    for r5, r6 in pairs:
        fold = r6["near_pole_rel_err"] / max(r5["near_pole_rel_err"], 1e-30)
        add(f"{g[0]:<12}{g[1]:<6}{str(g[2]):<6}{r5['seed']:>6}"
            f"{r5['near_pole_rel_err']:>13.3e}{r6['near_pole_rel_err']:>13.3e}"
            f"{fold:>8.2f}")
add()

OUT.write_text("\n".join(lines), encoding="utf-8")
print(f"[OK] Saved: {OUT}")
print(f"     Size: {OUT.stat().st_size / 1024:.1f} KB")