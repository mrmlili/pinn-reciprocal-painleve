"""generate_paired_csvs_v2.py
Read-only analysis of the locked v5/v6A JSON files.
Writes four corrected CSVs to a fresh `audit_csv_v2` subfolder.
Does not modify raw JSON, code, or manuscript files.
"""
from pathlib import Path
import json
import csv
import math
import hashlib
import numpy as np

BASE = Path(__file__).resolve().parent
OUT = BASE / "audit_csv_v2_1"
OUT.mkdir(exist_ok=True)

with (BASE / "matrix_results_v5.json").open(encoding="utf-8") as f:
    v5 = json.load(f)
with (BASE / "matrix_results_v6A_tolerance.json").open(encoding="utf-8") as f:
    v6 = json.load(f)

def key_of(r):
    return (r["config"], r["precision"], r["optimizer"],
            bool(r["use_hard_ic"]), int(r["seed"]))

def check_finite(record, label):
    for k, value in record.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if not math.isfinite(float(value)):
                raise ValueError(f"Non-finite {label} field {k}: {value}")

for i, r in enumerate(v5): check_finite(r, f"v5[{i}]")
for i, r in enumerate(v6): check_finite(r, f"v6A[{i}]")

v5_map = {key_of(r): r for r in v5}
v6_map = {key_of(r): r for r in v6}
if len(v5_map) != len(v5): raise ValueError("Duplicate key in v5")
if len(v6_map) != len(v6): raise ValueError("Duplicate key in v6A")
if len(v5) != 100 or len(v6) != 50:
    raise ValueError(f"Unexpected record counts: v5={len(v5)}, v6A={len(v6)}")

v5_lbfgs = {k for k, r in v5_map.items() if r["optimizer"] == "adam_lbfgs"}
v6_keys = set(v6_map)
if len(v5_lbfgs) != 50 or v6_keys != v5_lbfgs:
    raise ValueError("v6A keys are not exactly the 50 v5 Adam-LBFGS keys")

protocols = {r.get("protocol_id") for r in v6}
scripts = {r.get("script_sha256") for r in v6}
baselines = {r.get("baseline_sha256") for r in v6}
if len(protocols) != 1 or protocols != {"v6A_joint_tolerance_1e-6_residual_checkpoint_v1"}:
    raise ValueError(f"Unexpected protocol IDs: {protocols}")
if len(scripts) != 1 or len(baselines) != 1:
    raise ValueError("Inconsistent provenance fields in v6A")
for r in v6:
    if r.get("lbfgs_tol_grad") != 1e-6 or r.get("lbfgs_tol_change") != 1e-6:
        raise ValueError("Unexpected v6A tolerance value")

# Recheck file-level provenance on the local canonical files.
def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

v5_json_sha = sha256(BASE / "matrix_results_v5.json")
expected_v5_json_sha = "bd65a8d8e941be4d2dc1f9d1e0a1c166df7a5600d514b4aa60ea6c8a30fac433"
if v5_json_sha != expected_v5_json_sha:
    raise ValueError(f"Local v5 JSON hash differs from locked baseline: {v5_json_sha}")
if baselines != {v5_json_sha}:
    raise ValueError(f"v6A baseline hash does not match local v5 JSON: {v5_json_sha}")
v6_script_path = BASE / "experiment_matrix_v6A_tolerance.py"
if not v6_script_path.is_file():
    raise FileNotFoundError(f"Missing v6A script needed for hash verification: {v6_script_path}")
v6_script_sha = sha256(v6_script_path)
if scripts != {v6_script_sha}:
    raise ValueError(f"v6A script hash does not match local source: {v6_script_sha}")
v5_script_path = BASE / "experiment_matrix_v5_lbfgs_fix.py"
if v5_script_path.is_file():
    expected_v5_script_sha = "6f25200a6aa050902abdaa39549bd3680ac8f5f8b8e18c692579ddeb40c841cb"
    actual_v5_script_sha = sha256(v5_script_path)
    if actual_v5_script_sha != expected_v5_script_sha:
        raise ValueError(f"v5 source hash mismatch: {actual_v5_script_sha}")

pairs = []
for k, r6 in v6_map.items():
    r5 = v5_map[k]
    pairs.append((r5, r6))

# Per-seed paired table: only fields present and comparable in both versions.
per_seed = []
for r5, r6 in pairs:
    e5 = float(r5["near_pole_rel_err"])
    e6 = float(r6["near_pole_rel_err"])
    q5 = float(r5["val_residual"])
    q6 = float(r6["val_residual"])
    per_seed.append({
        "config": r5["config"], "precision": r5["precision"],
        "use_hard_ic": bool(r5["use_hard_ic"]), "seed": int(r5["seed"]),
        "v5_near_err": e5, "v6A_near_err": e6,
        "near_fold": e6 / max(abs(e5), 1e-30),
        "near_abs_diff": e6 - e5,
        "near_sign": "up" if e6 > e5 else ("down" if e6 < e5 else "equal"),
        "v5_val_residual": q5, "v6A_val_residual": q6,
        "residual_fold": q6 / max(abs(q5), 1e-30),
        "residual_sign": "up" if q6 > q5 else ("down" if q6 < q5 else "equal"),
        "v5_y0_abs_err": float(r5["y0_abs_err"]),
        "v6A_y0_abs_err": float(r6["y0_abs_err"]),
        "v5_lbfgs_iters": int(r5.get("lbfgs_iters_run", 0)),
        "v6A_lbfgs_iters": int(r6.get("lbfgs_iters_run", 0)),
        "v6A_closure_calls": int(r6.get("lbfgs_closure_calls", 0)),
    })
per_seed.sort(key=lambda r: (r["config"], r["precision"], r["use_hard_ic"], r["seed"]))

def write_csv(path, rows):
    if not rows: raise ValueError(f"No rows for {path.name}")
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

write_csv(OUT / "paired_per_seed_v2.csv", per_seed)

# Group summaries.
groups = {}
for r in per_seed:
    g = (r["config"], r["precision"], r["use_hard_ic"])
    groups.setdefault(g, []).append(r)
if len(groups) != 10 or any(len(v) != 5 for v in groups.values()):
    raise ValueError("Expected exactly 10 groups with 5 seeds each")

summary = []
behavior = []
for g in sorted(groups):
    rows = groups[g]
    e5 = np.asarray([r["v5_near_err"] for r in rows], dtype=float)
    e6 = np.asarray([r["v6A_near_err"] for r in rows], dtype=float)
    folds = np.asarray([r["near_fold"] for r in rows], dtype=float)
    q5 = np.asarray([r["v5_val_residual"] for r in rows], dtype=float)
    q6 = np.asarray([r["v6A_val_residual"] for r in rows], dtype=float)
    qfold = q6 / np.maximum(np.abs(q5), 1e-30)
    it5 = np.asarray([r["v5_lbfgs_iters"] for r in rows], dtype=int)
    it6 = np.asarray([r["v6A_lbfgs_iters"] for r in rows], dtype=int)
    cc6 = np.asarray([r["v6A_closure_calls"] for r in rows], dtype=int)
    summary.append({
        "config": g[0], "precision": g[1], "use_hard_ic": g[2], "n": len(rows),
        "v5_near_median": np.median(e5), "v6A_near_median": np.median(e6),
        "paired_fold_median": np.median(folds),
        "paired_fold_q25": np.percentile(folds, 25),
        "paired_fold_q75": np.percentile(folds, 75),
        "near_up": sum(r["near_sign"] == "up" for r in rows),
        "near_down": sum(r["near_sign"] == "down" for r in rows),
        "near_equal": sum(r["near_sign"] == "equal" for r in rows),
        "v5_residual_median": np.median(q5), "v6A_residual_median": np.median(q6),
        "paired_residual_fold_median": np.median(qfold),
        "residual_up": sum(r["residual_sign"] == "up" for r in rows),
        "residual_down": sum(r["residual_sign"] == "down" for r in rows),
        "residual_equal": sum(r["residual_sign"] == "equal" for r in rows),
    })
    behavior.append({
        "config": g[0], "precision": g[1], "use_hard_ic": g[2], "n": len(rows),
        "v5_iters_min": int(it5.min()), "v5_iters_median": float(np.median(it5)),
        "v5_iters_max": int(it5.max()), "v6A_iters_min": int(it6.min()),
        "v6A_iters_median": float(np.median(it6)), "v6A_iters_max": int(it6.max()),
        "v6A_closure_min": int(cc6.min()), "v6A_closure_median": float(np.median(cc6)),
        "v6A_closure_max": int(cc6.max()), "n_iters_le2": int(np.sum(it6 <= 2)),
    })

write_csv(OUT / "paired_summary_by_group_v2.csv", summary)
write_csv(OUT / "lbfgs_behavior_by_group_v2.csv", behavior)

# Descriptive configuration contrast: Direct-Hard versus Regular-Soft.
gap = []
for precision in ("fp32", "fp64"):
    for dataset, source in (("v5", v5_map), ("v6A", v6_map)):
        direct = [r["near_pole_rel_err"] for r in source.values()
                  if r["optimizer"] == "adam_lbfgs" and r["config"] == "direct"
                  and r["precision"] == precision and bool(r["use_hard_ic"])]
        regular = [r["near_pole_rel_err"] for r in source.values()
                   if r["optimizer"] == "adam_lbfgs" and r["config"] == "regular"
                   and r["precision"] == precision and not bool(r["use_hard_ic"])]
        dmed, rmed = float(np.median(direct)), float(np.median(regular))
        gap.append({"precision": precision, "dataset": dataset,
                    "direct_hard_median": dmed, "regular_soft_median": rmed,
                    "ratio_of_group_medians": dmed / rmed,
                    "comparison_note": "descriptive; Hard IC vs Soft IC"})
write_csv(OUT / "direct_hard_vs_regular_soft_gap_v2.csv", gap)

all_near = [r["near_sign"] for r in per_seed]
all_res = [r["residual_sign"] for r in per_seed]
all_iters = [r["v6A_lbfgs_iters"] for r in per_seed]
near_counts = {s: all_near.count(s) for s in ("up", "down", "equal")}
res_counts = {s: all_res.count(s) for s in ("up", "down", "equal")}
n_le2 = sum(x <= 2 for x in all_iters)
if near_counts != {"up": 39, "down": 3, "equal": 8}:
    raise ValueError(f"Near-error counts differ from audited checkpoint: {near_counts}")
if res_counts != {"up": 40, "down": 2, "equal": 8}:
    raise ValueError(f"Residual counts differ from audited checkpoint: {res_counts}")
if n_le2 != 24:
    raise ValueError(f"L-BFGS <=2 iteration count differs from audited checkpoint: {n_le2}")
print("[PASS] 50 paired rows; 10 groups x 5 seeds; key and file-hash provenance checks passed.")
print("Near-error counts use strict full-precision comparisons (no rounding/tolerance).")
print("Near-error signs:", near_counts)
print("Residual signs:", res_counts)
print("v6A runs with <=2 iterations:", n_le2, "/", len(all_iters))
print("Wrote corrected CSVs to:", OUT)
