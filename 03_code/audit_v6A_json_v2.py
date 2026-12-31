"""Read-only, strict paired audit for P5-NAMC v5 vs v6A.

Run from the directory containing the four canonical files:
    python audit_v6A_json_v2.py

Optional explicit paths:
    python audit_v6A_json_v2.py --base . --out-dir .

The script does not modify any input. It writes a TXT report and two CSV files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

EXPECTED_V5_SHA256 = "bd65a8d8e941be4d2dc1f9d1e0a1c166df7a5600d514b4aa60ea6c8a30fac433"
EXPECTED_V5_CODE_SHA256 = "6f25200a6aa050902abdaa39549bd3680ac8f5f8b8e18c692579ddeb40c841cb"
EXPECTED_V6A_PROTOCOL = "v6A_joint_tolerance_1e-6_residual_checkpoint_v1"
EXPECTED_V6A_CODE_SHA256 = "422c86b270087de2d390b1ff8f1714a6d44393c3f63f6beaa9246e008a57c2d9"
SEEDS = (42, 7, 123, 2024, 999)
CONFIGS = (("direct", False), ("direct", True), ("log", False),
           ("multiplied", False), ("regular", False))
PRECISIONS = ("fp32", "fp64")
NUMERIC_FIELDS = (
    "near_pole_rel_err", "far_rel_err", "y0_abs_err", "val_residual",
    "val_residual_adam", "tau_star", "wall_s", "min_w",
    "frac_w_nonpositive",
)


def reject_constant(value: str):
    raise ValueError(f"Non-standard JSON numeric constant is forbidden: {value}")


def load_json_strict(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f, parse_constant=reject_constant)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def key_of(r: dict) -> tuple:
    return (r["config"], r["precision"], r["optimizer"],
            bool(r["use_hard_ic"]), int(r["seed"]))


def expected_keys() -> set[tuple]:
    return {
        (cfg, precision, "adam_lbfgs", hard, seed)
        for precision in PRECISIONS
        for seed in SEEDS
        for cfg, hard in CONFIGS
    }


def assert_unique_records(records: list, label: str) -> dict:
    if not isinstance(records, list):
        raise TypeError(f"{label} must be a JSON list")
    keyed = {}
    for i, r in enumerate(records):
        if not isinstance(r, dict):
            raise TypeError(f"{label}[{i}] is not an object")
        k = key_of(r)
        if k in keyed:
            raise ValueError(f"Duplicate {label} run key: {k}")
        keyed[k] = r
    return keyed


def require_finite(records: list, label: str):
    issues = []
    for i, r in enumerate(records):
        for field in NUMERIC_FIELDS:
            if field not in r:
                issues.append(f"{label}[{i}] missing {field}")
                continue
            value = r[field]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                issues.append(f"{label}[{i}] invalid/nonfinite {field}={value!r}")
        for field in ("best_ep", "lbfgs_iters_run"):
            if field in r and (not isinstance(r[field], int) or r[field] < 0):
                issues.append(f"{label}[{i}] invalid {field}={r[field]!r}")
    if issues:
        raise ValueError("\n".join(issues[:50]))


def group_stats(records5: list, records6: list):
    by5 = assert_unique_records(records5, "v5")
    by6 = assert_unique_records(records6, "v6A")
    target = expected_keys()
    v5_targets = {k: v for k, v in by5.items() if k[2] == "adam_lbfgs"}
    if set(v5_targets) != target:
        raise ValueError(
            f"v5 target-key mismatch: missing={len(target-set(v5_targets))}, "
            f"unexpected={len(set(v5_targets)-target)}"
        )
    if set(by6) != target:
        raise ValueError(
            f"v6A key mismatch: missing={len(target-set(by6))}, "
            f"unexpected={len(set(by6)-target)}"
        )
    if len(records5) != 100 or len(records6) != 50:
        raise ValueError(f"Expected 100 v5 and 50 v6A records; got {len(records5)} and {len(records6)}")

    groups = defaultdict(list)
    seed_rows = []
    for k in sorted(target):
        a, b = v5_targets[k], by6[k]
        cfg, precision, _, hard, seed = k
        for field in ("near_pole_rel_err", "val_residual", "val_residual_adam"):
            if field not in a or field not in b:
                raise ValueError(f"Missing paired field {field} for key {k}")
        if not math.isclose(float(a["val_residual_adam"]), float(b["val_residual_adam"]),
                            rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError(f"Adam-stage residual mismatch for key {k}")
        if int(a["best_ep"]) != int(b["best_ep"]):
            raise ValueError(f"Adam checkpoint epoch mismatch for key {k}")
        if b.get("protocol_id") != EXPECTED_V6A_PROTOCOL:
            raise ValueError(f"Unexpected v6A protocol for key {k}: {b.get('protocol_id')}")
        if b.get("version") != "v6A_tolerance_1e-6":
            raise ValueError(f"Unexpected v6A version for key {k}: {b.get('version')}")
        if float(b.get("lbfgs_tol_grad", float("nan"))) != 1e-6:
            raise ValueError(f"Wrong tolerance_grad for key {k}")
        if float(b.get("lbfgs_tol_change", float("nan"))) != 1e-6:
            raise ValueError(f"Wrong tolerance_change for key {k}")
        groups[(cfg, precision, hard)].append((seed, a, b))
        seed_rows.append({
            "config": cfg, "precision": precision, "use_hard_ic": hard, "seed": seed,
            "near_v5": a["near_pole_rel_err"], "near_v6A": b["near_pole_rel_err"],
            "near_fold_v6A_over_v5": b["near_pole_rel_err"] / max(a["near_pole_rel_err"], 1e-300),
            "valres_v5": a["val_residual"], "valres_v6A": b["val_residual"],
            "valres_fold_v6A_over_v5": b["val_residual"] / max(a["val_residual"], 1e-300),
            "iters_v5": a["lbfgs_iters_run"], "iters_v6A": b["lbfgs_iters_run"],
            "closures_v6A": b.get("lbfgs_closure_calls", ""),
        })

    group_rows = []
    for (cfg, precision, hard), pairs in sorted(groups.items()):
        pairs.sort(key=lambda x: x[0])
        e5 = [float(p[1]["near_pole_rel_err"]) for p in pairs]
        e6 = [float(p[2]["near_pole_rel_err"]) for p in pairs]
        v5 = [float(p[1]["val_residual"]) for p in pairs]
        v6 = [float(p[2]["val_residual"]) for p in pairs]
        ef = [b/a for a, b in zip(e5, e6)]
        vf = [b/a for a, b in zip(v5, v6)]
        i5 = [int(p[1]["lbfgs_iters_run"]) for p in pairs]
        i6 = [int(p[2]["lbfgs_iters_run"]) for p in pairs]
        cc6 = [int(p[2].get("lbfgs_closure_calls", 0)) for p in pairs]
        group_rows.append({
            "config": cfg, "precision": precision, "use_hard_ic": hard, "n": len(pairs),
            "near_v5_median": median(e5), "near_v6A_median": median(e6),
            "near_paired_fold_median": median(ef),
            "near_worse": sum(b > a for a, b in zip(e5, e6)),
            "near_better": sum(b < a for a, b in zip(e5, e6)),
            "near_equal": sum(b == a for a, b in zip(e5, e6)),
            "near_worse_rel_1e-5": sum(b/a > 1+1e-5 for a, b in zip(e5, e6)),
            "near_better_rel_1e-5": sum(b/a < 1-1e-5 for a, b in zip(e5, e6)),
            "near_equal_rel_1e-5": sum(abs(b/a-1) <= 1e-5 for a, b in zip(e5, e6)),
            "val_v5_median": median(v5), "val_v6A_median": median(v6),
            "val_paired_fold_median": median(vf),
            "val_worse": sum(b > a for a, b in zip(v5, v6)),
            "val_better": sum(b < a for a, b in zip(v5, v6)),
            "val_equal": sum(b == a for a, b in zip(v5, v6)),
            "iters_v5_median": median(i5), "iters_v6A_median": median(i6),
            "iters_v6A_min": min(i6), "iters_v6A_max": max(i6),
            "iters_v6A_le2": sum(x <= 2 for x in i6),
            "closures_v6A_median": median(cc6),
        })
    return group_rows, seed_rows, v5_targets, by6


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path("."), help="Folder with the four source files")
    p.add_argument("--out-dir", type=Path, default=None, help="Output folder; defaults to --base")
    p.add_argument("--v5-json", default="matrix_results_v5.json")
    p.add_argument("--v6a-json", default="matrix_results_v6A_tolerance.json")
    p.add_argument("--v5-code", default="experiment_matrix_v5_lbfgs_fix.py")
    p.add_argument("--v6a-code", default="experiment_matrix_v6A_tolerance.py")
    args = p.parse_args()
    base = args.base.resolve()
    out_dir = (args.out_dir or base).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    v5_path, v6_path = base/args.v5_json, base/args.v6a_json
    v5_code, v6_code = base/args.v5_code, base/args.v6a_code
    for f in (v5_path, v6_path, v5_code, v6_code):
        if not f.is_file():
            raise FileNotFoundError(f"Required input file missing: {f}")

    v5 = load_json_strict(v5_path)
    v6 = load_json_strict(v6_path)
    require_finite(v5, "v5")
    require_finite(v6, "v6A")
    group_rows, seed_rows, v5_targets, by6 = group_stats(v5, v6)

    v5_json_hash = sha256(v5_path)
    v6_json_hash = sha256(v6_path)
    v5_code_hash = sha256(v5_code)
    v6_code_hash = sha256(v6_code)
    declared_v6_script = {r.get("script_sha256") for r in v6}
    declared_v6_base = {r.get("baseline_sha256") for r in v6}
    if len(declared_v6_script) != 1 or len(declared_v6_base) != 1:
        raise ValueError("v6A provenance fields are not constant across all records")
    declared_v6_script = next(iter(declared_v6_script))
    declared_v6_base = next(iter(declared_v6_base))
    if declared_v6_script != v6_code_hash:
        raise ValueError(f"v6A source hash mismatch: JSON says {declared_v6_script}, file is {v6_code_hash}")
    if declared_v6_base != v5_json_hash:
        raise ValueError(f"v5 baseline hash mismatch: v6A says {declared_v6_base}, actual file is {v5_json_hash}")
    if v6_code_hash != EXPECTED_V6A_CODE_SHA256:
        raise ValueError(f"v6A script differs from checkpoint hash: {v6_code_hash}")
    if v5_json_hash != EXPECTED_V5_SHA256:
        raise ValueError(f"v5 JSON differs from checkpoint hash: {v5_json_hash}")
    if v5_code_hash != EXPECTED_V5_CODE_SHA256:
        raise ValueError(f"v5 script differs from checkpoint hash: {v5_code_hash}")

    all_e5 = [float(r["near_pole_rel_err"]) for r in v5_targets.values()]
    all_e6 = [float(by6[k]["near_pole_rel_err"]) for k in v5_targets]
    all_i5 = [int(r["lbfgs_iters_run"]) for r in v5_targets.values()]
    all_i6 = [int(by6[k]["lbfgs_iters_run"]) for k in v5_targets]
    all_c6 = [int(by6[k]["lbfgs_closure_calls"]) for k in v5_targets]
    all_v5 = [float(r["val_residual"]) for r in v5_targets.values()]
    all_v6 = [float(by6[k]["val_residual"]) for k in v5_targets]

    counts_e = (sum(b>a for a,b in zip(all_e5,all_e6)),
                sum(b<a for a,b in zip(all_e5,all_e6)),
                sum(b==a for a,b in zip(all_e5,all_e6)))
    counts_v = (sum(b>a for a,b in zip(all_v5,all_v6)),
                sum(b<a for a,b in zip(all_v5,all_v6)),
                sum(b==a for a,b in zip(all_v5,all_v6)))

    lines = [
        "P5-NAMC v6A strict paired audit",
        "="*72,
        f"v5 records: {len(v5)} (Adam={sum(r['optimizer']=='adam' for r in v5)}, Adam/L-BFGS={len(v5_targets)})",
        f"v6A records: {len(v6)}",
        f"Paired keys: {len(v5_targets)}; all expected keys matched",
        f"v5 JSON SHA256: {v5_json_hash}",
        f"v6A JSON SHA256: {v6_json_hash}",
        f"v5 code SHA256: {v5_code_hash}",
        f"v6A code SHA256: {v6_code_hash}",
        f"v6A declared protocol: {EXPECTED_V6A_PROTOCOL}",
        f"Near-error strict higher/lower/equal: {counts_e}",
        f"Near-error with 1e-5 relative tie band: higher={sum(r['near_worse_rel_1e-5'] for r in group_rows)}, lower={sum(r['near_better_rel_1e-5'] for r in group_rows)}, same={sum(r['near_equal_rel_1e-5'] for r in group_rows)}",
        f"Validation-residual strict higher/lower/equal: {counts_v}",
        f"L-BFGS iteration median: v5={median(all_i5)}, v6A={median(all_i6)}; v6A <=2: {sum(x<=2 for x in all_i6)}/50",
        f"v6A iterations min/max: {min(all_i6)}/{max(all_i6)}",
        f"v6A closure calls median/min/max: {median(all_c6)}/{min(all_c6)}/{max(all_c6)}",
        "",
        "Group summary CSV: P5-NAMC_v6A_paired_group_summary.csv",
        "Per-seed CSV: P5-NAMC_v6A_paired_seed_table.csv",
        "NOTE: This script verifies bytes and JSON only when run locally on the original files.",
    ]
    (out_dir/"audit_v6A_data.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    write_csv(out_dir/"P5-NAMC_v6A_paired_group_summary.csv", group_rows)
    write_csv(out_dir/"P5-NAMC_v6A_paired_seed_table.csv", seed_rows)
    print("[PASS] Strict content, key-set, finite-value, tolerance, and hash checks.")
    print("[OK] Wrote audit_v6A_data.txt and paired CSV tables to", out_dir)


if __name__ == "__main__":
    main()
