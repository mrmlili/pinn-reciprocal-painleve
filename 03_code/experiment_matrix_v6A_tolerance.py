"""
experiment_matrix_v6A_tolerance.py

v6A: 50-run tolerance audit for PINNs near movable singularities.

Design: 2x2 factorial
  - Precision: FP32, FP64
  - Tolerance: 1e-12 (v5 baseline, already available), 1e-6 (v6A, new)
  Total new runs: 50 (25 FP32 + 25 FP64)

Protocol: identical to v5 EXCEPT two L-BFGS tolerance values.
Additional post-training diagnostics and run-management checks do not
modify the training objective or optimizer updates.

Changes vs the previous v6A version:
  - Finite check on raw network output (not just y_pred)
  - json.dump with allow_nan=False
  - Finite check on all diagnostic values before return
  - Provenance: protocol_id, script_sha256, baseline_sha256
  - Preflight: if existing output has incompatible provenance, exit
    with a clear message (user must rename manually)

Inputs:  matrix_results_v5.json   (50 adam_lbfgs baseline runs)
Outputs: matrix_results_v6A_tolerance.json  (50 new runs)
         matrix_results_v6A_failures.json   (if any run fails)

Author:  Maryam Jalili (2026)
"""

import json, time, os, tempfile, hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp

# ==========================================
# Configuration — IDENTICAL to v5 except tolerance
# ==========================================
DEVICE = torch.device("cpu")
SEEDS = [42, 7, 123, 2024, 999]
T_MAX_RATIO = 0.95
LAMBDA_IC = 10.0
N_TRAIN = 1000
N_VAL = 300
EPOCHS_ADAM_LBFGS = 10000
LBFGS_MAX_ITER = 500
LBFGS_HISTORY = 100

# *** THE ONLY PROTOCOL CHANGE vs v5 ***
LBFGS_TOL_GRAD = 1e-6        # v5: 1e-12
LBFGS_TOL_CHANGE = 1e-6      # v5: 1e-12

INPUT_FILE = "matrix_results_v5.json"
OUTPUT_FILE = "matrix_results_v6A_tolerance.json"
FAILURES_FILE = "matrix_results_v6A_failures.json"

# *** Provenance ***
PROTOCOL_ID = "v6A_joint_tolerance_1e-6_residual_checkpoint_v1"
SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

# ==========================================
# Reference solution — IDENTICAL to v5
# ==========================================
def get_reference_solution():
    def ode(t, y): return [y[1], y[0]**3]
    def event(t, y): return y[0] - 1e6
    event.terminal = True
    event.direction = 1
    sol = solve_ivp(ode, [0, 2.0], [1.0, 0.0], method='DOP853',
                    events=event, rtol=1e-12, atol=1e-12)
    t_star = sol.t_events[0][0]
    T_max = T_MAX_RATIO * t_star
    t_eval = np.linspace(0, T_max, 2001)
    sol_eval = solve_ivp(ode, [0, T_max], [1.0, 0.0], method='DOP853',
                         t_eval=t_eval, rtol=1e-12, atol=1e-12)
    return t_star, T_max, t_eval, sol_eval.y[0]

T_STAR, T_MAX, t_ref, y_ref = get_reference_solution()

# ==========================================
# Collocation — IDENTICAL to v5
# ==========================================
def build_colloc(T_max, N, seed, dtype):
    np.random.seed(seed)
    u = np.random.uniform(0, 1, N)
    idx = np.arange(N)
    t = np.zeros(N)
    t[idx % 3 == 0] = T_max * u[idx % 3 == 0]
    t[idx % 3 == 1] = T_max * (1 - (1 - u[idx % 3 == 1])**2)
    t[idx % 3 == 2] = T_max * (1 - (1 - u[idx % 3 == 2])**4)
    return torch.tensor(t, dtype=dtype, device=DEVICE).view(-1, 1).requires_grad_(True)

# ==========================================
# Network — IDENTICAL to v5
# ==========================================
class PINN(nn.Module):
    def __init__(self, use_hard_ic=False):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 1)
        )
        self.use_hard_ic = use_hard_ic

    def forward(self, t):
        if self.use_hard_ic:
            return 1.0 + t**2 * self.net(t)
        return self.net(t)

# ==========================================
# Residuals & IC — IDENTICAL to v5
# ==========================================
def compute_residuals(model, t_col, config):
    out = model(t_col)
    out_t = torch.autograd.grad(out, t_col, torch.ones_like(out), create_graph=True)[0]
    out_tt = torch.autograd.grad(out_t, t_col, torch.ones_like(out_t), create_graph=True)[0]
    if config == "direct":       return out_tt - out**3
    elif config == "regular":    return out_tt + out**3
    elif config == "multiplied": return 2*(out_t)**2 - out*out_tt - 1.0
    elif config == "log":        return out_tt + (out_t)**2 - torch.exp(2*out)
    raise ValueError(f"Unknown config: {config}")

def get_ic_loss(model, config, dtype):
    t0 = torch.zeros(1, 1, dtype=dtype, device=DEVICE, requires_grad=True)
    out0 = model(t0)
    out0_t = torch.autograd.grad(out0, t0, torch.ones_like(out0), create_graph=True)[0]
    if config in ["direct", "regular", "multiplied"]:
        return (out0 - 1.0)**2 + (out0_t - 0.0)**2
    elif config == "log":
        return (out0 - 0.0)**2 + (out0_t - 0.0)**2

# ==========================================
# I/O — safe_save with allow_nan=False
# ==========================================
def safe_save(data, filename):
    fd, tmp = tempfile.mkstemp(dir=".", text=True)
    try:
        with os.fdopen(fd, 'w') as f:
            # *** PATCH: allow_nan=False prevents NaN/Infinity in JSON ***
            json.dump(data, f, indent=2, allow_nan=False)
        os.replace(tmp, filename)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise

def key_of(r):
    return f"{r['config']}_{r['precision']}_{r['optimizer']}_{r['use_hard_ic']}_{r['seed']}"

# ==========================================
# Training — IDENTICAL to v5 except tolerance
# ==========================================
def train_run(config, precision, optimizer_type, seed, use_hard_ic=False,
              epochs_adam=EPOCHS_ADAM_LBFGS):
    torch.manual_seed(seed)
    dtype = torch.float64 if precision == "fp64" else torch.float32

    t_train = build_colloc(T_MAX, N_TRAIN, seed, dtype)
    t_val = build_colloc(T_MAX, N_VAL, seed + 1000, dtype)
    model = PINN(use_hard_ic=use_hard_ic).to(DEVICE).to(dtype)

    def get_loss(t, is_val=False):
        res = compute_residuals(model, t, config)
        mse_res = torch.mean(res**2)
        if is_val:
            return mse_res
        if use_hard_ic:
            return mse_res
        ic_loss = get_ic_loss(model, config, dtype)
        return mse_res + LAMBDA_IC * ic_loss

    # ---- Adam phase ----
    opt_adam = torch.optim.Adam(model.parameters(), lr=1e-3)
    best_val_res_adam = float('inf')
    best_model_state = None
    best_ep = 0

    for epoch in range(epochs_adam):
        opt_adam.zero_grad()
        loss = get_loss(t_train)
        loss.backward()
        opt_adam.step()
        if epoch % 1000 == 0 or epoch == epochs_adam - 1:
            val_res = get_loss(t_val, is_val=True)
            if val_res.item() < best_val_res_adam:
                best_val_res_adam = val_res.item()
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_ep = epoch

    model.load_state_dict(best_model_state)
    model = model.to(dtype)

    # ---- L-BFGS phase ----
    lbfgs_iters = 0
    lbfgs_closure_calls = 0
    val_residual_post = best_val_res_adam

    if optimizer_type == "adam_lbfgs":
        opt_lbfgs = torch.optim.LBFGS(
            model.parameters(), lr=0.1, max_iter=LBFGS_MAX_ITER,
            tolerance_grad=LBFGS_TOL_GRAD,
            tolerance_change=LBFGS_TOL_CHANGE,
            history_size=LBFGS_HISTORY,
            line_search_fn="strong_wolfe"
        )
        def closure():
            nonlocal lbfgs_closure_calls
            lbfgs_closure_calls += 1
            opt_lbfgs.zero_grad()
            loss = get_loss(t_train)
            loss.backward()
            return loss
        opt_lbfgs.step(closure)

        if hasattr(opt_lbfgs, 'state') and len(opt_lbfgs.state) > 0:
            first_state = next(iter(opt_lbfgs.state.values()))
            lbfgs_iters = first_state.get('n_iter', 0)

        val_res_post_tensor = get_loss(t_val, is_val=True)
        val_residual_post = val_res_post_tensor.item()

    # ---- Final evaluation ----
    t_test = torch.tensor(t_ref, dtype=dtype, device=DEVICE).view(-1, 1)
    with torch.no_grad():
        out_test = model(t_test)
        # *** PATCH: check raw network output FIRST ***
        raw_out = out_test.cpu().numpy().flatten()

    # *** PATCH: finite check on raw output (before transformation) ***
    if not np.all(np.isfinite(raw_out)):
        n_bad = int(np.sum(~np.isfinite(raw_out)))
        raise FloatingPointError(
            f"Non-finite raw network output: config={config}, precision={precision}, "
            f"seed={seed}, n_nonfinite={n_bad}/{raw_out.size}"
        )

    frac_bad = 0.0
    frac_clipped = 0.0
    min_w = 0.0

    if config == "direct":
        y_pred = raw_out
    elif config in ["regular", "multiplied"]:
        w_pred = raw_out.copy()
        frac_bad = float(np.mean(w_pred <= 0))
        frac_clipped = float(np.mean(w_pred <= 1e-8))
        min_w = float(np.min(w_pred))
        w_pred = np.where(w_pred <= 1e-8, 1e-8, w_pred)
        y_pred = 1.0 / w_pred
    elif config == "log":
        y_pred = np.exp(raw_out)
    else:
        raise ValueError(f"Unknown config: {config}")

    # *** PATCH: finite check on transformed solution too ***
    if not np.all(np.isfinite(y_pred)):
        n_bad = int(np.sum(~np.isfinite(y_pred)))
        raise FloatingPointError(
            f"Non-finite reconstructed solution: config={config}, precision={precision}, "
            f"seed={seed}, n_nonfinite={n_bad}/{y_pred.size}"
        )

    rel_error = np.abs(y_pred - y_ref) / np.abs(y_ref)
    near_mask = t_ref >= 0.5 * T_STAR
    far_mask = t_ref < 0.5 * T_STAR

    # ---- Post-hoc IC diagnostics (no training effect) ----
    t0_t = torch.zeros(1, 1, dtype=dtype, device=DEVICE, requires_grad=True)
    out0_t = model(t0_t)
    out0_dt_t = torch.autograd.grad(out0_t, t0_t, torch.ones_like(out0_t), create_graph=False)[0]
    out0_np = out0_t.detach().cpu().numpy().flatten()[0]
    out0_dt_np = out0_dt_t.detach().cpu().numpy().flatten()[0]

    if config in ["direct", "regular", "multiplied"]:
        ic_val_err = abs(out0_np - 1.0)
        ic_der_err = abs(out0_dt_np - 0.0)
    else:
        ic_val_err = abs(out0_np - 0.0)
        ic_der_err = abs(out0_dt_np - 0.0)

    # ---- Local numeric values before building dict ----
    near_error = float(np.max(rel_error[near_mask]))
    far_error  = float(np.max(rel_error[far_mask]))
    y0_abs_err = float(np.abs(y_pred[0] - 1.0))

    # *** PATCH: finite check on all diagnostics ***
    diagnostics = np.asarray([
        near_error, far_error, val_residual_post, best_val_res_adam,
        y0_abs_err, ic_val_err, ic_der_err,
        frac_bad, frac_clipped, min_w
    ], dtype=float)

    if not np.all(np.isfinite(diagnostics)):
        raise FloatingPointError(
            f"Non-finite diagnostic values: config={config}, precision={precision}, "
            f"seed={seed}, diagnostics={diagnostics.tolist()}"
        )

    return {
        "config": config,
        "precision": precision,
        "optimizer": optimizer_type,
        "seed": seed,
        "use_hard_ic": use_hard_ic,
        "near_pole_rel_err": near_error,
        "far_rel_err": far_error,
        "y0_abs_err": y0_abs_err,
        "val_residual": float(val_residual_post),
        "val_residual_adam": float(best_val_res_adam),
        "best_ep": int(best_ep),
        "lbfgs_iters_run": int(lbfgs_iters),
        "lbfgs_closure_calls": int(lbfgs_closure_calls),
        "lbfgs_tol_grad": LBFGS_TOL_GRAD,
        "lbfgs_tol_change": LBFGS_TOL_CHANGE,
        "ic_val_err": float(ic_val_err),
        "ic_der_err": float(ic_der_err),
        "frac_w_nonpositive": frac_bad,
        "frac_w_clipped": frac_clipped,
        "min_w": min_w,
        "tau_star": float(T_STAR),
        "wall_s": 0.0,
        "version": "v6A_tolerance_1e-6",
        # *** Provenance ***
        "protocol_id": PROTOCOL_ID,
        "script_sha256": SCRIPT_SHA256,
        "baseline_sha256": BASELINE_SHA256,
    }

# ==========================================
# Main
# ==========================================
if __name__ == "__main__":
    print("=" * 72)
    print("v6A: re-run all 50 adam_lbfgs runs from v5 with tolerance=1e-6")
    print(f"     tolerance_grad={LBFGS_TOL_GRAD}, tolerance_change={LBFGS_TOL_CHANGE}")
    print(f"     v5 baseline used tolerance=1e-12")
    print(f"     protocol_id: {PROTOCOL_ID}")
    print(f"     script_sha256: {SCRIPT_SHA256[:32]}...")
    print("=" * 72)

    if not os.path.exists(INPUT_FILE):
        print(f"[FATAL] {INPUT_FILE} not found. Run v5 first.")
        exit(1)

    # *** PATCH: baseline_sha256 ***
    BASELINE_SHA256 = hashlib.sha256(Path(INPUT_FILE).read_bytes()).hexdigest()
    print(f"     baseline_sha256: {BASELINE_SHA256[:32]}...")

    with open(INPUT_FILE) as f:
        v5 = json.load(f)

    targets = [r for r in v5 if r["optimizer"] == "adam_lbfgs"]

    # ==========================================
    # Patch A: Strict baseline validation
    # ==========================================
    target_keys = [key_of(r) for r in targets]

    if len(targets) != 50:
        raise SystemExit(f"[FATAL] Expected 50 targets, found {len(targets)}")

    if len(set(target_keys)) != 50:
        raise SystemExit("[FATAL] Duplicate baseline run keys detected")

    if sum(r["precision"] == "fp32" for r in targets) != 25:
        raise SystemExit("[FATAL] Expected 25 FP32 targets")

    if sum(r["precision"] == "fp64" for r in targets) != 25:
        raise SystemExit("[FATAL] Expected 25 FP64 targets")

    expected_keys = {
        f"{config}_{precision}_adam_lbfgs_{hard}_{seed}"
        for precision in ("fp32", "fp64")
        for seed in SEEDS
        for config, hard in [
            ("direct", False),
            ("direct", True),
            ("log", False),
            ("multiplied", False),
            ("regular", False)
        ]
    }

    if set(target_keys) != expected_keys:
        missing = expected_keys - set(target_keys)
        unexpected = set(target_keys) - expected_keys
        raise SystemExit(
            f"[FATAL] Baseline matrix mismatch.\n"
            f"Missing: {missing}\nUnexpected: {unexpected}"
        )

    print("[PASS] Exactly 50 unique baseline targets verified.")
    print(f"  FP32: {sum(1 for r in targets if r['precision']=='fp32')}")
    print(f"  FP64: {sum(1 for r in targets if r['precision']=='fp64')}")

    # ==========================================
    # Patch B: Strict resume validation with provenance
    # ==========================================
    results = []
    completed = set()

    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE) as f:
            existing = json.load(f)

        # Provenance check
        for i, r in enumerate(existing):
            if r.get("protocol_id") != PROTOCOL_ID:
                print(f"[FATAL] Record {i} has incompatible protocol_id")
                print(f"        Got:      {r.get('protocol_id')}")
                print(f"        Expected: {PROTOCOL_ID}")
                print(f"        Manual action: rename '{OUTPUT_FILE}' and re-run.")
                exit(1)
            if r.get("script_sha256") != SCRIPT_SHA256:
                print(f"[FATAL] Record {i} has incompatible script_sha256")
                print(f"        Got:      {r.get('script_sha256')}")
                print(f"        Expected: {SCRIPT_SHA256}")
                print(f"        Manual action: rename '{OUTPUT_FILE}' and re-run.")
                exit(1)
            if r.get("baseline_sha256") != BASELINE_SHA256:
                print(f"[FATAL] Record {i} has incompatible baseline_sha256")
                print(f"        Got:      {r.get('baseline_sha256')}")
                print(f"        Expected: {BASELINE_SHA256}")
                print(f"        Manual action: rename '{OUTPUT_FILE}' and re-run.")
                exit(1)

        existing_keys = [key_of(r) for r in existing]
        if len(existing_keys) != len(set(existing_keys)):
            raise SystemExit("[FATAL] Duplicate keys in existing v6A output")
        if not set(existing_keys).issubset(expected_keys):
            raise SystemExit("[FATAL] Unexpected records in existing output")

        results = existing
        completed = set(existing_keys)
        print(f"Resuming: {len(results)} already completed (provenance verified)")

    # ==========================================
    # Main loop
    # ==========================================
    failures = []
    t_total = time.time()

    for i, r in enumerate(targets, 1):
        key = key_of(r)
        if key in completed:
            print(f"[{i}/{len(targets)}] {key} [SKIP]")
            continue

        print(f"[{i}/{len(targets)}] {key}")
        t0 = time.time()
        try:
            res = train_run(r["config"], r["precision"], r["optimizer"],
                            r["seed"], r["use_hard_ic"])
            res["wall_s"] = time.time() - t0

            old_err = r["near_pole_rel_err"]
            new_err = res["near_pole_rel_err"]
            old_val = r["val_residual"]
            new_val = res["val_residual"]
            err_diff = (new_err - old_err) / max(abs(old_err), 1e-30)
            val_diff = (new_val - old_val) / max(abs(old_val), 1e-30)

            print(f"    E_near : v5={old_err:.4e} -> v6A={new_err:.4e} (rel_diff={err_diff:+.2e})")
            print(f"    val_res: v5={old_val:.4e} -> v6A={new_val:.4e} (rel_diff={val_diff:+.2e})")
            print(f"    lbfgs_iters: v5={r.get('lbfgs_iters_run','?')} -> v6A={res['lbfgs_iters_run']}, "
                  f"closure_calls={res['lbfgs_closure_calls']}")
            print(f"    wall_s: {res['wall_s']:.1f}")

            # Save first, then update in-memory
            candidate = results + [res]
            safe_save(candidate, OUTPUT_FILE)
            results = candidate
            completed.add(key)

        except Exception as e:
            failures.append({"key": key, "error": repr(e)})
            print(f"    [ERROR] {key}: {e}")

    # ==========================================
    # Final completeness gate
    # ==========================================
    actual_keys = [key_of(r) for r in results]
    actual_set = set(actual_keys)
    missing = expected_keys - actual_set
    unexpected = actual_set - expected_keys
    duplicates = len(actual_keys) != len(actual_set)

    if failures:
        safe_save(failures, FAILURES_FILE)
        print(f"\n[WARN] {len(failures)} failures saved to {FAILURES_FILE}")

    elapsed = time.time() - t_total

    if missing or unexpected or duplicates or len(results) != 50:
        print("\n" + "=" * 72)
        print("[INCOMPLETE] v6A experiment is NOT complete.")
        print(f"  Completed:  {len(results)}/50")
        print(f"  Missing:    {len(missing)}")
        print(f"  Unexpected: {len(unexpected)}")
        print(f"  Duplicates: {duplicates}")
        print(f"  Time:       {elapsed/60:.1f} min")
        print("=" * 72)
        if missing:
            print("Missing keys:")
            for k in sorted(missing):
                print(f"  - {k}")
        raise SystemExit(2)

    print("\n" + "=" * 72)
    print("[COMPLETE] All 50 v6A runs verified and saved.")
    print(f"  Output: {OUTPUT_FILE}")
    print(f"  Time:   {elapsed/60:.1f} min")
    if failures:
        print(f"  Note: {len(failures)} failures from earlier attempts are recorded in {FAILURES_FILE}.")
        print(f"        They do NOT affect the final 50 unique valid records.")
    print("=" * 72)