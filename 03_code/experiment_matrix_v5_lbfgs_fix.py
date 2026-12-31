"""
experiment_matrix_v5_lbfgs_fix.py

Purpose: Re-run only the 50 adam_lbfgs runs from v4 with the corrected
post-LBFGS residual recording. The 50 adam-only runs are preserved from v4.

Bug fixed:
  In v4, `val_residual` was recorded during the Adam phase (before L-BFGS),
  while `near_pole_rel_err` was computed after L-BFGS. This meant the two
  metrics referred to DIFFERENT models for adam_lbfgs runs.
  
  In v5, `val_residual` is recomputed AFTER L-BFGS completes, so both
  metrics refer to the SAME final model.

Resume-safe:
  If interrupted, re-run to continue from the last completed run.

Usage:
  python experiment_matrix_v5_lbfgs_fix.py

Inputs:  matrix_results_v4.json  (100 runs: 50 adam + 50 adam_lbfgs)
Outputs: matrix_results_v5.json  (100 runs: 50 adam from v4 + 50 adam_lbfgs re-run)

Author: Maryam Jalili (2026)
"""

import json
import time
import math
import os
import tempfile

import numpy as np
import torch
import torch.nn as nn
from scipy.integrate import solve_ivp

# ==============================================================================
# Configuration (LOCK parameters from v4)
# ==============================================================================
DEVICE = torch.device("cpu")
SEEDS = [42, 7, 123, 2024, 999]
T_MAX_RATIO = 0.95
LAMBDA_IC = 10.0
N_TRAIN = 1000
N_VAL = 300
EPOCHS_ADAM_LBFGS = 10000  # Fixed protocol for adam_lbfgs runs

INPUT_FILE = "matrix_results_v4.json"
OUTPUT_FILE = "matrix_results_v5.json"

# ==============================================================================
# Reference solution (DOP853, event-based t*)
# ==============================================================================
def get_reference_solution():
    """
    T_STAR here is the numerical value from DOP853 event detection at y=10^6.
    The analytical value is t* = Γ(1/4)²/(4√π) ≈ 1.8540746773013719.
    Difference is ~1.4e-6, which is within the tolerance noted in §2.1 of
    the manuscript. We use the numerical value for consistency with the
    reference solution used throughout the paper.
    """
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

# ==============================================================================
# Collocation mixture
# ==============================================================================
def build_colloc(T_max, N, seed, dtype):
    """Mixture: 1/3 uniform, 1/3 quadratic, 1/3 quartic clustering."""
    np.random.seed(seed)
    u = np.random.uniform(0, 1, N)
    idx = np.arange(N)
    t = np.zeros(N)
    t[idx % 3 == 0] = T_max * u[idx % 3 == 0]
    t[idx % 3 == 1] = T_max * (1 - (1 - u[idx % 3 == 1])**2)
    t[idx % 3 == 2] = T_max * (1 - (1 - u[idx % 3 == 2])**4)
    return torch.tensor(t, dtype=dtype, device=DEVICE).view(-1, 1).requires_grad_(True)

# ==============================================================================
# Network
# ==============================================================================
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

# ==============================================================================
# Residuals
# ==============================================================================
def compute_residuals(model, t_col, config):
    out = model(t_col)
    out_t = torch.autograd.grad(out, t_col, grad_outputs=torch.ones_like(out),
                                create_graph=True)[0]
    out_tt = torch.autograd.grad(out_t, t_col, grad_outputs=torch.ones_like(out_t),
                                 create_graph=True)[0]
    if config == "direct":
        return out_tt - out**3
    elif config == "regular":
        return out_tt + out**3
    elif config == "multiplied":
        return 2*(out_t)**2 - out*out_tt - 1.0
    elif config == "log":
        return out_tt + (out_t)**2 - torch.exp(2*out)
    raise ValueError(f"Unknown config: {config}")

def get_ic_loss(model, config, dtype):
    t0 = torch.zeros(1, 1, dtype=dtype, device=DEVICE, requires_grad=True)
    out0 = model(t0)
    out0_t = torch.autograd.grad(out0, t0, grad_outputs=torch.ones_like(out0),
                                 create_graph=True)[0]
    if config in ["direct", "regular", "multiplied"]:
        return (out0 - 1.0)**2 + (out0_t - 0.0)**2
    elif config == "log":
        return (out0 - 0.0)**2 + (out0_t - 0.0)**2
    raise ValueError(f"Unknown config: {config}")

# ==============================================================================
# I/O utilities
# ==============================================================================
def safe_save(data, filename):
    """Atomic write: prevents corruption on power loss."""
    temp_fd, temp_path = tempfile.mkstemp(dir=".", text=True)
    try:
        with os.fdopen(temp_fd, 'w') as f:
            json.dump(data, f, indent=2)
        os.replace(temp_path, filename)
    except Exception:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise

def load_json(filename):
    if not os.path.exists(filename):
        return None
    with open(filename, 'r') as f:
        return json.load(f)

def key_of(rec):
    """Unique key for a run record."""
    return f"{rec['config']}_{rec['precision']}_{rec['optimizer']}_{rec['use_hard_ic']}_{rec['seed']}"

# ==============================================================================
# Training (FIXED: val_residual recorded post-LBFGS)
# ==============================================================================
def train_run(config, precision, optimizer_type, seed, use_hard_ic=False,
              epochs_adam=EPOCHS_ADAM_LBFGS):
    """
    Train a single PINN configuration.

    For adam_lbfgs: runs epochs_adam of Adam, then 500 L-BFGS iterations.
    val_residual is recorded AFTER all optimization (post-LBFGS for adam_lbfgs,
    post-Adam for adam-only). The pre-LBFGS Adam validation is also stored as
    val_residual_adam for reference.
    """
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

    # Restore best Adam checkpoint
    model.load_state_dict(best_model_state)
    model = model.to(dtype)

    # ---- L-BFGS phase (only for adam_lbfgs) ----
    lbfgs_iters = 0
    val_residual_post = best_val_res_adam  # default for adam-only

    if optimizer_type == "adam_lbfgs":
        opt_lbfgs = torch.optim.LBFGS(
            model.parameters(), lr=0.1, max_iter=500,
            tolerance_grad=1e-12, tolerance_change=1e-12,
            history_size=100, line_search_fn="strong_wolfe"
        )
        def closure():
            opt_lbfgs.zero_grad()
            loss = get_loss(t_train)
            loss.backward()
            return loss
        opt_lbfgs.step(closure)

        if hasattr(opt_lbfgs, 'state') and len(opt_lbfgs.state) > 0:
            first_state = next(iter(opt_lbfgs.state.values()))
            lbfgs_iters = first_state.get('n_iter', 0)

        # *** FIX: recompute val_residual POST-LBFGS ***
        # This ensures val_residual and near_pole_rel_err refer to the same model.
        val_res_post_tensor = get_loss(t_val, is_val=True)
        val_residual_post = val_res_post_tensor.item()

    # ---- Final evaluation ----
    t_test = torch.tensor(t_ref, dtype=dtype, device=DEVICE).view(-1, 1)
    with torch.no_grad():
        out_test = model(t_test)
        if config == "direct":
            y_pred = out_test.cpu().numpy().flatten()
            frac_bad, min_w = 0.0, 0.0
        elif config in ["regular", "multiplied"]:
            w_pred = out_test.cpu().numpy().flatten()
            frac_bad = float(np.mean(w_pred <= 0))
            min_w = float(np.min(w_pred))
            w_pred = np.where(w_pred <= 1e-8, 1e-8, w_pred)
            y_pred = 1.0 / w_pred
        elif config == "log":
            y_pred = np.exp(out_test.cpu().numpy().flatten())
            frac_bad, min_w = 0.0, 0.0
        else:
            raise ValueError(f"Unknown config: {config}")

    rel_error = np.abs(y_pred - y_ref) / np.abs(y_ref)
    near_mask = t_ref >= 0.5 * T_STAR
    far_mask = t_ref < 0.5 * T_STAR

    return {
        "config": config,
        "precision": precision,
        "optimizer": optimizer_type,
        "seed": seed,
        "use_hard_ic": use_hard_ic,
        "near_pole_rel_err": float(np.max(rel_error[near_mask])),
        "far_rel_err": float(np.max(rel_error[far_mask])),
        "y0_abs_err": float(np.abs(y_pred[0] - 1.0)),
        # FIXED: val_residual is now post-final-optimizer
        "val_residual": float(val_residual_post),
        # Reference: pre-LBFGS Adam validation (for transparency)
        "val_residual_adam": float(best_val_res_adam),
        "best_ep": int(best_ep),
        "lbfgs_iters_run": int(lbfgs_iters),
        "frac_w_nonpositive": frac_bad,
        "min_w": min_w,
        "tau_star": float(T_STAR),
        "wall_s": 0.0,
        "version": "v5_lbfgs_fix",
    }

# ==============================================================================
# Main: resume-aware re-run of adam_lbfgs runs
# ==============================================================================
def main():
    print("=" * 72)
    print("v5 L-BFGS fix: re-run only adam_lbfgs runs (50 total)")
    print("=" * 72)

    # Load v4
    v4 = load_json(INPUT_FILE)
    if v4 is None:
        print(f"[FATAL] Cannot find {INPUT_FILE}. Run v4 first.")
        return
    print(f"Loaded v4: {len(v4)} runs")

    adam_only = [r for r in v4 if r["optimizer"] == "adam"]
    adam_lbfgs_v4 = [r for r in v4 if r["optimizer"] == "adam_lbfgs"]
    print(f"  adam-only:      {len(adam_only)}")
    print(f"  adam_lbfgs:     {len(adam_lbfgs_v4)} (will be re-run)")

    # Load or initialize v5
    v5 = load_json(OUTPUT_FILE) or []
    v5_keys = {key_of(r) for r in v5}
    print(f"Loaded v5: {len(v5)} runs (resume state)")

    # Ensure all adam-only runs are in v5
    added_adam = 0
    for r in adam_only:
        k = key_of(r)
        if k not in v5_keys:
            r_copy = dict(r)
            if "val_residual_adam" not in r_copy:
                r_copy["val_residual_adam"] = r_copy["val_residual"]
            v5.append(r_copy)
            v5_keys.add(k)
            added_adam += 1
    if added_adam > 0:
        print(f"Added {added_adam} adam-only runs from v4 to v5")
        safe_save(v5, OUTPUT_FILE)

    # Determine missing adam_lbfgs runs
    missing = [r for r in adam_lbfgs_v4 if key_of(r) not in v5_keys]
    print(f"\nMissing adam_lbfgs runs: {len(missing)}")
    if not missing:
        print("All runs complete. Nothing to do.")
        return

    # Re-run one by one
    print(f"\nStarting re-run of {len(missing)} runs...\n")
    t_total_start = time.time()

    for i, r in enumerate(missing, 1):
        key = key_of(r)
        print(f"[{i}/{len(missing)}] {key}")
        t0 = time.time()
        try:
            new_res = train_run(
                config=r["config"],
                precision=r["precision"],
                optimizer_type=r["optimizer"],
                seed=r["seed"],
                use_hard_ic=r["use_hard_ic"],
            )
            new_res["wall_s"] = time.time() - t0

            # Sanity check: near_pole_rel_err should match v4
            old_err = r["near_pole_rel_err"]
            new_err = new_res["near_pole_rel_err"]
            rel_diff = abs(new_err - old_err) / max(abs(old_err), 1e-30)
            marker = "✓" if rel_diff < 1e-3 else "⚠"
            print(f"    {marker} near_pole: v4={old_err:.4e}, v5={new_err:.4e} (rel_diff={rel_diff:.2e})")
            print(f"    val_residual: v4(pre-LBFGS)={r['val_residual']:.4e} → v5(post-LBFGS)={new_res['val_residual']:.4e}")
            print(f"    wall_s: {new_res['wall_s']:.1f}")

            v5.append(new_res)
            v5_keys.add(key)
            safe_save(v5, OUTPUT_FILE)

        except Exception as e:
            print(f"    [ERROR] {e}")

    elapsed = time.time() - t_total_start
    print(f"\n{'=' * 72}")
    print(f"Done. v5 now has {len(v5)} runs. Total time: {elapsed/60:.1f} min")
    print(f"Saved to {OUTPUT_FILE}")
    print(f"{'=' * 72}")

    # Summary: Residual-Error Gap check
    print("\n=== SUMMARY: Residual-Error Gap Check (Regular, FP64+LBFGS) ===")
    regular_v5 = [r for r in v5
                  if r["config"] == "regular" and r["precision"] == "fp64"
                  and r["optimizer"] == "adam_lbfgs"]
    if regular_v5:
        print(f"Regular FP64+LBFGS runs ({len(regular_v5)}):")
        for r in sorted(regular_v5, key=lambda x: x["seed"]):
            print(f"  seed={r['seed']:4d} | val_res={r['val_residual']:.4e} | err={r['near_pole_rel_err']:.4e}")


if __name__ == "__main__":
    main()