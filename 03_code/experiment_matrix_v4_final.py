import torch
import torch.nn as nn
import numpy as np
from scipy.integrate import solve_ivp
import json
import time
import os
import tempfile

# ==========================================
# 0. تنظیمات سراسری (LOCK Parameters)
# ==========================================
device = torch.device("cpu") 
seeds = [42, 7, 123, 2024, 999]
T_MAX_RATIO = 0.95
LAMBDA_IC = 10.0
N_TRAIN = 1000
N_VAL = 300
OUTPUT_FILE = "matrix_results_v4.json"

# ==========================================
# 1. توابع مدیریت فایل (Checkpointing)
# ==========================================
def safe_save(data, filename):
    temp_fd, temp_path = tempfile.mkstemp(dir=".", text=True)
    try:
        with os.fdopen(temp_fd, 'w') as f:
            json.dump(data, f, indent=2)
        os.replace(temp_path, filename)
    except Exception as e:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise e

def load_existing_results(filename):
    if not os.path.exists(filename):
        return [], set()
    try:
        with open(filename, 'r') as f:
            results = json.load(f)
        completed_keys = set()
        for r in results:
            key = f"{r['config']}_{r['precision']}_{r['optimizer']}_{r['use_hard_ic']}_{r['seed']}"
            completed_keys.add(key)
        return results, completed_keys
    except Exception as e:
        print(f"[WARN] Could not read existing results: {e}. Starting fresh.")
        return [], set()

# ==========================================
# 2. مرجع دقیق (DOP853)
# ==========================================
def get_reference_solution():
    def ode(t, y): return [y[1], y[0]**3]
    def event(t, y): return y[0] - 1e6
    event.terminal = True
    event.direction = 1
    sol = solve_ivp(ode, [0, 2.0], [1.0, 0.0], method='DOP853', events=event, rtol=1e-12, atol=1e-12)
    t_star = sol.t_events[0][0]
    T_max = T_MAX_RATIO * t_star
    
    t_eval = np.linspace(0, T_max, 2001)
    sol_eval = solve_ivp(ode, [0, T_max], [1.0, 0.0], method='DOP853', t_eval=t_eval, rtol=1e-12, atol=1e-12)
    return t_star, T_max, t_eval, sol_eval.y[0]

T_STAR, T_MAX, t_ref, y_ref = get_reference_solution()

# ==========================================
# 3. تولید نقاط (Collocation Mixture)
# ==========================================
def build_colloc(T_max, N, seed, dtype):
    np.random.seed(seed)
    u = np.random.uniform(0, 1, N)
    idx = np.arange(N)
    t = np.zeros(N)
    t[idx % 3 == 0] = T_max * u[idx % 3 == 0]
    t[idx % 3 == 1] = T_max * (1 - (1 - u[idx % 3 == 1])**2)
    t[idx % 3 == 2] = T_max * (1 - (1 - u[idx % 3 == 2])**4)
    return torch.tensor(t, dtype=dtype, device=device).view(-1, 1).requires_grad_(True)

# ==========================================
# 4. شبکه و شرط اولیه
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
# 5. محاسبه Residual و IC
# ==========================================
def compute_residuals(model, t_col, config):
    out = model(t_col)
    out_t = torch.autograd.grad(out, t_col, grad_outputs=torch.ones_like(out), create_graph=True)[0]
    out_tt = torch.autograd.grad(out_t, t_col, grad_outputs=torch.ones_like(out_t), create_graph=True)[0]
    
    if config == "direct":
        res = out_tt - out**3
    elif config == "regular":
        res = out_tt + out**3
    elif config == "multiplied":
        res = 2*(out_t)**2 - out*out_tt - 1.0
    elif config == "log":
        res = out_tt + (out_t)**2 - torch.exp(2*out)
    return res

def get_ic_loss(model, config, dtype):
    t0 = torch.zeros(1, 1, dtype=dtype, device=device, requires_grad=True)
    out0 = model(t0)
    out0_t = torch.autograd.grad(out0, t0, grad_outputs=torch.ones_like(out0), create_graph=True)[0]
    
    if config in ["direct", "regular", "multiplied"]:
        return (out0 - 1.0)**2 + (out0_t - 0.0)**2
    elif config == "log":
        return (out0 - 0.0)**2 + (out0_t - 0.0)**2 

# ==========================================
# 6. حلقه آموزش (اصلاح نهایی)
# ==========================================
def train_run(config, precision, optimizer_type, seed, use_hard_ic=False, epochs_adam=30000):
    torch.manual_seed(seed)
    dtype = torch.float64 if precision == "fp64" else torch.float32
    
    t_train = build_colloc(T_MAX, N_TRAIN, seed, dtype)
    t_val = build_colloc(T_MAX, N_VAL, seed + 1000, dtype)
    
    model = PINN(use_hard_ic=use_hard_ic).to(device).to(dtype)
    
    def get_loss(t, is_val=False):
        res = compute_residuals(model, t, config)
        mse_res = torch.mean(res**2)
        if is_val:
            return mse_res
        
        # اصلاح ۱: گارد Hard-IC برای جلوگیری از آلودگی ابلیشن
        if use_hard_ic:
            return mse_res
            
        ic_loss = get_ic_loss(model, config, dtype)
        return mse_res + LAMBDA_IC * ic_loss

    actual_epochs = 10000 if optimizer_type == "adam_lbfgs" else epochs_adam
    opt_adam = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    best_val_res = float('inf')
    best_model_state = None
    best_ep = 0
    
    for epoch in range(actual_epochs):
        opt_adam.zero_grad()
        loss = get_loss(t_train)
        loss.backward()
        opt_adam.step()
        
        if epoch % 1000 == 0 or epoch == actual_epochs - 1:
            val_res = get_loss(t_val, is_val=True)
            if val_res.item() < best_val_res:
                best_val_res = val_res.item()
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_ep = epoch
                    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        model = model.to(dtype)

    lbfgs_iters = 0
    if optimizer_type == "adam_lbfgs":
        opt_lbfgs = torch.optim.LBFGS(model.parameters(), lr=0.1, max_iter=500, 
                                      tolerance_grad=1e-12, tolerance_change=1e-12, 
                                      history_size=100, line_search_fn="strong_wolfe")
        def closure():
            opt_lbfgs.zero_grad()
            loss = get_loss(t_train)
            loss.backward()
            return loss
        opt_lbfgs.step(closure)
        
        # اصلاح ۲: استخراج ایمن تعداد تکرارهای L-BFGS
        if hasattr(opt_lbfgs, 'state') and len(opt_lbfgs.state) > 0:
            first_state = next(iter(opt_lbfgs.state.values()))
            lbfgs_iters = first_state.get('n_iter', 0)
        else:
            lbfgs_iters = -1 # نامشخص

    t_test = torch.tensor(t_ref, dtype=dtype, device=device).view(-1, 1)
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
            theta_pred = out_test.cpu().numpy().flatten()
            y_pred = np.exp(theta_pred)
            frac_bad, min_w = 0.0, 0.0
            
    rel_error = np.abs(y_pred - y_ref) / np.abs(y_ref)
    near_mask = t_ref >= 0.5 * T_STAR
    far_mask = t_ref < 0.5 * T_STAR
    
    e_near = np.max(rel_error[near_mask])
    e_far = np.max(rel_error[far_mask])
    y0_abs_err = np.abs(y_pred[0] - 1.0)
        
    return {
        "config": config, "precision": precision, "optimizer": optimizer_type, 
        "seed": seed, "use_hard_ic": use_hard_ic,
        "near_pole_rel_err": float(e_near), "far_rel_err": float(e_far),
        "y0_abs_err": float(y0_abs_err), "val_residual": float(best_val_res),
        "best_ep": int(best_ep), "lbfgs_iters_run": int(lbfgs_iters),
        "frac_w_nonpositive": frac_bad, "min_w": min_w,
        "tau_star": float(T_STAR), "wall_s": 0.0
    }

# ==========================================
# 7. اجرای اصلی با قابلیت Resume
# ==========================================
if __name__ == "__main__":
    print("=== LOADING EXISTING RESULTS ===")
    results, completed_keys = load_existing_results(OUTPUT_FILE)
    print(f"Found {len(completed_keys)} completed runs. Resuming...")

    if len(completed_keys) == 0:
        print("\n=== RUNNING QUICK SANITY CHECK ===")
        try:
            test_res = train_run("direct", "fp32", "adam", seed=42, epochs_adam=100)
            print(f"[PASS] Direct/FP32/Adam (100 epochs) -> E_near: {test_res['near_pole_rel_err']:.4e}")
        except Exception as e:
            print(f"[FAIL] Sanity check failed: {e}")
            exit(1)
    
    print("\n=== STARTING/RESUMING FULL SWEEP ===")
    configs = ["direct", "regular", "multiplied", "log"]
    precisions = ["fp32", "fp64"]
    optimizers = ["adam", "adam_lbfgs"]
    
    total_runs = 0
    for config in configs:
        for prec in precisions:
            for opt in optimizers:
                hard_ic_options = [False, True] if config == "direct" else [False]
                for use_hard in hard_ic_options:
                    for seed in seeds:
                        total_runs += 1
                        key = f"{config}_{prec}_{opt}_{use_hard}_{seed}"
                        
                        if key in completed_keys:
                            print(f"[SKIP] {key} (Already completed)")
                            continue
                            
                        print(f"[{len(results)+1}/{total_runs}] Running: {config:10s} | {prec} | {opt:10s} | HardIC={use_hard} | Seed {seed}...")
                        t0 = time.time()
                        try:
                            res = train_run(config, prec, opt, seed, use_hard_ic=use_hard)
                            res["wall_s"] = time.time() - t0
                            
                            results.append(res)
                            completed_keys.add(key)
                            safe_save(results, OUTPUT_FILE)
                            
                        except Exception as e:
                            print(f"  [ERROR] Seed {seed}: {e}")
                            
    print(f"\nAll Done! Total runs: {len(results)}. Results saved to {OUTPUT_FILE}")