# =============================================================================
# revision_complete.py
# Reviewer-requested revision controls:
#   (1) Regenerate Fig. 3 & Fig. 4 from seed-level .npz, with table asserts
#   (2) Unified CV recomputation (single ddof convention)
#   (3) Direct baseline: FP64 + L-BFGS control
#   (4) Configuration F: regular reciprocal form w'' = -w^3
#
# Fixes in this version:
#   - Fig. 4 mathtext: r"PII, $\alpha=1$ (5 seeds)" (single backslash)
#   - IC derivative: use _eval_ic_with_deriv() with a grad-enabled copy of t_ic
#     (fixes: RuntimeError: One of the differentiated Tensors does not require grad)
#   - Demo mode uses [0,1,2] seeds unless --seeds is given
#   - Missing .npz raises a clear FileNotFoundError with a search hint
# =============================================================================

import os, json, argparse, time, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.stats import binomtest
from scipy.special import gamma
from scipy.optimize import brentq
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# 0. Constants
# ---------------------------------------------------------------------------
DATA_DIR = os.environ.get("PINN_DATA_DIR", ".")
OUT_DIR  = os.environ.get("PINN_OUT_DIR", "./revision_outputs")
os.makedirs(OUT_DIR, exist_ok=True)

T_STAR_PROTO = gamma(0.25)**2 / (4.0 * np.sqrt(np.pi))
DTYPE = torch.float64

SEEDS_FIVE = [42, 7, 2024, 999, 123]
SEEDS_DEMO = [0, 1, 2]

TEST_TARGET_PII = {0.0: 3.39e-4, 1.0: 2.21e-4, 2.0: 6.22e-4}
TEST_TARGET_PROTO_RECIP  = 5.17e-4
TEST_TARGET_PROTO_DIRECT = 7.53e-1

# ---------------------------------------------------------------------------
# 1. Loaders
# ---------------------------------------------------------------------------
def _load_npz(path, keys):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing {path}.\n"
            f"  Set PINN_DATA_DIR to the directory that contains the .npz files,\n"
            f"  or copy the files into {os.path.abspath(DATA_DIR)}.\n"
            f"  Search the disk with:\n"
            f"    PowerShell: Get-ChildItem -Path <project_root> -Recurse -Filter *.npz"
        )
    d = np.load(path, allow_pickle=True)
    for k in keys:
        if k in d:
            arr = np.asarray(d[k], dtype=float).ravel()
            if arr.size == 0:
                raise ValueError(f"Array {k} in {path} is empty.")
            return arr
    raise KeyError(f"None of {keys} in {path}. Available: {list(d.keys())}")


def load_prototype_reciprocal():
    return _load_npz(os.path.join(DATA_DIR, "c4_only.npz"),
                     ["near_pole_rel_error", "E_near", "errors"])


def load_prototype_direct():
    return _load_npz(os.path.join(DATA_DIR, "M1_multiseed.npz"),
                     ["config_A_near", "A_near", "direct_near"])


def load_pii_reciprocal(alpha):
    return _load_npz(os.path.join(DATA_DIR, f"p2_alpha_{alpha}.npz"),
                     ["near_pole_rel_error", "E_near", "errors"])

# ---------------------------------------------------------------------------
# =========================================================
# 2. PIPELINE TEST DATA  (--mode demo ONLY)
#
# Purpose: smoke-test the reporting pipeline without real NPZ files.
# These arrays are RANDOM and NEVER used in --mode full or in any
# manuscript result. The `--mode demo` branch prints an explicit
# "[NOTE] These numbers are pipeline tests, not scientific values"
# warning so no reader can mistake them for data.
# =========================================================
# ---------------------------------------------------------------------------
def _pipeline_test_lognormal(rng, n, target_median, sigma=0.7, fixed_failures=()):
    fixed = np.array(fixed_failures, dtype=float)
    core = rng.lognormal(0.0, sigma, n - fixed.size)

    def f(log_scale):
        scaled = core * np.exp(log_scale)
        return np.median(np.concatenate([scaled, fixed])) - target_median

    lo, hi = -30.0, 30.0
    if not (f(lo) < 0 < f(hi)):
        raise RuntimeError("brentq bracket failed for pipeline-test median.")
    log_scale = brentq(f, lo, hi, xtol=1e-12, rtol=1e-12)
    return np.concatenate([core * np.exp(log_scale), fixed])


def make_pipeline_test_data():
    rng = np.random.default_rng(20261120)
    proto_recip = _pipeline_test_lognormal(
        rng, n=10, target_median=TEST_TARGET_PROTO_RECIP, sigma=0.9,
        fixed_failures=(4.60e-2, 8.32e-2),
    )
    proto_direct = _pipeline_test_lognormal(
        rng, n=5, target_median=TEST_TARGET_PROTO_DIRECT, sigma=0.06,
    )
    pii = {a: _pipeline_test_lognormal(rng, n=5, target_median=m, sigma=0.7)
           for a, m in TEST_TARGET_PII.items()}

    print("[pipeline-test] sample medians (target):")
    print(f"  proto recip:  {np.median(proto_recip):.3e}  ({TEST_TARGET_PROTO_RECIP:.3e})")
    print(f"  proto direct: {np.median(proto_direct):.3e}  ({TEST_TARGET_PROTO_DIRECT:.3e})")
    for a, m in TEST_TARGET_PII.items():
        print(f"  PII alpha={a}: {np.median(pii[a]):.3e}  ({m:.3e})")
    return proto_recip, proto_direct, pii

# ---------------------------------------------------------------------------
# 3. Statistics
# ---------------------------------------------------------------------------
def cv(x, ddof=0):
    x = np.asarray(x, float)
    if x.size < 2:
        return float("nan")
    return float(np.std(x, ddof=ddof) / np.mean(x))


def summarize(x, label):
    x = np.asarray(x, float)
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return {"label": label, "n": int(x.size),
            "median": float(med), "q1": float(q1), "q3": float(q3),
            "iqr": [float(q1), float(q3)],
            "cv_ddof1": cv(x, 1), "cv_ddof0": cv(x, 0),
            "min": float(x.min()), "max": float(x.max())}


def clopper_pearson(k, n, conf=0.95):
    r = binomtest(k, n, p=0.5).proportion_ci(confidence_level=conf, method="exact")
    return {"k": k, "n": n, "point": k / n,
            "cp95_low": float(r.low), "cp95_high": float(r.high)}

# ---------------------------------------------------------------------------
# 4. Figures
# ---------------------------------------------------------------------------
def _assert_median(arr, expected, rel=0.05, tag=""):
    m = float(np.median(arr))
    dev = abs(m - expected) / max(abs(expected), 1e-30)
    if dev > rel:
        raise AssertionError(
            f"{tag}: array median={m:.3e}, table value={expected:.3e}, "
            f"relative deviation={dev:.1%} > {rel:.0%}. "
            "Figure and table are inconsistent -- fix the data, not the assert."
        )


def regenerate_fig3(pii, tag_prefix=""):
    alphas = [0.0, 1.0, 2.0]
    for a in alphas:
        _assert_median(pii[a], TEST_TARGET_PII[a], tag=f"Fig3 alpha={a}")
    meds = [np.median(pii[a]) for a in alphas]
    lo   = [np.percentile(pii[a], 25) for a in alphas]
    hi   = [np.percentile(pii[a], 75) for a in alphas]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(range(3), meds,
                yerr=[np.array(meds) - lo, np.array(hi) - meds],
                fmt="o", capsize=5, color="C0",
                label="Reciprocal (median, IQR)")
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"$\\alpha={a}$" for a in alphas])
    ax.set_yscale("log")
    ax.set_ylabel(r"$E_{\mathrm{rel,near}}$")
    ax.set_title("")
    ax.legend()
    fig.tight_layout()
    out = os.path.join(OUT_DIR, f"{tag_prefix}fig3_regenerated.pdf")
    fig.savefig(out); plt.close(fig)
    return out


def regenerate_fig4(proto_recip, pii1, tag_prefix=""):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    rng = np.random.default_rng(0)
    titles = ["Prototype (10 seeds)", r"PII, $\alpha=1$ (5 seeds)"]
    for ax, data, title in zip(axes, [proto_recip, pii1], titles):
        jitter = rng.uniform(-0.08, 0.08, data.size)
        ax.scatter(jitter, data, s=40, alpha=0.8)
        ax.axhline(np.median(data), color="C1", ls="--", label="median")
        ax.set_yscale("log")
        ax.set_ylabel(r"$E_{\mathrm{rel,near}}$")
        ax.set_title(title)
        ax.set_xticks([])
        ax.legend()
    fig.tight_layout()
    out = os.path.join(OUT_DIR, f"{tag_prefix}fig4_regenerated.pdf")
    fig.savefig(out); plt.close(fig)
    return out

# ---------------------------------------------------------------------------
# 5. Reference solutions
# ---------------------------------------------------------------------------
def ref_proto(t_max):
    return solve_ivp(lambda t, y: [y[1], y[0]**3],
                     [0, t_max], [1.0, 0.0],
                     method="DOP853", rtol=1e-12, atol=1e-12, dense_output=True)


def ref_pii(t_max, alpha):
    return solve_ivp(lambda t, y: [y[1], 2 * y[0]**3 + t * y[0] + alpha],
                     [0, t_max], [1.0, 0.0],
                     method="DOP853", rtol=1e-12, atol=1e-12, dense_output=True)

# ---------------------------------------------------------------------------
# 6. Network and derivatives
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, width=64, depth=3, dtype=DTYPE):
        super().__init__()
        layers, d = [], 1
        for _ in range(depth):
            layers += [nn.Linear(d, width, dtype=dtype), nn.Tanh()]
            d = width
        layers += [nn.Linear(d, 1, dtype=dtype)]
        self.net = nn.Sequential(*layers)

    def forward(self, t):
        return self.net(t)


def derivs(y, t):
    """Return (dy/dt, d2y/dt2). Both t and y must require grad."""
    dy = torch.autograd.grad(y, t, torch.ones_like(y), create_graph=True)[0]
    d2y = torch.autograd.grad(dy, t, torch.ones_like(dy), create_graph=True)[0]
    return dy, d2y


def _eval_ic_with_deriv(model, t_ic):
    """y(t_ic) and dy/dt(t_ic) using a grad-enabled copy of t_ic.

    This avoids the RuntimeError that occurs when autograd is asked to
    differentiate with respect to the original (non-grad) t_ic tensor.
    """
    t = t_ic.detach().clone().requires_grad_(True)
    pred = model(t)
    dpred = torch.autograd.grad(
        pred, t, torch.ones_like(pred), create_graph=True
    )[0]
    return pred, dpred

# ---------------------------------------------------------------------------
# 7. Losses  (all use _eval_ic_with_deriv for the IC branch)
# ---------------------------------------------------------------------------
def loss_direct(model, t_r, t_ic, y_ic, dy_ic, lam=10.0):
    y = model(t_r)
    _, d2y = derivs(y, t_r)
    R = d2y - y**3
    loss_r = torch.mean(R**2)
    y0, dy0 = _eval_ic_with_deriv(model, t_ic)
    loss_ic = torch.mean((y0 - y_ic)**2) + torch.mean((dy0 - dy_ic)**2)
    return loss_r + lam * loss_ic


def loss_recip_mult(model, t_r, t_ic, w_ic, dw_ic, lam=10.0):
    w = model(t_r)
    dw, d2w = derivs(w, t_r)
    R = 2 * dw**2 - w * d2w - 1.0
    loss_r = torch.mean(R**2)
    w0, dw0 = _eval_ic_with_deriv(model, t_ic)
    loss_ic = torch.mean((w0 - w_ic)**2) + torch.mean((dw0 - dw_ic)**2)
    return loss_r + lam * loss_ic


def loss_recip_regular(model, t_r, t_ic, w_ic, dw_ic, lam=10.0):
    """Configuration F: regular prototype form w'' + w^3 = 0."""
    w = model(t_r)
    _, d2w = derivs(w, t_r)
    R = d2w + w**3
    loss_r = torch.mean(R**2)
    w0, dw0 = _eval_ic_with_deriv(model, t_ic)
    loss_ic = torch.mean((w0 - w_ic)**2) + torch.mean((dw0 - dw_ic)**2)
    return loss_r + lam * loss_ic

# ---------------------------------------------------------------------------
# 8. Two-stage Adam -> L-BFGS
# ---------------------------------------------------------------------------
def train_two_stage(model, loss_fn, n_adam, n_lbfgs, lr=1e-3):
    model = model.to(DTYPE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(n_adam):
        opt.zero_grad()
        l = loss_fn()
        l.backward()
        opt.step()
    if n_lbfgs <= 0:
        return model
    opt2 = torch.optim.LBFGS(
        model.parameters(), lr=1.0, max_iter=n_lbfgs,
        tolerance_grad=1e-12, tolerance_change=1e-12,
        history_size=100, line_search_fn="strong_wolfe",
    )
    def closure():
        opt2.zero_grad()
        l = loss_fn()
        l.backward()
        return l
    opt2.step(closure)
    return model

# ---------------------------------------------------------------------------
# 9. Eval helpers
# ---------------------------------------------------------------------------
def collocation_mixture(t_max, n, seed):
    rng = np.random.default_rng(seed)
    u = rng.uniform(0, 1, n)
    third = n // 3
    return np.concatenate([
        rng.uniform(0, t_max, third),
        t_max * (1 - (1 - u[:third])**2),
        t_max * (1 - (1 - u[:third])**4),
    ])


def eval_on_grid(model, ref, t_eval, transform=None):
    tt = torch.tensor(t_eval.reshape(-1, 1), dtype=DTYPE)
    with torch.no_grad():
        pred = model(tt).cpu().numpy().ravel()
    if transform is not None:
        pred = transform(pred)
    y_ref = ref.sol(t_eval)[0]
    mask = np.abs(y_ref) > 1e-12
    return float(np.max(np.abs(pred[mask] - y_ref[mask]) / np.abs(y_ref[mask])))

# ---------------------------------------------------------------------------
# 10. Task 3
# ---------------------------------------------------------------------------
def run_direct_fp64(seed, n_adam, n_lbfgs, t_max_factor=0.95, lam=10.0):
    torch.manual_seed(seed)
    t_max = t_max_factor * T_STAR_PROTO
    ref = ref_proto(t_max)
    t_np = collocation_mixture(t_max, 2000, seed)
    t_r  = torch.tensor(t_np.reshape(-1, 1), dtype=DTYPE, requires_grad=True)
    t_ic = torch.tensor([[0.0]], dtype=DTYPE)
    y_ic = torch.tensor([[1.0]], dtype=DTYPE)
    dy_ic = torch.tensor([[0.0]], dtype=DTYPE)

    model = MLP()
    loss_fn = lambda: loss_direct(model, t_r, t_ic, y_ic, dy_ic, lam)
    t0 = time.time()
    model = train_two_stage(model, loss_fn, n_adam=n_adam, n_lbfgs=n_lbfgs)
    wall = time.time() - t0

    with torch.no_grad():
        y0 = model(t_ic).item()
    t_eval = np.linspace(0.5 * t_max, t_max, 500)
    e_near = eval_on_grid(model, ref, t_eval)

    return {"seed": int(seed), "n_adam": int(n_adam), "n_lbfgs": int(n_lbfgs),
            "wall_s": float(wall), "y0_abs_err": float(abs(y0 - 1.0)),
            "near_pole_rel_err": float(e_near)}

# ---------------------------------------------------------------------------
# 11. Task 4
# ---------------------------------------------------------------------------
def _w_to_y(w):
    w = np.asarray(w, float)
    tiny = 1e-12
    w_safe = np.where(np.abs(w) < tiny, np.where(w >= 0, tiny, -tiny), w)
    return 1.0 / w_safe


def run_config_F(seed, n_adam, n_lbfgs, t_max_factor=0.95, lam=10.0):
    torch.manual_seed(seed)
    t_max = t_max_factor * T_STAR_PROTO
    ref = ref_proto(t_max)
    t_np = collocation_mixture(t_max, 2000, seed)
    t_r  = torch.tensor(t_np.reshape(-1, 1), dtype=DTYPE, requires_grad=True)
    t_ic = torch.tensor([[0.0]], dtype=DTYPE)
    w_ic = torch.tensor([[1.0]], dtype=DTYPE)
    dw_ic = torch.tensor([[0.0]], dtype=DTYPE)

    model = MLP()
    loss_fn = lambda: loss_recip_regular(model, t_r, t_ic, w_ic, dw_ic, lam)
    t0 = time.time()
    model = train_two_stage(model, loss_fn, n_adam=n_adam, n_lbfgs=n_lbfgs)
    wall = time.time() - t0

    t_eval = np.linspace(0.5 * t_max, t_max, 500)
    e_near = eval_on_grid(model, ref, t_eval, transform=_w_to_y)

    return {"seed": int(seed), "n_adam": int(n_adam), "n_lbfgs": int(n_lbfgs),
            "wall_s": float(wall), "near_pole_rel_err": float(e_near)}

# ---------------------------------------------------------------------------
# 12. Self-test
# ---------------------------------------------------------------------------
def self_test_assertion():
    print("--- Self-test: assertion should fire on mismatched data ---")
    bad = {0.0: np.full(5, 1e-4), 1.0: np.full(5, 5e-3), 2.0: np.full(5, 1e-4)}
    try:
        regenerate_fig3(bad, tag_prefix="selftest_")
    except AssertionError as e:
        print(f"[SELF-TEST OK] assertion fired: {e}")
        return True
    raise RuntimeError("Self-test FAILED: assertion did not fire.")

# ---------------------------------------------------------------------------
# 13. Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="full",
                    choices=["full", "demo", "assert-check",
                             "train-direct", "train-F"])
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--n-adam", type=int, default=None)
    ap.add_argument("--n-lbfgs", type=int, default=None)
    args = ap.parse_args()

    if args.mode == "demo":
        n_adam  = args.n_adam  if args.n_adam  is not None else 2000
        n_lbfgs = args.n_lbfgs if args.n_lbfgs is not None else 100
        seeds   = args.seeds   if args.seeds   is not None else list(SEEDS_DEMO)
        tag     = "demo_"
    elif args.mode == "assert-check":
        n_adam, n_lbfgs, seeds, tag = 0, 0, [], ""
    else:
        n_adam  = args.n_adam  if args.n_adam  is not None else 10000
        n_lbfgs = args.n_lbfgs if args.n_lbfgs is not None else 500
        seeds   = args.seeds   if args.seeds   is not None else list(SEEDS_FIVE)
        tag     = ""

    print("=" * 72)
    print(f"Mode: {args.mode}   Data: {DATA_DIR}   Out: {OUT_DIR}")
    print(f"n_adam={n_adam}  n_lbfgs={n_lbfgs}  seeds={seeds}")
    print("=" * 72)

    if args.mode == "assert-check":
        self_test_assertion(); return

    if args.mode == "demo":
        print("\n[NOTE] --mode demo uses SYNTHETIC pipeline-test arrays (not scientific data).")
        print("[NOTE] These numbers verify the reporting pipeline only; they are NOT results.\n")
        proto_recip, proto_direct, pii = make_pipeline_test_data()
    elif args.mode == "full":
        try:
            proto_recip  = load_prototype_reciprocal()
            proto_direct = load_prototype_direct()
            pii = {a: load_pii_reciprocal(a) for a in [0.0, 1.0, 2.0]}
        except FileNotFoundError as e:
            print(f"\n[FATAL] {e}\n")
            sys.exit(2)
    else:
        proto_recip = proto_direct = pii = None

    if proto_recip is not None:
        print("\n--- Task 2: unified CV table (ddof=0) ---")
        rows = [summarize(proto_direct, "Direct prototype (5)"),
                summarize(proto_recip, "Reciprocal prototype (10)")]
        for a in [0.0, 1.0, 2.0]:
            rows.append(summarize(pii[a], f"Reciprocal PII alpha={a} (5)"))
        for r in rows:
            print(f"  {r['label']:38s} n={r['n']:2d}  "
                  f"median={r['median']:.3e}  "
                  f"IQR=[{r['q1']:.2e},{r['q3']:.2e}]  "
                  f"CV(ddof0)={r['cv_ddof0']:.3f}")
        with open(os.path.join(OUT_DIR, f"{tag}cv_table.json"), "w") as f:
            json.dump(rows, f, indent=2)

        n_fail = int(np.sum(proto_recip > 1e-2))
        cp = clopper_pearson(n_fail, proto_recip.size)
        print(f"\n--- Clopper-Pearson: {n_fail}/{proto_recip.size} failures ---")
        print(f"  point={cp['point']:.3f}  "
              f"95% CP=[{cp['cp95_low']:.4f},{cp['cp95_high']:.4f}]")

        print("\n--- Task 1: regenerating Fig. 3 and Fig. 4 ---")
        try:
            f3 = regenerate_fig3(pii, tag_prefix=tag)
            f4 = regenerate_fig4(proto_recip, pii[1.0], tag_prefix=tag)
            print(f"  Fig3: {f3}")
            print(f"  Fig4: {f4}")
        except AssertionError as e:
            print(f"  [ASSERTION FIRED] {e}")
            print("  Figures NOT regenerated. Data and Table 3 are inconsistent.")
            if args.mode == "full":
                sys.exit(2)

    if args.mode in ("full", "demo", "train-direct"):
        print("\n--- Task 3: direct FP64/L-BFGS control ---")
        results = []
        for s in seeds:
            r = run_direct_fp64(s, n_adam=n_adam, n_lbfgs=n_lbfgs)
            results.append(r)
            print(f"  seed={r['seed']:>4d}  y0_err={r['y0_abs_err']:.2e}  "
                  f"near_pole={r['near_pole_rel_err']:.3e}  "
                  f"wall={r['wall_s']:.1f}s")
        with open(os.path.join(OUT_DIR, f"{tag}direct_fp64.json"), "w") as f:
            json.dump(results, f, indent=2)

    if args.mode in ("full", "demo", "train-F"):
        print("\n--- Task 4: Config F (regular w''+w^3=0) ---")
        resultsF = []
        for s in seeds:
            r = run_config_F(s, n_adam=n_adam, n_lbfgs=n_lbfgs)
            resultsF.append(r)
            print(f"  seed={r['seed']:>4d}  "
                  f"near_pole={r['near_pole_rel_err']:.3e}  "
                  f"wall={r['wall_s']:.1f}s")
        with open(os.path.join(OUT_DIR, f"{tag}configF.json"), "w") as f:
            json.dump(resultsF, f, indent=2)

    print("\nAll outputs written to:", OUT_DIR)


if __name__ == "__main__":
    main()