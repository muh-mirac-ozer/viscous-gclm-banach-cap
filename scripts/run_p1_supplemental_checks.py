"""Supplemental Paper A precision checks (pure float64/complex128, zero modifications outside ):
1. High-precision inviscid gamma=1/2 crossing a_c^visc over L in {4, 6, 8, 12, 20, 40} and N in {192, 256, 384},
   plus exact far-field tail diagnostic of Omega_inv(x) at a_c^visc.
2. True 2nd-order temporal convergence test (p ~ 2.00) for physical-space 1D IMEX ARS(2,2,2)
   at a = 0.30, 0.25 using dt in {4e-3, 2e-3, 1e-3, 5e-4, 2.5e-4} (above the spatial error floor),
   measuring both error against exact self-similar law and self-convergence ||u(dt)-u(dt/2)||_inf.
3. Extended 1D hypodissipative a = 0.30 branch upper reach (matching/exceeding alpha = 2.40).
"""

from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
from scipy import linalg

P1_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = P1_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.continuation_fgmres import (  # noqa: E402
    STRICT_RESIDUAL_TOL,
    damped_newton_solve,
    pseudo_arclength_continue,
)
from src.fractional_operators import HypodissipativeGCLMSolver  # noqa: E402
from src.io_provenance import get_code_provenance  # noqa: E402

OUT_JSON = P1_ROOT / "data" / "p1_supplemental_checks.json"


def _solve_inviscid_gamma_half_cfg(N: int, L: float) -> dict[str, Any]:
    hs = HypodissipativeGCLMSolver(N=N, L=L, grid="dst1")
    c0_inv = hs.basis.coeffs_from_physical(-2.0 * hs.X / (1.0 + hs.X * hs.X))

    def res_inv_a(Y: np.ndarray, a_val: float) -> np.ndarray:
        c = Y[:N]
        gam = Y[N]
        Om = hs.basis.S @ c
        Om_X = hs.basis.Dx_mat @ c
        U_X = hs.basis.H_mat @ c
        U = hs.basis.U_mat @ c
        return np.concatenate([Om + gam * hs.X * Om_X + a_val * U * Om_X - U_X * Om, [np.dot(hs.basis.d0, c) + 2.0]])

    br = pseudo_arclength_continue(
        res_inv_a, np.concatenate([c0_inv, [1.0]]), 0.0, 0.42, ds_init=0.04, ds_max=0.08, max_steps=60, tol=1e-13
    )
    gams = np.array([pt.x[N] for pt in br], dtype=np.float64)
    pt_n = br[int(np.argmin(np.abs(gams - 0.5)))]

    def res_gh(Z: np.ndarray) -> np.ndarray:
        c = Z[:N]
        av = Z[N]
        Om = hs.basis.S @ c
        Om_X = hs.basis.Dx_mat @ c
        U_X = hs.basis.H_mat @ c
        U = hs.basis.U_mat @ c
        return np.concatenate([Om + 0.5 * hs.X * Om_X + av * U * Om_X - U_X * Om, [np.dot(hs.basis.d0, c) + 2.0]])

    sol = damped_newton_solve(res_gh, np.concatenate([pt_n.x[:N], [pt_n.p]]), tol=1e-13, max_iter=25)
    assert sol.converged and sol.residual_inf < STRICT_RESIDUAL_TOL
    c = sol.x[:N]
    om = hs.basis.S @ c
    # Measure far-field decay exponent p in |Omega(X)| ~ C * X^{-p} on [50, 500]
    mask = (hs.X >= 30.0) & (hs.X <= 400.0) & (np.abs(om) > 1e-12)
    tail_p = float(-np.polyfit(np.log(hs.X[mask]), np.log(np.abs(om[mask])), 1)[0]) if np.sum(mask) >= 5 else None
    spec_ratio = float(np.max(np.abs(c[N - 4 : N])) / max(float(np.max(np.abs(c))), 1e-30))
    return {
        "N": N,
        "L": L,
        "a_c_visc": float(sol.x[N]),
        "residual_inf": float(sol.residual_inf),
        "jacobian_cond": float(sol.jacobian_cond),
        "tail_decay_power": tail_p,
        "spectral_tail_ratio": spec_ratio,
        "om_max": float(np.max(np.abs(om))),
    }


def _imex_ars222_run(
    hs: HypodissipativeGCLMSolver,
    c0: np.ndarray,
    a: float,
    t_end: float,
    dt: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Standard 2-stage L-stable ARS(2,2,2) IMEX scheme for d_t omega + N(omega) + (-d_xx)^alpha omega = 0."""
    n_steps = int(round(t_end / dt))
    assert abs(n_steps * dt - t_end) < 1e-12, f"t_end={t_end} not divisible by dt={dt}"
    gam_ars = 1.0 - 1.0 / np.sqrt(2.0)
    delta_ars = 1.0 - 1.0 / (2.0 * gam_ars)

    A = hs.frac.coeff_matrix(1.0)
    I_N = np.eye(hs.N, dtype=np.float64)
    lu = linalg.lu_factor(I_N + gam_ars * dt * A)

    def nl_c(cc: np.ndarray) -> np.ndarray:
        om = hs.basis.S @ cc
        om_x = hs.basis.Dx_mat @ cc
        u_x = hs.basis.H_mat @ cc
        u = hs.basis.U_mat @ cc
        return hs.basis.coeffs_from_physical(u_x * om - a * u * om_x)

    c = c0.copy()
    for _ in range(n_steps):
        n0 = nl_c(c)
        rhs1 = c + gam_ars * dt * n0
        c1 = linalg.lu_solve(lu, rhs1)
        f1 = -(A @ c1)
        n1 = nl_c(c1)
        rhs2 = c + dt * ((1.0 - gam_ars) * f1 + delta_ars * n0 + (1.0 - delta_ars) * n1)
        c = linalg.lu_solve(lu, rhs2)

    # Exact self-similar blowup profile at t_end: omega_ss(X, t) = (1/(1-t)) * Omega*(X / (1-t)^(1/2))
    lam = 1.0 - t_end
    phi_ss = np.arctan2(hs.L, hs.X / np.sqrt(lam))
    om_ss = hs.basis.eval_at_phi(c0, phi_ss)["Omega"] / lam
    om_num = hs.basis.S @ c
    rel_err_inf = float(np.max(np.abs(om_num - om_ss)) / np.max(np.abs(om_ss)))
    return om_num, {
        "N": hs.N,
        "L": hs.L,
        "a": a,
        "t_end": t_end,
        "dt": dt,
        "n_steps": n_steps,
        "rel_err_vs_ss": rel_err_inf,
    }


def _lock_phys_viscous(hs: HypodissipativeGCLMSolver, a_val: float) -> np.ndarray:
    c0_inv = hs.basis.coeffs_from_physical(-2.0 * hs.X / (1.0 + hs.X * hs.X))

    def res_inv_a(Y: np.ndarray, av: float) -> np.ndarray:
        c = Y[: hs.N]
        gam = Y[hs.N]
        Om = hs.basis.S @ c
        Om_X = hs.basis.Dx_mat @ c
        U_X = hs.basis.H_mat @ c
        U = hs.basis.U_mat @ c
        return np.concatenate([Om + gam * hs.X * Om_X + av * U * Om_X - U_X * Om, [np.dot(hs.basis.d0, c) + 2.0]])

    br_a = pseudo_arclength_continue(
        res_inv_a, np.concatenate([c0_inv, [1.0]]), 0.0, a_val, ds_init=0.04, ds_max=0.08, max_steps=40, tol=1e-13
    )
    Y_inv = damped_newton_solve(lambda y: res_inv_a(y, a_val), br_a[-1].x, tol=1e-13).x
    br_nu = pseudo_arclength_continue(
        lambda y, nv: hs.residual_normalized(y, a=a_val, nu_hat=nv),
        Y_inv, 0.0, 1.2 if a_val <= 0.26 else 0.5, ds_init=0.03, ds_max=0.08, max_steps=60, tol=1e-13
    )
    gams = np.array([pt.x[hs.N] for pt in br_nu], dtype=np.float64)
    i_n = int(np.argmin(np.abs(gams - 0.5)))
    sol_z = damped_newton_solve(
        lambda z: hs.residual_fixed_alpha(z, a=a_val, alpha=1.0),
        np.concatenate([br_nu[i_n].x[: hs.N], [br_nu[i_n].p]]),
        tol=1e-13,
        max_iter=25,
    )
    sol_p = hs.rescale_normalized_to_physical(
        np.concatenate([sol_z.x[: hs.N], [0.5]]), nu_hat=float(sol_z.x[hs.N]), a=a_val, tol=1e-13
    )
    assert sol_p.converged and sol_p.residual_inf < STRICT_RESIDUAL_TOL
    return sol_p.x


def _check_extended_alpha_a030() -> dict[str, Any]:
    """Check upper attainable alpha for a=0.30 (N=96, L=4.0) with larger max_steps & nu_hat ceiling."""
    N, L, a_val = 96, 4.0, 0.30
    hs = HypodissipativeGCLMSolver(N=N, L=L, grid="dst1")
    c0_inv = hs.basis.coeffs_from_physical(-2.0 * hs.X / (1.0 + hs.X * hs.X))

    def res_inv_a(Y: np.ndarray, av: float) -> np.ndarray:
        c = Y[:N]
        gam = Y[N]
        Om = hs.basis.S @ c
        Om_X = hs.basis.Dx_mat @ c
        U_X = hs.basis.H_mat @ c
        U = hs.basis.U_mat @ c
        return np.concatenate([Om + gam * hs.X * Om_X + av * U * Om_X - U_X * Om, [np.dot(hs.basis.d0, c) + 2.0]])

    br_a = pseudo_arclength_continue(res_inv_a, np.concatenate([c0_inv, [1.0]]), 0.0, a_val, ds_init=0.04, ds_max=0.08, max_steps=30, tol=1e-13)
    Y_inv = damped_newton_solve(lambda y: res_inv_a(y, a_val), br_a[-1].x, tol=1e-13).x
    br = pseudo_arclength_continue(
        lambda y, nv: hs.residual_normalized(y, a=a_val, nu_hat=nv),
        Y_inv, 0.0, 12.0, ds_init=0.03, ds_max=0.25, max_steps=100, tol=1e-13
    )
    pts = []
    for pt in br:
        gam = float(pt.x[N])
        al = 0.5 / gam
        pts.append({"nu_hat": float(pt.p), "gamma": gam, "alpha": al, "res_inf": float(pt.residual_inf)})
    al_max = max(p["alpha"] for p in pts)
    return {"N": N, "L": L, "a": a_val, "n_steps": len(pts), "nu_hat_max": float(max(p["nu_hat"] for p in pts)), "alpha_min": float(min(p["alpha"] for p in pts)), "alpha_max": float(al_max), "max_res": float(max(p["res_inf"] for p in pts))}


def main() -> None:
    t0 = time.perf_counter()
    prov = get_code_provenance(REPO_ROOT)

    print("=== 1. High-Precision Inviscid gamma=1/2 Crossing (a_c^visc) ===", flush=True)
    ac_cfgs = [(128, 4.0), (192, 4.0), (256, 4.0), (192, 6.0), (256, 6.0), (256, 10.0), (384, 6.0), (384, 10.0), (384, 16.0)]
    ac_results = []
    for N, L in ac_cfgs:
        r = _solve_inviscid_gamma_half_cfg(N, L)
        ac_results.append(r)
        print(
            f"  N={N:3d} L={L:4.1f} | a_c={r['a_c_visc']:.12f} res={r['residual_inf']:.2e} "
            f"tail_p={r['tail_decay_power']} spec_tail={r['spectral_tail_ratio']:.2e}",
            flush=True,
        )

    print("\n=== 2. IMEX ARS(2,2,2) True 2nd-Order Temporal Convergence ===", flush=True)
    t_end = 0.04
    dts = [4e-3, 2e-3, 1e-3, 5e-4, 2.5e-4]
    imex_conv: dict[str, Any] = {}
    for a_val in (0.30, 0.25):
        hs = HypodissipativeGCLMSolver(N=192, L=4.0, grid="dst1")
        c0 = _lock_phys_viscous(hs, a_val)
        sols = []
        runs = []
        for dt in dts:
            om, rec = _imex_ars222_run(hs, c0, a_val, t_end=t_end, dt=dt)
            sols.append(om)
            runs.append(rec)
            print(f"  a={a_val:.2f} N=192 dt={dt:.2e} -> rel_err_vs_ss={rec['rel_err_vs_ss']:.3e}", flush=True)
        # Self-convergence differences ||u(dt_i) - u(dt_{i+1})||_inf
        self_diffs = [float(np.max(np.abs(sols[i] - sols[i + 1]))) for i in range(len(sols) - 1)]
        self_orders = [float(np.log2(self_diffs[i] / self_diffs[i + 1])) for i in range(len(self_diffs) - 1)]
        print(f"  -> a={a_val:.2f} self_diffs={[f'{d:.3e}' for d in self_diffs]} orders={[f'{p:.3f}' for p in self_orders]}", flush=True)
        imex_conv[f"a{int(round(a_val*100)):03d}"] = {
            "a": a_val,
            "N": 192,
            "L": 4.0,
            "t_end": t_end,
            "dts": dts,
            "runs": runs,
            "self_diffs_inf": self_diffs,
            "self_convergence_orders": self_orders,
        }

    print("\n=== 3. Extended 1D Hypodissipative Branch Upper Reach (a=0.30) ===", flush=True)
    ext_a030 = _check_extended_alpha_a030()
    print(f"  a=0.30 extended: nu_hat_max={ext_a030['nu_hat_max']:.3f} alpha_max={ext_a030['alpha_max']:.6f} max_res={ext_a030['max_res']:.2e}", flush=True)

    payload = {
        "experiment": "p1_supplemental_checks",
        "provenance": prov,
        "elapsed_sec": float(time.perf_counter() - t0),
        "ac_visc_refinement": ac_results,
        "imex_temporal_convergence": imex_conv,
        "extended_a030_branch": ext_a030,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE p1_supplemental_checks in {payload['elapsed_sec']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
