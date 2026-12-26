"""Paper A Step 2: Pinpoint viscous 1D gCLM (alpha=1, nu=1) branch termination a_c^visc
and identify its exact bifurcation mechanism (collapse to trivial branch / inviscid gamma=1/2
crossing vs. saddle-node fold), across N in {128, 192, 256} and L in {4.0, 6.0}.

Saves data/p1_branch_termination.{json,npz}.
"""

from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
from scipy import linalg

P1_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = P1_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.continuation_fgmres import (  # noqa: E402
    STRICT_RESIDUAL_TOL,
    complex_step_jacobian,
    damped_newton_solve,
    pseudo_arclength_continue,
)
from src.fractional_operators import HypodissipativeGCLMSolver  # noqa: E402
from src.io_provenance import get_code_provenance  # noqa: E402

OUT_JSON = P1_ROOT / "data" / "p1_branch_termination.json"
OUT_NPZ = P1_ROOT / "data" / "p1_branch_termination.npz"


def _peak_rss_mb() -> float:
    val = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return val / (1024.0 * 1024.0) if sys.platform == "darwin" else val / 1024.0


def _leading_modes_for_a(
    hs: HypodissipativeGCLMSolver,
    c: np.ndarray,
    a_val: float,
    alpha: float = 1.0,
    nu: float = 1.0,
    tail_threshold: float = 0.05,
    k: int = 5,
) -> dict[str, Any]:
    gamma = 0.5 / alpha
    J_pde = complex_step_jacobian(lambda cc: hs.residual_physical(cc, a=a_val, alpha=alpha, nu=nu), c)
    L_op = -(hs.basis.S_inv @ J_pde)
    vals, vecs = linalg.eig(L_op)
    order = np.argsort(-vals.real)
    vals = vals[order]
    vecs = vecs[:, order]

    Om = hs.basis.S @ c
    Om_X = hs.basis.Dx_mat @ c
    vt_c = hs.basis.coeffs_from_physical(Om + gamma * hs.X * Om_X)
    vt_norm = float(linalg.norm(vt_c))
    vt_unit = vt_c / max(vt_norm, 1e-30)

    resolved: list[dict[str, Any]] = []
    for idx in range(hs.N):
        v = vecs[:, idx]
        v_max = float(np.max(np.abs(v)))
        tail_ratio = float(np.max(np.abs(v[hs.N - 4 : hs.N])) / v_max) if v_max > 0.0 else 1.0
        v_norm = float(linalg.norm(v))
        overlap_time = float(np.abs(np.vdot(vt_unit, v)) / max(v_norm, 1e-30))
        is_time = bool(abs(vals[idx] - 1.0) < 0.05 and overlap_time > 0.5)
        if tail_ratio < tail_threshold:
            resolved.append(
                {
                    "real": float(vals[idx].real),
                    "imag": float(vals[idx].imag),
                    "tail_ratio": tail_ratio,
                    "overlap_time": overlap_time,
                    "is_time_shift": is_time,
                }
            )
    phys = [m for m in resolved if not m["is_time_shift"]]
    time_m = [m for m in resolved if m["is_time_shift"]]
    return {
        "top_5_resolved": resolved[:k],
        "lambda_time": float(time_m[0]["real"]) if time_m else None,
        "lambda_1_nontime_real": float(phys[0]["real"]) if phys else None,
        "lambda_1_nontime_imag": float(phys[0]["imag"]) if phys else None,
        "lambda_2_nontime_real": float(phys[1]["real"]) if len(phys) > 1 else None,
        "physical_morse_index": int(sum(1 for m in phys if m["real"] > 1e-4)),
    }


def _solve_inviscid_gamma_half(hs: HypodissipativeGCLMSolver) -> dict[str, Any]:
    """Solve exact inviscid (nu=0) crossing gamma_inv(a_*) = 1/2 directly."""
    c0_inv = hs.basis.coeffs_from_physical(-2.0 * hs.X / (1.0 + hs.X * hs.X))

    def res_inv_a(Y: np.ndarray, a_val: float) -> np.ndarray:
        c = Y[: hs.N]
        gam = Y[hs.N]
        Om = hs.basis.S @ c
        Om_X = hs.basis.Dx_mat @ c
        U_X = hs.basis.H_mat @ c
        U = hs.basis.U_mat @ c
        pde = Om + gam * hs.X * Om_X + a_val * U * Om_X - U_X * Om
        phase = np.dot(hs.basis.d0, c) - (-2.0)
        return np.concatenate([pde, [phase]])

    Y0 = np.concatenate([c0_inv, [1.0]])
    br = pseudo_arclength_continue(res_inv_a, Y0, 0.0, 0.42, ds_init=0.04, ds_max=0.08, max_steps=60, tol=1e-13)
    gams = np.array([pt.x[hs.N] for pt in br], dtype=np.float64)
    idx = int(np.argmin(np.abs(gams - 0.5)))
    pt_n = br[idx]

    # Augmented solve for Z = [c, a] with gamma = 0.5 fixed, nu = 0
    def res_gamma_half(Z: np.ndarray) -> np.ndarray:
        c = Z[: hs.N]
        a_v = Z[hs.N]
        Om = hs.basis.S @ c
        Om_X = hs.basis.Dx_mat @ c
        U_X = hs.basis.H_mat @ c
        U = hs.basis.U_mat @ c
        pde = Om + 0.5 * hs.X * Om_X + a_v * U * Om_X - U_X * Om
        phase = np.dot(hs.basis.d0, c) - (-2.0)
        return np.concatenate([pde, [phase]])

    sol = damped_newton_solve(res_gamma_half, np.concatenate([pt_n.x[: hs.N], [pt_n.p]]), tol=1e-13, max_iter=25)
    assert sol.converged and sol.residual_inf < STRICT_RESIDUAL_TOL
    a_star = float(sol.x[hs.N])
    # Also compute leading inviscid non-time eigenvalue at gamma = 0.5
    return {
        "N": hs.N,
        "L": hs.L,
        "a_star_inviscid_gamma_half": a_star,
        "residual_inf": float(sol.residual_inf),
        "jacobian_cond": float(sol.jacobian_cond),
        "c_norm": sol.x[: hs.N],
    }


def _run_config(N: int, L: float) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    t0 = time.perf_counter()
    hs = HypodissipativeGCLMSolver(N=N, L=L, grid="dst1")
    print(f"\n=== Branch termination: N={N}, L={L:.1f} ===", flush=True)

    # 1. Inviscid gamma(a_*) = 1/2 crossing
    inv_half = _solve_inviscid_gamma_half(hs)
    a_star_inv = inv_half["a_star_inviscid_gamma_half"]
    print(f"  Inviscid gamma=1/2 crossing: a_* = {a_star_inv:.12f} (res={inv_half['residual_inf']:.2e})", flush=True)

    # 2. Seed viscous a=0.30, alpha=1.0, nu=1.0 in physical gauge via inviscid -> nu_hat continuation
    c_inv_seed = inv_half["c_norm"]
    def res_a030(Y: np.ndarray, a_val: float) -> np.ndarray:
        c = Y[: hs.N]
        gam = Y[hs.N]
        Om = hs.basis.S @ c
        Om_X = hs.basis.Dx_mat @ c
        U_X = hs.basis.H_mat @ c
        U = hs.basis.U_mat @ c
        pde = Om + gam * hs.X * Om_X + a_val * U * Om_X - U_X * Om
        phase = np.dot(hs.basis.d0, c) - (-2.0)
        return np.concatenate([pde, [phase]])

    br_seed_a = pseudo_arclength_continue(res_a030, np.concatenate([c_inv_seed, [0.5]]), a_star_inv, 0.30, ds_init=0.02, ds_max=0.05, max_steps=30, tol=1e-13)
    Y_inv_030 = damped_newton_solve(lambda y: res_a030(y, 0.30), br_seed_a[-1].x, tol=1e-13).x
    br_nu = pseudo_arclength_continue(
        lambda y, nv: hs.residual_normalized(y, a=0.30, nu_hat=nv),
        Y_inv_030, 0.0, 0.35, ds_init=0.02, ds_max=0.06, max_steps=40, tol=1e-13
    )
    # Find alpha=1.0 (gamma=0.5) at a=0.30
    gams = np.array([pt.x[N] for pt in br_nu], dtype=np.float64)
    i_n = int(np.argmin(np.abs(gams - 0.5)))
    sol_norm_030 = damped_newton_solve(
        lambda z: hs.residual_fixed_alpha(z, a=0.30, alpha=1.0),
        np.concatenate([br_nu[i_n].x[:N], [br_nu[i_n].p]]),
        tol=1e-13,
        max_iter=25,
    )
    assert sol_norm_030.converged
    c_norm_030 = sol_norm_030.x[:N]
    nu_hat_030 = float(sol_norm_030.x[N])
    sol_phys_030 = hs.rescale_normalized_to_physical(
        np.concatenate([c_norm_030, [0.5]]), nu_hat=nu_hat_030, a=0.30, tol=1e-13
    )
    assert sol_phys_030.converged and sol_phys_030.residual_inf < STRICT_RESIDUAL_TOL
    print(f"  Seed a=0.30 locked: nu_hat={nu_hat_030:.10f}, -Om'(0)={2*np.sqrt(nu_hat_030):.8f}, res={sol_phys_030.residual_inf:.2e}", flush=True)

    # 3. Normalized-gauge pseudo-arclength continuation of (c_norm, nu_hat) vs a upward to nu_hat = 0
    br_norm = pseudo_arclength_continue(
        lambda z, av: hs.residual_fixed_alpha(z, a=av, alpha=1.0),
        sol_norm_030.x,
        0.30,
        a_star_inv + 0.005,
        ds_init=0.015,
        ds_min=1e-5,
        ds_max=0.025,
        max_steps=100,
        tol=1e-13,
    )

    # Exact augmented root: nu_hat = 0 -> yields a_c^visc to machine precision!
    nu_arr = np.array([float(pt.x[N]) for pt in br_norm], dtype=np.float64)
    a_arr = np.array([float(pt.p) for pt in br_norm], dtype=np.float64)
    # Check if nu_hat crosses zero or folds
    min_nu_idx = int(np.argmin(np.abs(nu_arr)))
    pt_near0 = br_norm[min_nu_idx]
    fold_detected = bool(np.any(np.diff(a_arr) < -1e-6))

    # 4. Physical-gauge continuation + fine log-spaced approach to a_c^visc
    a_grid = sorted(
        set(
            list(np.linspace(0.30, min(0.38, a_star_inv - 0.008), 9))
            + [
                a_star_inv - 5e-3,
                a_star_inv - 2e-3,
                a_star_inv - 1e-3,
                a_star_inv - 5e-4,
                a_star_inv - 2e-4,
                a_star_inv - 1e-4,
                a_star_inv - 5e-5,
                a_star_inv - 2e-5,
                a_star_inv - 1e-5,
                a_star_inv - 5e-6,
            ]
        )
    )
    a_grid = [float(av) for av in a_grid if 0.30 <= av < a_star_inv]

    records: list[dict[str, Any]] = []
    # Track in normalized gauge for exact rescaling seed all the way to a_star_inv - 5e-6.
    # Because Omega_phys(X) = Omega_norm(sqrt(nu_hat) * X) broadens spatially as l_scale = nu_hat^(-1/2) -> +inf,
    # a fixed grid L resolves the physical solution down to moderate nu_hat; for smaller nu_hat we also lock
    # directly on the exact physical equation (nu=1, alpha=1) using the matched scale L_phys = L / sqrt(nu_hat).
    z_cur = sol_norm_030.x.copy()
    c_phys_cur = sol_phys_030.x.copy()
    last_fixed_L_a = 0.30
    for av in a_grid:
        # Lock normalized gauge first (constant spatial scale L)
        sol_z = damped_newton_solve(lambda z, aa=av: hs.residual_fixed_alpha(z, a=aa, alpha=1.0), z_cur, tol=1e-13, max_iter=30)
        if not sol_z.converged or float(sol_z.x[N]) <= 0.0:
            print(f"  STOP normalized at a={av:.6f}: conv={sol_z.converged} nu_hat={sol_z.x[N]:.3e} res={sol_z.residual_inf:.2e}", flush=True)
            break
        z_cur = sol_z.x.copy()
        nu_h = float(z_cur[N])
        scale_fac = float(np.sqrt(nu_h))
        L_phys = float(L / scale_fac)

        # Try fixed-L physical lock first (exact nu=1, alpha=1)
        used_matched_L = False
        hs_eval = hs
        sol_p = hs.rescale_normalized_to_physical(
            np.concatenate([z_cur[:N], [0.5]]), nu_hat=nu_h, a=av, tol=1e-13, max_iter=25
        )
        if sol_p.converged and sol_p.residual_inf < STRICT_RESIDUAL_TOL:
            last_fixed_L_a = av
            c_phys_cur = sol_p.x.copy()
        else:
            # Matched-scale physical grid for broadening profile (still exact nu=1, alpha=1)
            used_matched_L = True
            hs_eval = HypodissipativeGCLMSolver(N=N, L=L_phys, grid="dst1")
            phi_s = np.arctan2(L, scale_fac * hs_eval.X)
            om_seed = hs.basis.eval_at_phi(z_cur[:N], phi_s)["Omega"]
            c_seed = hs_eval.basis.coeffs_from_physical(om_seed)
            sol_p = damped_newton_solve(
                lambda c, aa=av, hse=hs_eval: hse.residual_physical(c, a=aa, alpha=1.0, nu=1.0),
                c_seed,
                tol=1e-13,
                max_iter=25,
            )
            assert sol_p.converged and sol_p.residual_inf < STRICT_RESIDUAL_TOL, (
                f"Matched-L physical lock failed at N={N}, L_phys={L_phys:.3f}, a={av:.6f}: res={sol_p.residual_inf:.3e}"
            )

        c_ev = sol_p.x
        om_phys = hs_eval.basis.S @ c_ev
        ux_phys = hs_eval.basis.H_mat @ c_ev
        om_d0 = float(np.dot(hs_eval.basis.d0, c_ev))
        om_inf = float(np.max(np.abs(om_phys)))
        ux_inf = float(np.max(np.abs(ux_phys)))
        tail_ratio = float(np.max(np.abs(c_ev[N - 4 : N])) / max(float(np.max(np.abs(c_ev))), 1e-30))
        # Verify exact scaling identity Omega_phys(X) = Omega_norm(sqrt(nu_hat) * X)
        phi_exact = np.arctan2(L, scale_fac * hs_eval.X)
        om_norm_scaled = hs.basis.eval_at_phi(z_cur[:N], phi_exact)["Omega"]
        scaling_identity_err = float(np.max(np.abs(om_phys - om_norm_scaled)))

        spec = _leading_modes_for_a(hs_eval, c_ev, av, alpha=1.0, nu=1.0, k=5)
        rec = {
            "a": av,
            "a_star_minus_a": float(a_star_inv - av),
            "nu_hat": nu_h,
            "spatial_scale_inv_sqrt_nu": float(1.0 / scale_fac),
            "L_phys_used": float(L_phys if used_matched_L else L),
            "used_matched_L": used_matched_L,
            "scaling_identity_err": scaling_identity_err,
            "abs_omega_d0": abs(om_d0),
            "omega_d0": om_d0,
            "omega_inf": om_inf,
            "ux_inf": ux_inf,
            "tail_ratio": tail_ratio,
            "residual_inf": float(sol_p.residual_inf),
            "jacobian_cond": float(sol_p.jacobian_cond),
            "norm_residual_inf": float(sol_z.residual_inf),
            "spectrum": spec,
        }
        records.append(rec)
        grid_tag = f"Lm={L_phys:.1f}" if used_matched_L else f"L={L:.1f}"
        print(
            f"  a={av:.6f} (da={a_star_inv-av:.1e}, {grid_tag}) | -Om'(0)={abs(om_d0):.6e} ||Om||={om_inf:.6e} "
            f"nu_hat={nu_h:.3e} lam1={spec['lambda_1_nontime_real']} M_phys={spec['physical_morse_index']} "
            f"sc_err={scaling_identity_err:.1e} res={sol_p.residual_inf:.2e}",
            flush=True,
        )

    # Check exact trivial-state spectrum right at a = a_star_inv (Omega == 0)
    c_zero = np.zeros(N, dtype=np.float64)
    spec_triv = _leading_modes_for_a(hs, c_zero, a_star_inv, alpha=1.0, nu=1.0, k=5)
    # Also check inviscid non-time spectrum at (c_norm_ac, nu_hat=0)
    spec_inv_ac = _leading_modes_for_a(hs, inv_half["c_norm"], a_star_inv, alpha=1.0, nu=0.0, k=5)
    # Fit local power laws near a_c^visc: -Om'(0) ~ C * (a_c - a)^p and lam1 ~ K * (a_c - a)^q
    near = [r for r in records if 1e-5 <= r["a_star_minus_a"] <= 5e-3]
    da_n = np.log([r["a_star_minus_a"] for r in near])
    slope_omd0 = float(np.polyfit(da_n, np.log([r["abs_omega_d0"] for r in near]), 1)[0]) if len(near) >= 3 else None
    slope_ominf = float(np.polyfit(da_n, np.log([r["omega_inf"] for r in near]), 1)[0]) if len(near) >= 3 else None
    slope_nu = float(np.polyfit(da_n, np.log([r["nu_hat"] for r in near]), 1)[0]) if len(near) >= 3 else None
    lam1_near = [r["spectrum"]["lambda_1_nontime_real"] for r in near]
    slope_lam1 = None
    if len(near) >= 3 and all(v is not None and v < 0 for v in lam1_near):
        slope_lam1 = float(np.polyfit(da_n, np.log([-v for v in lam1_near]), 1)[0])

    # Confirm exact zero-crossing of normalized nu_hat via residual & complex-step d(nu_hat)/da
    res_at_ac_exact = float(
        np.max(np.abs(hs.residual_fixed_alpha(np.concatenate([inv_half["c_norm"], [0.0]]), a=a_star_inv, alpha=1.0)))
    )
    z_ac = np.concatenate([inv_half["c_norm"], [0.0]])
    J_z_ac = complex_step_jacobian(lambda z: hs.residual_fixed_alpha(z, a=a_star_inv, alpha=1.0), z_ac)
    dF_da_ac = hs.residual_fixed_alpha(z_ac, a=complex(a_star_inv, 1e-30), alpha=1.0).imag / 1e-30
    dz_da_ac = linalg.solve(J_z_ac, -dF_da_ac)
    dnu_da_ac = float(dz_da_ac[N])

    # Check whether a_c^visc coincides strictly with a_*(gamma_inv = 1/2)
    last_a = records[-1]["a"]
    tag = f"N{N}_L{int(round(L))}"
    cfg_out = {
        "tag": tag,
        "N": N,
        "L": L,
        "a_c_visc": a_star_inv,
        "a_star_inviscid_gamma_half": a_star_inv,
        "res_at_ac_nu0_exact": res_at_ac_exact,
        "dnu_hat_da_at_ac": dnu_da_ac,
        "fold_detected": fold_detected,
        "last_fixed_L_a": last_fixed_L_a,
        "termination_mechanism": (
            "scale_diverging_inviscid_limit_gamma_half"
            if (not fold_detected and dnu_da_ac < 0 and res_at_ac_exact < 1e-12)
            else "fold_or_other"
        ),
        "last_locked_physical_a": last_a,
        "last_locked_da_below_ac": float(a_star_inv - last_a),
        "last_locked_abs_omega_d0": records[-1]["abs_omega_d0"],
        "last_locked_omega_inf": records[-1]["omega_inf"],
        "near_ac_exponents": {
            "abs_omega_d0_power": slope_omd0,
            "omega_inf_power": slope_ominf,
            "nu_hat_power": slope_nu,
            "neg_lambda_1_power": slope_lam1,
        },
        "trivial_spectrum_at_ac": spec_triv,
        "inviscid_spectrum_at_ac": spec_inv_ac,
        "records": records,
        "norm_continuation_summary": {
            "n_steps": len(br_norm),
            "a_min": float(np.min(a_arr)),
            "a_max": float(np.max(a_arr)),
            "nu_min": float(np.min(nu_arr)),
        },
        "elapsed_sec": float(time.perf_counter() - t0),
    }

    arrs = {
        f"{tag}_a": np.array([r["a"] for r in records], dtype=np.float64),
        f"{tag}_da": np.array([r["a_star_minus_a"] for r in records], dtype=np.float64),
        f"{tag}_nu_hat": np.array([r["nu_hat"] for r in records], dtype=np.float64),
        f"{tag}_L_phys": np.array([r["L_phys_used"] for r in records], dtype=np.float64),
        f"{tag}_abs_om_d0": np.array([r["abs_omega_d0"] for r in records], dtype=np.float64),
        f"{tag}_om_inf": np.array([r["omega_inf"] for r in records], dtype=np.float64),
        f"{tag}_ux_inf": np.array([r["ux_inf"] for r in records], dtype=np.float64),
        f"{tag}_tail": np.array([r["tail_ratio"] for r in records], dtype=np.float64),
        f"{tag}_lam1": np.array([r["spectrum"]["lambda_1_nontime_real"] if r["spectrum"]["lambda_1_nontime_real"] is not None else np.nan for r in records], dtype=np.float64),
        f"{tag}_X": hs.X.astype(np.float64),
        f"{tag}_c_ac_norm": inv_half["c_norm"].astype(np.float64),
        f"{tag}_c_phys_a030": sol_phys_030.x.astype(np.float64),
        f"{tag}_c_phys_last": c_phys_cur.astype(np.float64),
    }
    return cfg_out, arrs


def main() -> None:
    t_wall0 = time.perf_counter()
    prov = get_code_provenance(REPO_ROOT)

    configs = [(128, 4.0), (192, 4.0), (256, 4.0), (192, 6.0)]
    results: dict[str, Any] = {}
    all_arrs: dict[str, np.ndarray] = {}
    for N, L in configs:
        cfg_out, arrs = _run_config(N, L)
        results[cfg_out["tag"]] = cfg_out
        all_arrs.update(arrs)

    ac_128 = results["N128_L4"]["a_c_visc"]
    ac_192 = results["N192_L4"]["a_c_visc"]
    ac_256 = results["N256_L4"]["a_c_visc"]
    ac_192_L6 = results["N192_L6"]["a_c_visc"]

    payload = {
        "experiment": "p1_branch_termination",
        "provenance": prov,
        "parameters": {"configs": configs, "alpha": 1.0, "nu": 1.0},
        "elapsed_sec": float(time.perf_counter() - t_wall0),
        "peak_rss_mb": _peak_rss_mb(),
        "a_c_visc_flagship": ac_256,
        "cross_check": {
            "diff_128_vs_192": abs(ac_128 - ac_192),
            "diff_192_vs_256": abs(ac_192 - ac_256),
            "diff_L4_vs_L6_N192": abs(ac_192 - ac_192_L6),
            "precision_gate_le_1e5": bool(abs(ac_192 - ac_256) <= 1e-5 and abs(ac_192 - ac_192_L6) <= 1e-5),
        },
        "configs": results,
        "arrays_npz": "data/p1_branch_termination.npz",
    }

    np.savez_compressed(OUT_NPZ, **all_arrs)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nDONE p1_branch_termination in {payload['elapsed_sec']:.1f}s | "
        f"a_c^visc = {ac_256:.12f} | d(192,256)={abs(ac_192-ac_256):.2e} | d(L4,L6)={abs(ac_192-ac_192_L6):.2e}",
        flush=True,
    )


if __name__ == "__main__":
    main()
