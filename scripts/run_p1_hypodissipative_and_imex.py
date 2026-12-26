"""Paper A Step 3: 1D hypodissipative alpha-continuation (a=0.25, 0.30, 0.35),
independent physical-space 1D IMEX ARS(2,2,2) finite-time blowup verification
(dt, dt/2, dt/4 across N=128, 192), inviscid (nu=0) LSS benchmark, and raw
rational-trig l^1_nu obstruction diagnostic.

Saves data/p1_hypodissipative_and_imex.{json,npz}.
"""

from __future__ import annotations

import json
import math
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
from src.gclm_1d_banach_cap import RationalTrigGCLM  # noqa: E402
from src.io_provenance import get_code_provenance  # noqa: E402

OUT_JSON = P1_ROOT / "data" / "p1_hypodissipative_and_imex.json"
OUT_NPZ = P1_ROOT / "data" / "p1_hypodissipative_and_imex.npz"
A_C_LSS_REF = 0.6890665337007457


def _peak_rss_mb() -> float:
    val = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return val / (1024.0 * 1024.0) if sys.platform == "darwin" else val / 1024.0


def _inv_residual(hs: HypodissipativeGCLMSolver, Y: np.ndarray, a_val: float) -> np.ndarray:
    c = Y[: hs.N]
    gam = Y[hs.N]
    Om = hs.basis.S @ c
    Om_X = hs.basis.Dx_mat @ c
    U_X = hs.basis.H_mat @ c
    U = hs.basis.U_mat @ c
    pde = Om + gam * hs.X * Om_X + a_val * U * Om_X - U_X * Om
    phase = np.dot(hs.basis.d0, c) - (-2.0)
    return np.concatenate([pde, [phase]])


def _run_inviscid_benchmark() -> dict[str, Any]:
    """Verify inviscid gamma(0)=1, gamma(0.5)=1/3, and a_c^inv vs LSS reference."""
    rows: list[dict[str, Any]] = []
    for N, L in ((64, 4.0), (96, 4.0), (128, 4.0), (96, 6.0)):
        hs = HypodissipativeGCLMSolver(N=N, L=L, grid="dst1")
        c0 = hs.basis.coeffs_from_physical(-2.0 * hs.X / (1.0 + hs.X * hs.X))
        Y0 = np.concatenate([c0, [1.0]])
        sol0 = damped_newton_solve(lambda y: _inv_residual(hs, y, 0.0), np.concatenate([0.93 * c0, [0.93]]), tol=1e-13)
        assert sol0.converged
        err_g0 = abs(float(sol0.x[N]) - 1.0)

        br = pseudo_arclength_continue(
            lambda y, av: _inv_residual(hs, y, av),
            sol0.x, 0.0, 0.69, ds_init=0.04, ds_min=1e-4, ds_max=0.08, max_steps=60, tol=1e-13
        )
        as_arr = np.array([pt.p for pt in br], dtype=np.float64)
        i05 = int(np.argmin(np.abs(as_arr - 0.5)))
        sol05 = damped_newton_solve(lambda y: _inv_residual(hs, y, 0.5), br[i05].x, tol=1e-13)
        assert sol05.converged
        err_g05 = abs(float(sol05.x[N]) - 1.0 / 3.0)

        # Solve critical a_c^inv where gamma(a_c^inv) = 0 (fixing gamma=0, free a)
        i68 = int(np.argmin(np.abs(as_arr - 0.68)))
        def res_ac(Z: np.ndarray) -> np.ndarray:
            c = Z[:N]
            av = Z[N]
            Om = hs.basis.S @ c
            Om_X = hs.basis.Dx_mat @ c
            U_X = hs.basis.H_mat @ c
            U = hs.basis.U_mat @ c
            pde = Om + av * U * Om_X - U_X * Om
            phase = np.dot(hs.basis.d0, c) - (-2.0)
            return np.concatenate([pde, [phase]])

        sol_ac = damped_newton_solve(res_ac, np.concatenate([br[i68].x[:N], [br[i68].p]]), tol=1e-13, max_iter=30)
        assert sol_ac.converged
        a_c_inv = float(sol_ac.x[N])
        rows.append(
            {
                "N": N,
                "L": L,
                "gamma_0": float(sol0.x[N]),
                "err_gamma_0": err_g0,
                "gamma_05": float(sol05.x[N]),
                "err_gamma_05": err_g05,
                "a_c_inv": a_c_inv,
                "err_vs_lss": abs(a_c_inv - A_C_LSS_REF),
                "res_0": float(sol0.residual_inf),
                "res_05": float(sol05.residual_inf),
                "res_ac": float(sol_ac.residual_inf),
            }
        )
        print(f"  [Inviscid N={N:3d} L={L:.1f}] err_g0={err_g0:.2e} err_g05={err_g05:.2e} a_c_inv={a_c_inv:.15f} |err_LSS|={abs(a_c_inv-A_C_LSS_REF):.2e}", flush=True)
    return {"a_c_lss_ref": A_C_LSS_REF, "runs": rows}


def _trace_alpha_branch(
    N: int,
    L: float,
    a_val: float,
    nu_target: float = 2.5,
    max_steps: int = 80,
    alpha_targets: list[float] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Trace unregularized hypodissipative 1D gCLM branch from alpha_inv(a) up through alpha ~ 2.4."""
    hs = HypodissipativeGCLMSolver(N=N, L=L, grid="dst1")
    c0_inv = hs.basis.coeffs_from_physical(-2.0 * hs.X / (1.0 + hs.X * hs.X))
    br_a = pseudo_arclength_continue(
        lambda y, av: _inv_residual(hs, y, av),
        np.concatenate([c0_inv, [1.0]]),
        0.0,
        a_val,
        ds_init=0.04,
        ds_max=0.08,
        max_steps=40,
        tol=1e-13,
    )
    Y_inv = damped_newton_solve(lambda y: _inv_residual(hs, y, a_val), br_a[-1].x, tol=1e-13).x
    g_inv = float(Y_inv[N])
    al_inv = 0.5 / g_inv

    br = pseudo_arclength_continue(
        lambda y, nv: hs.residual_normalized(y, a=a_val, nu_hat=nv),
        Y_inv,
        0.0,
        nu_target,
        ds_init=0.04,
        ds_min=1e-4,
        ds_max=0.14,
        max_steps=max_steps,
        tol=1e-13,
    )
    pts: list[dict[str, Any]] = []
    for idx, pt in enumerate(br):
        c_n = pt.x[:N]
        g = float(pt.x[N])
        al = 0.5 / g
        nu_h = float(pt.p)
        if not np.isfinite(al) or al <= 0.0:
            continue
        spec = hs.stability_spectrum(c_n, a=a_val, alpha=al, nu=nu_h)
        tail = float(np.max(np.abs(c_n[N - 4 : N])) / max(float(np.max(np.abs(c_n))), 1e-30))
        pts.append(
            {
                "step": idx,
                "nu_hat": nu_h,
                "gamma": g,
                "alpha": al,
                "c_l": g,
                "abs_omega_d0_phys": float(2.0 * (nu_h**g)) if nu_h > 0.0 else 0.0,
                "omega_inf_norm": float(np.max(np.abs(hs.basis.S @ c_n))),
                "tail_ratio": tail,
                "residual_inf": float(pt.residual_inf),
                "jacobian_cond": float(pt.jacobian_cond),
                "lambda_1_time": spec["lambda_1_time"],
                "leading_non_time_real": spec["leading_non_time_real"],
                "leading_non_time_imag": spec["leading_non_time_imag"],
                "physical_morse_index": spec["physical_morse_index"],
            }
        )

    # Lock exact physical nu=1 profiles at requested alpha targets
    al_arr = np.array([p["alpha"] for p in pts], dtype=np.float64)
    pins: list[dict[str, Any]] = []
    c_phys_al1 = None
    if alpha_targets:
        for al_t in alpha_targets:
            if al_t < float(np.min(al_arr)) - 1e-3 or al_t > float(np.max(al_arr)) + 0.05:
                continue
            ii = int(np.argmin(np.abs(al_arr - al_t)))
            pt_n = br[pts[ii]["step"]]
            sol_f = damped_newton_solve(
                lambda z, at=al_t: hs.residual_fixed_alpha(z, a=a_val, alpha=at),
                np.concatenate([pt_n.x[:N], [pt_n.p]]),
                tol=1e-13,
                max_iter=25,
            )
            if not sol_f.converged or float(sol_f.x[N]) <= 0.0:
                continue
            nu_hp = float(sol_f.x[N])
            sol_p = hs.rescale_normalized_to_physical(
                np.concatenate([sol_f.x[:N], [0.5 / al_t]]), nu_hat=nu_hp, a=a_val, tol=1e-13
            )
            if not sol_p.converged:
                continue
            sp = hs.stability_spectrum(sol_p.x, a=a_val, alpha=al_t, nu=1.0)
            pins.append(
                {
                    "alpha": float(al_t),
                    "gamma": float(0.5 / al_t),
                    "nu_hat": nu_hp,
                    "omega_d0_phys": float(np.dot(hs.basis.d0, sol_p.x)),
                    "omega_inf_phys": float(np.max(np.abs(hs.basis.S @ sol_p.x))),
                    "residual_inf": float(sol_p.residual_inf),
                    "leading_non_time_real": sp["leading_non_time_real"],
                    "physical_morse_index": sp["physical_morse_index"],
                }
            )
            if abs(al_t - 1.0) < 1e-12:
                c_phys_al1 = sol_p.x.copy()

    tag = f"a{int(round(a_val*100)):03d}_N{N}_L{int(round(L))}"
    info = {
        "tag": tag,
        "a": a_val,
        "N": N,
        "L": L,
        "gamma_inv": g_inv,
        "alpha_inv": al_inv,
        "alpha_min": float(np.min(al_arr)),
        "alpha_max": float(np.max(al_arr)),
        "max_residual_inf": float(max(p["residual_inf"] for p in pts)),
        "max_physical_morse_index": int(max(p["physical_morse_index"] for p in pts)),
        "n_points": len(pts),
        "branch_points": pts,
        "physical_alpha_pins": pins,
    }
    arrs = {
        f"{tag}_alpha": np.array([p["alpha"] for p in pts], dtype=np.float64),
        f"{tag}_nu_hat": np.array([p["nu_hat"] for p in pts], dtype=np.float64),
        f"{tag}_gamma": np.array([p["gamma"] for p in pts], dtype=np.float64),
        f"{tag}_omd0_phys": np.array([p["abs_omega_d0_phys"] for p in pts], dtype=np.float64),
        f"{tag}_bulk_re": np.array([p["leading_non_time_real"] if p["leading_non_time_real"] is not None else np.nan for p in pts], dtype=np.float64),
        f"{tag}_morse": np.array([p["physical_morse_index"] for p in pts], dtype=np.int64),
    }
    if c_phys_al1 is not None:
        arrs[f"{tag}_c_phys_al1"] = c_phys_al1
        arrs[f"{tag}_X"] = hs.X.astype(np.float64)
    print(
        f"  [Branch {tag}] al_inv={al_inv:.6f} -> al_max={info['alpha_max']:.6f} | "
        f"max_res={info['max_residual_inf']:.2e} max_Mphys={info['max_physical_morse_index']} n_pts={len(pts)}",
        flush=True,
    )
    return info, arrs


def _imex_ars222_1d(
    hs: HypodissipativeGCLMSolver,
    c_phys_0: np.ndarray,
    a: float,
    alpha: float,
    t_end: float,
    dt: float,
) -> dict[str, Any]:
    """Independent physical-space 1D IMEX ARS(2,2,2) time integration for
        d_t omega + a u omega_x = u_x omega - (-d_xx)^alpha omega,   T* = 1.
    """
    n_steps = int(round(t_end / dt))
    assert abs(n_steps * dt - t_end) < 1e-12
    gam_ars = 1.0 - 1.0 / math.sqrt(2.0)
    del_ars = 1.0 - 1.0 / (2.0 * gam_ars)

    A_alpha = hs.frac.coeff_matrix(float(alpha))
    I_N = np.eye(hs.N, dtype=np.float64)
    lu_ars = linalg.lu_factor(I_N + gam_ars * dt * A_alpha)

    def _nl(cc: np.ndarray) -> np.ndarray:
        om = hs.basis.S @ cc
        om_x = hs.basis.Dx_mat @ cc
        u_x = hs.basis.H_mat @ cc
        u = hs.basis.U_mat @ cc
        return hs.basis.S_inv @ (u_x * om - a * u * om_x)

    c_t = c_phys_0.copy()
    t_hist: list[float] = []
    rel_err_hist: list[float] = []
    amp_num_hist: list[float] = []
    amp_ex_hist: list[float] = []
    gamma_ss = 0.5 / float(alpha)
    om0_max = float(np.max(np.abs(hs.basis.S @ c_phys_0)))
    log_every = max(1, n_steps // 10)

    for step in range(1, n_steps + 1):
        f0 = _nl(c_t)
        # Stage 1
        rhs1 = c_t + gam_ars * dt * f0
        c1 = linalg.lu_solve(lu_ars, rhs1)
        f1 = _nl(c1)
        # Stage 2
        rhs2 = c_t + dt * (del_ars * f0 + (1.0 - del_ars) * f1) - dt * (1.0 - gam_ars) * (A_alpha @ c1)
        c_t = linalg.lu_solve(lu_ars, rhs2)

        if step % log_every == 0 or step == n_steps:
            t_cur = step * dt
            om_num = hs.basis.S @ c_t
            scale = (1.0 - t_cur) ** (-gamma_ss)
            phi_ss = np.arctan2(hs.L, scale * hs.X)
            om_ss = (1.0 / (1.0 - t_cur)) * hs.basis.eval_at_phi(c_phys_0, phi_ss)["Omega"]
            err_inf = float(np.max(np.abs(om_num - om_ss)))
            rel_err = err_inf / max(float(np.max(np.abs(om_ss))), 1e-30)
            t_hist.append(float(t_cur))
            rel_err_hist.append(rel_err)
            amp_num_hist.append(float(np.max(np.abs(om_num)) / om0_max))
            amp_ex_hist.append(float(1.0 / (1.0 - t_cur)))

    return {
        "N": hs.N,
        "L": hs.L,
        "a": float(a),
        "alpha": float(alpha),
        "t_end": float(t_end),
        "dt": float(dt),
        "n_steps": n_steps,
        "final_rel_err_inf": rel_err_hist[-1],
        "final_err_inf": rel_err_hist[-1] * om0_max / (1.0 - t_end),
        "amp_num_final": amp_num_hist[-1],
        "amp_exact_final": amp_ex_hist[-1],
        "amp_rel_err_final": abs(amp_num_hist[-1] - amp_ex_hist[-1]) / amp_ex_hist[-1],
        "t_hist": t_hist,
        "rel_err_hist": rel_err_hist,
        "amp_num_hist": amp_num_hist,
        "amp_ex_hist": amp_ex_hist,
    }


def _lock_physical_al1(N: int, L: float, a_val: float) -> tuple[HypodissipativeGCLMSolver, np.ndarray]:
    hs = HypodissipativeGCLMSolver(N=N, L=L, grid="dst1")
    c0_inv = hs.basis.coeffs_from_physical(-2.0 * hs.X / (1.0 + hs.X * hs.X))
    br_a = pseudo_arclength_continue(
        lambda y, av: _inv_residual(hs, y, av),
        np.concatenate([c0_inv, [1.0]]), 0.0, a_val, ds_init=0.04, ds_max=0.08, max_steps=40, tol=1e-13
    )
    Y_inv = damped_newton_solve(lambda y: _inv_residual(hs, y, a_val), br_a[-1].x, tol=1e-13).x
    br_nu = pseudo_arclength_continue(
        lambda y, nv: hs.residual_normalized(y, a=a_val, nu_hat=nv),
        Y_inv, 0.0, 0.50, ds_init=0.02, ds_max=0.06, max_steps=40, tol=1e-13
    )
    gams = np.array([pt.x[N] for pt in br_nu], dtype=np.float64)
    ii = int(np.argmin(np.abs(gams - 0.5)))
    sol_f = damped_newton_solve(lambda z: hs.residual_fixed_alpha(z, a=a_val, alpha=1.0), np.concatenate([br_nu[ii].x[:N], [br_nu[ii].p]]), tol=1e-13)
    sol_p = hs.rescale_normalized_to_physical(np.concatenate([sol_f.x[:N], [0.5]]), nu_hat=float(sol_f.x[N]), a=a_val, tol=1e-13)
    assert sol_p.converged and sol_p.residual_inf < STRICT_RESIDUAL_TOL
    return hs, sol_p.x


def main() -> None:
    t_wall0 = time.perf_counter()
    prov = get_code_provenance(REPO_ROOT)

    print("=== 1. Inviscid (nu=0) Benchmark Suite ===", flush=True)
    inviscid = _run_inviscid_benchmark()

    print("\n=== 2. Raw Rational-Trigonometric l^1_nu Obstruction ===", flush=True)
    obstruction = RationalTrigGCLM.diagnose_l1_obstruction(a=0.30, L=4.0)
    print(f"  k^3|b_k| -> {obstruction['asymptotic_k3_bk']:.6f}, ||I - D^-1(-d_xx)||_l1 = {obstruction['l1_s_diag_precond_laplacian_mismatch']:.6f}", flush=True)

    print("\n=== 3. 1D Hypodissipative alpha-Branches ===", flush=True)
    branches: dict[str, Any] = {}
    all_arrs: dict[str, np.ndarray] = {}

    b_specs = [
        (96, 4.0, 0.30, 2.5, 90, [0.85, 0.90, 1.00, 1.25, 1.50, 2.00]),
        (64, 4.0, 0.30, 2.5, 80, [1.00, 1.50]),
        (96, 6.0, 0.30, 2.5, 90, [1.00, 1.50]),
        (96, 4.0, 0.25, 2.5, 90, [0.75, 0.90, 1.00, 1.25, 1.50, 2.00]),
        (96, 4.0, 0.35, 2.5, 90, [0.95, 1.00, 1.25, 1.50, 2.00]),
    ]
    for N, L, av, nu_t, msteps, tgts in b_specs:
        info, arrs = _trace_alpha_branch(N, L, av, nu_target=nu_t, max_steps=msteps, alpha_targets=tgts)
        branches[info["tag"]] = info
        all_arrs.update(arrs)

    print("\n=== 4. Independent Physical-Space 1D IMEX ARS(2,2,2) Blowup Tests ===", flush=True)
    t_end = 0.05
    dts = [2e-4, 1e-4, 5e-5]
    imex_runs: list[dict[str, Any]] = []
    conv_orders: dict[str, Any] = {}
    for av in (0.30, 0.25):
        for N in (128, 192):
            hs, c_phys = _lock_physical_al1(N, 4.0, av)
            errs = []
            for dt in dts:
                r = _imex_ars222_1d(hs, c_phys, a=av, alpha=1.0, t_end=t_end, dt=dt)
                imex_runs.append(r)
                errs.append(r["final_rel_err_inf"])
                print(
                    f"  [IMEX ARS(2,2,2) a={av:.2f} N={N} dt={dt:.1e}] rel_err={r['final_rel_err_inf']:.3e} "
                    f"amp_num={r['amp_num_final']:.8f} vs exact={r['amp_exact_final']:.8f} (amp_rel={r['amp_rel_err_final']:.2e})",
                    flush=True,
                )
            p12 = math.log(errs[0] / errs[1]) / math.log(2.0) if errs[1] > 0 else float("nan")
            p23 = math.log(errs[1] / errs[2]) / math.log(2.0) if errs[2] > 0 else float("nan")
            conv_orders[f"a{int(round(av*100)):03d}_N{N}"] = {"errs": errs, "dts": dts, "order_12": p12, "order_23": p23}
            print(f"    -> Observed temporal order: p(dt,dt/2)={p12:.3f}, p(dt/2,dt/4)={p23:.3f}", flush=True)

    # Save exact rational-trig arrays for Figure 1
    trig = RationalTrigGCLM(N=128, L=4.0)
    hs_128, c_128_030 = _lock_physical_al1(128, 4.0, 0.30)
    b_128_030 = trig.c_to_b(c_128_030)
    f_t = trig.eval_fields(b_128_030)
    all_arrs["trig_k"] = trig.k.astype(np.float64)
    all_arrs["trig_abs_bk"] = np.abs(b_128_030).astype(np.float64)
    all_arrs["trig_X"] = trig.X.astype(np.float64)
    all_arrs["trig_Omega"] = f_t["Omega"].astype(np.float64)
    all_arrs["trig_UX"] = f_t["U_X"].astype(np.float64)

    payload = {
        "experiment": "p1_hypodissipative_and_imex",
        "provenance": prov,
        "elapsed_sec": float(time.perf_counter() - t_wall0),
        "peak_rss_mb": _peak_rss_mb(),
        "inviscid_benchmark": inviscid,
        "rational_trig_obstruction": obstruction,
        "hypodissipative_branches": branches,
        "imex_ars222": {"t_end": t_end, "dts": dts, "runs": imex_runs, "convergence_orders": conv_orders},
        "arrays_npz": "data/p1_hypodissipative_and_imex.npz",
    }

    np.savez_compressed(OUT_NPZ, **all_arrs)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE p1_hypodissipative_and_imex in {payload['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
