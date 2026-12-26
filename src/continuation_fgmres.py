"""Complex-step Jacobian, damped Newton solver, and Keller pseudo-arclength continuation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np
from scipy import linalg
from scipy.sparse import linalg as spla

from .spectral_maps import (
    FoldedChebOps,
    assert_core_dtype,
    assert_float64,
    folded_cheb_dct_matrices,
    state_vector_tail_ratio,
)

STRICT_RESIDUAL_TOL = 1e-12


def validate_tol(tol: float) -> float:
    """Enforce strict residual threshold: tolerance may never be relaxed above 1e-12."""
    tol_f = float(tol)
    if not np.isfinite(tol_f) or tol_f <= 0.0 or tol_f > STRICT_RESIDUAL_TOL:
        raise ValueError(
            f"Strict residual threshold violation: tol={tol_f:.3e} must satisfy 0 < tol <= {STRICT_RESIDUAL_TOL:.1e}."
        )
    return tol_f


@dataclass
class NewtonResult:
    """Structured output from damped_newton_solve / jfnk_newton_solve."""

    x: np.ndarray
    residual_inf: float
    converged: bool
    iterations: int
    jacobian_cond: float
    residual_history: list[float]
    elapsed_sec: float
    gmres_iters_total: int = 0
    jvp_evals: int = 0
    linear_solver: str = "dense"


@dataclass
class ContinuationPoint:
    """Single point on a parameter continuation branch."""

    p: float
    x: np.ndarray
    residual_inf: float
    converged: bool
    jacobian_cond: float
    iterations: int
    tangent: np.ndarray | None = None


def complex_step_jacobian(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    h: float = 1e-30,
) -> np.ndarray:
    """
    Compute exact Jacobian J_{ij} = Im(F_i(x + i*h*e_j)) / h in 64/128-bit precision
    without subtraction cancellation.
    """
    x = assert_float64(x, "x")
    m = x.size
    J = np.empty((m, m), dtype=np.float64)
    xc = x.astype(np.complex128).copy()
    for col in range(m):
        xc[col] += 1j * h
        fc = np.asarray(residual_fn(xc))
        assert_core_dtype(fc, "residual_fn(xc)")
        if fc.dtype != np.complex128:
            raise TypeError(f"Complex-step residual must return np.complex128, got {fc.dtype}.")
        J[:, col] = fc.imag / h
        xc[col] = x[col]
    return J


def jvp_complex_step(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    v: np.ndarray,
    h: float = 1e-30,
) -> np.ndarray:
    """
    Matrix-free complex-step Jacobian-vector product J(x) @ v in 64/128-bit precision:
        J(x) v = Im(F(x + i * eps * v)) / eps,  eps = h / ||v||_2
    Zero dense Jacobian storage and zero subtractive cancellation.
    """
    x = assert_float64(x, "x")
    v = assert_float64(v, "v")
    if x.shape != v.shape:
        raise ValueError(f"Shape mismatch between x {x.shape} and v {v.shape}.")
    v_norm = float(linalg.norm(v))
    if v_norm == 0.0:
        return np.zeros_like(x, dtype=np.float64)
    eps = float(h) / v_norm
    xc = x.astype(np.complex128) + (1j * eps) * v
    fc = np.asarray(residual_fn(xc))
    assert_core_dtype(fc, "residual_fn(xc)")
    if fc.dtype != np.complex128:
        raise TypeError(f"Complex-step residual must return np.complex128, got {fc.dtype}.")
    return (fc.imag / eps).astype(np.float64)


def _estimate_cond_arnoldi(
    matvec: Callable[[np.ndarray], np.ndarray],
    dim: int,
    k_steps: int = 30,
    seed: int = 0,
) -> float:
    """Matrix-free Arnoldi spectral-spread condition estimate max|lambda| / min|lambda|."""
    k = min(int(dim), max(2, int(k_steps)))
    rng = np.random.default_rng(seed)
    q0 = rng.standard_normal(dim).astype(np.float64)
    q0 /= float(linalg.norm(q0))

    Q = np.zeros((dim, k + 1), dtype=np.float64)
    H = np.zeros((k + 1, k), dtype=np.float64)
    Q[:, 0] = q0
    actual_k = 0
    for j in range(k):
        w = assert_float64(matvec(Q[:, j]), "arnoldi_matvec")
        for i in range(j + 1):
            hij = float(np.dot(Q[:, i], w))
            H[i, j] = hij
            w = w - hij * Q[:, i]
        h_next = float(linalg.norm(w))
        H[j + 1, j] = h_next
        actual_k = j + 1
        if h_next < 1e-14:
            break
        Q[:, j + 1] = w / h_next

    eigs = linalg.eigvals(H[:actual_k, :actual_k])
    mags = np.abs(eigs)
    if mags.size == 0 or not np.all(np.isfinite(mags)):
        return float("inf")
    max_eig = float(np.max(mags))
    min_eig = float(np.min(mags))
    return float(max_eig / max(min_eig, 1e-16))


def jfnk_newton_solve(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    tol: float = 1e-13,
    max_iter: int = 25,
    h: float = 1e-30,
    line_search_max: int = 12,
    preconditioner: Callable[[np.ndarray], np.ndarray] | spla.LinearOperator | None = None,
    preconditioner_builder: Callable[[np.ndarray], Callable[[np.ndarray], np.ndarray] | spla.LinearOperator] | None = None,
    gmres_rtol: float | None = None,
    ew_eta_init: float = 1e-3,
    ew_eta_max: float = 1e-2,
    ew_eta_min: float = 1e-12,
    gmres_restart: int = 40,
    gmres_maxiter: int = 50,
    cond_arnoldi_steps: int = 30,
    verbose: bool = False,
) -> NewtonResult:
    """
    Matrix-free Jacobian-Free Newton-Krylov (JFNK) solver using complex-step JVPs and
    left-preconditioned GMRES with Eisenstat-Walker adaptive forcing and Armijo backtracking.
    Strictly enforces ||F(x)||_inf < 1e-12 before setting converged=True.
    """
    tol = validate_tol(tol)
    t0 = time.perf_counter()
    x = assert_float64(x0, "x0").copy()
    dim = x.size
    history: list[float] = []
    gmres_iters_total = 0
    jvp_evals = 0
    prev_l2: float | None = None

    def _wrap_precond(p_obj: Callable[[np.ndarray], np.ndarray] | spla.LinearOperator | None) -> spla.LinearOperator | None:
        if p_obj is None:
            return None
        if isinstance(p_obj, spla.LinearOperator):
            return p_obj
        return spla.LinearOperator((dim, dim), matvec=lambda v: assert_float64(p_obj(v), "M_v"), dtype=np.float64)

    static_M = _wrap_precond(preconditioner)

    for it in range(max_iter):
        F = assert_float64(np.asarray(residual_fn(x)), "F")
        res_inf = float(np.max(np.abs(F)))
        res_l2 = float(linalg.norm(F))
        history.append(res_inf)
        if verbose:
            print(f"  [JFNK it={it:02d}] ||F||_inf = {res_inf:.3e} | jvps = {jvp_evals}")

        if not np.isfinite(res_inf):
            return NewtonResult(
                x, res_inf, False, it, float("inf"), history, time.perf_counter() - t0,
                gmres_iters_total=gmres_iters_total, jvp_evals=jvp_evals, linear_solver="jfnk_gmres",
            )

        if res_inf < tol and res_inf < STRICT_RESIDUAL_TOL:
            cond_est = _estimate_cond_arnoldi(
                lambda v, xk=x: jvp_complex_step(residual_fn, xk, v, h=h),
                dim=dim,
                k_steps=cond_arnoldi_steps,
            )
            return NewtonResult(
                x, res_inf, True, it, cond_est, history, time.perf_counter() - t0,
                gmres_iters_total=gmres_iters_total, jvp_evals=jvp_evals, linear_solver="jfnk_gmres",
            )

        if gmres_rtol is not None:
            eta = float(gmres_rtol)
        elif prev_l2 is None:
            eta = float(ew_eta_init)
        else:
            eta = min(float(ew_eta_max), max(float(ew_eta_min), 0.9 * ((res_l2 / max(prev_l2, 1e-300)) ** 2)))
            if res_inf < 1e-6:
                eta = min(eta, float(ew_eta_min))
        prev_l2 = res_l2

        M_op = _wrap_precond(preconditioner_builder(x)) if preconditioner_builder is not None else static_M

        def _matvec(v: np.ndarray, xk: np.ndarray = x) -> np.ndarray:
            nonlocal jvp_evals
            jvp_evals += 1
            return jvp_complex_step(residual_fn, xk, v, h=h)

        J_op = spla.LinearOperator((dim, dim), matvec=_matvec, dtype=np.float64)

        def _solve_gmres(rtol_val: float) -> tuple[np.ndarray, int]:
            nonlocal gmres_iters_total
            iter_cnt = 0

            def _cb(_rk: Any) -> None:
                nonlocal iter_cnt
                iter_cnt += 1

            step_vec, info = spla.gmres(
                J_op,
                -F,
                M=M_op,
                rtol=rtol_val,
                atol=0.0,
                restart=gmres_restart,
                maxiter=gmres_maxiter,
                callback=_cb,
                callback_type="pr_norm",
            )
            gmres_iters_total += iter_cnt
            return assert_float64(step_vec, "gmres_dx"), int(info)

        dx, info = _solve_gmres(eta)
        if info != 0 and eta > float(ew_eta_min):
            dx, info = _solve_gmres(float(ew_eta_min))

        if not np.all(np.isfinite(dx)):
            return NewtonResult(
                x, res_inf, False, it, float("inf"), history, time.perf_counter() - t0,
                gmres_iters_total=gmres_iters_total, jvp_evals=jvp_evals, linear_solver="jfnk_gmres",
            )

        step = 1.0
        accepted = False
        for _ in range(line_search_max):
            x_try = x + step * dx
            F_try = assert_float64(np.asarray(residual_fn(x_try)), "F_try")
            res_try_inf = float(np.max(np.abs(F_try)))
            res_try_l2 = float(linalg.norm(F_try))
            if np.isfinite(res_try_inf) and (
                res_try_inf < (1.0 - 1e-4 * step) * res_inf or res_try_l2 < (1.0 - 1e-4 * step) * res_l2
            ):
                x = x_try
                accepted = True
                break
            step *= 0.5
        if not accepted:
            x = x + step * dx

    F_final = assert_float64(np.asarray(residual_fn(x)), "F_final")
    res_final = float(np.max(np.abs(F_final)))
    history.append(res_final)
    cond_est = _estimate_cond_arnoldi(
        lambda v, xk=x: jvp_complex_step(residual_fn, xk, v, h=h),
        dim=dim,
        k_steps=cond_arnoldi_steps,
    )
    converged = bool(np.isfinite(res_final) and res_final < tol and res_final < STRICT_RESIDUAL_TOL)
    return NewtonResult(
        x, res_final, converged, max_iter, cond_est, history, time.perf_counter() - t0,
        gmres_iters_total=gmres_iters_total, jvp_evals=jvp_evals, linear_solver="jfnk_gmres",
    )


@dataclass
class DeflatedNewtonResult:
    """Structured output from Farrell-Birkisson-Funke deflated JFNK + raw verification."""

    x: np.ndarray
    raw_residual_inf: float
    raw_rel_residual_l2: float
    deflated_residual_inf: float
    converged: bool
    deflated_candidate_found: bool
    deflated_iterations: int
    raw_iterations: int
    jvp_evals: int
    gmres_iters_total: int
    jacobian_cond: float
    min_dist_to_known: float
    elapsed_sec: float
    deflated_residual_history: list[float]
    raw_residual_history: list[float]
    raw_result: NewtonResult | None = None


def deflated_jfnk_newton_solve(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    *,
    known_roots: list[np.ndarray] | None = None,
    sigma: float = 1.0,
    power: int = 2,
    deflated_tol: float = 1e-10,
    tol: float = 5e-13,
    max_iter: int = 35,
    raw_max_iter: int = 18,
    nontrivial_fn: Callable[[np.ndarray], bool] | None = None,
    preconditioner: Callable[[np.ndarray], np.ndarray] | spla.LinearOperator | None = None,
    preconditioner_builder: Callable[[np.ndarray], Callable[[np.ndarray], np.ndarray] | spla.LinearOperator | None]
    | None = None,
    gmres_restart: int = 40,
    gmres_maxiter: int = 25,
    line_search_max: int = 10,
    h: float = 1e-30,
    cond_arnoldi_steps: int = 24,
    verbose: bool = False,
) -> DeflatedNewtonResult:
    """
    Farrell-Birkisson-Funke deflated JFNK solver that shifts known roots X_k (default [0])
    out of Newton's basin via the holomorphic shifted deflation operator:
        M(X) = prod_k (1 + sigma / (||X - X_k||_2^2)^(power/2)) * F(X)
    with complex-step JVPs and rank-1 Sherman-Morrison left preconditioning.

    floating-point precision policy Rule 2 compliance:
      - If Stage 1 deflated Newton finds a nontrivial candidate with ||M(X)||_inf < deflated_tol
        (or raw ||F(X)||_inf < 1e-5), it immediately runs undeflated raw jfnk_newton_solve.
      - converged = True ONLY when the undeflated raw residual satisfies ||F(X)||_inf < tol <= 1e-12
        and remains nontrivial outside the known root balls.
    """
    tol = validate_tol(tol)
    if int(power) % 2 != 0 or int(power) < 2:
        raise ValueError(f"power must be a positive even integer for holomorphic complex-step, got {power}.")
    t0 = time.perf_counter()
    x = assert_float64(x0, "x0").copy()
    dim = x.size
    sigma_f = float(sigma)
    half_p = int(power) // 2

    roots_list = (
        [np.zeros_like(x, dtype=np.float64)]
        if known_roots is None
        else [assert_float64(r, "known_root").copy() for r in known_roots]
    )

    def _is_nontrivial(xv: np.ndarray) -> bool:
        if nontrivial_fn is not None:
            return bool(nontrivial_fn(xv))
        return min(float(np.max(np.abs(xv - xr))) for xr in roots_list) > 1e-2

    def _min_dist(xv: np.ndarray) -> float:
        return min(float(linalg.norm(xv - xr)) for xr in roots_list)

    def _eta_holomorphic(xv: np.ndarray) -> float | complex:
        eta: float | complex = 1.0 + 0.0j if np.iscomplexobj(xv) else 1.0
        for xr in roots_list:
            diff = xv - xr
            sq = np.sum(diff * diff)
            denom_val = sq if half_p == 1 else (sq ** half_p)
            eta = eta * (1.0 + sigma_f / denom_val)
        return eta

    def _eta_and_grad_real(xv: np.ndarray) -> tuple[float, np.ndarray]:
        etas: list[float] = []
        sqs: list[float] = []
        for xr in roots_list:
            diff = xv - xr
            sq = float(np.sum(diff * diff))
            denom_val = sq if half_p == 1 else (sq ** half_p)
            sqs.append(sq)
            etas.append(1.0 + sigma_f / denom_val)
        eta_tot = float(np.prod(etas))
        grad = np.zeros(dim, dtype=np.float64)
        for xr, ek, sq in zip(roots_list, etas, sqs):
            diff = xv - xr
            d_sq = float(2 * half_p) * sigma_f / (sq ** (half_p + 1))
            grad -= (eta_tot / ek) * d_sq * diff
        return eta_tot, grad

    def _M_residual(xv: np.ndarray) -> np.ndarray:
        return _eta_holomorphic(xv) * np.asarray(residual_fn(xv))

    jvp_evals = 0
    gmres_iters_total = 0
    m_hist: list[float] = []
    f_hist: list[float] = []

    best_nontriv_rel = float("inf")
    best_nontriv_x = x.copy()
    best_nontriv_raw_inf = float("inf")
    best_nontriv_m_inf = float("inf")

    candidate_found = False
    best_m_seen = float("inf")
    stagnation_count = 0
    for it in range(int(max_iter)):
        if _min_dist(x) <= 1e-10:
            break
        F_raw = assert_float64(np.asarray(residual_fn(x)), "F_raw")
        f_inf = float(np.max(np.abs(F_raw)))
        x_l2 = float(linalg.norm(x))
        f_rel = float(linalg.norm(F_raw)) / max(x_l2, 1e-30)
        eta, grad_eta = _eta_and_grad_real(x)
        M_vec = eta * F_raw
        m_inf = float(np.max(np.abs(M_vec)))
        m_hist.append(m_inf)
        f_hist.append(f_inf)

        if _is_nontrivial(x) and f_rel < best_nontriv_rel:
            best_nontriv_rel = f_rel
            best_nontriv_x = x.copy()
            best_nontriv_raw_inf = f_inf
            best_nontriv_m_inf = m_inf

        if verbose:
            print(f"  [Defl-JFNK it={it:02d}] ||M||_inf={m_inf:.3e} ||F||_inf={f_inf:.3e} rel={f_rel:.3e} dist={_min_dist(x):.3f}")

        if not (np.isfinite(m_inf) and np.isfinite(f_inf)):
            break

        if _is_nontrivial(x) and (m_inf < float(deflated_tol) or f_inf < 1e-5):
            candidate_found = True
            break

        if m_inf < 0.99 * best_m_seen:
            best_m_seen = m_inf
            stagnation_count = 0
        else:
            stagnation_count += 1
            if stagnation_count >= 5:
                break

        def _mv(v: np.ndarray, xk: np.ndarray = x) -> np.ndarray:
            nonlocal jvp_evals
            jvp_evals += 1
            return jvp_complex_step(_M_residual, xk, v, h=h)

        J_m_op = spla.LinearOperator((dim, dim), matvec=_mv, dtype=np.float64)

        M_base_raw = preconditioner_builder(x) if preconditioner_builder is not None else preconditioner
        M_sm_op: spla.LinearOperator | None = None
        if M_base_raw is not None:
            Mb = (
                M_base_raw
                if isinstance(M_base_raw, spla.LinearOperator)
                else spla.LinearOperator((dim, dim), matvec=lambda v, m=M_base_raw: assert_float64(m(v), "M_v"), dtype=np.float64)
            )
            if len(roots_list) == 1:
                y_u = (1.0 / eta) * assert_float64(Mb @ F_raw, "Mb_F")
                sm_denom = 1.0 + float(np.dot(grad_eta, y_u))

                def _sm_apply(v: np.ndarray, mb=Mb, et=eta, yu=y_u, ge=grad_eta, dn=sm_denom) -> np.ndarray:
                    z = (1.0 / et) * assert_float64(mb @ v, "Mb_v")
                    if abs(dn) > 1e-10:
                        return z - (float(np.dot(ge, z)) / dn) * yu
                    return z

                M_sm_op = spla.LinearOperator((dim, dim), matvec=_sm_apply, dtype=np.float64)
            else:
                M_sm_op = spla.LinearOperator(
                    (dim, dim),
                    matvec=lambda v, mb=Mb, et=eta: (1.0 / et) * assert_float64(mb @ v, "Mb_v"),
                    dtype=np.float64,
                )

        gmres_calls = 0

        def _gmres_cb(_rk: Any) -> None:
            nonlocal gmres_calls
            gmres_calls += 1

        gmres_rtol_k = min(1e-2, max(1e-6, 0.1 * m_inf))
        dx, _ = spla.gmres(
            J_m_op,
            -M_vec,
            M=M_sm_op,
            rtol=gmres_rtol_k,
            atol=0.0,
            restart=gmres_restart,
            maxiter=gmres_maxiter,
            callback=_gmres_cb,
            callback_type="pr_norm",
        )
        gmres_iters_total += gmres_calls
        dx = assert_float64(dx, "dx_deflated")
        if not np.all(np.isfinite(dx)) or float(np.max(np.abs(dx))) == 0.0:
            break

        step = 1.0
        accepted = False
        m_l2 = float(linalg.norm(M_vec))
        for _ in range(int(line_search_max)):
            x_try = x + step * dx
            if _min_dist(x_try) <= 1e-6:
                step *= 0.5
                continue
            M_try = assert_float64(np.asarray(_M_residual(x_try)), "M_try")
            m_try_inf = float(np.max(np.abs(M_try)))
            m_try_l2 = float(linalg.norm(M_try))
            if np.isfinite(m_try_inf) and (
                m_try_inf < (1.0 - 1e-4 * step) * m_inf or m_try_l2 < (1.0 - 1e-4 * step) * m_l2
            ):
                x = x_try
                accepted = True
                break
            step *= 0.5
        if not accepted:
            x_fallback = x + max(step, 1e-2) * dx
            if _min_dist(x_fallback) > 1e-6:
                x = x_fallback
            else:
                break

    # Final Stage 1 check
    if not candidate_found and _min_dist(x) > 1e-10:
        F_end = assert_float64(np.asarray(residual_fn(x)), "F_end")
        f_end_inf = float(np.max(np.abs(F_end)))
        f_end_rel = float(linalg.norm(F_end)) / max(float(linalg.norm(x)), 1e-30)
        m_end_inf = float(_eta_and_grad_real(x)[0]) * f_end_inf
        if _is_nontrivial(x) and f_end_rel < best_nontriv_rel:
            best_nontriv_rel = f_end_rel
            best_nontriv_x = x.copy()
            best_nontriv_raw_inf = f_end_inf
            best_nontriv_m_inf = m_end_inf
        if _is_nontrivial(x) and (m_end_inf < float(deflated_tol) or f_end_inf < 1e-5):
            candidate_found = True

    if candidate_found:
        raw_res = jfnk_newton_solve(
            residual_fn,
            x,
            tol=tol,
            max_iter=raw_max_iter,
            h=h,
            preconditioner=preconditioner,
            preconditioner_builder=preconditioner_builder,
            gmres_restart=gmres_restart,
            gmres_maxiter=gmres_maxiter,
            cond_arnoldi_steps=cond_arnoldi_steps,
            verbose=verbose,
        )
        jvp_evals += raw_res.jvp_evals
        gmres_iters_total += raw_res.gmres_iters_total
        f_raw_end = assert_float64(np.asarray(residual_fn(raw_res.x)), "f_raw_end")
        raw_rel_end = float(linalg.norm(f_raw_end)) / max(float(linalg.norm(raw_res.x)), 1e-30)
        eta_end = float(_eta_and_grad_real(raw_res.x)[0]) if _min_dist(raw_res.x) > 1e-10 else float("inf")
        dist_end = _min_dist(raw_res.x)
        ok = bool(
            raw_res.converged
            and np.isfinite(raw_res.residual_inf)
            and raw_res.residual_inf < STRICT_RESIDUAL_TOL
            and _is_nontrivial(raw_res.x)
            and dist_end > 1e-2
        )
        if not ok and np.isfinite(best_nontriv_rel):
            F_rep_s2 = assert_float64(np.asarray(residual_fn(best_nontriv_x)), "F_rep_s2")
            raw_inf_s2 = float(np.max(np.abs(F_rep_s2)))
            raw_rel_s2 = float(linalg.norm(F_rep_s2)) / max(float(linalg.norm(best_nontriv_x)), 1e-30)
            dist_s2 = _min_dist(best_nontriv_x)
            eta_s2 = float(_eta_and_grad_real(best_nontriv_x)[0]) if dist_s2 > 1e-10 else float("inf")
            return DeflatedNewtonResult(
                x=best_nontriv_x,
                raw_residual_inf=raw_inf_s2,
                raw_rel_residual_l2=raw_rel_s2,
                deflated_residual_inf=eta_s2 * raw_inf_s2,
                converged=False,
                deflated_candidate_found=True,
                deflated_iterations=len(m_hist),
                raw_iterations=int(raw_res.iterations),
                jvp_evals=jvp_evals,
                gmres_iters_total=gmres_iters_total,
                jacobian_cond=float(raw_res.jacobian_cond),
                min_dist_to_known=dist_s2,
                elapsed_sec=time.perf_counter() - t0,
                deflated_residual_history=m_hist,
                raw_residual_history=f_hist + list(raw_res.residual_history),
                raw_result=raw_res,
            )
        return DeflatedNewtonResult(
            x=raw_res.x,
            raw_residual_inf=float(raw_res.residual_inf),
            raw_rel_residual_l2=raw_rel_end,
            deflated_residual_inf=eta_end * float(raw_res.residual_inf),
            converged=ok,
            deflated_candidate_found=True,
            deflated_iterations=len(m_hist),
            raw_iterations=int(raw_res.iterations),
            jvp_evals=jvp_evals,
            gmres_iters_total=gmres_iters_total,
            jacobian_cond=float(raw_res.jacobian_cond),
            min_dist_to_known=dist_end,
            elapsed_sec=time.perf_counter() - t0,
            deflated_residual_history=m_hist,
            raw_residual_history=f_hist + list(raw_res.residual_history),
            raw_result=raw_res,
        )

    # No candidate triggered raw gate -> return best nontrivial iterate along deflated path (converged=False)
    x_rep = best_nontriv_x if np.isfinite(best_nontriv_rel) else x
    F_rep = assert_float64(np.asarray(residual_fn(x_rep)), "F_rep")
    raw_inf_rep = float(np.max(np.abs(F_rep)))
    raw_rel_rep = float(linalg.norm(F_rep)) / max(float(linalg.norm(x_rep)), 1e-30)
    m_inf_rep = float(_eta_and_grad_real(x_rep)[0]) * raw_inf_rep if _min_dist(x_rep) > 1e-10 else float("inf")
    cond_rep = _estimate_cond_arnoldi(
        lambda v, xk=x_rep: jvp_complex_step(residual_fn, xk, v, h=h),
        dim=dim,
        k_steps=cond_arnoldi_steps,
    )
    return DeflatedNewtonResult(
        x=x_rep,
        raw_residual_inf=raw_inf_rep,
        raw_rel_residual_l2=raw_rel_rep,
        deflated_residual_inf=m_inf_rep,
        converged=False,
        deflated_candidate_found=False,
        deflated_iterations=len(m_hist),
        raw_iterations=0,
        jvp_evals=jvp_evals,
        gmres_iters_total=gmres_iters_total,
        jacobian_cond=cond_rep,
        min_dist_to_known=_min_dist(x_rep),
        elapsed_sec=time.perf_counter() - t0,
        deflated_residual_history=m_hist,
        raw_residual_history=f_hist,
        raw_result=None,
    )


def damped_newton_solve(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    tol: float = 1e-13,
    max_iter: int = 25,
    h: float = 1e-30,
    line_search_max: int = 12,
    jacobian_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    verbose: bool = False,
) -> NewtonResult:
    """
    Damped Newton-Raphson solver with complex-step Jacobian and backtracking line search.
    Strictly enforces ||F(x)||_inf < 1e-12 before setting converged=True.
    """
    tol = validate_tol(tol)
    t0 = time.perf_counter()
    x = assert_float64(x0, "x0").copy()
    history: list[float] = []
    J_last: np.ndarray | None = None
    jac_builder = jacobian_fn if jacobian_fn is not None else (lambda v: complex_step_jacobian(residual_fn, v, h=h))

    for it in range(max_iter):
        F = assert_float64(np.asarray(residual_fn(x)), "F")
        res_inf = float(np.max(np.abs(F)))
        history.append(res_inf)
        if verbose:
            print(f"  [Newton it={it:02d}] ||F||_inf = {res_inf:.3e}")

        if not np.isfinite(res_inf):
            jcond = float(np.linalg.cond(J_last)) if J_last is not None else float("inf")
            return NewtonResult(x, res_inf, False, it, jcond, history, time.perf_counter() - t0)

        if res_inf < tol and res_inf < STRICT_RESIDUAL_TOL:
            J_last = jac_builder(x)
            jcond = float(np.linalg.cond(J_last))
            return NewtonResult(x, res_inf, True, it, jcond, history, time.perf_counter() - t0)

        J_last = jac_builder(x)
        try:
            dx = linalg.solve(J_last, -F)
        except linalg.LinAlgError:
            jcond = float("inf")
            return NewtonResult(x, res_inf, False, it, jcond, history, time.perf_counter() - t0)

        if not np.all(np.isfinite(dx)):
            jcond = float(np.linalg.cond(J_last))
            return NewtonResult(x, res_inf, False, it, jcond, history, time.perf_counter() - t0)

        res_l2 = float(linalg.norm(F))
        step = 1.0
        accepted = False
        for _ in range(line_search_max):
            x_try = x + step * dx
            F_try = assert_float64(np.asarray(residual_fn(x_try)), "F_try")
            res_try_inf = float(np.max(np.abs(F_try)))
            res_try_l2 = float(linalg.norm(F_try))
            if np.isfinite(res_try_inf) and (
                res_try_inf < (1.0 - 1e-4 * step) * res_inf or res_try_l2 < (1.0 - 1e-4 * step) * res_l2
            ):
                x = x_try
                accepted = True
                break
            step *= 0.5
        if not accepted:
            x = x + step * dx

    F_final = assert_float64(np.asarray(residual_fn(x)), "F_final")
    res_final = float(np.max(np.abs(F_final)))
    history.append(res_final)
    J_last = jac_builder(x)
    jcond = float(np.linalg.cond(J_last))
    converged = bool(np.isfinite(res_final) and res_final < tol and res_final < STRICT_RESIDUAL_TOL)
    return NewtonResult(x, res_final, converged, max_iter, jcond, history, time.perf_counter() - t0)


def _compute_tangent(
    residual_param_fn: Callable[[np.ndarray, float | complex], np.ndarray],
    x: np.ndarray,
    p: float,
    prev_tangent: np.ndarray | None,
    h: float = 1e-30,
) -> np.ndarray:
    """Compute unit tangent tau in ker([J_x, J_p]) oriented consistently with prev_tangent."""
    n = x.size
    z = np.concatenate([x, np.array([p], dtype=np.float64)])
    J_aug = np.empty((n, n + 1), dtype=np.float64)
    zc = z.astype(np.complex128)
    for col in range(n + 1):
        zc[col] += 1j * h
        fc = np.asarray(residual_param_fn(zc[:n], zc[n]))
        assert_core_dtype(fc, "residual_param_fn")
        J_aug[:, col] = fc.imag / h
        zc[col] = z[col]

    _, _, Vt = linalg.svd(J_aug, full_matrices=True)
    tau = Vt[-1, :].astype(np.float64)
    tau /= linalg.norm(tau)
    if prev_tangent is not None:
        if float(np.dot(tau, prev_tangent)) < 0.0:
            tau = -tau
    elif tau[-1] < 0.0:
        tau = -tau
    return tau


def pseudo_arclength_continue(
    residual_param_fn: Callable[[np.ndarray, float | complex], np.ndarray],
    x0: np.ndarray,
    p0: float,
    p_target: float,
    ds_init: float = 0.02,
    ds_min: float = 1e-4,
    ds_max: float = 0.05,
    max_steps: int = 200,
    tol: float = 1e-13,
    h: float = 1e-30,
) -> list[ContinuationPoint]:
    """
    Keller pseudo-arclength continuation for F(x, p) = 0 from p0 toward p_target.
    Every accepted continuation point is verified to satisfy ||F(x, p)||_inf < 1e-12.
    """
    tol = validate_tol(tol)
    x0 = assert_float64(x0, "x0")
    p0 = float(p0)
    p_target = float(p_target)
    direction = 1.0 if p_target >= p0 else -1.0

    # Correct initial point strictly.
    res0 = damped_newton_solve(lambda x: residual_param_fn(x, p0), x0, tol=tol, h=h)
    if not res0.converged:
        raise RuntimeError(f"Initial point p0={p0} failed to converge: ||F||_inf={res0.residual_inf:.3e}.")

    tau = _compute_tangent(residual_param_fn, res0.x, p0, prev_tangent=None, h=h)
    if direction * tau[-1] < 0.0:
        tau = -tau

    branch: list[ContinuationPoint] = [
        ContinuationPoint(
            p=p0,
            x=res0.x.copy(),
            residual_inf=res0.residual_inf,
            converged=True,
            jacobian_cond=res0.jacobian_cond,
            iterations=res0.iterations,
            tangent=tau.copy(),
        )
    ]

    ds = float(ds_init)
    z_cur = np.concatenate([res0.x, np.array([p0], dtype=np.float64)])
    n = x0.size

    for _ in range(max_steps):
        p_cur = float(z_cur[-1])
        if (direction > 0.0 and p_cur >= p_target - 1e-14) or (direction < 0.0 and p_cur <= p_target + 1e-14):
            break

        # Cap step if it would overshoot p_target markedly; finish by anchoring p_target cleanly.
        rem_p = abs(p_target - p_cur)
        if abs(tau[-1]) > 1e-12 and ds * abs(tau[-1]) > rem_p:
            # Direct solve at exact p_target using linear tangent predictor.
            p_next = p_target
            x_pred = z_cur[:n] + ((p_next - p_cur) / tau[-1]) * tau[:n]
            pin_res = damped_newton_solve(lambda x, pp=p_next: residual_param_fn(x, pp), x_pred, tol=tol, h=h)
            if pin_res.converged:
                tau_new = _compute_tangent(residual_param_fn, pin_res.x, p_next, prev_tangent=tau, h=h)
                branch.append(
                    ContinuationPoint(
                        p=p_next,
                        x=pin_res.x.copy(),
                        residual_inf=pin_res.residual_inf,
                        converged=True,
                        jacobian_cond=pin_res.jacobian_cond,
                        iterations=pin_res.iterations,
                        tangent=tau_new.copy(),
                    )
                )
                break

        accepted = False
        while ds >= ds_min:
            z_pred = z_cur + ds * tau

            def aug_residual(z: np.ndarray, zp: np.ndarray = z_pred, tvec: np.ndarray = tau) -> np.ndarray:
                f_val = np.asarray(residual_param_fn(z[:n], z[n]))
                arc_val = np.dot(tvec, z - zp)
                return np.concatenate([f_val, [arc_val]])

            sol = damped_newton_solve(aug_residual, z_pred, tol=tol, max_iter=15, h=h)
            if sol.converged:
                # Re-verify PDE residual strictly by itself.
                f_only = assert_float64(np.asarray(residual_param_fn(sol.x[:n], float(sol.x[n]))), "f_only")
                f_res_inf = float(np.max(np.abs(f_only)))
                if f_res_inf < tol and f_res_inf < STRICT_RESIDUAL_TOL:
                    z_cur = sol.x.copy()
                    tau = _compute_tangent(residual_param_fn, z_cur[:n], float(z_cur[n]), prev_tangent=tau, h=h)
                    branch.append(
                        ContinuationPoint(
                            p=float(z_cur[n]),
                            x=z_cur[:n].copy(),
                            residual_inf=f_res_inf,
                            converged=True,
                            jacobian_cond=sol.jacobian_cond,
                            iterations=sol.iterations,
                            tangent=tau.copy(),
                        )
                    )
                    if sol.iterations <= 4:
                        ds = min(ds * 1.25, ds_max)
                    accepted = True
                    break
            ds *= 0.5

        if not accepted:
            break

    return branch


def solve_monitor_root(
    residual_param_fn: Callable[[np.ndarray, float | complex], np.ndarray],
    monitor_fn: Callable[[np.ndarray, float | complex], float | complex],
    x_init: np.ndarray,
    p_init: float,
    tol: float = 1e-13,
    max_iter: int = 25,
    h: float = 1e-30,
) -> NewtonResult:
    """
    Solve the augmented root-finding system [F(x, p) = 0, monitor(x, p) = 0]
    simultaneously for (x, p) via damped Newton with complex-step Jacobian.
    """
    tol = validate_tol(tol)
    x_init = assert_float64(x_init, "x_init")
    z0 = np.concatenate([x_init, np.array([float(p_init)], dtype=np.float64)])
    n = x_init.size

    def aug_fn(z: np.ndarray) -> np.ndarray:
        f_val = np.asarray(residual_param_fn(z[:n], z[n]))
        m_val = monitor_fn(z[:n], z[n])
        return np.concatenate([f_val, [m_val]])

    return damped_newton_solve(aug_fn, z0, tol=tol, max_iter=max_iter, h=h)


@dataclass
class SpectrumResult:
    """Structured output from matrix-free jfnk_leading_spectrum."""

    eigenvalues: np.ndarray
    eigenvectors: np.ndarray | None
    morse_index: int
    neutral_count: int
    sigma: float | None
    gmres_solves: int
    jvp_evals: int
    elapsed_sec: float
    tail_ratios: np.ndarray | None = None
    resolved_mask: np.ndarray | None = None
    resolved_morse_index: int | None = None
    tail_threshold: float = 0.05


def _build_bordered_preconditioner(
    M_base: Callable[[np.ndarray], np.ndarray] | spla.LinearOperator | None,
    f_p: np.ndarray,
    tau_x: np.ndarray,
    tau_p: float,
) -> spla.LinearOperator | None:
    """
    Build exact 1-rank Schur-complement bordered preconditioner for:
        [ A    f_p  ] [ dx ] = [ rx ]
        [ tx^T tp   ] [ dp ]   [ rp ]
    where M_base approximates A^{-1}.
    """
    if M_base is None:
        return None
    n = f_p.size
    dim = n + 1
    M_op = (
        M_base
        if isinstance(M_base, spla.LinearOperator)
        else spla.LinearOperator((n, n), matvec=lambda v: assert_float64(M_base(v), "M_v"), dtype=np.float64)
    )
    w = assert_float64(M_op @ f_p, "M_fp")
    schur = float(tau_p) - float(np.dot(tau_x, w))

    def _apply_bordered(v: np.ndarray) -> np.ndarray:
        v = assert_float64(v, "v_bordered")
        rx = v[:n]
        rp = float(v[n])
        y = assert_float64(M_op @ rx, "M_rx")
        if abs(schur) > 1e-12:
            dp = (rp - float(np.dot(tau_x, y))) / schur
            dx = y - dp * w
        else:
            dp = rp
            dx = y
        return np.concatenate([dx, np.array([dp], dtype=np.float64)])

    return spla.LinearOperator((dim, dim), matvec=_apply_bordered, dtype=np.float64)


def _jfnk_tangent(
    residual_param_fn: Callable[[np.ndarray, float | complex], np.ndarray],
    x: np.ndarray,
    p: float,
    prev_tangent: np.ndarray | None,
    M_base: Callable[[np.ndarray], np.ndarray] | spla.LinearOperator | None,
    direction: float,
    h: float = 1e-30,
    gmres_restart: int = 40,
    gmres_maxiter: int = 50,
) -> np.ndarray:
    """Compute matrix-free unit tangent tau in ker([J_x, J_p]) using complex-step + preconditioned GMRES."""
    n = x.size
    p_c = complex(p, h)
    fp_c = np.asarray(residual_param_fn(x.astype(np.complex128), p_c))
    assert_core_dtype(fp_c, "fp_c")
    if fp_c.dtype != np.complex128:
        raise TypeError(f"Complex-step residual_param_fn must return complex128, got {fp_c.dtype}.")
    f_p = (fp_c.imag / h).astype(np.float64)

    if prev_tangent is None:
        J_x_op = spla.LinearOperator(
            (n, n),
            matvec=lambda v: jvp_complex_step(lambda xx: residual_param_fn(xx, p), x, v, h=h),
            dtype=np.float64,
        )
        t_x, info = spla.gmres(J_x_op, -f_p, M=M_base, rtol=1e-11, atol=0.0, restart=gmres_restart, maxiter=gmres_maxiter)
        if info == 0 and np.all(np.isfinite(t_x)):
            tau = np.concatenate([t_x, np.array([1.0], dtype=np.float64)])
            tau /= float(linalg.norm(tau))
            if direction * tau[-1] < 0.0:
                tau = -tau
            return tau

    # General bordered tangent solve (handles folds cleanly as well)
    prev_t = (
        prev_tangent
        if prev_tangent is not None
        else np.concatenate([np.zeros(n, dtype=np.float64), np.array([direction], dtype=np.float64)])
    )
    tau_x_ref = prev_t[:n]
    tau_p_ref = float(prev_t[n])

    def _aug_mv(v: np.ndarray) -> np.ndarray:
        vx = v[:n]
        vp = float(v[n])
        jxv = jvp_complex_step(lambda xx: residual_param_fn(xx, p), x, vx, h=h)
        top = jxv + vp * f_p
        bot = float(np.dot(tau_x_ref, vx)) + tau_p_ref * vp
        return np.concatenate([top, np.array([bot], dtype=np.float64)])

    aug_op = spla.LinearOperator((n + 1, n + 1), matvec=_aug_mv, dtype=np.float64)
    rhs = np.zeros(n + 1, dtype=np.float64)
    rhs[-1] = 1.0
    M_bord = _build_bordered_preconditioner(M_base, f_p, tau_x_ref, tau_p_ref)
    tau_raw, _ = spla.gmres(aug_op, rhs, M=M_bord, rtol=1e-11, atol=0.0, restart=gmres_restart, maxiter=gmres_maxiter)
    tau = assert_float64(tau_raw, "tau_raw")
    tau /= float(linalg.norm(tau))
    if prev_tangent is not None:
        if float(np.dot(tau, prev_tangent)) < 0.0:
            tau = -tau
    elif direction * tau[-1] < 0.0:
        tau = -tau
    return tau


def jfnk_pseudo_arclength_continue(
    residual_param_fn: Callable[[np.ndarray, float | complex], np.ndarray],
    x0: np.ndarray,
    p0: float,
    p_target: float,
    *,
    preconditioner_builder: Callable[[np.ndarray, float], Callable[[np.ndarray], np.ndarray] | spla.LinearOperator | None]
    | None = None,
    ds_init: float = 0.05,
    ds_min: float = 1e-4,
    ds_max: float = 0.25,
    max_steps: int = 100,
    tol: float = 1e-13,
    h: float = 1e-30,
    gmres_restart: int = 40,
    gmres_maxiter: int = 50,
    verbose: bool = False,
) -> list[ContinuationPoint]:
    """
    Matrix-free Keller pseudo-arclength continuation using bordered preconditioned GMRES
    and complex-step JVPs. Every accepted point strictly satisfies ||F(x, p)||_inf < 1e-12.
    """
    tol = validate_tol(tol)
    x0 = assert_float64(x0, "x0")
    p0 = float(p0)
    p_target = float(p_target)
    direction = 1.0 if p_target >= p0 else -1.0
    n = x0.size

    def _get_M(xv: np.ndarray, pv: float) -> spla.LinearOperator | None:
        if preconditioner_builder is None:
            return None
        M_raw = preconditioner_builder(xv, pv)
        if M_raw is None:
            return None
        if isinstance(M_raw, spla.LinearOperator):
            return M_raw
        return spla.LinearOperator((n, n), matvec=lambda v: assert_float64(M_raw(v), "M_v"), dtype=np.float64)

    res0 = jfnk_newton_solve(
        lambda x: residual_param_fn(x, p0),
        x0,
        tol=tol,
        h=h,
        preconditioner=_get_M(x0, p0),
        gmres_restart=gmres_restart,
        gmres_maxiter=gmres_maxiter,
        verbose=verbose,
    )
    if not res0.converged:
        raise RuntimeError(f"Initial point p0={p0} failed to converge in JFNK: ||F||_inf={res0.residual_inf:.3e}.")

    M0 = _get_M(res0.x, p0)
    tau = _jfnk_tangent(
        residual_param_fn, res0.x, p0, None, M0, direction, h=h, gmres_restart=gmres_restart, gmres_maxiter=gmres_maxiter
    )

    branch: list[ContinuationPoint] = [
        ContinuationPoint(
            p=p0,
            x=res0.x.copy(),
            residual_inf=res0.residual_inf,
            converged=True,
            jacobian_cond=res0.jacobian_cond,
            iterations=res0.iterations,
            tangent=tau.copy(),
        )
    ]
    if verbose:
        print(f"[JFNK-Cont] p={p0:.6f} ||F||_inf={res0.residual_inf:.2e} tau_p={tau[-1]:+.4f}")

    ds = float(ds_init)
    z_cur = np.concatenate([res0.x, np.array([p0], dtype=np.float64)])

    for _ in range(max_steps):
        p_cur = float(z_cur[-1])
        if (direction > 0.0 and p_cur >= p_target - 1e-14) or (direction < 0.0 and p_cur <= p_target + 1e-14):
            break

        rem_p = abs(p_target - p_cur)
        if abs(tau[-1]) > 1e-12 and ds * abs(tau[-1]) > rem_p:
            p_next = p_target
            x_pred = z_cur[:n] + ((p_next - p_cur) / tau[-1]) * tau[:n]
            pin_res = jfnk_newton_solve(
                lambda x, pp=p_next: residual_param_fn(x, pp),
                x_pred,
                tol=tol,
                h=h,
                preconditioner=_get_M(x_pred, p_next),
                gmres_restart=gmres_restart,
                gmres_maxiter=gmres_maxiter,
            )
            if pin_res.converged:
                tau_new = _jfnk_tangent(
                    residual_param_fn, pin_res.x, p_next, tau, _get_M(pin_res.x, p_next), direction,
                    h=h, gmres_restart=gmres_restart, gmres_maxiter=gmres_maxiter,
                )
                branch.append(
                    ContinuationPoint(
                        p=p_next,
                        x=pin_res.x.copy(),
                        residual_inf=pin_res.residual_inf,
                        converged=True,
                        jacobian_cond=pin_res.jacobian_cond,
                        iterations=pin_res.iterations,
                        tangent=tau_new.copy(),
                    )
                )
                if verbose:
                    print(f"[JFNK-Cont] p={p_next:.6f} (anchored) ||F||_inf={pin_res.residual_inf:.2e}")
                break

        accepted = False
        while ds >= ds_min:
            z_pred = z_cur + ds * tau

            def _aug_res(z: np.ndarray, zp: np.ndarray = z_pred, tvec: np.ndarray = tau) -> np.ndarray:
                f_val = np.asarray(residual_param_fn(z[:n], z[n]))
                arc_val = np.dot(tvec, z - zp)
                return np.concatenate([f_val, [arc_val]])

            def _aug_precond_builder(z_cur_it: np.ndarray) -> spla.LinearOperator | None:
                xz = z_cur_it[:n]
                pz = float(z_cur_it[n])
                M_b = _get_M(xz, pz)
                if M_b is None:
                    return None
                fp_it = (np.asarray(residual_param_fn(xz.astype(np.complex128), complex(pz, h))).imag / h).astype(
                    np.float64
                )
                return _build_bordered_preconditioner(M_b, fp_it, tau[:n], float(tau[n]))

            sol = jfnk_newton_solve(
                _aug_res,
                z_pred,
                tol=tol,
                max_iter=15,
                h=h,
                preconditioner_builder=_aug_precond_builder if preconditioner_builder is not None else None,
                gmres_restart=gmres_restart,
                gmres_maxiter=gmres_maxiter,
            )
            if sol.converged:
                p_new = float(sol.x[n])
                x_new = sol.x[:n]
                f_only = assert_float64(np.asarray(residual_param_fn(x_new, p_new)), "f_only")
                f_res_inf = float(np.max(np.abs(f_only)))
                if f_res_inf < tol and f_res_inf < STRICT_RESIDUAL_TOL:
                    z_cur = sol.x.copy()
                    tau = _jfnk_tangent(
                        residual_param_fn, x_new, p_new, tau, _get_M(x_new, p_new), direction,
                        h=h, gmres_restart=gmres_restart, gmres_maxiter=gmres_maxiter,
                    )
                    branch.append(
                        ContinuationPoint(
                            p=p_new,
                            x=x_new.copy(),
                            residual_inf=f_res_inf,
                            converged=True,
                            jacobian_cond=sol.jacobian_cond,
                            iterations=sol.iterations,
                            tangent=tau.copy(),
                        )
                    )
                    if verbose:
                        print(f"[JFNK-Cont] p={p_new:.6f} ||F||_inf={f_res_inf:.2e} ds={ds:.3f} jvps={sol.jvp_evals}")
                    if sol.iterations <= 4:
                        ds = min(ds * 1.25, ds_max)
                    accepted = True
                    break
            ds *= 0.5

        if not accepted:
            break

    return branch


def jfnk_leading_spectrum(
    residual_fn: Callable[[np.ndarray], np.ndarray],
    x_star: np.ndarray,
    k: int = 6,
    *,
    sigma: float | None = 1.5,
    preconditioner_shifted: Callable[[np.ndarray], np.ndarray] | spla.LinearOperator | None = None,
    sign: float = -1.0,
    k_oversample: int = 4,
    ncv: int | None = None,
    gmres_rtol: float = 1e-12,
    gmres_restart: int = 40,
    gmres_maxiter: int = 50,
    eigs_tol: float = 1e-10,
    zero_tol: float = 1e-5,
    h: float = 1e-30,
    return_eigenvectors: bool = True,
    ops_r: FoldedChebOps | None = None,
    ops_z: FoldedChebOps | None = None,
    u1_z_parity: Literal["odd", "even"] = "odd",
    tail_ratio_fn: Callable[[np.ndarray], float] | None = None,
    tail_fraction: float = 0.25,
    tail_threshold: float = 0.05,
) -> SpectrumResult:
    """
    Compute the leading k rightmost-real eigenvalues (and Morse index) of the
    linearized evolution operator L = sign * J(x_star) (default sign=-1.0 for
    du/dtau = -F(u)) without assembling any dense Jacobian matrix.

    When ops_r and ops_z (or a custom tail_ratio_fn) are provided, evaluates each
    eigenvector's 2D Chebyshev coefficient tail-energy ratio (outer tail_fraction
    of modes) and reports resolved_morse_index counting only resolved discrete
    unstable modes with tail_ratio < tail_threshold.

    Uses shift-invert ARPACK (scipy.sparse.linalg.eigs with preconditioned GMRES
    inside OPinv) when sigma is not None, or direct ARPACK which='LR' if sigma is None.
    """
    t0 = time.perf_counter()
    x_star = assert_float64(x_star, "x_star")
    dim = x_star.size
    sign_f = float(sign)
    jvp_evals = 0
    gmres_solves = 0
    compute_tail = tail_ratio_fn is not None or (ops_r is not None and ops_z is not None)
    need_vecs = bool(return_eigenvectors or compute_tail)

    def _l_mv(v: np.ndarray) -> np.ndarray:
        nonlocal jvp_evals
        jvp_evals += 1
        return sign_f * jvp_complex_step(residual_fn, x_star, v, h=h)

    L_op = spla.LinearOperator((dim, dim), matvec=_l_mv, dtype=np.float64)
    k_ask = min(dim - 2, max(1, int(k) + max(0, int(k_oversample))))
    ncv_use = min(dim, max(2 * k_ask + 2, 28)) if ncv is None else min(dim, int(ncv))

    if sigma is not None:
        sigma_f = float(sigma)
        # Solve (sign * J - sigma * I) w = v  <=>  (J - (sigma / sign) * I) w = (1 / sign) * v
        def _shifted_mv(v: np.ndarray) -> np.ndarray:
            return _l_mv(v) - sigma_f * v

        A_shift = spla.LinearOperator((dim, dim), matvec=_shifted_mv, dtype=np.float64)

        def _opinv_mv(v: np.ndarray) -> np.ndarray:
            nonlocal gmres_solves
            gmres_solves += 1
            # When sign_f == -1.0, (L - sigma I) = -(J + sigma I), so preconditioner_shifted
            # approximates (J + sigma I)^{-1} => pass sign_f * M_shifted so M * (L - sigma I) ~ +I!
            M_op = None
            if preconditioner_shifted is not None:
                if isinstance(preconditioner_shifted, spla.LinearOperator):
                    M_op = spla.LinearOperator(
                        (dim, dim), matvec=lambda u: sign_f * (preconditioner_shifted @ u), dtype=np.float64
                    )
                else:
                    M_op = spla.LinearOperator(
                        (dim, dim), matvec=lambda u: sign_f * preconditioner_shifted(u), dtype=np.float64
                    )
            w, _ = spla.gmres(
                A_shift, v, M=M_op, rtol=float(gmres_rtol), atol=0.0, restart=gmres_restart, maxiter=gmres_maxiter
            )
            return assert_float64(w, "opinv_w")

        OPinv = spla.LinearOperator((dim, dim), matvec=_opinv_mv, dtype=np.float64)
        eigs_out = spla.eigs(
            L_op,
            k=k_ask,
            sigma=sigma_f,
            OPinv=OPinv,
            which="LM",
            ncv=ncv_use,
            tol=float(eigs_tol),
            return_eigenvectors=need_vecs,
        )
    else:
        eigs_out = spla.eigs(
            L_op,
            k=k_ask,
            which="LR",
            ncv=ncv_use,
            tol=float(eigs_tol),
            return_eigenvectors=need_vecs,
        )

    if need_vecs:
        vals_raw, vecs_raw = eigs_out
    else:
        vals_raw, vecs_raw = eigs_out, None

    order = np.argsort(vals_raw.real)[::-1]
    vals_sorted = vals_raw[order]
    morse_idx = int(np.sum(vals_sorted.real > float(zero_tol)))
    neutral_cnt = int(np.sum(np.abs(vals_sorted.real) <= float(zero_tol)))

    k_ret = min(int(k), vals_sorted.size)
    vals_ret = vals_sorted[:k_ret].astype(np.complex128)
    vecs_ret = (
        vecs_raw[:, order[:k_ret]].astype(np.complex128)
        if (return_eigenvectors and vecs_raw is not None)
        else None
    )

    tail_ratios_ret: np.ndarray | None = None
    resolved_mask_ret: np.ndarray | None = None
    resolved_morse_idx: int | None = None
    if compute_tail and vecs_raw is not None:
        vecs_sorted_all = vecs_raw[:, order].astype(np.complex128)
        if tail_ratio_fn is not None:
            all_tails = np.array(
                [float(tail_ratio_fn(vecs_sorted_all[:, idx])) for idx in range(vals_sorted.size)],
                dtype=np.float64,
            )
        else:
            assert ops_r is not None and ops_z is not None
            Cr_e, _ = folded_cheb_dct_matrices(ops_r)
            Cz_e, Cz_o = folded_cheb_dct_matrices(ops_z)
            cached = (Cr_e, Cz_e, Cz_o)
            all_tails = np.array(
                [
                    state_vector_tail_ratio(
                        vecs_sorted_all[:, idx],
                        ops_r,
                        ops_z,
                        u1_z_parity=u1_z_parity,
                        tail_fraction=tail_fraction,
                        _cached_mats=cached,
                    )
                    for idx in range(vals_sorted.size)
                ],
                dtype=np.float64,
            )
        thresh = float(tail_threshold)
        resolved_morse_idx = int(np.sum((vals_sorted.real > float(zero_tol)) & (all_tails < thresh)))
        tail_ratios_ret = all_tails[:k_ret]
        resolved_mask_ret = tail_ratios_ret < thresh

    return SpectrumResult(
        eigenvalues=vals_ret,
        eigenvectors=vecs_ret,
        morse_index=morse_idx,
        neutral_count=neutral_cnt,
        sigma=float(sigma) if sigma is not None else None,
        gmres_solves=gmres_solves,
        jvp_evals=jvp_evals,
        elapsed_sec=time.perf_counter() - t0,
        tail_ratios=tail_ratios_ret,
        resolved_mask=resolved_mask_ret,
        resolved_morse_index=resolved_morse_idx,
        tail_threshold=float(tail_threshold),
    )


def fgmres_solve(
    matvec_J: Callable[[np.ndarray], np.ndarray],
    matvec_M: Callable[[np.ndarray], np.ndarray],
    b: np.ndarray,
    *,
    rtol: float = 1e-11,
    max_k: int = 80,
) -> tuple[np.ndarray, int, float]:
    """
    Twice-reorthogonalized Modified Gram-Schmidt Flexible GMRES (FGMRES) solving
        J x = b
    with right preconditioner M (storing Z[:, k] = M(V[:, k]) and returning x = Z y).
    Avoids SciPy restarted-GMRES false breakdown on O(10^8)-conditioned fractional blocks.
    """
    b_arr = assert_float64(b, "b")
    n = b_arr.size
    beta = float(linalg.norm(b_arr))
    if beta == 0.0:
        return np.zeros(n, dtype=np.float64), 0, 0.0

    V = np.zeros((n, max_k + 1), dtype=np.float64)
    Z = np.zeros((n, max_k), dtype=np.float64)
    H = np.zeros((max_k + 1, max_k), dtype=np.float64)
    V[:, 0] = b_arr / beta
    e1 = np.zeros(max_k + 1, dtype=np.float64)
    e1[0] = beta
    rel = 1.0
    k_done = 0

    for k in range(max_k):
        k_done = k + 1
        Z[:, k] = matvec_M(V[:, k])
        w = matvec_J(Z[:, k])
        for _ in range(2):
            for j in range(k + 1):
                hij = float(np.dot(V[:, j], w))
                H[j, k] += hij
                w -= hij * V[:, j]
        h_next = float(linalg.norm(w))
        H[k + 1, k] = h_next
        if h_next > 1e-15:
            V[:, k + 1] = w / h_next
        y, _, _, _ = linalg.lstsq(H[: k + 2, : k + 1], e1[: k + 2])
        rel = float(linalg.norm(e1[: k + 2] - H[: k + 2, : k + 1] @ y)) / beta
        if rel <= rtol or h_next <= 1e-15:
            return (Z[:, : k + 1] @ y).astype(np.float64), k_done, rel

    y, _, _, _ = linalg.lstsq(H[: max_k + 1, :max_k], e1[: max_k + 1])
    return (Z[:, :max_k] @ y).astype(np.float64), k_done, rel




def fgmres_solve_general(
    matvec_J: Callable[[np.ndarray], np.ndarray],
    matvec_M: Callable[[np.ndarray], np.ndarray],
    b: np.ndarray,
    *,
    rtol: float = 1e-9,
    max_k: int = 90,
) -> tuple[np.ndarray, int, float]:
    """
    Twice-reorthogonalized Modified Gram-Schmidt Flexible GMRES (FGMRES) solving
        J x = b
    with right preconditioner M for both float64 and complex128 systems.
    """
    b_arr = assert_core_dtype(b, "b")
    dt = np.complex128 if np.iscomplexobj(b_arr) else np.float64
    b_arr = b_arr.astype(dt, copy=False)
    n = b_arr.size
    beta = float(linalg.norm(b_arr))
    if beta == 0.0:
        return np.zeros(n, dtype=dt), 0, 0.0

    V = np.zeros((n, max_k + 1), dtype=dt)
    Z = np.zeros((n, max_k), dtype=dt)
    H = np.zeros((max_k + 1, max_k), dtype=dt)
    V[:, 0] = b_arr / beta
    e1 = np.zeros(max_k + 1, dtype=dt)
    e1[0] = beta
    rel = 1.0
    k_done = 0

    for k in range(max_k):
        z_k = np.asarray(matvec_M(V[:, k]), dtype=dt)
        Z[:, k] = z_k
        w = np.asarray(matvec_J(z_k), dtype=dt)
        for _pass in range(2):
            for i in range(k + 1):
                h_ik = np.vdot(V[:, i], w)
                H[i, k] += h_ik
                w = w - h_ik * V[:, i]
        h_next = float(linalg.norm(w))
        H[k + 1, k] = h_next
        if h_next > 1e-30:
            V[:, k + 1] = w / h_next
        y, _, _, _ = linalg.lstsq(H[: k + 2, : k + 1], e1[: k + 2], check_finite=False)
        res_est = float(linalg.norm(H[: k + 2, : k + 1] @ y - e1[: k + 2]))
        rel = res_est / beta
        k_done = k + 1
        if rel <= rtol or h_next <= 1e-30:
            return (Z[:, :k_done] @ y).astype(dt), k_done, float(rel)

    y, _, _, _ = linalg.lstsq(H[: max_k + 1, :max_k], e1[: max_k + 1], check_finite=False)
    return (Z[:, :max_k] @ y).astype(dt), k_done, float(rel)



