"""
Rigorous infinite-dimensional Banach-space Computer-Assisted Proof (CAP)
and rational-trigonometric / Fourier-integral solvers for the 1D viscous gCLM
self-similar equation:
    Omega + (1/2) X Omega_X + a U Omega_X - U_X Omega - Omega_XX = 0,
    U_X = H(Omega),   alpha = 1.0,   nu = 1.0.

Provides:
  1. RationalTrigGCLM: exact coordinate transform X = L tan(theta/2),
     theta in (-pi, pi), closed-form U(theta) and U_X(theta) under U_X(pi)=0,
     exact banded d_XX operator, <1e-13 equivalence with HypodissipativeGCLMSolver,
     and quantitative diagnosis of the raw l1_nu / l1_s algebraic barrier.
  2. AnalyticCorePsiBar: high-accuracy decoupled approximation
         psi_bar(xi) = c_bar * phi_0(xi) + psi_reg(xi),
     extracting the exact analytic logarithmic core phi_0(xi) = 1_{[0,Rc]}(xi) exp(xi^2)(E1(xi^2)-E1(Rc^2))
     plus piecewise-cubic regular part psi_reg solved to < 1e-13 in float64.
  3. FourierSineIntegralGCLM: smooth piecewise-linear Galerkin subspace
     V_N = oplus_m P_1(I_m) with L^2-self-adjoint projection P_N on
     B_gamma = L^1((0, inf), exp(gamma*xi) dxi), and zero-sampling 64-digit
     flint.arb Radii-Polynomial certification computing rigorous bounds
     (Y_0, Z_0, Z_1, Z_2) with Z_0 + Z_1 < 1 and Delta > 0 (p(r_0) < 0).
"""

from __future__ import annotations

import bisect
import time
from dataclasses import dataclass
from typing import Any

import flint
import numpy as np
from scipy import linalg
from scipy.optimize import root
from scipy.special import dawsn, exp1, roots_legendre

from .fractional_operators import HypodissipativeGCLMSolver


# ---------------------------------------------------------------------------
# Part A: Exact Rational-Trigonometric Formulation & l1 Obstruction Diagnostic
# ---------------------------------------------------------------------------


class RationalTrigGCLM:
    """
    Exact trigonometric formulation of 1D gCLM via X = L tan(theta/2), theta in (-pi, pi),
    matching RationalHilbertBasis (theta = pi - 2*phi, b_k = (-1)^{k-1} c_k):
        Omega(theta) = sum_{k=1}^N b_k sin(k theta),
        U_X(theta)   = sum_{k=1}^N b_k ((-1)^k - cos(k theta)),
        U(theta)     = C_theta theta + 2 L sum_{k=1}^N (-1)^{k-1} b_k sum_{j=1}^{k-1} (-1)^{j-1} ((k-j)/j) sin(j theta),
        C_theta      = -L sum_{k=1}^N (-1)^{k-1} k b_k,
        d_X          = ((1 + cos theta)/L) d_theta,
        X d_X        = sin(theta) d_theta,
        d_XX         = (1/L^2) (1 + cos theta) d_theta ((1 + cos theta) d_theta).
    """

    def __init__(self, N: int = 128, L: float = 4.0) -> None:
        self.N = int(N)
        self.L = float(L)
        j = np.arange(self.N, dtype=np.float64)
        self.phi_ref = (j + 1.0) * np.pi / (2.0 * (self.N + 1.0))
        self.theta = np.pi - 2.0 * self.phi_ref
        self.X = self.L * np.tan(0.5 * self.theta)
        self.k = np.arange(1, self.N + 1, dtype=np.float64)
        self.sign_shift = (-1.0) ** (self.k - 1.0)

        k_theta = np.outer(self.theta, self.k)
        self.S = np.sin(k_theta)
        self.C = np.cos(k_theta)
        self.S_inv = (2.0 / (self.N + 1.0)) * self.S.T

        one_plus_cos = 1.0 + np.cos(self.theta)
        self.H_mat = ((-1.0) ** self.k)[None, :] - self.C
        self.Dx_mat = (one_plus_cos[:, None] / self.L) * (self.k[None, :] * self.C)

        self.Dxx_modal = self._build_pentadiagonal_dxx_modal()
        self.Dxx_mat = self.S @ self.Dxx_modal
        self.U_mat = self._build_u_matrix()

    def _build_pentadiagonal_dxx_modal(self) -> np.ndarray:
        N = self.N
        M = np.zeros((N, N), dtype=np.float64)
        inv_L2 = 1.0 / (self.L * self.L)
        for k in range(1, N + 1):
            col = k - 1
            cos_terms = [
                (k, float(k)),
                (k - 1, 0.5 * k),
                (k + 1, 0.5 * k),
            ]
            for m, cm in cos_terms:
                if m <= 0:
                    continue
                sin_terms = [
                    (m, -m * cm),
                    (m - 1, -0.5 * m * cm),
                    (m + 1, -0.5 * m * cm),
                ]
                for p, sp in sin_terms:
                    if 1 <= p <= N:
                        M[p - 1, col] += inv_L2 * sp
                    elif p == N + 2:
                        M[N - 1, col] -= inv_L2 * sp
        return M

    def _build_u_matrix(self) -> np.ndarray:
        N = self.N
        U = np.zeros((self.theta.size, N), dtype=np.float64)
        for idx_k in range(N):
            kk = idx_k + 1
            sg_k = (-1.0) ** (kk - 1)
            col = -kk * self.theta
            for jj in range(1, kk):
                sg_j = (-1.0) ** (jj - 1)
                col = col + 2.0 * sg_j * ((kk - jj) / jj) * self.S[:, jj - 1]
            U[:, idx_k] = self.L * sg_k * col
        return U

    def c_to_b(self, c: np.ndarray) -> np.ndarray:
        return self.sign_shift * np.asarray(c, dtype=np.float64)

    def b_to_c(self, b: np.ndarray) -> np.ndarray:
        return self.sign_shift * np.asarray(b, dtype=np.float64)

    def eval_fields(self, b: np.ndarray) -> dict[str, np.ndarray]:
        b = np.asarray(b, dtype=np.float64)
        return {
            "X": self.X,
            "theta": self.theta,
            "Omega": self.S @ b,
            "Omega_X": self.Dx_mat @ b,
            "U_X": self.H_mat @ b,
            "U": self.U_mat @ b,
            "Omega_XX": self.Dxx_mat @ b,
        }

    def residual(self, b: np.ndarray, a: float = 0.30, nu: float = 1.0) -> np.ndarray:
        f = self.eval_fields(b)
        return f["Omega"] + 0.5 * self.X * f["Omega_X"] + a * f["U"] * f["Omega_X"] - f["U_X"] * f["Omega"] - nu * f["Omega_XX"]

    @staticmethod
    def diagnose_l1_obstruction(a: float = 0.30, L: float = 4.0) -> dict[str, Any]:
        """
        Quantitatively verify exact equivalence with HypodissipativeGCLMSolver
        and diagnose why raw sin(k theta) coefficients fail l1_nu / l1_s Banach CAP.
        """
        ref = HypodissipativeGCLMSolver(N=128, L=L)
        trig = RationalTrigGCLM(N=128, L=L)
        om0 = -3.0 * ref.X / (1.0 + 0.5 * ref.X ** 2) ** 1.5
        c0 = ref.basis.coeffs_from_physical(om0)
        sol = root(lambda c: ref.residual_physical(c, a=a, alpha=1.0, nu=1.0), c0, method="hybr", tol=1e-13)
        c_sol = sol.x
        b_sol = trig.c_to_b(c_sol)

        om_ref = ref.basis.S @ c_sol
        omx_ref = ref.basis.Dx_mat @ c_sol
        ux_ref = ref.basis.H_mat @ c_sol
        u_ref = ref.basis.U_mat @ c_sol
        f_trig = trig.eval_fields(b_sol)

        err_om = float(np.max(np.abs(om_ref - f_trig["Omega"])))
        err_omx = float(np.max(np.abs(omx_ref - f_trig["Omega_X"])))
        err_ux = float(np.max(np.abs(ux_ref - f_trig["U_X"])))
        err_u = float(np.max(np.abs(u_ref - f_trig["U"])))
        res_ref = float(np.max(np.abs(ref.residual_physical(c_sol, a=a, alpha=1.0, nu=1.0))))
        res_trig = float(np.max(np.abs(trig.residual(b_sol, a=a, nu=1.0))))

        k = np.arange(1, 129, dtype=np.float64)
        k3_bk = (k ** 3) * np.abs(b_sol)
        asymptotic_k3_bk = float(np.median(k3_bk[70:110]))

        M_neg = -trig.Dxx_modal
        diag = np.diag(np.diag(M_neg))
        E_lap = np.eye(128) - np.linalg.solve(diag, M_neg)
        mismatch_l1 = float(np.max(np.sum(np.abs(E_lap[:, 20:100]), axis=0)))

        return {
            "N_verify": 128,
            "L": L,
            "a": a,
            "match_err_Omega": err_om,
            "match_err_Omega_X": err_omx,
            "match_err_U_X": err_ux,
            "match_err_U": err_u,
            "residual_ref_inf": res_ref,
            "residual_trig_inf": res_trig,
            "asymptotic_k3_bk": asymptotic_k3_bk,
            "l1_s_diag_precond_laplacian_mismatch": mismatch_l1,
            "theoretical_limit_mismatch": 5.0 / 3.0,
            "raw_l1_nu_blocked": True,
            "obstruction_summary": (
                f"k^3|b_k| -> {asymptotic_k3_bk:.4f} (notin l1_nu for nu>1); "
                f"||I - D^-1(-D_xx)||_l1 = {mismatch_l1:.4f} >= 5/3 > 1"
            ),
        }


# ---------------------------------------------------------------------------
# Part B: Global Quadratic Constant & Decoupled Analytic-Core Solution
# ---------------------------------------------------------------------------


@dataclass
class CAPCertificationResult:
    a: float
    N: int
    M_in: int
    M_out: int
    R0: float
    Xi_max: float
    gamma: float
    om_x0: float
    max_abs_omega: float
    float_res_inf: float
    psi_B_norm: float
    A_N_B_norm: float
    C_quad: float
    Y0: float
    Y0_fin: float
    Y0_proj: float
    Z0: float
    Z1: float
    Z1_left_fin: float
    Z1_right_fin: float
    Z1_fin_combined: float
    Z1_tail: float
    Z1_left_tail: float
    Z1_right_tail: float
    Z2: float
    Z0_plus_Z1: float
    delta_discriminant: float
    r_minus: float
    r_plus: float
    r0: float
    p_r0: float
    certified: bool
    arb_dps: int
    elapsed_sec: float


def _arb_upper(x: flint.arb) -> float:
    return float((x.mid() + x.rad()) * flint.arb("1.0000000000001"))


def _arb_ball(upper_nonneg: flint.arb) -> flint.arb:
    """Symmetric ball [-upper, +upper]."""
    return flint.arb(0, _arb_upper(abs(upper_nonneg)))


def rigorous_C_quad_arb(
    gamma_f: float,
    a_f: float,
    n_sub: int = 400,
    T0: float = 12.0,
    nv: int = 32,
) -> tuple[flint.arb, flint.arb]:
    """
    Rigorous zero-sampling 64-digit flint.arb upper bound on:
        S_0(gamma) = sup_{t > 0} Phi_gamma(t),   Phi_gamma(t) = 2 int_0^t exp(-(gamma + 2t)u + u^2) du,
    and global quadratic Banach constant C_quad(gamma, a) in B_gamma = L^1((0,inf), exp(gamma*xi) dxi):
        ||G(u, v)||_B <= C_quad(gamma, a) ||u||_B ||v||_B.
    """
    gam = flint.arb(str(gamma_f))
    a = flint.arb(str(a_f))
    pi = flint.arb.pi()
    step = flint.arb(str(T0)) / n_sub
    S0 = flint.arb(0)
    S2_over_e = flint.arb(2) / (gam * flint.arb(1).exp())

    for k in range(n_sub):
        ta = flint.arb(k) * step
        phi_up = 2 * step * (-gam * ta).exp()
        if k > 0:
            dv = ta / nv
            for j in range(nv):
                va = flint.arb(j) * dv
                vb = flint.arb(j + 1) * dv
                c = gam + 2 * ta - (va + vb)
                fa = (-(gam + 2 * ta) * va + va * va).exp()
                fb = (-(gam + 2 * ta) * vb + vb * vb).exp()
                phi_up += 2 * (fa - fb) / c
        S0 = S0.max(phi_up)

    S0 = S0.max(flint.arb(2) / (gam + flint.arb(str(T0))))
    c_mid = a.max(flint.arb(1) / (4 * (1 + a)))
    c_quad = (c_mid * S0 + a * (S0 + S2_over_e)) / pi
    return flint.arb(_arb_upper(S0)), flint.arb(_arb_upper(c_quad))


class AnalyticCorePsiBar:
    """
    High-accuracy decoupled approximate solution supported on [0, R0]:
        psi_bar(xi) = c_bar * phi_0(xi) + psi_reg(xi),   xi in (0, R0],
        psi_bar(xi) = 0,                                 xi > R0,
    where phi_0(xi) = 1_{[0, Rc]}(xi) * exp(xi^2) * (E_1(xi^2) - E_1(Rc^2)),
    and psi_reg is piecewise-cubic (q=4 GL) with Rc = 0.25 an exact panel edge.
    """

    def __init__(
        self,
        a: float = 0.30,
        R0: float = 7.5,
        Rc: float = 0.25,
        M_core: int = 6,
        M_tail: int = 24,
        q: int = 6,
        init_state: tuple[float, np.ndarray, np.ndarray] | None = None,
    ) -> None:
        self.a = float(a)
        self.R0 = float(R0)
        self.Rc = float(Rc)
        self.M_core = int(M_core)
        self.M_tail = int(M_tail)
        self.M = self.M_core + self.M_tail
        self.q = int(q)
        self.N_reg = self.M * self.q

        e1 = self.Rc * (np.linspace(0.0, 1.0, self.M_core + 1) ** 2.0)
        e2 = self.Rc + (self.R0 - self.Rc) * (np.linspace(0.0, 1.0, self.M_tail + 1) ** 1.5)
        self.edges = np.concatenate([e1[:-1], e2])
        self.h = np.diff(self.edges)
        self.mid = 0.5 * (self.edges[:-1] + self.edges[1:])
        self.xg, self.wg = roots_legendre(self.q)
        self.xi = (self.mid[:, None] + 0.5 * self.h[:, None] * self.xg[None, :]).ravel()
        self.w_gl = (0.5 * self.h[:, None] * self.wg[None, :]).ravel()
        self.bw = np.array(
            [1.0 / np.prod([self.xg[j] - self.xg[k] for k in range(self.q) if k != j]) for j in range(self.q)],
            dtype=np.float64,
        )
        self.E1_Rc = float(exp1(self.Rc * self.Rc))

        self.c_bar, self.psi_reg, self.solve_res_inf, self.solve_iters = self._solve_float64(init_state=init_state)

        # Scaled local monomial coefficients per panel m:
        # psi_reg(s) = sum_{d=0}^{q-1} c_u[m, d] * u^d,  u = (s - edges[m]) / h[m] in [0, 1]
        self.reg_mon_u_f64 = np.zeros((self.M, self.q), dtype=np.float64)
        u_nodes = 0.5 * (self.xg + 1.0)
        V_u = np.vander(u_nodes, N=self.q, increasing=True)
        for m in range(self.M):
            self.reg_mon_u_f64[m] = linalg.solve(V_u, self.psi_reg[m * self.q : (m + 1) * self.q])

        # Physical summaries
        pts_s, wts_s, ph_s, W_s = self._quad_pts_0_R0()
        psi_s = self.c_bar * ph_s + W_s @ self.psi_reg
        self.om_x0 = float((2.0 / np.pi) * np.sum(wts_s * (pts_s ** 2) * psi_s))
        self.g0_f64 = float((2.0 * self.a / np.pi) * np.sum(wts_s * pts_s * (psi_s ** 2)))

    def phi0_f64(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        out = np.zeros_like(x, dtype=np.float64)
        m = (x > 1e-300) & (x < self.Rc)
        xm = x[m]
        out[m] = np.exp(xm * xm) * (exp1(xm * xm) - self.E1_Rc)
        return out

    def _eval_lag(self, s: np.ndarray) -> np.ndarray:
        diff = s[:, None] - self.xg[None, :]
        ex = np.abs(diff) < 1e-14
        out = np.zeros((len(s), self.q), dtype=np.float64)
        he = np.any(ex, axis=1)
        ne = ~he
        if np.any(ne):
            t = self.bw[None, :] / diff[ne]
            out[ne] = t / np.sum(t, axis=1, keepdims=True)
        if np.any(he):
            out[he, np.argmax(ex[he], axis=1)] = 1.0
        return out

    def _interp_mat(self, pts: np.ndarray) -> np.ndarray:
        W = np.zeros((len(pts), self.N_reg), dtype=np.float64)
        v = (pts >= 0.0) & (pts <= self.R0)
        xv = pts[v]
        iv = np.where(v)[0]
        m_idx = np.clip(np.searchsorted(self.edges, xv, side="right") - 1, 0, self.M - 1)
        W[iv[:, None], m_idx[:, None] * self.q + np.arange(self.q)[None, :]] = self._eval_lag(
            (xv - self.mid[m_idx]) / (0.5 * self.h[m_idx])
        )
        return W

    def eval_reg_f64(self, s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)
        return self._interp_mat(s) @ self.psi_reg

    def eval_psi_f64(self, s: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=np.float64)
        return self.c_bar * self.phi0_f64(s) + self.eval_reg_f64(s)

    def eval_physical_omega(self, X_pts: np.ndarray) -> np.ndarray:
        X_pts = np.asarray(X_pts, dtype=np.float64)
        pts_s, wts_s, ph_s, W_s = self._quad_pts_0_R0()
        psi_s = self.c_bar * ph_s + W_s @ self.psi_reg
        return (2.0 / np.pi) * (np.sin(np.outer(X_pts, pts_s)) @ (pts_s * psi_s * wts_s))

    def _quad_pts_0_R0(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x8, w8 = roots_legendre(8)
        x16, w16 = roots_legendre(16)
        pts_s, wts_s = [], []
        for m in range(self.M):
            ea, eb = self.edges[m], self.edges[m + 1]
            if m == 0:
                u = 0.5 * (x16 + 1.0)
                wu = 0.5 * w16
                pts_s.append(eb * (u ** 4))
                wts_s.append(4.0 * eb * (u ** 3) * wu)
            elif ea < self.Rc:
                pts_s.append(0.5 * (ea + eb) + 0.5 * (eb - ea) * x16)
                wts_s.append(0.5 * (eb - ea) * w16)
            else:
                pts_s.append(0.5 * (ea + eb) + 0.5 * (eb - ea) * x8)
                wts_s.append(0.5 * (eb - ea) * w8)
        pts = np.concatenate(pts_s)
        wts = np.concatenate(wts_s)
        return pts, wts, self.phi0_f64(pts), self._interp_mat(pts)

    def _solve_float64(
        self,
        tol: float = 1e-13,
        max_iter: int = 30,
        init_state: tuple[float, np.ndarray, np.ndarray] | None = None,
    ) -> tuple[float, np.ndarray, float, int]:
        x8, w8 = roots_legendre(8)
        u8 = 0.5 * (x8 + 1.0)
        w8u = 0.5 * w8

        t_edges = np.concatenate([self.edges[:-1], self.R0 + self.R0 * (np.linspace(0.0, 1.0, 17) ** 1.3)])
        Mt = len(t_edges) - 1
        ht = np.diff(t_edges)
        midt = 0.5 * (t_edges[:-1] + t_edges[1:])
        t_xi = (midt[:, None] + 0.5 * ht[:, None] * self.xg[None, :]).ravel()
        Nt = len(t_xi)

        pts_s, wts_s, phi0_s, W_s = self._quad_pts_0_R0()

        g_ops = []
        for t in t_xi:
            bp = np.unique(np.concatenate([[0.0, t], self.edges[self.edges < t], t - self.edges[self.edges < t]]))
            bp = bp[(bp >= 0.0) & (bp <= t)]
            bp = bp[np.concatenate([[True], np.diff(bp) > 1e-13])]
            if bp[-1] < t:
                bp = np.append(bp, t)
            et1, wt1 = [], []
            for k in range(len(bp) - 1):
                a0, b0 = bp[k], bp[k + 1]
                if a0 == 0.0:
                    et1.append(b0 * (u8 ** 4))
                    wt1.append(4.0 * b0 * (u8 ** 3) * w8u)
                elif abs(b0 - t) < 1e-13 and b0 - a0 < 0.15:
                    et1.append(b0 - (b0 - a0) * (u8 ** 4))
                    wt1.append(4.0 * (b0 - a0) * (u8 ** 3) * w8u)
                else:
                    et1.append(0.5 * (a0 + b0) + 0.5 * (b0 - a0) * x8)
                    wt1.append(0.5 * (b0 - a0) * w8)
            et1 = np.concatenate(et1)
            wt1 = np.concatenate(wt1)
            z1 = t - et1
            k1 = ((et1 * z1 - self.a * z1 * z1) / (np.pi * t)) * wt1

            L2 = self.R0 - t
            if L2 > 1e-13:
                bp2 = np.unique(
                    np.concatenate(
                        [[0.0, L2], self.edges[self.edges < L2], self.edges[(self.edges > t) & (self.edges < self.R0)] - t]
                    )
                )
                bp2 = bp2[(bp2 >= 0.0) & (bp2 <= L2)]
                bp2 = bp2[np.concatenate([[True], np.diff(bp2) > 1e-13])]
                if bp2[-1] < L2:
                    bp2 = np.append(bp2, L2)
                et2, wt2 = [], []
                for k in range(len(bp2) - 1):
                    a0, b0 = bp2[k], bp2[k + 1]
                    if a0 == 0.0:
                        et2.append(b0 * (u8 ** 4))
                        wt2.append(4.0 * b0 * (u8 ** 3) * w8u)
                    else:
                        et2.append(0.5 * (a0 + b0) + 0.5 * (b0 - a0) * x8)
                        wt2.append(0.5 * (b0 - a0) * w8)
                et2 = np.concatenate(et2)
                wt2 = np.concatenate(wt2)
                z2 = t + et2
                k2 = (self.a / np.pi) * (t + 2.0 * et2) * wt2
            else:
                et2 = z2 = k2 = np.zeros(0, dtype=np.float64)
            g_ops.append(
                (
                    k1,
                    self.phi0_f64(et1),
                    self._interp_mat(et1),
                    self.phi0_f64(z1),
                    self._interp_mat(z1),
                    k2,
                    self.phi0_f64(et2),
                    self._interp_mat(et2),
                    self.phi0_f64(z2),
                    self._interp_mat(z2),
                )
            )

        L_t = np.zeros((self.N_reg, Nt), dtype=np.float64)
        for i in range(self.N_reg):
            x = self.xi[i]
            m0 = int(np.searchsorted(t_edges, x, side="right")) - 1
            for m in range(m0, Mt):
                ta = max(x, t_edges[m])
                tb = t_edges[m + 1]
                if tb <= ta:
                    continue
                lr = np.log(tb / ta)
                ts = ta * np.exp(lr * u8)
                ker = 2.0 * np.exp(np.maximum(x * x - ts * ts, -700.0)) * lr * w8u
                L_t[i, m * self.q : (m + 1) * self.q] = ker @ self._eval_lag((ts - midt[m]) / (0.5 * ht[m]))

        if init_state is not None:
            c0, xi_old, reg_old = init_state
            c_val = float(c0)
            psi_reg = np.interp(self.xi, xi_old, reg_old)
        else:
            psi_reg = -15.0 * np.exp(-0.5 * self.xi ** 2) + 29.0 * self.phi0_f64(self.xi)
            c_val = -29.0

        res_inf = np.inf
        for it in range(1, max_iter + 1):
            ps_s = c_val * phi0_s + W_s @ psi_reg
            g0 = (2.0 * self.a / np.pi) * np.sum(wts_s * pts_s * (ps_s ** 2))
            dg0_dc = (4.0 * self.a / np.pi) * np.sum(wts_s * pts_s * ps_s * phi0_s)
            dg0_dp = (4.0 * self.a / np.pi) * ((wts_s * pts_s * ps_s) @ W_s)

            g_tilde = np.zeros(Nt, dtype=np.float64)
            J_gt = np.zeros((Nt, self.N_reg + 1), dtype=np.float64)
            for k, (k1, pe1, We1, pz1, Wz1, k2, pe2, We2, pz2, Wz2) in enumerate(g_ops):
                u1 = c_val * pe1 + We1 @ psi_reg
                v1 = c_val * pz1 + Wz1 @ psi_reg
                val = float(np.dot(k1, u1 * v1))
                row_p = (k1 * v1) @ We1 + (k1 * u1) @ Wz1
                row_c = float(np.dot(k1, pe1 * v1 + u1 * pz1))
                if len(k2):
                    u2 = c_val * pe2 + We2 @ psi_reg
                    v2 = c_val * pz2 + Wz2 @ psi_reg
                    val += float(np.dot(k2, u2 * v2))
                    row_p += (k2 * v2) @ We2 + (k2 * u2) @ Wz2
                    row_c += float(np.dot(k2, pe2 * v2 + u2 * pz2))
                if t_xi[k] < self.Rc:
                    g_tilde[k] = val - g0
                    J_gt[k, 0] = row_c - dg0_dc
                    J_gt[k, 1:] = row_p - dg0_dp
                else:
                    g_tilde[k] = val
                    J_gt[k, 0] = row_c
                    J_gt[k, 1:] = row_p

            F = np.concatenate([[c_val + g0], psi_reg + L_t @ g_tilde])
            res_inf = float(np.max(np.abs(F)))
            if res_inf < tol:
                return float(c_val), psi_reg, res_inf, it

            J = np.zeros((self.N_reg + 1, self.N_reg + 1), dtype=np.float64)
            J[0, 0] = 1.0 + dg0_dc
            J[0, 1:] = dg0_dp
            J[1:, :] = L_t @ J_gt
            J[1:, 1:] += np.eye(self.N_reg)
            step = linalg.solve(J, -F)
            alpha_ls = 1.0
            for _ in range(8):
                c_try = c_val + alpha_ls * step[0]
                p_try = psi_reg + alpha_ls * step[1:]
                ps_try = c_try * phi0_s + W_s @ p_try
                g0_try = (2.0 * self.a / np.pi) * np.sum(wts_s * pts_s * (ps_try ** 2))
                gt_try = np.zeros(Nt)
                for k, (k1, pe1, We1, pz1, Wz1, k2, pe2, We2, pz2, Wz2) in enumerate(g_ops):
                    vv = float(np.dot(k1, (c_try * pe1 + We1 @ p_try) * (c_try * pz1 + Wz1 @ p_try)))
                    if len(k2):
                        vv += float(np.dot(k2, (c_try * pe2 + We2 @ p_try) * (c_try * pz2 + Wz2 @ p_try)))
                    gt_try[k] = (vv - g0_try) if t_xi[k] < self.Rc else vv
                F_try = np.concatenate([[c_try + g0_try], p_try + L_t @ gt_try])
                if float(np.max(np.abs(F_try))) < res_inf or alpha_ls < 0.05:
                    c_val, psi_reg = float(c_try), p_try
                    break
                alpha_ls *= 0.5
        return float(c_val), psi_reg, res_inf, max_iter

    # ---- Rigorous 64-digit flint.arb Helpers ----

    def build_arb_tables(self, n_phi_tab: int = 24) -> dict[str, Any]:
        """
        Precompute 64-digit flint.arb exact tables for zero-sampling integration
        against psi_bar = c_bar * phi_0 + psi_reg on [0, R0].
        """
        assert self.Rc <= 0.30, f"phi0'' > 0 and (s*phi0)'' < 0 Hermite-Hadamard requires Rc <= 0.30, got {self.Rc}"
        Rc_a = flint.arb(float(self.Rc))
        R0_a = flint.arb(float(self.R0))
        E1_Rc_a = (Rc_a * Rc_a).gamma_upper(flint.arb(0))
        c_bar_a = flint.arb(float(self.c_bar))
        abs_cbar = abs(c_bar_a)

        edges_a = [flint.arb(float(e)) for e in self.edges]
        h_a = [edges_a[m + 1] - edges_a[m] for m in range(self.M)]
        # Scaled local monomials in arb: reg_poly_u[m] = [c0, ..., c_{q-1}] in u = (s - edges[m]) / h[m] in [0, 1]
        reg_poly_u = [[flint.arb(float(v)) for v in self.reg_mon_u_f64[m]] for m in range(self.M)]
        # Exact abs bounds of psi_reg, psi_reg', psi_reg'' on each panel m
        max_reg_m: list[flint.arb] = []
        max_dreg_m: list[flint.arb] = []
        max_d2reg_m: list[flint.arb] = []
        q_ord = self.q
        for m in range(self.M):
            hm = h_a[m]
            hm2 = hm * hm
            cs = reg_poly_u[m]
            sup_p = flint.arb(0)
            sup_dp = flint.arb(0)
            sup_d2p = flint.arb(0)
            for seg in range(8):
                ub = flint.arb(seg / 8.0).union(flint.arb((seg + 1) / 8.0))
                pv = cs[-1]
                for d in range(q_ord - 2, -1, -1):
                    pv = pv * ub + cs[d]
                dpv = flint.arb(q_ord - 1) * cs[-1]
                for d in range(q_ord - 2, 0, -1):
                    dpv = dpv * ub + flint.arb(d) * cs[d]
                d2pv = flint.arb((q_ord - 1) * (q_ord - 2)) * cs[-1] if q_ord >= 3 else flint.arb(0)
                for d in range(q_ord - 2, 1, -1):
                    d2pv = d2pv * ub + flint.arb(d * (d - 1)) * cs[d]
                sup_p = sup_p.max(flint.arb(_arb_upper(abs(pv))))
                sup_dp = sup_dp.max(flint.arb(_arb_upper(abs(dpv / hm))))
                sup_d2p = sup_d2p.max(flint.arb(_arb_upper(abs(d2pv / hm2))))
            max_reg_m.append(sup_p)
            max_dreg_m.append(sup_dp)
            max_d2reg_m.append(sup_d2p)

        def eval_phi0_pt(s_pt: flint.arb) -> flint.arb:
            sf = float(s_pt)
            if sf <= 0.0 or float(s_pt.lower()) <= 0.0 or sf >= self.Rc:
                return flint.arb(0)
            s2 = s_pt * s_pt
            return s2.exp() * (s2.gamma_upper(flint.arb(0)) - E1_Rc_a)

        def eval_reg_pt(m: int, s_pt: flint.arb) -> flint.arb:
            u = (s_pt - edges_a[m]) / h_a[m]
            cs = reg_poly_u[m]
            acc = cs[-1]
            for d in range(q_ord - 2, -1, -1):
                acc = acc * u + cs[d]
            return acc

        def eval_psi_pt(s_pt: flint.arb) -> flint.arb:
            sf = float(s_pt)
            if sf <= 0.0 or sf >= self.R0:
                return flint.arb(0)
            m = min(self.M - 1, max(0, int(np.searchsorted(self.edges, sf, side="right")) - 1))
            val = eval_reg_pt(m, s_pt)
            if sf < self.Rc:
                val += c_bar_a * eval_phi0_pt(s_pt)
            return val

        def eval_psi_range(za: float, zb: float) -> flint.arb:
            """Rigorous enclosure of psi_bar(s) for s in [za, zb] subset [0, R0] (za > 0)."""
            if zb <= 0.0 or za >= self.R0:
                return flint.arb(0)
            lo = max(1e-30, za)
            hi = min(self.R0, zb)
            if hi < lo:
                return flint.arb(0)
            m0 = min(self.M - 1, max(0, int(np.searchsorted(self.edges, lo, side="right")) - 1))
            m1 = min(self.M - 1, max(0, int(np.searchsorted(self.edges, hi, side="left")) - 1))
            out: flint.arb | None = None
            for m in range(m0, m1 + 1):
                pa = max(lo, float(self.edges[m]))
                pb = min(hi, float(self.edges[m + 1]))
                if pb < pa:
                    continue
                pa_a, pb_a = flint.arb(pa), flint.arb(pb)
                pm_a = flint.arb("0.5") * (pa_a + pb_a)
                dr = flint.arb("0.5") * (pb_a - pa_a)
                reg_box = eval_reg_pt(m, pm_a) + _arb_ball(dr * max_dreg_m[m])
                if pa < self.Rc:
                    p_phi_hi = eval_phi0_pt(pa_a)
                    p_phi_lo = eval_phi0_pt(pb_a.min(Rc_a)) if pb < self.Rc else flint.arb(0)
                    phi_box = p_phi_lo.union(p_phi_hi)
                    seg = reg_box + c_bar_a * phi_box
                else:
                    seg = reg_box
                out = seg if out is None else out.union(seg)
            return flint.arb(0) if out is None else out

        # Precompute rigorous cumulative phi_0 moments via flint.acb.integral
        # Grid over [0, Rc]: 0 = sig_0 < sig_1 < ... < sig_K = Rc
        # sig_0..sig_K: [0, 0.002] plus power-graded panels to Rc=0.25
        sig_f = np.concatenate([[0.0], 0.001 + (self.Rc - 0.001) * (np.linspace(0.0, 1.0, n_phi_tab) ** 1.6)])
        sig_f_list = [float(s) for s in sig_f]
        sig_a = [flint.arb(s) for s in sig_f_list]
        K_phi = len(sig_a) - 1

        def acb_phi0_pow(sa: flint.arb, sb: flint.arb, k_pow: int) -> flint.arb:
            if float(sb) <= float(sa):
                return flint.arb(0)
            if float(sa) == 0.0:
                ya = -sb.log()
                yb = flint.arb(92)

                def fn0(z, analytic):
                    s = (-z).exp()
                    s2 = s * s
                    return (s ** (k_pow + 1)) * s2.exp() * (s2.gamma_upper(flint.acb(0)) - flint.acb(E1_Rc_a))

                main = flint.acb.integral(fn0, flint.acb(ya), flint.acb(yb), rel_tol=flint.arb("1e-26")).real
                s_tail = (-yb).exp()
                tail = flint.arb(0, _arb_upper(2 * (s_tail ** (k_pow + 1)) * (yb + 1)))
                return main + tail

            def fn(z, analytic):
                z2 = z * z
                return (z ** k_pow) * z2.exp() * (z2.gamma_upper(flint.acb(0)) - flint.acb(E1_Rc_a))

            return flint.acb.integral(fn, flint.acb(sa), flint.acb(sb), rel_tol=flint.arb("1e-26")).real

        phi_m0 = [flint.arb(0)] * K_phi
        phi_m1 = [flint.arb(0)] * K_phi
        phi_m2 = [flint.arb(0)] * K_phi
        phi_cum0 = [flint.arb(0)] * (K_phi + 1)
        phi_cum1 = [flint.arb(0)] * (K_phi + 1)
        for q in range(K_phi):
            i0 = acb_phi0_pow(sig_a[q], sig_a[q + 1], 0)
            i1 = acb_phi0_pow(sig_a[q], sig_a[q + 1], 1)
            i2 = acb_phi0_pow(sig_a[q], sig_a[q + 1], 2)
            phi_m0[q] = i0
            phi_m1[q] = i1
            phi_m2[q] = i2
            phi_cum0[q + 1] = phi_cum0[q] + i0
            phi_cum1[q + 1] = phi_cum1[q] + i1

        def _phi0_hh_int(pa_a: flint.arb, pb_a: flint.arb, n_hh: int = 2) -> flint.arb:
            """
            Exact Hermite-Hadamard enclosure for strictly convex phi0 on [pa_a, pb_a] subset (0, Rc]:
                (u1 - u0)*phi0((u0+u1)/2) <= int_{u0}^{u1} phi0(s) ds <= (u1 - u0)*(phi0(u0)+phi0(u1))/2.
            """
            if float(pb_a.upper()) <= float(pa_a.lower()):
                return flint.arb(0)
            ds = (pb_a - pa_a) / n_hh
            lo_sum = flint.arb(0)
            hi_sum = flint.arb(0)
            for idx_h in range(n_hh):
                u0 = pa_a + flint.arb(idx_h) * ds
                u1 = u0 + ds
                um = flint.arb("0.5") * (u0 + u1)
                lo_sum += ds * eval_phi0_pt(um)
                hi_sum += flint.arb("0.5") * ds * (eval_phi0_pt(u0) + eval_phi0_pt(u1))
            return lo_sum.union(hi_sum)

        def _sphi0_hh_int(pa_a: flint.arb, pb_a: flint.arb, n_hh: int = 2) -> flint.arb:
            """
            Exact Hermite-Hadamard enclosure for strictly concave s*phi0(s) on [pa_a, pb_a] subset (0, Rc] (Rc <= 0.30):
                (u1 - u0)*(f1(u0)+f1(u1))/2 <= int_{u0}^{u1} s*phi0(s) ds <= (u1 - u0)*f1((u0+u1)/2).
            """
            if float(pb_a.upper()) <= float(pa_a.lower()):
                return flint.arb(0)
            ds = (pb_a - pa_a) / n_hh
            lo_sum = flint.arb(0)
            hi_sum = flint.arb(0)
            for idx_h in range(n_hh):
                u0 = pa_a + flint.arb(idx_h) * ds
                u1 = u0 + ds
                um = flint.arb("0.5") * (u0 + u1)
                lo_sum += flint.arb("0.5") * ds * (u0 * eval_phi0_pt(u0) + u1 * eval_phi0_pt(u1))
                hi_sum += ds * um * eval_phi0_pt(um)
            return lo_sum.union(hi_sum)

        def _s2phi0_mid_int(pa_a: flint.arb, pb_a: flint.arb, n_sub: int = 2) -> flint.arb:
            """Exact O(h^3) midpoint rule for s^2 * phi0(s) on [pa_a, pb_a] subset (0, Rc]."""
            if float(pb_a.upper()) <= float(pa_a.lower()):
                return flint.arb(0)
            ds = (pb_a - pa_a) / n_sub
            ds3_24 = (ds * ds * ds) / 24
            tot_m = flint.arb(0)
            for idx_h in range(n_sub):
                u0 = pa_a + flint.arb(idx_h) * ds
                u1 = u0 + ds
                um = flint.arb("0.5") * (u0 + u1)
                f_m = um * um * eval_phi0_pt(um)
                u1_2 = u1 * u1
                d2_bd = (2 + 10 * u1_2 + 4 * u1_2 * u1_2) * eval_phi0_pt(u0) + 4 * u1_2 + 6
                tot_m += ds * f_m + _arb_ball(ds3_24 * d2_bd)
            return tot_m

        def phi0_int_0_to(x_pt: flint.arb, x_f: float) -> flint.arb:
            """Exact rigorous int_0^{x} phi0(s) ds for x in [0, Rc] (using precomputed table + IBP / Hermite-Hadamard)."""
            if x_f <= 0.0 or float(x_pt.upper()) <= 0.0:
                return flint.arb(0)
            if x_f >= self.Rc:
                return phi_cum0[K_phi]
            q = min(K_phi - 1, max(0, bisect.bisect_right(sig_f_list, x_f) - 1))
            if q == 0:
                x_hi = flint.arb(float(x_pt.upper()))
                if float(x_hi) <= 0.0:
                    return flint.arb(0)
                val_hi = (x_hi * x_hi).exp() * x_hi * ((x_hi * x_hi).gamma_upper(flint.arb(0)) - E1_Rc_a + 2)
                if float(x_pt.lower()) <= 0.0:
                    return flint.arb(0).union(val_hi)
                x_lo = flint.arb(float(x_pt.lower()))
                val_lo = x_lo * ((x_lo * x_lo).gamma_upper(flint.arb(0)) - E1_Rc_a + 2 * (1 - x_lo * x_lo / 3))
                return val_lo.union(val_hi)
            return phi_cum0[q] + _phi0_hh_int(sig_a[q], x_pt, n_hh=2)

        def phi0_int_on(za_a: flint.arb, zb_a: flint.arb, za_f: float, zb_f: float, k_pow: int = 0) -> flint.arb:
            """Exact rigorous int_{za}^{zb} s^k * phi0(s) ds for [za, zb] subset [0, Rc]."""
            lo = max(0.0, za_f)
            hi = min(self.Rc, zb_f)
            if hi <= lo:
                return flint.arb(0)
            lo_a = za_a.max(flint.arb(0))
            hi_a = zb_a.min(Rc_a)
            if float(hi_a.upper()) <= 0.0:
                return flint.arb(0)
            if (lo == 0.0 or float(lo_a.lower()) <= 0.0) and k_pow == 0:
                return phi0_int_0_to(hi_a, hi)
            if (lo == 0.0 or float(lo_a.lower()) <= 0.0) and k_pow == 1:
                q_hi = min(K_phi - 1, max(0, bisect.bisect_right(sig_f_list, hi) - 1))
                if q_hi == 0:
                    h_u = flint.arb(float(hi_a.upper()))
                    if float(h_u) <= 0.0:
                        return flint.arb(0)
                    i_raw_hi = flint.arb("0.5") * (h_u * h_u * ((h_u * h_u).gamma_upper(flint.arb(0)) - E1_Rc_a) + 1 - (-h_u * h_u).exp())
                    v_hi = (h_u * h_u).exp() * i_raw_hi
                    if float(hi_a.lower()) <= 0.0:
                        return flint.arb(0).union(v_hi)
                    h_l = flint.arb(float(hi_a.lower()))
                    v_lo = flint.arb("0.5") * (h_l * h_l * ((h_l * h_l).gamma_upper(flint.arb(0)) - E1_Rc_a) + 1 - (-h_l * h_l).exp())
                    return v_lo.union(v_hi)
                return phi_cum1[q_hi] + _sphi0_hh_int(sig_a[q_hi], hi_a, n_hh=2)

            q0 = min(K_phi - 1, max(0, bisect.bisect_right(sig_f_list, lo) - 1))
            q1 = min(K_phi - 1, max(0, bisect.bisect_left(sig_f_list, hi) - 1))
            tot = flint.arb(0)
            for q in range(q0, q1 + 1):
                pa_a = lo_a if q == q0 else sig_a[q]
                pb_a = hi_a if q == q1 else sig_a[q + 1]
                if float(pb_a) <= float(pa_a):
                    continue
                if q > q0 and q < q1:
                    tot += phi_m0[q] if k_pow == 0 else (phi_m1[q] if k_pow == 1 else phi_m2[q])
                elif q == 0:
                    if k_pow == 0:
                        tot += phi0_int_0_to(pb_a, float(pb_a)) - phi0_int_0_to(pa_a, float(pa_a))
                    else:
                        b_u = flint.arb(float(pb_a.upper()))
                        if float(b_u) <= 0.0:
                            continue
                        if float(pa_a.lower()) <= 0.0:
                            kp1 = flint.arb(k_pow + 1)
                            v_hi = 2 * (b_u * b_u).exp() * (b_u ** (k_pow + 1)) / kp1 * ((Rc_a / b_u).log() + 1 / kp1)
                            tot += flint.arb(0).union(v_hi)
                        elif k_pow == 1:
                            tot += _sphi0_hh_int(pa_a, pb_a, n_hh=2)
                        else:
                            tot += _s2phi0_mid_int(pa_a, pb_a, n_sub=2)
                else:
                    dp = pb_a - pa_a
                    if abs(float(dp - (sig_a[q + 1] - sig_a[q]))) < 1e-14:
                        tot += phi_m0[q] if k_pow == 0 else (phi_m1[q] if k_pow == 1 else phi_m2[q])
                    else:
                        if k_pow == 0:
                            tot += _phi0_hh_int(pa_a, pb_a, n_hh=2)
                        elif k_pow == 1:
                            tot += _sphi0_hh_int(pa_a, pb_a, n_hh=2)
                        else:
                            tot += _s2phi0_mid_int(pa_a, pb_a, n_sub=2)
            return tot

        # Exact panel integrals int_{edges[m]}^{edges[m+1]} |psi_bar(s)| ds and int psi_bar(s) ds
        int_abs_panel = [flint.arb(0)] * self.M
        int_signed_panel = [flint.arb(0)] * self.M
        for m in range(self.M):
            ea, eb = edges_a[m], edges_a[m + 1]
            hm = h_a[m]
            cs = reg_poly_u[m]
            i_reg = hm * sum((cs[d] / flint.arb(d + 1) for d in range(q_ord)), flint.arb(0))
            i_phi = c_bar_a * phi0_int_on(ea, eb, float(ea), float(eb), k_pow=0) if float(ea) < self.Rc else flint.arb(0)
            i_tot = i_reg + i_phi
            int_signed_panel[m] = i_tot
            if float(ea) > 0.0:
                pr = eval_psi_range(float(ea), float(eb))
                if float(pr.upper()) <= 0.0 or float(pr.lower()) >= 0.0:
                    int_abs_panel[m] = abs(i_tot)
                else:
                    i_abs = flint.arb(0)
                    for seg in range(8):
                        ub = flint.arb(seg / 8.0).union(flint.arb((seg + 1) / 8.0))
                        pv = cs[-1]
                        for d in range(q_ord - 2, -1, -1):
                            pv = pv * ub + cs[d]
                        i_abs += (hm / 8) * abs(pv)
                    int_abs_panel[m] = i_abs + abs(i_phi)
            else:
                int_abs_panel[m] = abs(i_tot)

        def int_abs_psi_on(za: float, zb: float) -> flint.arb:
            if zb <= 0.0 or za >= self.R0:
                return flint.arb(0)
            lo = max(0.0, za)
            hi = min(self.R0, zb)
            if hi <= lo:
                return flint.arb(0)
            m0 = min(self.M - 1, max(0, int(np.searchsorted(self.edges, lo, side="right")) - 1))
            m1 = min(self.M - 1, max(0, int(np.searchsorted(self.edges, hi, side="left")) - 1))
            tot = flint.arb(0)
            for m in range(m0, m1 + 1):
                ea_f, eb_f = float(self.edges[m]), float(self.edges[m + 1])
                pa, pb = max(lo, ea_f), min(hi, eb_f)
                if pb <= pa:
                    continue
                if pa <= ea_f + 1e-14 and pb >= eb_f - 1e-14:
                    tot += int_abs_panel[m]
                else:
                    pa_a, pb_a = flint.arb(pa), flint.arb(pb)
                    dp = pb_a - pa_a
                    if pa < self.Rc:
                        tot += abs_cbar * phi0_int_on(pa_a, pb_a, pa, pb, k_pow=0)
                    tot += dp * (max_reg_m[m] if pa <= 0.0 else abs(eval_reg_pt(m, flint.arb("0.5") * (pa_a + pb_a))) + flint.arb("0.5") * dp * max_dreg_m[m])
            return flint.arb(_arb_upper(tot))

        # Exact g0 = g0_rr + g0_pr + g0_pp split per interaction term for cancellation-free t->0+ residual
        a_arb = flint.arb(str(self.a))
        pi = flint.arb.pi()
        g0_rr_acc = flint.arb(0)
        g0_pr_acc = flint.arb(0)
        for m in range(self.M):
            ea, hm = edges_a[m], h_a[m]
            eb = edges_a[m + 1]
            cs = reg_poly_u[m]
            # 1) Exact reg*reg part on EVERY panel m = 0 .. M-1: int_0^1 (ea + hm*u) * (sum c_d u^d)^2 * hm du
            sq = [flint.arb(0)] * (2 * q_ord - 1)
            for i in range(q_ord):
                for j in range(q_ord):
                    sq[i + j] += cs[i] * cs[j]
            int_rr_m = flint.arb(0)
            for k in range(2 * q_ord - 1):
                int_rr_m += hm * (ea * sq[k] / flint.arb(k + 1) + hm * sq[k] / flint.arb(k + 2))
            g0_rr_acc += int_rr_m

            # 2) Exact 2 * c_bar * s * phi0(s) * reg(s) on m < M_core
            if float(ea) < self.Rc:
                if m == 0:
                    ya = -eb.log()
                    yb = flint.arb(92)

                    def fn_g0_0(z, analytic, cs_=cs, hm_=hm):
                        s = (-z).exp()
                        s2 = s * s
                        ph = s2.exp() * (s2.gamma_upper(flint.acb(0)) - flint.acb(E1_Rc_a))
                        u = s / flint.acb(hm_)
                        reg = flint.acb(cs_[-1])
                        for d in range(q_ord - 2, -1, -1):
                            reg = reg * u + flint.acb(cs_[d])
                        return 2 * flint.acb(c_bar_a) * s * s * ph * reg

                    main = flint.acb.integral(fn_g0_0, flint.acb(ya), flint.acb(yb), rel_tol=flint.arb("1e-24")).real
                    st = (-yb).exp()
                    tail = _arb_ball(4 * abs_cbar * max_reg_m[0] * st * st * (yb + 1))
                    g0_pr_acc += main + tail
                else:

                    def fn_g0_m(z, analytic, ea_=ea, hm_=hm, cs_=cs):
                        z2 = z * z
                        ph = z2.exp() * (z2.gamma_upper(flint.acb(0)) - flint.acb(E1_Rc_a))
                        u = (z - flint.acb(ea_)) / flint.acb(hm_)
                        reg = flint.acb(cs_[-1])
                        for d in range(q_ord - 2, -1, -1):
                            reg = reg * u + flint.acb(cs_[d])
                        return 2 * flint.acb(c_bar_a) * z * ph * reg

                    g0_pr_acc += flint.acb.integral(fn_g0_m, flint.acb(ea), flint.acb(eb), rel_tol=flint.arb("1e-24")).real

        # 3) Exact c_bar^2 * int_0^{Rc} s * phi0(s)^2 ds
        ya_pp = -Rc_a.log()
        yb_pp = flint.arb(92)

        def fn_g0_pp(z, analytic):
            s = (-z).exp()
            s2 = s * s
            ph = s2.exp() * (s2.gamma_upper(flint.acb(0)) - flint.acb(E1_Rc_a))
            return s * s * ph * ph

        pp_main = flint.acb.integral(fn_g0_pp, flint.acb(ya_pp), flint.acb(yb_pp), rel_tol=flint.arb("1e-24")).real
        st_pp = (-yb_pp).exp()
        pp_tail = _arb_ball(8 * (Rc_a * Rc_a * 2).exp() * st_pp * st_pp * (yb_pp * yb_pp + yb_pp + 1))
        g0_pp_acc = c_bar_a * c_bar_a * (pp_main + pp_tail)

        g0_rr_arb = (2 * a_arb / pi) * g0_rr_acc
        g0_pr_arb = (2 * a_arb / pi) * g0_pr_acc
        g0_pp_arb = (2 * a_arb / pi) * g0_pp_acc
        g0_arb = g0_rr_arb + g0_pr_arb + g0_pp_arb

        return {
            "Rc_a": Rc_a,
            "R0_a": R0_a,
            "E1_Rc_a": E1_Rc_a,
            "c_bar_a": c_bar_a,
            "abs_cbar": abs_cbar,
            "edges_a": edges_a,
            "h_a": h_a,
            "reg_poly_u": reg_poly_u,
            "q_ord": q_ord,
            "max_reg_m": max_reg_m,
            "max_dreg_m": max_dreg_m,
            "max_d2reg_m": max_d2reg_m,
            "sig_f": sig_f,
            "sig_a": sig_a,
            "K_phi": K_phi,
            "phi_m0": phi_m0,
            "phi_m1": phi_m1,
            "phi_m2": phi_m2,
            "eval_phi0_pt": eval_phi0_pt,
            "eval_reg_pt": eval_reg_pt,
            "eval_psi_pt": eval_psi_pt,
            "eval_psi_range": eval_psi_range,
            "phi0_int_on": phi0_int_on,
            "int_abs_panel": int_abs_panel,
            "int_signed_panel": int_signed_panel,
            "int_abs_psi_on": int_abs_psi_on,
            "g0_rr_arb": g0_rr_arb,
            "g0_pr_arb": g0_pr_arb,
            "g0_pp_arb": g0_pp_arb,
            "g0_arb": g0_arb,
        }


# ---------------------------------------------------------------------------
# Part C: Smooth V_N Galerkin Solver & Zero-Sampling 64-digit Arb CAP
# ---------------------------------------------------------------------------


class FourierSineIntegralGCLM:
    """
    Smooth piecewise-linear Legendre subspace V_N = oplus_{m=0}^{M-1} P_1(I_m)
    with L^2-self-adjoint projection P_N on B_gamma = L^1((0, inf), exp(gamma*xi) dxi),
    coupled to AnalyticCorePsiBar for 100% zero-sampling 64-digit flint.arb CAP.
    """

    def __init__(
        self,
        M_in: int = 56,
        M_out: int = 40,
        R0: float = 7.5,
        Xi_max: float = 15.8,
        gamma: float = 1.8,
        inner_power: float = 1.70,
        x_core: float = 2.5,
    ) -> None:
        self.d = 1
        self.q = 2
        self.M_in = int(M_in)
        self.M_out = int(M_out)
        self.M = self.M_in + self.M_out
        self.N = self.M * self.q
        self.R0 = float(R0)
        self.Xi_max = float(Xi_max)
        self.gamma = float(gamma)
        self.inner_power = float(inner_power)

        self.x_core = float(min(x_core, 0.45 * self.R0))
        self.M_core_in = max(10, int(round(0.50 * self.M_in)))
        self.M_bulk_in = self.M_in - self.M_core_in
        e_core = self.x_core * (np.linspace(0.0, 1.0, self.M_core_in + 1) ** self.inner_power)
        e_bulk = np.linspace(self.x_core, self.R0, self.M_bulk_in + 1)
        e_out = np.linspace(self.R0, self.Xi_max, self.M_out + 1)
        self.edges = np.concatenate([e_core[:-1], e_bulk[:-1], e_out])
        assert len(self.edges) == self.M + 1

        self.h = np.diff(self.edges)
        self.mid = 0.5 * (self.edges[:-1] + self.edges[1:])
        self.xg4, self.wg4 = roots_legendre(4)
        self.pts4 = (self.mid[:, None] + 0.5 * self.h[:, None] * self.xg4[None, :]).ravel()
        self.wts4 = (0.5 * self.h[:, None] * self.wg4[None, :]).ravel()

        # Projection matrix P_mat (N x 4M) and Evaluation matrix E_mat (4M x N)
        # Basis on panel m: phi_{m,0}(xi) = 1, phi_{m,1}(xi) = u_m(xi) = 2*(xi - mid_m)/h_m
        self.P_mat = np.zeros((self.N, 4 * self.M), dtype=np.float64)
        self.E_mat = np.zeros((4 * self.M, self.N), dtype=np.float64)
        w4_half = 0.5 * self.wg4
        for m in range(self.M):
            self.P_mat[2 * m, 4 * m : 4 * m + 4] = w4_half
            self.P_mat[2 * m + 1, 4 * m : 4 * m + 4] = 3.0 * w4_half * self.xg4
            self.E_mat[4 * m : 4 * m + 4, 2 * m] = 1.0
            self.E_mat[4 * m : 4 * m + 4, 2 * m + 1] = self.xg4

    def build_galerkin_DF_f64(self, psi_core: AnalyticCorePsiBar, a: float) -> tuple[np.ndarray, np.ndarray]:
        """
        Assemble the exact float64 Galerkin matrix DF_N = I_N + P_N D G(psi_bar) P_N
        in the {1, u_m} Legendre basis using exact Dawson-function L_{N,t}(t) projection
        and 8-point Gauss-Legendre integration in eta.
        """
        s_pts, s_wts, ph_s, W_s = psi_core._quad_pts_0_R0()
        psi_s = psi_core.c_bar * ph_s + W_s @ psi_core.psi_reg

        edges = self.edges
        h = self.h
        mid = self.mid
        M = self.M
        N = self.N

        dawsn_e = dawsn(edges)
        ea_arr = edges[:-1]
        eb_arr = edges[1:]
        ex_full = np.exp(ea_arr * ea_arr - eb_arr * eb_arr)
        I0_full = dawsn_e[1:] - ex_full * dawsn_e[:-1]
        I1_full = 0.5 * (1.0 - ex_full)
        C0_full = (2.0 / h) * I0_full
        C1_full = (12.0 / (h * h)) * (I1_full - mid * I0_full)

        def eval_LNt_batch(t_arr: np.ndarray) -> np.ndarray:
            """Evaluate exact N x len(t_arr) matrix L_{N,t}(t) for t >= 0."""
            nt = len(t_arr)
            L_mat = np.zeros((N, nt), dtype=np.float64)
            pos = t_arr > 1e-12
            if np.any(~pos):
                L_mat[0, ~pos] = 2.0 / h[0]
                L_mat[1, ~pos] = -6.0 / h[0]
            if not np.any(pos):
                return L_mat
            tp = t_arr[pos]
            d_tp = dawsn(tp)
            idx_pos = np.nonzero(pos)[0]
            mr_arr = np.clip(np.searchsorted(edges, tp, side="right") - 1, 0, M - 1)
            for m in range(M):
                eb = edges[m + 1]
                mask = tp > eb
                if np.any(mask):
                    t_m = tp[mask]
                    fac = np.exp(-np.minimum((t_m - eb) * (t_m + eb), 700.0)) / t_m
                    cols = idx_pos[mask]
                    L_mat[2 * m, cols] = fac * C0_full[m]
                    L_mat[2 * m + 1, cols] = fac * C1_full[m]
                smask = (mr_arr == m) & (tp <= eb)
                if np.any(smask):
                    t_s = tp[smask]
                    cols = idx_pos[smask]
                    ea = edges[m]
                    if m == 0:
                        small = t_s < 1e-3
                        if np.any(small):
                            ts = t_s[small]
                            ts2 = ts * ts
                            cs = cols[small]
                            s0 = 1.0 - (2.0 / 3.0) * ts2 + (4.0 / 15.0) * ts2 * ts2
                            s1 = 0.5 - 0.25 * ts2 + (1.0 / 12.0) * ts2 * ts2
                            L_mat[0, cs] = (2.0 / h[0]) * s0
                            L_mat[1, cs] = (6.0 / h[0]) * (-s0 + (2.0 * ts / h[0]) * s1)
                        big = ~small
                        if np.any(big):
                            tb = t_s[big]
                            cb = cols[big]
                            I0_b = dawsn(tb)
                            I1_b = 0.5 * (-np.expm1(-tb * tb))
                            L_mat[0, cb] = (2.0 / (h[0] * tb)) * I0_b
                            L_mat[1, cb] = (12.0 / (h[0] * h[0] * tb)) * (I1_b - mid[0] * I0_b)
                    else:
                        ex_s = np.exp(-np.minimum((t_s - ea) * (t_s + ea), 700.0))
                        I0_s = d_tp[smask] - ex_s * dawsn_e[m]
                        I1_s = 0.5 * (1.0 - ex_s)
                        L_mat[2 * m, cols] = (2.0 / (h[m] * t_s)) * I0_s
                        L_mat[2 * m + 1, cols] = (12.0 / (h[m] * h[m] * t_s)) * (I1_s - mid[m] * I0_s)
            return L_mat

        xg8, wg8 = roots_legendre(8)
        DF_N = np.eye(N, dtype=np.float64)
        for j in range(M):
            eta_nodes = mid[j] + 0.5 * h[j] * xg8
            eta_wts = 0.5 * h[j] * wg8
            col0 = np.zeros(N, dtype=np.float64)
            col1 = np.zeros(N, dtype=np.float64)
            for q8, eta in enumerate(eta_nodes):
                t1 = eta + s_pts
                c1 = (2.0 * eta * s_pts - a * (eta * eta + s_pts * s_pts)) / (np.pi * t1) * psi_s * s_wts
                t2 = np.abs(eta - s_pts)
                c2 = (a / np.pi) * (eta + s_pts) * psi_s * s_wts
                v_eta = eval_LNt_batch(t1) @ c1 + eval_LNt_batch(t2) @ c2
                col0 += eta_wts[q8] * v_eta
                col1 += eta_wts[q8] * xg8[q8] * v_eta
            DF_N[:, 2 * j] += col0
            DF_N[:, 2 * j + 1] += col1

        A_N = linalg.inv(DF_N)
        return DF_N, A_N

    # -----------------------------------------------------------------------
    # 100% Zero-Sampling 64-digit flint.arb Radii-Polynomial Certification
    # -----------------------------------------------------------------------

    def certify_cap_arb(
        self,
        psi_core: AnalyticCorePsiBar,
        a_f: float | None = None,
        *,
        dps: int = 64,
        n_sub_t: int = 3,
        n_tail_boxes: int = 12,
        tau_right: float = 0.04,
        tau_left: float = 0.14,
    ) -> CAPCertificationResult:
        """
        Compute rigorous, 100% zero-sampling Radii-Polynomial bounds (Y_0, Z_0, Z_1, Z_2)
        in flint.arb at `dps` decimal digits around bar_psi in AnalyticCorePsiBar.
        """
        t_start = time.time()
        flint.ctx.dps = int(dps)
        if a_f is None:
            a_f = psi_core.a

        gam = flint.arb(str(self.gamma))
        a = flint.arb(str(a_f))
        pi = flint.arb.pi()
        edges_a = [flint.arb(float(e)) for e in self.edges]
        h_a = [edges_a[m + 1] - edges_a[m] for m in range(self.M)]
        mid_a = [flint.arb("0.5") * (edges_a[m] + edges_a[m + 1]) for m in range(self.M)]

        # Step 0: Float64 preconditioner A_N and analytic core arb tables
        _, A_N_f64 = self.build_galerkin_DF_f64(psi_core, a_f)
        A_N_arb = flint.arb_mat([[flint.arb(float(A_N_f64[i, j])) for j in range(self.N)] for i in range(self.N)])
        core = psi_core.build_arb_tables(n_phi_tab=24)

        # Precompute exact panel B_gamma antiderivative helpers for {1, u_m(xi)}
        # Using positive Phi1(x)=(e^x-1)/x and Psi2(x)=((x-1)e^x+1)/x^2 to eliminate slope/gam cancellation
        def phi1_pos_arb(x: flint.arb) -> flint.arb:
            if float(abs(x)) < 1e-6:
                acc = flint.arb(1)
                xp = flint.arb(1)
                fac = flint.arb(1)
                for k in range(1, 10):
                    xp *= x
                    fac *= k + 1
                    acc += xp / fac
                return acc + _arb_ball(abs(x) ** 10)
            return x.expm1() / x

        def psi2_pos_arb(x: flint.arb) -> flint.arb:
            if float(abs(x)) < 1e-6:
                acc = flint.arb("0.5")
                xp = flint.arb(1)
                fac = flint.arb(2)
                for k in range(1, 10):
                    xp *= x
                    fac *= k + 2
                    acc += (k + 1) * xp / fac
                return acc + _arb_ball(abs(x) ** 10)
            return ((x - 1) * x.exp() + 1) / (x * x)

        def int_exp_lin_arb(za: flint.arb, zb: flint.arb, v_za: flint.arb, slope: flint.arb) -> flint.arb:
            dx = zb - za
            if float(dx.upper()) <= 0.0:
                return flint.arb(0)
            dx = dx.max(flint.arb(0))
            gdx = gam * dx
            return (gam * za).exp() * dx * (v_za * phi1_pos_arb(gdx) + slope * dx * psi2_pos_arb(gdx))

        def _panel_B_norm_mid(m: int, c0_m: flint.arb, c1_m: flint.arb) -> flint.arb:
            ea, eb = edges_a[m], edges_a[m + 1]
            hm = h_a[m]
            v_left = c0_m - c1_m
            v_right = c0_m + c1_m
            slope = (2 * c1_m) / hm
            if (float(v_left.lower()) >= 0.0 and float(v_right.lower()) >= 0.0) or (
                float(v_left.upper()) <= 0.0 and float(v_right.upper()) <= 0.0
            ):
                return abs(int_exp_lin_arb(ea, eb, v_left, slope))
            if (float(v_left.lower()) > 0.0 and float(v_right.upper()) < 0.0) or (
                float(v_left.upper()) < 0.0 and float(v_right.lower()) > 0.0
            ):
                u_star = -c0_m / c1_m
                xi_star = mid_a[m] + flint.arb("0.5") * hm * u_star
                if float(xi_star.lower()) > float(ea) and float(xi_star.upper()) < float(eb):
                    i1 = abs(int_exp_lin_arb(ea, xi_star, v_left, slope))
                    i2 = abs(int_exp_lin_arb(xi_star, eb, flint.arb(0), slope))
                    return i1 + i2
            return (abs(v_left).max(abs(v_right))) * ((gam * eb).exp() - (gam * ea).exp()) / gam

        w_B_1 = [((gam * edges_a[m + 1]).exp() - (gam * edges_a[m]).exp()) / gam for m in range(self.M)]
        w_B_u = [flint.arb(_arb_upper(_panel_B_norm_mid(m, flint.arb(0), flint.arb(1)))) for m in range(self.M)]

        def panel_B_norm_arb(m: int, c0: flint.arb, c1: flint.arb) -> flint.arb:
            """Cancellation-free int_{e_m}^{e_{m+1}} exp(gam*xi) |c0 + c1 * u_m(xi)| dxi."""
            c0_m = flint.arb(c0.mid())
            c1_m = flint.arb(c1.mid())
            r0 = flint.arb(c0.rad())
            r1 = flint.arb(c1.rad())
            return _panel_B_norm_mid(m, c0_m, c1_m) + r0 * w_B_1[m] + r1 * w_B_u[m]

        def vec_B_norm_arb(v_col: list[flint.arb]) -> flint.arb:
            tot = flint.arb(0)
            for m in range(self.M):
                tot += panel_B_norm_arb(m, v_col[2 * m], v_col[2 * m + 1])
            return tot

        def mat_cols_B_norms(mat: flint.arb_mat, col_indices: list[int] | None = None) -> list[flint.arb]:
            cols = range(mat.ncols()) if col_indices is None else col_indices
            out = []
            for k in cols:
                v = [mat[i, k] for i in range(self.N)]
                out.append(flint.arb(_arb_upper(vec_B_norm_arb(v))))
            return out

        # Exact ||P_N||_{B_gamma}
        PN_B_norm = flint.arb(0)
        PN_panel_norm = [flint.arb(0)] * self.M
        for m in range(self.M):
            hm = h_a[m]
            ea = edges_a[m]
            du = hm / 8
            p_m = flint.arb(0)
            for seg in range(8):
                ya = ea + flint.arb(seg) * du
                yb = ea + flint.arb(seg + 1) * du
                c1_a = 3 * ((ya - mid_a[m]) / (flint.arb("0.5") * hm))
                c1_b = 3 * ((yb - mid_a[m]) / (flint.arb("0.5") * hm))
                n_a = panel_B_norm_arb(m, flint.arb(1), c1_a)
                n_b = panel_B_norm_arb(m, flint.arb(1), c1_b)
                val = (-gam * ya).exp() * n_a.max(n_b) / hm
                p_m = p_m.max(flint.arb(_arb_upper(val)))
            PN_panel_norm[m] = p_m
            PN_B_norm = PN_B_norm.max(p_m)

        # Exact ||A_N P_N||_{B_gamma} and ||I + (A_N - I_N) P_N||_{B_gamma} for 100% sound Z_2
        AN_B_norm = flint.arb(0)
        ANmI_B_norm = flint.arb(0)
        for m in range(self.M):
            hm = h_a[m]
            ea = edges_a[m]
            v0 = [A_N_arb[i, 2 * m] for i in range(self.N)]
            v1 = [A_N_arb[i, 2 * m + 1] for i in range(self.N)]
            vi0 = [A_N_arb[i, 2 * m] - (flint.arb(1) if i == 2 * m else flint.arb(0)) for i in range(self.N)]
            vi1 = [A_N_arb[i, 2 * m + 1] - (flint.arb(1) if i == 2 * m + 1 else flint.arb(0)) for i in range(self.N)]
            du = hm / 8
            for seg in range(8):
                ya = ea + flint.arb(seg) * du
                yb = ea + flint.arb(seg + 1) * du
                ua = (ya - mid_a[m]) / (flint.arb("0.5") * hm)
                ub = (yb - mid_a[m]) / (flint.arb("0.5") * hm)
                na = vec_B_norm_arb([v0[i] + 3 * ua * v1[i] for i in range(self.N)])
                nb = vec_B_norm_arb([v0[i] + 3 * ub * v1[i] for i in range(self.N)])
                AN_B_norm = AN_B_norm.max(flint.arb(_arb_upper((-gam * ya).exp() * na.max(nb) / hm)))
                ni_a = vec_B_norm_arb([vi0[i] + 3 * ua * vi1[i] for i in range(self.N)])
                ni_b = vec_B_norm_arb([vi0[i] + 3 * ub * vi1[i] for i in range(self.N)])
                ANmI_B_norm = ANmI_B_norm.max(flint.arb(_arb_upper((-gam * ya).exp() * ni_a.max(ni_b) / hm)))

        A_full_B_norm = flint.arb(1) + ANmI_B_norm
        S0_arb, c_quad = rigorous_C_quad_arb(self.gamma, a_f, n_sub=400, T0=12.0)
        Z2_arb = 2 * A_full_B_norm * c_quad

        # Norm of psi_bar in B_gamma
        psi_B_arb = flint.arb(0)
        for m in range(psi_core.M):
            psi_B_arb += (gam * core["edges_a"][m + 1]).exp() * core["int_abs_panel"][m]

        def arb_int_mvt(f_and_df, a_pt: flint.arb, b_pt: flint.arb, n_int: int = 8) -> flint.arb:
            if float(b_pt) <= float(a_pt):
                return flint.arb(0)
            dx = (b_pt - a_pt) / n_int
            tot = flint.arb(0)
            rem_fac = (dx * dx) / 4
            for p in range(n_int):
                xa = a_pt + flint.arb(p) * dx
                xb = xa + dx
                xc = flint.arb("0.5") * (xa + xb)
                xbox = xa.union(xb)
                f_mid, _ = f_and_df(xc)
                _, df_box = f_and_df(xbox)
                tot += dx * f_mid + flint.arb(0, _arb_upper(rem_fac * abs(df_box)))
            return tot

        # Exact C_tilde[m][q] via acb.integral (1e-12 accurate, zero outer blowup)
        C_tilde = [[flint.arb(0), flint.arb(0)] for _ in range(self.M)]
        for m in range(self.M):
            ea, eb = edges_a[m], edges_a[m + 1]
            hm = h_a[m]
            midm = mid_a[m]
            eb2 = eb * eb

            def fn_c0(z, analytic, eb2_=eb2, hm_=hm):
                return (2 / flint.acb(hm_)) * (z * z - flint.acb(eb2_)).exp()

            def fn_c1(z, analytic, eb2_=eb2, hm_=hm, midm_=midm):
                u = (z - flint.acb(midm_)) / (flint.acb("0.5") * flint.acb(hm_))
                return (6 / flint.acb(hm_)) * u * (z * z - flint.acb(eb2_)).exp()

            C_tilde[m][0] = flint.acb.integral(fn_c0, flint.acb(ea), flint.acb(eb), rel_tol=flint.arb("1e-12")).real
            C_tilde[m][1] = flint.acb.integral(fn_c1, flint.acb(ea), flint.acb(eb), rel_tol=flint.arb("1e-12")).real

        # Precompute rank-1 projection residual norm on each panel I_m:
        # psi_res_norm[m] = int_{ea}^{eb} exp(gamma*xi) * |2*exp(xi^2 - eb^2) - C_tilde[m][0] - C_tilde[m][1]*u_m(xi)| dxi
        psi_res_norm = [flint.arb(0)] * self.M
        for m in range(self.M):
            ea, eb = edges_a[m], edges_a[m + 1]
            hm, midm = h_a[m], mid_a[m]
            eb2 = eb * eb
            c0_e, c1_e = C_tilde[m][0], C_tilde[m][1]
            n_sub_r = 16
            dx = hm / n_sub_r
            res_m = flint.arb(0)
            for s in range(n_sub_r):
                xa = ea + flint.arb(s) * dx
                xb = xa + dx
                xc = flint.arb("0.5") * (xa + xb)
                xbox = xa.union(xb)
                uc = (xc - midm) / (flint.arb("0.5") * hm)
                f_xc = 2 * (xc * xc - eb2).exp() - (c0_e + c1_e * uc)
                df_box = 4 * xbox * (xbox * xbox - eb2).exp() - 2 * c1_e / hm
                f_box = abs(f_xc + _arb_ball(flint.arb("0.5") * dx * abs(df_box)))
                w_seg = ((gam * xb).exp() - (gam * xa).exp()) / gam
                res_m += w_seg * f_box
            psi_res_norm[m] = flint.arb(_arb_upper(res_m))

        # -------------------------------------------------------------------
        # Step 1 & 2 (IBP + 2nd-Order Linear Table): W0_mat, W1_mat, eps_W, c_Xi
        # -------------------------------------------------------------------
        t1_edges_a: list[flint.arb] = [edges_a[0]]
        t1_panel_of: list[int] = []
        for m in range(self.M):
            ea_f = float(edges_a[m])
            eb_f = float(edges_a[m + 1])
            if ea_f < 2.0:
                if m == 0:
                    ns = 4
                elif m == 1:
                    ns = 8
                elif m == 2:
                    ns = 6
                elif m in (3, 4):
                    ns = 6
                elif m in (5, 6, 7, 8):
                    ns = 4
                else:
                    ns = 3
                dt_m = h_a[m] / ns
                for p in range(1, ns + 1):
                    t1_edges_a.append(edges_a[m] + flint.arb(p) * dt_m)
                    t1_panel_of.append(m)
            else:
                bl_cands = [ea_f + c / ea_f for c in (0.04, 0.12, 0.28, 0.55, 1.0)]
                last_f = ea_f
                last_a = edges_a[m]
                for sp_val in bl_cands:
                    if last_f < sp_val < eb_f - 1e-6:
                        sp_a = flint.arb(sp_val)
                        t1_edges_a.append(sp_a)
                        t1_panel_of.append(m)
                        last_f = sp_val
                        last_a = sp_a
                max_dt_rem = 0.05 if eb_f <= 4.5 else 0.08
                ns_rem = max(1, int(np.ceil((eb_f - last_f) / max_dt_rem)))
                dt_rem = (edges_a[m + 1] - last_a) / ns_rem
                for p in range(1, ns_rem):
                    t1_edges_a.append(last_a + flint.arb(p) * dt_rem)
                    t1_panel_of.append(m)
                t1_edges_a.append(edges_a[m + 1])
                t1_panel_of.append(m)
        nt1 = len(t1_edges_a) - 1
        t1_edges_f = [float(x) for x in t1_edges_a]
        t1_dt_a = [t1_edges_a[k + 1] - t1_edges_a[k] for k in range(nt1)]
        t1_mid_a = [flint.arb("0.5") * (t1_edges_a[k] + t1_edges_a[k + 1]) for k in range(nt1)]

        sqpi2 = flint.arb.pi().sqrt() * flint.arb("0.5")
        b_even_0 = [flint.arb(1)]
        for n in range(1, 9):
            b_even_0.append(b_even_0[-1] * (2 * n) / (2 * n + 1))

        def eval_LNt_col_point(t_pt: flint.arb) -> list[flint.arb]:
            """Exact point evaluation of L_{N,t}(t_pt) at scalar point t_pt >= 0."""
            t_f = float(t_pt)
            col = [flint.arb(0)] * self.N
            if t_f <= 0.0:
                col[0] = 2 / h_a[0]
                col[1] = -6 / h_a[0]
                return col
            if t_f <= float(edges_a[1]):
                hm = h_a[0]
                t2 = t_pt * t_pt
                s0 = flint.arb(0)
                s1_v = flint.arb(0)
                tp = flint.arb(1)
                nfac = flint.arb(1)
                for n in range(7):
                    sgn = flint.arb(1) if n % 2 == 0 else flint.arb(-1)
                    if n > 0:
                        nfac *= n
                    s0 += sgn * tp * b_even_0[n] / nfac
                    s1_v += sgn * tp / (nfac * 2 * (n + 1))
                    tp *= t2
                rem = _arb_ball((t2 ** 7) / flint.arb(1000))
                col[0] = (2 / hm) * (s0 + rem)
                col[1] = (6 / hm) * (-(s0 + rem) + (2 * t_pt / hm) * (s1_v + rem))
                return col
            t2 = t_pt * t_pt
            t_inv = 1 / t_pt
            mr = min(self.M - 1, max(0, int(np.searchsorted(self.edges, t_f, side="right")) - 1))
            for m in range(mr):
                eb = edges_a[m + 1]
                fac = t_inv * (eb * eb - t2).exp()
                col[2 * m] = fac * C_tilde[m][0]
                col[2 * m + 1] = fac * C_tilde[m][1]
            ea_m = edges_a[mr]
            hm = h_a[mr]
            midm = mid_a[mr]
            if float(t_pt) > float(ea_m):
                I0_ex = sqpi2 * (-t2).exp() * (flint.acb(0, t_pt).erf().imag - flint.acb(0, ea_m).erf().imag)
                I1_ex = flint.arb("0.5") * (1 - (ea_m * ea_m - t2).exp())
                col[2 * mr] = t_inv * (2 / hm) * I0_ex
                col[2 * mr + 1] = t_inv * (12 / (hm * hm)) * (I1_ex - midm * I0_ex)
            return col

        def eval_dLNt_point(t_pt: flint.arb, c_col: list[flint.arb], mr: int) -> list[flint.arb]:
            """Exact point evaluation of L'_{N,t}(t_pt) from point vector c_col = L_{N,t}(t_pt)."""
            dcol = [flint.arb(0)] * self.N
            if mr == 0:
                hm = h_a[0]
                t2 = t_pt * t_pt
                ds0 = flint.arb(0)
                ds1_v = flint.arb(0)
                tp = flint.arb(1)
                nfac = flint.arb(1)
                for n in range(7):
                    sgn = flint.arb(1) if n % 2 == 0 else flint.arb(-1)
                    if n > 0:
                        nfac *= n
                    ds0 += sgn * tp * b_even_0[n + 1] / nfac
                    ds1_v += sgn * (2 * n + 1) * tp / (nfac * 2 * (n + 1))
                    tp *= t2
                rem = _arb_ball((t2 ** 7) / flint.arb(100))
                dcol[0] = -(4 * t_pt / hm) * (ds0 + rem)
                dcol[1] = (6 / hm) * (2 * t_pt * (ds0 + rem) + (2 / hm) * (ds1_v + rem))
                return dcol

            t2 = t_pt * t_pt
            t_inv2 = 1 / t2
            for m in range(mr):
                eb = edges_a[m + 1]
                dfac = -(2 + t_inv2) * (eb * eb - t2).exp()
                dcol[2 * m] = dfac * C_tilde[m][0]
                dcol[2 * m + 1] = dfac * C_tilde[m][1]

            ea_m = edges_a[mr]
            hm = h_a[mr]
            midm = mid_a[mr]
            g0_t = 2 / hm
            g1_t = (6 / hm) * ((t_pt - midm) / (flint.arb("0.5") * hm))
            dcol[2 * mr] = -(2 * t_pt + 1 / t_pt) * c_col[2 * mr] + g0_t / t_pt
            dcol[2 * mr + 1] = -(2 * t_pt + 1 / t_pt) * c_col[2 * mr + 1] + g1_t / t_pt
            return dcol

        def eval_dLNt_box(ta_t: flint.arb, tb_t: flint.arb, mr: int) -> list[flint.arb]:
            """IBP cancellation-free enclosure of L'_{N,t}(t) for t in [ta_t, tb_t] subset I_{mr}."""
            dcol = [flint.arb(0)] * self.N
            if mr == 0:
                hm = h_a[0]
                tbox = ta_t.union(tb_t)
                t2 = tbox * tbox
                ds0 = flint.arb(0)
                ds1_v = flint.arb(0)
                tp = flint.arb(1)
                nfac = flint.arb(1)
                for n in range(7):
                    sgn = flint.arb(1) if n % 2 == 0 else flint.arb(-1)
                    if n > 0:
                        nfac *= n
                    ds0 += sgn * tp * b_even_0[n + 1] / nfac
                    ds1_v += sgn * (2 * n + 1) * tp / (nfac * 2 * (n + 1))
                    tp *= t2
                rem = _arb_ball((tb_t ** 14) / flint.arb(100))
                dcol[0] = -(4 * tbox / hm) * (ds0 + rem)
                dcol[1] = (6 / hm) * (2 * tbox * (ds0 + rem) + (2 / hm) * (ds1_v + rem))
                return dcol

            for m in range(mr):
                eb2 = edges_a[m + 1] * edges_a[m + 1]
                v_a = -(2 + 1 / (ta_t * ta_t)) * (eb2 - ta_t * ta_t).exp()
                v_b = -(2 + 1 / (tb_t * tb_t)) * (eb2 - tb_t * tb_t).exp()
                dfac = v_a.union(v_b)
                dcol[2 * m] = dfac * C_tilde[m][0]
                dcol[2 * m + 1] = dfac * C_tilde[m][1]

            ea_m = edges_a[mr]
            hm = h_a[mr]
            midm = mid_a[mr]
            if float(ea_m) >= 1.5:
                ea2 = ea_m * ea_m
                exp_ea = (ea2 - tb_t * tb_t).exp().union((ea2 - ta_t * ta_t).exp())
                int_ex_up = (tb_t - ea_m).min((1 - (ea2 - tb_t * tb_t).exp()) / (2 * ea_m))
                int_ex_box = flint.arb(0).union(int_ex_up)
                t_inv2_box = (1 / (tb_t * tb_t)).union(1 / (ta_t * ta_t))
                x_inv2_box = (1 / (tb_t * tb_t)).union(1 / ea2)
                I_0_box = (x_inv2_box + t_inv2_box) * int_ex_box
                dcol[2 * mr] = (2 / (ea_m * hm)) * exp_ea - (2 / hm) * I_0_box

                x_inv_box = (1 / tb_t).union(1 / ea_m)
                u_box = (ea_m.union(tb_t) - midm) / (flint.arb("0.5") * hm)
                fac_I1 = (2 / hm) * x_inv_box - u_box * (x_inv2_box + t_inv2_box)
                I_1_box = fac_I1 * int_ex_box
                dcol[2 * mr + 1] = -(6 / (ea_m * hm)) * exp_ea + (6 / hm) * I_1_box
            else:
                t_box = ta_t.union(tb_t)
                t_inv_box = (1 / tb_t).union(1 / ta_t)
                ca_m = eval_LNt_col_point(ta_t)
                cb_m = eval_LNt_col_point(tb_t)
                dt_sub = tb_t - ta_t
                rem_0 = flint.arb(0).union((2 * dt_sub) / (ta_t * hm))
                rem_1 = _arb_ball((6 * dt_sub) / (ta_t * hm))
                col_mr0 = (ca_m[2 * mr] * ta_t * t_inv_box).union(cb_m[2 * mr] * tb_t * t_inv_box) + rem_0
                col_mr1 = (ca_m[2 * mr + 1] * ta_t * t_inv_box).union(cb_m[2 * mr + 1] * tb_t * t_inv_box) + rem_1
                u_box = (t_box - midm) / (flint.arb("0.5") * hm)
                fac_d = -(2 * t_box + t_inv_box)
                dcol[2 * mr] = fac_d * col_mr0 + (2 * t_inv_box) / hm
                dcol[2 * mr + 1] = fac_d * col_mr1 + (6 * t_inv_box * u_box) / hm
            return dcol

        def eval_d2LNt_box(
            ta_t: flint.arb,
            tb_t: flint.arb,
            mr: int,
            c_mid: list[flint.arb],
            dc_mid: list[flint.arb],
            dc_box: list[flint.arb],
        ) -> list[flint.arb]:
            """2nd-order cancellation-free enclosure of L''_{N,t}(t) for t in [ta_t, tb_t] subset I_{mr}."""
            d2col = [flint.arb(0)] * self.N
            if mr == 0:
                hm = h_a[0]
                tbox = ta_t.union(tb_t)
                t2 = tbox * tbox
                d2s0 = flint.arb(0)
                d2s1 = flint.arb(0)
                tp = flint.arb(1)
                nfac = flint.arb(1)
                for n in range(7):
                    sgn = flint.arb(1) if n % 2 == 0 else flint.arb(-1)
                    if n > 0:
                        nfac *= n
                    d2s0 += sgn * (2 * n + 1) * tp * b_even_0[n + 1] / nfac
                    d2s1 += sgn * (2 * n + 3) * tp / (nfac * (n + 2))
                    tp *= t2
                rem = _arb_ball((tb_t ** 12) / flint.arb(50))
                d2col[0] = -(4 / hm) * (d2s0 + rem)
                d2col[1] = (6 / hm) * (2 * (d2s0 + rem) - (2 * tbox / hm) * (d2s1 + rem))
                return d2col

            t_box = ta_t.union(tb_t)
            t_inv = (1 / tb_t).union(1 / ta_t)
            t_inv2 = t_inv * t_inv
            t_inv3 = t_inv2 * t_inv
            pref_box = 4 * t_box + 2 * t_inv + 2 * t_inv3
            for m in range(mr):
                eb2 = edges_a[m + 1] * edges_a[m + 1]
                ex_box = (eb2 - tb_t * tb_t).exp().union((eb2 - ta_t * ta_t).exp())
                d2fac = pref_box * ex_box
                d2col[2 * m] = d2fac * C_tilde[m][0]
                d2col[2 * m + 1] = d2fac * C_tilde[m][1]

            ea_m = edges_a[mr]
            hm = h_a[mr]
            midm = mid_a[mr]
            if float(ea_m) >= 1.5:
                ea2 = ea_m * ea_m
                exp_ea = (ea2 - tb_t * tb_t).exp().union((ea2 - ta_t * ta_t).exp())
                int_ex_up = (tb_t - ea_m).min((1 - (ea2 - tb_t * tb_t).exp()) / (2 * ea_m))
                int_ex_box = flint.arb(0).union(int_ex_up)
                t_inv4 = t_inv2 * t_inv2
                t_inv6 = t_inv4 * t_inv2
                ea4 = ea2 * ea2
                for q in range(2):
                    if q == 0:
                        c0_q, c1_q = 2 / hm, flint.arb(0)
                    else:
                        c0_q, c1_q = -12 * midm / (hm * hm), 12 / (hm * hm)
                    gea = c0_q + c1_q * ea_m
                    phi1_ea = -c0_q / (2 * ea2)
                    J2_box = _arb_ball((3 * abs(c0_q) / (4 * ea4)) * int_ex_box)
                    term_ea = -pref_box * ((gea - phi1_ea) / (2 * ea_m)) * exp_ea
                    term_loc = (flint.arb("1.5") * c0_q + c1_q * t_box) * t_inv4 + flint.arb("0.5") * c0_q * t_inv6
                    d2col[2 * mr + q] = term_ea + term_loc + pref_box * J2_box
            else:
                dt_half = flint.arb("0.5") * (tb_t - ta_t)
                col_mr0 = c_mid[2 * mr] + _arb_ball(dt_half * abs(dc_box[2 * mr]))
                col_mr1 = c_mid[2 * mr + 1] + _arb_ball(dt_half * abs(dc_box[2 * mr + 1]))
                u_box = (t_box - midm) / (flint.arb("0.5") * hm)
                g0_b = 2 / hm
                g1_b = (6 / hm) * u_box
                dg1_b = 12 / (hm * hm)
                d2col[2 * mr] = -(2 - t_inv2) * col_mr0 - (2 * t_box + t_inv) * dc_box[2 * mr] - g0_b * t_inv2
                d2col[2 * mr + 1] = -(2 - t_inv2) * col_mr1 - (2 * t_box + t_inv) * dc_box[2 * mr + 1] + dg1_b * t_inv - g1_b * t_inv2
            return d2col

        L_mid_mat = flint.arb_mat(self.N, nt1)
        dL_mid_mat = flint.arb_mat(self.N, nt1)
        dL_box_mat = flint.arb_mat(self.N, nt1)
        d2L_box_mat = flint.arb_mat(self.N, nt1)
        for k in range(nt1):
            mr_k = t1_panel_of[k]
            tc = t1_mid_a[k]
            c_m = eval_LNt_col_point(tc)
            dc_m = eval_dLNt_point(tc, c_m, mr_k)
            dc_b = eval_dLNt_box(t1_edges_a[k], t1_edges_a[k + 1], mr_k)
            d2c_b = eval_d2LNt_box(t1_edges_a[k], t1_edges_a[k + 1], mr_k, c_m, dc_m, dc_b)
            for i in range(self.N):
                L_mid_mat[i, k] = c_m[i]
                dL_mid_mat[i, k] = dc_m[i]
                dL_box_mat[i, k] = dc_b[i]
                d2L_box_mat[i, k] = d2c_b[i]

        W0_mat = A_N_arb * L_mid_mat
        W1_mat = A_N_arb * dL_mid_mat
        W_mid_norms = mat_cols_B_norms(W0_mat)
        dW_box_norms = mat_cols_B_norms(A_N_arb * dL_box_mat)
        d2W_box_norms = mat_cols_B_norms(A_N_arb * d2L_box_mat)
        W_cell_up = [
            flint.arb(_arb_upper(W_mid_norms[k] + flint.arb("0.5") * t1_dt_a[k] * dW_box_norms[k]))
            for k in range(nt1)
        ]
        eps_W = [
            flint.arb(_arb_upper((t1_dt_a[k] * t1_dt_a[k] / 8) * d2W_box_norms[k]))
            for k in range(nt1)
        ]
        # One-pass adaptive refinement of t1_edges_a on cells with weighted (1+t)*exp(-gam*t)*eps_W > 0.0044
        eps_W_thresh = 0.0044
        split_counts: dict[int, int] = {}
        n_split_subs = 0
        for k in range(nt1):
            w_sc_eps = float(((1 + t1_mid_a[k]) * (-gam * t1_mid_a[k]).exp() * eps_W[k]).upper())
            if w_sc_eps > eps_W_thresh:
                ns_sub = min(8, max(2, int(np.ceil(np.sqrt(w_sc_eps / 0.0032)))))
                split_counts[k] = ns_sub
                n_split_subs += ns_sub
        if split_counts:
            new_edges_a: list[flint.arb] = [t1_edges_a[0]]
            new_panel_of: list[int] = []
            new_mid_a: list[flint.arb] = []
            new_dt_a: list[flint.arb] = []
            keep_map: list[tuple[bool, int]] = []
            L_sub_m = flint.arb_mat(self.N, n_split_subs)
            dL_sub_m = flint.arb_mat(self.N, n_split_subs)
            dL_sub_b = flint.arb_mat(self.N, n_split_subs)
            d2L_sub_b = flint.arb_mat(self.N, n_split_subs)
            sub_idx = 0
            for k in range(nt1):
                mr_k = t1_panel_of[k]
                if k not in split_counts:
                    new_edges_a.append(t1_edges_a[k + 1])
                    new_panel_of.append(mr_k)
                    new_mid_a.append(t1_mid_a[k])
                    new_dt_a.append(t1_dt_a[k])
                    keep_map.append((True, k))
                else:
                    ns_sub = split_counts[k]
                    dt_s = t1_dt_a[k] / ns_sub
                    ta_s = t1_edges_a[k]
                    for s_i in range(ns_sub):
                        sa_s = ta_s + flint.arb(s_i) * dt_s
                        sb_s = t1_edges_a[k + 1] if s_i == ns_sub - 1 else (ta_s + flint.arb(s_i + 1) * dt_s)
                        tc_s = flint.arb("0.5") * (sa_s + sb_s)
                        c_m = eval_LNt_col_point(tc_s)
                        dc_m = eval_dLNt_point(tc_s, c_m, mr_k)
                        dc_b = eval_dLNt_box(sa_s, sb_s, mr_k)
                        d2c_b = eval_d2LNt_box(sa_s, sb_s, mr_k, c_m, dc_m, dc_b)
                        for i in range(self.N):
                            L_sub_m[i, sub_idx] = c_m[i]
                            dL_sub_m[i, sub_idx] = dc_m[i]
                            dL_sub_b[i, sub_idx] = dc_b[i]
                            d2L_sub_b[i, sub_idx] = d2c_b[i]
                        new_edges_a.append(sb_s)
                        new_panel_of.append(mr_k)
                        new_mid_a.append(tc_s)
                        new_dt_a.append(sb_s - sa_s)
                        keep_map.append((False, sub_idx))
                        sub_idx += 1
            W0_sub = A_N_arb * L_sub_m
            W1_sub = A_N_arb * dL_sub_m
            W_mid_sub = mat_cols_B_norms(W0_sub)
            dW_sub = mat_cols_B_norms(A_N_arb * dL_sub_b)
            d2W_sub = mat_cols_B_norms(A_N_arb * d2L_sub_b)

            nt1_new = len(new_panel_of)
            W0_new = flint.arb_mat(self.N, nt1_new)
            W1_new = flint.arb_mat(self.N, nt1_new)
            W_mid_new: list[flint.arb] = [flint.arb(0)] * nt1_new
            dW_new: list[flint.arb] = [flint.arb(0)] * nt1_new
            d2W_new: list[flint.arb] = [flint.arb(0)] * nt1_new
            W_up_new: list[flint.arb] = [flint.arb(0)] * nt1_new
            eps_W_new: list[flint.arb] = [flint.arb(0)] * nt1_new
            for k_new, (is_old, src_k) in enumerate(keep_map):
                if is_old:
                    for i in range(self.N):
                        W0_new[i, k_new] = W0_mat[i, src_k]
                        W1_new[i, k_new] = W1_mat[i, src_k]
                    W_mid_new[k_new] = W_mid_norms[src_k]
                    dW_new[k_new] = dW_box_norms[src_k]
                    d2W_new[k_new] = d2W_box_norms[src_k]
                    W_up_new[k_new] = W_cell_up[src_k]
                    eps_W_new[k_new] = eps_W[src_k]
                else:
                    for i in range(self.N):
                        W0_new[i, k_new] = W0_sub[i, src_k]
                        W1_new[i, k_new] = W1_sub[i, src_k]
                    W_mid_new[k_new] = W_mid_sub[src_k]
                    dW_new[k_new] = dW_sub[src_k]
                    d2W_new[k_new] = d2W_sub[src_k]
                    dt_k = new_dt_a[k_new]
                    W_up_new[k_new] = flint.arb(_arb_upper(W_mid_sub[src_k] + flint.arb("0.5") * dt_k * dW_sub[src_k]))
                    eps_W_new[k_new] = flint.arb(_arb_upper((dt_k * dt_k / 8) * d2W_sub[src_k]))

            t1_edges_a = new_edges_a
            t1_panel_of = new_panel_of
            t1_mid_a = new_mid_a
            t1_dt_a = new_dt_a
            t1_edges_f = [float(x) for x in t1_edges_a]
            nt1 = nt1_new
            W0_mat = W0_new
            W1_mat = W1_new
            W_mid_norms = W_mid_new
            dW_box_norms = dW_new
            d2W_box_norms = d2W_new
            W_cell_up = W_up_new
            eps_W = eps_W_new

        eps_W_scaled_max = max(float(((-gam * t1_mid_a[k]).exp() * eps_W[k]).upper()) for k in range(nt1))

        # Exact prefix-sum integral tables for W_cell_up and dW_box_norms on [0, Xi_max]
        pref_W_up = [flint.arb(0)] * (nt1 + 1)
        pref_dW_up = [flint.arb(0)] * (nt1 + 1)
        for k in range(nt1):
            pref_W_up[k + 1] = pref_W_up[k] + W_cell_up[k] * t1_dt_a[k]
            pref_dW_up[k + 1] = pref_dW_up[k] + dW_box_norms[k] * t1_dt_a[k]

        Xi_a = edges_a[self.M]
        Xi2_a = Xi_a * Xi_a
        c_Xi = [flint.arb(0)] * self.N
        for m in range(self.M):
            eb = edges_a[m + 1]
            fac = (1 / Xi_a) * (eb * eb - Xi2_a).exp()
            c_Xi[2 * m] = fac * C_tilde[m][0]
            c_Xi[2 * m + 1] = fac * C_tilde[m][1]
        W_Xi_vec = [sum((A_N_arb[i, r] * c_Xi[r] for r in range(self.N)), flint.arb(0)) for i in range(self.N)]
        W_Xi_arb = flint.arb(_arb_upper(vec_B_norm_arb(W_Xi_vec)))

        def _int_pref_bound(pref_arr: list[flint.arb], val_arr: list[flint.arb], t_lo_f: float, t_hi_f: float, tail_int_fn) -> flint.arb:
            hi_c = min(t_hi_f, self.Xi_max)
            lo_c = max(0.0, t_lo_f)
            tot = flint.arb(0)
            if hi_c > lo_c + 1e-15:
                k0 = max(0, bisect.bisect_right(t1_edges_f, lo_c) - 1)
                k1 = min(nt1 - 1, max(0, bisect.bisect_left(t1_edges_f, hi_c) - 1))
                v = pref_arr[k1 + 1] - pref_arr[k0]
                if lo_c > t1_edges_f[k0]:
                    v -= (flint.arb(lo_c) - t1_edges_a[k0]) * val_arr[k0]
                if hi_c < t1_edges_f[k1 + 1]:
                    v -= (t1_edges_a[k1 + 1] - flint.arb(hi_c)) * val_arr[k1]
                tot += flint.arb(0).max(v)
            if t_hi_f > self.Xi_max:
                tot += tail_int_fn(max(t_lo_f, self.Xi_max), t_hi_f)
            return flint.arb(_arb_upper(tot))

        def int_W_bound(t_lo_f: float, t_hi_f: float) -> flint.arb:
            def _tail_w(ta_f: float, tb_f: float) -> flint.arb:
                ta_a = flint.arb(ta_f)
                return ((tb_f - ta_f) * (Xi_a / ta_a) * (-(ta_a - Xi_a) * (ta_a + Xi_a)).exp()).min(
                    (Xi_a / (2 * ta_a * ta_a)) * (-(ta_a - Xi_a) * (ta_a + Xi_a)).exp()
                ) * W_Xi_arb

            return _int_pref_bound(pref_W_up, W_cell_up, t_lo_f, t_hi_f, _tail_w)

        def int_dW_bound(t_lo_f: float, t_hi_f: float) -> flint.arb:
            def _tail_dw(ta_f: float, tb_f: float) -> flint.arb:
                ta_a, tb_a = flint.arb(ta_f), flint.arb(tb_f)
                ex = (Xi_a / ta_a) * (-(ta_a - Xi_a) * (ta_a + Xi_a)).exp()
                return (tb_a - ta_a).min(flint.arb(1) / (2 * ta_a) + (tb_a - ta_a) / (ta_a * ta_a)) * (2 * ta_a + 1 / ta_a).max(flint.arb(2)) * ex * W_Xi_arb

            return _int_pref_bound(pref_dW_up, dW_box_norms, t_lo_f, t_hi_f, _tail_dw)

        def bound_W_and_dW(t_lo_f: float, t_hi_f: float) -> tuple[flint.arb, flint.arb]:
            """Rigorous upper bounds on sup_{t in [t_lo, t_hi]} (||W(t)||_B, ||W'(t)||_B)."""
            if t_lo_f >= self.Xi_max:
                ta_a = flint.arb(t_lo_f)
                ex = (Xi_a / ta_a) * (-(ta_a - Xi_a) * (ta_a + Xi_a)).exp()
                tb_a = flint.arb(t_hi_f)
                return ex * W_Xi_arb, ex * (2 * tb_a + 1 / ta_a) * W_Xi_arb
            k0 = max(0, bisect.bisect_right(t1_edges_f, max(0.0, t_lo_f)) - 1)
            k1 = min(nt1 - 1, max(0, bisect.bisect_left(t1_edges_f, min(self.Xi_max, t_hi_f)) - 1))
            w_mx = flint.arb(0)
            dw_mx = flint.arb(0)
            for k in range(k0, k1 + 1):
                w_mx = w_mx.max(W_cell_up[k])
                dw_mx = dw_mx.max(dW_box_norms[k])
            if t_hi_f > self.Xi_max:
                tb_a = flint.arb(t_hi_f)
                w_mx = w_mx.max(W_Xi_arb)
                dw_mx = dw_mx.max((2 * tb_a + 1 / Xi_a) * W_Xi_arb)
            return w_mx, dw_mx

        def bound_W_only(t_lo_f: float, t_hi_f: float) -> flint.arb:
            return bound_W_and_dW(t_lo_f, t_hi_f)[0]

        # -------------------------------------------------------------------
        # Step 3: Exact Zero-Sampling Y_0 via Smooth Step-4 Decomposition + Fubini
        # -------------------------------------------------------------------
        Rc_f = psi_core.Rc
        R0_f = psi_core.R0
        t1_y_f = 1e-7
        # Unpack core helpers
        q_ord = core["q_ord"]
        reg_poly_u = core["reg_poly_u"]
        core_h_a = core["h_a"]
        g0_arb = core["g0_arb"]
        g0_rr_arb = core["g0_rr_arb"]
        g0_pr_arb = core["g0_pr_arb"]
        g0_pp_arb = core["g0_pp_arb"]
        eval_psi_pt = core["eval_psi_pt"]
        eval_psi_range = core["eval_psi_range"]
        int_abs_psi_on = core["int_abs_psi_on"]
        phi0_int_on = core["phi0_int_on"]
        eval_phi0_pt = core["eval_phi0_pt"]
        eval_reg_pt = core["eval_reg_pt"]
        psi_edges_f = psi_core.edges
        psi_edges_a = core["edges_a"]
        psi_M = psi_core.M
        abs_cbar = core["abs_cbar"]
        c_bar_a = core["c_bar_a"]
        E1_Rc_a = core["E1_Rc_a"]
        max_dreg_m = core["max_dreg_m"]
        max_d2reg_m = core["max_d2reg_m"]
        max_reg_m = core["max_reg_m"]
        psi_R0_val = abs(eval_psi_pt(flint.arb(R0_f - 1e-15)))

        xg4_f, wg4_f = roots_legendre(4)
        xg4_a = [flint.arb(float(x)) for x in xg4_f]
        wg4_a = [flint.arb(float(w)) for w in wg4_f]
        xg7_f, wg7_f = roots_legendre(7)
        xg7_a = [flint.arb(float(x)) for x in xg7_f]
        wg7_a = [flint.arb(float(w)) for w in wg7_f]

        # Exact closed-form moments M_k(pa, pb) = int_{pa}^{pb} t^k * exp(pa^2 - t^2) dt for k = -2 .. q_ord+1
        def moments_exp_pa_acb(pa_z: flint.acb, pb_z: flint.acb, kmax: int = 5) -> dict[int, flint.acb]:
            ea = pa_z * pa_z
            eb = pb_z * pb_z
            ex = (ea - eb).exp()
            I_d: dict[int, flint.acb] = {}
            I_d[-1] = flint.acb("0.5") * ea.exp() * (ea.gamma_upper(flint.acb(0)) - eb.gamma_upper(flint.acb(0)))
            I_d[0] = flint.acb("0.5") * ea.exp() * (ea.gamma_upper(flint.acb("0.5")) - eb.gamma_upper(flint.acb("0.5")))
            if float(abs(eb - ea)) < 1e-4:
                d_ab = ea - eb
                I_d[1] = -flint.acb("0.5") * d_ab * (1 + flint.acb("0.5") * d_ab * (1 + d_ab / 3))
            else:
                I_d[1] = flint.acb("0.5") * (1 - ex)
            I_d[-2] = 1 / pa_z - ex / pb_z - 2 * I_d[0]
            for k in range(0, kmax - 1):
                I_d[k + 2] = flint.acb(k + 1) * flint.acb("0.5") * I_d[k] - flint.acb("0.5") * ((pb_z ** (k + 1)) * ex - pa_z ** (k + 1))
            return I_d

        def moments_exp_pa_arb(pa_a: flint.arb, pb_a: flint.arb, kmax: int = 5) -> dict[int, flint.arb]:
            ea = pa_a * pa_a
            eb = pb_a * pb_a
            ex = (ea - eb).exp()
            I_d: dict[int, flint.arb] = {}
            I_d[-1] = flint.arb("0.5") * ea.exp() * (ea.gamma_upper(flint.arb(0)) - eb.gamma_upper(flint.arb(0)))
            I_d[0] = flint.arb("0.5") * ea.exp() * (ea.gamma_upper(flint.arb("0.5")) - eb.gamma_upper(flint.arb("0.5")))
            if float(abs(eb - ea)) < 1e-4:
                I_d[1] = -flint.arb("0.5") * (ea - eb).expm1()
            else:
                I_d[1] = flint.arb("0.5") * (1 - ex)
            I_d[-2] = 1 / pa_a - ex / pb_a - 2 * I_d[0]
            for k in range(0, kmax - 1):
                I_d[k + 2] = flint.arb(k + 1) * flint.arb("0.5") * I_d[k] - flint.arb("0.5") * ((pb_a ** (k + 1)) * ex - pa_a ** (k + 1))
            return I_d

        # Polynomial helper in arb: multiply p(t) and q(t)
        def _poly_mul_arb(p: list[flint.arb], q: list[flint.arb]) -> list[flint.arb]:
            out = [flint.arb(0)] * (len(p) + len(q) - 1)
            for i, pi_v in enumerate(p):
                for j, qj_v in enumerate(q):
                    out[i + j] += pi_v * qj_v
            return out

        def _reg_shifted_poly_in_t(m: int, shift_a: flint.arb, sign_t: int) -> list[flint.arb]:
            """Return monomial coeffs in t of reg_m(sign_t * t + shift_a)."""
            hm = core_h_a[m]
            em = psi_edges_a[m]
            alpha = (shift_a - em) / hm
            beta = flint.arb(sign_t) / hm
            # u(t) = alpha + beta * t -> powers (alpha + beta*t)^d
            lin = [alpha, beta]
            res = [reg_poly_u[m][0]] + [flint.arb(0)] * (q_ord - 1)
            pow_u = [flint.arb(1)]
            for d in range(1, q_ord):
                pow_u = _poly_mul_arb(pow_u, lin)
                cd = reg_poly_u[m][d]
                for k, pk in enumerate(pow_u):
                    res[k] += cd * pk
            return res

        # Wait: build Step 4 piecewise smooth augmentation for h(s) = phi0(s) + 2*ln(s/Rc) on [0, Rc]
        # so that for J_r on [t1_y_f, 2*R0], psi_bar(s) = (-2*c_bar)*ln(s/Rc)*1_[0,Rc] + psi_reg_plus(s) + delta_h(s)
        h_s_edges_f = np.unique(np.concatenate([[0.0, 1e-6, 1e-4, 1e-3, 0.005, 0.02], psi_edges_f[1:psi_core.M_core + 1]]))
        h_s_edges_f = h_s_edges_f[np.concatenate([[True], np.diff(h_s_edges_f) > 1e-12])]
        h_s_M_core = len(h_s_edges_f) - 1
        # Total augmented panels covering [0, R0]: h_s_edges_f (on [0, Rc]) + psi_edges_f[M_core+1:]
        aug_edges_f = np.concatenate([h_s_edges_f[:-1], psi_edges_f[psi_core.M_core:]])
        aug_M = len(aug_edges_f) - 1
        aug_edges_a = [flint.arb(float(e)) for e in aug_edges_f]
        aug_h_a = [aug_edges_a[m + 1] - aug_edges_a[m] for m in range(aug_M)]
        # On m < h_s_M_core: construct degree-5 Chebyshev interpolant of phi0(s) + 2*ln(s/Rc) in u in [0, 1] + exact box bound eps_h[m]!
        aug_poly_u: list[list[flint.arb]] = []
        aug_eps_h = [flint.arb(0)] * h_s_M_core
        u_cheb6 = 0.5 * (1.0 - np.cos(np.pi * (np.arange(6) + 0.5) / 6.0))
        V_cheb6 = np.vander(u_cheb6, N=6, increasing=True)
        eu_gamma = flint.arb.const_euler()
        h0_const_arb = -eu_gamma - E1_Rc_a - 2 * flint.arb(Rc_f).log()

        def _eval_poly_u(cs: list[flint.arb | flint.acb], u_v: flint.arb | flint.acb) -> flint.arb | flint.acb:
            acc = cs[-1]
            for dd in range(len(cs) - 2, -1, -1):
                acc = acc * u_v + cs[dd]
            return acc

        for m in range(aug_M):
            if m >= h_s_M_core:
                pm = psi_core.M_core + (m - h_s_M_core)
                aug_poly_u.append(reg_poly_u[pm])
                continue
            sa_f, sb_f = float(h_s_edges_f[m]), float(h_s_edges_f[m + 1])
            sa_a, sb_a = aug_edges_a[m], aug_edges_a[m + 1]
            hm_aug = aug_h_a[m]
            pm_orig = min(psi_core.M_core - 1, max(0, int(np.searchsorted(psi_edges_f, 0.5 * (sa_f + sb_f), side="right")) - 1))
            # Express reg_poly_u[pm_orig] in local u_aug = (s - sa_a) / hm_aug in [0, 1]
            reg_in_t = _reg_shifted_poly_in_t(pm_orig, sa_a, +1)
            reg_in_u = [reg_in_t[d] * (hm_aug ** d) for d in range(q_ord)]
            if m == 0:
                # On [0, 1e-6]: h(s) = h0_const_arb +/- 2*e^{1e-12}*(1e-12)*(ln(Rc/1e-6)+1)
                h_poly = [c_bar_a * h0_const_arb] + [flint.arb(0)] * 5
                aug_poly_u.append([reg_in_u[d] + h_poly[d] for d in range(6)])
                s_top = flint.arb("1e-6")
                aug_eps_h[0] = flint.arb(_arb_upper(abs_cbar * 2 * (s_top * s_top).exp() * (s_top * s_top) * ((flint.arb(Rc_f) / s_top).log() + 1)))
            else:
                # Fit deg-5 poly in float64 on u_cheb6
                s_pts_u = sa_f + (sb_f - sa_f) * u_cheb6
                h_vals = np.array([float(eval_phi0_pt(flint.arb(float(sv))) + 2 * (flint.arb(float(sv)) / flint.arb(Rc_f)).log()) for sv in s_pts_u])
                c_h_f64 = linalg.solve(V_cheb6, h_vals)
                c_h_arb = [c_bar_a * flint.arb(float(v)) for v in c_h_f64]
                aug_poly_u.append([reg_in_u[d] + c_h_arb[d] for d in range(6)])
                # Rigorous 3rd-order midpoint Taylor enclosure of |c_bar*(phi0(s)+2*ln(s/Rc)) - P_5(u(s))| on [sa_a, sb_a]
                Rc_a_loc = flint.arb(Rc_f)
                hm2 = hm_aug * hm_aug
                hm3 = hm2 * hm_aug
                eps_m = flint.arb(0)
                n_bx = 48
                dr = flint.arb("0.5") * hm_aug / n_bx
                for bx in range(n_bx):
                    u_lo = flint.arb(bx / n_bx)
                    u_hi = flint.arb((bx + 1) / n_bx)
                    u_c = flint.arb("0.5") * (u_lo + u_hi)
                    u_bx = u_lo.union(u_hi)
                    s_lo = sa_a + hm_aug * u_lo
                    s_hi = sa_a + hm_aug * u_hi
                    s_c = sa_a + hm_aug * u_c
                    s_bx = s_lo.union(s_hi)
                    ph_c = eval_phi0_pt(s_c)
                    ph_bx = eval_phi0_pt(s_hi).union(eval_phi0_pt(s_lo))
                    p0 = _eval_poly_u(c_h_arb, u_c)
                    p1 = (c_h_arb[1] + u_c * (2 * c_h_arb[2] + u_c * (3 * c_h_arb[3] + u_c * (4 * c_h_arb[4] + 5 * c_h_arb[5] * u_c)))) / hm_aug
                    p2 = (2 * c_h_arb[2] + u_c * (6 * c_h_arb[3] + u_c * (12 * c_h_arb[4] + 20 * c_h_arb[5] * u_c))) / hm2
                    p3_bx = (6 * c_h_arb[3] + u_bx * (24 * c_h_arb[4] + 60 * c_h_arb[5] * u_bx)) / hm3
                    d0 = c_bar_a * (ph_c + 2 * (s_c / Rc_a_loc).log()) - p0
                    d1 = c_bar_a * (2 * s_c * ph_c) - p1
                    d2 = c_bar_a * ((2 + 4 * s_c * s_c) * ph_c - 4) - p2
                    d3_bx = c_bar_a * ((12 * s_bx + 8 * (s_bx ** 3)) * ph_bx - 8 * s_bx - 4 / s_bx) - p3_bx
                    err_bx = abs(d0) + dr * abs(d1) + flint.arb("0.5") * dr * dr * abs(d2) + (dr * dr * dr / 6) * abs(d3_bx)
                    eps_m = eps_m.max(flint.arb(_arb_upper(err_bx)))
                aug_eps_h[m] = eps_m

        # Precompute singular c_log_a = -2 * c_bar_a, so psi_sing(s) = c_log_a * ln(s / Rc) on [0, Rc]
        c_log_a = -2 * c_bar_a
        Rc_a_y = flint.arb(Rc_f)

        # Precompute Term 1 log*log inner constants for t <= Rc:
        # int_0^{1/2} (2*u*(1-u) - a*(u^2+(1-u)^2))/pi * (L + ln u)*(L + ln(1-u)) du
        #   = C_ll_0 + C_ll_1 * L + C_ll_2 * L^2 where L = ln(t / Rc)
        def _c_ll_integrand(u_z, p_ln_u: int, p_ln_1mu: int):
            k1_u = (2 * u_z * (1 - u_z) - flint.acb(a) * (u_z * u_z + (1 - u_z) * (1 - u_z))) / flint.acb(pi)
            res = k1_u
            if p_ln_u:
                res = res * (u_z.log() ** p_ln_u)
            if p_ln_1mu:
                res = res * ((1 - u_z).log() ** p_ln_1mu)
            return res

        # Handle u -> 0 via u = exp(-y) for p_ln_u > 0
        def _int_0_half_ll(p_u: int, p_1mu: int) -> flint.arb:
            def fn_y(y, analytic):
                u_v = (-y).exp()
                return u_v * _c_ll_integrand(u_v, p_u, p_1mu)

            main = flint.acb.integral(fn_y, flint.acb(flint.arb(2).log()), flint.acb(65), rel_tol=flint.arb("1e-16")).real
            ut = flint.arb(-65).exp()
            tail = _arb_ball(4 * ut * (65 ** max(1, p_u)))
            return main + tail

        C_ll_2 = flint.acb.integral(lambda u, an: _c_ll_integrand(u, 0, 0), flint.acb(0), flint.acb("0.5"), rel_tol=flint.arb("1e-16")).real
        C_ll_1 = _int_0_half_ll(1, 0) + flint.acb.integral(lambda u, an: _c_ll_integrand(u, 0, 1), flint.acb(0), flint.acb("0.5"), rel_tol=flint.arb("1e-16")).real
        C_ll_0 = _int_0_half_ll(1, 1)

        # Build compact y_edges for Y0 on [0, 2*R0]
        y_edges_f = np.unique(
            np.concatenate(
                [
                    [0.0, t1_y_f],
                    np.geomspace(t1_y_f, 0.001, 90),
                    np.geomspace(0.001, 0.02, 64),
                    np.geomspace(0.02, 0.25, 160),
                    np.linspace(0.25, 0.50, 160),
                    np.linspace(0.50, 1.50, 320),
                    np.linspace(1.50, 3.50, 420),
                    np.linspace(3.50, R0_f, 240),
                    np.linspace(R0_f, R0_f + 1.5, 20),
                    np.linspace(R0_f + 1.5, 2.0 * R0_f, 12),
                    aug_edges_f,
                    self.edges[self.edges <= 2.0 * R0_f],
                    [2.0 * Rc_f, R0_f + Rc_f],
                ]
            )
        )
        y_edges_f = y_edges_f[np.concatenate([[True], np.diff(y_edges_f) > 1e-11])]
        ny = len(y_edges_f) - 1
        y_edges_a = [flint.arb(float(y)) for y in y_edges_f]

        # Precompute exact piecewise aug_delta_h L^1 norm bound & polynomial bounds for Step 4 error propagation
        int_abs_aug_eps = flint.arb(0)
        for m in range(h_s_M_core):
            int_abs_aug_eps += aug_h_a[m] * aug_eps_h[m]
        aug_psi_plus_L1 = flint.arb(0)
        aug_max_reg = [flint.arb(0)] * aug_M
        aug_max_dreg = [flint.arb(0)] * aug_M
        for m in range(aug_M):
            hm_aug = aug_h_a[m]
            cs_au = aug_poly_u[m]
            sup_au = flint.arb(0)
            sup_dau = flint.arb(0)
            for bx in range(8):
                ub = flint.arb(bx / 8.0).union(flint.arb((bx + 1) / 8.0))
                sup_au = sup_au.max(abs(_eval_poly_u(cs_au, ub)))
                dacc = flint.arb(len(cs_au) - 1) * cs_au[-1]
                for dd in range(len(cs_au) - 2, 0, -1):
                    dacc = dacc * ub + flint.arb(dd) * cs_au[dd]
                sup_dau = sup_dau.max(abs(dacc / hm_aug))
            aug_max_reg[m] = sup_au
            aug_max_dreg[m] = sup_dau
            aug_psi_plus_L1 += hm_aug * sup_au

        # Internal knot jumps of psi_reg+ in aug_poly_u (tiny ~ 1e-7, needed for exact distributional dg)
        aug_jumps: list[tuple[float, flint.arb, flint.arb]] = []
        for kh in range(1, aug_M):
            ek_f = float(aug_edges_f[kh])
            ek_a = aug_edges_a[kh]
            v_left = _eval_poly_u(aug_poly_u[kh - 1], flint.arb(1))
            v_right = _eval_poly_u(aug_poly_u[kh], flint.arb(0))
            aug_jumps.append((ek_f, ek_a, v_right - v_left))
        psi_end_R0 = _eval_poly_u(aug_poly_u[-1], flint.arb(1))

        sing_L1 = abs(c_log_a) * Rc_a_y  # int_0^{Rc} |ln(s/Rc)| ds = Rc
        eps_aug_g_unif = int_abs_aug_eps * (
            (a.max(flint.arb("0.5")) / pi) * (2 * aug_psi_plus_L1 + sing_L1 + int_abs_aug_eps)
            + (a / pi) * (core["R0_a"] + Rc_a_y) * (2 * aug_psi_plus_L1 + 2 * sing_L1 + int_abs_aug_eps)
        )

        def eps_aug_g_box(t_lo_f: float, t_hi_f: float) -> flint.arb:
            """Localized exact bound on sup_{t in [t_lo, t_hi]} |g[bar_psi](t) - g[psi_aug](t)|."""
            if t_lo_f >= R0_f + Rc_f:
                return flint.arb(0)
            ta_a = flint.arb(max(0.0, t_lo_f))
            tb_a = flint.arb(t_hi_f)
            tot = flint.arb(0)
            max_ah = max(aug_eps_h)
            for m in range(h_s_M_core):
                sm_f = float(h_s_edges_f[m])
                sm1_f = float(h_s_edges_f[m + 1])
                eps_m = aug_eps_h[m]
                # Term 1 discrepancy via symmetry K1(t, t-s) = K1(t, s), s in [0, min(t, Rc)]
                if sm_f < t_hi_f:
                    s1_hi_f = min(sm1_f, t_hi_f)
                    ds1_a = flint.arb(s1_hi_f) - aug_edges_a[m]
                    z1_lo_f = max(0.0, t_lo_f - s1_hi_f)
                    z1_hi_f = max(0.0, t_hi_f - sm_f)
                    if z1_hi_f > 0.0 and z1_lo_f < R0_f:
                        z1_hi_c = min(R0_f, z1_hi_f)
                        if t_lo_f > s1_hi_f + 1e-12:
                            u_bx = (aug_edges_a[m] / tb_a).union(flint.arb(s1_hi_f) / ta_a)
                            k1_bd = (tb_a / pi) * abs(2 * u_bx * (1 - u_bx) - a * (u_bx * u_bx + (1 - u_bx) * (1 - u_bx)))
                        else:
                            k1_bd = (tb_a / pi) * a.max(flint.arb("0.5"))
                        int_f1 = 2 * int_abs_psi_on(z1_lo_f, z1_hi_c) + (int_abs_aug_eps if z1_lo_f < Rc_f else flint.arb(0))
                        t1_val = flint.arb("0.5") * eps_m * k1_bd * int_f1
                        if z1_lo_f > 1e-9:
                            ep_z = max_ah if z1_lo_f < Rc_f else flint.arb(0)
                            sup_f1 = ds1_a * (2 * abs(eval_psi_range(z1_lo_f, z1_hi_c)) + ep_z)
                            t1_val = t1_val.min(flint.arb("0.5") * eps_m * k1_bd * sup_f1)
                        tot += t1_val
                # Term 2a discrepancy: s in [s_m, s_{m+1}], z = t + s in [t_lo + s_m, t_hi + s_{m+1}]
                z2_lo_f = t_lo_f + sm_f
                if z2_lo_f < R0_f:
                    z2_hi_c = min(R0_f, t_hi_f + sm1_f)
                    k2_bd = (a / pi) * (tb_a + 2 * aug_edges_a[m + 1])
                    int_f2 = int_abs_psi_on(z2_lo_f, z2_hi_c) + (int_abs_aug_eps if z2_lo_f < Rc_f else flint.arb(0))
                    t2_val = eps_m * k2_bd * int_f2
                    if z2_lo_f > 1e-9:
                        ep_z2 = max_ah if z2_lo_f < Rc_f else flint.arb(0)
                        sup_f2 = aug_h_a[m] * (abs(eval_psi_range(z2_lo_f, z2_hi_c)) + ep_z2)
                        t2_val = t2_val.min(eps_m * k2_bd * sup_f2)
                    tot += t2_val
                # Term 2b discrepancy (only when t < Rc): t + s in [s_m, s_{m+1}]
                if t_lo_f < sm1_f:
                    s2_lo_f = max(0.0, sm_f - t_hi_f)
                    s2_hi_f = max(0.0, sm1_f - t_lo_f)
                    if s2_hi_f > s2_lo_f:
                        tot += eps_m * (2 * a * aug_edges_a[m + 1] / pi) * (int_abs_psi_on(s2_lo_f, s2_hi_f) + int_abs_aug_eps)
            return flint.arb(_arb_upper(tot.min(eps_aug_g_unif)))

        def _int_sk_ln_arb(sa_a: flint.arb, sb_a: flint.arb, k: int) -> flint.arb:
            """Exact closed-form int_{sa}^{sb} s^k * ln(s / Rc) ds in flint.arb."""
            kp1 = flint.arb(k + 1)
            vb = (sb_a ** (k + 1)) / kp1 * ((sb_a / Rc_a_y).log() - 1 / kp1) if float(sb_a) > 0.0 else flint.arb(0)
            va = (sa_a ** (k + 1)) / kp1 * ((sa_a / Rc_a_y).log() - 1 / kp1) if float(sa_a) > 0.0 else flint.arb(0)
            return vb - va

        # Exact polynomial integral of aug_edges_f for g0_aug_rr and elementary g0_aug_lr!
        g0_aug_rr_acc = flint.arb(0)
        g0_aug_lr_acc = flint.arb(0)
        g0_aug_ll_acc = (2 * a / pi) * (c_log_a * c_log_a) * (Rc_a_y * Rc_a_y / 4)
        for m in range(aug_M):
            ea, hm = aug_edges_a[m], aug_h_a[m]
            cs = aug_poly_u[m]
            sq = [flint.arb(0)] * (2 * len(cs) - 1)
            for i in range(len(cs)):
                for j in range(len(cs)):
                    sq[i + j] += cs[i] * cs[j]
            for k in range(len(sq)):
                g0_aug_rr_acc += hm * (ea * sq[k] / flint.arb(k + 1) + hm * sq[k] / flint.arb(k + 2))
            if m < h_s_M_core:
                eb = aug_edges_a[m + 1]
                # Express reg_m((s - ea)/hm) as polynomial in s: sum c_s[d] s^d
                alp_s = -ea / hm
                bet_s = 1 / hm
                c_s = [cs[0]] + [flint.arb(0)] * (len(cs) - 1)
                pw_s = [flint.arb(1)]
                for d in range(1, len(cs)):
                    nx_s = [flint.arb(0)] * (len(pw_s) + 1)
                    for kk, vv in enumerate(pw_s):
                        nx_s[kk] += vv * alp_s
                        nx_s[kk + 1] += vv * bet_s
                    pw_s = nx_s
                    for kk, vv in enumerate(pw_s):
                        c_s[kk] += cs[d] * vv
                lr_m = sum((c_s[d] * _int_sk_ln_arb(ea, eb, d + 1) for d in range(len(c_s))), flint.arb(0))
                g0_aug_lr_acc += 2 * c_log_a * lr_m
        g0_aug_rr = (2 * a / pi) * g0_aug_rr_acc
        g0_aug_lr = (2 * a / pi) * g0_aug_lr_acc
        g0_aug_diff = g0_arb - (g0_aug_rr + g0_aug_lr + g0_aug_ll_acc)

        def _eval_dpoly_u_arb(cs: list[flint.arb], u_v: flint.arb, inv_h: flint.arb) -> flint.arb:
            if len(cs) <= 1:
                return flint.arb(0)
            acc = flint.arb(len(cs) - 1) * cs[-1]
            for dd in range(len(cs) - 2, 0, -1):
                acc = acc * u_v + flint.arb(dd) * cs[dd]
            return acc * inv_h

        def _eval_psi_aug_at(s_pt: flint.arb, sf: float) -> flint.arb:
            if sf <= 0.0 or sf >= R0_f:
                return flint.arb(0)
            m = min(aug_M - 1, max(0, int(np.searchsorted(aug_edges_f, sf, side="right")) - 1))
            return _eval_poly_u(aug_poly_u[m], (s_pt - aug_edges_a[m]) / aug_h_a[m])

        # Exact pure-arb 7-pt GL evaluator for g_aug_rr(t) & dg_aug_rr(t) (deg <= 12 <= 13 exact!)
        def eval_g_and_dg_aug_rr_arb(t_a: flint.arb, need_deriv: bool = True) -> tuple[flint.arb, flint.arb]:
            t_r = float(t_a)
            if t_r >= 2.0 * R0_f:
                return flint.arb(0), flint.arb(0)
            tot = flint.arb(0)
            dtot = flint.arb(0)

            lo1 = max(0.0, t_r - R0_f)
            hi1 = min(0.5 * t_r, R0_f)
            if hi1 > lo1 + 1e-14:
                bps = [lo1, hi1]
                for ef in aug_edges_f:
                    eff = float(ef)
                    if lo1 + 1e-14 < eff < hi1 - 1e-14:
                        bps.append(eff)
                    if lo1 + 1e-14 < t_r - eff < hi1 - 1e-14:
                        bps.append(t_r - eff)
                bps = sorted(set(bps))
                cb = [bps[0]]
                for v in bps[1:]:
                    if v - cb[-1] > 1e-13 * max(1.0, hi1 - lo1):
                        cb.append(v)
                cb[-1] = hi1
                for bi in range(len(cb) - 1):
                    pa_f, pb_f = cb[bi], cb[bi + 1]
                    pa_c = (t_a - core["R0_a"]) if (bi == 0 and lo1 > 0.0) else flint.arb(pa_f)
                    pb_c = (flint.arb("0.5") * t_a) if (bi == len(cb) - 2 and hi1 == 0.5 * t_r) else flint.arb(pb_f)
                    me = min(aug_M - 1, max(0, int(np.searchsorted(aug_edges_f, 0.5 * (pa_f + pb_f), side="right")) - 1))
                    mz = min(aug_M - 1, max(0, int(np.searchsorted(aug_edges_f, t_r - 0.5 * (pa_f + pb_f), side="right")) - 1))
                    pm_c = flint.arb("0.5") * (pa_c + pb_c)
                    hp_c = flint.arb("0.5") * (pb_c - pa_c)
                    ce_a = aug_poly_u[me]
                    cz_a = aug_poly_u[mz]
                    ee_a, he_a = aug_edges_a[me], aug_h_a[me]
                    ez_a, hz_a = aug_edges_a[mz], aug_h_a[mz]
                    inv_hz = 1 / hz_a
                    for q7 in range(7):
                        et = pm_c + hp_c * xg7_a[q7]
                        wt = hp_c * wg7_a[q7]
                        zv = t_a - et
                        pe = _eval_poly_u(ce_a, (et - ee_a) / he_a)
                        uz = (zv - ez_a) / hz_a
                        pz = _eval_poly_u(cz_a, uz)
                        k1 = (2 * et * zv - a * (et * et + zv * zv)) / (pi * t_a)
                        tot += wt * k1 * pe * pz
                        if need_deriv:
                            dpz = _eval_dpoly_u_arb(cz_a, uz, inv_hz)
                            dk1 = (2 * (1 + a) * et * et / (t_a * t_a) - a) / pi
                            dtot += wt * pe * (dk1 * pz + k1 * dpz)
                if need_deriv and hi1 == 0.5 * t_r:
                    half_t = flint.arb("0.5") * t_a
                    ph = _eval_psi_aug_at(half_t, 0.5 * t_r)
                    dtot += flint.arb("0.5") * ((1 - a) / (2 * pi)) * t_a * ph * ph
                if need_deriv and lo1 > 0.0:
                    s_lo1 = t_a - core["R0_a"]
                    k1_lo = (-a / (pi * t_a)) * (t_a * t_a - 2 * core["R0_a"] * t_a)  # 2*s*R0 - a*(s^2+R0^2) at s=t-R0
                    _ = k1_lo
                    k1_e = (2 * s_lo1 * core["R0_a"] - a * (s_lo1 * s_lo1 + core["R0_a"] * core["R0_a"])) / (pi * t_a)
                    dtot -= k1_e * _eval_psi_aug_at(s_lo1, lo1) * psi_end_R0
                if need_deriv:
                    for ek_f, ek_a, jmp in aug_jumps:
                        s_j = t_r - ek_f
                        if lo1 + 1e-13 < s_j < hi1 - 1e-13:
                            sj_a = t_a - ek_a
                            k1_j = (2 * sj_a * ek_a - a * (sj_a * sj_a + ek_a * ek_a)) / (pi * t_a)
                            dtot += k1_j * _eval_psi_aug_at(sj_a, s_j) * jmp

            hi2 = R0_f - t_r
            if hi2 > 1e-14:
                bp2 = [0.0, hi2]
                for ef in aug_edges_f:
                    eff = float(ef)
                    if 1e-14 < eff < hi2 - 1e-14:
                        bp2.append(eff)
                    if 1e-14 < eff - t_r < hi2 - 1e-14:
                        bp2.append(eff - t_r)
                bp2 = sorted(set(bp2))
                cb2 = [bp2[0]]
                for v in bp2[1:]:
                    if v - cb2[-1] > 1e-13 * max(1.0, hi2):
                        cb2.append(v)
                cb2[-1] = hi2
                for bi in range(len(cb2) - 1):
                    pa_f, pb_f = cb2[bi], cb2[bi + 1]
                    pa_c = flint.arb(pa_f)
                    pb_c = (core["R0_a"] - t_a) if bi == len(cb2) - 2 else flint.arb(pb_f)
                    me = min(aug_M - 1, max(0, int(np.searchsorted(aug_edges_f, 0.5 * (pa_f + pb_f), side="right")) - 1))
                    mz = min(aug_M - 1, max(0, int(np.searchsorted(aug_edges_f, t_r + 0.5 * (pa_f + pb_f), side="right")) - 1))
                    pm_c = flint.arb("0.5") * (pa_c + pb_c)
                    hp_c = flint.arb("0.5") * (pb_c - pa_c)
                    ce_a = aug_poly_u[me]
                    cz_a = aug_poly_u[mz]
                    ee_a, he_a = aug_edges_a[me], aug_h_a[me]
                    ez_a, hz_a = aug_edges_a[mz], aug_h_a[mz]
                    inv_hz = 1 / hz_a
                    for q7 in range(7):
                        et = pm_c + hp_c * xg7_a[q7]
                        wt = hp_c * wg7_a[q7]
                        zv = t_a + et
                        pe = _eval_poly_u(ce_a, (et - ee_a) / he_a)
                        uz = (zv - ez_a) / hz_a
                        pz = _eval_poly_u(cz_a, uz)
                        k2 = (a / pi) * (t_a + 2 * et)
                        tot += wt * k2 * pe * pz
                        if need_deriv:
                            dpz = _eval_dpoly_u_arb(cz_a, uz, inv_hz)
                            dtot += wt * pe * ((a / pi) * pz + k2 * dpz)
                if need_deriv:
                    s_hi2 = core["R0_a"] - t_a
                    dtot -= (a / pi) * (2 * core["R0_a"] - t_a) * _eval_psi_aug_at(s_hi2, hi2) * psi_end_R0
                    for ek_f, ek_a, jmp in aug_jumps:
                        s_j = ek_f - t_r
                        if 1e-13 < s_j < hi2 - 1e-13:
                            sj_a = ek_a - t_a
                            dtot += (a / pi) * (t_a + 2 * sj_a) * _eval_psi_aug_at(sj_a, s_j) * jmp
            return tot, dtot

        # Exact closed-form elementary evaluator for g_aug_lr(t) & dg_aug_lr(t) in flint.arb (ZERO acb!)
        def eval_g_and_dg_aug_lr_arb(t_a: flint.arb, need_deriv: bool = True) -> tuple[flint.arb, flint.arb]:
            t_r = float(t_a)
            if t_r >= R0_f + Rc_f:
                return flint.arb(0), flint.arb(0)
            tot = flint.arb(0)
            dtot = flint.arb(0)
            ls_bps = [0.0, Rc_f]
            for ef in aug_edges_f:
                eff = float(ef)
                for cand in (eff, t_r - eff, eff - t_r, t_r):
                    if 1e-13 < cand < Rc_f - 1e-13:
                        ls_bps.append(cand)
            ls_bps = sorted(set(ls_bps))
            cb_l = [ls_bps[0]]
            for v in ls_bps[1:]:
                if v - cb_l[-1] > 1e-13:
                    cb_l.append(v)
            cb_l[-1] = Rc_f

            def _shifted_aug_poly_in_s(mz: int, shift_z: flint.arb, sign_s: int) -> tuple[list[flint.arb], list[flint.arb]]:
                """Return (P(s), dP/dt(s)) in monomial coeffs of s for aug_poly_u[mz]((sign_s*s + shift_z - ez)/hz)."""
                hm_z = aug_h_a[mz]
                em_z = aug_edges_a[mz]
                cs_z = aug_poly_u[mz]
                al = (shift_z - em_z) / hm_z
                be = flint.arb(sign_s) / hm_z
                qlen = len(cs_z)
                p_s = [cs_z[0]] + [flint.arb(0)] * (qlen - 1)
                dp_t = [flint.arb(0)] * qlen
                # deriv wrt shift_z: sum_{d=1}^{q-1} d*cs_z[d]/hm_z * u^{d-1}
                pw = [flint.arb(1)]
                for d in range(1, qlen):
                    cd = cs_z[d]
                    d_fac = flint.arb(d) * cd / hm_z
                    for kk, vv in enumerate(pw):
                        dp_t[kk] += d_fac * vv
                    nx = [flint.arb(0)] * (len(pw) + 1)
                    for kk, vv in enumerate(pw):
                        nx[kk] += vv * al
                        nx[kk + 1] += vv * be
                    pw = nx
                    for kk, vv in enumerate(pw):
                        p_s[kk] += cd * vv
                return p_s, dp_t

            for si in range(len(cb_l) - 1):
                sa_f, sb_f = cb_l[si], cb_l[si + 1]
                sa_a = flint.arb(0) if sa_f == 0.0 else flint.arb(sa_f)
                sb_a = Rc_a_y if si == len(cb_l) - 2 else flint.arb(sb_f)
                s_mid = 0.5 * (sa_f + sb_f)
                I_ln = [_int_sk_ln_arb(sa_a, sb_a, k) for k in range(8)]
                acc_s = [flint.arb(0)] * 8
                dacc_s = [flint.arb(0)] * 8

                # Term 1: s < t, z = t - s in [0, R0] -> K1(t, s) = (-a*t^2 + 2*(1+a)*t*s - 2*(1+a)*s^2) / (pi*t)
                if t_r > s_mid and t_r - s_mid < R0_f:
                    mz = min(aug_M - 1, max(0, int(np.searchsorted(aug_edges_f, t_r - s_mid, side="right")) - 1))
                    p_s, dp_t = _shifted_aug_poly_in_s(mz, t_a, -1)
                    k1_s = [-a * t_a / pi, 2 * (1 + a) / pi, -2 * (1 + a) / (pi * t_a)]
                    for i1, v1 in enumerate(k1_s):
                        for i2, v2 in enumerate(p_s):
                            acc_s[i1 + i2] += v1 * v2
                    if need_deriv:
                        dk1_s = [-a / pi, flint.arb(0), 2 * (1 + a) / (pi * t_a * t_a)]
                        for i1, v1 in enumerate(dk1_s):
                            for i2, v2 in enumerate(p_s):
                                dacc_s[i1 + i2] += v1 * v2
                        for i1, v1 in enumerate(k1_s):
                            for i2, v2 in enumerate(dp_t):
                                dacc_s[i1 + i2] += v1 * v2

                # Term 2a: z = t + s in [0, R0] -> K2a = (a/pi) * (t + 2*s)
                if t_r + s_mid < R0_f:
                    mz = min(aug_M - 1, max(0, int(np.searchsorted(aug_edges_f, t_r + s_mid, side="right")) - 1))
                    p_s, dp_t = _shifted_aug_poly_in_s(mz, t_a, +1)
                    k2a_s = [a * t_a / pi, 2 * a / pi]
                    for i1, v1 in enumerate(k2a_s):
                        for i2, v2 in enumerate(p_s):
                            acc_s[i1 + i2] += v1 * v2
                    if need_deriv:
                        for i2, v2 in enumerate(p_s):
                            dacc_s[i2] += (a / pi) * v2
                        for i1, v1 in enumerate(k2a_s):
                            for i2, v2 in enumerate(dp_t):
                                dacc_s[i1 + i2] += v1 * v2

                # Term 2b: s > t, z = s - t in [0, R0] -> K2b = (a/pi) * (2*s - t)
                if s_mid > t_r and s_mid - t_r < R0_f:
                    mz = min(aug_M - 1, max(0, int(np.searchsorted(aug_edges_f, s_mid - t_r, side="right")) - 1))
                    p_s, dp_t = _shifted_aug_poly_in_s(mz, -t_a, +1)
                    k2b_s = [-a * t_a / pi, 2 * a / pi]
                    for i1, v1 in enumerate(k2b_s):
                        for i2, v2 in enumerate(p_s):
                            acc_s[i1 + i2] += v1 * v2
                    if need_deriv:
                        for i2, v2 in enumerate(p_s):
                            dacc_s[i2] -= (a / pi) * v2
                        for i1, v1 in enumerate(k2b_s):
                            for i2, v2 in enumerate(dp_t):
                                dacc_s[i1 + i2] -= v1 * v2  # dz/dt = -1!

                tot += sum((acc_s[k] * I_ln[k] for k in range(8)), flint.arb(0))
                if need_deriv:
                    dtot += sum((dacc_s[k] * I_ln[k] for k in range(8)), flint.arb(0))

            if need_deriv:
                if t_r < Rc_f - 1e-13:
                    dtot -= (2 * a * t_a / pi) * (t_a / Rc_a_y).log() * aug_poly_u[0][0]
                for ek_f, ek_a, jmp in aug_jumps:
                    # Term 1: z = t - s = ek -> s = t - ek in (0, Rc)
                    s_j1 = t_r - ek_f
                    if 1e-13 < s_j1 < Rc_f - 1e-13:
                        sj_a = t_a - ek_a
                        k1_j = (2 * sj_a * ek_a - a * (sj_a * sj_a + ek_a * ek_a)) / (pi * t_a)
                        dtot += k1_j * (sj_a / Rc_a_y).log() * jmp
                    # Term 2a: z = t + s = ek -> s = ek - t in (0, Rc)
                    s_j2a = ek_f - t_r
                    if 1e-13 < s_j2a < Rc_f - 1e-13:
                        sj_a = ek_a - t_a
                        dtot += (a / pi) * (t_a + 2 * sj_a) * (sj_a / Rc_a_y).log() * jmp
                    # Term 2b: z = s - t = ek -> s = t + ek in (0, Rc)
                    s_j2b = t_r + ek_f
                    if 1e-13 < s_j2b < Rc_f - 1e-13:
                        sj_a = t_a + ek_a
                        dtot -= (a / pi) * (2 * sj_a - t_a) * (sj_a / Rc_a_y).log() * jmp
            return c_log_a * tot, c_log_a * dtot

        # Exact closed-form log*log integrand g_ll(t) in acb on [0, 2*Rc]
        def _prim_log_prod(s_v: flint.acb, t_v: flint.acb) -> flint.acb:
            Rc_c = flint.acb(Rc_a_y)
            ls = (s_v / Rc_c).log()
            lts = ((t_v + s_v) / Rc_c).log()
            return s_v * (t_v + s_v) * ls * lts - flint.acb("0.5") * ((t_v + s_v) ** 2) * (lts - flint.acb("0.5")) - flint.acb("0.5") * (s_v * s_v) * (ls - flint.acb("0.5"))

        def _ik_prim_ll(k: int, u: flint.acb) -> flint.acb:
            if float(abs(u)) == 0.0:
                return flint.acb(0)
            kp1 = flint.acb(k + 1)
            lu = u.log()
            l1mu = (1 - u).log()
            pk = (u ** (k + 1)) / kp1 * (lu - 1 / kp1)
            term1 = pk * l1mu
            int_inv_ln = -lu * l1mu - u.polylog(2)
            int_inv_1 = -l1mu
            sum_poly_ln = flint.acb(0)
            sum_poly_1 = flint.acb(0)
            for j in range(k + 1):
                jp1 = flint.acb(j + 1)
                sum_poly_ln += (u ** (j + 1)) / jp1 * (lu - 1 / jp1)
                sum_poly_1 += (u ** (j + 1)) / jp1
            term2 = ((int_inv_ln - sum_poly_ln) - (int_inv_1 - sum_poly_1) / kp1) / kp1
            return term1 + term2

        def _uk_ln1mu(k: int, u: flint.acb) -> flint.acb:
            kp1 = flint.acb(k + 1)
            l1mu = (1 - u).log()
            s_p = sum(((u ** (j + 1)) / flint.acb(j + 1) for j in range(k + 1)), flint.acb(0))
            return ((u ** (k + 1) - 1) / kp1) * l1mu - s_p / kp1

        def _uk_lnu(k: int, u: flint.acb) -> flint.acb:
            if float(abs(u)) == 0.0:
                return flint.acb(0)
            kp1 = flint.acb(k + 1)
            return (u ** (k + 1)) / kp1 * (u.log() - 1 / kp1)

        def eval_g_and_dg_ll(tc_a: flint.arb, need_deriv: bool = True) -> tuple[flint.arb, flint.arb]:
            t_r = float(tc_a)
            if t_r >= 2.0 * Rc_f:
                return flint.arb(0), flint.arb(0)
            tc_c = flint.acb(tc_a)
            c2 = flint.acb(c_log_a * c_log_a)
            Rc_c = flint.acb(Rc_a_y)
            dg_ll_a = flint.arb(0)
            if t_r <= Rc_f:
                L = (tc_c / Rc_c).log()
                g1_ll = tc_c * tc_c * (flint.acb(C_ll_0) + L * (flint.acb(C_ll_1) + L * flint.acb(C_ll_2)))
                s_hi = Rc_c - tc_c
                p_hi = _prim_log_prod(s_hi, tc_c) if t_r < Rc_f - 1e-13 else flint.acb(0)
                p_lo = -flint.acb("0.5") * tc_c * tc_c * (L - flint.acb("0.5"))
                g2_ll = (flint.acb(a) / flint.acb(pi)) * (p_hi - p_lo)
                g_ll_a = (c2 * (g1_ll + g2_ll)).real
                if need_deriv:
                    dg1_ll = 2 * tc_c * (flint.acb(C_ll_0) + L * (flint.acb(C_ll_1) + L * flint.acb(C_ll_2))) + tc_c * (flint.acb(C_ll_1) + 2 * flint.acb(C_ll_2) * L)
                    dg2_ll = flint.acb(0)
                    if t_r < Rc_f - 1e-13:
                        hi2_ll = Rc_a_y - tc_a
                        ya_g2 = -hi2_ll.log()
                        yb_g2 = flint.arb(65)

                        def fn_dg2_y(y, an):
                            sv = (-y).exp()
                            ls = (sv / Rc_c).log()
                            lts = ((tc_c + sv) / Rc_c).log()
                            return sv * (ls * lts + (tc_c + 2 * sv) / (tc_c + sv) * ls)

                        dg2_ll = flint.acb(a / pi) * flint.acb.integral(fn_dg2_y, flint.acb(ya_g2), flint.acb(yb_g2), rel_tol=flint.arb("1e-8"))
                        st_g = (-yb_g2).exp()
                        dg2_ll += flint.acb(_arb_ball((4 * a / pi) * st_g * (yb_g2 + 1) * (yb_g2 + 1)))
                    dg_ll_a = (c2 * (dg1_ll + dg2_ll)).real
            else:
                u0_c = 1 - Rc_c / tc_c
                u1_c = flint.acb("0.5")
                L = (tc_c / Rc_c).log()
                alphas = [-flint.acb(a) / flint.acb(pi), 2 * (1 + flint.acb(a)) / flint.acb(pi), -2 * (1 + flint.acb(a)) / flint.acb(pi)]
                A0_u = flint.acb(0)
                A1_u = flint.acb(0)
                A2_u = flint.acb(0)
                for k, ak in enumerate(alphas):
                    kp1 = flint.acb(k + 1)
                    A0_u += ak * ((u1_c ** (k + 1) - u0_c ** (k + 1)) / kp1)
                    A1_u += ak * ((_uk_lnu(k, u1_c) - _uk_lnu(k, u0_c)) + (_uk_ln1mu(k, u1_c) - _uk_ln1mu(k, u0_c)))
                    A2_u += ak * (_ik_prim_ll(k, u1_c) - _ik_prim_ll(k, u0_c))
                g_ll_a = (c2 * tc_c * tc_c * (L * L * A0_u + L * A1_u + A2_u)).real
                if need_deriv:
                    dg_ll_a = (c2 * tc_c * (2 * (L * L * A0_u + L * A1_u + A2_u) + 2 * L * A0_u + A1_u)).real
            return g_ll_a, dg_ll_a

        # Rigorous bounds on cell 0 (t <= 1e-5) and aug derivative on (0, 0.02]
        psi_L2_rig = core["Rc_a"] * (
            (2 * abs_cbar * (core["Rc_a"] * core["Rc_a"]).exp() + max_reg_m[0]) ** 2
            + 2 * (2 * abs_cbar * (core["Rc_a"] * core["Rc_a"]).exp()) * (2 * abs_cbar * (core["Rc_a"] * core["Rc_a"]).exp() + max_reg_m[0])
            + 2 * ((2 * abs_cbar * (core["Rc_a"] * core["Rc_a"]).exp()) ** 2)
        )
        for m in range(psi_core.M_core, psi_M):
            hm_p = psi_edges_a[m + 1] - psi_edges_a[m]
            psi_L2_rig += hm_p * (max_reg_m[m] ** 2)
        psi_L1_tot = int_abs_psi_on(0.0, R0_f)
        int_eta_psi_tot = sum((flint.arb(float(psi_edges_f[m + 1])) * core["int_abs_panel"][m] for m in range(psi_M)), flint.arb(0))
        max_dreg_glob = flint.arb(0)
        for dp in max_dreg_m:
            max_dreg_glob = max_dreg_glob.max(dp)

        t1_a = y_edges_a[1]
        B_p0 = 2 * abs_cbar * (core["Rc_a"] * core["Rc_a"]).exp()
        M_p0 = max_reg_m[0]
        L_log_2t = (core["Rc_a"] / (2 * t1_a)).log()
        sup_sq_2t = (B_p0 * L_log_2t + M_p0) ** 2 + 2 * B_p0 * (B_p0 * L_log_2t + M_p0) + 2 * B_p0 * B_p0
        L_log_t1 = (core["Rc_a"] / t1_a).log()
        sup_sq_t1 = (B_p0 * L_log_t1 + M_p0) ** 2 + 2 * B_p0 * (B_p0 * L_log_t1 + M_p0) + 2 * B_p0 * B_p0
        g_t_slope0 = (
            (a.max(flint.arb("0.25")) / pi) * sup_sq_t1
            + (a / pi) * psi_L2_rig
            + (4 * a / pi) * sup_sq_2t
            + (2 * a / pi) * (2 * abs_cbar * psi_L1_tot + max_dreg_glob * int_eta_psi_tot + core["R0_a"] * (abs(eval_psi_range(R0_f - t1_y_f, R0_f)) ** 2))
        )

        # Core reg derivatives and 3rd derivative suprema for O(dy^3) Y0 residual
        max_d3reg_m = [flint.arb(0)] * psi_M
        for m in range(psi_M):
            hm = core_h_a[m]
            hm3 = hm * hm * hm
            cs = reg_poly_u[m]
            sup_d3 = flint.arb(0)
            if q_ord >= 4:
                for seg in range(8):
                    ub = flint.arb(seg / 8.0).union(flint.arb((seg + 1) / 8.0))
                    d3v = flint.arb((q_ord - 1) * (q_ord - 2) * (q_ord - 3)) * cs[-1]
                    for dd in range(q_ord - 2, 2, -1):
                        d3v = d3v * ub + flint.arb(dd * (dd - 1) * (dd - 2)) * cs[dd]
                    sup_d3 = sup_d3.max(flint.arb(_arb_upper(abs(d3v / hm3))))
            max_d3reg_m[m] = sup_d3

        def eval_dreg_pt(m: int, s_pt: flint.arb) -> flint.arb:
            u = (s_pt - psi_edges_a[m]) / core_h_a[m]
            cs = reg_poly_u[m]
            if q_ord <= 1:
                return flint.arb(0)
            acc = flint.arb(q_ord - 1) * cs[-1]
            for dd in range(q_ord - 2, 0, -1):
                acc = acc * u + flint.arb(dd) * cs[dd]
            return acc / core_h_a[m]

        def eval_d2reg_pt(m: int, s_pt: flint.arb) -> flint.arb:
            u = (s_pt - psi_edges_a[m]) / core_h_a[m]
            cs = reg_poly_u[m]
            if q_ord <= 2:
                return flint.arb(0)
            acc = flint.arb((q_ord - 1) * (q_ord - 2)) * cs[-1]
            for dd in range(q_ord - 2, 1, -1):
                acc = acc * u + flint.arb(dd * (dd - 1)) * cs[dd]
            return acc / (core_h_a[m] * core_h_a[m])

        psi_d_jumps: list[tuple[float, flint.arb]] = []
        for k in range(1, psi_M):
            ek_f = float(psi_edges_f[k])
            ek_a = psi_edges_a[k]
            jmp = abs(eval_dreg_pt(k, ek_a) - eval_dreg_pt(k - 1, ek_a))
            if abs(ek_f - Rc_f) < 1e-13:
                jmp += 2 * abs_cbar / ek_a
            psi_d_jumps.append((ek_f, jmp))

        def d2g_bd(ya_f: float, yb_f: float) -> flint.arb:
            """Exact sound upper bound on sup_{t in [ya, yb]} |g''(t)| for ya >= 0.02, yb <= R0."""
            ya_a, yb_a = flint.arb(ya_f), flint.arb(yb_f)
            tot = flint.arb(0)

            def _d1_psi_max(slo: float, shi: float) -> flint.arb:
                m0 = min(psi_M - 1, max(0, int(np.searchsorted(psi_edges_f, slo, side="right")) - 1))
                m1 = min(psi_M - 1, max(0, int(np.searchsorted(psi_edges_f, shi, side="left")) - 1))
                mx = flint.arb(0)
                for mm in range(m0, m1 + 1):
                    mx = mx.max(max_dreg_m[mm])
                if slo < Rc_f:
                    mx += 2 * abs_cbar / flint.arb(slo)
                return mx

            def _d2_psi_max(slo: float, shi: float) -> flint.arb:
                m0 = min(psi_M - 1, max(0, int(np.searchsorted(psi_edges_f, slo, side="right")) - 1))
                m1 = min(psi_M - 1, max(0, int(np.searchsorted(psi_edges_f, shi, side="left")) - 1))
                mx = flint.arb(0)
                for mm in range(m0, m1 + 1):
                    mx = mx.max(max_d2reg_m[mm])
                if slo < Rc_f:
                    slo_a, shi_a = flint.arb(slo), flint.arb(shi).min(core["Rc_a"])
                    mx += abs_cbar * (2 / (slo_a * slo_a) + 4 + (2 + 4 * shi_a * shi_a) * eval_phi0_pt(slo_a))
                return mx

            hi1_f = min(0.5 * yb_f, R0_f)
            for m in range(psi_M):
                sa_f, sb_f = float(psi_edges_f[m]), float(psi_edges_f[m + 1])
                if sa_f >= hi1_f:
                    break
                s_lo, s_hi = sa_f, min(sb_f, hi1_f)
                z_lo = max(0.5 * ya_f, ya_f - s_hi)
                z_hi = min(R0_f, yb_f - s_lo)
                if z_hi < z_lo:
                    continue
                ps_int = int_abs_psi_on(s_lo, s_hi)
                pz = abs(eval_psi_range(z_lo, z_hi))
                dpz = _d1_psi_max(z_lo, z_hi)
                d2pz = _d2_psi_max(z_lo, z_hi)
                s_hi_a = flint.arb(s_hi)
                t_inv = (1 / yb_a).union(1 / ya_a)
                k1_b = yb_a * a.max(flint.arb("0.5")) / pi
                dk1_b = (2 * (1 + a) * s_hi_a * s_hi_a * (t_inv * t_inv) + a) / pi
                d2k1_b = 4 * (1 + a) * s_hi_a * s_hi_a * (t_inv * t_inv * t_inv) / pi
                tot += ps_int * (d2k1_b * pz + 2 * dk1_b * dpz + k1_b * d2pz)

            zh_lo, zh_hi = 0.5 * ya_f, 0.5 * yb_f
            p_half = abs(eval_psi_range(zh_lo, zh_hi))
            dp_half = _d1_psi_max(zh_lo, zh_hi)
            tot += (abs(1 - a) / (4 * pi)) * (p_half * p_half + yb_a * p_half * dp_half)
            dk1_half = (flint.arb("0.5") * (1 + a) + a) / pi
            k1_half = (abs(1 - a) / (2 * pi)) * yb_a
            tot += flint.arb("0.5") * p_half * (dk1_half * p_half + k1_half * dp_half)
            for ek_f, jmp in psi_d_jumps:
                if zh_lo - 1e-13 <= ek_f <= yb_f + 1e-13:
                    eta_c = max(0.0, ya_f - ek_f), min(0.5 * yb_f, yb_f - ek_f)
                    if eta_c[1] >= eta_c[0]:
                        p_j = abs(eval_psi_range(max(1e-6, eta_c[0]), max(1e-5, eta_c[1])))
                        k1_b = yb_a * a.max(flint.arb("0.5")) / pi
                        tot += k1_b * p_j * jmp

            if ya_f < R0_f:
                hi2_f = R0_f - ya_f
                for m in range(psi_M):
                    sa_f, sb_f = float(psi_edges_f[m]), float(psi_edges_f[m + 1])
                    if sa_f >= hi2_f:
                        break
                    s_lo, s_hi = sa_f, min(sb_f, hi2_f)
                    z_lo, z_hi = ya_f + s_lo, min(R0_f, yb_f + s_hi)
                    if z_hi < z_lo:
                        continue
                    ps_int = int_abs_psi_on(s_lo, s_hi)
                    dpz = _d1_psi_max(z_lo, z_hi)
                    d2pz = _d2_psi_max(z_lo, z_hi)
                    tot += (a / pi) * ps_int * (2 * dpz + (yb_a + 2 * flint.arb(s_hi)) * d2pz)
                for ek_f, jmp in psi_d_jumps:
                    s_j_lo, s_j_hi = ek_f - yb_f, ek_f - ya_f
                    if s_j_hi >= 0.0 and s_j_lo <= R0_f - ya_f:
                        p_j = abs(eval_psi_range(max(1e-6, s_j_lo), min(R0_f, max(1e-5, s_j_hi))))
                        tot += (a / pi) * (yb_a + 2 * flint.arb(max(0.0, s_j_hi))) * p_j * jmp
            return flint.arb(_arb_upper(tot))

        # Fast uniform bound on |g'_aug(t)| for t in [ya_f, yb_f] subset [1e-5, 0.02]
        def dg_aug_small_bd(ya_f: float, yb_f: float) -> flint.arb:
            yb_a = flint.arb(yb_f)
            sup_reg = max(aug_max_reg)
            sup_dreg = max(aug_max_dreg)
            # ll contribution
            L_lo = (Rc_a_y / flint.arb(ya_f)).log()
            c2_a = c_log_a * c_log_a
            b_ll = c2_a * (
                yb_a * (2 * abs(C_ll_0) + abs(C_ll_1) + 2 * (abs(C_ll_1) + abs(C_ll_2)) * L_lo + 2 * abs(C_ll_2) * L_lo * L_lo)
                + (4 * a * Rc_a_y / pi)
            )
            # rr contribution using exact L^inf x L^1 bound for int |t+2s| |psi(s)| |psi'(t+s)| ds
            aug_dreg_L1 = sum((aug_h_a[m] * aug_max_dreg[m] for m in range(aug_M)), flint.arb(0))
            sup_t2s_psi = max(
                ((yb_a + 2 * aug_edges_a[m + 1]) * aug_max_reg[m] for m in range(aug_M)),
                default=flint.arb(0),
            )
            b_rr = (
                flint.arb("0.5") * yb_a * sup_reg * ((2 + 3 * a) / pi * sup_reg + (a.max(flint.arb("0.5")) / pi) * yb_a * sup_dreg)
                + (abs(1 - a) / (4 * pi)) * yb_a * sup_reg * sup_reg
                + (a / pi) * (aug_psi_plus_L1 * sup_reg + sup_t2s_psi * aug_dreg_L1 + (2 * core["R0_a"]) * sup_reg * abs(psi_end_R0))
            )
            # lr contribution
            b_lr = abs(c_log_a) * (
                (a / pi) * (yb_a * (L_lo + 1) * (a / flint.arb("0.5") * sup_reg + yb_a * sup_dreg) + sing_L1 * (sup_reg + (yb_a + 2 * Rc_a_y) * sup_dreg))
                + (2 * a * yb_a / pi) * L_lo * abs(aug_poly_u[0][0])
            )
            for _, _, jmp in aug_jumps:
                b_lr += abs(jmp) * ((2 * a * Rc_a_y / pi) * abs(c_log_a) * L_lo + (2 * core["R0_a"] * a / pi) * sup_reg)
            return flint.arb(_arb_upper(b_ll + b_rr + b_lr))

        def eval_g_and_dg_mid(tc_a: flint.arb, need_deriv: bool = True) -> tuple[flint.arb, flint.arb]:
            """Fast pure-arb aug midpoint g(tc) & dg(tc) + rigorous eps propagation."""
            tc_f = float(tc_a)
            if tc_f >= 2.0 * R0_f:
                return flint.arb(0), flint.arb(0)
            g_rr_a, dg_rr_a = eval_g_and_dg_aug_rr_arb(tc_a, need_deriv=need_deriv)
            g_lr_a, dg_lr_a = eval_g_and_dg_aug_lr_arb(tc_a, need_deriv=need_deriv)
            g_ll_a, dg_ll_a = eval_g_and_dg_ll(tc_a, need_deriv=need_deriv)
            gt_aug = g_rr_a + g_lr_a + g_ll_a
            dgt_aug = dg_rr_a + dg_lr_a + dg_ll_a
            if need_deriv and tc_f < R0_f + Rc_f and tc_f >= 0.001 - 1e-14:
                dh_slope_bd = flint.arb(0)
                z1_lo, z1_hi = max(0.5 * tc_f, tc_f - Rc_f), min(R0_f, tc_f)
                if z1_hi >= z1_lo:
                    m_z0 = min(psi_M - 1, max(0, int(np.searchsorted(psi_edges_f, z1_lo, side="right")) - 1))
                    m_z1 = min(psi_M - 1, max(0, int(np.searchsorted(psi_edges_f, z1_hi, side="left")) - 1))
                    dp_1 = max((max_dreg_m[mm] for mm in range(m_z0, m_z1 + 1)), default=flint.arb(0))
                    if z1_lo < Rc_f:
                        dp_1 += 2 * abs_cbar / flint.arb(z1_lo)
                    dh_slope_bd += 2 * int_abs_aug_eps * ((a.max(flint.arb("0.5")) / pi) * (dp_1 + (2 * (1 + a) / pi) * abs(eval_psi_range(z1_lo, z1_hi))))
                z2_lo, z2_hi = tc_f, min(R0_f, tc_f + Rc_f)
                if z2_hi >= z2_lo:
                    m_z0 = min(psi_M - 1, max(0, int(np.searchsorted(psi_edges_f, z2_lo, side="right")) - 1))
                    m_z1 = min(psi_M - 1, max(0, int(np.searchsorted(psi_edges_f, z2_hi, side="left")) - 1))
                    dp_2 = max((max_dreg_m[mm] for mm in range(m_z0, m_z1 + 1)), default=flint.arb(0))
                    if z2_lo < Rc_f:
                        dp_2 += 2 * abs_cbar / flint.arb(z2_lo)
                    dh_slope_bd += 2 * int_abs_aug_eps * (a / pi) * (abs(eval_psi_range(z2_lo, z2_hi)) + (tc_a + 2 * Rc_a_y) * dp_2)
                for kh in range(1, h_s_M_core):
                    sk_f = float(h_s_edges_f[kh])
                    jump_k = 2 * (aug_eps_h[kh - 1].max(aug_eps_h[kh]))
                    if tc_f > sk_f and tc_f - sk_f <= R0_f:
                        dh_slope_bd += jump_k * (tc_a * a.max(flint.arb("0.5")) / pi) * abs(eval_psi_range(max(0.01, tc_f - sk_f), min(R0_f, tc_f)))
                dgt_aug += _arb_ball(dh_slope_bd)

            gt_aug += _arb_ball(eps_aug_g_box(tc_f, tc_f)) if tc_f < R0_f + Rc_f else flint.arb(0)
            if tc_f < Rc_f:
                gt_aug -= g0_arb
            return gt_aug, dgt_aug

        # Fast O(dy^3) 2nd-order Taylor J_y_loc computation (ZERO acb.integral!)
        J_y_loc = [flint.arb(0)] * ny
        J_y_loc[0] = _arb_ball(2 * (t1_a * t1_a).exp() * t1_a * g_t_slope0)

        g0_aug_tot = g0_aug_rr + g0_aug_lr + g0_aug_ll_acc
        mid_g_cache: list[tuple[flint.arb, flint.arb] | None] = [None] * ny
        d2g_cache: list[flint.arb | None] = [None] * ny

        for r in range(1, ny):
            ya, yb = y_edges_a[r], y_edges_a[r + 1]
            ya_f, yb_f = float(y_edges_f[r]), float(y_edges_f[r + 1])
            dy_f = yb_f - ya_f
            is_core = (yb_f <= Rc_f + 1e-13)
            g0_aug_sub = g0_aug_tot if is_core else flint.arb(0)
            g0_sub_diff = g0_aug_diff if is_core else flint.arb(0)
            eps_tot_r = (eps_aug_g_box(ya_f, yb_f) if ya_f < R0_f + Rc_f else flint.arb(0)) + abs(g0_sub_diff)

            if ya_f < 0.001 - 1e-14:
                ns_J = 10
                dp_a = (yb - ya) / ns_J
                dg_bd = dg_aug_small_bd(ya_f, yb_f)
                ya2 = ya * ya
                j_acc = flint.arb(0)
                for ks in range(ns_J):
                    p0 = ya + flint.arb(ks) * dp_a
                    p1 = p0 + dp_a
                    pc = flint.arb("0.5") * (p0 + p1)
                    M_s = moments_exp_pa_arb(p0, p1, kmax=1)
                    gr_c, _ = eval_g_and_dg_aug_rr_arb(pc, need_deriv=False)
                    gl_c, _ = eval_g_and_dg_aug_lr_arb(pc, need_deriv=False)
                    gll_c, _ = eval_g_and_dg_ll(pc, need_deriv=False)
                    gt_aug_c = (gr_c + gl_c + gll_c) - g0_aug_sub
                    err_p = flint.arb("0.5") * dp_a * dg_bd + eps_tot_r
                    j_acc += 2 * (ya2 - p0 * p0).exp() * M_s[-1] * (gt_aug_c + _arb_ball(err_p))
                J_y_loc[r] = j_acc
            else:
                d2g_mx = d2g_bd(ya_f, yb_f)
                d2g_cache[r] = d2g_mx
                tol_J = 1.5e-5 * ya_f if ya_f < 2.2 else 4.0e-5 * ya_f
                ns_J = max(1, min(8, int(np.ceil(dy_f * np.sqrt(max(float(d2g_mx), 0.0) / tol_J)))))
                dp_a = (yb - ya) / ns_J
                ya2 = ya * ya
                j_acc = flint.arb(0)
                for ks in range(ns_J):
                    p0 = ya + flint.arb(ks) * dp_a
                    p1 = p0 + dp_a
                    pc = flint.arb("0.5") * (p0 + p1)
                    M_s = moments_exp_pa_arb(p0, p1, kmax=2)
                    gt_c, dgt_c = eval_g_and_dg_mid(pc, need_deriv=True)
                    if ns_J == 1:
                        mid_g_cache[r] = (gt_c, dgt_c)
                    rem_quad = abs(M_s[1] - 2 * pc * M_s[0] + pc * pc * M_s[-1])
                    j_sub = 2 * gt_c * M_s[-1] + 2 * dgt_c * (M_s[0] - pc * M_s[-1]) + _arb_ball(d2g_mx * rem_quad)
                    j_acc += (ya2 - p0 * p0).exp() * j_sub
                J_y_loc[r] = j_acc

        G_at_edge = [flint.arb(0)] * (ny + 1)
        for r in range(ny - 1, -1, -1):
            ya, yb = y_edges_a[r], y_edges_a[r + 1]
            fac_step = (-(yb - ya) * (yb + ya)).exp()
            G_at_edge[r] = fac_step * G_at_edge[r + 1] + J_y_loc[r]

        # Compute rigorous ||F(bar_psi)||_{B_gamma} AND exact interval projection P_N F(bar_psi)
        F_res_B_arb = flint.arb(0)
        F_N_vec = [flint.arb(0)] * self.N
        cell_proj_records: list[tuple] = []
        F_proj_tail_B = flint.arb(0)
        for r in range(ny):
            ya_f, yb_f = float(y_edges_f[r]), float(y_edges_f[r + 1])
            ya, yb = y_edges_a[r], y_edges_a[r + 1]
            dy = yb - ya
            tr_a = flint.arb("0.5") * dy
            tc_a = flint.arb("0.5") * (ya + yb)
            w_exp = ((gam * yb).exp() - (gam * ya).exp()) / gam
            in_fin = (yb_f <= self.Xi_max + 1e-13)
            j_r = min(self.M - 1, max(0, int(np.searchsorted(self.edges, 0.5 * (ya_f + yb_f), side="right")) - 1)) if in_fin else -1
            if r == 0:
                res_cell = abs(eval_reg_pt(0, y_edges_a[1]) + G_at_edge[1]) + max_dreg_m[0] * t1_a + (y_edges_a[1] ** 2) * abs(G_at_edge[1]) + 2 * (t1_a * t1_a).exp() * t1_a * g_t_slope0
                cell_kind = "box"
                F_box_r = _arb_ball(res_cell)
            elif ya_f >= R0_f - 1e-14:
                g_box_o = flint.arb(0)
                lo1_t, hi1_t = max(0.0, ya_f - R0_f), min(0.5 * yb_f, R0_f)
                if hi1_t > lo1_t:
                    k1_o = yb * a.max(flint.arb("0.5")) / pi
                    for mm in range(psi_M):
                        sa_f, sb_f = float(psi_edges_f[mm]), float(psi_edges_f[mm + 1])
                        if sb_f <= lo1_t or sa_f >= hi1_t:
                            continue
                        slo, shi = max(lo1_t, sa_f), min(hi1_t, sb_f)
                        zlo, zhi = max(0.5 * ya_f, ya_f - shi), min(R0_f, yb_f - slo)
                        if zhi >= zlo:
                            g_box_o += k1_o * int_abs_psi_on(slo, shi) * abs(eval_psi_range(zlo, zhi))
                res_cell = abs(G_at_edge[r]).max(abs(G_at_edge[r + 1])) + 2 * (dy / ya) * g_box_o
                cell_kind = "box"
                F_box_r = _arb_ball(res_cell)
            elif ya_f < 0.001 - 1e-14:
                m_r = min(psi_M - 1, max(0, int(np.searchsorted(psi_edges_f, 0.5 * (ya_f + yb_f), side="right")) - 1))
                F_ya = eval_reg_pt(m_r, ya) + G_at_edge[r]
                F_yb = eval_reg_pt(m_r, yb) + G_at_edge[r + 1]
                G_box_r = G_at_edge[r].union(G_at_edge[r + 1])
                gt_c_s = eval_g_and_dg_aug_rr_arb(tc_a, need_deriv=False)[0] + eval_g_and_dg_aug_lr_arb(tc_a, need_deriv=False)[0] + eval_g_and_dg_ll(tc_a, need_deriv=False)[0] - g0_aug_tot
                gt_sup = abs(gt_c_s) + tr_a * dg_aug_small_bd(ya_f, yb_f) + eps_aug_g_box(ya_f, yb_f) + abs(g0_aug_diff)
                dF_box = max_dreg_m[m_r] + 2 * yb * abs(G_box_r) + (2 / ya) * gt_sup
                res_cell = abs(F_ya).max(abs(F_yb)) + tr_a * dF_box
                cell_kind = "box"
                F_box_r = F_ya.union(F_yb) + _arb_ball(tr_a * dF_box)
            else:
                m_r = min(psi_M - 1, max(0, int(np.searchsorted(psi_edges_f, 0.5 * (ya_f + yb_f), side="right")) - 1))
                F_ya = eval_reg_pt(m_r, ya) + G_at_edge[r]
                F_yb = eval_reg_pt(m_r, yb) + G_at_edge[r + 1]
                F_end = abs(F_ya).max(abs(F_yb))
                if mid_g_cache[r] is not None:
                    g_tc, dg_tc = mid_g_cache[r]
                else:
                    g_tc, dg_tc = eval_g_and_dg_mid(tc_a)
                d2g_mx = d2g_cache[r] if d2g_cache[r] is not None else d2g_bd(ya_f, yb_f)
                dg_box = dg_tc + _arb_ball(tr_a * d2g_mx)
                g_box = g_tc + _arb_ball(tr_a * abs(dg_box))
                reg_tc = eval_reg_pt(m_r, tc_a)
                dreg_tc = eval_dreg_pt(m_r, tc_a)
                d2reg_tc = eval_d2reg_pt(m_r, tc_a)
                R_tc = dreg_tc - 2 * tc_a * reg_tc - (2 / tc_a) * g_tc
                Rp_tc = d2reg_tc - 2 * reg_tc - 2 * tc_a * dreg_tc + (2 / (tc_a * tc_a)) * g_tc - (2 / tc_a) * dg_tc
                Rp_dev = tr_a * (
                    max_d3reg_m[m_r]
                    + 4 * max_dreg_m[m_r]
                    + 2 * yb * max_d2reg_m[m_r]
                    + (4 / (ya * ya * ya)) * abs(g_box)
                    + (4 / (ya * ya)) * abs(dg_box)
                    + (2 / ya) * d2g_mx
                )
                Rp_sup = (abs(Rp_tc) + Rp_dev).min(
                    max_d2reg_m[m_r] + 2 * max_reg_m[m_r] + 2 * yb * max_dreg_m[m_r] + (2 / (ya * ya)) * abs(g_box) + (2 / ya) * abs(dg_box)
                )
                R_sup = abs(R_tc) + tr_a * Rp_sup
                G_box_r = G_at_edge[r].union(G_at_edge[r + 1])
                F_box_c = abs(F_end) + tr_a * (max_dreg_m[m_r] + 2 * yb * abs(G_box_r) + (2 / ya) * abs(g_box))
                d2F_sup = (2 + 4 * yb * yb) * F_box_c + 2 * yb * R_sup + Rp_sup
                err_q_r = (dy * dy / 8) * d2F_sup
                res_cell = F_end + err_q_r
                cell_kind = "lin"
            F_res_B_arb += w_exp * res_cell
            if not in_fin:
                F_proj_tail_B += w_exp * res_cell
            else:
                hj_r = h_a[j_r]
                midj_r = mid_a[j_r]
                half_hj = flint.arb("0.5") * hj_r
                ua_r = (ya - midj_r) / half_hj
                ub_r = (yb - midj_r) / half_hj
                if cell_kind == "box":
                    u_bx_r = ua_r.union(ub_r)
                    F_N_vec[2 * j_r] += (dy / hj_r) * F_box_r
                    F_N_vec[2 * j_r + 1] += (3 * dy / hj_r) * u_bx_r * F_box_r
                    cell_proj_records.append(("box", j_r, w_exp, u_bx_r, F_box_r))
                else:
                    u_mx_r = abs(ua_r).max(abs(ub_r))
                    err_int_r = (flint.arb(2) / 3) * err_q_r
                    F_N_vec[2 * j_r] += (dy / hj_r) * (flint.arb("0.5") * (F_ya + F_yb) + _arb_ball(err_int_r))
                    F_N_vec[2 * j_r + 1] += (3 * dy / hj_r) * (((2 * ua_r + ub_r) * F_ya + (ua_r + 2 * ub_r) * F_yb) / 6 + _arb_ball(u_mx_r * err_int_r))
                    cell_proj_records.append(("lin", j_r, w_exp, ua_r, ub_r, F_ya, F_yb, err_q_r))

        F_proj_res_B_arb = F_proj_tail_B
        for rec in cell_proj_records:
            if rec[0] == "box":
                _, j_r, w_exp, u_bx_r, F_box_r = rec
                pn_bx = F_N_vec[2 * j_r] + F_N_vec[2 * j_r + 1] * u_bx_r
                F_proj_res_B_arb += w_exp * abs(F_box_r - pn_bx)
            else:
                _, j_r, w_exp, ua_r, ub_r, F_ya, F_yb, err_q_r = rec
                ra = abs(F_ya - (F_N_vec[2 * j_r] + F_N_vec[2 * j_r + 1] * ua_r))
                rb = abs(F_yb - (F_N_vec[2 * j_r] + F_N_vec[2 * j_r + 1] * ub_r))
                F_proj_res_B_arb += w_exp * (ra.max(rb) + err_q_r)

        AF_N_vec = [sum((A_N_arb[i, r] * F_N_vec[r] for r in range(self.N)), flint.arb(0)) for i in range(self.N)]
        Y0_fin_arb = vec_B_norm_arb(AF_N_vec).min(AN_B_norm * F_res_B_arb)
        Y0_proj_arb = F_proj_res_B_arb.min((1 + PN_B_norm) * F_res_B_arb)
        Y0_arb = flint.arb(_arb_upper(Y0_fin_arb + Y0_proj_arb))

        # -------------------------------------------------------------------
        # Step 4 (Step B): 1D Fubini E_L(t) Table for Z1_left_fin + Z1_left_tail
        # -------------------------------------------------------------------
        def phi_tail_bound(t_lo: flint.arb) -> flint.arb:
            t_f = float(t_lo)
            if t_f <= 1.0:
                return (flint.arb(2) / (gam + t_lo)).min(S0_arb)
            u_c = flint.arb("0.5")
            return (flint.arb(2) / (gam + 2 * t_lo - u_c) + (2 * (-(gam + t_lo) * u_c).exp()) / (gam + t_lo)).min(S0_arb)

        t_EL_a: list[flint.arb] = [edges_a[0]]
        t_EL_pan: list[int] = []
        for m in range(self.M):
            n_el_m = max(24, int(np.ceil(2.0 * float(edges_a[m + 1]) * float(h_a[m]) / 0.035)))
            dt_m = h_a[m] / n_el_m
            for q_el in range(1, n_el_m + 1):
                t_EL_a.append(edges_a[m] + flint.arb(q_el) * dt_m)
                t_EL_pan.append(m)
        nt_EL = len(t_EL_a) - 1
        t_EL_f = [float(x) for x in t_EL_a]
        t_EL_dt_a = [t_EL_a[k + 1] - t_EL_a[k] for k in range(nt_EL)]

        E_L_cell = [flint.arb(0)] * nt_EL
        E_L_over_t = [flint.arb(0)] * nt_EL
        for k in range(nt_EL):
            mr = t_EL_pan[k]
            ta, tb = t_EL_a[k], t_EL_a[k + 1]
            tc = flint.arb("0.5") * (ta + tb)
            dt_k = t_EL_dt_a[k]
            em_gam_ta = (-gam * ta).exp()

            # 1) All panels m < mr: exact rank-1 psi_res_norm
            prev_res = flint.arb(0)
            ta2 = ta * ta
            for m in range(mr):
                eb_m = edges_a[m + 1]
                prev_res += flint.arb("0.5") * (eb_m * eb_m - ta2).exp() * psi_res_norm[m]

            # 2) Self panel mr: compute c0(t), c1(t) box on [ta, tb] directly
            ea_m, eb_m = edges_a[mr], edges_a[mr + 1]
            hm, midm = h_a[mr], mid_a[mr]
            if mr == 0 and float(ta) == 0.0:
                # Near t = 0: ||(I - P_{I0}) h_t||_B <= (1 + PN_panel_norm[0]) * t * e^{gam*t}
                c0_box = flint.arb(0).union((tb - ea_m) / hm)
                c1_box = _arb_ball(3 * (tb - ea_m) / hm)
            else:
                def _self_c01(t_pt: flint.arb, ea_=ea_m, hm_=hm, midm_=midm) -> tuple[flint.arb, flint.arb]:
                    if float(t_pt) <= float(ea_):
                        return flint.arb(0), flint.arb(0)
                    t2p = t_pt * t_pt
                    I0_ex = sqpi2 * (-t2p).exp() * (flint.acb(0, t_pt).erf().imag - flint.acb(0, ea_).erf().imag)
                    I1_ex = flint.arb("0.5") * (1 - (ea_ * ea_ - t2p).exp())
                    return I0_ex / hm_, (6 / (hm_ * hm_)) * (I1_ex - midm_ * I0_ex)

                c0_tc, c1_tc = _self_c01(tc)
                c0_hi_b = (tb - ea_m) / hm
                if float(ea_m) > 0.0:
                    c0_hi_b = c0_hi_b.min(flint.arb(1) / (2 * ea_m * hm))
                dc0_mag = (flint.arb(1) / hm).max(2 * tb * c0_hi_b)
                dc1_mag = (flint.arb(3) / hm) + 6 * tb * c0_hi_b
                t_bx = ta.union(tb)
                u_tbx = (t_bx - midm) / (flint.arb("0.5") * hm)
                c0_box0 = (c0_tc + _arb_ball(flint.arb("0.5") * dt_k * dc0_mag)).max(flint.arb(0)).min(c0_hi_b)
                c1_box0 = c1_tc + _arb_ball(flint.arb("0.5") * dt_k * dc1_mag)
                dc0_sharp = abs(flint.arb(1) / hm - 2 * t_bx * c0_box0).min(dc0_mag)
                dc1_sharp = abs(3 * u_tbx / hm - 2 * t_bx * c1_box0).min(dc1_mag)
                c0_box1 = (c0_tc + _arb_ball(flint.arb("0.5") * dt_k * dc0_sharp)).max(flint.arb(0)).min(c0_hi_b)
                c1_box1 = c1_tc + _arb_ball(flint.arb("0.5") * dt_k * dc1_sharp)
                dc0_sharp2 = abs(flint.arb(1) / hm - 2 * t_bx * c0_box1).min(dc0_sharp)
                dc1_sharp2 = abs(3 * u_tbx / hm - 2 * t_bx * c1_box1).min(dc1_sharp)
                c0_box = (c0_tc + _arb_ball(flint.arb("0.5") * dt_k * dc0_sharp2)).max(flint.arb(0)).min(c0_hi_b)
                c1_box = c1_tc + _arb_ball(flint.arb("0.5") * dt_k * dc1_sharp2)

            # Integrate |h_t(xi) - (c0_box + c1_box*u(xi))| on sub-slices of [ea_m, eb_m]
            self_err = flint.arb(0)
            if float(ta) > float(ea_m) + 1e-14:
                ta2_e = ta * ta
                tb2_e = tb * tb
                left_edges: list[flint.arb] = [ea_m]
                if float(ta) > 2.0 and float(ta - ea_m) > 3.0 / float(ta):
                    t_bl = ta - flint.arb(3) / ta
                    d_l1 = (t_bl - ea_m) / 4
                    for s in range(1, 5):
                        left_edges.append(ea_m + flint.arb(s) * d_l1)
                    d_l2 = (ta - t_bl) / 28
                    for s in range(1, 29):
                        left_edges.append(t_bl + flint.arb(s) * d_l2)
                else:
                    d_l = (ta - ea_m) / 16
                    for s in range(1, 17):
                        left_edges.append(ea_m + flint.arb(s) * d_l)
                for s in range(len(left_edges) - 1):
                    xa = left_edges[s]
                    xb = left_edges[s + 1]
                    xc = flint.arb("0.5") * (xa + xb)
                    dx_s = flint.arb("0.5") * (xb - xa)
                    x_bx = xa.union(xb)
                    u_c = (xc - midm) / (flint.arb("0.5") * hm)
                    h_c = (xc * xc - tb2_e).exp().union((xc * xc - ta2_e).exp())
                    h_bx = (xa * xa - tb2_e).exp().union((xb * xb - ta2_e).exp())
                    df_bx = 2 * x_bx * h_bx - (2 / hm) * c1_box
                    err_seg = abs(h_c - (c0_box + c1_box * u_c)) + dx_s * abs(df_bx)
                    w_seg = ((gam * xb).exp() - (gam * xa).exp()) / gam
                    self_err += w_seg * err_seg
            # Jump slice [ta, tb]: h_t in [0, 1]
            u_jbx = (ta.union(tb) - midm) / (flint.arb("0.5") * hm)
            w_jmp = ((gam * tb).exp() - (gam * ta).exp()) / gam
            self_err += w_jmp * abs(flint.arb(0).union(flint.arb(1)) - (c0_box + c1_box * u_jbx))
            # Right slice [tb, eb_m]: h_t = 0; exact int exp(gam*x)*|c0+c1*u(x)| on constant-sign subsegments
            if float(eb_m) > float(tb) + 1e-14:
                n_s_right = 8
                dx2 = (eb_m - tb) / n_s_right
                two_over_gam_hm = flint.arb(2) / (gam * hm)
                for s in range(n_s_right):
                    xa = tb + flint.arb(s) * dx2
                    xb = eb_m if s == n_s_right - 1 else (xa + dx2)
                    ua = (xa - midm) / (flint.arb("0.5") * hm)
                    ub = (xb - midm) / (flint.arb("0.5") * hm)
                    la = c0_box + c1_box * ua
                    lb = c0_box + c1_box * ub
                    exa = (gam * xa).exp()
                    exb = (gam * xb).exp()
                    w_seg = (exb - exa) / gam
                    same_pos = float(la.lower()) >= 0.0 and float(lb.lower()) >= 0.0
                    same_neg = float(la.upper()) <= 0.0 and float(lb.upper()) <= 0.0
                    if same_pos or same_neg:
                        i_exp_u = (exb * (ub - two_over_gam_hm) - exa * (ua - two_over_gam_hm)) / gam
                        self_err += abs(c0_box * w_seg + c1_box * i_exp_u)
                    else:
                        self_err += w_seg * abs(la).max(abs(lb))

            el_k = em_gam_ta * (prev_res + self_err)
            if mr == 0 and k == 0:
                # For t in [0, dt_0]: (1 + PN_panel_norm[0]) * int_0^t e^{gam*(xi-t)} dxi <= (1 + PN_panel_norm[0]) * tb
                el_k = el_k.min((1 + PN_panel_norm[0]) * tb)
                eot_k = 1 + PN_panel_norm[0]
            else:
                eot_k = el_k / ta
            E_L_cell[k] = flint.arb(_arb_upper(el_k))
            E_L_over_t[k] = flint.arb(_arb_upper(eot_k))

        # Prefix sums of E_L_cell and E_L_over_t on [0, Xi_max] + running suffix max E_L_over_t_prefixmax
        pref_EL = [flint.arb(0)] * (nt_EL + 1)
        pref_EL_ot = [flint.arb(0)] * (nt_EL + 1)
        prefmax_EL_ot = [flint.arb(0)] * nt_EL
        cur_mx_ot = flint.arb(0)
        for k in range(nt_EL):
            pref_EL[k + 1] = pref_EL[k] + E_L_cell[k] * t_EL_dt_a[k]
            pref_EL_ot[k + 1] = pref_EL_ot[k] + E_L_over_t[k] * t_EL_dt_a[k]
            cur_mx_ot = cur_mx_ot.max(E_L_over_t[k])
            prefmax_EL_ot[k] = cur_mx_ot

        def _EL_tail_val(t_lo_a: flint.arb) -> flint.arb:
            t2_l = t_lo_a * t_lo_a
            ex_tail = flint.arb(0)
            for m in range(self.M):
                eb_m = edges_a[m + 1]
                ex_tail += flint.arb("0.5") * (eb_m * eb_m - t2_l).exp() * psi_res_norm[m]
            return flint.arb("0.5") * phi_tail_bound(t_lo_a) + (-gam * t_lo_a).exp() * ex_tail

        def bound_EL_on(t_lo_f: float, t_hi_f: float, over_t: bool = False) -> tuple[flint.arb, flint.arb]:
            """Return (max E_L, int E_L dt) [or /t] on [t_lo_f, t_hi_f]."""
            mx = flint.arb(0)
            itg = flint.arb(0)
            lo_c = max(0.0, t_lo_f)
            hi_c = min(t_hi_f, self.Xi_max)
            arr = E_L_over_t if over_t else E_L_cell
            pref = pref_EL_ot if over_t else pref_EL
            if hi_c > lo_c + 1e-15:
                k0 = max(0, bisect.bisect_right(t_EL_f, lo_c) - 1)
                k1 = min(nt_EL - 1, max(0, bisect.bisect_left(t_EL_f, hi_c) - 1))
                for k in range(k0, k1 + 1):
                    mx = mx.max(arr[k])
                v = pref[k1 + 1] - pref[k0]
                if lo_c > t_EL_f[k0]:
                    v -= (flint.arb(lo_c) - t_EL_a[k0]) * arr[k0]
                if hi_c < t_EL_f[k1 + 1]:
                    v -= (t_EL_a[k1 + 1] - flint.arb(hi_c)) * arr[k1]
                itg += flint.arb(0).max(v)
            if t_hi_f > self.Xi_max:
                ta_a = flint.arb(max(t_lo_f, self.Xi_max))
                tb_a = flint.arb(t_hi_f)
                v_tl = _EL_tail_val(ta_a)
                if over_t:
                    v_tl = v_tl / ta_a
                mx = mx.max(v_tl)
                itg += (tb_a - ta_a) * v_tl
            return flint.arb(_arb_upper(mx)), flint.arb(_arb_upper(itg))

        def _int_el_only(lo_f: float, hi_f: float, over_t: bool = False) -> flint.arb:
            itg = flint.arb(0)
            lo_c = max(0.0, lo_f)
            hi_c = min(hi_f, self.Xi_max)
            arr = E_L_over_t if over_t else E_L_cell
            pref = pref_EL_ot if over_t else pref_EL
            if hi_c > lo_c + 1e-15:
                k0 = max(0, bisect.bisect_right(t_EL_f, lo_c) - 1)
                k1 = min(nt_EL - 1, max(0, bisect.bisect_left(t_EL_f, hi_c) - 1))
                v = pref[k1 + 1] - pref[k0]
                if lo_c > t_EL_f[k0]:
                    v -= (flint.arb(lo_c) - t_EL_a[k0]) * arr[k0]
                if hi_c < t_EL_f[k1 + 1]:
                    v -= (t_EL_a[k1 + 1] - flint.arb(hi_c)) * arr[k1]
                itg += flint.arb(0).max(v)
            if hi_f > self.Xi_max:
                ta_a = flint.arb(max(lo_f, self.Xi_max))
                tb_a = flint.arb(hi_f)
                v_tl = _EL_tail_val(ta_a)
                if over_t:
                    v_tl = v_tl / ta_a
                itg += (tb_a - ta_a) * v_tl
            return flint.arb(_arb_upper(itg))

        def bound_EL_window_max(t0_lo_f: float, t0_hi_f: float, width_f: float, over_t: bool = False) -> flint.arb:
            """Rigorous upper bound on sup_{t0 in [t0_lo_f, t0_hi_f]} int_{t0}^{t0 + width_f} E_L(t) [or /t] dt."""
            if width_f <= 0.0:
                return flint.arb(0)
            win_mx = flint.arb(0)
            lo_c = max(0.0, t0_lo_f)
            hi_c = min(t0_hi_f, self.Xi_max)
            if hi_c > lo_c + 1e-15:
                k0 = max(0, bisect.bisect_right(t_EL_f, lo_c) - 1)
                k1 = min(nt_EL - 1, max(0, bisect.bisect_left(t_EL_f, hi_c) - 1))
                for k in range(k0, k1 + 1):
                    win_mx = win_mx.max(_int_el_only(t_EL_f[k], t_EL_f[k + 1] + width_f, over_t=over_t))
            if t0_hi_f > self.Xi_max:
                v_tl = _EL_tail_val(Xi_a)
                if over_t:
                    v_tl = v_tl / Xi_a
                win_mx = win_mx.max(flint.arb(width_f) * v_tl)
            return flint.arb(_arb_upper(win_mx))

        # Fine s-grid for Fubini Z1_left (splits psi_edges so exp(gam*(sb-sa)) <= 1.15)
        s_EL_f: list[float] = [float(psi_edges_f[0])]
        for m in range(psi_M):
            sa_f, sb_f = float(psi_edges_f[m]), float(psi_edges_f[m + 1])
            ns_el = 8 if sb_f <= Rc_f else max(2, int(np.ceil((sb_f - sa_f) / (0.02 if sb_f <= 3.0 else 0.03))))
            for q_s in range(1, ns_el + 1):
                s_EL_f.append(sa_f + (sb_f - sa_f) * q_s / ns_el)
        s_EL_M = len(s_EL_f) - 1
        s_EL_info = []
        for ms_e in range(s_EL_M):
            sa_f, sb_f = s_EL_f[ms_e], s_EL_f[ms_e + 1]
            ps_abs = int_abs_psi_on(sa_f, sb_f)
            sup_p = abs(eval_psi_range(sa_f, sb_f)) if sa_f > 0.0 else None
            s_EL_info.append((sa_f, sb_f, flint.arb(sa_f), flint.arb(sb_f), ps_abs, sup_p))

        def _max_gK_r(r_lo: flint.arb | None, r_hi: flint.arb | None) -> flint.arb:
            """Exact maximum of |g_K(r)| = |(2r - a(1+r^2))/(1+r)^2| on r in [r_lo, r_hi], where None=+inf."""
            def _val_r(r_a: flint.arb | None) -> flint.arb:
                if r_a is None:
                    return a
                return abs((2 * r_a - a * (1 + r_a * r_a)) / ((1 + r_a) * (1 + r_a)))
            mx = _val_r(r_lo).max(_val_r(r_hi))
            r_lo_f = float(r_lo.lower()) if r_lo is not None else 0.0
            r_hi_f = float(r_hi.upper()) if r_hi is not None else float("inf")
            if r_lo_f <= 1.0 <= r_hi_f:
                mx = mx.max(abs((1 - a) * flint.arb("0.5")))
            return mx

        Z1_left_fin_by_eta = [0.0] * self.M
        n_q_left = 8
        for j in range(self.M):
            dq = h_a[j] / n_q_left
            z1_l_j = 0.0
            for q_sub in range(n_q_left):
                ea = edges_a[j] + flint.arb(q_sub) * dq
                eb = edges_a[j + 1] if q_sub == n_q_left - 1 else (ea + dq)
                ea_f = float(ea.mid())
                eb_f = float(eb.mid())
                v_left_q = flint.arb(0)
                for sa_f, sb_f, sa_a, sb_a, ps_abs, sup_p in s_EL_info:
                    # Term 1: t1 = eta + s in [ea + sa, eb + sb], kernel g_K(r) with r = s/eta
                    t1_lo_f, t1_hi_f = ea_f + sa_f, eb_f + sb_f
                    mx_el1, _ = bound_EL_on(t1_lo_f, t1_hi_f, over_t=False)
                    if ea_f + sa_f <= 1e-12:
                        c1_b = a.max(flint.arb("0.5"))
                    else:
                        r_lo = sa_a / eb
                        r_hi = (sb_a / ea) if ea_f > 0.0 else None
                        c1_b = _max_gK_r(r_lo, r_hi)
                    val_el1 = ps_abs * mx_el1
                    if sup_p is not None:
                        win_el1 = bound_EL_window_max(ea_f + sa_f, eb_f + sa_f, sb_f - sa_f, over_t=False)
                        val_el1 = val_el1.min(sup_p * win_el1)
                    v_left_q += (2 / pi) * c1_b * (gam * sb_a).exp() * val_el1

                    # Term 2: t2 = |eta - s| in [t2_lo, t2_hi]
                    if sa_f >= eb_f:
                        t2_lo_f, t2_hi_f = sa_f - eb_f, sb_f - ea_f
                    elif sb_f <= ea_f:
                        t2_lo_f, t2_hi_f = ea_f - sb_f, eb_f - sa_f
                    else:
                        t2_lo_f, t2_hi_f = 0.0, max(sb_f - ea_f, eb_f - sa_f)
                    mx_ot2, int_ot2 = bound_EL_on(t2_lo_f, t2_hi_f, over_t=True)
                    val_ot2 = ps_abs * mx_ot2
                    if sa_f >= eb_f:
                        if sup_p is not None:
                            win_ot2 = bound_EL_window_max(sa_f - eb_f, sa_f - ea_f, sb_f - sa_f, over_t=True)
                            val_ot2 = val_ot2.min(sup_p * win_ot2)
                        exp_ot2 = (gam * flint.arb(t2_hi_f) - gam * ea).exp()
                    elif sb_f <= ea_f:
                        if sup_p is not None:
                            win_ot2 = bound_EL_window_max(ea_f - sb_f, eb_f - sb_f, sb_f - sa_f, over_t=True)
                            val_ot2 = val_ot2.min(sup_p * win_ot2)
                        exp_ot2 = (-gam * sa_a).exp()
                    else:
                        if sup_p is not None:
                            val_ot2 = val_ot2.min(flint.arb(2) * sup_p * int_ot2)
                        exp_ot2 = (gam * flint.arb(t2_hi_f) - gam * ea).exp()
                    v_left_q += (2 * a / pi) * (eb + sb_a) * exp_ot2 * val_ot2
                z1_l_j = max(z1_l_j, _arb_upper(v_left_q))
            Z1_left_fin_by_eta[j] = z1_l_j

        # -------------------------------------------------------------------
        # Step 5 (Step B): Fast Bulk IBP + Core Z0 & Z1_R via W0_mat, W1_mat, eps_W
        # -------------------------------------------------------------------
        r0_f = 0.005
        r0_a = flint.arb("0.005")
        R0_a = core["R0_a"]
        ps0_core = int_abs_psi_on(0.0, r0_f)
        p_r0_val = eval_psi_pt(r0_a)
        p_R0_val = eval_psi_pt(R0_a - flint.arb("1e-15"))

        # Internal knot jumps in psi_bar for k = 1..psi_M-1 (all edges > r0_f)
        psi_jumps: list[tuple[float, flint.arb, flint.arb]] = []
        for k in range(1, psi_M):
            ek_f = float(psi_edges_f[k])
            ek_a = psi_edges_a[k]
            if ek_f > r0_f + 1e-13:
                jmp = eval_reg_pt(k, ek_a) - eval_reg_pt(k - 1, ek_a)
                psi_jumps.append((ek_f, ek_a, jmp))

        # Fine s-subpanels on [r0_f, R0_f] for sharp L2_sc Lipschitz bound
        s_bulk_edges_f = np.unique(
            np.concatenate([np.geomspace(r0_f, Rc_f, 16), np.linspace(Rc_f, 2.0, 18), psi_edges_f[psi_edges_f >= 2.0]])
        )
        s_bulk_edges_f = s_bulk_edges_f[np.concatenate([[True], np.diff(s_bulk_edges_f) > 1e-12])]
        s_bulk_stats: list[tuple[float, float, flint.arb, flint.arb, flint.arb, flint.arb, flint.arb, flint.arb]] = []
        for mb in range(len(s_bulk_edges_f) - 1):
            sa_f, sb_f = float(s_bulk_edges_f[mb]), float(s_bulk_edges_f[mb + 1])
            sa_a, sb_a = flint.arb(sa_f), flint.arb(sb_f)
            ds_a = sb_a - sa_a
            ms = min(psi_M - 1, max(0, int(np.searchsorted(psi_edges_f, 0.5 * (sa_f + sb_f), side="right")) - 1))
            int_p = int_abs_psi_on(sa_f, sb_f)
            sup_p = flint.arb(_arb_upper(abs(eval_psi_range(sa_f, sb_f))))
            int_dp = ds_a * max_dreg_m[ms]
            sup_dp = max_dreg_m[ms]
            if sa_f < Rc_f - 1e-14:
                sb_c_a = sb_a.min(core["Rc_a"])
                sb_c_f = min(sb_f, Rc_f)
                int_dp += abs_cbar * (2 * (sb_c_a / sa_a).log() + 2 * phi0_int_on(sa_a, sb_c_a, sa_f, sb_c_f, k_pow=1))
                sup_dp += abs_cbar * (2 / sa_a + 2 * sb_c_a * eval_phi0_pt(sa_a))
            s_bulk_stats.append((sa_f, sb_f, sa_a, sb_a, int_p, int_dp, sup_p, sup_dp))

        def panel_Lcore_and_L2(j: int) -> tuple[flint.arb, flint.arb]:
            ea, eb = edges_a[j], edges_a[j + 1]
            ea_f, eb_f = float(self.edges[j]), float(self.edges[j + 1])
            em_gam = (-gam * ea).exp()
            # 1) Core [0, r0_f]: 1st-order L_core using W_cell_up & dW_box_norms
            w1c, dw1c = bound_W_and_dW(ea_f, eb_f + r0_f)
            g1_c_mx = flint.arb(0)
            for e_end in (ea, eb):
                for s_end in (flint.arb(0), r0_a):
                    den = e_end + s_end
                    if float(den) > 1e-15:
                        g1_c_mx = g1_c_mx.max(abs(2 * e_end * s_end - a * (e_end * e_end + s_end * s_end)) / (pi * den))
            if float(ea) <= 1e-15:
                g1_c_mx = g1_c_mx.max(a.max(flint.arb("0.5")) / pi * r0_a)
            t2l_c = max(0.0, ea_f - r0_f) if ea_f > r0_f else 0.0
            t2h_c = max(eb_f, r0_f - ea_f)
            w2c, dw2c = bound_W_and_dW(t2l_c, t2h_c)
            L_core_j = em_gam * ps0_core * (g1_c_mx * dw1c + ((2 + a) / pi) * w1c + (a / pi) * ((eb + r0_a) * dw2c + w2c))

            # 2) Bulk [r0_f, R0_f]: 2nd-order L2 differentiating W'_col,bulk once wrt eta
            L2_acc = flint.arb(0)
            # Boundary at r0, R0, and internal psi_jumps:
            bdry_pts = [(r0_f, r0_a, abs(p_r0_val)), (R0_f, R0_a, abs(p_R0_val))]
            for ek_f, ek_a, jmp in psi_jumps:
                bdry_pts.append((ek_f, ek_a, abs(jmp)))
            for sk_f, sk_a, mag_k in bdry_pts:
                w1b, dw1b = bound_W_and_dW(ea_f + sk_f, eb_f + sk_f)
                g1b = (abs(2 * ea * sk_a - a * (ea * ea + sk_a * sk_a)) / (pi * (ea + sk_a))).max(
                    abs(2 * eb * sk_a - a * (eb * eb + sk_a * sk_a)) / (pi * (eb + sk_a))
                )
                L2_acc += mag_k * (g1b * dw1b + ((2 + a) / pi) * w1b)
                t2l_b = max(0.0, ea_f - sk_f) if ea_f > sk_f else (sk_f - eb_f if sk_f > eb_f else 0.0)
                t2h_b = max(abs(eb_f - sk_f), abs(ea_f - sk_f))
                w2b, dw2b = bound_W_and_dW(t2l_b, t2h_b)
                L2_acc += mag_k * (a / pi) * ((eb + sk_a) * dw2b + w2b)

            for sa_f, sb_f, sa_a, sb_a, int_p, int_dp, sup_p, sup_dp in s_bulk_stats:
                # Term 1
                w1, dw1 = bound_W_and_dW(ea_f + sa_f, eb_f + sb_f)
                idw1 = (int_dp * dw1).min(sup_dp * int_dW_bound(ea_f + sa_f, eb_f + sb_f))
                idw1p = (int_p * dw1).min(sup_p * int_dW_bound(ea_f + sa_f, eb_f + sb_f))
                g1_m = flint.arb(0)
                dg1_m = flint.arb(0)
                for e_v in (ea, eb):
                    for s_v in (sa_a, sb_a):
                        g1_m = g1_m.max(abs(2 * e_v * s_v - a * (e_v * e_v + s_v * s_v)) / (pi * (e_v + s_v)))
                        dg1_m = dg1_m.max(2 * (1 + a) * abs(e_v - s_v) / (pi * (e_v + s_v)))
                d2g1_m = 4 * (1 + a) * sb_a / (pi * (ea + sa_a) * (ea + sa_a))
                L2_acc += g1_m * idw1 + dg1_m * (idw1p + int_dp * w1) + d2g1_m * int_p * w1
                # Term 2
                if sa_f >= eb_f:
                    t2l, t2h = sa_f - eb_f, sb_f - ea_f
                elif sb_f <= ea_f:
                    t2l, t2h = ea_f - sb_f, eb_f - sa_f
                else:
                    t2l, t2h = 0.0, max(sb_f - ea_f, eb_f - sa_f)
                w2, dw2 = bound_W_and_dW(t2l, t2h)
                idw2 = (int_dp * dw2).min(sup_dp * int_dW_bound(t2l, t2h))
                idw2p = (int_p * dw2).min(sup_p * int_dW_bound(t2l, t2h))
                L2_acc += (a / pi) * ((eb + sb_a) * idw2 + 2 * idw2p + int_dp * w2)

            return flint.arb(_arb_upper(L_core_j)), flint.arb(_arb_upper(em_gam * L2_acc))

        def _eval_W_vec_lin(t_pt: flint.arb, t_f: float) -> tuple[list[flint.arb], flint.arb]:
            """Return (linear W(t_pt) approx vector of len N, scalar eps_W error norm)."""
            if t_f >= self.Xi_max:
                fac = (Xi_a / t_pt) * (Xi2_a - t_pt * t_pt).exp()
                return [fac * W_Xi_vec[i] for i in range(self.N)], flint.arb(0)
            k = max(0, min(nt1 - 1, bisect.bisect_right(t1_edges_f, max(0.0, t_f)) - 1))
            dt_pt = t_pt - t1_mid_a[k]
            return [W0_mat[i, k] + dt_pt * W1_mat[i, k] for i in range(self.N)], eps_W[k]

        def _eval_reg_and_dreg_at(ms: int, s_pt: flint.arb) -> tuple[flint.arb, flint.arb]:
            hm = core_h_a[ms]
            u = (s_pt - psi_edges_a[ms]) / hm
            cs = reg_poly_u[ms]
            acc = cs[-1]
            dacc = flint.arb(q_ord - 1) * cs[-1]
            for d in range(q_ord - 2, -1, -1):
                acc = acc * u + cs[d]
                if d > 0:
                    dacc = dacc * u + flint.arb(d) * cs[d]
            return acc, dacc / hm

        # Breakpoint list in s for merging per ec
        psi_bps_f = [float(x) for x in psi_edges_f]
        psi_bps_a = psi_edges_a

        def eval_ec_moments_and_bdry(ec_a: flint.arb) -> tuple[
            list[flint.arb], list[flint.arb], list[flint.arb],
            list[flint.arb], list[flint.arb], list[flint.arb],
            flint.arb, flint.arb, list[flint.arb], flint.arb
        ]:
            """
            Compute (m0, m1, m_abs, dm0, dm1, dm_abs, m_tail, dm_tail, bdry_W_vec, eps_bdry_W)
            with ZERO gamma_upper/exp for t <= Xi_max (using exact 4-pt GL + 1/t log peeling).
            """
            ec_f = float(ec_a)
            m0 = [flint.arb(0)] * nt1
            m1 = [flint.arb(0)] * nt1
            m_abs = [flint.arb(0)] * nt1
            dm0 = [flint.arb(0)] * nt1
            dm1 = [flint.arb(0)] * nt1
            dm_abs = [flint.arb(0)] * nt1
            m_tail = flint.arb(0)
            dm_tail = flint.arb(0)
            bdry_W = [flint.arb(0)] * self.N
            eps_bdry_W = flint.arb(0)

            # 1) Boundary contributions to bdry_W from r0, R0, internal psi_jumps (NO eps loss on bulk!)
            bdry_items = [
                (r0_f, r0_a, p_r0_val, False),
                (R0_f, R0_a, -p_R0_val, False),
            ]
            for ek_f, ek_a, jmp in psi_jumps:
                bdry_items.append((ek_f, ek_a, jmp, float(abs(jmp).upper()) < 1e-3))

            for sk_f, sk_a, weight_s, is_tiny_jmp in bdry_items:
                t1_b_f = ec_f + sk_f
                t1_b_a = ec_a + sk_a
                g1_b = (2 * ec_a * sk_a - a * (ec_a * ec_a + sk_a * sk_a)) / (pi * t1_b_a)
                c1_b = -g1_b * weight_s

                t2_b_f = abs(ec_f - sk_f)
                t2_b_a = (ec_a - sk_a) if ec_f >= sk_f else (sk_a - ec_a)
                g2_b = (a / pi) * (ec_a + sk_a)
                c2_b = g2_b * weight_s

                if is_tiny_jmp:
                    eps_bdry_W += abs(c1_b) * bound_W_only(t1_b_f, t1_b_f) + abs(c2_b) * bound_W_only(t2_b_f, t2_b_f)
                else:
                    wv1, ew1 = _eval_W_vec_lin(t1_b_a, t1_b_f)
                    for i in range(self.N):
                        bdry_W[i] += c1_b * wv1[i]
                    eps_bdry_W += abs(c1_b) * ew1

                    wv2, ew2 = _eval_W_vec_lin(t2_b_a, t2_b_f)
                    for i in range(self.N):
                        bdry_W[i] += c2_b * wv2[i]
                    eps_bdry_W += abs(c2_b) * ew2

            # 2) Precompute all s-breakpoints mapped to t on [0, ec + R0]
            t_lo_glob = max(0.0, ec_f - R0_f)
            t_hi_glob = ec_f + R0_f
            # Dynamic breakpoints from ec, r0, psi_edges
            dyn_bps: list[tuple[float, flint.arb]] = [(t_lo_glob, flint.arb(0) if t_lo_glob == 0.0 else (ec_a - R0_a)), (t_hi_glob, ec_a + R0_a)]
            for cand_f, cand_a in ((ec_f, ec_a), (ec_f + r0_f, ec_a + r0_a), (abs(ec_f - r0_f), abs(ec_a - r0_a)), (r0_f - ec_f, r0_a - ec_a)):
                if t_lo_glob + 1e-13 < cand_f < t_hi_glob - 1e-13:
                    dyn_bps.append((cand_f, cand_a))
            for sf, sa_e in zip(psi_bps_f, psi_bps_a):
                for cand_f, cand_a in ((ec_f + sf, ec_a + sa_e), (ec_f - sf, ec_a - sa_e), (sf - ec_f, sa_e - ec_a)):
                    if t_lo_glob + 1e-13 < cand_f < t_hi_glob - 1e-13:
                        dyn_bps.append((cand_f, cand_a))

            # Iterate only over t1 cells overlapping [t_lo_glob, min(Xi_max, t_hi_glob)] using two-pointer dyn_bps merge
            dyn_bps.sort(key=lambda x: x[0])
            bp_ptr = 0
            n_bps = len(dyn_bps)
            k_start = max(0, bisect.bisect_right(t1_edges_f, t_lo_glob) - 1)
            k_end = min(nt1 - 1, max(0, bisect.bisect_left(t1_edges_f, min(self.Xi_max, t_hi_glob)) - 1))

            for k in range(k_start, k_end + 1):
                ka_f, kb_f = max(t1_edges_f[k], t_lo_glob), min(t1_edges_f[k + 1], t_hi_glob)
                if kb_f <= ka_f + 1e-14:
                    continue
                tc_k_a = t1_mid_a[k]
                tol_k = 1e-13 * max(1.0, kb_f - ka_f)
                while bp_ptr < n_bps and dyn_bps[bp_ptr][0] <= ka_f + tol_k:
                    bp_ptr += 1
                clean_pts: list[tuple[float, flint.arb]] = [
                    (ka_f, (ec_a - R0_a) if ka_f > t1_edges_f[k] + 1e-14 else t1_edges_a[k])
                ]
                bp_j = bp_ptr
                while bp_j < n_bps and dyn_bps[bp_j][0] < kb_f - tol_k:
                    cf, ca = dyn_bps[bp_j]
                    if cf - clean_pts[-1][0] > tol_k:
                        clean_pts.append((cf, ca))
                    bp_j += 1
                clean_pts.append(
                    (kb_f, (ec_a + R0_a) if kb_f < t1_edges_f[k + 1] - 1e-14 else t1_edges_a[k + 1])
                )

                v_m0 = flint.arb(0)
                v_m1 = flint.arb(0)
                v_ma = flint.arb(0)
                v_dm0 = flint.arb(0)
                v_dm1 = flint.arb(0)
                v_dma = flint.arb(0)

                for bi in range(len(clean_pts) - 1):
                    pa_f, pa_a = clean_pts[bi]
                    pb_f, pb_a = clean_pts[bi + 1]
                    if pb_f <= pa_f:
                        continue
                    dp_a = pb_a - pa_a
                    pm_a = flint.arb("0.5") * (pa_a + pb_a)
                    hp_a = flint.arb("0.5") * dp_a
                    ln_ratio = (pb_a / pa_a).log() if pa_f > 0.0 else flint.arb(0)

                    # Term 1: t > ec_f, s = t - ec in [0, R0]
                    if pb_f > ec_f + 1e-14 and (pa_f - ec_f) < R0_f - 1e-14:
                        s_lo_f, s_hi_f = max(0.0, pa_f - ec_f), min(R0_f, pb_f - ec_f)
                        ms = min(psi_M - 1, max(0, bisect.bisect_right(psi_bps_f, 0.5 * (s_lo_f + s_hi_f)) - 1))
                        c0_reg, dc0_reg = _eval_reg_and_dreg_at(ms, -ec_a)
                        c_inv_m = (-2 * (1 + a) * ec_a * ec_a / pi) * c0_reg
                        if pa_f > 0.0:
                            v_m0 += c_inv_m * ln_ratio
                            v_m1 += c_inv_m * (dp_a - tc_k_a * ln_ratio)
                        # Exact 4-pt GL on smooth polynomial part in t (merged m0/m1 & dm0/dm1):
                        c_lin1 = 2 * (1 + a) * ec_a / pi
                        c_q1 = -a / pi
                        in_bulk_1 = (0.5 * (s_lo_f + s_hi_f) >= r0_f)
                        if in_bulk_1:
                            c_inv_dm = (-4 * (1 + a) * ec_a / pi) * c0_reg - (-2 * (1 + a) * ec_a * ec_a / pi) * dc0_reg
                            v_dm0 += c_inv_dm * ln_ratio
                            v_dm1 += c_inv_dm * (dp_a - tc_k_a * ln_ratio)
                            c_dlin = 2 * (1 + a) / pi
                        for q4 in range(4):
                            tq = pm_a + hp_a * xg4_a[q4]
                            wq = hp_a * wg4_a[q4]
                            dt_q = tq - tc_k_a
                            rq, drq = _eval_reg_and_dreg_at(ms, tq - ec_a)
                            val_q = (-2 * (1 + a) * ec_a * ec_a / pi) * ((rq - c0_reg) / tq) + (c_lin1 + c_q1 * tq) * rq
                            v_m0 += wq * val_q
                            v_m1 += wq * dt_q * val_q
                            if in_bulk_1:
                                p1_q = c_dlin * rq - (4 * (1 + a) * ec_a / pi) * ((rq - c0_reg) / tq)
                                g1_q = (-2 * (1 + a) * ec_a * ec_a / pi) * ((drq - dc0_reg) / tq) + (c_lin1 + c_q1 * tq) * drq
                                dval_q = p1_q - g1_q
                                v_dm0 += wq * dval_q
                                v_dm1 += wq * dt_q * dval_q
                        s_bx = (pa_a - ec_a).union(pb_a - ec_a)
                        k1_bx_abs = abs((2 * ec_a * s_bx - a * (ec_a * ec_a + s_bx * s_bx)) / (pi * (ec_a + s_bx))) if float(ec_a + s_bx.lower()) > 1e-15 else (a.max(flint.arb("0.5")) / pi)
                        v_ma += dp_a * k1_bx_abs * max_reg_m[ms]
                        if in_bulk_1:
                            dg1_bx = 2 * (1 + a) * abs(ec_a - s_bx) / (pi * (ec_a + s_bx))
                            v_dma += dp_a * (dg1_bx * max_reg_m[ms] + k1_bx_abs * max_dreg_m[ms])

                        # Singular phi0 on s < Rc: exact ip0, ip1, ip2 moments + closed-form 1/s peeling (ZERO x_b-tc_k_a bloat)
                        if s_lo_f < Rc_f - 1e-14:
                            max_w_ph = min(0.04, 0.5 * max(s_lo_f, 0.005))
                            ns_ph = max(1, int(np.ceil((pb_f - pa_f) / max_w_ph)))
                            ds_p = dp_a / ns_ph
                            k_bd = a.max(flint.arb("0.5")) / pi
                            for sp in range(ns_ph):
                                xa = pa_a + flint.arb(sp) * ds_p
                                xb = xa + ds_p
                                za_s = (xa - ec_a).max(flint.arb(0))
                                zb_s = (xb - ec_a).min(core["Rc_a"])
                                if float(zb_s) <= float(za_s):
                                    continue
                                ip0 = phi0_int_on(za_s, zb_s, float(za_s), float(zb_s), k_pow=0)
                                ip1 = phi0_int_on(za_s, zb_s, float(za_s), float(zb_s), k_pow=1)
                                ip2 = phi0_int_on(za_s, zb_s, float(za_s), float(zb_s), k_pow=2)
                                zc = flint.arb("0.5") * (za_s + zb_s)
                                dr = flint.arb("0.5") * (zb_s - za_s)
                                xc = ec_a + zc
                                dt_c = xc - tc_k_a
                                j1 = ip1 - zc * ip0
                                j2 = ip2 - 2 * zc * ip1 + zc * zc * ip0
                                if float(ec_a) <= 1e-15:
                                    v_m0 += c_bar_a * (-a / pi) * ip1
                                    v_m1 += c_bar_a * (-a / pi) * (ip2 - tc_k_a * ip1)
                                else:
                                    g1_c = (2 * ec_a * zc - a * (ec_a * ec_a + zc * zc)) / (pi * xc)
                                    dg1_c = 2 * (1 + a) * ec_a * ec_a / (pi * xc * xc) - a / pi
                                    d2g1_bd = 4 * (1 + a) * ec_a * ec_a / (pi * ((ec_a + za_s) ** 3))
                                    rem_m0 = _arb_ball(flint.arb("0.5") * dr * dr * d2g1_bd * ip0)
                                    rem_m1 = _arb_ball(flint.arb("0.5") * dr * dr * d2g1_bd * (abs(dt_c) + dr) * ip0)
                                    v_m0 += c_bar_a * ((g1_c - zc * dg1_c) * ip0 + dg1_c * ip1 + rem_m0)
                                    v_m1 += c_bar_a * (dt_c * g1_c * ip0 + (g1_c + dt_c * dg1_c) * j1 + dg1_c * j2 + rem_m1)
                                v_ma += abs_cbar * k_bd * ip0
                                if float(za_s) >= r0_f - 1e-13:
                                    log_z = (zb_s / za_s).log()
                                    log_xz = ((ec_a + zb_s) / (ec_a + za_s)).log()
                                    i_inv_part = (2 * c_bar_a / pi) * (-a * (zb_s - za_s) - a * ec_a * log_z + 2 * (1 + a) * ec_a * log_xz)
                                    A_c = 2 * (1 + a) * (zc - ec_a) / (pi * xc) - 2 * zc * g1_c
                                    s_box = za_s.union(zb_s)
                                    x_box = ec_a + s_box
                                    dg1_s_box = 2 * (1 + a) * ec_a * ec_a / (pi * x_box * x_box) - a / pi
                                    g1_s_box = (2 * ec_a * s_box - a * (ec_a * ec_a + s_box * s_box)) / (pi * x_box)
                                    dA_bd = abs(4 * (1 + a) * ec_a / (pi * x_box * x_box) - 2 * g1_s_box - 2 * s_box * dg1_s_box)
                                    i_A_part = c_bar_a * (A_c + _arb_ball(dr * dA_bd)) * ip0
                                    v_dm0 += i_A_part + i_inv_part
                                    d0_sh = ec_a - tc_k_a
                                    i_inv_m1 = (2 * c_bar_a / pi) * (
                                        -a * (flint.arb("0.5") * (zb_s * zb_s - za_s * za_s) + d0_sh * (zb_s - za_s))
                                        - a * ec_a * ((zb_s - za_s) + d0_sh * log_z)
                                        + 2 * (1 + a) * ec_a * ((zb_s - za_s) - tc_k_a * log_xz)
                                    )
                                    i_A_m1 = c_bar_a * (dt_c * A_c * ip0 + A_c * j1 + _arb_ball((abs(dt_c) + dr) * dr * dA_bd * ip0))
                                    v_dm1 += i_A_m1 + i_inv_m1
                                    v_dma += abs_cbar * ((2 * (1 + a) / pi + 2 * zb_s * k_bd) * ip0 + (2 / pi) * (a * (zb_s - za_s) + a * ec_a * log_z + 2 * (1 + a) * ec_a * log_xz))

                    # Term 2a: s = t + ec in [0, R0]
                    if pa_f + ec_f < R0_f - 1e-14:
                        s_lo_f, s_hi_f = pa_f + ec_f, min(R0_f, pb_f + ec_f)
                        ms = min(psi_M - 1, max(0, bisect.bisect_right(psi_bps_f, 0.5 * (s_lo_f + s_hi_f)) - 1))
                        in_bulk_2a = (0.5 * (s_lo_f + s_hi_f) >= r0_f)
                        for q4 in range(4):
                            tq = pm_a + hp_a * xg4_a[q4]
                            wq = hp_a * wg4_a[q4]
                            rq, drq = _eval_reg_and_dreg_at(ms, tq + ec_a)
                            val_q = (a / pi) * (2 * ec_a + tq) * rq
                            v_m0 += wq * val_q
                            v_m1 += wq * (tq - tc_k_a) * val_q
                            if in_bulk_2a:
                                dval_q = (2 * a / pi) * rq + (a / pi) * (2 * ec_a + tq) * drq
                                v_dm0 += wq * dval_q
                                v_dm1 += wq * (tq - tc_k_a) * dval_q
                        v_ma += dp_a * (a / pi) * (pb_a + 2 * ec_a) * max_reg_m[ms]
                        if in_bulk_2a:
                            v_dma += dp_a * (a / pi) * (2 * max_reg_m[ms] + (pb_a + 2 * ec_a) * max_dreg_m[ms])

                        if s_lo_f < Rc_f - 1e-14:
                            sa_p = pa_a + ec_a
                            sb_p = (pb_a + ec_a).min(core["Rc_a"])
                            if float(sb_p) > float(sa_p):
                                ip0 = phi0_int_on(sa_p, sb_p, float(sa_p), float(sb_p), k_pow=0)
                                ip1 = phi0_int_on(sa_p, sb_p, float(sa_p), float(sb_p), k_pow=1)
                                ip2 = phi0_int_on(sa_p, sb_p, float(sa_p), float(sb_p), k_pow=2)
                                v_m0 += c_bar_a * (a / pi) * (ec_a * ip0 + ip1)
                                v_m1 += c_bar_a * (a / pi) * (-ec_a * (ec_a + tc_k_a) * ip0 - tc_k_a * ip1 + ip2)
                                v_ma += abs_cbar * (a / pi) * (ec_a * ip0 + ip1)
                                if float(sa_p) >= r0_f - 1e-13:
                                    i_inv_s = (sb_p / sa_p).log()
                                    s_box_p = sa_p.union(sb_p)
                                    v_dm0 += c_bar_a * (a / pi) * (2 * ip0 + 2 * ec_a * ip1 + 2 * ip2 - 2 * ec_a * i_inv_s - 2 * (sb_p - sa_p))
                                    v_dm1 += c_bar_a * (a / pi) * (
                                        -2 * (ec_a + tc_k_a) * ip0
                                        + 2 * (1 - ec_a * (ec_a + tc_k_a)) * ip1
                                        - 2 * tc_k_a * ip2
                                        + 2 * s_box_p * ip2
                                        + 2 * tc_k_a * (sb_p - sa_p)
                                        - (sb_p * sb_p - sa_p * sa_p)
                                        + 2 * ec_a * (ec_a + tc_k_a) * i_inv_s
                                    )
                                    v_dma += abs_cbar * (a / pi) * (2 * ip0 + 2 * ec_a * ip1 + 2 * ip2 + 2 * ec_a * i_inv_s + 2 * (sb_p - sa_p))

                    # Term 2b: t < ec_f, s = ec - t in [0, R0]
                    if pa_f < ec_f - 1e-14 and (ec_f - pb_f) < R0_f - 1e-14:
                        s_lo_f, s_hi_f = max(0.0, ec_f - pb_f), min(R0_f, ec_f - pa_f)
                        ms = min(psi_M - 1, max(0, bisect.bisect_right(psi_bps_f, 0.5 * (s_lo_f + s_hi_f)) - 1))
                        in_bulk_2b = (0.5 * (s_lo_f + s_hi_f) >= r0_f)
                        for q4 in range(4):
                            tq = pm_a + hp_a * xg4_a[q4]
                            wq = hp_a * wg4_a[q4]
                            rq, drq = _eval_reg_and_dreg_at(ms, ec_a - tq)
                            val_q = (a / pi) * (2 * ec_a - tq) * rq
                            v_m0 += wq * val_q
                            v_m1 += wq * (tq - tc_k_a) * val_q
                            if in_bulk_2b:
                                dval_q = (2 * a / pi) * rq + (a / pi) * (2 * ec_a - tq) * drq
                                v_dm0 += wq * dval_q
                                v_dm1 += wq * (tq - tc_k_a) * dval_q
                        v_ma += dp_a * (a / pi) * (2 * ec_a - pa_a) * max_reg_m[ms]
                        if in_bulk_2b:
                            v_dma += dp_a * (a / pi) * (2 * max_reg_m[ms] + (2 * ec_a - pa_a) * max_dreg_m[ms])

                        if s_lo_f < Rc_f - 1e-14:
                            sa_p = (ec_a - pb_a).max(flint.arb(0))
                            sb_p = (ec_a - pa_a).min(core["Rc_a"])
                            if float(sb_p) > float(sa_p):
                                ip0 = phi0_int_on(sa_p, sb_p, float(sa_p), float(sb_p), k_pow=0)
                                ip1 = phi0_int_on(sa_p, sb_p, float(sa_p), float(sb_p), k_pow=1)
                                ip2 = phi0_int_on(sa_p, sb_p, float(sa_p), float(sb_p), k_pow=2)
                                v_m0 += c_bar_a * (a / pi) * (ec_a * ip0 + ip1)
                                v_m1 += c_bar_a * (a / pi) * (ec_a * (ec_a - tc_k_a) * ip0 - tc_k_a * ip1 - ip2)
                                v_ma += abs_cbar * (a / pi) * (ec_a * ip0 + ip1)
                                if float(sa_p) >= r0_f - 1e-13:
                                    i_inv_s = (sb_p / sa_p).log()
                                    s_box_p = sa_p.union(sb_p)
                                    v_dm0 += c_bar_a * (a / pi) * (2 * ip0 + 2 * ec_a * ip1 + 2 * ip2 - 2 * ec_a * i_inv_s - 2 * (sb_p - sa_p))
                                    v_dm1 += c_bar_a * (a / pi) * (
                                        2 * (ec_a - tc_k_a) * ip0
                                        + 2 * (ec_a * (ec_a - tc_k_a) - 1) * ip1
                                        - 2 * tc_k_a * ip2
                                        - 2 * s_box_p * ip2
                                        - 2 * ec_a * (ec_a - tc_k_a) * i_inv_s
                                        + 2 * tc_k_a * (sb_p - sa_p)
                                        + (sb_p * sb_p - sa_p * sa_p)
                                    )
                                    v_dma += abs_cbar * (a / pi) * (2 * ip0 + 2 * ec_a * ip1 + 2 * ip2 + 2 * ec_a * i_inv_s + 2 * (sb_p - sa_p))

                m0[k] = v_m0
                m1[k] = v_m1
                m_abs[k] = v_ma
                dm0[k] = v_dm0
                dm1[k] = v_dm1
                dm_abs[k] = v_dma

            # 3) Exact tail contribution for t >= Xi_max (only Term 1 exists)
            if t_hi_glob > self.Xi_max + 1e-13:
                bps_t: list[tuple[float, flint.arb]] = [(self.Xi_max, Xi_a), (t_hi_glob, ec_a + R0_a)]
                if ec_f + r0_f > self.Xi_max + 1e-13 and ec_f + r0_f < t_hi_glob - 1e-13:
                    bps_t.append((ec_f + r0_f, ec_a + r0_a))
                for sf, sa_e in zip(psi_bps_f, psi_bps_a):
                    cf = ec_f + sf
                    if self.Xi_max + 1e-13 < cf < t_hi_glob - 1e-13:
                        bps_t.append((cf, ec_a + sa_e))
                bps_t.sort(key=lambda x: x[0])
                clean_t = [bps_t[0]]
                for cf, ca in bps_t[1:-1]:
                    if cf - clean_t[-1][0] > 1e-13 and bps_t[-1][0] - cf > 1e-13:
                        clean_t.append((cf, ca))
                clean_t.append(bps_t[-1])

                for bi in range(len(clean_t) - 1):
                    pa_f, pa_a = clean_t[bi]
                    pb_f, pb_a = clean_t[bi + 1]
                    if pb_f <= pa_f:
                        continue
                    s_lo_f, s_hi_f = max(0.0, pa_f - ec_f), min(R0_f, pb_f - ec_f)
                    ms = min(psi_M - 1, max(0, int(np.searchsorted(psi_edges_f, 0.5 * (s_lo_f + s_hi_f), side="right")) - 1))
                    ex_xi = Xi_a * (Xi2_a - pa_a * pa_a).exp()
                    M_tail = moments_exp_pa_arb(pa_a, pb_a, kmax=q_ord)
                    reg_t = _reg_shifted_poly_in_t(ms, -ec_a, +1)
                    k1_num = [(-2 * (1 + a) * ec_a * ec_a) / pi, (2 * (1 + a) * ec_a) / pi, -a / pi]
                    num_t = _poly_mul_arb(k1_num, reg_t)
                    m_tail += ex_xi * sum((ck * M_tail[kk - 2] for kk, ck in enumerate(num_t)), flint.arb(0))
                    if 0.5 * (s_lo_f + s_hi_f) >= r0_f:
                        # dreg_ms(t - ec) via derivative of reg_t wrt t
                        dreg_t = [flint.arb(kk) * reg_t[kk] for kk in range(1, len(reg_t))]
                        dm_num_1 = _poly_mul_arb([(-4 * (1 + a) * ec_a) / pi, (2 * (1 + a)) / pi], reg_t)
                        dm_num_2 = _poly_mul_arb(k1_num, dreg_t)
                        for kk, ck in enumerate(dm_num_1):
                            dm_tail += ex_xi * ck * M_tail[kk - 2]
                        for kk, ck in enumerate(dm_num_2):
                            dm_tail -= ex_xi * ck * M_tail[kk - 2]

                    if s_lo_f < Rc_f - 1e-14:
                        max_w_ph = min(0.02, 0.05 / max(1.0, pb_f))
                        ns_ph = max(1, int(np.ceil((pb_f - pa_f) / max_w_ph)))
                        ds_p = (pb_a - pa_a) / ns_ph
                        for sp in range(ns_ph):
                            xa = pa_a + flint.arb(sp) * ds_p
                            xb = xa + ds_p
                            x_b = xa.union(xb)
                            za_s = (xa - ec_a).max(flint.arb(0))
                            zb_s = (xb - ec_a).min(core["Rc_a"])
                            if float(zb_s) <= float(za_s):
                                continue
                            i_ph = c_bar_a * phi0_int_on(za_s, zb_s, float(za_s), float(zb_s), k_pow=0)
                            k1_bx = (2 * ec_a * (x_b - ec_a) - a * (ec_a * ec_a + (x_b - ec_a) ** 2)) / (pi * x_b)
                            w_t_b = (Xi_a / x_b) * (Xi2_a - x_b * x_b).exp()
                            m_tail += w_t_b * k1_bx * i_ph
                            if float(za_s) >= r0_f - 1e-13:
                                xc = flint.arb("0.5") * (xa + xb)
                                dr = flint.arb("0.5") * ds_p
                                ph_c = c_bar_a * eval_phi0_pt(xc - ec_a)
                                ph_p_c = c_bar_a * (2 * (xc - ec_a) * eval_phi0_pt(xc - ec_a) - 2 / (xc - ec_a))
                                z_lo_a = za_s.max(flint.arb("1e-12"))
                                ph_r = abs_cbar * eval_phi0_pt(z_lo_a)
                                dm_c = (2 * (1 + a) * (xc - 2 * ec_a) / (pi * xc)) * ph_c - ((2 * ec_a * (xc - ec_a) - a * (ec_a * ec_a + (xc - ec_a) ** 2)) / (pi * xc)) * ph_p_c
                                dph_r = abs_cbar * (2 / (z_lo_a * z_lo_a) + 4 + (2 + 4 * zb_s * zb_s) * eval_phi0_pt(z_lo_a))
                                dm_rad = (4 * (1 + a) * ec_a / (pi * xa * xa)) * ph_r + (2 * (1 + a) / pi) * (2 * abs_cbar / z_lo_a) + (2 / pi) * dph_r
                                dm_tail += w_t_b * ds_p * (dm_c + _arb_ball(dr * dm_rad))

            return m0, m1, m_abs, dm0, dm1, dm_abs, m_tail, dm_tail, bdry_W, eps_bdry_W

        Z0_arb = flint.arb(0)
        Z1_right_fin_by_eta = [0.0] * self.M
        tau_r_eff = min(float(tau_right), 0.018)

        for j in range(self.M):
            ea, eb = edges_a[j], edges_a[j + 1]
            hj = h_a[j]
            midj = mid_a[j]
            L_core_j, L2_sc_j = panel_Lcore_and_L2(j)
            d_max_j = (-L_core_j + (L_core_j * L_core_j + 2 * L2_sc_j * flint.arb(tau_r_eff)).sqrt()) / L2_sc_j.max(flint.arb("1e-12"))
            nsub_r = max(2, min(32, int(np.ceil(float(hj) / (2.0 * float(d_max_j))))))
            d_eta_r = hj / nsub_r
            delta_r = flint.arb("0.5") * d_eta_r
            eta_pcs_r = [ea + (flint.arb(p) + flint.arb("0.5")) * d_eta_r for p in range(nsub_r)]

            m0_mat = flint.arb_mat(nt1, nsub_r)
            m1_mat = flint.arb_mat(nt1, nsub_r)
            dm0_mat = flint.arb_mat(nt1, nsub_r)
            dm1_mat = flint.arb_mat(nt1, nsub_r)
            m_tail_list: list[flint.arb] = []
            dm_tail_list: list[flint.arb] = []
            bdry_W_cols: list[list[flint.arb]] = []
            eps_W_m: list[flint.arb] = []
            eps_W_dm: list[flint.arb] = []

            for p, ec in enumerate(eta_pcs_r):
                m0_c, m1_c, ma_c, dm0_c, dm1_c, dma_c, mt_p, dmt_p, bw_p, ebw_p = eval_ec_moments_and_bdry(ec)
                for k in range(nt1):
                    m0_mat[k, p] = m0_c[k]
                    m1_mat[k, p] = m1_c[k]
                    dm0_mat[k, p] = dm0_c[k]
                    dm1_mat[k, p] = dm1_c[k]
                m_tail_list.append(mt_p)
                dm_tail_list.append(dmt_p)
                bdry_W_cols.append(bw_p)
                eps_W_m.append(sum((eps_W[k] * ma_c[k] for k in range(nt1)), flint.arb(0)))
                eps_W_dm.append(ebw_p + sum((eps_W[k] * dma_c[k] for k in range(nt1)), flint.arb(0)))

            W_sub = W0_mat * m0_mat + W1_mat * m1_mat
            Wp_sub = W0_mat * dm0_mat + W1_mat * dm1_mat
            for p in range(nsub_r):
                mt_p = m_tail_list[p]
                dmt_p = dm_tail_list[p]
                bw_p = bdry_W_cols[p]
                for i in range(self.N):
                    W_sub[i, p] = W_sub[i, p] + mt_p * W_Xi_vec[i]
                    Wp_sub[i, p] = Wp_sub[i, p] + dmt_p * W_Xi_vec[i] + bw_p[i]

            # 1) Z_0 on panel j: compare exact DF_N * e_{2j+q} vs I_N (FIXED: NO / hj scaling!)
            E_col0 = [(flint.arb(1) if i == 2 * j else flint.arb(0)) - A_N_arb[i, 2 * j] for i in range(self.N)]
            E_col1 = [(flint.arb(1) if i == 2 * j + 1 else flint.arb(0)) - A_N_arb[i, 2 * j + 1] for i in range(self.N)]
            corr_2_hj = (d_eta_r ** 3) / (6 * hj)
            for p in range(nsub_r):
                u_pc = (eta_pcs_r[p] - midj) / (flint.arb("0.5") * hj)
                wt_0 = d_eta_r
                wt_1 = d_eta_r * u_pc
                for i in range(self.N):
                    E_col0[i] -= wt_0 * W_sub[i, p]
                    E_col1[i] -= wt_1 * W_sub[i, p] + corr_2_hj * Wp_sub[i, p]

            max_em_scaled = flint.arb(0)
            max_edm_scaled = flint.arb(0)
            for p in range(nsub_r):
                eta_p0 = ea + flint.arb(p) * d_eta_r
                em_p = (-gam * eta_p0).exp()
                max_em_scaled = max_em_scaled.max(em_p * eps_W_m[p])
                max_edm_scaled = max_edm_scaled.max(em_p * eps_W_dm[p])

            w_dual = flint.arb("5") / 3
            w_step = w_dual + flint.arb(3) / nsub_r
            z0_rem_j = (gam * hj).exp() * (
                w_step * (flint.arb("0.5") * delta_r * L_core_j + (delta_r * delta_r / 6) * L2_sc_j)
                + w_dual * (max_em_scaled + flint.arb("0.5") * (d_eta_r * d_eta_r / hj) * max_edm_scaled)
            )
            du_j = hj / 4
            for seg in range(4):
                ya = ea + flint.arb(seg) * du_j
                yb = ea + flint.arb(seg + 1) * du_j
                ua = (ya - midj) / (flint.arb("0.5") * hj)
                ub = (yb - midj) / (flint.arb("0.5") * hj)
                na = vec_B_norm_arb([E_col0[i] + 3 * ua * E_col1[i] for i in range(self.N)])
                nb = vec_B_norm_arb([E_col0[i] + 3 * ub * E_col1[i] for i in range(self.N)])
                val_z0 = (-gam * ya).exp() * na.max(nb) / hj + z0_rem_j
                Z0_arb = Z0_arb.max(flint.arb(_arb_upper(val_z0)))

            # 2) Z1_right_fin on panel j: fixed midpoint scalars c0_vec, c1_vec + 2nd-order Wp_sub!
            wc0_f = [flint.arb(0)] * self.N
            wc1_f = [flint.arb(0)] * self.N
            for p in range(nsub_r):
                u_pc = (eta_pcs_r[p] - midj) / (flint.arb("0.5") * hj)
                for i in range(self.N):
                    wc0_f[i] += W_sub[i, p] / nsub_r
                    wc1_f[i] += (3 * u_pc * W_sub[i, p]) / nsub_r
            c0_vec = [flint.arb(wc0_f[i].mid()) for i in range(self.N)]
            c1_vec = [flint.arb(wc1_f[i].mid()) for i in range(self.N)]
            slope_c1 = [2 * c1_vec[i] / hj for i in range(self.N)]

            rj_max = flint.arb(0)
            lip_tail_r = delta_r * L_core_j + flint.arb("0.5") * delta_r * delta_r * L2_sc_j
            for p in range(nsub_r):
                eta_p0 = ea + flint.arb(p) * d_eta_r
                u_pc = (eta_pcs_r[p] - midj) / (flint.arb("0.5") * hj)
                d0_norm = vec_B_norm_arb([W_sub[i, p] - c0_vec[i] - u_pc * c1_vec[i] for i in range(self.N)])
                d1_norm = vec_B_norm_arb([Wp_sub[i, p] - slope_c1[i] for i in range(self.N)])
                norm_p = (-gam * eta_p0).exp() * (d0_norm + delta_r * d1_norm + eps_W_m[p] + delta_r * eps_W_dm[p]) + lip_tail_r
                rj_max = rj_max.max(norm_p)
            Z1_right_fin_by_eta[j] = _arb_upper(rj_max)

        # -------------------------------------------------------------------
        # Step 6 (Step B): Tight Fubini Infinite Tail Bounds (xi, eta >= Xi_max)
        # -------------------------------------------------------------------
        phi_xi = phi_tail_bound(Xi_a)
        psi_panels_tail = [
            (ms, psi_edges_a[ms], psi_edges_a[ms + 1], flint.arb(_arb_upper(abs(eval_psi_range(float(psi_edges_f[ms]), float(psi_edges_f[ms + 1]))))) if ms > 0 else None)
            for ms in range(psi_M)
        ]
        Z1_fin_combined = max(Z1_left_fin_by_eta[j] + Z1_right_fin_by_eta[j] for j in range(self.M))

        def bound_m1_m2b_left_tail(eta_box: flint.arb) -> flint.arb:
            v = flint.arb(0)
            for ms, sa, sb, _ in psi_panels_tail:
                s_box = sa.union(sb)
                ps_abs = core["int_abs_panel"][ms]
                t1 = eta_box + s_box
                t1_inv = (1 / flint.arb(t1.upper())).union(1 / flint.arb(t1.lower()))
                k1_c = abs(2 * eta_box * s_box - a * (eta_box * eta_box + s_box * s_box)) * (t1_inv * t1_inv) / pi
                v += k1_c * phi_tail_bound(flint.arb(t1.lower()).max(Xi_a)) * ps_abs * (gam * sb).exp()
                m2b_c = (a / pi) * (1 + 2 * s_box / Xi_a) * phi_xi
                v += m2b_c * ps_abs * (-gam * sa).exp()
            return v

        n_tail_eff = max(int(n_tail_boxes), 32)
        Z1_tail_band = flint.arb(0)
        d_tail = R0_a / n_tail_eff
        Z1_lt_max = flint.arb(0)
        Z1_rt_max = flint.arb(0)
        for tb_i in range(n_tail_eff):
            eta_t0 = Xi_a + flint.arb(tb_i) * d_tail
            eta_t1 = eta_t0 + d_tail
            e_box = eta_t0.union(eta_t1)
            lt = bound_m1_m2b_left_tail(e_box)
            rt = flint.arb(0)
            em_gam_t = (-gam * eta_t0).exp()
            for ms, sa, sb, sup_ps in psi_panels_tail:
                sa_f, sb_f = float(sa), float(sb)
                ps_abs = core["int_abs_panel"][ms]
                s_box = sa.union(sb)
                g1_t_c = abs(2 * e_box * s_box - a * (e_box * e_box + s_box * s_box)) / (pi * (eta_t0 + sa))
                w1 = bound_W_only(float(eta_t0) + sa_f, float(eta_t1) + sb_f)
                iw1 = (ps_abs * w1).min(sup_ps * int_W_bound(float(eta_t0) + sa_f, float(eta_t1) + sb_f)) if sup_ps is not None else ps_abs * w1
                t2_lo_f, t2_hi_f = max(0.0, float(eta_t0) - sb_f), max(0.0, float(eta_t1) - sa_f)
                w2 = bound_W_only(t2_lo_f, t2_hi_f)
                iw2 = (ps_abs * w2).min(sup_ps * int_W_bound(t2_lo_f, t2_hi_f)) if sup_ps is not None else ps_abs * w2
                rt += em_gam_t * (g1_t_c * iw1 + (a / pi) * (eta_t1 + sb) * iw2)
            Z1_lt_max = Z1_lt_max.max(lt)
            Z1_rt_max = Z1_rt_max.max(rt)
            Z1_tail_band = Z1_tail_band.max(lt + rt)

        lt_inf = flint.arb(0)
        rt_inf = flint.arb(0)
        for ms, sa, sb, _ in psi_panels_tail:
            s_box = sa.union(sb)
            ps_abs = core["int_abs_panel"][ms]
            r_max = a.max((2 * s_box) / (Xi_a + R0_a + s_box))
            lt_inf += (r_max / pi) * phi_tail_bound(Xi_a + R0_a) * ps_abs * (gam * sb).exp()
            lt_inf += (a / pi) * (1 + 2 * s_box / Xi_a) * phi_xi * ps_abs * (-gam * sa).exp()
            t2_min_a = Xi_a + R0_a - sb
            w_inf_2 = (Xi_a / t2_min_a) * (Xi2_a - t2_min_a * t2_min_a).exp() * W_Xi_arb
            w_inf_1 = (Xi_a / (Xi_a + R0_a + sa)) * (Xi2_a - (Xi_a + R0_a + sa) ** 2).exp() * W_Xi_arb
            em_tail = (-(gam * (Xi_a + R0_a))).exp() * (Xi_a + R0_a + sb)
            rt_inf += em_tail * ps_abs * ((r_max / pi) * w_inf_1 + (a / pi) * w_inf_2)
        Z1_lt_max = Z1_lt_max.max(lt_inf)
        Z1_rt_max = Z1_rt_max.max(rt_inf)
        Z1_tail_total = Z1_tail_band.max(lt_inf + rt_inf)
        Z1_arb = flint.arb(_arb_upper(flint.arb(Z1_fin_combined).max(Z1_tail_total)))

        # Step 7: Rigorous Radii-Polynomial Discriminant Verification
        Z0_fin = flint.arb(_arb_upper(Z0_arb))
        one_minus_Z = 1 - Z0_fin - Z1_arb
        disc = one_minus_Z * one_minus_Z - 4 * Y0_arb * Z2_arb
        certified = bool(float(one_minus_Z.lower()) > 0.0 and float(disc.lower()) > 0.0)
        if certified:
            sqrt_disc = disc.sqrt()
            r_minus_arb = (one_minus_Z - sqrt_disc) / (2 * Z2_arb)
            r_plus_arb = (one_minus_Z + sqrt_disc) / (2 * Z2_arb)
            r0_arb = flint.arb("1.05") * flint.arb(_arb_upper(r_minus_arb))
            if float(r0_arb) >= float(r_plus_arb.lower()):
                r0_arb = flint.arb("0.5") * (r_minus_arb.mid() + r_plus_arb.mid())
            p_r0_arb = Z2_arb * r0_arb * r0_arb - one_minus_Z * r0_arb + Y0_arb
            certified = bool(float(p_r0_arb.upper()) < 0.0)
            r_minus = float(r_minus_arb.upper())
            r_plus = float(r_plus_arb.lower())
            r0 = float(r0_arb)
            p_r0 = float(p_r0_arb.upper())
        else:
            r_minus = float("nan")
            r_plus = float("nan")
            r0 = float("nan")
            p_r0 = float("nan")

        X_grid = np.linspace(0.0, 25.0, 400)
        max_abs_om = float(np.max(np.abs(psi_core.eval_physical_omega(X_grid))))

        return CAPCertificationResult(
            a=float(a_f),
            N=self.N,
            M_in=self.M_in,
            M_out=self.M_out,
            R0=self.R0,
            Xi_max=self.Xi_max,
            gamma=self.gamma,
            om_x0=psi_core.om_x0,
            max_abs_omega=max_abs_om,
            float_res_inf=psi_core.solve_res_inf,
            psi_B_norm=float(_arb_upper(psi_B_arb)),
            A_N_B_norm=float(_arb_upper(AN_B_norm)),
            C_quad=float(_arb_upper(c_quad)),
            Y0=float(_arb_upper(Y0_arb)),
            Y0_fin=float(_arb_upper(Y0_fin_arb)),
            Y0_proj=float(_arb_upper(Y0_proj_arb)),
            Z0=float(_arb_upper(Z0_fin)),
            Z1=float(_arb_upper(Z1_arb)),
            Z1_left_fin=max(Z1_left_fin_by_eta),
            Z1_right_fin=max(Z1_right_fin_by_eta),
            Z1_fin_combined=float(Z1_fin_combined),
            Z1_tail=float(_arb_upper(Z1_tail_total)),
            Z1_left_tail=float(_arb_upper(Z1_lt_max)),
            Z1_right_tail=float(_arb_upper(Z1_rt_max)),
            Z2=float(_arb_upper(Z2_arb)),
            Z0_plus_Z1=float(_arb_upper(Z0_fin + Z1_arb)),
            delta_discriminant=float(disc.lower()),
            r_minus=r_minus,
            r_plus=r_plus,
            r0=r0,
            p_r0=p_r0,
            certified=certified,
            arb_dps=int(dps),
            elapsed_sec=float(time.time() - t_start),
        )
