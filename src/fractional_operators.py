"""Fractional Laplacian operators in 5D Hankel-Fourier, 1D rational, and 2D polar Balakrishnan."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np
from scipy import linalg, special

from .spectral_maps import (
    PolarAngularOps,
    PolarRadialOps,
    _barycentric_cheb_matrices,
    _kte_sinh_phi_and_metrics,
    assert_core_dtype,
    assert_float64,
    build_polar_radial_ops,
    cheb_diff_matrix,
)

import math

from .continuation_fgmres import (
    STRICT_RESIDUAL_TOL,
    NewtonResult,
    complex_step_jacobian,
    damped_newton_solve,
    validate_tol,
)
from .spectral_maps import (
    MapType,
    RationalHilbertBasis,
    assert_core_dtype,
    assert_float64,
    build_folded_cheb_ops,
)


class FractionalLaplacian5D:
    """
    64-bit / 128-bit spectral fractional 5D Laplacian (-Delta_5)^alpha for alpha in (0, 1]
    on 3D axisymmetric functions (even in R, odd or even in Z) via separable
    Kronecker-sum diagonalization:
        -Delta_5 = A_r (x) I_z + I_r (x) A_z,
        A_r = -(D_RR_even + (3/R) D_R_even),  A_z = -D_ZZ_{odd|even}.

    All matrix-vector products are exact in float64 and complex128 (supporting
    complex-step Jacobians without modification).
    """

    def __init__(
        self,
        N_r: int,
        N_z: int,
        L_r: float,
        L_z: float,
        z_parity: Literal["odd", "even"] = "odd",
        map_type: MapType = "rational",
    ) -> None:
        if z_parity not in ("odd", "even"):
            raise ValueError(f"z_parity must be 'odd' or 'even', got {z_parity}.")
        self.N_r = int(N_r)
        self.N_z = int(N_z)
        self.L_r = float(L_r)
        self.L_z = float(L_z)
        self.z_parity = z_parity
        self.map_type = map_type

        self.ops_r = build_folded_cheb_ops(self.N_r, self.L_r, map_type=map_type)
        self.ops_z = build_folded_cheb_ops(self.N_z, self.L_z, map_type=map_type)
        self.R = self.ops_r.y
        self.Z = self.ops_z.y
        self.RR, self.ZZ = np.meshgrid(self.R, self.Z, indexing="ij")
        self.shape = self.RR.shape

        self.A_r = -(self.ops_r.D2_even + (3.0 / self.R[:, None]) * self.ops_r.D1_even)
        self.A_z = -self.ops_z.D2_odd if z_parity == "odd" else -self.ops_z.D2_even

        er, Vr = linalg.eig(self.A_r)
        ez, Vz = linalg.eig(self.A_z)
        if np.max(np.abs(er.imag)) > 1e-10 or np.max(np.abs(ez.imag)) > 1e-10:
            raise RuntimeError(
                f"Expected real spectrum for 5D separable operators, got max Im=({np.max(np.abs(er.imag)):.2e}, {np.max(np.abs(ez.imag)):.2e})."
            )

        self.eigvals_r = er.real.astype(np.float64)
        self.eigvals_z = ez.real.astype(np.float64)
        self.Vr = Vr.real.astype(np.float64)
        self.Vz = Vz.real.astype(np.float64)
        self.Vr_inv = linalg.inv(self.Vr)
        self.Vz_inv = linalg.inv(self.Vz)

        self.Lambda_2d = self.eigvals_r[:, None] + self.eigvals_z[None, :]
        if float(np.min(self.Lambda_2d)) <= 0.0:
            raise RuntimeError(
                f"Non-positive 2D eigenvalue encountered: min(Lambda_2d)={float(np.min(self.Lambda_2d)):.3e}."
            )

    @staticmethod
    def _validate_alpha(alpha: float | complex) -> float | complex:
        if isinstance(alpha, (complex, np.complexfloating)) or np.iscomplexobj(alpha):
            alpha_c = complex(alpha)
            if not (np.isfinite(alpha_c.real) and np.isfinite(alpha_c.imag)):
                raise ValueError(f"Fractional exponent alpha must be finite, got {alpha_c}.")
            if alpha_c.real <= 0.0 or alpha_c.real > 1.0:
                raise ValueError(f"Real part of alpha must satisfy 0 < Re(alpha) <= 1, got {alpha_c}.")
            return alpha_c
        alpha_f = float(alpha)
        if not np.isfinite(alpha_f) or alpha_f <= 0.0 or alpha_f > 1.0:
            raise ValueError(f"Fractional exponent alpha must satisfy 0 < alpha <= 1, got {alpha_f}.")
        return alpha_f

    def _transform_and_scale(self, field: np.ndarray, symbol_2d: np.ndarray) -> np.ndarray:
        field = assert_core_dtype(field, "field")
        if field.shape != self.shape:
            raise ValueError(f"Expected field shape {self.shape}, got {field.shape}.")
        if np.iscomplexobj(field):
            re = self._transform_and_scale(field.real.astype(np.float64), symbol_2d)
            im = self._transform_and_scale(field.imag.astype(np.float64), symbol_2d)
            return re + 1j * im
        coeffs = self.Vr_inv @ field @ self.Vz_inv.T
        return self.Vr @ (symbol_2d * coeffs) @ self.Vz.T

    def apply(self, field: np.ndarray, alpha: float | complex) -> np.ndarray:
        """Compute (-Delta_5)^alpha field for alpha in (0, 1] (supports complex alpha)."""
        alpha_v = self._validate_alpha(alpha)
        if not isinstance(alpha_v, complex) and alpha_v == 1.0:
            field = assert_core_dtype(field, "field")
            return self.A_r @ field + field @ self.A_z.T
        if isinstance(alpha_v, complex):
            symbol = np.exp(alpha_v * np.log(self.Lambda_2d))
        else:
            symbol = self.Lambda_2d**alpha_v
        return self._transform_and_scale(field, symbol)

    def apply_inverse(self, field: np.ndarray, alpha: float = 1.0) -> np.ndarray:
        """Compute (-Delta_5)^{-alpha} field for alpha in (0, 1]."""
        alpha_f = self._validate_alpha(alpha)
        return self._transform_and_scale(field, self.Lambda_2d ** (-alpha_f))

    def apply_resolvent(
        self,
        field: np.ndarray,
        shift: float,
        nu: float,
        alpha: float = 1.0,
    ) -> np.ndarray:
        """Apply exact resolvent (shift * I + nu * (-Delta_5)^alpha)^{-1} field."""
        alpha_f = self._validate_alpha(alpha)
        denom = float(shift) + float(nu) * (self.Lambda_2d**alpha_f)
        if np.any(np.abs(denom) <= 1e-15):
            raise ZeroDivisionError("Near-singular fractional resolvent denominator.")
        return self._transform_and_scale(field, 1.0 / denom)

    def spectral_diagnostics(self) -> dict[str, float]:
        """Return eigenvalue bounds and eigenvector conditioning diagnostics."""
        return {
            "lambda_r_min": float(np.min(self.eigvals_r)),
            "lambda_r_max": float(np.max(self.eigvals_r)),
            "lambda_z_min": float(np.min(self.eigvals_z)),
            "lambda_z_max": float(np.max(self.eigvals_z)),
            "lambda_2d_min": float(np.min(self.Lambda_2d)),
            "lambda_2d_max": float(np.max(self.Lambda_2d)),
            "cond_Vr": float(np.linalg.cond(self.Vr)),
            "cond_Vz": float(np.linalg.cond(self.Vz)),
        }


def _composite_gauss_legendre(a: float, b: float, n_panels: int, n_pts: int) -> tuple[np.ndarray, np.ndarray]:
    edges = np.linspace(float(a), float(b), int(n_panels) + 1, dtype=np.float64)
    t, w = np.polynomial.legendre.leggauss(int(n_pts))
    xs: list[np.ndarray] = []
    ws: list[np.ndarray] = []
    for p in range(int(n_panels)):
        c0 = 0.5 * (edges[p] + edges[p + 1])
        c1 = 0.5 * (edges[p + 1] - edges[p])
        xs.append(c0 + c1 * t)
        ws.append(c1 * w)
    return np.concatenate(xs), np.concatenate(ws)


class HankelFourier5DReference:
    """
    Independent continuous 5D Hankel-Fourier reference solver for (-Delta_5)^alpha
    using radial order-1 Bessel J_1 transform + axial sine/cosine Fourier transform
    on composite Gauss-Legendre quadrature panels (completely independent of Chebyshev):
      Forward: Fhat(rho, k) = int_0^inf int_0^inf f(r, z) J_1(rho r) r^2 trig(k z) dr dz
      Inverse: (-Delta_5)^alpha f(R, Z) = (2 / (pi R)) *
                 int_0^inf int_0^inf (rho^2 + k^2)^alpha Fhat(rho, k) J_1(R rho) rho trig(Z k) drho dk
    """

    def __init__(
        self,
        z_parity: Literal["odd", "even"] = "odd",
        r_max: float = 10.0,
        z_max: float = 10.0,
        k_max: float = 18.0,
        n_phys_panels: int = 12,
        n_freq_panels: int = 40,
        n_gl_pts: int = 16,
    ) -> None:
        if z_parity not in ("odd", "even"):
            raise ValueError(f"z_parity must be 'odd' or 'even', got {z_parity}.")
        self.z_parity = z_parity
        self._trig = np.sin if z_parity == "odd" else np.cos

        self.r_q, self.wr_q = _composite_gauss_legendre(0.0, r_max, n_phys_panels, n_gl_pts)
        self.z_q, self.wz_q = _composite_gauss_legendre(0.0, z_max, n_phys_panels, n_gl_pts)
        self.rho_q, self.wrho_q = _composite_gauss_legendre(0.0, k_max, n_freq_panels, n_gl_pts)
        self.k_q, self.wk_q = _composite_gauss_legendre(0.0, k_max, n_freq_panels, n_gl_pts)

        self.RR_q, self.ZZ_q = np.meshgrid(self.r_q, self.z_q, indexing="ij")
        self.RHO_q, self.KK_q = np.meshgrid(self.rho_q, self.k_q, indexing="ij")

        self.H_fwd = special.j1(np.outer(self.rho_q, self.r_q)) * ((self.r_q**2) * self.wr_q)[None, :]
        self.T_fwd = self._trig(np.outer(self.k_q, self.z_q)) * self.wz_q[None, :]

    def transform_forward(self, f_fn: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> np.ndarray:
        """Compute continuous 5D Hankel-Fourier transform Fhat(rho, k) via quadrature."""
        F_q = assert_float64(np.asarray(f_fn(self.RR_q, self.ZZ_q)), "F_q")
        return self.H_fwd @ F_q @ self.T_fwd.T

    def invert_with_symbol(
        self,
        Fhat: np.ndarray,
        R_eval: np.ndarray,
        Z_eval: np.ndarray,
        alpha: float,
    ) -> np.ndarray:
        """Evaluate inverse 5D Hankel-Fourier transform of (rho^2 + k^2)^alpha * Fhat at (R_eval, Z_eval)."""
        R_eval = assert_float64(R_eval, "R_eval")
        Z_eval = assert_float64(Z_eval, "Z_eval")
        alpha_f = float(alpha)
        symbol = (self.RHO_q**2 + self.KK_q**2) ** alpha_f
        H_inv = (special.j1(np.outer(R_eval, self.rho_q)) / R_eval[:, None]) * (self.rho_q * self.wrho_q)[None, :]
        T_inv = (2.0 / np.pi) * self._trig(np.outer(Z_eval, self.k_q)) * self.wk_q[None, :]
        return H_inv @ (symbol * Fhat) @ T_inv.T

    def apply_fractional(
        self,
        f_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
        R_eval: np.ndarray,
        Z_eval: np.ndarray,
        alpha: float,
    ) -> np.ndarray:
        """Apply (-Delta_5)^alpha to callable f_fn(r, z) independently via 5D Hankel-Fourier."""
        Fhat = self.transform_forward(f_fn)
        return self.invert_with_symbol(Fhat, R_eval, Z_eval, alpha=alpha)

    @staticmethod
    def gaussian_odd_hat(RHO: np.ndarray, KK: np.ndarray) -> np.ndarray:
        """Exact analytical 5D Hankel-Fourier transform of f(r, z) = z * exp(-(r^2 + z^2))."""
        return (0.25 * RHO * np.exp(-0.25 * (RHO**2))) * (0.25 * np.sqrt(np.pi) * KK * np.exp(-0.25 * (KK**2)))

    @staticmethod
    def gaussian_even_hat(RHO: np.ndarray, KK: np.ndarray) -> np.ndarray:
        """Exact analytical 5D Hankel-Fourier transform of f(r, z) = exp(-(r^2 + z^2))."""
        return (0.25 * RHO * np.exp(-0.25 * (RHO**2))) * (0.5 * np.sqrt(np.pi) * np.exp(-0.25 * (KK**2)))

    @staticmethod
    def invert_polar_from_hat(
        fhat_polar_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
        R_eval: np.ndarray,
        Z_eval: np.ndarray,
        alpha: float,
        *,
        z_parity: Literal["odd", "even"] = "odd",
        K_max: float = 45.0,
        n_kap_panels: int = 42,
        n_th_panels: int = 16,
        n_gl: int = 16,
    ) -> np.ndarray:
        """
        Invert a continuous 5D Hankel-Fourier transform Fhat(kappa, theta) in polar
        frequency coordinates (rho = kappa cos(theta), k = kappa sin(theta)) using
        kappa = s^2 on [0, 1] (resolving fractional kappa singularities at 0) and
        linear composite Gauss-Legendre panels on [1, K_max].
        """
        R_eval = assert_float64(R_eval, "R_eval")
        Z_eval = assert_float64(Z_eval, "Z_eval")
        trig = np.sin if z_parity == "odd" else np.cos

        s0, ws0 = _composite_gauss_legendre(0.0, 1.0, 4, n_gl)
        kap0 = s0**2
        dkap0 = 2.0 * s0 * ws0
        kap1, dkap1 = _composite_gauss_legendre(1.0, K_max, n_kap_panels, n_gl)
        kap_q = np.concatenate([kap0, kap1])
        dkap_q = np.concatenate([dkap0, dkap1])

        th_q, wth_q = _composite_gauss_legendre(0.0, 0.5 * np.pi, n_th_panels, n_gl)
        cos_t = np.cos(th_q)
        sin_t = np.sin(th_q)
        alpha_f = float(alpha)

        out = np.zeros((R_eval.size, Z_eval.size), dtype=np.float64)
        for m in range(th_q.size):
            fhat_m = np.asarray(fhat_polar_fn(kap_q, np.full_like(kap_q, th_q[m])), dtype=np.float64)
            w_rad = (2.0 / np.pi) * (kap_q ** (2.0 * alpha_f + 2.0)) * cos_t[m] * fhat_m * dkap_q
            J_mat = special.j1(np.outer(R_eval, kap_q * cos_t[m])) / R_eval[:, None]
            T_mat = trig(np.outer(Z_eval, kap_q * sin_t[m]))
            out += wth_q[m] * ((J_mat * w_rad[None, :]) @ T_mat.T)
        return out

    @staticmethod
    def apply_fractional_algebraic_tail(
        R_eval: np.ndarray,
        Z_eval: np.ndarray,
        alpha: float,
        *,
        K_max: float = 45.0,
        n_kap_panels: int = 42,
        n_th_panels: int = 16,
        n_gl: int = 16,
    ) -> np.ndarray:
        """
        Exact independent 5D Hankel-Fourier evaluation of (-Delta_5)^alpha f_alg(R, Z)
        for f_alg(R, Z) = Z / (1 + R^2 + Z^2)^2, whose 5D transform in polar frequency
        coordinates is Fhat(kappa, theta) = (pi/4) * cos(theta)*sin(theta)*(1+kappa)*exp(-kappa)/kappa.
        """
        def _fhat_alg(kap: np.ndarray, th: np.ndarray) -> np.ndarray:
            return (0.25 * np.pi) * np.cos(th) * np.sin(th) * (1.0 + kap) * np.exp(-kap) / kap

        return HankelFourier5DReference.invert_polar_from_hat(
            _fhat_alg,
            R_eval,
            Z_eval,
            alpha=alpha,
            z_parity="odd",
            K_max=K_max,
            n_kap_panels=n_kap_panels,
            n_th_panels=n_th_panels,
            n_gl=n_gl,
        )


class FractionalLaplacian1DRational:
    """
    64-bit / 128-bit spectral 1D fractional Laplacian (-d_{xx})^alpha for alpha > 0
    on odd functions f: R -> R expanded in the DST-I rational Hilbert basis
        phi_j = j pi / (2(N+1)),  x_j = L cot(phi_j),  basis sin(2 k phi).

    Supports both np.float64 and np.complex128 state vectors and complex exponents alpha
    (for exact complex-step Jacobians in both c and alpha / gamma).
    """

    def __init__(self, N: int = 64, L: float = 4.0, grid: str = "dst1") -> None:
        self.basis = RationalHilbertBasis(N=N, L=L, grid=grid)
        self.N = self.basis.N
        self.L = self.basis.L
        self.X = self.basis.X

        phi = self.basis.phi
        k = self.basis.k
        sin_p = np.sin(phi)[:, None]
        cos_p = np.cos(phi)[:, None]
        two_k_phi = np.outer(phi, 2.0 * k)

        # Exact analytical second derivative d^2/dx^2 [sin(2 k phi)] with phi = arccot(x / L):
        self.Dxx_mat = (
            (2.0 * k[None, :] * (sin_p**3) / (self.L * self.L))
            * (2.0 * cos_p * np.cos(two_k_phi) - 2.0 * k[None, :] * sin_p * np.sin(two_k_phi))
        ).astype(np.float64)

        self.A_c = (-(self.basis.S_inv @ self.Dxx_mat)).astype(np.float64)
        evals, V = linalg.eig(self.A_c)
        self.max_eig_imag = float(np.max(np.abs(evals.imag)))
        if self.max_eig_imag > 1e-10:
            raise RuntimeError(f"Expected real spectrum for 1D (-d_xx), got max Im={self.max_eig_imag:.3e}.")
        self.min_eig_real = float(np.min(evals.real))
        if self.min_eig_real <= 0.0:
            raise RuntimeError(f"Expected positive spectrum for 1D (-d_xx), got min Re={self.min_eig_real:.3e}.")

        self.lam = evals.real.astype(np.float64)
        self.V = V.real.astype(np.float64)
        self.V_inv = linalg.inv(self.V).astype(np.float64)
        self.SV = (self.basis.S @ self.V).astype(np.float64)
        self.cond_V = float(np.linalg.cond(self.V))
        self.log_lam = np.log(self.lam).astype(np.float64)

    @staticmethod
    def _validate_alpha(alpha: float | complex) -> float | complex:
        if isinstance(alpha, (complex, np.complexfloating)) or np.iscomplexobj(alpha):
            al_c = complex(alpha)
            if not (np.isfinite(al_c.real) and np.isfinite(al_c.imag)):
                raise ValueError(f"Fractional exponent alpha must be finite, got {al_c}.")
            if al_c.real <= 0.0:
                raise ValueError(f"Expected Re(alpha) > 0, got {al_c}.")
            return al_c
        al_f = float(alpha)
        if not np.isfinite(al_f) or al_f <= 0.0:
            raise ValueError(f"Expected alpha > 0, got {al_f}.")
        return al_f

    def spectral_symbol(self, alpha: float | complex) -> np.ndarray:
        """Compute diagonal eigenvalues lambda^alpha (real or complex128)."""
        al_v = self._validate_alpha(alpha)
        if isinstance(al_v, complex):
            return np.exp(al_v * self.log_lam).astype(np.complex128)
        if al_v == 1.0:
            return self.lam
        return (self.lam**al_v).astype(np.float64)

    def apply_coeffs(self, c: np.ndarray, alpha: float | complex) -> np.ndarray:
        """Evaluate (-d_xx)^alpha (S c) on physical collocation nodes basis.X."""
        c = assert_core_dtype(c, "c")
        if c.shape != (self.N,):
            raise ValueError(f"Expected coefficient shape ({self.N},), got {c.shape}.")
        al_v = self._validate_alpha(alpha)
        if not isinstance(al_v, complex) and al_v == 1.0:
            return (-(self.Dxx_mat @ c)).astype(c.dtype)
        pw = self.spectral_symbol(al_v)
        modal = pw * (self.V_inv @ c)
        return (self.SV @ modal).astype(np.result_type(c.dtype, pw.dtype))

    def apply_physical(self, f: np.ndarray, alpha: float | complex) -> np.ndarray:
        """Evaluate (-d_xx)^alpha f on physical collocation nodes basis.X."""
        f = assert_core_dtype(f, "f")
        return self.apply_coeffs(self.basis.coeffs_from_physical(f), alpha)

    def coeff_matrix(self, alpha: float) -> np.ndarray:
        """Build exact N x N spectral coefficient matrix A_c^alpha = V diag(lam^alpha) V^{-1}."""
        pw = self.spectral_symbol(float(alpha))
        return ((self.V * pw[None, :]) @ self.V_inv).astype(np.float64)


class FourierSine1DReference:
    """
    Independent closed-form and composite Gauss-Legendre Fourier-sine reference
    for 1D fractional Laplacian (-d_xx)^alpha on odd functions f: R -> R.
    """

    @staticmethod
    def apply_cauchy_odd(x: np.ndarray, alpha: float) -> np.ndarray:
        """Exact (-d_xx)^alpha (2x / (1 + x^2)) = 2 Gamma(2a+1) sin((2a+1) arctan x) / (1+x^2)^(a+1/2)."""
        x = assert_float64(x, "x")
        al = float(alpha)
        fac = 2.0 * float(special.gamma(2.0 * al + 1.0))
        return (fac * np.sin((2.0 * al + 1.0) * np.arctan(x)) / ((1.0 + x * x) ** (al + 0.5))).astype(np.float64)

    @staticmethod
    def apply_gaussian_odd(x: np.ndarray, alpha: float) -> np.ndarray:
        """Exact (-d_xx)^alpha (x exp(-x^2)) via confluent hypergeometric function 1F1."""
        x = assert_float64(x, "x")
        al = float(alpha)
        coeff = (2.0 ** (2.0 * al + 1.0)) / np.sqrt(np.pi) * float(special.gamma(al + 1.5))
        return (coeff * x * special.hyp1f1(al + 1.5, 1.5, -(x * x))).astype(np.float64)

    @staticmethod
    def apply_zero_moment_gaussian_odd(x: np.ndarray, alpha: float) -> np.ndarray:
        """
        Exact (-d_xx)^alpha f_2(x) for f_2(x) = (-d_xx)(x exp(-x^2)) = (6x - 4x^3) exp(-x^2).
        Because int x f_2(x) dx = 0, (-d_xx)^alpha f_2(x) decays faster than x^{-(2 alpha + 4)}.
        """
        x = assert_float64(x, "x")
        al = float(alpha)
        coeff = (2.0 ** (2.0 * (al + 1.0) + 1.0)) / np.sqrt(np.pi) * float(special.gamma(al + 2.5))
        return (coeff * x * special.hyp1f1(al + 2.5, 1.5, -(x * x))).astype(np.float64)

    @staticmethod
    def invert_fourier_sine(
        fhat_s_fn: Callable[[np.ndarray], np.ndarray],
        x_eval: np.ndarray,
        alpha: float,
        *,
        K_max: float = 18.0,
        n_panels: int = 80,
        n_gl: int = 16,
    ) -> np.ndarray:
        """
        Evaluate (2/pi) int_0^{K_max} k^{2 alpha} fhat_s(k) sin(k x) dk via composite
        Gauss-Legendre quadrature (recommended on core |x| <= 10 to avoid large-x aliasing).
        """
        x_eval = assert_float64(x_eval, "x_eval")
        al = float(alpha)
        k_q, wk_q = _composite_gauss_legendre(0.0, float(K_max), int(n_panels), int(n_gl))
        fhat_k = np.asarray(fhat_s_fn(k_q), dtype=np.float64)
        integrand_w = (2.0 / np.pi) * (k_q ** (2.0 * al)) * fhat_k * wk_q
        return (np.sin(np.outer(x_eval, k_q)) @ integrand_w).astype(np.float64)


class HypodissipativeGCLMSolver:
    """
    64-bit / 128-bit solver and stability analyzer for 1D hypodissipative gCLM
    with unforced self-similar blowup ansatz:
        Omega + gamma X Omega_X + a U Omega_X - U_X Omega + nu (-d_XX)^alpha Omega = 0,
        gamma = 1 / (2 alpha).

    Exploits the exact scaling equivalence between physical (nu = 1, free Omega'(0))
    and normalized gauge (Omega'(0) = -2, nu_hat > 0):
        Omega_phys(X) = Omega_norm(nu_hat^{gamma} X),   Omega_phys'(0) = -2 * nu_hat^{gamma}.
    """

    def __init__(self, N: int = 64, L: float = 4.0, grid: str = "dst1") -> None:
        self.frac = FractionalLaplacian1DRational(N=N, L=L, grid=grid)
        self.basis = self.frac.basis
        self.N = self.basis.N
        self.L = self.basis.L
        self.X = self.basis.X

    def residual_physical(
        self,
        c: np.ndarray,
        a: float | complex,
        alpha: float | complex,
        nu: float | complex = 1.0,
    ) -> np.ndarray:
        """Square N x N physical-gauge residual with fixed nu and gamma = 1/(2 alpha)."""
        c = assert_core_dtype(c, "c")
        gamma = 0.5 / alpha
        Om = self.basis.S @ c
        Om_X = self.basis.Dx_mat @ c
        U_X = self.basis.H_mat @ c
        U = self.basis.U_mat @ c
        diss = nu * self.frac.apply_coeffs(c, alpha)
        return Om + gamma * self.X * Om_X + a * U * Om_X - U_X * Om + diss

    def residual_normalized(
        self,
        Y: np.ndarray,
        a: float | complex,
        nu_hat: float | complex,
        slope_target: float = -2.0,
    ) -> np.ndarray:
        """
        Normalized-gauge residual [F_PDE, Omega_X(0) - slope_target] for Y = [c, gamma],
        where alpha = 1 / (2 gamma).
        """
        Y = assert_core_dtype(Y, "Y")
        c = Y[: self.N]
        gamma = Y[self.N]
        alpha = 0.5 / gamma
        Om = self.basis.S @ c
        Om_X = self.basis.Dx_mat @ c
        U_X = self.basis.H_mat @ c
        U = self.basis.U_mat @ c
        diss = nu_hat * self.frac.apply_coeffs(c, alpha)
        pde = Om + gamma * self.X * Om_X + a * U * Om_X - U_X * Om + diss
        phase = np.dot(self.basis.d0, c) - slope_target
        return np.concatenate([pde, [phase]])

    def residual_fixed_alpha(
        self,
        Z: np.ndarray,
        a: float | complex,
        alpha: float,
        slope_target: float = -2.0,
    ) -> np.ndarray:
        """Fixed-alpha normalized residual [F_PDE, Omega_X(0) - slope_target] for Z = [c, nu_hat]."""
        Z = assert_core_dtype(Z, "Z")
        c = Z[: self.N]
        nu_hat = Z[self.N]
        return self.residual_normalized(
            np.concatenate([c, np.array([0.5 / float(alpha)], dtype=Z.dtype)]),
            a=a,
            nu_hat=nu_hat,
            slope_target=slope_target,
        )

    def rescale_normalized_to_physical(
        self,
        Y_norm: np.ndarray,
        nu_hat: float,
        a: float,
        *,
        tol: float = 1e-13,
        max_iter: int = 25,
    ) -> NewtonResult:
        """
        Rescale a converged normalized-gauge state (c_norm, gamma) at nu_hat > 0
        onto exact physical nu = 1 coordinates via Omega_phys(X) = Omega_norm(nu_hat^gamma X)
        and polish directly with residual_physical(nu = 1.0) to ||F||_inf < 1e-12.
        """
        tol = validate_tol(tol)
        Y_norm = assert_float64(Y_norm, "Y_norm")
        nu_f = float(nu_hat)
        if nu_f <= 0.0:
            raise ValueError(f"Expected positive nu_hat to rescale to physical nu=1, got {nu_f}.")
        c_norm = Y_norm[: self.N]
        gamma = float(Y_norm[self.N])
        alpha = 0.5 / gamma
        scale = nu_f**gamma
        phi_scaled = np.arctan2(self.L, scale * self.X)
        om_seed = self.basis.eval_at_phi(c_norm, phi_scaled)["Omega"]
        c_seed = self.basis.coeffs_from_physical(om_seed)
        return damped_newton_solve(
            lambda c: self.residual_physical(c, a=a, alpha=alpha, nu=1.0),
            c_seed,
            tol=tol,
            max_iter=max_iter,
        )

    def stability_spectrum(
        self,
        c: np.ndarray,
        a: float,
        alpha: float,
        *,
        nu: float = 1.0,
        tail_threshold: float = 0.05,
    ) -> dict[str, Any]:
        """
        Compute full linearized spectrum of L = -(S_inv @ J_pde) for fixed (a, alpha, nu)
        and classify resolved physical modes by coefficient tail ratio < tail_threshold.
        Separately tracks lambda_1 (exact time-shift v_time = Om + gamma X Om_X -> +1)
        and physical_morse_index (non-time-shift unstable resolved modes).
        """
        c = assert_float64(c, "c")
        gamma = 0.5 / float(alpha)
        J_pde = complex_step_jacobian(
            lambda cc: self.residual_physical(cc, a=a, alpha=alpha, nu=nu),
            c,
        )
        L_op = -(self.basis.S_inv @ J_pde)
        vals, vecs = linalg.eig(L_op)
        order = np.argsort(-vals.real)
        vals = vals[order]
        vecs = vecs[:, order]

        Om = self.basis.S @ c
        Om_X = self.basis.Dx_mat @ c
        vt_c = self.basis.coeffs_from_physical(Om + gamma * self.X * Om_X)
        vt_norm = float(linalg.norm(vt_c))
        time_mode_rel_err = (
            float(linalg.norm(L_op @ vt_c - vt_c) / vt_norm) if vt_norm > 0.0 else float("inf")
        )
        vt_unit = vt_c / vt_norm if vt_norm > 0.0 else vt_c

        modes: list[dict[str, Any]] = []
        resolved: list[dict[str, Any]] = []
        for idx in range(self.N):
            v = vecs[:, idx]
            v_max = float(np.max(np.abs(v)))
            tail_ratio = float(np.max(np.abs(v[self.N - 4 : self.N])) / v_max) if v_max > 0.0 else 1.0
            v_norm = float(linalg.norm(v))
            overlap_time = float(np.abs(np.vdot(vt_unit, v)) / v_norm) if v_norm > 0.0 else 0.0
            is_time = bool(abs(vals[idx] - 1.0) < 0.05 and overlap_time > 0.5)
            entry = {
                "real": float(vals[idx].real),
                "imag": float(vals[idx].imag),
                "tail_ratio": tail_ratio,
                "resolved": bool(tail_ratio < tail_threshold),
                "overlap_time": overlap_time,
                "is_time_shift": is_time,
            }
            modes.append(entry)
            if entry["resolved"]:
                resolved.append(entry)

        resolved_unstable = [m for m in resolved if m["real"] > 1e-4]
        phys_modes = [m for m in resolved if not m["is_time_shift"]]
        phys_unstable = [m for m in phys_modes if m["real"] > 1e-4]
        time_modes = [m for m in resolved if m["is_time_shift"]]
        return {
            "time_mode_rel_err": time_mode_rel_err,
            "lambda_1_time": float(time_modes[0]["real"]) if time_modes else float(resolved[0]["real"]),
            "leading_non_time_real": float(phys_modes[0]["real"]) if phys_modes else None,
            "leading_non_time_imag": float(phys_modes[0]["imag"]) if phys_modes else None,
            "resolved_morse_index": int(len(resolved_unstable)),
            "physical_morse_index": int(len(phys_unstable)),
            "resolved_top_8": resolved[:8],
            "raw_top_6": modes[:6],
        }

    def verify_physical_pde_blowup(
        self,
        c_phys: np.ndarray,
        a: float,
        alpha: float,
        *,
        dt: float = 1e-4,
        n_steps: int = 200,
    ) -> dict[str, float]:
        """
        Independently evolve physical hypodissipative gCLM
            d_t omega + a u omega_x = u_x omega - (-d_xx)^alpha omega
        from omega(x, 0) = Omega*(x) up to t_end = n_steps * dt via 2-stage IMEX Crank-Nicolson,
        comparing omega_num(x, t_end) against exact self-similar profile:
            omega_ss(x, t_end) = (1 / (1 - t_end)) * Omega*(x / (1 - t_end)^gamma).
        """
        c_t = assert_float64(c_phys, "c_phys").copy()
        gamma = 0.5 / float(alpha)
        A_alpha = self.frac.coeff_matrix(float(alpha))
        I_N = np.eye(self.N, dtype=np.float64)
        lu_cn = linalg.lu_factor(I_N + 0.5 * float(dt) * A_alpha)
        M_rhs = I_N - 0.5 * float(dt) * A_alpha

        def _nl_c(cc: np.ndarray) -> np.ndarray:
            om = self.basis.S @ cc
            om_x = self.basis.Dx_mat @ cc
            u_x = self.basis.H_mat @ cc
            u = self.basis.U_mat @ cc
            return self.basis.S_inv @ (u_x * om - float(a) * u * om_x)

        for _ in range(int(n_steps)):
            n0 = _nl_c(c_t)
            c_pred = linalg.lu_solve(lu_cn, M_rhs @ c_t + float(dt) * n0)
            n1 = _nl_c(c_pred)
            c_t = linalg.lu_solve(lu_cn, M_rhs @ c_t + 0.5 * float(dt) * (n0 + n1))

        t_end = float(n_steps) * float(dt)
        om_num = self.basis.S @ c_t
        scale = (1.0 - t_end) ** (-gamma)
        phi_ss = np.arctan2(self.L, scale * self.X)
        om_ss = (1.0 / (1.0 - t_end)) * self.basis.eval_at_phi(c_phys, phi_ss)["Omega"]
        err_inf = float(np.max(np.abs(om_num - om_ss)))
        rel_err_inf = err_inf / max(float(np.max(np.abs(om_ss))), 1e-30)
        return {
            "t_end": t_end,
            "dt": float(dt),
            "n_steps": int(n_steps),
            "om_0_norm": float(np.max(np.abs(self.basis.S @ c_phys))),
            "om_t_norm_num": float(np.max(np.abs(om_num))),
            "om_t_norm_exact": float(np.max(np.abs(om_ss))),
            "blowup_match_err_inf": err_inf,
            "blowup_match_rel_inf": rel_err_inf,
        }

BoundaryWallType = Literal["neumann", "dirichlet"]
AngularXParity = Literal["odd", "even"]


@dataclass(frozen=True)
class PolarAngularEigenBasis:
    """
    Exact L^2-Galerkin SPD angular eigendecomposition of (-d^2/dphi^2) on phi in [0, pi/2]
    with symmetry and wall boundary conditions:
      - bc_wall='neumann',   x_parity='odd':  d_phi f(0)=0,   f(pi/2)=0      (mu_k = (2k+1)^2, N_phi modes)
      - bc_wall='neumann',   x_parity='even': d_phi f(0)=0,   d_phi f(pi/2)=0 (mu_k = (2k)^2, N_phi+1 modes)
      - bc_wall='dirichlet', x_parity='odd':  f(0)=0,         f(pi/2)=0      (mu_k = (2k)^2, N_phi-1 modes)
      - bc_wall='dirichlet', x_parity='even': f(0)=0,         d_phi f(pi/2)=0 (mu_k = (2k+1)^2, N_phi modes)
    """

    bc_wall: BoundaryWallType
    x_parity: AngularXParity
    N_phi: int
    n_field_cols: int
    n_modes: int
    eigenvalues: np.ndarray
    V_full: np.ndarray
    V_in_full: np.ndarray
    max_imag_eig: float
    eigenvector_cond: float
    mass_matrix: np.ndarray
    stiffness_matrix: np.ndarray


def build_polar_angular_eigenbasis(
    ang: PolarAngularOps,
    bc_wall: BoundaryWallType = "neumann",
    x_parity: AngularXParity = "odd",
) -> PolarAngularEigenBasis:
    """
    Build exact Gauss-Legendre L^2-Galerkin SPD eigenmodes of -d^2/dphi^2 on [0, pi/2].
    Guarantees strictly real positive eigenvalues, invertible full-rank wall projection,
    and spectral accuracy up to machine precision without wall nullspaces.
    """
    if bc_wall not in ("neumann", "dirichlet"):
        raise ValueError(f"Unknown bc_wall={bc_wall!r}; expected 'neumann' or 'dirichlet'.")
    if x_parity not in ("odd", "even"):
        raise ValueError(f"Unknown x_parity={x_parity!r}; expected 'odd' or 'even'.")

    N_phi = ang.N_phi
    q_pts = 2 * N_phi + 24
    x_q, w_q = np.polynomial.legendre.leggauss(q_pts)

    if ang.angular_map == "direct_kte_sinh":
        _, ds_dphi_q, _ = _kte_sinh_phi_and_metrics(x_q, ang.gamma, ang.kte_alpha)
        w_phi_q = (w_q * np.abs(1.0 / ds_dphi_q)).astype(np.float64)
        I_q_full, D1s_q_full, _ = _barycentric_cheb_matrices(ang.s_nodes, x_q)
        D1phi_q_full = ds_dphi_q[:, None] * D1s_q_full
        if x_parity == "odd":
            # Basis vanishing at phi = pi/2 (last node N_phi)
            I_base = I_q_full[:, :-1]
            D_base = D1phi_q_full[:, :-1]
        else:
            I_base = I_q_full
            D_base = D1phi_q_full
    else:
        # Folded CGL nodes on phi in [0, pi] <-> t = 1 - 2*phi/pi in [-1, 1].
        # Integrate over phi in [0, pi/2] <-> t in [0, 1].
        t_q = 0.5 * (x_q + 1.0)
        w_phi_q = (0.5 * (0.5 * np.pi) * w_q).astype(np.float64)
        I_q_f, D1t_q_f, _ = _barycentric_cheb_matrices(ang.t_full, t_q)
        D1phi_q_f = -(2.0 / np.pi) * D1t_q_f
        M_f = ang.M
        if x_parity == "odd":
            idx_om = np.arange(0, N_phi, dtype=int)
            mir_om = M_f - 1 - idx_om
            I_base = I_q_f[:, idx_om] - I_q_f[:, mir_om]
            D_base = D1phi_q_f[:, idx_om] - D1phi_q_f[:, mir_om]
        else:
            idx_h = np.arange(0, N_phi + 1, dtype=int)
            mir_h_int = M_f - 1 - idx_h[:-1]
            I_base = np.column_stack(
                [I_q_f[:, idx_h[:-1]] + I_q_f[:, mir_h_int], I_q_f[:, idx_h[-1]]]
            )
            D_base = np.column_stack(
                [D1phi_q_f[:, idx_h[:-1]] + D1phi_q_f[:, mir_h_int], D1phi_q_f[:, idx_h[-1]]]
            )

    if bc_wall == "neumann" and x_parity == "odd":
        # Unknowns cols 0..N_phi-1; Dirichlet at phi=pi/2, natural Neumann at phi=0 -> N_phi modes
        n_cols = N_phi
        Phi_q = I_base
        dPhi_q = D_base
        col_slice = slice(0, N_phi)
    elif bc_wall == "neumann" and x_parity == "even":
        # Unknowns cols 0..N_phi; natural Neumann at BOTH phi=0 and phi=pi/2 -> N_phi+1 modes (mu_0 = 0)
        n_cols = N_phi + 1
        Phi_q = I_base
        dPhi_q = D_base
        col_slice = slice(0, N_phi + 1)
    elif bc_wall == "dirichlet" and x_parity == "odd":
        # Unknowns cols 0..N_phi-1 with f(0)=0 and f(pi/2)=0 -> N_phi-1 interior modes
        n_cols = N_phi
        Phi_q = I_base[:, 1:]
        dPhi_q = D_base[:, 1:]
        col_slice = slice(1, N_phi)
    else:
        # bc_wall == 'dirichlet' and x_parity == 'even' (H field on cols 0..N_phi):
        # f(0)=0 at col 0, natural Neumann at phi=pi/2 -> N_phi active cols (1..N_phi)
        n_cols = N_phi + 1
        Phi_q = I_base[:, 1:]
        dPhi_q = D_base[:, 1:]
        col_slice = slice(1, N_phi + 1)

    M = ((Phi_q.T * w_phi_q[None, :]) @ Phi_q).astype(np.float64)
    S = ((dPhi_q.T * w_phi_q[None, :]) @ dPhi_q).astype(np.float64)
    M = 0.5 * (M + M.T)
    S = 0.5 * (S + S.T)

    evals, V_act = linalg.eigh(S, M)
    evals = np.asarray(evals, dtype=np.float64)
    V_act = np.asarray(V_act, dtype=np.float64)
    if bc_wall == "neumann" and x_parity == "even":
        if evals[0] < -1e-10 or np.any(evals[1:] <= 0.0):
            raise RuntimeError(
                f"Expected PSD neumann-even spectrum (mu_0=0, mu_k>0), got min={np.min(evals):.3e}."
            )
        evals[0] = 0.0
        # Enforce exact constant k=0 eigenvector & M-orthogonalize k>=1 to eliminate roundoff leakage
        ones = np.ones(V_act.shape[0], dtype=np.float64)
        V_act[:, 0] = ones / float(np.sqrt(float(ones @ M @ ones)))
        m_v0 = M @ V_act[:, 0]
        for k_idx in range(1, V_act.shape[1]):
            V_act[:, k_idx] -= float(m_v0 @ V_act[:, k_idx]) * V_act[:, 0]
            V_act[:, k_idx] /= float(np.sqrt(float(V_act[:, k_idx] @ M @ V_act[:, k_idx])))
    elif np.any(evals <= 0.0):
        raise RuntimeError(f"Expected strictly positive SPD eigenvalues, got min={np.min(evals):.3e}.")

    n_modes = int(evals.size)
    V_in_act = (V_act.T @ M).astype(np.float64)

    V_full = np.zeros((n_cols, n_modes), dtype=np.float64)
    V_full[col_slice, :] = V_act
    V_in_full = np.zeros((n_modes, n_cols), dtype=np.float64)
    V_in_full[:, col_slice] = V_in_act

    cond_v = float(np.linalg.cond(V_act))
    return PolarAngularEigenBasis(
        bc_wall=bc_wall,
        x_parity=x_parity,
        N_phi=N_phi,
        n_field_cols=n_cols,
        n_modes=n_modes,
        eigenvalues=evals,
        V_full=V_full,
        V_in_full=V_in_full,
        max_imag_eig=0.0,
        eigenvector_cond=cond_v,
        mass_matrix=M,
        stiffness_matrix=S,
    )


@dataclass(frozen=True)
class RadialBalakrishnanResolvents:
    """Alpha-independent batched row-equilibrated resolvent stack for one angular eigenvalue mu_k."""

    mu: float
    nr: int
    h_s: float
    s_min: float
    s_max: float
    s_grid: np.ndarray
    M_all: np.ndarray  # shape (M_s, nr, nr)


def build_radial_balakrishnan_resolvents(
    rad: PolarRadialOps,
    mu: float,
    *,
    h_s: float = 0.35,
    origin_neumann: bool = False,
) -> RadialBalakrishnanResolvents:
    """
    Construct alpha-independent batched row-equilibrated resolvent matrices
        M_j = (exp(s_j) * r^2 I + B_k)^{-1} B_k,    B_k = -L_pol + mu * I
    with zero 1/r^2 division and O(1)-conditioned linear solves across all r scales.
    When origin_neumann=True (for mu=0 X-even mode), enforces smooth origin Neumann BC f'(0)=0.
    """
    h_f = float(h_s)
    if h_f <= 0.0 or h_f > 0.6:
        raise ValueError(f"h_s must be in (0, 0.6], got {h_f}.")
    nr = rad.nr_int
    r2 = (rad.r**2).astype(np.float64)
    if origin_neumann:
        d_row = rad.D_rho[-1, rad.act0]
        P_neu0 = np.vstack([np.eye(nr, dtype=np.float64), -(d_row[:-1] / d_row[-1])[None, :]])
        Lpol_op = rad.Lpol_act0_to_int @ P_neu0
    else:
        Lpol_op = rad.Lpol_int
    B = (-Lpol_op + float(mu) * np.eye(nr, dtype=np.float64)).astype(np.float64)
    B_diag_abs = np.abs(np.diag(B))

    s_min = float(min(-40.0, -2.0 * np.log(max(float(rad.r[0]), 1.0)) - 38.0))
    s_max = float(max(40.0, -2.0 * np.log(max(float(rad.r[-1]), 1e-12)) + 38.0))
    n_steps = int(np.ceil((s_max - s_min) / h_f)) + 1
    s_grid = (s_min + h_f * np.arange(n_steps, dtype=np.float64)).astype(np.float64)

    es = np.exp(s_grid)  # (M_s,)
    d = es[:, None] * r2[None, :] + B_diag_abs[None, :]
    rhs = B[None, :, :] / d[:, :, None]
    A = rhs.copy()
    idx = np.arange(nr, dtype=int)
    A[:, idx, idx] += (es[:, None] * r2[None, :]) / d
    M_all = np.linalg.solve(A, rhs).astype(np.float64)

    return RadialBalakrishnanResolvents(
        mu=float(mu),
        nr=nr,
        h_s=h_f,
        s_min=s_min,
        s_max=float(s_grid[-1]),
        s_grid=s_grid,
        M_all=M_all,
    )


def _eval_balakrishnan_weights_and_tail(
    s_grid: np.ndarray,
    s_min: float,
    h_s: float,
    alpha: float | complex,
) -> tuple[Any, Any, np.ndarray, np.ndarray]:
    """
    Evaluate Balakrishnan prefactor, exact infinite discrete geometric low-s tail,
    and trapezoidal quadrature weights (preserving complex128 for complex alpha).
    """
    is_c = isinstance(alpha, (complex, np.complexfloating)) or np.iscomplexobj(alpha)
    a_val: Any = complex(alpha) if is_c else float(alpha)
    if np.real(a_val) <= 0.0 or np.real(a_val) >= 1.0:
        raise ValueError(f"Fractional order alpha must satisfy 0 < Re(alpha) < 1, got {alpha}.")

    pref = np.sin(np.pi * a_val) / np.pi
    w = h_s * np.exp(a_val * s_grid)
    em_ah = np.exp(-a_val * h_s)
    tail = h_s * np.exp(a_val * (s_min - h_s)) / (1.0 - em_ah)
    return pref, tail, w, s_grid


def eval_radial_balakrishnan_matrix(
    resolvents: RadialBalakrishnanResolvents,
    alpha: float | complex,
    *,
    return_derivative: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate K_k(alpha) (and optionally dK_k/dalpha) from precomputed resolvents."""
    pref, tail, w, s_grid = _eval_balakrishnan_weights_and_tail(
        resolvents.s_grid, resolvents.s_min, resolvents.h_s, alpha
    )
    S = np.tensordot(w, resolvents.M_all, axes=([0], [0]))
    idx = np.arange(resolvents.nr, dtype=int)
    S[idx, idx] += tail
    K = pref * S
    dt = np.complex128 if np.iscomplexobj(K) else np.float64
    K = np.asarray(K, dtype=dt)

    if not return_derivative:
        return K

    is_c = isinstance(alpha, (complex, np.complexfloating)) or np.iscomplexobj(alpha)
    a_val: Any = complex(alpha) if is_c else float(alpha)
    h_s = resolvents.h_s
    s_min = resolvents.s_min
    pref_p = np.cos(np.pi * a_val)
    wp = s_grid * w
    em_ah = np.exp(-a_val * h_s)
    denom = 1.0 - em_ah
    e_top = np.exp(a_val * (s_min - h_s))
    tail_p = h_s * e_top * ((s_min - h_s) * denom - h_s * em_ah) / (denom**2)
    Sp = np.tensordot(wp, resolvents.M_all, axes=([0], [0]))
    Sp[idx, idx] += tail_p
    dK = pref_p * S + pref * Sp
    return K, np.asarray(dK, dtype=dt)


class PolarFractionalLaplacian:
    """
    2D polar half-plane separable Balakrishnan fractional Laplacian (-Delta_BC)^alpha
    on Boussinesq2DPolarGradient radial and angular collocation grids.
    Supports complex-step differentiation w.r.t. BOTH field and fractional exponent alpha.
    """

    def __init__(
        self,
        rad: PolarRadialOps,
        ang: PolarAngularOps,
        *,
        bc_wall: BoundaryWallType = "neumann",
        x_parity: AngularXParity = "odd",
        h_s: float = 0.35,
    ) -> None:
        self.rad = rad
        self.ang = ang
        self.bc_wall = bc_wall
        self.x_parity = x_parity
        self.h_s = float(h_s)
        self.nr = rad.nr_int

        self.basis = build_polar_angular_eigenbasis(ang, bc_wall=bc_wall, x_parity=x_parity)
        self.n_modes = self.basis.n_modes
        self.n_cols = self.basis.n_field_cols

        is_neu_even = bool(bc_wall == "neumann" and x_parity == "even")
        self._is_neu_even = is_neu_even
        first = build_radial_balakrishnan_resolvents(
            rad, float(self.basis.eigenvalues[0]), h_s=self.h_s, origin_neumann=is_neu_even
        )
        self.s_grid = first.s_grid
        self.s_min = first.s_min
        est_bytes = self.n_modes * first.s_grid.size * self.nr * self.nr * 8
        self._streaming = bool(est_bytes > 500_000_000)
        if self._streaming:
            self.M_modes: np.ndarray | None = None
        else:
            self.M_modes = np.empty(
                (self.n_modes, first.s_grid.size, self.nr, self.nr), dtype=np.float64
            )
            self.M_modes[0] = first.M_all
            for k in range(1, self.n_modes):
                res_k = build_radial_balakrishnan_resolvents(
                    rad, float(self.basis.eigenvalues[k]), h_s=self.h_s
                )
                self.M_modes[k] = res_k.M_all

        self._k_cache: dict[float, tuple[np.ndarray, np.ndarray]] = {}

    def _compute_real_K_and_dK(self, alpha0: float) -> tuple[np.ndarray, np.ndarray]:
        """Compute K_k(alpha0) and dK_k/dalpha(alpha0) across all k (batched or streaming)."""
        al_key = float(alpha0)
        if al_key in self._k_cache:
            return self._k_cache[al_key]

        pref, tail, w, s_grid = _eval_balakrishnan_weights_and_tail(
            self.s_grid, self.s_min, self.h_s, al_key
        )
        pref_p = float(np.cos(np.pi * al_key))
        wp = s_grid * w
        em_ah = float(np.exp(-al_key * self.h_s))
        denom = 1.0 - em_ah
        e_top = float(np.exp(al_key * (self.s_min - self.h_s)))
        tail_p = float(
            self.h_s * e_top * ((self.s_min - self.h_s) * denom - self.h_s * em_ah) / (denom**2)
        )

        if self.M_modes is not None:
            S = np.einsum("j,kjab->kab", w, self.M_modes)
            Sp = np.einsum("j,kjab->kab", wp, self.M_modes)
        else:
            S = np.empty((self.n_modes, self.nr, self.nr), dtype=np.float64)
            Sp = np.empty_like(S)
            for k in range(self.n_modes):
                res_k = build_radial_balakrishnan_resolvents(
                    self.rad,
                    float(self.basis.eigenvalues[k]),
                    h_s=self.h_s,
                    origin_neumann=(self._is_neu_even and k == 0),
                )
                S[k] = np.tensordot(w, res_k.M_all, axes=([0], [0]))
                Sp[k] = np.tensordot(wp, res_k.M_all, axes=([0], [0]))
        idx = np.arange(self.nr, dtype=int)
        S[:, idx, idx] += float(tail)
        Sp[:, idx, idx] += tail_p

        K_all = np.asarray(float(pref) * S, dtype=np.float64)
        dK_all = np.asarray(pref_p * S + float(pref) * Sp, dtype=np.float64)
        if len(self._k_cache) >= 6:
            oldest_key = next(iter(self._k_cache))
            self._k_cache.pop(oldest_key, None)
        self._k_cache[al_key] = (K_all, dK_all)
        return K_all, dK_all

    def get_radial_matrices(self, alpha: float | complex) -> np.ndarray:
        """
        Return K_all of shape (n_modes, nr, nr) for real or complex alpha.
        For infinitesimal complex-step perturbations (|Im(alpha)| <= 1e-12), uses the
        exact analytical K(alpha0) + 1j * Im(alpha) * dK/dalpha(alpha0) cached representation.
        """
        if np.iscomplexobj(alpha) or isinstance(alpha, (complex, np.complexfloating)):
            a_c = complex(alpha)
            if abs(a_c.imag) <= 1e-12:
                K0, dK0 = self._compute_real_K_and_dK(float(a_c.real))
                return (K0 + (1j * a_c.imag) * dK0).astype(np.complex128)
            pref, tail, w, _ = _eval_balakrishnan_weights_and_tail(
                self.s_grid, self.s_min, self.h_s, a_c
            )
            if self.M_modes is not None:
                S = np.einsum("j,kjab->kab", w, self.M_modes)
            else:
                S = np.empty((self.n_modes, self.nr, self.nr), dtype=np.complex128)
                for k in range(self.n_modes):
                    res_k = build_radial_balakrishnan_resolvents(
                        self.rad,
                        float(self.basis.eigenvalues[k]),
                        h_s=self.h_s,
                        origin_neumann=(self._is_neu_even and k == 0),
                    )
                    S[k] = np.tensordot(w, res_k.M_all, axes=([0], [0]))
            idx = np.arange(self.nr, dtype=int)
            S[:, idx, idx] += tail
            return np.asarray(pref * S, dtype=np.complex128)

        K0, _ = self._compute_real_K_and_dK(float(alpha))
        return K0

    def get_alpha_derivative_matrices(self, alpha0: float) -> np.ndarray:
        """Return dK_k/dalpha at real alpha0 of shape (n_modes, nr, nr)."""
        _, dK0 = self._compute_real_K_and_dK(float(alpha0))
        return dK0

    def apply(self, field: np.ndarray, alpha: float | complex) -> np.ndarray:
        """Apply (-Delta_BC)^alpha to field of shape (nr, n_cols) in float64 or complex128."""
        fld = assert_core_dtype(field, "field")
        if fld.shape != (self.nr, self.n_cols):
            raise ValueError(f"Expected field shape {(self.nr, self.n_cols)}, got {fld.shape}.")
        K_all = self.get_radial_matrices(alpha)
        f_hat = fld @ self.basis.V_in_full.T  # (nr, n_modes)
        out_hat = np.einsum("kij,jk->ik", K_all, f_hat)
        out = out_hat @ self.basis.V_full.T
        dt = np.result_type(fld.dtype, K_all.dtype)
        return np.asarray(out, dtype=dt)

    def apply_dalpha(self, field: np.ndarray, alpha0: float) -> np.ndarray:
        """Apply d/dalpha[(-Delta_BC)^alpha] at real alpha0 to field."""
        fld = assert_float64(field, "field")
        if fld.shape != (self.nr, self.n_cols):
            raise ValueError(f"Expected field shape {(self.nr, self.n_cols)}, got {fld.shape}.")
        dK_all = self.get_alpha_derivative_matrices(float(alpha0))
        f_hat = fld @ self.basis.V_in_full.T
        out_hat = np.einsum("kij,jk->ik", dK_all, f_hat)
        return np.asarray(out_hat @ self.basis.V_full.T, dtype=np.float64)

    def dense_matrix(self, alpha: float) -> np.ndarray:
        """
        Assemble the exact dense real (nr*n_cols, nr*n_cols) matrix L_frac such that
        L_frac @ field.ravel() == self.apply(field, alpha).ravel().
        """
        K_all = self.get_radial_matrices(float(alpha))
        n_tot = self.nr * self.n_cols
        tensor = np.einsum("ak,kij,kb->iajb", self.basis.V_full, K_all, self.basis.V_in_full)
        return np.asarray(tensor.reshape(n_tot, n_tot), dtype=np.float64)


