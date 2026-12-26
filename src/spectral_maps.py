"""Spectral differentiation matrices, rational/polar/graded coordinate maps, and 5D/1D bases."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

import numpy as np
from scipy import linalg
from scipy.fft import dst, idst


MapType = Literal["sqrt", "rational"]
PolarPhaseMode = Literal["origin_slope", "wall_l2", "wall_l6"]
PolarPrecondMode = Literal["block_lu", "separable_dilation"]


def physical_to_xi(y: np.ndarray, L: float, map_type: MapType = "rational") -> np.ndarray:
    """Invert algebraic/rational map y(xi) -> xi in (-1, 1) without cancellation."""
    y = assert_float64(y, "y")
    L = float(L)
    if L <= 0.0:
        raise ValueError(f"Mapping scale L must be positive, got {L}.")
    if map_type == "sqrt":
        return y / np.sqrt(L**2 + y**2)
    if map_type == "rational":
        return (2.0 * y) / (L + np.sqrt(L**2 + 4.0 * (y**2)))
    raise ValueError(f"Unknown map_type: {map_type}")


def assert_float64(arr: np.ndarray, name: str = "array") -> np.ndarray:
    """Enforce floating-point precision: core arrays must be np.float64."""
    arr = np.asarray(arr)
    if arr.dtype != np.float64:
        raise TypeError(f"{name} must have dtype np.float64, got {arr.dtype}.")
    return arr


def assert_core_dtype(arr: np.ndarray, name: str = "array") -> np.ndarray:
    """Enforce floating-point precision: core arrays must be np.float64 or np.complex128."""
    arr = np.asarray(arr)
    if arr.dtype not in (np.float64, np.complex128):
        raise TypeError(f"{name} must have dtype np.float64 or np.complex128, got {arr.dtype}.")
    return arr


def cheb_diff_matrix(M: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Chebyshev-Gauss-Lobatto nodes x in [-1, 1] and D, D^2 in float64."""
    if M < 4:
        raise ValueError(f"M must be >= 4, got {M}.")
    j = np.arange(M, dtype=np.float64)
    x = np.cos(np.pi * j / (M - 1))
    c = np.ones(M, dtype=np.float64)
    c[0] = 2.0
    c[-1] = 2.0
    c *= (-1.0) ** j
    X = np.tile(x, (M, 1))
    dX = X.T - X
    D = np.outer(c, 1.0 / c) / (dX + np.eye(M, dtype=np.float64))
    D -= np.diag(np.sum(D, axis=1))
    D2 = D @ D
    return x, D, D2


@dataclass(frozen=True)
class FoldedChebOps:
    """
    Parity-folded mapped Chebyshev operators on y > 0:
      - map_type='rational' (Boyd): y = L * xi / (1 - xi^2)
      - map_type='sqrt':            y = L * xi / sqrt(1 - xi^2)
    """

    N: int
    L: float
    y: np.ndarray
    xi: np.ndarray
    s1: np.ndarray
    s2: np.ndarray
    D1_even: np.ndarray
    D2_even: np.ndarray
    D1_odd: np.ndarray
    D2_odd: np.ndarray
    map_type: MapType = "rational"


def build_folded_cheb_ops(
    N: int,
    L: float,
    map_type: MapType = "rational",
) -> FoldedChebOps:
    """Build 64-bit parity-folded Chebyshev operators on y in (0, +inf)."""
    if N < 4:
        raise ValueError(f"N must be >= 4, got {N}.")
    L = float(L)
    if L <= 0.0:
        raise ValueError(f"Mapping scale L must be positive, got {L}.")
    if map_type not in ("sqrt", "rational"):
        raise ValueError(f"Unknown map_type: {map_type}")

    M = 2 * N
    xi_full, D_xi, D2_xi = cheb_diff_matrix(M)
    pos = np.arange(1, N)
    neg = M - 1 - pos

    omx2 = np.maximum(1.0 - xi_full**2, 0.0)
    xi_pos = xi_full[pos]
    if map_type == "sqrt":
        s1_full = (omx2**1.5) / L
        s2_full = -3.0 * xi_full * (omx2**2) / (L**2)
        y_pos = L * xi_pos / np.sqrt(1.0 - xi_pos**2)
    else:
        opx2 = 1.0 + xi_full**2
        s1_full = (omx2**2) / (L * opx2)
        s2_full = -2.0 * xi_full * (omx2**3) * (3.0 + xi_full**2) / ((L**2) * (opx2**3))
        y_pos = L * xi_pos / (1.0 - xi_pos**2)

    Dy = s1_full[:, None] * D_xi
    D2y = (s1_full[:, None] ** 2) * D2_xi + s2_full[:, None] * D_xi

    D1_even = Dy[np.ix_(pos, pos)] + Dy[np.ix_(pos, neg)]
    D2_even = D2y[np.ix_(pos, pos)] + D2y[np.ix_(pos, neg)]
    D1_odd = Dy[np.ix_(pos, pos)] - Dy[np.ix_(pos, neg)]
    D2_odd = D2y[np.ix_(pos, pos)] - D2y[np.ix_(pos, neg)]

    return FoldedChebOps(
        N=N,
        L=L,
        y=y_pos,
        xi=xi_pos,
        s1=s1_full[pos],
        s2=s2_full[pos],
        D1_even=D1_even,
        D2_even=D2_even,
        D1_odd=D1_odd,
        D2_odd=D2_odd,
        map_type=map_type,
    )


def mapped_folded_ops(
    N: int,
    L: float,
    map_type: MapType = "rational",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compatibility wrapper returning (y_pos, D1_even, D2_even, D2_odd)."""
    ops = build_folded_cheb_ops(N, L, map_type=map_type)
    return ops.y, ops.D1_even, ops.D2_even, ops.D2_odd


@dataclass(frozen=True)
class OffgridChebEval:
    """1D folded Chebyshev interpolation & derivative matrices at off-grid xi in (0, 1)."""

    y: np.ndarray
    xi: np.ndarray
    I_even: np.ndarray
    D1_even: np.ndarray
    D2_even: np.ndarray
    I_odd: np.ndarray
    D1_odd: np.ndarray
    D2_odd: np.ndarray


def build_offgrid_cheb_eval(
    ops: FoldedChebOps,
    xi_eval: np.ndarray | None = None,
) -> OffgridChebEval:
    """
    Build exact 1D folded Chebyshev evaluation matrices at off-grid xi_eval in (0, 1).
    Defaults to inter-node Chebyshev mid-angles theta_k = pi * (k + 0.5) / (2N - 1).
    """
    N = ops.N
    M = 2 * N
    if xi_eval is None:
        k_mid = np.arange(N - 1, dtype=np.float64)
        theta = np.pi * (k_mid + 0.5) / (M - 1)
        xi_e = np.cos(theta)
    else:
        xi_e = assert_float64(xi_eval, "xi_eval")
        if np.any((xi_e <= 0.0) | (xi_e >= 1.0)):
            raise ValueError("All xi_eval points must lie strictly in (0, 1).")
        theta = np.arccos(xi_e)

    j = np.arange(M, dtype=np.float64)
    m = np.arange(M, dtype=np.float64)
    c = np.ones(M, dtype=np.float64)
    c[0] = 2.0
    c[-1] = 2.0
    C_dct = (2.0 / (M - 1)) * (1.0 / c[:, None]) * (1.0 / c[None, :]) * np.cos(np.pi * np.outer(m, j) / (M - 1))
    pos = np.arange(1, N)
    neg = M - 1 - pos
    C_even = C_dct[:, pos] + C_dct[:, neg]
    C_odd = C_dct[:, pos] - C_dct[:, neg]

    sin_t = np.sin(theta)
    cos_mt = np.cos(np.outer(theta, m))
    sin_mt = np.sin(np.outer(theta, m))
    T = cos_mt
    Tp = (m[None, :] * sin_mt) / sin_t[:, None]
    Tpp = (-(m[None, :] ** 2) * cos_mt * sin_t[:, None] + m[None, :] * sin_mt * xi_e[:, None]) / (sin_t[:, None] ** 3)

    omx2 = 1.0 - xi_e**2
    if ops.map_type == "sqrt":
        y_e = ops.L * xi_e / np.sqrt(omx2)
        s1 = (omx2**1.5) / ops.L
        s2 = -3.0 * xi_e * (omx2**2) / (ops.L**2)
    else:
        opx2 = 1.0 + xi_e**2
        y_e = ops.L * xi_e / omx2
        s1 = (omx2**2) / (ops.L * opx2)
        s2 = -2.0 * xi_e * (omx2**3) * (3.0 + xi_e**2) / ((ops.L**2) * (opx2**3))

    Dy_T = s1[:, None] * Tp
    D2y_T = (s1[:, None] ** 2) * Tpp + s2[:, None] * Tp
    return OffgridChebEval(
        y=y_e,
        xi=xi_e,
        I_even=T @ C_even,
        D1_even=Dy_T @ C_even,
        D2_even=D2y_T @ C_even,
        I_odd=T @ C_odd,
        D1_odd=Dy_T @ C_odd,
        D2_odd=D2y_T @ C_odd,
    )


def evaluate_offgrid_residual_2d(
    field_or_fields: np.ndarray | dict[str, Any],
    ops_r: FoldedChebOps,
    ops_z: FoldedChebOps,
    rhs_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | np.ndarray | None = None,
    *,
    pde_residual_fn: Callable[[np.ndarray, np.ndarray, dict[str, dict[str, np.ndarray]]], np.ndarray] | None = None,
    z_parity: Literal["odd", "even"] = "odd",
    xi_r_eval: np.ndarray | None = None,
    xi_z_eval: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Evaluate 2D inter-node Chebyshev interpolation PDE residual off the collocation grid.

    Default mode (pde_residual_fn=None): evaluates -Delta_5 Psi_1 - Omega_1 at off-grid
    nodes (RR_off, ZZ_off), where Omega_1 is evaluated analytically via rhs_fn(RR_off, ZZ_off)
    or interpolated from an ndarray rhs_fn.

    General mode (pde_residual_fn provided): interpolates each field in field_or_fields
    (mapping name -> array or (array, r_parity, z_parity)) along with its 1st/2nd
    derivatives onto (RR_off, ZZ_off) and returns metrics for pde_residual_fn.
    """
    ev_r = build_offgrid_cheb_eval(ops_r, xi_eval=xi_r_eval)
    ev_z = build_offgrid_cheb_eval(ops_z, xi_eval=xi_z_eval)
    RR_off, ZZ_off = np.meshgrid(ev_r.y, ev_z.y, indexing="ij")

    def _interp_field(
        arr: np.ndarray,
        r_par: Literal["even", "odd"],
        z_par: Literal["even", "odd"],
    ) -> dict[str, np.ndarray]:
        arr = assert_core_dtype(arr, "field")
        Ir = ev_r.I_even if r_par == "even" else ev_r.I_odd
        D1r = ev_r.D1_even if r_par == "even" else ev_r.D1_odd
        D2r = ev_r.D2_even if r_par == "even" else ev_r.D2_odd
        Iz = ev_z.I_even if z_par == "even" else ev_z.I_odd
        D1z = ev_z.D1_even if z_par == "even" else ev_z.D1_odd
        D2z = ev_z.D2_even if z_par == "even" else ev_z.D2_odd
        return {
            "val": Ir @ arr @ Iz.T,
            "dR": D1r @ arr @ Iz.T,
            "dRR": D2r @ arr @ Iz.T,
            "dZ": Ir @ arr @ D1z.T,
            "dZZ": Ir @ arr @ D2z.T,
        }

    if pde_residual_fn is None:
        psi1 = assert_core_dtype(np.asarray(field_or_fields), "psi1")
        interp = _interp_field(psi1, "even", z_parity)
        neg_d5_off = -(interp["dRR"] + (3.0 / RR_off) * interp["dR"] + interp["dZZ"])
        if rhs_fn is None:
            rhs_off = np.zeros_like(neg_d5_off)
        elif callable(rhs_fn):
            rhs_off = assert_core_dtype(np.asarray(rhs_fn(RR_off, ZZ_off)), "rhs_off")
        else:
            rhs_off = _interp_field(np.asarray(rhs_fn), "even", z_parity)["val"]
        res_field = neg_d5_off - rhs_off
    else:
        if not isinstance(field_or_fields, dict):
            raise TypeError("field_or_fields must be a dict when pde_residual_fn is supplied.")
        interp_dict: dict[str, dict[str, np.ndarray]] = {}
        for name, spec in field_or_fields.items():
            if isinstance(spec, tuple):
                arr, r_par, z_par = spec
            else:
                arr, r_par, z_par = spec, "even", z_parity
            interp_dict[name] = _interp_field(arr, r_par, z_par)
        res_field = assert_core_dtype(np.asarray(pde_residual_fn(RR_off, ZZ_off, interp_dict)), "res_field")

    abs_res = np.abs(res_field)
    idx_max = np.unravel_index(int(np.argmax(abs_res)), abs_res.shape)
    return {
        "res_inf": float(abs_res[idx_max]),
        "res_l2": float(linalg.norm(res_field)),
        "max_loc_R": float(RR_off[idx_max]),
        "max_loc_Z": float(ZZ_off[idx_max]),
        "RR_off": RR_off,
        "ZZ_off": ZZ_off,
        "residual_field": res_field,
    }


def folded_cheb_dct_matrices(ops: FoldedChebOps) -> tuple[np.ndarray, np.ndarray]:
    """
    Build exact 1D folded DCT-I transform matrices (C_even, C_odd) of shape (N, N - 1)
    mapping interior collocation values on y > 0 to even (m = 0, 2, ..., 2N - 2) and
    odd (m = 1, 3, ..., 2N - 1) Chebyshev polynomial coefficients.
    """
    N = ops.N
    M = 2 * N
    j = np.arange(M, dtype=np.float64)
    m = np.arange(M, dtype=np.float64)
    c = np.ones(M, dtype=np.float64)
    c[0] = 2.0
    c[-1] = 2.0
    C_dct = (2.0 / (M - 1)) * (1.0 / c[:, None]) * (1.0 / c[None, :]) * np.cos(
        np.pi * np.outer(m, j) / (M - 1)
    )
    pos = np.arange(1, N)
    neg = M - 1 - pos
    C_even = (C_dct[:, pos] + C_dct[:, neg])[0::2, :].astype(np.float64)
    C_odd = (C_dct[:, pos] - C_dct[:, neg])[1::2, :].astype(np.float64)
    return C_even, C_odd


def _tail_energy_and_total(
    field: np.ndarray,
    Cr: np.ndarray,
    Cz: np.ndarray,
    tail_fraction: float,
) -> tuple[float, float]:
    coeffs = Cr @ field @ Cz.T
    nr, nz = coeffs.shape
    kr = min(nr - 1, max(1, int(np.floor((1.0 - float(tail_fraction)) * nr))))
    kz = min(nz - 1, max(1, int(np.floor((1.0 - float(tail_fraction)) * nz))))
    tail_mask = np.zeros((nr, nz), dtype=bool)
    tail_mask[kr:, :] = True
    tail_mask[:, kz:] = True
    tot_sq = float(np.sum(np.abs(coeffs) ** 2))
    tail_sq = float(np.sum(np.abs(coeffs[tail_mask]) ** 2))
    return tail_sq, tot_sq


def cheb_2d_tail_ratio(
    field: np.ndarray,
    ops_r: FoldedChebOps,
    ops_z: FoldedChebOps,
    *,
    r_parity: Literal["even", "odd"] = "even",
    z_parity: Literal["odd", "even"] = "odd",
    tail_fraction: float = 0.25,
) -> float:
    """
    Compute 2D Chebyshev coefficient tail-energy norm ratio ||A_tail||_F / ||A||_F
    over the outer tail_fraction (default last 25%) radial/axial polynomial modes.
    Supports both np.float64 and np.complex128 fields.
    """
    field = assert_core_dtype(field, "field")
    if not (0.0 < float(tail_fraction) < 1.0):
        raise ValueError(f"tail_fraction must be in (0, 1), got {tail_fraction}.")
    Cr_e, Cr_o = folded_cheb_dct_matrices(ops_r)
    Cz_e, Cz_o = folded_cheb_dct_matrices(ops_z)
    Cr = Cr_e if r_parity == "even" else Cr_o
    Cz = Cz_e if z_parity == "even" else Cz_o
    tail_sq, tot_sq = _tail_energy_and_total(field, Cr, Cz, tail_fraction)
    if tot_sq <= 0.0:
        return 0.0
    return float(np.sqrt(tail_sq / tot_sq))


def state_vector_tail_ratio(
    vec: np.ndarray,
    ops_r: FoldedChebOps,
    ops_z: FoldedChebOps,
    *,
    u1_z_parity: Literal["odd", "even"] = "odd",
    tail_fraction: float = 0.25,
    _cached_mats: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> float:
    """
    Compute combined 2D Chebyshev tail-energy norm ratio for a state/eigenvector
    vec = [U_1, Omega_1] (or [U_1, Omega_1, c_l] for mode='euler').
    """
    vec = assert_core_dtype(vec, "vec")
    shape = (ops_r.N - 1, ops_z.N - 1)
    n_grid = shape[0] * shape[1]
    if vec.size not in (2 * n_grid, 2 * n_grid + 1):
        raise ValueError(f"Expected vector length {2 * n_grid} or {2 * n_grid + 1}, got {vec.size}.")

    if _cached_mats is None:
        Cr_e, _ = folded_cheb_dct_matrices(ops_r)
        Cz_e, Cz_o = folded_cheb_dct_matrices(ops_z)
    else:
        Cr_e, Cz_e, Cz_o = _cached_mats

    Cz_u = Cz_o if u1_z_parity == "odd" else Cz_e
    u1 = vec[:n_grid].reshape(shape)
    om1 = vec[n_grid : 2 * n_grid].reshape(shape)
    tu_sq, tot_u_sq = _tail_energy_and_total(u1, Cr_e, Cz_u, tail_fraction)
    to_sq, tot_o_sq = _tail_energy_and_total(om1, Cr_e, Cz_o, tail_fraction)
    tot_sq = tot_u_sq + tot_o_sq
    if tot_sq <= 0.0:
        return 0.0
    return float(np.sqrt((tu_sq + to_sq) / tot_sq))


class Axisymmetric5DPoissonSolver:
    """
    64-bit spectral solver for the 5D axisymmetric Poisson / Biot-Savart equation:
        -Delta_5 Psi_1 = -(d_RR + (3/R) d_R + d_ZZ) Psi_1 = Omega_1
    with Psi_1 even in R, odd in Z, decaying at infinity.
    """

    def __init__(
        self,
        N_r: int,
        N_z: int,
        L_r: float,
        L_z: float,
        build_dense: bool = True,
        map_type: MapType = "rational",
    ) -> None:
        self.map_type = map_type
        self.ops_r = build_folded_cheb_ops(N_r, L_r, map_type=map_type)
        self.ops_z = build_folded_cheb_ops(N_z, L_z, map_type=map_type)
        self.R = self.ops_r.y
        self.Z = self.ops_z.y
        self.RR, self.ZZ = np.meshgrid(self.R, self.Z, indexing="ij")

        # L5_r = d_RR + (3/R) d_R acting on R-even functions; L5_z = d_ZZ acting on Z-odd functions.
        self.L5_r = self.ops_r.D2_even + (3.0 / self.R[:, None]) * self.ops_r.D1_even
        self.L5_z = self.ops_z.D2_odd
        self.neg_L5_r = -self.L5_r
        self.neg_L5_z_T = -self.L5_z.T
        self._R_schur, self._U_schur = linalg.schur(self.neg_L5_r, output="real")
        self._S_schur, self._V_schur = linalg.schur(self.neg_L5_z_T, output="real")

        self.neg_D5: np.ndarray | None = None
        self._lu_piv: tuple[np.ndarray, np.ndarray] | None = None
        if build_dense:
            Ir = np.eye(self.R.size, dtype=np.float64)
            Iz = np.eye(self.Z.size, dtype=np.float64)
            self.neg_D5 = -(np.kron(self.L5_r, Iz) + np.kron(Ir, self.L5_z))
            self._lu_piv = linalg.lu_factor(self.neg_D5)

    def apply(self, psi1: np.ndarray) -> np.ndarray:
        """Apply the discrete -Delta_5 operator to psi1 (supports float64 and complex128)."""
        psi1 = assert_core_dtype(psi1, "psi1")
        return -(self.L5_r @ psi1 + psi1 @ self.L5_z.T)

    def _solve_raw_real(self, rhs_real: np.ndarray, method: Literal["kron", "sylvester"]) -> np.ndarray:
        if method == "kron":
            if self._lu_piv is None:
                Ir = np.eye(self.R.size, dtype=np.float64)
                Iz = np.eye(self.Z.size, dtype=np.float64)
                self.neg_D5 = -(np.kron(self.L5_r, Iz) + np.kron(Ir, self.L5_z))
                self._lu_piv = linalg.lu_factor(self.neg_D5)
            return linalg.lu_solve(self._lu_piv, rhs_real.ravel()).reshape(self.RR.shape)
        if method == "sylvester":
            rhs_t = self._U_schur.T @ rhs_real @ self._V_schur
            y_t = linalg.solve_sylvester(self._R_schur, self._S_schur, rhs_t)
            return self._U_schur @ y_t @ self._V_schur.T
        raise ValueError(f"Unknown Poisson solver method: {method}")

    def solve(
        self,
        omega1: np.ndarray,
        method: Literal["kron", "sylvester"] = "kron",
        refine_steps: int = 2,
    ) -> tuple[np.ndarray, float]:
        """
        Solve -Delta_5 Psi_1 = Omega_1 using exact LU/Sylvester plus float64 iterative refinement.
        Supports both np.float64 and np.complex128 (for exact complex-step Jacobians).
        """
        omega1 = assert_core_dtype(omega1, "omega1")
        if omega1.shape != self.RR.shape:
            raise ValueError(f"Expected shape {self.RR.shape}, got {omega1.shape}.")

        if np.iscomplexobj(omega1):
            psi_re, _ = self.solve(omega1.real.astype(np.float64), method=method, refine_steps=refine_steps)
            psi_im, _ = self.solve(omega1.imag.astype(np.float64), method=method, refine_steps=refine_steps)
            psi = psi_re + 1j * psi_im
            res_inf = float(np.max(np.abs(self.apply(psi) - omega1)))
            return psi, res_inf

        psi = self._solve_raw_real(omega1, method=method)
        for _ in range(max(0, int(refine_steps))):
            residual = omega1 - self.apply(psi)
            if np.max(np.abs(residual)) == 0.0:
                break
            psi = psi + self._solve_raw_real(residual, method=method)

        res_inf = float(np.max(np.abs(self.apply(psi) - omega1)))
        return psi, res_inf

    def condition_number(self) -> float:
        """Compute exact 2-norm condition number of the dense -Delta_5 matrix."""
        if self.neg_D5 is None:
            Ir = np.eye(self.R.size, dtype=np.float64)
            Iz = np.eye(self.Z.size, dtype=np.float64)
            self.neg_D5 = -(np.kron(self.L5_r, Iz) + np.kron(Ir, self.L5_z))
        return float(np.linalg.cond(self.neg_D5))

    def velocity_from_psi1(self, psi1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute (u_r, u_z, dpsi1_dz) from Psi_1 using exact parity-matched derivatives."""
        psi1 = assert_core_dtype(psi1, "psi1")
        dpsi1_dr = self.ops_r.D1_even @ psi1
        dpsi1_dz = psi1 @ self.ops_z.D1_odd.T
        u_r = -self.R[:, None] * dpsi1_dz
        u_z = 2.0 * psi1 + self.R[:, None] * dpsi1_dr
        return u_r, u_z, dpsi1_dz


class RationalHilbertBasis:
    """
    Exact odd rational Fourier-Hilbert spectral basis on R via X = L * cot(phi), phi in (0, pi/2):
        Omega(X)  = sum_{k=1}^N c_k sin(2 k phi)
        U_X(X)    = H(Omega)(X) = sum_{k=1}^N c_k (cos(2 k phi) - 1)
        U(X)      = int_0^X H(Omega)(y) dy = L sum_{k=1}^N c_k [2k(phi-pi/2) + 2 sum_{j<k} (k-j)/j sin(2 j phi)]
        Omega_X   = -(sin^2(phi)/L) sum_{k=1}^N 2 k c_k cos(2 k phi)

    Default grid='dst1' uses phi_j = (j+1)*pi/(2*(N+1)), for which S is the exact
    orthogonal DST-I matrix (cond(S) = 1.0, S^{-1} = 2/(N+1) S^T) and avoids the
    cos(2*N*phi_j) == 0 aliasing zero of the half-shifted midpoint grid.
    """

    def __init__(
        self,
        N: int = 64,
        L: float = 4.0,
        grid: Literal["dst1", "midpoint"] = "dst1",
    ) -> None:
        if N < 4:
            raise ValueError(f"N must be >= 4, got {N}.")
        self.N = int(N)
        self.L = float(L)
        if self.L <= 0.0:
            raise ValueError(f"Mapping scale L must be positive, got {self.L}.")
        self.grid = grid

        j = np.arange(self.N, dtype=np.float64)
        if grid == "dst1":
            self.phi = (j + 1.0) * np.pi / (2.0 * (self.N + 1.0))
        elif grid == "midpoint":
            self.phi = (j + 0.5) * np.pi / (2.0 * self.N)
        else:
            raise ValueError(f"Unknown rational Hilbert grid: {grid}")

        self.X = self.L / np.tan(self.phi)
        self.sin2_phi = np.sin(self.phi) ** 2
        self.k = np.arange(1, self.N + 1, dtype=np.float64)

        two_k_phi = np.outer(self.phi, 2.0 * self.k)
        self.S = np.sin(two_k_phi)
        self.H_mat = np.cos(two_k_phi) - 1.0
        self.Dx_mat = -(self.sin2_phi[:, None] / self.L) * (2.0 * self.k[None, :] * np.cos(two_k_phi))
        self.U_mat = self._build_u_matrix(self.phi, self.S)
        self.d0 = -(2.0 * self.k * ((-1.0) ** self.k)) / self.L

        if grid == "dst1":
            self.S_inv = (2.0 / (self.N + 1.0)) * self.S.T
        else:
            self.S_inv = linalg.inv(self.S)

    def _build_u_matrix(self, phi_vals: np.ndarray, S_vals: np.ndarray) -> np.ndarray:
        U_mat = np.zeros((phi_vals.size, self.N), dtype=np.float64)
        base_angle = phi_vals - 0.5 * np.pi
        for idx_k in range(self.N):
            kk = idx_k + 1
            col = 2.0 * kk * base_angle
            for jj in range(1, kk):
                col = col + 2.0 * ((kk - jj) / jj) * S_vals[:, jj - 1]
            U_mat[:, idx_k] = self.L * col
        return U_mat

    def coeffs_from_physical(self, omega_vals: np.ndarray) -> np.ndarray:
        """Transform collocation-node values Omega(X_j) to spectral coefficients c_k."""
        omega_vals = assert_core_dtype(omega_vals, "omega_vals")
        return self.S_inv @ omega_vals

    def eval_at_phi(self, c: np.ndarray, phi_eval: np.ndarray) -> dict[str, np.ndarray]:
        """Evaluate X, Omega, Omega_X, U_X, U at arbitrary phi_eval in (0, pi/2)."""
        c = assert_core_dtype(c, "c")
        phi_eval = assert_float64(phi_eval, "phi_eval")
        two_k_phi = np.outer(phi_eval, 2.0 * self.k)
        S_eval = np.sin(two_k_phi)
        H_eval = np.cos(two_k_phi) - 1.0
        Dx_eval = -((np.sin(phi_eval) ** 2)[:, None] / self.L) * (2.0 * self.k[None, :] * np.cos(two_k_phi))
        U_eval = self._build_u_matrix(phi_eval, S_eval)
        return {
            "X": self.L / np.tan(phi_eval),
            "Omega": S_eval @ c,
            "Omega_X": Dx_eval @ c,
            "U_X": H_eval @ c,
            "U": U_eval @ c,
        }



def clenshaw_curtis_weights(M: int) -> np.ndarray:
    """
    Compute 64-bit Clenshaw-Curtis quadrature weights on M Chebyshev-Gauss-Lobatto
    nodes x_j = cos(pi * j / (M - 1)) for j = 0, ..., M - 1 over [-1, 1].
    """
    if M < 4:
        raise ValueError(f"M must be >= 4, got {M}.")
    n = M - 1
    theta = np.pi * np.arange(M, dtype=np.float64) / float(n)
    w = np.zeros(M, dtype=np.float64)
    g = np.ones(M, dtype=np.float64)
    for k in range(1, n // 2 + 1):
        b = 1.0 if (2 * k == n) else 2.0
        g = g - (b / float(4 * k * k - 1)) * np.cos(2.0 * float(k) * theta)
    w[:] = (2.0 / float(n)) * g
    w[0] *= 0.5
    w[-1] *= 0.5
    return w


def folded_quadrature_weights(ops: FoldedChebOps) -> np.ndarray:
    """
    Compute 64-bit quadrature weights on y > 0 collocation nodes for integrating
    even-parity decaying functions over (0, +inf): sum_j w_j f(y_j) approx int_0^inf f(y) dy.
    """
    M = 2 * ops.N
    w_cc = clenshaw_curtis_weights(M)
    pos = np.arange(1, ops.N)
    # Full interval [-1, 1] maps to (-inf, +inf); positive nodes carry the (0, +inf) half
    # after parity folding (since dy / dxi = 1 / s1).
    return (w_cc[pos] / ops.s1).astype(np.float64)




PolarAngularMap = Literal["folded", "kte_sinh", "direct_kte_sinh"]
PolarPhaseMode = Literal["origin_slope", "peak_vorticity"]

def r_to_rho(
    r_vals: np.ndarray | float,
    L_r: float,
    p_stretch: float = 3.0,
) -> np.ndarray:
    """
    Invert the power-stretched radial algebraic map
        r(rho) = L_r * (1 + rho) / (1 - rho)^p_stretch,   rho in [-1, 1)
    by bracketed Newton iteration on u = 1 - rho in (0, 2] to machine precision.
    """
    L = float(L_r)
    p = float(p_stretch)
    if L <= 0.0:
        raise ValueError(f"L_r must be positive, got {L}.")
    if p < 1.0:
        raise ValueError(f"p_stretch must be >= 1.0, got {p}.")

    r = np.asarray(r_vals, dtype=np.float64)
    scalar = r.ndim == 0
    r_arr = np.atleast_1d(r).astype(np.float64)
    if np.any(r_arr < 0.0):
        raise ValueError("Radial coordinate r must be non-negative.")

    rr = r_arr / L
    lo = np.full_like(r_arr, 1e-15, dtype=np.float64)
    hi = np.full_like(r_arr, 2.0, dtype=np.float64)
    u = np.where(
        r_arr <= 0.0,
        2.0,
        np.clip((2.0 / (rr + 2.0)) ** (1.0 / p), 1e-14, 2.0 - 1e-14),
    )

    for _ in range(64):
        u_p = u**p
        f = (2.0 - u) - rr * u_p
        lo = np.where(f > 0.0, u, lo)
        hi = np.where(f <= 0.0, u, hi)
        fp = -1.0 - p * rr * (u ** (p - 1.0))
        u_new = u - f / fp
        done = (f == 0.0) | (np.abs(u_new - u) < 1e-14)
        u_next = np.where(
            done,
            u_new,
            np.where((u_new > lo) & (u_new < hi), u_new, 0.5 * (lo + hi)),
        )
        if float(np.max(np.abs(u_next - u))) < 1e-15:
            u = u_next
            break
        u = u_next

    rho = np.where(r_arr <= 0.0, -1.0, np.where(np.isinf(r_arr), 1.0, 1.0 - u))
    return rho[0] if scalar else rho


def _barycentric_cheb_matrices(
    x_src: np.ndarray,
    x_eval: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build exact barycentric polynomial interpolation and 1st/2nd derivative
    matrices from arbitrary 1D Gauss-Lobatto nodes x_src to target points x_eval.
    """
    n = x_src.size
    m = x_eval.size
    w = np.ones(n, dtype=np.float64)
    w[0] = 0.5
    w[-1] = 0.5
    w[1::2] *= -1.0

    # Compute exact collocation differentiation matrices on source nodes so
    # coinciding evaluation points can reuse collocation rows directly.
    D1_src = cheb_diff_matrix(n)[1]
    D2_src = D1_src @ D1_src

    I_mat = np.zeros((m, n), dtype=np.float64)
    D1_mat = np.zeros((m, n), dtype=np.float64)
    D2_mat = np.zeros((m, n), dtype=np.float64)

    for i in range(m):
        xe = float(x_eval[i])
        diff = xe - x_src
        hit = np.where(np.abs(diff) < 1e-14)[0]
        if hit.size > 0:
            j0 = int(hit[0])
            I_mat[i, j0] = 1.0
            D1_mat[i, :] = D1_src[j0, :]
            D2_mat[i, :] = D2_src[j0, :]
            continue

        terms = w / diff
        s0 = float(np.sum(terms))
        I_mat[i, :] = terms / s0

        p_terms = -terms / diff
        s1 = float(np.sum(p_terms))
        D1_mat[i, :] = (p_terms - I_mat[i, :] * s1) / s0

        pp_terms = -2.0 * p_terms / diff
        s2 = float(np.sum(pp_terms))
        D2_mat[i, :] = (pp_terms - 2.0 * D1_mat[i, :] * s1 - I_mat[i, :] * s2) / s0

    return I_mat, D1_mat, D2_mat


@dataclass(frozen=True)
class PolarRadialOps:
    """
    64-bit Chebyshev radial operators on r in (0, +inf) via stretched algebraic map
        r(rho) = L_r * (1 + rho) / (1 - rho)^p_stretch,   rho in [-1, 1],
    where rho[0] = +1 -> r = inf and rho[-1] = -1 -> r = 0.
    """

    N_r: int
    L_r: float
    p_stretch: float
    nr_int: int
    rho: np.ndarray
    rho_int: np.ndarray
    r: np.ndarray
    Q: np.ndarray
    w_r: np.ndarray
    intr: np.ndarray
    act0: np.ndarray
    D_rho: np.ndarray
    D2_rho: np.ndarray
    drho_dr_full: np.ndarray
    d2rho_dr2_int: np.ndarray
    Dr_int: np.ndarray
    Dr_act0_to_int: np.ndarray
    Drr_int: np.ndarray
    Dr_origin: np.ndarray
    rDr_int: np.ndarray
    rDr_act0_to_int: np.ndarray
    Lpol_int: np.ndarray
    Lpol_act0_to_int: np.ndarray
    C_r_int: np.ndarray
    C_r_act0: np.ndarray


@dataclass(frozen=True)
class PolarAngularOps:
    """
    64-bit Chebyshev angular operators on phi in [0, pi/2]:
      - angular_map='folded': folded M = 2 * N_phi + 1 CGL nodes on [0, pi]
      - angular_map='direct_kte_sinh': direct N_phi + 1 CGL nodes on [0, pi/2]
        with Kosloff-Tal-Ezer + sinh axis-layer clustering.
    """

    N_phi: int
    M: int
    n_psi: int
    n_om: int
    n_h: int
    t_full: np.ndarray
    phi_full: np.ndarray
    phi_psi: np.ndarray
    phi_om: np.ndarray
    phi_h: np.ndarray
    D2_psi: np.ndarray
    D1_psi2h: np.ndarray
    D1_om: np.ndarray
    D1_om2h: np.ndarray
    D1_h: np.ndarray
    D1_h2o: np.ndarray
    C_p_om: np.ndarray
    C_p_h: np.ndarray
    C_p_psi: np.ndarray
    s_nodes: np.ndarray
    angular_map: PolarAngularMap = "folded"
    gamma: float = 0.0
    kte_alpha: float = 0.0


def build_polar_radial_ops(
    N_r: int,
    L_r: float,
    p_stretch: float = 3.0,
) -> PolarRadialOps:
    """Construct exact 64-bit stretched radial Chebyshev differential & quadrature operators."""
    if N_r < 6:
        raise ValueError(f"N_r must be >= 6, got {N_r}.")
    L = float(L_r)
    p = float(p_stretch)
    if L <= 0.0:
        raise ValueError(f"L_r must be positive, got {L}.")
    if p < 1.0:
        raise ValueError(f"p_stretch must be >= 1.0, got {p}.")

    rho, D_rho, D2_rho = cheb_diff_matrix(N_r)
    w_rho = clenshaw_curtis_weights(N_r)

    intr = np.arange(1, N_r - 1, dtype=int)
    act0 = np.arange(1, N_r, dtype=int)  # includes origin rho = -1 at index -1
    rho_int = rho[intr]
    one_m_rho = 1.0 - rho
    one_m_rho_int = one_m_rho[intr]
    Q_full = (p + 1.0) + (p - 1.0) * rho

    r_int = L * (1.0 + rho_int) / (one_m_rho_int**p)
    dr_drho_int = L * Q_full[intr] / (one_m_rho_int ** (p + 1.0))
    w_r = (w_rho[intr] * dr_drho_int).astype(np.float64)

    # Exact metric derivatives drho/dr and d^2 rho/dr^2
    drho_dr_full = (one_m_rho ** (p + 1.0)) / (L * Q_full)
    d2r_drho2_int = (
        L
        * (one_m_rho_int ** (-p - 2.0))
        * ((p - 1.0) * one_m_rho_int + (p + 1.0) * Q_full[intr])
    )
    d2rho_dr2_int = -d2r_drho2_int * (drho_dr_full[intr] ** 3)

    Dr_full = drho_dr_full[:, None] * D_rho
    Dr_int = Dr_full[np.ix_(intr, intr)].astype(np.float64)
    Dr_act0_to_int = Dr_full[np.ix_(intr, act0)].astype(np.float64)
    Dr_origin = Dr_full[-1, intr].astype(np.float64)
    Drr_int = (
        (drho_dr_full[intr, None] ** 2) * D2_rho[np.ix_(intr, intr)]
        + d2rho_dr2_int[:, None] * D_rho[np.ix_(intr, intr)]
    ).astype(np.float64)

    # Exact bounded O(1) radial scaling operator g(rho) = (1 - rho^2) / Q(rho) for r d/dr
    g = (1.0 - rho**2) / Q_full
    gp = (-2.0 * rho * Q_full - (1.0 - rho**2) * (p - 1.0)) / (Q_full**2)
    rDr_full = g[:, None] * D_rho
    Lpol_full = (g[:, None] ** 2) * D2_rho + (g * gp)[:, None] * D_rho

    # Radial DCT-I matrix for modal tail ratio on interior nodes
    n_r = N_r - 1
    jr = np.arange(N_r, dtype=np.float64)
    mr = np.arange(N_r, dtype=np.float64)
    cr = np.ones(N_r, dtype=np.float64)
    cr[0] = 2.0
    cr[-1] = 2.0
    C_r_full = (
        (2.0 / float(n_r))
        * (1.0 / cr[:, None])
        * (1.0 / cr[None, :])
        * np.cos(np.pi * np.outer(mr, jr) / float(n_r))
    )
    C_r_int = C_r_full[:, intr].astype(np.float64)
    C_r_act0 = C_r_full[:, act0].astype(np.float64)

    return PolarRadialOps(
        N_r=N_r,
        L_r=L,
        p_stretch=p,
        nr_int=N_r - 2,
        rho=rho.astype(np.float64),
        rho_int=rho_int.astype(np.float64),
        r=r_int.astype(np.float64),
        Q=Q_full.astype(np.float64),
        w_r=w_r,
        intr=intr,
        act0=act0,
        D_rho=D_rho.astype(np.float64),
        D2_rho=D2_rho.astype(np.float64),
        drho_dr_full=drho_dr_full.astype(np.float64),
        d2rho_dr2_int=d2rho_dr2_int.astype(np.float64),
        Dr_int=Dr_int,
        Dr_act0_to_int=Dr_act0_to_int,
        Drr_int=Drr_int,
        Dr_origin=Dr_origin,
        rDr_int=rDr_full[np.ix_(intr, intr)].astype(np.float64),
        rDr_act0_to_int=rDr_full[np.ix_(intr, act0)].astype(np.float64),
        Lpol_int=Lpol_full[np.ix_(intr, intr)].astype(np.float64),
        Lpol_act0_to_int=Lpol_full[np.ix_(intr, act0)].astype(np.float64),
        C_r_int=C_r_int,
        C_r_act0=C_r_act0,
    )


def _kte_sinh_phi_and_metrics(
    s_vals: np.ndarray,
    gamma: float,
    kte_alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Smooth Kosloff-Tal-Ezer + sinh angular map from s in [-1, 1] (s=+1 -> phi=0,
    s=-1 -> phi=pi/2), clustering smoothly near symmetry axis phi=pi/2:
        s_tilde = arcsin(alpha * s) / arcsin(alpha),
        theta   = (pi / 2) * sinh(gamma * (1 + s_tilde) / 2) / sinh(gamma),
        phi     = pi / 2 - theta.
    Returns (phi, ds_dphi, d2s_dphi2).
    """
    s = np.asarray(s_vals, dtype=np.float64)
    gam = float(gamma)
    alp = float(kte_alpha)
    if alp > 1e-12:
        as_a = float(np.arcsin(alp))
        st = np.arcsin(alp * s) / as_a
        sq = np.sqrt(1.0 - (alp * s) ** 2)
        dst_ds = alp / (as_a * sq)
        d2st_ds2 = (alp**3) * s / (as_a * (sq**3))
    else:
        st = s.copy()
        dst_ds = np.ones_like(s, dtype=np.float64)
        d2st_ds2 = np.zeros_like(s, dtype=np.float64)

    v = 0.5 * (1.0 + st)
    if abs(gam) > 1e-12:
        shg = float(np.sinh(gam))
        theta = (0.5 * np.pi) * np.sinh(gam * v) / shg
        dth_dv = (0.5 * np.pi * gam) * np.cosh(gam * v) / shg
        d2th_dv2 = (0.5 * np.pi * gam * gam) * np.sinh(gam * v) / shg
    else:
        theta = (0.5 * np.pi) * v
        dth_dv = np.full_like(v, 0.5 * np.pi, dtype=np.float64)
        d2th_dv2 = np.zeros_like(v, dtype=np.float64)

    phi = (0.5 * np.pi - theta).astype(np.float64)
    dphi_dst = -0.5 * dth_dv
    d2phi_dst2 = -0.25 * d2th_dv2
    dphi_ds = dphi_dst * dst_ds
    d2phi_ds2 = d2phi_dst2 * (dst_ds**2) + dphi_dst * d2st_ds2

    ds_dphi = (1.0 / dphi_ds).astype(np.float64)
    d2s_dphi2 = (-d2phi_ds2 * (ds_dphi**3)).astype(np.float64)
    return phi, ds_dphi, d2s_dphi2


def phi_to_s(
    phi_vals: np.ndarray | float,
    gamma: float = 0.0,
    kte_alpha: float = 0.0,
) -> np.ndarray:
    """Invert the direct KTE + sinh angular map from phi in [0, pi/2] to s in [-1, 1]."""
    phi_arr = np.asarray(phi_vals, dtype=np.float64)
    gam = float(gamma)
    alp = float(kte_alpha)
    theta = 0.5 * np.pi - phi_arr
    if abs(gam) > 1e-12:
        v = np.arcsinh((2.0 / np.pi) * theta * float(np.sinh(gam))) / gam
    else:
        v = (2.0 / np.pi) * theta
    st = 2.0 * v - 1.0
    if alp > 1e-12:
        s_out = np.sin(st * float(np.arcsin(alp))) / alp
    else:
        s_out = st
    return np.clip(s_out, -1.0, 1.0).astype(np.float64)


def build_polar_angular_ops(
    N_phi: int,
    *,
    angular_map: PolarAngularMap = "folded",
    gamma: float = 0.0,
    kte_alpha: float = 0.0,
) -> PolarAngularOps:
    """
    Construct 64-bit Chebyshev angular operators on phi in [0, pi/2]:
      - angular_map='folded': parity-folded M = 2 * N_phi + 1 CGL nodes on [0, pi]
      - angular_map='direct_kte_sinh': direct N_phi + 1 CGL nodes on [0, pi/2]
        with KTE + sinh clustering near phi = pi/2.
    """
    if N_phi < 4:
        raise ValueError(f"N_phi must be >= 4, got {N_phi}.")
    if angular_map not in ("folded", "direct_kte_sinh"):
        raise ValueError(f"Unknown angular_map: {angular_map}")
    gam = float(gamma)
    alp = float(kte_alpha)
    if gam < 0.0:
        raise ValueError(f"angular_gamma must be >= 0, got {gam}.")
    if not (0.0 <= alp < 1.0):
        raise ValueError(f"angular_kte_alpha must be in [0, 1), got {alp}.")

    if angular_map == "direct_kte_sinh":
        s_nodes, Ds, D2s = cheb_diff_matrix(N_phi + 1)
        phi_h, ds_dphi, d2s_dphi2 = _kte_sinh_phi_and_metrics(s_nodes, gam, alp)
        D1_full = (ds_dphi[:, None] * Ds).astype(np.float64)
        D2_full = ((ds_dphi[:, None] ** 2) * D2s + d2s_dphi2[:, None] * Ds).astype(np.float64)

        idx_psi = np.arange(1, N_phi, dtype=int)
        n_p = N_phi
        jp = np.arange(N_phi + 1, dtype=np.float64)
        mp = np.arange(N_phi + 1, dtype=np.float64)
        cp = np.ones(N_phi + 1, dtype=np.float64)
        cp[0] = 2.0
        cp[-1] = 2.0
        C_p_full = (
            (2.0 / float(n_p))
            * (1.0 / cp[:, None])
            * (1.0 / cp[None, :])
            * np.cos(np.pi * np.outer(mp, jp) / float(n_p))
        )
        return PolarAngularOps(
            N_phi=N_phi,
            M=N_phi + 1,
            n_psi=N_phi - 1,
            n_om=N_phi,
            n_h=N_phi + 1,
            t_full=s_nodes.astype(np.float64),
            phi_full=phi_h.astype(np.float64),
            phi_psi=phi_h[idx_psi].astype(np.float64),
            phi_om=phi_h[:-1].astype(np.float64),
            phi_h=phi_h.astype(np.float64),
            D2_psi=D2_full[np.ix_(idx_psi, idx_psi)].astype(np.float64),
            D1_psi2h=D1_full[:, 1:-1].astype(np.float64),
            D1_om=D1_full[:-1, :-1].astype(np.float64),
            D1_om2h=D1_full[:, :-1].astype(np.float64),
            D1_h=D1_full.astype(np.float64),
            D1_h2o=D1_full[:-1, :].astype(np.float64),
            C_p_om=C_p_full[:, :-1].astype(np.float64),
            C_p_h=C_p_full.astype(np.float64),
            C_p_psi=C_p_full[:, 1:-1].astype(np.float64),
            s_nodes=s_nodes.astype(np.float64),
            angular_map="direct_kte_sinh",
            gamma=gam,
            kte_alpha=alp,
        )

    M = 2 * N_phi + 1
    t_full, Dt, D2t = cheb_diff_matrix(M)
    phi_full = 0.5 * np.pi * (1.0 - t_full)
    D1_f = -(2.0 / np.pi) * Dt
    D2_f = (4.0 / (np.pi**2)) * D2t

    idx_psi = np.arange(1, N_phi, dtype=int)
    idx_om = np.arange(0, N_phi, dtype=int)
    idx_h = np.arange(0, N_phi + 1, dtype=int)

    mir_psi = M - 1 - idx_psi
    mir_om = M - 1 - idx_om
    mir_h_int = M - 1 - idx_h[:-1]

    D2_psi = (D2_f[np.ix_(idx_psi, idx_psi)] - D2_f[np.ix_(idx_psi, mir_psi)]).astype(np.float64)
    D1_psi2h = (D1_f[np.ix_(idx_h, idx_psi)] - D1_f[np.ix_(idx_h, mir_psi)]).astype(np.float64)
    D1_om = (D1_f[np.ix_(idx_om, idx_om)] - D1_f[np.ix_(idx_om, mir_om)]).astype(np.float64)
    D1_om2h = (D1_f[np.ix_(idx_h, idx_om)] - D1_f[np.ix_(idx_h, mir_om)]).astype(np.float64)

    D1_h = D1_f[np.ix_(idx_h, idx_h)].copy()
    D1_h[:, :-1] += D1_f[np.ix_(idx_h, mir_h_int)]
    D1_h = D1_h.astype(np.float64)
    D1_h2o = D1_h[:N_phi, :].copy()

    # Angular DCT-I matrices on [0, pi] folded for odd (Omega, Xi, Phi) and even (H) parities
    n_p = M - 1
    jp = np.arange(M, dtype=np.float64)
    mp = np.arange(M, dtype=np.float64)
    cp = np.ones(M, dtype=np.float64)
    cp[0] = 2.0
    cp[-1] = 2.0
    C_p_f = (
        (2.0 / float(n_p))
        * (1.0 / cp[:, None])
        * (1.0 / cp[None, :])
        * np.cos(np.pi * np.outer(mp, jp) / float(n_p))
    )
    C_p_om = (C_p_f[:, idx_om] - C_p_f[:, mir_om])[1::2, :].astype(np.float64)
    C_p_psi = (C_p_f[:, idx_psi] - C_p_f[:, mir_psi])[1::2, :].astype(np.float64)
    C_p_h_full = C_p_f[:, idx_h].copy()
    C_p_h_full[:, :-1] += C_p_f[:, mir_h_int]
    C_p_h = C_p_h_full[0::2, :].astype(np.float64)

    return PolarAngularOps(
        N_phi=N_phi,
        M=M,
        n_psi=N_phi - 1,
        n_om=N_phi,
        n_h=N_phi + 1,
        t_full=t_full.astype(np.float64),
        phi_full=phi_full.astype(np.float64),
        phi_psi=phi_full[idx_psi].astype(np.float64),
        phi_om=phi_full[idx_om].astype(np.float64),
        phi_h=phi_full[idx_h].astype(np.float64),
        D2_psi=D2_psi,
        D1_psi2h=D1_psi2h,
        D1_om=D1_om,
        D1_om2h=D1_om2h,
        D1_h=D1_h,
        D1_h2o=D1_h2o,
        C_p_om=C_p_om,
        C_p_h=C_p_h,
        C_p_psi=C_p_psi,
        s_nodes=t_full.astype(np.float64),
        angular_map="folded",
        gamma=0.0,
        kte_alpha=0.0,
    )



def _graded_phi_and_metrics(
    s_vals: np.ndarray,
    beta: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Graded wall-clustering map from s in [-1, 1] (s=+1 -> phi=0, s=-1 -> phi=pi/2):
        eta(s) = (1 - s) / 2 in [0, 1],
        phi(s) = (pi / 2) * eta^beta,
        dphi/ds = -(pi * beta / 4) * eta^(beta - 1).
    Returns (phi, ds_dphi, d2s_dphi2) safely masking exact endpoint eta = 0 (phi = 0).
    """
    s = np.asarray(s_vals, dtype=np.float64)
    b = float(beta)
    eta = 0.5 * (1.0 - s)
    phi = (0.5 * np.pi) * (eta**b)

    ds_dphi = np.zeros_like(s, dtype=np.float64)
    d2s_dphi2 = np.zeros_like(s, dtype=np.float64)
    pos = eta > 0.0
    ep = eta[pos]
    dphi_ds_pos = -(0.25 * np.pi * b) * (ep ** (b - 1.0))
    d2phi_ds2_pos = (0.125 * np.pi * b * (b - 1.0)) * (ep ** (b - 2.0)) if b != 1.0 else np.zeros_like(ep)
    ds_p = 1.0 / dphi_ds_pos
    ds_dphi[pos] = ds_p
    d2s_dphi2[pos] = -d2phi_ds2_pos * (ds_p**3)
    return phi.astype(np.float64), ds_dphi, d2s_dphi2


def phi_to_s_graded(phi_vals: np.ndarray | float, beta: float) -> np.ndarray:
    """Invert graded map phi(s) = (pi/2) * ((1-s)/2)^beta from phi in [0, pi/2] to s in [-1, 1]."""
    p_arr = np.asarray(phi_vals, dtype=np.float64)
    b = float(beta)
    eta = np.clip((2.0 / np.pi) * np.maximum(p_arr, 0.0), 0.0, 1.0) ** (1.0 / b)
    return np.clip(1.0 - 2.0 * eta, -1.0, 1.0).astype(np.float64)


def _graded_wall_dphi_from_dirichlet(phi_h: np.ndarray, n_pts: int = 6) -> np.ndarray:
    """
    Exact local O(1)-conditioned Lagrange weights for d_phi Psi|_{phi=0} from interior
    nodes phi_psi = phi_h[1:-1], using g(phi) = Psi(phi) / phi on the first n_pts nodes j=1..n_pts:
        Psi'(0) = g(0) = sum_{j=1}^{n_pts} L_j(0) * (Psi_j / phi_j).
    Returns dense row vector of length n_psi = len(phi_h) - 2.
    """
    n_psi = phi_h.size - 2
    k = min(int(n_pts), n_psi)
    x_sub = phi_h[1 : 1 + k].astype(np.float64)
    row = np.zeros(n_psi, dtype=np.float64)
    for j in range(k):
        num = 1.0
        den = 1.0
        xj = x_sub[j]
        for m in range(k):
            if m != j:
                num *= -x_sub[m]
                den *= xj - x_sub[m]
        row[j] = (num / den) / xj
    return row


def build_graded_angular_ops(
    N_phi: int,
    beta: float = 3.0,
) -> PolarAngularOps:
    """
    Construct 64-bit Chebyshev angular operators on phi(eta) = (pi/2) * eta^beta
    with eta = (1 - s) / 2 in [0, 1], clustering densely at the solid wall phi = 0
    to resolve the hypodissipative phi^{2 alpha} thermal boundary layer.
    """
    if N_phi < 8:
        raise ValueError(f"N_phi must be >= 8 for graded wall operators, got {N_phi}.")
    b = float(beta)
    if b < 1.0:
        raise ValueError(f"Graded exponent beta must be >= 1.0, got {b}.")

    s_nodes, Ds, D2s = cheb_diff_matrix(N_phi + 1)
    phi_h, ds_dphi, d2s_dphi2 = _graded_phi_and_metrics(s_nodes, b)

    D1_full = (ds_dphi[:, None] * Ds).astype(np.float64)
    D2_full = ((ds_dphi[:, None] ** 2) * D2s + d2s_dphi2[:, None] * Ds).astype(np.float64)

    # At wall s=+1 (row 0, phi=0): ds/dphi is singular (infinite) ONLY if acting on O(phi) odd fields;
    # for X-odd Omega / Xi, d_phi|_{phi=0} = 0 identically; for H, row 0 is multiplied by sin(phi)=0
    # in gradients and uphi_t(r, 0) = 0 in advection. For Psi (dirichlet odd), replace D1_psi2h[0,:]
    # by exact regularized 6-node local Lagrange formula for Psi(phi)/phi at phi=0!
    D1_full[0, :] = 0.0
    D2_full[0, :] = 0.0

    idx_psi = np.arange(1, N_phi, dtype=int)
    D1_psi2h = D1_full[:, 1:-1].copy()
    D1_psi2h[0, :] = _graded_wall_dphi_from_dirichlet(phi_h, n_pts=6)

    n_p = N_phi
    jp = np.arange(N_phi + 1, dtype=np.float64)
    mp = np.arange(N_phi + 1, dtype=np.float64)
    cp = np.ones(N_phi + 1, dtype=np.float64)
    cp[0] = 2.0
    cp[-1] = 2.0
    C_p_full = (
        (2.0 / float(n_p))
        * (1.0 / cp[:, None])
        * (1.0 / cp[None, :])
        * np.cos(np.pi * np.outer(mp, jp) / float(n_p))
    )

    return PolarAngularOps(
        N_phi=N_phi,
        M=N_phi + 1,
        n_psi=N_phi - 1,
        n_om=N_phi,
        n_h=N_phi + 1,
        t_full=s_nodes.astype(np.float64),
        phi_full=phi_h.astype(np.float64),
        phi_psi=phi_h[idx_psi].astype(np.float64),
        phi_om=phi_h[:-1].astype(np.float64),
        phi_h=phi_h.astype(np.float64),
        D2_psi=D2_full[np.ix_(idx_psi, idx_psi)].astype(np.float64),
        D1_psi2h=D1_psi2h.astype(np.float64),
        D1_om=D1_full[:-1, :-1].astype(np.float64),
        D1_om2h=D1_full[:, :-1].astype(np.float64),
        D1_h=D1_full.astype(np.float64),
        D1_h2o=D1_full[:-1, :].astype(np.float64),
        C_p_om=C_p_full[:, :-1].astype(np.float64),
        C_p_h=C_p_full.astype(np.float64),
        C_p_psi=C_p_full[:, 1:-1].astype(np.float64),
        s_nodes=s_nodes.astype(np.float64),
        angular_map="direct_kte_sinh",  # sentinel for interface compatibility
        gamma=b,
        kte_alpha=0.0,
    )



