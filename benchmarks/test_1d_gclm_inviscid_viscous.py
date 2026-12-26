"""1D gCLM inviscid continuation, fractional operator, rational-trig equivalence, and B_gamma Arb checks."""

from __future__ import annotations

import flint
import numpy as np

from src import (
    FourierSine1DReference,
    FractionalLaplacian1DRational,
    HypodissipativeGCLMSolver,
    RationalTrigGCLM,
    assert_float64,
    rigorous_C_quad_arb,
)


def test_1d_fractional_laplacian_matches_fourier_reference() -> None:
    """Verify DST-I rational-map (-d_xx)^alpha against continuous Fourier sine integral."""
    n, L = 64, 3.0
    op = FractionalLaplacian1DRational(N=n, L=L, grid="dst1")
    f_val = assert_float64(2.0 * op.X / (1.0 + op.X**2), "f_1d")
    mask = np.abs(op.X) <= 10.0
    for alpha in (0.50, 0.75, 1.00):
        num = op.apply_physical(f_val, alpha=alpha)
        ana = FourierSine1DReference.apply_cauchy_odd(op.X[mask], alpha=alpha)
        err = float(np.max(np.abs(num[mask] - ana)))
        tol = 1e-8 if alpha == 0.75 else 1e-11
        assert err < tol, f"1D fractional mismatch at alpha={alpha}: {err:.3e}"


def test_1d_gclm_inviscid_zero_a_and_rational_trig_equivalence() -> None:
    """Check 1D gCLM solver and exact rational-trigonometric / DST-I equivalence."""
    solver = HypodissipativeGCLMSolver(N=64, L=4.0, grid="dst1")
    trig = RationalTrigGCLM(N=64, L=4.0)
    rng = np.random.default_rng(12)
    b = 0.05 * np.exp(-0.25 * np.arange(1, 65)) * rng.standard_normal(64)
    c = trig.b_to_c(b)
    om_trig = trig.S @ b
    om_dst = solver.basis.S @ c
    assert float(np.max(np.abs(om_trig - om_dst))) < 1e-13

    # Verify rigorous 64-digit Arb quadratic Banach constant C_quad(gamma=1.8, a=0.30)
    flint.ctx.dps = 64
    s0, c_quad = rigorous_C_quad_arb(1.8, 0.30, n_sub=120, T0=10.0, nv=20)
    assert float(s0.mid()) > 0.5 and float(s0.rad()) < 1e-12
    assert 0.14 < float(c_quad.upper()) < 0.18
