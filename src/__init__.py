"""1D viscous and hypodissipative gCLM solvers, spectral operators, and 64-digit Arb Banach-space CAP."""

from .continuation_fgmres import (
    STRICT_RESIDUAL_TOL,
    ContinuationPoint,
    NewtonResult,
    complex_step_jacobian,
    damped_newton_solve,
    pseudo_arclength_continue,
    validate_tol,
)
from .fractional_operators import (
    FourierSine1DReference,
    FractionalLaplacian1DRational,
    HypodissipativeGCLMSolver,
)
from .gclm_1d_banach_cap import (
    AnalyticCorePsiBar,
    CAPCertificationResult,
    FourierSineIntegralGCLM,
    RationalTrigGCLM,
    rigorous_C_quad_arb,
)
from .io_provenance import get_code_provenance, save_run_artifacts
from .spectral_maps import (
    RationalHilbertBasis,
    assert_core_dtype,
    assert_float64,
)

__all__ = [
    "STRICT_RESIDUAL_TOL",
    "AnalyticCorePsiBar",
    "CAPCertificationResult",
    "ContinuationPoint",
    "FourierSine1DReference",
    "FourierSineIntegralGCLM",
    "FractionalLaplacian1DRational",
    "HypodissipativeGCLMSolver",
    "NewtonResult",
    "RationalHilbertBasis",
    "RationalTrigGCLM",
    "assert_core_dtype",
    "assert_float64",
    "complex_step_jacobian",
    "damped_newton_solve",
    "get_code_provenance",
    "pseudo_arclength_continue",
    "rigorous_C_quad_arb",
    "save_run_artifacts",
    "validate_tol",
]
