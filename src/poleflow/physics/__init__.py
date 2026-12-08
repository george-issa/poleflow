"""Exact physics of the analytic-continuation problem: kernel, pole algebra, forward map."""

from .kernel import (
    MATSUBARA_NU0,
    fermi_kernel,
    to_dimensionless,
)
from .forward import (
    PoleGreens,
    SpectralQuadrature,
    greens_matsubara,
    matsubara_from_tau,
)
from .poles import (
    PoleSet,
    cumulative_from_poles,
    line_density,
    spectral_from_poles,
)
from .lsq import LMInfo, lm_solve, rowwise_jacobian
from .positivity import PositivityReport, certify
from .prony import aaa_poles

__all__ = [
    "MATSUBARA_NU0",
    "fermi_kernel",
    "to_dimensionless",
    "PoleSet",
    "spectral_from_poles",
    "cumulative_from_poles",
    "line_density",
    "SpectralQuadrature",
    "PoleGreens",
    "greens_matsubara",
    "matsubara_from_tau",
    "PositivityReport",
    "certify",
    "aaa_poles",
    "lm_solve",
    "rowwise_jacobian",
    "LMInfo",
]
