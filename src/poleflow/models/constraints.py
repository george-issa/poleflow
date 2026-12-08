r"""The width floor of a pole and the norm of the data.

Why the width floor is a constant in dimensionless units
--------------------------------------------------------
The finest structure recoverable from data on :math:`\tau \in [0,\beta]` is set
by the first Matsubara frequency :math:`\omega_0 = \pi/\beta`, i.e.
:math:`\tilde\nu_0 = \pi` after the dimensionless reduction.  A pole with
:math:`\tilde\gamma \ll \pi` is narrower than anything the data can resolve, and
sharpening it further only fits noise while driving
:math:`\max_\omega A_p = a_p/\pi\gamma_p` to infinity.  The floor
:math:`\tilde\gamma_{\min} = 0.1\pi` is therefore a *physical* statement about
resolution, and it is the same number at every :math:`\beta` -- which is only
true because the network works in dimensionless units.
"""

from __future__ import annotations


import torch

from ..physics.kernel import MATSUBARA_NU0

__all__ = ["DEFAULT_GAMMA_MIN", "spectral_norm_from_greens"]

#: Width floor in dimensionless units: one tenth of the first Matsubara frequency.
DEFAULT_GAMMA_MIN: float = 0.1 * MATSUBARA_NU0


def spectral_norm_from_greens(
    G: torch.Tensor,
    includes_endpoints: bool = True,
    fallback: float = 1.0,
) -> torch.Tensor:
    r"""Read :math:`N = \int A\,d\omega` off the data as :math:`G(0) + G(\beta)`.

    This is exact for the fermionic anticommutator sum rule and requires no
    fitting.  It is the single quantity that carries the overall scale, which is
    why removing it from the encoder's input (and re-applying it to the weights
    of the poles) makes the estimator exactly 1-homogeneous:

    .. math:: A[cG] = c\,A[G] \quad\text{for all } c,
              \qquad\text{in particular } A[0] = 0 .

    Parameters
    ----------
    G
        ``(B, L)`` Green's function on an ascending grid.
    includes_endpoints
        Whether ``G[:, 0]`` is :math:`\tau=0` and ``G[:, -1]`` is
        :math:`\tau=\beta`.  If ``False`` the sum rule is not directly readable
        and ``fallback`` is used (1 for a fermionic single-particle
        :math:`G`); the homogeneity property is then lost, so prefer supplying
        endpoint-inclusive data.
    """
    if includes_endpoints:
        return G[:, 0] + G[:, -1]
    return torch.full((G.shape[0],), float(fallback), dtype=G.dtype, device=G.device)
