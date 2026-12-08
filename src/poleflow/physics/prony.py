r"""AAA rational approximation of sampled data, and the poles of the interpolant.

Used by the label bank (:mod:`poleflow.data.label_bank`): the pole labels of a
smooth spectrum start from the poles AAA finds for its resolvent, and the
tolerance decides how many there are.
"""

from __future__ import annotations


import numpy as np


__all__ = ["aaa_poles"]


def aaa_poles(
    z: np.ndarray,
    f: np.ndarray,
    tol: float,
    max_terms: int = 40,
    sigma: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    r"""AAA rational approximation; returns the interpolant's poles.

    Standard greedy AAA (Nakatsukasa, Sete & Trefethen): add the sample of
    largest residual as a support point, get barycentric weights from the
    smallest singular vector of the Loewner matrix, stop when the residual
    falls below ``tol`` -- the noise floor, which is what makes the *rank*
    (and hence the pole count) data-determined.  Poles are the finite
    generalised eigenvalues of the barycentric pencil.
    """
    z = np.asarray(z, complex)
    f = np.asarray(f, complex)
    # Per-point noise weighting: an unweighted absolute stopping rule grants
    # the quietest samples up to tol/sigma_j ~ 13 sigma of slack (measured),
    # under-resolving the rank the data actually supports.  With sigma given,
    # residuals are measured in units of each point's own noise and ``tol``
    # is in sigma units.
    wgt = (1.0 / np.maximum(np.asarray(sigma, float), 1e-300)
           if sigma is not None else np.ones(f.size))
    M = z.size
    mask = np.ones(M, bool)
    support: list[int] = []
    R = np.full(M, f.mean(), complex)
    w = np.array([1.0 + 0j])

    for _ in range(min(max_terms, M - 2)):
        j = int(np.argmax(np.abs(f - R) * wgt * mask))
        support.append(j)
        mask[j] = False
        zs, fs = z[support], f[support]
        # Loewner matrix on the remaining samples
        zi, fi = z[mask], f[mask]
        C = 1.0 / (zi[:, None] - zs[None, :])
        A = fi[:, None] * C - C * fs[None, :]
        _, _, Vh = np.linalg.svd(A)
        w = Vh[-1].conj()
        num = C @ (w * fs)
        den = C @ w
        R = np.full(M, np.nan, complex)
        R[mask] = num / den
        R[support] = f[support]
        err = np.max(np.abs(f[mask] - R[mask]) * wgt[mask]) \
            if mask.any() else 0.0
        if err < tol:
            break

    zs = z[support]
    m = zs.size
    # generalized eigenvalue pencil for the barycentric poles
    B = np.eye(m + 1, dtype=complex)
    B[0, 0] = 0.0
    E = np.zeros((m + 1, m + 1), dtype=complex)
    E[0, 1:] = w
    E[1:, 0] = 1.0
    E[1:, 1:] = np.diag(zs)
    from scipy.linalg import eig
    ev = eig(E, B, right=False)
    poles = ev[np.isfinite(ev)]
    return poles, m
