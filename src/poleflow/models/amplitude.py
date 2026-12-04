r"""Pole sets that cannot go negative: the amplitude form.

A sum of poles with free residues can dip below zero.  Write the spectrum
instead as the squared modulus of a sum of simple poles,

.. math::
    A(\omega) = |\varphi(\omega)|^2,\qquad
    \varphi(\omega) = \sum_p \frac{c_p}{\omega - E_p},\qquad
    E_p = \varepsilon_p - i\gamma_p ,

with complex amplitudes :math:`c_p`.  It is non-negative whatever the
amplitudes are, and it is still a sum of the same poles: with the overlap
matrix :math:`M_{pq} = -2\pi i / (E_p - \bar E_q)` (positive definite) the
residues are

.. math::
    r_p = a_p + i b_p = c_p \sum_q M_{pq}\,\bar c_q ,\qquad
    \int A\,d\omega = \sum_p a_p = c^{\mathsf T} M \bar c ,

so the forward map, the window weights and the report need nothing new.
Every non-negative spectrum with these poles has such amplitudes
(:func:`amplitudes_from_poles`), so nothing positive is lost.

The amplitudes of a spectrum are not unique: the numerator of
:math:`\varphi` has up to :math:`P - 1` roots, each of which may be
reflected through the real axis without changing :math:`|\varphi|^2`
(:math:`2^{P-1}` amplitude sets, 2048 for 12 poles), and a common phase is
free.  :func:`amplitudes_from_poles` takes the roots in the lower half
plane, where the poles are.  That is why the form is used here in the fit
stage only, and not as what the flow is trained to draw.

With ``tail = k`` the amplitudes are projected onto :math:`\sum_p c_p E_p^j
= 0` for :math:`j < k`.  The spectrum then falls off as
:math:`\omega^{-2(k+1)}` and its moments up to the :math:`2k`-th exist
(:math:`\mu_n = \sum_p r_p E_p^n`, real); already for ``k = 1`` a single
Lorentzian is excluded.

Zero-width lines stay what they are: a position and a positive weight next
to :math:`|\varphi|^2`.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from ..physics.poles import PoleSet

__all__ = ["AmplitudeCoords", "PositiveForm", "amplitudes_from_poles", "nearest_amplitudes"]


#: A dip between two real zeros is closed with a zero half way between them and this share of
#: half the dip's width below the real axis.  With the zero on the axis itself the spectrum would
#: touch zero there, and a fit cannot lift it off to first order: to first order in a move of
#: the zero off the axis the spectrum does not change.  Measured on ACT100 with narrow peaks at
#: error bars of 1e-4 with the zero on the axis: the fit that follows ended at the data for 0.15
#: and 0.29 of the samples of two tests after 40 iterations.
LIFT = 0.5


def _isolated(gamma: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Amplitudes of poles that do not overlap: ``|c|^2 pi / gamma = a``."""
    floor = 1e-4 * max(float(np.abs(a).sum()), 1e-300)
    return np.sqrt(np.maximum(a, floor) * gamma / math.pi).astype(complex)


def amplitudes_from_poles(eps, gamma, a, b) -> np.ndarray:
    r"""Amplitudes ``c`` (complex, one per pole) of the pole set ``(eps, gamma, a, b)``.

    One pole set, all widths positive.  Where its spectrum is non-negative
    the result reproduces it: the zeros of :math:`A` in the complex plane
    come in conjugate pairs, the numerator of :math:`\varphi` takes the one
    of each pair in the lower half plane, and the amplitudes are the
    residues of :math:`\varphi`.  Where the spectrum dips below zero it has
    real zeros either side of the dip; the two are replaced by one zero
    half way between them and a little below the real axis (:data:`LIFT`),
    and a dip that reaches to infinity loses the zero that bounds it.  The
    result is then the nearby positive spectrum without the dips, scaled
    to the same weight.

    The zeros are eigenvalues of a matrix pencil built from the poles and
    residues, so no polynomial coefficients are formed.
    """
    from scipy.linalg import eigvals

    eps, gamma, a, b = (np.asarray(v, float).reshape(-1) for v in (eps, gamma, a, b))
    n = eps.size
    weight = float(a.sum())
    if n == 0:
        return np.zeros(0, complex)
    if n == 1 or weight <= 0:
        return _isolated(gamma, a)
    E = eps - 1j * gamma
    r = a + 1j * b
    # A(w) = sum_j rho_j / (w - p_j) over the poles and their conjugates
    p = np.concatenate([E, E.conj()])
    rho = (0.5j / math.pi) * np.concatenate([r, -r.conj()])
    m = p.size
    top = np.zeros((m + 1, m + 1), complex)
    top[0, 1:] = rho
    top[1:, 0] = 1.0
    top[1:, 1:] = np.diag(p)
    right = np.eye(m + 1, dtype=complex)
    right[0, 0] = 0.0
    with np.errstate(all="ignore"):
        z = eigvals(top, right)
    reach = 1e3 * (float(np.abs(E).max()) + 1.0)
    z = z[np.isfinite(z) & (np.abs(z) < reach)]
    small = 1e-7 * (np.abs(z) + float(gamma.min()))
    zeros = list(z[z.imag < -small])
    real = np.sort(z[np.abs(z.imag) <= small].real)

    def spectrum(w):
        d = w - eps
        return float(((a * gamma - b * d) / (d * d + gamma * gamma)).sum())

    k = real.size
    if k:
        at = np.concatenate([[real[0] - 0.5 * max(1.0, abs(real[0]))], 0.5 * (real[1:] + real[:-1]),
                             [real[-1] + 0.5 * max(1.0, abs(real[-1]))]])
        sign = np.array([spectrum(w) for w in at])          # sign[i]: between real[i-1] and real[i]
        i = 0
        if sign[0] < 0:                                     # negative out to -infinity
            i = 1
        touch = 1j * LIFT * float(gamma.min())              # for a zero on the real axis as it is
        while i < k:
            if i == k - 1:
                if sign[k] >= 0:                            # a double zero found once
                    zeros.append(real[i] - touch)
                i += 1                                      # else: negative out to +infinity
            elif sign[i + 1] < 0:                           # a dip between two zeros
                zeros.append(0.5 * (real[i] + real[i + 1]) - 0.5j * LIFT * (real[i + 1] - real[i]))
                i += 2
            else:
                zeros.append(real[i] - touch)
                i += 1
    zeros = np.asarray(zeros, complex)
    if zeros.size > n - 1:
        zeros = zeros[np.argsort(np.abs(zeros))[: n - 1]]
    with np.errstate(all="ignore"):
        diff = E[:, None] - E[None, :]
        np.fill_diagonal(diff, 1.0)
        logc = (np.log(E[:, None] - zeros[None, :]).sum(1) if zeros.size else 0.0) - np.log(diff).sum(1)
        c = np.exp(logc - np.max(np.real(logc)))
        M = -2j * math.pi / (E[:, None] - E.conj()[None, :])
        w = float((c @ M @ c.conj()).real)
    if not np.all(np.isfinite(c)) or not w > 0:
        return _isolated(gamma, a)
    return c * math.sqrt(weight / w)


def nearest_amplitudes(eps, gamma, a, b, c0=None, iters: int = 80, nodes: int = 61,
                       reach: float = 10.0) -> np.ndarray:
    r"""Amplitudes on the poles ``(eps, gamma)`` whose spectrum is nearest to that of the pole set.

    Least squares in the spectrum: the integral over frequency of
    :math:`(|\varphi|^2 - \max(A, 0))^2`, with the clipped spectrum scaled to
    the weight of the set.  The poles stay where they are, so this is the
    positive spectrum on these poles that is closest to the one with the
    dips cut off, where :func:`amplitudes_from_poles` closes each dip by
    moving zeros and can change the spectrum well away from the dip.  The
    integral is a sum on one grid per pole, ``eps + gamma sinh(t)``.
    Levenberg--Marquardt from ``c0`` (default: :func:`amplitudes_from_poles`).
    A set that is nowhere negative is returned as it is.
    """
    eps, gamma, a, b = (np.asarray(v, dtype=float) for v in (eps, gamma, a, b))
    c = (amplitudes_from_poles(eps, gamma, a, b) if c0 is None else np.asarray(c0)).astype(complex)
    t = np.linspace(-reach, reach, int(nodes))
    w = np.unique((eps[:, None] + gamma[:, None] * np.sinh(t)).ravel())
    d = w[:, None] - eps
    A = ((a * gamma - b * d) / (math.pi * (d * d + gamma * gamma))).sum(1)
    if A.min() >= 0.0:
        return c
    dw = np.gradient(w)
    T = np.maximum(A, 0.0)
    T *= a.sum() / max(float((T * dw).sum()), 1e-300)
    F = 1.0 / (w[:, None] - (eps - 1j * gamma))
    sq = np.sqrt(dw)
    n, mu = len(eps), 1e-3
    phi = F @ c
    r = sq * (np.abs(phi) ** 2 - T)
    f = float(r @ r)
    for _ in range(int(iters)):
        G = np.conj(phi)[:, None] * F
        J = sq[:, None] * np.concatenate([2.0 * G.real, -2.0 * G.imag], 1)
        H, g = J.T @ J, J.T @ r
        done = True
        while mu < 1e8:
            step = np.linalg.solve(H + mu * np.diag(np.diag(H) + 1e-300), -g)
            c2 = c + step[:n] + 1j * step[n:]
            phi2 = F @ c2
            r2 = sq * (np.abs(phi2) ** 2 - T)
            f2 = float(r2 @ r2)
            if f2 < f:
                done = f - f2 < 1e-10 * f
                c, phi, r, f, mu = c2, phi2, r2, f2, max(mu / 3.0, 1e-9)
                break
            mu *= 4.0
        if done:
            break
    return c


class AmplitudeCoords:
    r"""Coordinates of a pole set in the amplitude form, for the fit stage.

    Four coordinates per pole, as :class:`~poleflow.models.flow.PoleCoords`
    has: position and width exactly as there (so a tether on them means the
    same), then the real and imaginary part of the amplitude.  The amplitudes
    carry no scale of their own: the decoded set is scaled to the weight it
    is asked for.  For a zero-width line the third coordinate is the
    logarithm of its weight on the same scale, in units of ``line_scale``,
    and the fourth is not used.
    """

    def __init__(self, base, tail: int = 0):
        if tail not in (0, 1, 2, 3):
            raise ValueError(f"tail={tail!r}; expected 0, 1, 2 or 3")
        self.gamma_min = float(base.gamma_min)
        self.D = float(base.D)
        self.mean = base.mean.detach().clone().double()
        self.std = base.std.detach().clone().double()
        self.tail = int(tail)
        self.line_scale = float(self.std[2])

    def decode(self, x: torch.Tensor, norm: torch.Tensor | None = None,
               nu_max: float | None = None, lines: torch.Tensor | None = None) -> PoleSet:
        """Coordinates ``(B, P, 5)`` -> dimensionless :class:`PoleSet`, non-negative by construction."""
        mean, std = self.mean.to(x.dtype), self.std.to(x.dtype)
        present = x[..., 4] > 0
        none = ~present.any(-1, keepdim=True)
        top = torch.zeros_like(present).scatter_(-1, x[..., 4].argmax(-1, keepdim=True), True)
        present = present | (none & top)
        eps = math.pi * torch.sinh((x[..., 0] * std[0] + mean[0]).clamp(-12.0, 12.0))
        if nu_max is not None:
            eps = eps.clamp(-nu_max, nu_max)
        gamma = self.gamma_min + torch.exp((x[..., 1] * std[1] + mean[1]).clamp(-12.0, 8.0))
        line = torch.zeros_like(present) if lines is None else lines & present
        wide = present & ~line
        on = wide.to(x.dtype)
        g = torch.where(wide, gamma, torch.ones_like(gamma))
        c = torch.complex(x[..., 2] * on, x[..., 3] * on)
        if self.tail:
            # project onto sum_p c_p E_p^j = 0 for j < tail (samples with more wide poles than conditions)
            k = self.tail
            E = torch.complex(eps, -g)
            E = E / E.detach().abs().amax(-1, keepdim=True).clamp_min(1.0)       # same conditions, better scaled
            V = torch.stack([E ** j * on for j in range(k)], -2)                  # (B, k, P)
            enough = on.sum(-1) > k
            VV = V @ V.conj().transpose(-1, -2)
            VV = torch.where(enough.reshape(-1, 1, 1), VV, torch.eye(k, dtype=VV.dtype, device=VV.device))
            mult = torch.linalg.solve(VV, V @ c.unsqueeze(-1))
            c = torch.where(wide & enough.unsqueeze(-1), c - (V.conj().transpose(-1, -2) @ mult).squeeze(-1), c)
        den = torch.complex(eps.unsqueeze(-1) - eps.unsqueeze(-2), -(g.unsqueeze(-1) + g.unsqueeze(-2)))
        M = (-2j * math.pi) / den
        r = c * (M @ c.conj().unsqueeze(-1)).squeeze(-1)
        w_line = torch.where(line, torch.exp((x[..., 2] * self.line_scale).clamp(-60.0, 60.0)),
                             torch.zeros_like(gamma))
        total = (r.real.sum(-1, keepdim=True) + w_line.sum(-1, keepdim=True)).clamp_min(1e-300)
        s = 1.0 / total if norm is None else norm.reshape(-1, 1) / total
        a = torch.where(wide, r.real, w_line) * s
        b = torch.where(wide, r.imag, torch.zeros_like(gamma)) * s
        gamma = torch.where(line, torch.zeros_like(gamma), gamma)
        zero = torch.zeros_like(a)
        return PoleSet(eps=eps, gamma=gamma, a=torch.where(present, a, zero), b=torch.where(present, b, zero))


class PositiveForm:
    """The amplitude form of a flow's pole sets, for the fit stage.

    It stands in for the flow in :func:`~poleflow.models.flow.refine_samples`
    as :class:`~poleflow.models.flow.LoweredFloor` does: the fit reads the
    coordinates and the frequency cutoff, nothing else.  ``model`` is the
    flow or a ``LoweredFloor`` on it (the width floor is taken from it).
    :meth:`start` turns fitted pole sets into the coordinates the fit
    starts from.
    """

    def __init__(self, model, tail: int = 0):
        self.model = model
        self.coords = AmplitudeCoords(model.coords, tail=tail)
        self.P = model.P

    def nu_max(self, beta: float) -> float:
        return self.model.nu_max(beta)

    def start(self, poles: PoleSet) -> tuple[torch.Tensor, torch.Tensor]:
        """Dimensionless pole sets ``(N, P)`` -> ``(coordinates (N, P, 5), lines (N, P))``.

        A slot without a residue is absent; a pole of zero width is a line.
        The amplitudes are those of :func:`nearest_amplitudes`, scaled per
        sample to a root mean square of one, so that a tether on them weighs
        relative changes.
        """
        c = self.coords
        eps, gamma, a, b = (getattr(poles, k).detach().double().cpu() for k in ("eps", "gamma", "a", "b"))
        present = (a != 0) | (b != 0)
        line = present & (gamma == 0)
        wide = present & ~line
        z = torch.zeros(eps.shape + (5,), dtype=torch.float64)
        z[..., 0] = (torch.asinh(eps / math.pi) - c.mean[0]) / c.std[0]
        z[..., 1] = (torch.log((gamma - c.gamma_min).clamp_min(1e-12)) - c.mean[1]) / c.std[1]
        for i in range(eps.shape[0]):
            w = wide[i]
            scale = 1.0
            if bool(w.any()):
                sample = (eps[i][w].numpy(), gamma[i][w].numpy(), a[i][w].numpy(), b[i][w].numpy())
                amp = nearest_amplitudes(*sample)
                scale = max(float(np.sqrt(np.mean(np.abs(amp) ** 2))), 1e-150)
                amp = torch.as_tensor(amp / scale)
                z[i, w, 2], z[i, w, 3] = amp.real, amp.imag
            ln = line[i]
            if bool(ln.any()):
                z[i, ln, 2] = torch.log((a[i][ln] / scale ** 2).clamp_min(1e-300)) / c.line_scale
        z[..., :4] = torch.where(present.unsqueeze(-1), z[..., :4], torch.zeros_like(z[..., :4]))
        z[..., 4] = present.double() * 2.0 - 1.0
        return z, line
