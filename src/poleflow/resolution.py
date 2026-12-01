r"""What the data can resolve, and frequency windows matched to it.

The weight of a spectrum in a window with sharp edges is not something
:math:`G(\tau)` determines: the kernel is smooth in frequency, so weight just
inside an edge and weight just outside it give the same data.  A report of
such weights is narrow only where a prior says how the weight is spread near
the edge, and wrong where that is wrong (many close lines; TRAINING.md
(xxxiii)).  This module defines windows whose edges are as soft as the data's
resolution at that frequency, so that their weights are fixed by the data
for any spectrum.

The resolution
--------------
In whitened form the data are :math:`d = T p + \text{noise of unit variance}`
with :math:`p(\nu)` the spectrum per unit dimensionless frequency
:math:`\nu = \beta\omega` and :math:`T` the kernel divided by the error bars
(and rotated by the whitener of their correlation).  With the singular system
:math:`T = \sum_j u_j s_j v_j^{\mathsf T}`, a component :math:`v_j` of the
spectrum is measured with signal-to-noise :math:`s_j`.  The number of
components the data hold is the effective number of degrees of freedom
:math:`\sum_j f_j`, :math:`f_j = s_j^2 / (1 + s_j^2)`, and

.. math::  \rho(\nu) = \sum_j f_j\, v_j(\nu)^2

is how many of them sit per unit frequency: :math:`1/\rho` is the width of
one resolvable cell at that frequency.  Nothing is chosen here: it follows
from the kernel, the time grid, the error bars and their correlation.
Measured (TRAINING.md (xxxix)): the cell is 0.75-1.0 :math:`\pi/\beta` wide
at :math:`\omega = 0` and 0.35-0.9 :math:`|\omega|` wide away from it,
growing as the error bars do; the singular values fall by a factor of about
two per component, so the cell changes by a few percent when the threshold
"signal-to-noise one" is moved by a factor of two.

The windows
-----------
:math:`u(\omega) = \int_{-\infty}^{\omega}\rho` counts the resolvable cells
below a frequency.  An edge at :math:`e` is the step

.. math::  S_e(\omega) = \Phi\big((u(e) - u(\omega)) / \kappa\big),

a Gaussian step :math:`\kappa` cells wide (:data:`EDGE_CELLS`), i.e. of width
:math:`\kappa/\rho(e)` in frequency; the weight of a window between two
edges is :math:`\int A\,(S_{hi} - S_{lo})`.  The steps are ordered, so the
window functions are non-negative and add up to one.  Default edges
(:meth:`Resolution.default_edges`) are placed symmetrically so that every
window holds :data:`CELLS_PER_WINDOW` cells: better data give more and
narrower windows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from scipy.special import ndtr

from .physics.kernel import fermi_kernel

__all__ = ["Resolution", "data_resolution", "check_edges", "EDGE_CELLS", "CELLS_PER_WINDOW"]

#: Width of a window edge, in resolvable cells of the data (the standard deviation of the
#: Gaussian step in the coordinate that counts cells).
EDGE_CELLS = 1.0
#: Resolvable cells per default window.
CELLS_PER_WINDOW = 2.5
#: Beyond the frequencies the data resolve, an edge is never sharper than this fraction of
#: its frequency (keeps the cell count growing, so that weight at any frequency is on one
#: side of every edge).
_FAR_CELL = 2.0
_NU_MAX = 1.0e4 * math.pi
_NODES = 4001


def check_edges(edges) -> tuple:
    """The edges of the windows as floats; raises ``ValueError`` unless they are finite, ascending
    and distinct, and there is at least one."""
    try:
        e = tuple(float(v) for v in edges)
    except (TypeError, ValueError):
        raise ValueError(f"edges must be numbers, got {edges!r}") from None
    if not e or not all(math.isfinite(v) for v in e) or any(b <= a for a, b in zip(e[:-1], e[1:])):
        raise ValueError(f"edges must be finite, ascending and distinct, got {list(e)}")
    return e


@dataclass
class Resolution:
    """The resolvable cells of one dataset; see the module docstring."""

    beta: float
    omega: np.ndarray            # ascending grid, physical units, symmetric about zero
    density: np.ndarray          # effective degrees of freedom per unit frequency
    cells: np.ndarray            # u(omega): resolvable cells below each grid frequency
    n_dof: float                 # effective degrees of freedom of the data
    edge_cells: float = EDGE_CELLS

    # ------------------------------------------------------------- the coordinate
    def coordinate(self, w):
        """Resolvable cells below the frequencies ``w`` (any shape; may hold +-inf)."""
        w = np.asarray(w, float)
        om, u = self.omega, self.cells
        out = np.interp(w, om, u)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            hi, lo = w > om[-1], w < om[0]
            out = np.where(hi, u[-1] + np.log(np.where(hi, w, om[-1]) / om[-1]) / _FAR_CELL, out)
            out = np.where(lo, u[0] - np.log(np.where(lo, w, om[0]) / om[0]) / _FAR_CELL, out)
        return out

    def frequency(self, u):
        """Inverse of :meth:`coordinate`."""
        u = np.asarray(u, float)
        om, uu = self.omega, self.cells
        out = np.interp(u, uu, om)
        with np.errstate(over="ignore"):
            out = np.where(u > uu[-1], om[-1] * np.exp(np.minimum(_FAR_CELL * (u - uu[-1]), 600.0)), out)
            out = np.where(u < uu[0], om[0] * np.exp(np.minimum(_FAR_CELL * (uu[0] - u), 600.0)), out)
        return out

    def width(self, e) -> np.ndarray:
        """Width (standard deviation) of an edge at ``e``, in frequency."""
        e = np.asarray(e, float)
        d = 1e-3 * np.maximum(np.abs(e), math.pi / self.beta)       # a step for each edge
        slope = (self.coordinate(e + d) - self.coordinate(e - d)) / (2.0 * d)
        return self.edge_cells / slope

    # ------------------------------------------------------------------ the windows
    def step(self, w, e: float):
        """Share of a unit weight at the frequencies ``w`` that counts as below the edge ``e``."""
        if math.isinf(e):
            return np.zeros_like(np.asarray(w, float)) if e < 0 else np.ones_like(np.asarray(w, float))
        return ndtr((float(self.coordinate(e)) - self.coordinate(w)) / self.edge_cells)

    def window(self, w, lo: float, hi: float):
        """The window function between the edges ``lo`` and ``hi`` at the frequencies ``w``."""
        return self.step(w, hi) - self.step(w, lo)

    def default_edges(self, per_window: float = CELLS_PER_WINDOW) -> tuple:
        """Edges, symmetric about zero, such that every window holds ``per_window`` cells.

        The window around zero holds that many; so does each pair of windows further out, on
        average over the two sides; edges are added while both tails keep at least half a
        window.  Rounded to two significant digits.
        """
        om, c = self.omega, np.cumsum(self.density * np.gradient(self.omega))
        pos = om > 0
        inside = np.interp(om[pos], om, c) - np.interp(-om[pos], om, c)      # cells within |w| < e
        edges, k = [], 1
        while per_window * (2 * k - 1) <= self.n_dof - per_window:
            e = float(np.interp(per_window * (2 * k - 1), inside, om[pos]))
            e = float(f"{e:.2g}")
            if edges and e <= edges[-1]:
                break
            edges.append(e)
            k += 1
        if not edges:                                   # fewer than two windows' worth: one edge pair
            edges = [float(f"{float(np.interp(0.5 * self.n_dof, inside, om[pos])):.2g}")]
        return tuple([-e for e in reversed(edges)] + edges)

    def windows(self, edges=None) -> list:
        """``[(lo, hi), ...]`` from ascending edges; the first and last window are open-ended."""
        e = [-math.inf] + list(self.default_edges() if edges is None else check_edges(edges)) + [math.inf]
        return list(zip(e[:-1], e[1:]))

    # ----------------------------------------------------------- weights of spectra
    def weights_of_lines(self, energies, weights, windows) -> np.ndarray:
        """Window weights of a spectrum of lines: ``(..., n_windows)`` for ``(..., n_lines)`` input."""
        energies, weights = np.asarray(energies, float), np.asarray(weights, float)
        steps = [np.zeros(weights.shape[:-1])]
        for _, hi in windows[:-1]:
            steps.append((weights * self.step(energies, hi)).sum(-1))
        steps.append(weights.sum(-1))
        return np.diff(np.stack(steps, -1), axis=-1)

    def weights_of_density(self, omega, density, windows) -> np.ndarray:
        """Window weights of a spectrum given as a density on an ascending grid, as shares of
        its weight on that grid (trapezoid rule; weight beyond the grid is not counted).
        ``density`` is ``(..., n_omega)``."""
        omega, density = np.asarray(omega, float), np.asarray(density, float)
        cell = np.gradient(omega)
        cell[[0, -1]] *= 0.5
        wts = density * cell
        return self.weights_of_lines(omega, wts / wts.sum(-1, keepdims=True), windows)

    def weights_of_poles(self, eps, gamma, a, b, windows, points: int | None = None) -> np.ndarray:
        r"""Window weights of pole sets, ``(samples, n_windows)``, as shares of each total weight.

        ``eps, gamma, a, b`` are ``(samples, poles)`` in physical units; ``gamma == 0`` is a
        zero-width line.  A line counts by the value of the step at its position.  For the
        rest, :math:`\int A\,S_e = \int C(\omega)\,(-S_e'(\omega))\,d\omega` with :math:`C`
        the cumulative weight of the poles, which is known in closed form, and the integral
        is taken on a uniform grid in the coordinate of the edge, fine enough for the
        narrowest pole.
        """
        from .physics.poles import cumulative_from_poles

        eps, gamma, a, b = (torch.as_tensor(np.asarray(v), dtype=torch.float64) for v in (eps, gamma, a, b))
        line = gamma == 0
        tot = a.sum(-1)
        a_l = torch.where(line, a, torch.zeros_like(a)).numpy()
        a_p = torch.where(line, torch.zeros_like(a), a)
        g_p = torch.where(line, torch.ones_like(gamma), gamma)
        b_p = torch.where(line, torch.zeros_like(b), b)
        gmin = float(gamma[~line].min()) if bool((~line).any()) else math.inf
        steps = [np.zeros(eps.shape[0])]
        for _, hi in windows[:-1]:
            ue = float(self.coordinate(hi))
            if points is None:
                # three points per half-width of the narrowest pole, where the cells are narrowest
                du = gmin * float(self.density.max()) / self.edge_cells
                n = int(min(max(math.ceil(12.0 * 3.0 / max(du, 1e-9)), 601), 12001)) | 1
            else:
                n = int(points) | 1
            z = np.linspace(-6.0, 6.0, n)
            wz = np.exp(-0.5 * z * z)
            wz /= wz.sum()
            grid = torch.as_tensor(self.frequency(ue - self.edge_cells * z))
            below = np.zeros(eps.shape[0])
            for i in range(0, eps.shape[0], 64):          # bounded memory: (64, poles, n)
                sl = slice(i, i + 64)
                C = cumulative_from_poles(eps[sl], g_p[sl], a_p[sl], b_p[sl], grid)
                below[i:i + 64] = (C.numpy() * wz).sum(-1)
            below += (a_l * self.step(eps.numpy(), hi)).sum(-1)
            steps.append(below)
        steps.append(tot.numpy())
        return np.diff(np.stack(steps, -1), axis=-1) / tot.numpy()[:, None]

    def describe(self) -> dict:
        """Numbers for the report: cells held by the data, and edge widths at a few frequencies."""
        w0 = float(self.width(0.0))
        far = 8.0 * math.pi / self.beta
        return {"degrees_of_freedom": float(self.n_dof), "edge_cells": float(self.edge_cells),
                "width_at_zero": w0, "width_at_zero_over_pi_T": w0 * self.beta / math.pi,
                "relative_width_away_from_zero": float(self.width(far)) / far}


def data_resolution(x, beta: float, sigma, inv_sqrt_R=None, norm: float = 1.0,
                    edge_cells: float = EDGE_CELLS) -> Resolution:
    r"""The resolvable cells of data on the grid ``x`` with error bars ``sigma``.

    ``x = tau / beta``; ``sigma`` the standard errors of the mean on that grid;
    ``inv_sqrt_R`` the whitener of their correlation (identity if omitted);
    ``norm`` the total spectral weight.  The values of :math:`G` do not enter.
    """
    x = torch.as_tensor(x, dtype=torch.float64).reshape(-1)
    s = torch.as_tensor(sigma, dtype=torch.float64).reshape(-1)
    Wm = torch.eye(x.numel(), dtype=torch.float64) if inv_sqrt_R is None \
        else torch.as_tensor(inv_sqrt_R, dtype=torch.float64)
    nu_a = 0.25 * math.pi
    t = np.linspace(-1.0, 1.0, _NODES) * math.asinh(_NU_MAX / nu_a)
    nu = nu_a * np.sinh(t)
    nu = 0.5 * (nu - nu[::-1])                                   # exactly antisymmetric
    w = nu_a * np.cosh(t) * (t[1] - t[0])                        # measure d nu
    K = fermi_kernel(x.reshape(1, -1), torch.as_tensor(nu).reshape(-1, 1))      # (M, L)
    T = (Wm @ (K / s).T).numpy() * np.sqrt(w) * float(norm)      # (L, M)
    _, sv, Vt = np.linalg.svd(T, full_matrices=False)
    f = sv ** 2 / (1.0 + sv ** 2)
    rho = (f[:, None] * Vt ** 2).sum(0) / w                      # per unit nu
    # the count of cells keeps growing, slowly, beyond what the data resolve
    with np.errstate(divide="ignore"):
        floored = np.maximum(rho, 1.0 / (_FAR_CELL * np.maximum(np.abs(nu), 1e-300)))
    floored = np.where(np.abs(nu) < math.pi, rho, floored)       # the floor is for the far tails only
    mid = 0.5 * (floored[1:] + floored[:-1]) * np.diff(nu)
    cells = np.concatenate([[0.0], np.cumsum(mid)])
    return Resolution(beta=float(beta), omega=nu / float(beta), density=rho * float(beta),
                      cells=cells, n_dof=float(f.sum()), edge_cells=float(edge_cells))
