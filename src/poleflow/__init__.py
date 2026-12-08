"""poleflow -- analytic continuation of imaginary-time Green's functions.

Maps a noisy DQMC :math:`G(\\tau)` to real-frequency spectral functions
:math:`A(\\omega)` written as sums of poles, with no frequency grid.

A flow model (:mod:`poleflow.models.flow`) draws pole sets given the data,
each is fitted to the data (:mod:`poleflow.fitting`), and the report
(:mod:`poleflow.posterior`) states what the fitted samples agree on: the
spectral weight in frequency windows, with intervals.

See :mod:`poleflow.physics` for the forward map and ``docs/DESIGN.md`` for the
design and the literature.
"""

__version__ = "0.2.0"

from . import physics  # noqa: F401,E402

__all__ = ["physics", "__version__"]
