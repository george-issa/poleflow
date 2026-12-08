r"""What the judges in ``scripts/`` share.

- :mod:`.cases`   -- test spectra, their noise draws, and the two DQMC datasets
  shipped with the package (a Hubbard dimer with a known answer, a Holstein cell)
- :mod:`.methods` -- MaxEnt on the same synthetic data
"""

from .cases import CASES, draw, holstein_cell, hubbard_dimer_cell, realize

__all__ = ["CASES", "realize", "draw", "holstein_cell", "hubbard_dimer_cell"]
