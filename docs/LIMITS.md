# Known limits

What the report gets wrong or cannot do, with the measurement behind each
statement. The tables are in [RESULTS.md](RESULTS.md) and the options named
here are in [USAGE.md](USAGE.md).

- **Windows with sharp edges, for spectra with many features that the data do
  not resolve.** A cluster, the local spectrum of a small lattice, a disordered
  system. The data look like a smooth band and the report cannot tell. In the
  second table of the report the intervals are then too narrow and there is no
  warning: on bands of 16 to 256 random lines at β = 8 the 50% and 90%
  intervals hold the exact weight 0.45 and 0.79 of the time (0.84 and 0.99 with
  `--discrete`, at four times the width). The first table does not have this
  defect: its intervals hold 0.66 and 0.97 of the time on bands of 4 to 512
  lines. Read the first table for such systems.
- **Negative spectral weight in single samples.** A pole with a complex
  residue dips below zero on one side, and the fit to the data uses this. At
  β = 8 and error bars of 1e-3, one sample in ten has more than 1.3% of its
  weight negative on continuous bands, 3.6% on Gaussians and 13% on sharp
  lines. The mean and median curves have at most 1.3%. The window weights and
  their intervals were tested on these same samples. A single sample is not a
  spectrum to plot.
- **DQMC runs in an ordered phase at low temperature.** On the Holstein
  dataset of [RESULTS.md](RESULTS.md) the report is usable on a quarter of the runs from β = 13: the
  bins are far from Gaussian and few samples fit. It warns, and gives no
  answer to rely on.
- **Gaussian peaks at small error bars.** On a single Gaussian at relative
  error bars of 1e-4, MaxEnt is 2 to 3 times more accurate, and on the Gaussian
  peaks of ACT100 at 1e-4 StochSK is 1.3 times more accurate. At 1e-3 this
  model is level with MaxEnt on a single Gaussian and ahead on ACT100. The intervals hold in both cases. A Gaussian can also draw the
  warning about narrow lines, which is wrong for it: the fit uses its narrowest
  poles to make the core of the Gaussian.
- **A few sharp lines at β near 2 that are not stated to be discrete.** The
  lines are read as peaks. MaxEnt is about 1.1 times more accurate, and the 90%
  intervals hold the exact weight 0.70 of the time. With the statement the two
  are level and the intervals hold 0.96 of the time. The first table is
  affected too: on the DQMC dimer at β = 2, from 25 to 400 bins, its 90%
  intervals hold 0.67 to 0.93 of the time without the statement and 0.93 to
  1.00 with it. The report asks whether the system is a finite cluster on
  every one of these subsets.
- **The second fit does not help everywhere.** Against the first fit alone, the
  error of the mean spectrum is 0.80 on lattice spectra and on the Gaussian
  peaks of ACT100, and 0.91 on the basic spectra. It is larger on lattice
  spectra at β = 8 with error bars of 1e-2 (1.09), on two Lorentzians at two of
  four settings (1.12 and 1.26), and on the eight narrow-peak tests of ACT100
  that the report does not flag (1.08). On bands of unresolved lines it is
  level. No reading of the data was found that says where it loses.
  `--no-second-fit` gives the first fit.
- **The intervals are wider than they need to be on smooth spectra.** They
  span two fits. In the first table the 50% interval holds the exact weight
  0.65 to 0.74 of the time, and the 90% interval 0.96 to 0.99. This is with
  correlated noise and its covariance. With independent noise of one size at
  every τ they hold at about the stated level: 0.48 to 0.71 and 0.88 to 0.97.
- **Lines too close for the data to separate.** One fitted line stands in for
  the group, and MaxEnt's broad peak can be the closer of the two, by up to 2
  times on the worst case judged.
- **Bins that are far from Gaussian.** In DQMC at low temperature most bins
  sit close together and a rare one lies far out. An error bar taken from few
  such bins is too small. The report checks the bins and warns. Two runs of
  clusters at β = 8 were continued from 25 to 200 of their 400 bins, and the
  report warned on every subset. The 90% intervals of the first table held
  the exact weight 0.85 to 0.98 of the time on the dimer. On the ring they
  held 0.84 and 0.87 at 100 and 200 bins, and 0.71 and 0.67 at 25 and 50. With
  sharp edges the 90% intervals held 0.57 to 0.76 of the time. Stated to be
  discrete, the two ranges are 0.62 to 0.89 and 0.60 to 0.95. On
  Gaussian bins drawn around the exact G(τ) of the dimer with the same
  covariance they hold 0.93 to 0.98. With all 400 bins of the two runs, three
  of the 18 windows of the first table are missed, by 0.003 of the weight or
  less. The range allowed by the data alone held in every window at every bin
  count.
- **Scope.** Fermionic G(τ) only. No bosonic correlators, no self-energies.
- **The prior.** The intervals are a posterior under the training prior. They
  are tested on the spectra of [RESULTS.md](RESULTS.md) and say nothing about a spectrum
  unlike all of them. The range allowed by the data alone does not have this
  limit: it held the exact weight in every window judged. It is not always
  computed: on 19 to 26 of the 384 Holstein runs, depending on the load of the
  machine, the solver gave up on some windows, and the report says which. All
  of them are at β of 14 or more with relative error bars near 1e-4 or below.
