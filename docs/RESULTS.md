# Tests against exact answers

Every table here is from the checkpoint the record in [TRAINING.md](TRAINING.md) calls
`F3L_60k_s1`. The judges that produce them are in `scripts/judges/`, and
`scripts/judges/run_gates.sh` runs them all.

![How often the stated intervals hold the exact weight](../figures/intervals.png)

![Error and time per test next to StochSK and MaxEnt of ACFlow](../figures/accuracy.png)

## Windows the data resolve

The first table of the report, on 1096 spectra with exact weights: β from 1 to
20, error bars from 1e-5 to 1e-2, Δτ from 0.02 to 0.5. The error is the mean
error of the weight in a window, for this model / MaxEnt on the same data.

| spectra | number | 50% interval holds | 90% interval holds | error: this model / MaxEnt |
|---|---|---|---|---|
| exact lattice spectra | 240 | 0.74 | 0.99 | 0.0007 / 0.0033 |
| exactly diagonalised lines | 288 | 0.65 | 0.96 | 0.0009 / 0.0031 |
| bands of 4 to 512 random lines | 288 | 0.66 | 0.97 | 0.0006 / 0.0012 |
| Lorentzians, Gaussians, pole sets | 280 | 0.71 | 0.97 | 0.0006 / 0.0023 |
| held-out draws of the training prior | 2304 | 0.67 | 0.96 | |

By setting, the 90% intervals hold between 0.94 and 1.00. The intervals are
conservative: where nothing narrow is flagged they span two fits (see Model in [USAGE.md](USAGE.md)),
and the 50% interval holds more often than half the time. The range allowed by
the data alone held the exact weight in every one of the 8346 windows where it
was computed, and is 5 to 7 times wider than the 90% interval.

## ACT100

The fixed test set of [ACTest](https://github.com/huangli712/ACTest): the 40
fermionic spectra that are positive and normalised, at β = 20 with 201 time
points. W₁ is the area between the reconstructed and the exact cumulative
spectral weight (in units of ω; lower is better). For this model it is taken
on the mean of the samples, `A_mean` in the report file. The other methods are
the solvers of [ACFlow](https://github.com/huangli712/ACFlow) with the settings
of the package, and the MaxEnt of ana_cont, on the same data. The narrow peaks
are Gaussians of width 0.02.

| W₁ of the mean spectrum | Gaussian peaks, 1e-3 | narrow peaks, 1e-3 | Gaussian peaks, 1e-4 | narrow peaks, 1e-4 | time per test |
|---|---|---|---|---|---|
| this model | 0.080 | 0.142 | 0.038 | 0.061 | 1 to 3 min |
| this model, `--positive` | 0.099 | 0.075 | 0.052 | 0.037 | 2 to 6 min |
| StochSK (ACFlow) | 0.091 | 0.157 | 0.029 | 0.056 | 25 min |
| StochAC (ACFlow) | 0.115 | 0.221 | 0.052 | 0.110 | 15 to 18 min |
| MaxEnt (ACFlow) | 0.172 | 0.336 | 0.039 | 0.096 | 1 s |
| MaxEnt (ana_cont) | 0.262 | 0.431 | 0.052 | 0.132 | 1 s |

At error bars of 1e-3 this model has the lowest error on both kinds of peaks.
At 1e-4 StochSK is ahead on Gaussian peaks (lower on 13 of 20 tests) and level
on narrow peaks. `--positive` (see [USAGE.md](USAGE.md)) halves the error on narrow peaks and
raises it on Gaussian peaks. StochOM takes 12 hours per test and was run on 5
tests of each kind at 1e-3: 0.093 and 0.054, against 0.064 and 0.084 for this
model on the same tests (0.045 on the narrow peaks with `--positive`).

The weight in the windows the data resolve, without `--positive`:

| tests | error bar | error: this model / StochSK / MaxEnt (ACFlow) | 50% / 90% intervals hold |
|---|---|---|---|
| Gaussian peaks | 1e-3 | 0.0015 / 0.0014 / 0.0038 | 0.67 / 0.97 |
| narrow peaks | 1e-3 | 0.0014 / 0.0017 / 0.0049 | 0.56 / 0.93 |
| Gaussian peaks | 1e-4 | 0.0004 / 0.0005 / 0.0008 | 0.65 / 0.98 |
| narrow peaks | 1e-4 | 0.0003 / 0.0004 / 0.0011 | 0.68 / 0.97 |

The range allowed by the data alone held the exact weight in all 800 windows.
None of the other methods states an interval.

## Basic spectra

Lorentzians, Gaussians and pole sets with complex residues, with positions,
widths and weights drawn at random (10 spectra each). The error here is the
mean error of the weight in a window with sharp edges, for this model / MaxEnt
on the same data. The last column is how often the stated 50% and 90% intervals hold
the exact weight, over four settings.

| spectrum | β = 8, error bar 1e-3 | β = 8, error bar 1e-4 | intervals hold |
|---|---|---|---|
| 1 Lorentzian | 0.0015 / 0.0080 | 0.0011 / 0.0073 | 0.72 / 0.99 |
| 2 Lorentzians | 0.0041 / 0.0138 | 0.0016 / 0.0091 | 0.75 / 1.00 |
| 3 Lorentzians | 0.0063 / 0.0130 | 0.0026 / 0.0088 | 0.76 / 0.96 |
| 1 Gaussian | 0.0110 / 0.0119 | 0.0078 / 0.0025 | 0.81 / 0.99 |
| 2 Gaussians | 0.0086 / 0.0113 | 0.0047 / 0.0031 | 0.77 / 1.00 |
| 3 Gaussians | 0.0116 / 0.0126 | 0.0058 / 0.0062 | 0.72 / 0.95 |
| pole set, 3 to 8 poles | 0.0058 / 0.0107 | 0.0034 / 0.0072 | 0.75 / 0.97 |

## Lattice and line spectra

The error is W₁. MaxEnt is run on the same data, with a flat default model. Lattice spectra are continuous (tight-binding
bands, BCS, Falicov–Kimball and others); line spectra are exactly diagonalised
atoms and clusters.

W₁ counts weight by how far it is misplaced, so it is sensitive to tails, which
the pole model has built in and MaxEnt does not. On the weight in the windows
the data resolve, which does not have this bias, this model has a sixth to a
third of MaxEnt's error on lattice spectra at the five settings below.

| setting | lattice: this model / MaxEnt | lower on | lines: this model / MaxEnt | lower on |
|---|---|---|---|---|
| β = 8, error bar 1e-3 | 0.068 / 0.229 | 20 of 20 | 0.208 / 0.280 | 10 of 12 |
| β = 8, error bar 1e-4 | 0.029 / 0.172 | 19 of 20 | 0.124 / 0.124 | 6 of 12 |
| β = 8, error bar 1e-2 | 0.343 / 0.578 | 19 of 20 | 0.515 / 0.702 | 11 of 12 |
| β = 2, error bar 1e-3 | 0.104 / 0.465 | 19 of 20 | 0.367 / 0.323 | 5 of 12 |
| β = 16, error bar 1e-3 | 0.072 / 0.213 | 20 of 20 | 0.181 / 0.333 | 12 of 12 |

On lattice spectra the model has the lower error on 19 or 20 of 20 at each of
these settings. At error bars of 1e-2 the second fit costs about a tenth: the
mean error is 0.343 against 0.302 with the first fit alone, and the ratio
spectrum by spectrum is 1.09 (see [LIMITS.md](LIMITS.md)). Seven more settings at the edges of
the trained range are in [TRAINING.md](TRAINING.md). Over all twelve, on line spectra
the model is ahead of MaxEnt at eight settings and level with it at four.

The same spectra against the solvers of ACFlow, with white noise (20 lattice
and 24 line spectra per setting, ACFlow on a mesh of ±30 with the settings of
the package). W₁, then the error of the weight in the windows the data
resolve:

| spectra, error bar | this model | StochSK (ACFlow) | MaxEnt (ACFlow) |
|---|---|---|---|
| lattice, β = 8, 1e-3 | 0.076, 0.0015 | 0.254, 0.0034 | 0.327, 0.0042 |
| lattice, β = 8, 1e-4 | 0.035, 0.0003 | 0.137, 0.0008 | 0.153, 0.0012 |
| lines, β = 8, 1e-3 | 0.234, 0.0014 | 0.344, 0.0029 | 0.363, 0.0041 |
| lines, β = 8, 1e-4 | 0.153, 0.0004 | 0.171, 0.0005 | 0.165, 0.0008 |
| lattice, β = 16, 1e-3 | 0.087, 0.0012 | 0.217, 0.0027 | 0.351, 0.0041 |
| lines, β = 16, 1e-3 | 0.208, 0.0015 | 0.341, 0.0027 | 0.411, 0.0050 |
| lattice, β = 2, 1e-3 | 0.085, 0.0013 | 0.418, 0.0029 | 0.418, 0.0026 |
| lines, β = 2, 1e-3 | 0.410, 0.0019 | 0.395, 0.0021 | 0.445, 0.0026 |

On lattice spectra this model has the lower W₁ on 19 or 20 of 20 against both,
at every setting. On line spectra at 1e-3 it has the lower W₁ on 19 of the 22
tests StochSK finished at β = 8 and on 17 of 22 at β = 16. It is level with
the other two on line spectra in two places. At β = 8 and 1e-4 StochSK
finished 21 of 24 tests, and on those this model has the lower W₁ on 8 (0.184
against 0.171) and the lower window error on 12. At β = 2 it has the lower W₁
on 13 of 24 and the lower window error on 14 (see [LIMITS.md](LIMITS.md)). On a narrower
mesh of ±20 at β = 8 and 1e-3 StochSK improves to 0.212 and 0.270, and this
model is still lower on 20 of 20 and 17 of 24. At β = 8 a test takes 17 to
68 s with this model, 13 to 20 min with StochSK and 1 to 3 s with MaxEnt.

The noise in these runs is independent from one time to the next and of one
size at every τ, and no covariance is given. The intervals of the first table
then hold the exact weight at about their stated level and not above it: the
50% and 90% intervals 0.56 to 0.71 and 0.92 to 0.97 of the time on lattice
spectra, 0.48 to 0.57 and 0.88 to 0.91 on line spectra, over the eight rows.

In windows with sharp edges, the second table of the report, the stated 50%
and 90% intervals hold the exact weight this often:

| spectra | 50% interval | 90% interval |
|---|---|---|
| held-out draws of the training prior | 0.59 | 0.93 |
| exact lattice spectra | 0.73 | 0.99 |
| exact line spectra that the report flags | 0.62 | 0.91 |
| exact line spectra that the report does not flag | 0.42 | 0.66 |
| the same, stated to be discrete | 0.74 | 0.95 |
| bands of 16 to 256 random lines, β = 8 | 0.45 | 0.79 |
| the same, stated to be discrete | 0.84 | 0.99 |

Over the twelve settings of the exactly diagonalised line spectra the 90%
interval holds 0.70 to 0.92 of the time at the defaults and 0.92 to 0.98 when
the spectrum is stated to be discrete. These are the numbers the report prints
when it asks whether the system is a finite cluster.

Three real DQMC runs of exactly solvable clusters (SmoQyDQMC, U = 4, 400 bins).
The columns after MaxEnt count the windows whose 90% interval holds the exact
weight.

| run | W₁: this model | MaxEnt | windows the data resolve | sharp windows | sharp windows with `--discrete` |
|---|---|---|---|---|---|
| Hubbard dimer, β = 8 | 0.319 | 0.777 | 8 of 9 | 7 of 7 | 5 of 7 |
| four-site Hubbard ring, β = 8 | 0.330 | 0.657 | 7 of 9 | 4 of 7 | 7 of 7 |
| Hubbard dimer, β = 2 | 0.413 | 0.350 | 5 of 5 | 7 of 7 | 7 of 7 |

The range allowed by the data alone held in all 23 windows. The misses at
β = 8 are by 0.003 of the weight or less, and the report warns on both runs
that their bins are far from Gaussian. With `--discrete` W₁ is 0.291, 0.330 and
0.331.

## A DQMC dataset without exact answers

The Holstein model at half filling: 384 runs with 6 couplings, 4 phonon
frequencies and β from 5 to 20, each with a
[SmoQyDEAC](https://scipost.org/SciPostPhysCodeb.39) spectrum. There is no
exact answer here, so this counts agreement, not error.

The report is usable on 201 of the 384 runs: the bins pass its check and at
least half the samples fit. That is all runs at the weakest coupling and all
runs up to β = 7, and a quarter of them from β = 13, where the system orders.
On the other runs the report warns.

| on the 201 usable runs | this model | SmoQyDEAC | MaxEnt |
|---|---|---|---|
| χ² / target with the covariance of the bins | 1.12 | 2.39 | 0.94 |
| same with plain error bars | 0.73 | 0.65 | 0.09 |
| window weight inside the range allowed by the data alone | | 0.996 | 1.000 |
| window weight inside the report's 90% interval | | 0.69 | 0.98 |

The three methods agree within what the data allow. SmoQyDEAC is outside the
report's 90% interval in 31% of the windows. The interval is seven times
narrower than the range the data allow, so the data cannot say which is right.

Reconstructions next to MaxEnt, StochSK and SmoQyDEAC are in
[`figures/`](../figures/README.md): lattice spectra, peaks, line spectra and the
Holstein runs. The judges write the figures behind each table next to their
results, and the full record of what was measured is
[TRAINING.md](TRAINING.md).
